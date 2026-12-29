#!/usr/bin/env python3
"""Independent automated audit & verification script for Plan E (R35).

Implements all redline assertions (A1-D1, R1-R7) and non-blocking `observed_only`
reporting specified in `deliverables/r35_plan_e/audit/audit_plan.md`.

Modes:
  --self-check-only : Fast pre-flight check (A1_R17_SHA, A2_R9_HW2_SHA, A3_LLVM_INTACT,
                      A4_DIR_ISOLATION, plus static redline scans over atmo_r35/).
                      Does NOT overwrite audit_report.json unless --out is passed.
  (default)         : Full end-to-end verification (A1-D1 + static scans), writes
                      deliverables/r35_plan_e/audit/audit_report.json.

Exit codes:
  0 : All hard redline assertions PASS.
  1 : One or more hard redline assertions FAIL.

Read-only with respect to all physics, control, obstacle, run, video, and legacy R34/R11/R9 files.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
R35_DIR = ROOT / "deliverables/r35_plan_e"
RUNS_DIR = R35_DIR / "runs"
VIDEOS_DIR = R35_DIR / "videos"
AUDIT_DIR = R35_DIR / "audit"
DEFAULT_REPORT_PATH = AUDIT_DIR / "audit_report.json"

R17_MANIFEST = ROOT / "docs/forge/evidence/R17-inputs.sha256"
R9_ZIP = ROOT / "deliverables/r9/props/1215_R9_1170-3.zip"
R9_EXPECTED_SHA = "bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537"
HW2_JSON = ROOT / "deliverables/r11/hw2/physics/HW2.json"
HW2_EXPECTED_SHA = "e5213b57af53d8ff954bd97c4c6d0ff7f026f6e843517c5b3c31e74f5327b2bb"

LLVM_FILES = (
    ROOT / "envs/gz/lib/libLLVM.so.22.1",
    ROOT / "envs/gz/lib/libLLVM.so.23.1",
)
LLVM_MIN_BYTES = 100 * 1024 * 1024  # 100 MiB

TMP_VIDEO_DIR = Path("/dev/shm/r35_vid_tmp")
MAX_TOTAL_VIDEO_BYTES = 5 * 1024 * 1024  # 5 MiB

CLIMB_TIERS = ("gt0p0", "gt0p1", "gt0p2", "gt0p5")
NON_NUMERIC_CSV_COLS = frozenset({"phase", "mode", "state", "label", "status", "note"})
FORBIDDEN_AVIONICS_ATTRS = frozenset(
    {
        "qpos",
        "qvel",
        "qacc",
        "wall_load",
        "wall_loads",
        "wheel_loads",
        "contact",
        "ncon",
        "xfrc_applied",
        "qfrc_applied",
        "xmat",
    }
)
FORBIDDEN_SENSOR_FIELDS = frozenset(
    {
        "wall_load",
        "wall_loads",
        "wheel_loads",
        "load",
        "loads",
        "contact",
        "contacts",
        "ncon",
        "qpos",
        "qvel",
        "qacc",
        "fn_wall",
        "fn_wall_N",
        "ft_wall",
        "ft_wall_N",
        "nonwheel_contact",
        "ground_contact",
        "true_pos",
        "true_vel",
        "true_rpy",
        "xfrc_applied",
        "qfrc_applied",
        "thrust_true",
        "thrust_N",
    }
)
OBSTACLE_REQUIRED_KEYS = (
    "x_goal_m",
    "goal_ok",
    "max_roll_deg",
    "max_pitch_deg",
    "no_flip",
    "nonwheel_events",
    "t_goal_s",
    "peak_motor_A",
    "peak_esc_A",
    "min_flight_V",
    "min_ground_V",
)


class AuditRecorder:
    """Collects hard-fail redline assertions and non-blocking observed_only records."""

    def __init__(self) -> None:
        self.assertions: list[dict[str, Any]] = []
        self.failed_assertions: list[dict[str, Any]] = []
        self.observed_only: dict[str, Any] = {
            "static_audit_warnings": [],
            "dr_scale_overrides": [],
            "oracle_runs": [],
            "climb_observed": [],
            "obstacle_observed": [],
        }

    def record(self, assertion_id: str, passed: bool, summary: str, evidence: Any = None) -> bool:
        entry = {
            "id": assertion_id,
            "status": "PASS" if passed else "FAIL",
            "summary": summary,
            "evidence": evidence,
        }
        self.assertions.append(entry)
        if not passed:
            self.failed_assertions.append(entry)
        return passed

    def warn(self, code: str, file_path: str, detail: str) -> None:
        self.observed_only["static_audit_warnings"].append(
            {"code": code, "file": file_path, "detail": detail}
        )


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_load(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load JSON rejecting NaN/Infinity/-Infinity constants strictly."""

    def _reject_const(token: str) -> Any:
        raise ValueError(f"forbidden non-finite JSON constant: {token}")

    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw, parse_constant=_reject_const)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return None, f"expected JSON object, got {type(data).__name__}"
    return data, None


def _df_avail_gib(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024.0 ** 3), 3)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _rel_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _is_zero_numeric(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_zero_numeric(node.operand)
    return False


def _node_mentions_attr(node: ast.AST, name: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == name:
            return True
        if isinstance(sub, ast.Name) and sub.id == name:
            return True
    return False


def _node_mentions_base_index(slice_node: ast.AST) -> bool:
    for sub in ast.walk(slice_node):
        if isinstance(sub, ast.Attribute) and sub.attr == "base":
            return True
        if isinstance(sub, ast.Name) and sub.id == "base":
            return True
        if isinstance(sub, ast.Constant) and sub.value == "base":
            return True
    return False


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def _inside_gust_branch(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, ast.If):
            cond = ast.unparse(cur.test)
            if "gust_enabled" in cond:
                # Ensure node is in the `if` body, not the `else` body
                if any(node is s or node in ast.walk(s) for s in cur.body):
                    return True
        cur = parents.get(cur)
    return False


def _iter_scan_py_files() -> list[Path]:
    files: list[Path] = []
    self_resolved = Path(__file__).resolve()
    for base in (ROOT / "atmo_r35", R35_DIR):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            if p.resolve() == self_resolved:
                continue
            files.append(p)
    return files


def check_a1_r17_sha(rec: AuditRecorder) -> None:
    if not R17_MANIFEST.exists():
        rec.record("A1_R17_SHA", False, f"missing manifest: {_rel_str(R17_MANIFEST)}")
        return
    lines = [ln for ln in R17_MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    proc = subprocess.run(
        ["sha256sum", "-c", "--quiet", str(R17_MANIFEST)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0
    rec.record(
        "A1_R17_SHA",
        ok,
        f"R17 manifest ({len(lines)} entries) {'verified 100%' if ok else 'verification FAILED'}",
        {
            "manifest": _rel_str(R17_MANIFEST),
            "entry_count": len(lines),
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        },
    )


def check_a2_r9_hw2_sha(rec: AuditRecorder) -> None:
    evidence: dict[str, Any] = {}
    ok = True
    for label, path, expected in (
        ("r9_zip", R9_ZIP, R9_EXPECTED_SHA),
        ("hw2_json", HW2_JSON, HW2_EXPECTED_SHA),
    ):
        if not path.exists():
            evidence[label] = {"path": _rel_str(path), "exists": False, "expected": expected}
            ok = False
        else:
            actual = _sha256_file(path)
            matched = actual == expected
            evidence[label] = {
                "path": _rel_str(path),
                "exists": True,
                "actual": actual,
                "expected": expected,
                "match": matched,
            }
            if not matched:
                ok = False
    rec.record(
        "A2_R9_HW2_SHA",
        ok,
        "R9 zip and HW2.json SHA-256 match baseline" if ok else "R9 zip or HW2.json SHA-256 mismatch/missing",
        evidence,
    )


def check_a3_llvm_intact(rec: AuditRecorder) -> None:
    evidence: dict[str, Any] = {}
    ok = True
    for p in LLVM_FILES:
        if not p.exists():
            evidence[p.name] = {"path": _rel_str(p), "exists": False, "size_bytes": 0}
            ok = False
        else:
            sz = p.stat().st_size
            valid = sz > LLVM_MIN_BYTES
            evidence[p.name] = {
                "path": _rel_str(p),
                "exists": True,
                "size_bytes": sz,
                "size_mib": round(sz / (1024.0 ** 2), 2),
                "gt_100_mib": valid,
            }
            if not valid:
                ok = False
    rec.record(
        "A3_LLVM_INTACT",
        ok,
        "libLLVM.so.22.1 & 23.1 intact (>100 MiB)" if ok else "libLLVM file missing or truncated",
        evidence,
    )


def check_a4_dir_isolation(rec: AuditRecorder) -> None:
    violations: list[dict[str, str]] = []
    # 1. Symlink escape check under deliverables/r35_plan_e/
    if R35_DIR.exists():
        for p in R35_DIR.rglob("*"):
            if p.is_symlink():
                target = p.resolve()
                if not _is_relative_to(target, R35_DIR):
                    violations.append(
                        {"type": "symlink_escape", "file": _rel_str(p), "detail": f"points outside r35_plan_e -> {target}"}
                    )

    # 2. Static scan for writes to atmo_r34/ or deliverables/r34/ or deletion of libLLVM
    protected_re = re.compile(r"(atmo_r34|deliverables/r34)")
    write_methods = frozenset(
        {"write_text", "write_bytes", "mkdir", "unlink", "rmdir", "rename", "replace", "touch", "symlink_to"}
    )
    shutil_write_funcs = frozenset({"rmtree", "copy", "copy2", "copytree", "copyfile", "move"})
    os_write_funcs = frozenset({"remove", "unlink", "rmdir", "removedirs", "rename", "replace", "makedirs", "mkdir"})

    py_files = _iter_scan_py_files()
    for path in py_files:
        rel = _rel_str(path)
        try:
            src = path.read_text(encoding="utf-8")
        except Exception as exc:
            violations.append({"type": "read_error", "file": rel, "detail": str(exc)})
            continue

        # Raw text check for destructive libLLVM commands
        for idx, line in enumerate(src.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "libLLVM" in stripped and re.search(r"\b(unlink|remove|rmtree|rm\s+-|truncate|write_)\b", stripped):
                violations.append(
                    {"type": "llvm_destructive", "file": f"{rel}:{idx}", "detail": stripped[:180]}
                )

        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            violations.append({"type": "syntax_error", "file": rel, "detail": str(exc)})
            continue

        # Map simple constant path assignments like `OUT = ROOT / "deliverables/r34/..."`
        var_strings: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    seg = ast.unparse(node.value)
                    var_strings[node.targets[0].id] = seg
                except Exception:
                    pass

        def _expr_hits_protected(expr: ast.AST) -> str | None:
            txt = ast.unparse(expr)
            if protected_re.search(txt):
                return txt
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name) and sub.id in var_strings:
                    if protected_re.search(var_strings[sub.id]):
                        return f"{sub.id} ({var_strings[sub.id]})"
            return None

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            lineno = getattr(node, "lineno", 0)
            # open(..., mode)
            if isinstance(fn, ast.Name) and fn.id == "open" and node.args:
                mode = "r"
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    mode = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode = kw.value.value
                if any(ch in mode for ch in ("w", "a", "x", "+")):
                    hit = _expr_hits_protected(node.args[0])
                    if hit:
                        violations.append(
                            {"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f"open({hit}, mode={mode!r})"}
                        )
            elif isinstance(fn, ast.Attribute) and fn.attr == "open" and node.args:
                mode = "r"
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    mode = node.args[0].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode = kw.value.value
                if any(ch in mode for ch in ("w", "a", "x", "+")):
                    hit = _expr_hits_protected(fn.value)
                    if hit:
                        violations.append(
                            {"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f"{hit}.open(mode={mode!r})"}
                        )
            elif isinstance(fn, ast.Attribute) and fn.attr in write_methods:
                hit = _expr_hits_protected(fn.value)
                if hit:
                    violations.append(
                        {"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f"{hit}.{fn.attr}(...)"}
                    )
                if fn.attr in ("rename", "replace") and node.args:
                    hit2 = _expr_hits_protected(node.args[0])
                    if hit2:
                        violations.append(
                            {"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f".{fn.attr}({hit2})"}
                        )
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "shutil" and fn.attr in shutil_write_funcs:
                for arg in node.args:
                    hit = _expr_hits_protected(arg)
                    if hit and (fn.attr in ("rmtree", "move") or arg is node.args[-1]):
                        violations.append(
                            {"type": "protected_shutil", "file": f"{rel}:{lineno}", "detail": f"shutil.{fn.attr} -> {hit}"}
                        )
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "os" and fn.attr in os_write_funcs:
                for arg in node.args:
                    hit = _expr_hits_protected(arg)
                    if hit:
                        violations.append(
                            {"type": "protected_os", "file": f"{rel}:{lineno}", "detail": f"os.{fn.attr}({hit})"}
                        )
            # Detect libLLVM destructive AST calls even if variable holds filename
            if isinstance(fn, ast.Attribute) and fn.attr in ("unlink", "remove", "rmtree"):
                call_txt = ast.unparse(node)
                if "libLLVM" in call_txt:
                    violations.append(
                        {"type": "llvm_destructive", "file": f"{rel}:{lineno}", "detail": call_txt[:180]}
                    )

    ok = len(violations) == 0
    rec.record(
        "A4_DIR_ISOLATION",
        ok,
        f"scanned {len(py_files)} python files; {'zero isolation violations' if ok else f'{len(violations)} violation(s)'}",
        {"scanned_files": len(py_files), "violations": violations},
    )


def check_static_b2_no_base_force(rec: AuditRecorder) -> list[dict[str, Any]]:
    """Static AST check: no forbidden xfrc_applied[base] / qfrc_applied or bypassed _aero()."""
    violations: list[dict[str, Any]] = []
    atmo_dir = ROOT / "atmo_r35"
    py_files = sorted(p for p in atmo_dir.rglob("*.py") if "__pycache__" not in p.parts) if atmo_dir.exists() else []

    for path in py_files:
        rel = _rel_str(path)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        parents = _parent_map(tree)

        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                val = node.value
                lineno = getattr(node, "lineno", 0)
                for tgt in targets:
                    if _node_mentions_attr(tgt, "qfrc_applied"):
                        violations.append(
                            {
                                "type": "qfrc_applied_write",
                                "file": f"{rel}:{lineno}",
                                "detail": ast.unparse(node)[:180],
                            }
                        )
                    elif isinstance(tgt, ast.Subscript) and _node_mentions_attr(tgt.value, "xfrc_applied"):
                        if _node_mentions_base_index(tgt.slice):
                            if _is_zero_numeric(val):
                                if rel.endswith("multiscene/builder.py") and not _inside_gust_branch(node, parents):
                                    rec.warn(
                                        "ZERO_BEFORE_ASSERT",
                                        f"{rel}:{lineno}",
                                        "xfrc_applied[self.base, :] is zeroed BEFORE asserting xfrc_b == 0.0; prefer asserting first like plant.py.",
                                    )
                            elif _inside_gust_branch(node, parents):
                                rec.warn(
                                    "GUST_STRESS_BRANCH",
                                    f"{rel}:{lineno}",
                                    "Controlled gust_stress branch writes xfrc_applied[self.base, :3] (prohibited in obstacle_scan.py).",
                                )
                            else:
                                violations.append(
                                    {
                                        "type": "xfrc_base_nonzero_write",
                                        "file": f"{rel}:{lineno}",
                                        "detail": ast.unparse(node)[:180],
                                    }
                                )
                    elif _node_mentions_attr(tgt, "xfrc_applied") and not isinstance(tgt, ast.Subscript):
                        violations.append(
                            {
                                "type": "xfrc_applied_bulk_write",
                                "file": f"{rel}:{lineno}",
                                "detail": ast.unparse(node)[:180],
                            }
                        )

        # Ensure every mj_step call in plant.py / builder.py is preceded by self._aero()
        if rel in ("atmo_r35/plant.py", "atmo_r35/multiscene/builder.py"):
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    body_txt = ast.unparse(node)
                    if "mj_step(" in body_txt and "self._aero()" not in body_txt:
                        violations.append(
                            {
                                "type": "aero_bypass",
                                "file": f"{rel}:{node.lineno}",
                                "detail": f"function {node.name} calls mj_step without calling self._aero()",
                            }
                        )

    return violations


def check_static_r7_avionics(rec: AuditRecorder) -> None:
    """Static AST audit of avionics controllers for forbidden ground-truth reads."""
    violations: list[dict[str, Any]] = []
    avionics_dir = ROOT / "atmo_r35/avionics"
    checked_files: list[str] = []

    if not avionics_dir.exists():
        rec.record("STATIC_R7_AVIONICS_TRUTH_FREE", False, "missing atmo_r35/avionics directory")
        return

    # 1. Check stm32_node.py, jetson_node.py, link.py strictly for truth attribute/subscript reads
    for fname in ("stm32_node.py", "jetson_node.py", "link.py"):
        p = avionics_dir / fname
        if not p.exists():
            continue
        rel = _rel_str(p)
        checked_files.append(rel)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", 0)
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_AVIONICS_ATTRS:
                violations.append(
                    {"type": "truth_attr", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]}
                )
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value in FORBIDDEN_AVIONICS_ATTRS:
                violations.append(
                    {"type": "truth_subscript", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]}
                )

    # 2. Check sensors.py AvionicsSensorFrame dataclass schema fields
    sensors_py = avionics_dir / "sensors.py"
    if sensors_py.exists():
        rel = _rel_str(sensors_py)
        checked_files.append(rel)
        tree = ast.parse(sensors_py.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "AvionicsSensorFrame":
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        if stmt.target.id in FORBIDDEN_SENSOR_FIELDS:
                            violations.append(
                                {
                                    "type": "sensor_schema_leak",
                                    "file": f"{rel}:{stmt.lineno}",
                                    "detail": f"AvionicsSensorFrame exposes forbidden field {stmt.target.id!r}",
                                }
                            )

    # 3. Non-blocking check on controllers.py oracle metadata honesty
    ctrl_py = ROOT / "atmo_r35/controllers.py"
    if ctrl_py.exists():
        src = ctrl_py.read_text(encoding="utf-8")
        if "heading_yaw_terms(plant)" in src and ("self.oracle = len(self.oracle_signals) > 0" in src):
            rec.warn(
                "ORACLE_TAG_DISCLOSURE",
                _rel_str(ctrl_py),
                "FreeTiltPosPropController / DynamicSurgeWallController(fly_touch=True) call heading_yaw_terms(plant) reading d.xmat & d.qvel[3:6] even when oracle=False.",
            )

    # 4. Known non-redline code warnings worth surfacing to coordinator
    link_py = avionics_dir / "link.py"
    if link_py.exists():
        src = link_py.read_text(encoding="utf-8")
        if "s2j_delay_ms_p50=_pct(self.j2s_delays_ms" in src:
            rec.warn(
                "LINK_STATS_COPY_BUG",
                _rel_str(link_py),
                "LinkStats.summary() reports s2j_delay_ms_* using self.j2s_delays_ms instead of self.s2j_delays_ms.",
            )

    ok = len(violations) == 0
    rec.record(
        "STATIC_R7_AVIONICS_TRUTH_FREE",
        ok,
        f"checked {len(checked_files)} avionics modules; {'zero truth leaks' if ok else f'{len(violations)} truth leak(s)'}",
        {"checked_files": checked_files, "violations": violations},
    )


def _discover_runs() -> list[tuple[Path, dict[str, Any] | None, str | None]]:
    if not RUNS_DIR.exists():
        return []
    out: list[tuple[Path, dict[str, Any] | None, str | None]] = []
    for d in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        sp = d / "summary.json"
        if not sp.exists():
            out.append((d, None, "missing summary.json"))
        else:
            data, err = _strict_json_load(sp)
            out.append((d, data, err))
    return out


def _is_climb_run(run_dir: Path, summary: dict[str, Any]) -> bool:
    if run_dir.name.startswith("climb_"):
        return True
    if "four_wheel_wall" in summary or summary.get("wall_load_source") == "wall_0_only":
        return True
    return False


def _is_obstacle_run(run_dir: Path, summary: dict[str, Any]) -> bool:
    if run_dir.name.startswith("obs_"):
        return True
    if "x_goal_m" in summary and "goal_ok" in summary:
        return True
    return False


def _is_nominal_main_run(summary: dict[str, Any]) -> bool:
    lvl = summary.get("level")
    return lvl is None or str(lvl) == "nominal"


def check_b_runs(rec: AuditRecorder, static_b2_violations: list[dict[str, Any]]) -> dict[str, Path]:
    """Validate B1-B5 across all runs/*/summary.json and raw.csv.gz. Returns {run_name: raw_csv_path}."""
    runs = _discover_runs()
    run_csv_map: dict[str, Path] = {}

    if not runs:
        msg = f"no run directories found under {_rel_str(RUNS_DIR)}"
        rec.record("B1_DT_1200HZ", False, msg)
        rec.record("B2_NO_BASE_FORCE", False, msg, {"static_violations": static_b2_violations})
        rec.record("B3_REAL_GRAVITY_SCALES", False, msg)
        rec.record("B4_FINITE_DATA", False, msg)
        rec.record("B5_WALL_LOAD_SCOPE", False, msg)
        rec.record("D1_CORE_METRICS_SCHEMA", False, msg)
        return run_csv_map

    b1_errs: list[str] = []
    b2_errs: list[str] = [f"STATIC: {v['file']} {v['type']}: {v['detail']}" for v in static_b2_violations]
    b3_errs: list[str] = []
    b4_errs: list[str] = []
    b5_errs: list[str] = []
    d1_errs: list[str] = []
    climb_count = 0
    obs_count = 0

    for run_dir, summary, load_err in runs:
        name = run_dir.name
        if summary is None:
            err = f"{name}: {load_err}"
            b1_errs.append(err)
            b2_errs.append(err)
            b3_errs.append(err)
            b4_errs.append(f"{name}/summary.json: {load_err}")
            d1_errs.append(err)
            continue

        # Record oracle disclosure (non-blocking)
        if bool(summary.get("oracle", False)):
            rec.observed_only["oracle_runs"].append(
                {
                    "run": name,
                    "oracle": True,
                    "oracle_signals": summary.get("oracle_signals", []),
                }
            )

        # B1: dt == 1/1200, physics_hz == 1200, nq == 27, nu == 16
        missing_b1 = [k for k in ("dt_sub", "physics_hz", "nq", "nu") if k not in summary]
        if missing_b1:
            b1_errs.append(f"{name}: missing fields {missing_b1}")
        else:
            try:
                dt_ok = abs(float(summary["dt_sub"]) - (1.0 / 1200.0)) < 1e-12
                hz_ok = int(summary["physics_hz"]) == 1200
                nq_ok = int(summary["nq"]) == 27
                nu_ok = int(summary["nu"]) == 16
                if not (dt_ok and hz_ok and nq_ok and nu_ok):
                    b1_errs.append(
                        f"{name}: dt_sub={summary['dt_sub']}, physics_hz={summary['physics_hz']}, nq={summary['nq']}, nu={summary['nu']}"
                    )
            except Exception as exc:
                b1_errs.append(f"{name}: invalid B1 numeric field ({exc})")

        # B2: max_abs_xfrc_base == 0.0 and max_abs_qfrc_applied == 0.0
        missing_b2 = [k for k in ("max_abs_xfrc_base", "max_abs_qfrc_applied") if k not in summary]
        if missing_b2:
            b2_errs.append(f"{name}: missing fields {missing_b2}")
        else:
            xb = float(summary["max_abs_xfrc_base"])
            qa = float(summary["max_abs_qfrc_applied"])
            if xb != 0.0 or qa != 0.0:
                b2_errs.append(f"{name}: max_abs_xfrc_base={xb}, max_abs_qfrc_applied={qa}")

        # B3: real gravity & unit scales on nominal/main runs; real gravity on DR runs
        missing_b3 = [k for k in ("gravity_proxy", "gravity_vec", "mass_scale", "thrust_scale", "friction_scale") if k not in summary]
        if missing_b3:
            b3_errs.append(f"{name}: missing fields {missing_b3}")
        else:
            gp = summary["gravity_proxy"]
            gvec = summary["gravity_vec"]
            ms = float(summary["mass_scale"])
            ts = float(summary["thrust_scale"])
            fs = float(summary["friction_scale"])
            if gp is not False:
                b3_errs.append(f"{name}: gravity_proxy={gp!r} (must be False)")
            if not (isinstance(gvec, list) and len(gvec) == 3 and max(abs(float(a) - b) for a, b in zip(gvec, (0.0, 0.0, -9.81))) < 1e-9):
                b3_errs.append(f"{name}: gravity_vec={gvec!r} (must be [0, 0, -9.81])")
            if _is_nominal_main_run(summary):
                if not (ms == 1.0 and ts == 1.0 and fs == 1.0):
                    b3_errs.append(f"{name}: nominal run scales mass={ms}, thrust={ts}, friction={fs} (must all be 1.0)")
            else:
                if not (ms == 1.0 and ts == 1.0 and fs == 1.0):
                    rec.observed_only["dr_scale_overrides"].append(
                        {"run": name, "level": summary.get("level"), "mass_scale": ms, "thrust_scale": ts, "friction_scale": fs}
                    )

        # B4: raw.csv.gz finite values & strict monotonic t_s
        raw_path = run_dir / "raw.csv.gz"
        if not raw_path.exists():
            b4_errs.append(f"{name}: missing raw.csv.gz")
        else:
            run_csv_map[name] = raw_path
            err_csv = _validate_raw_csv(name, raw_path)
            if err_csv is not None:
                b4_errs.append(err_csv)

        # B5 & D1: climb vs obstacle schema
        if _is_climb_run(run_dir, summary):
            climb_count += 1
            if summary.get("wall_load_source") != "wall_0_only":
                b5_errs.append(f"{name}: wall_load_source={summary.get('wall_load_source')!r} (expected 'wall_0_only')")
            _check_climb_schema(name, summary, d1_errs)
            _collect_climb_observed(name, summary, rec)
        elif _is_obstacle_run(run_dir, summary):
            obs_count += 1
            _check_obstacle_schema(name, summary, d1_errs)
            _collect_obstacle_observed(name, summary, rec)
        else:
            d1_errs.append(f"{name}: unable to classify as climb or obstacle run (missing four_wheel_wall / x_goal_m)")

    if climb_count == 0:
        b5_errs.append("no climb runs found to verify wall_load_source == 'wall_0_only'")

    rec.record("B1_DT_1200HZ", len(b1_errs) == 0, f"checked {len(runs)} runs" + ("" if not b1_errs else f"; {len(b1_errs)} issue(s)"), {"errors": b1_errs})
    rec.record("B2_NO_BASE_FORCE", len(b2_errs) == 0, f"checked {len(runs)} runs + static AST" + ("" if not b2_errs else f"; {len(b2_errs)} issue(s)"), {"errors": b2_errs})
    rec.record("B3_REAL_GRAVITY_SCALES", len(b3_errs) == 0, f"checked {len(runs)} runs" + ("" if not b3_errs else f"; {len(b3_errs)} issue(s)"), {"errors": b3_errs})
    rec.record("B4_FINITE_DATA", len(b4_errs) == 0, f"checked {len(runs)} runs (JSON + raw.csv.gz)" + ("" if not b4_errs else f"; {len(b4_errs)} issue(s)"), {"errors": b4_errs})
    rec.record("B5_WALL_LOAD_SCOPE", len(b5_errs) == 0, f"checked {climb_count} climb run(s)" + ("" if not b5_errs else f"; {len(b5_errs)} issue(s)"), {"climb_runs": climb_count, "errors": b5_errs})
    rec.record(
        "D1_CORE_METRICS_SCHEMA",
        len(d1_errs) == 0,
        f"climb={climb_count}, obstacle={obs_count}" + ("" if not d1_errs else f"; {len(d1_errs)} issue(s)"),
        {"climb_runs": climb_count, "obstacle_runs": obs_count, "errors": d1_errs},
    )
    return run_csv_map


def _validate_raw_csv(run_name: str, csv_path: Path) -> str | None:
    try:
        with gzip.open(csv_path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return f"{run_name}: raw.csv.gz empty header"
            if "t_s" not in header:
                return f"{run_name}: raw.csv.gz missing required 't_s' column (cols={header})"
            t_idx = header.index("t_s")
            num_indices = [i for i, col in enumerate(header) if col not in NON_NUMERIC_CSV_COLS]
            prev_t = -math.inf
            rows = 0
            for line_no, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    return f"{run_name}: raw.csv.gz line {line_no} has {len(row)} cols, expected {len(header)}"
                try:
                    t_val = float(row[t_idx])
                except ValueError:
                    return f"{run_name}: raw.csv.gz line {line_no} non-numeric t_s={row[t_idx]!r}"
                if not math.isfinite(t_val):
                    return f"{run_name}: raw.csv.gz line {line_no} non-finite t_s={row[t_idx]!r}"
                if t_val <= prev_t:
                    return f"{run_name}: raw.csv.gz line {line_no} t_s not strictly increasing ({prev_t} -> {t_val})"
                prev_t = t_val
                for i in num_indices:
                    raw_val = row[i]
                    try:
                        v = float(raw_val)
                    except ValueError:
                        return f"{run_name}: raw.csv.gz line {line_no} col '{header[i]}' non-numeric value {raw_val!r}"
                    if not math.isfinite(v):
                        return f"{run_name}: raw.csv.gz line {line_no} col '{header[i]}' non-finite value {raw_val!r}"
                rows += 1
            if rows == 0:
                return f"{run_name}: raw.csv.gz has 0 data rows"
    except Exception as exc:
        return f"{run_name}: raw.csv.gz read error ({type(exc).__name__}: {exc})"
    return None


def _check_climb_schema(name: str, s: dict[str, Any], errs: list[str]) -> None:
    req_top = (
        "four_wheel_wall",
        "ds_base_m",
        "ds_com_m",
        "dz_com_m",
        "max_climb_height",
        "pct_no_ground_contact",
        "pct_no_nonwheel_contact",
    )
    missing = [k for k in req_top if k not in s]
    if missing:
        errs.append(f"{name} (climb): missing top-level fields {missing}")
    fww = s.get("four_wheel_wall")
    if isinstance(fww, dict):
        for tier in CLIMB_TIERS:
            t_obj = fww.get(tier)
            if not isinstance(t_obj, dict):
                errs.append(f"{name} (climb): four_wheel_wall missing tier '{tier}'")
                continue
            miss_t = [k for k in ("longest_4w_wall_s", "total_4w_wall_s") if k not in t_obj]
            if miss_t:
                errs.append(f"{name} (climb): four_wheel_wall.{tier} missing {miss_t}")
    elif "four_wheel_wall" in s:
        errs.append(f"{name} (climb): four_wheel_wall must be an object")


def _check_obstacle_schema(name: str, s: dict[str, Any], errs: list[str]) -> None:
    missing = [k for k in OBSTACLE_REQUIRED_KEYS if k not in s]
    if missing:
        errs.append(f"{name} (obstacle): missing required fields {missing}")


def _collect_climb_observed(name: str, s: dict[str, Any], rec: AuditRecorder) -> None:
    obs = s.get("observed_only") if isinstance(s.get("observed_only"), dict) else {}
    rec.observed_only["climb_observed"].append(
        {
            "run": name,
            "strict_10s_pass": obs.get("strict_10s_pass"),
            "peak_head_err_deg": obs.get("peak_head_err_deg", s.get("peak_head_err_deg")),
            "peak_roll_err_deg": obs.get("peak_roll_err_deg", s.get("peak_roll_err_deg")),
            "max_rollback_m": obs.get("max_rollback_m", s.get("max_rollback_m")),
            "v_early_mps": obs.get("v_early_mps", s.get("v_early_mps")),
            "v_mid_mps": obs.get("v_mid_mps", s.get("v_mid_mps")),
            "v_late_mps": obs.get("v_late_mps", s.get("v_late_mps")),
            "late_mid_ratio": obs.get("late_mid_ratio", s.get("late_mid_ratio")),
            "motor_gt_65A_warning": obs.get("motor_gt_65A_warning"),
            "esc_conservative_warning": obs.get("esc_conservative_warning"),
        }
    )


def _collect_obstacle_observed(name: str, s: dict[str, Any], rec: AuditRecorder) -> None:
    obs = s.get("observed_only") if isinstance(s.get("observed_only"), dict) else {}
    rec.observed_only["obstacle_observed"].append(
        {
            "run": name,
            "level": s.get("level"),
            "goal_ok": s.get("goal_ok"),
            "no_flip": s.get("no_flip"),
            "nonwheel_events": s.get("nonwheel_events"),
            "esc_gt_65A_warning": obs.get("esc_gt_65A_warning"),
            "motor_gt_65A_warning": obs.get("motor_gt_65A_warning"),
            "strict_pass": s.get("strict_pass"),
        }
    )


def _extract_video_entries(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    vids = meta.get("videos")
    if isinstance(vids, dict):
        return {k: v for k, v in vids.items() if isinstance(v, dict)}
    return {}


def _resolve_video_path(key: str, entry: dict[str, Any]) -> Path:
    vp = entry.get("video_path")
    if isinstance(vp, str) and vp.strip():
        p = Path(vp)
        return p if p.is_absolute() else (ROOT / p)
    default_name = "r35_wall_climb_2x2.mp4" if key == "wall_climb" else "r35_obstacle_2x2.mp4"
    return VIDEOS_DIR / default_name


def check_c_videos(rec: AuditRecorder, run_csv_map: dict[str, Path]) -> None:
    """Validate C1-C5 video deliverables, ffprobe metadata, zero-diff isolation, frame parity, tmp cleanup."""
    wall_mp4 = VIDEOS_DIR / "r35_wall_climb_2x2.mp4"
    obs_mp4 = VIDEOS_DIR / "r35_obstacle_2x2.mp4"
    meta_path = VIDEOS_DIR / "video_meta.json"

    # C5: temporary dir cleaned
    tmp_exists = TMP_VIDEO_DIR.exists()
    rec.record(
        "C5_TMP_CLEANED",
        not tmp_exists,
        f"{TMP_VIDEO_DIR} {'absent (clean)' if not tmp_exists else 'STILL EXISTS (residual temp files)'}",
        {"tmp_dir": str(TMP_VIDEO_DIR), "exists": tmp_exists},
    )

    # C1: files exist, total mp4 size <= 5 MiB, SHA-256 parity with video_meta.json
    c1_errs: list[str] = []
    for p in (wall_mp4, obs_mp4, meta_path):
        if not p.exists():
            c1_errs.append(f"missing {_rel_str(p)}")

    meta: dict[str, Any] | None = None
    if meta_path.exists():
        meta, m_err = _strict_json_load(meta_path)
        if m_err is not None:
            c1_errs.append(f"invalid video_meta.json: {m_err}")

    total_mp4_bytes = 0
    for p in (wall_mp4, obs_mp4):
        if p.exists():
            total_mp4_bytes += p.stat().st_size
    meta_bytes = meta_path.stat().st_size if meta_path.exists() else 0
    rec.observed_only["video_total_with_meta_mib"] = round((total_mp4_bytes + meta_bytes) / (1024.0 ** 2), 4)
    rec.observed_only["video_total_mp4_mib"] = round(total_mp4_bytes / (1024.0 ** 2), 4)

    if total_mp4_bytes > MAX_TOTAL_VIDEO_BYTES:
        c1_errs.append(f"total MP4 bytes {total_mp4_bytes} > limit {MAX_TOTAL_VIDEO_BYTES} (5 MiB)")

    entries = _extract_video_entries(meta) if meta else {}
    if meta is not None:
        for req_k in ("wall_climb", "obstacle"):
            if req_k not in entries:
                c1_errs.append(f"video_meta.json missing videos.{req_k}")
                continue
            ent = entries[req_k]
            vp = _resolve_video_path(req_k, ent)
            if not vp.exists():
                c1_errs.append(f"videos.{req_k} video_path missing: {_rel_str(vp)}")
                continue
            actual_sz = vp.stat().st_size
            actual_sha = _sha256_file(vp)
            if "video_bytes" in ent and int(ent["video_bytes"]) != actual_sz:
                c1_errs.append(f"videos.{req_k} video_bytes mismatch: meta={ent['video_bytes']} vs actual={actual_sz}")
            if "video_sha256" not in ent:
                c1_errs.append(f"videos.{req_k} missing video_sha256")
            elif str(ent["video_sha256"]) != actual_sha:
                c1_errs.append(f"videos.{req_k} video_sha256 mismatch: meta={ent['video_sha256']} vs actual={actual_sha}")

    rec.record(
        "C1_VIDEO_EXISTS_SIZE",
        len(c1_errs) == 0,
        f"total_mp4={total_mp4_bytes / (1024.0 ** 2):.3f} MiB (limit 5.0 MiB)" + ("" if not c1_errs else f"; {len(c1_errs)} issue(s)"),
        {
            "total_mp4_bytes": total_mp4_bytes,
            "video_meta_bytes": meta_bytes,
            "errors": c1_errs,
        },
    )

    if meta is None or not entries:
        msg = "cannot verify without valid video_meta.json containing videos.wall_climb and videos.obstacle"
        rec.record("C2_FFPROBE_VALID", False, msg)
        rec.record("C3_ZERO_DIFF_ISOLATION", False, msg)
        rec.record("C4_FRAME_PARITY", False, msg)
        return

    # C2: ffprobe validation
    c2_errs: list[str] = []
    c2_info: dict[str, Any] = {}
    for key in ("wall_climb", "obstacle"):
        ent = entries.get(key)
        if not ent:
            c2_errs.append(f"missing videos.{key}")
            continue
        vp = _resolve_video_path(key, ent)
        if not vp.exists():
            c2_errs.append(f"{key}: missing {_rel_str(vp)}")
            continue
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,nb_frames,nb_read_frames,r_frame_rate",
                "-of",
                "json",
                str(vp),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            c2_errs.append(f"{key}: ffprobe failed ({proc.stderr.strip()})")
            continue
        try:
            probe = json.loads(proc.stdout)
            stream = probe["streams"][0]
        except Exception as exc:
            c2_errs.append(f"{key}: invalid ffprobe JSON ({exc})")
            continue
        c2_info[key] = stream
        nb_frames_raw = stream.get("nb_frames")
        nb_frames = int(nb_frames_raw) if str(nb_frames_raw).isdigit() else int(stream.get("nb_read_frames", -1))
        if stream.get("codec_name") != "h264":
            c2_errs.append(f"{key}: codec_name={stream.get('codec_name')!r} (expected 'h264')")
        if stream.get("pix_fmt") != "yuv420p":
            c2_errs.append(f"{key}: pix_fmt={stream.get('pix_fmt')!r} (expected 'yuv420p')")
        if int(stream.get("width", -1)) != 768 or int(stream.get("height", -1)) != 432:
            c2_errs.append(f"{key}: size={stream.get('width')}x{stream.get('height')} (expected 768x432)")
        if "total_frames" not in ent:
            c2_errs.append(f"{key}: video_meta missing total_frames")
        elif nb_frames != int(ent["total_frames"]):
            c2_errs.append(f"{key}: nb_frames={nb_frames} != meta.total_frames={ent['total_frames']}")
        if "fps_rational" not in ent:
            c2_errs.append(f"{key}: video_meta missing fps_rational")
        elif str(stream.get("r_frame_rate")) != str(ent["fps_rational"]):
            c2_errs.append(f"{key}: r_frame_rate={stream.get('r_frame_rate')!r} != meta.fps_rational={ent['fps_rational']!r}")

    rec.record("C2_FFPROBE_VALID", len(c2_errs) == 0, "ffprobe checks passed" if not c2_errs else f"{len(c2_errs)} issue(s)", {"streams": c2_info, "errors": c2_errs})

    # C3: recording_on_vs_off zero-diff isolation
    c3_errs: list[str] = []
    if meta.get("all_zero_diff_pass") is not True:
        c3_errs.append(f"top-level all_zero_diff_pass={meta.get('all_zero_diff_pass')!r} (expected True)")
    for key in ("wall_climb", "obstacle"):
        ent = entries.get(key)
        if not ent:
            continue
        zd = ent.get("recording_on_vs_off_zero_diff")
        if not isinstance(zd, dict):
            c3_errs.append(f"{key}: missing recording_on_vs_off_zero_diff")
            continue
        # Support either video-level dict with max_abs_diff or per-panel dict mapping
        if "max_abs_diff" in zd:
            mad = float(zd["max_abs_diff"])
            if not (math.isfinite(mad) and mad < 1e-12):
                c3_errs.append(f"{key}: max_abs_diff={mad} (>= 1e-12)")
            if "full_1200hz_sha256_match" in zd and zd["full_1200hz_sha256_match"] is not True:
                c3_errs.append(f"{key}: full_1200hz_sha256_match={zd['full_1200hz_sha256_match']!r}")
        else:
            panels_zd = zd.get("panels") if isinstance(zd.get("panels"), dict) else zd
            if not isinstance(panels_zd, dict) or not panels_zd:
                c3_errs.append(f"{key}: recording_on_vs_off_zero_diff has no max_abs_diff or panels")
            else:
                for pkey, pzd in panels_zd.items():
                    if not isinstance(pzd, dict) or "max_abs_diff" not in pzd:
                        c3_errs.append(f"{key}.{pkey}: missing max_abs_diff")
                        continue
                    mad = float(pzd["max_abs_diff"])
                    if not (math.isfinite(mad) and mad < 1e-12):
                        c3_errs.append(f"{key}.{pkey}: max_abs_diff={mad} (>= 1e-12)")
                    if "full_1200hz_sha256_match" in pzd and pzd["full_1200hz_sha256_match"] is not True:
                        c3_errs.append(f"{key}.{pkey}: full_1200hz_sha256_match={pzd['full_1200hz_sha256_match']!r}")
        # Also verify panel_specs nested recording_on_vs_off_zero_diff if present
        for pi, ps in enumerate(ent.get("panel_specs") or []):
            if isinstance(ps, dict) and isinstance(ps.get("recording_on_vs_off_zero_diff"), dict):
                pzd = ps["recording_on_vs_off_zero_diff"]
                if "max_abs_diff" in pzd and float(pzd["max_abs_diff"]) >= 1e-12:
                    c3_errs.append(f"{key}.panel_specs[{pi}]: max_abs_diff={pzd['max_abs_diff']} (>= 1e-12)")
                if "full_1200hz_sha256_match" in pzd and pzd["full_1200hz_sha256_match"] is not True:
                    c3_errs.append(f"{key}.panel_specs[{pi}]: full_1200hz_sha256_match={pzd['full_1200hz_sha256_match']!r}")

    rec.record("C3_ZERO_DIFF_ISOLATION", len(c3_errs) == 0, "zero-diff isolation verified" if not c3_errs else f"{len(c3_errs)} issue(s)", {"errors": c3_errs})

    # C4: frame parity sampling (fi=0, mid, end, plus event frames)
    c4_errs: list[str] = []
    checked_samples = 0
    for key in ("wall_climb", "obstacle"):
        ent = entries.get(key)
        if not ent:
            continue
        frames = ent.get("frames")
        pspecs = ent.get("panel_specs")
        if not isinstance(frames, list) or not frames:
            c4_errs.append(f"{key}: missing or empty 'frames' list")
            continue
        if not isinstance(pspecs, list) or not pspecs:
            c4_errs.append(f"{key}: missing or empty 'panel_specs' list")
            continue

        # Select fi=0, mid, end, and up to 3 event frames
        sample_idxs = sorted({0, len(frames) // 2, len(frames) - 1})
        extra = []
        for i, fr in enumerate(frames):
            if i in sample_idxs:
                continue
            if isinstance(fr, dict) and (fr.get("event") or any(isinstance(p, dict) and p.get("event") for p in (fr.get("panels") or []))):
                extra.append(i)
                if len(extra) >= 3:
                    break
        sample_idxs = sorted(set(sample_idxs + extra))

        # Load referenced CSVs once per panel
        panel_csv_cache: dict[int, tuple[list[dict[str, float]] | None, str | None]] = {}
        for pi, ps in enumerate(pspecs):
            if not isinstance(ps, dict):
                panel_csv_cache[pi] = (None, f"panel_specs[{pi}] not dict")
                continue
            csv_path = _resolve_panel_csv(ps, run_csv_map)
            if csv_path is None or not csv_path.exists():
                panel_csv_cache[pi] = (None, f"cannot locate raw.csv.gz for {key}.panel_specs[{pi}] (keys={sorted(ps.keys())})")
                continue
            panel_csv_cache[pi] = _load_csv_for_parity(csv_path)

        for fi in sample_idxs:
            fr = frames[fi]
            if not isinstance(fr, dict):
                c4_errs.append(f"{key}.frames[{fi}]: not an object")
                continue
            ft = fr.get("t_s")
            panels_fr = fr.get("panels")
            if not isinstance(panels_fr, list):
                c4_errs.append(f"{key}.frames[{fi}]: missing 'panels' list")
                continue
            for pi, pfr in enumerate(panels_fr):
                if not isinstance(pfr, dict):
                    continue
                rows, err = panel_csv_cache.get(pi, (None, f"missing panel_specs[{pi}]"))
                if rows is None:
                    c4_errs.append(f"{key}.frames[{fi}].panels[{pi}]: {err}")
                    continue
                t_q = float(pfr.get("t_s", ft if ft is not None else -1.0))
                if t_q < 0.0:
                    c4_errs.append(f"{key}.frames[{fi}].panels[{pi}]: missing t_s")
                    continue
                nearest = min(rows, key=lambda r: abs(r["t_s"] - t_q))
                if abs(nearest["t_s"] - t_q) > 0.01:
                    c4_errs.append(f"{key}.frames[{fi}].panels[{pi}]: nearest CSV t_s={nearest['t_s']} too far from frame t_s={t_q}")
                    continue
                checked_samples += 1
                for fkey, ckeys in (
                    ("s_T_m", ("s_T_m", "s_T")),
                    ("s_T", ("s_T_m", "s_T")),
                    ("x", ("x", "x_m")),
                    ("x_m", ("x", "x_m")),
                ):
                    if fkey in pfr:
                        matched_ck = next((c for c in ckeys if c in nearest), None)
                        if matched_ck is not None:
                            diff = abs(float(pfr[fkey]) - nearest[matched_ck])
                            if diff > 1e-3:
                                c4_errs.append(
                                    f"{key}.frames[{fi}].panels[{pi}]: {fkey}={pfr[fkey]} vs csv.{matched_ck}={nearest[matched_ck]} (diff={diff:.5f} > 1e-3)"
                                )
                if "wall_loads_N" in pfr and isinstance(pfr["wall_loads_N"], list) and len(pfr["wall_loads_N"]) == 4:
                    wl_cols = ("L_FL_N", "L_FR_N", "L_RR_N", "L_RL_N")
                    if all(c in nearest for c in wl_cols):
                        for wi, col in enumerate(wl_cols):
                            diff = abs(float(pfr["wall_loads_N"][wi]) - nearest[col])
                            if diff > 1e-3:
                                c4_errs.append(
                                    f"{key}.frames[{fi}].panels[{pi}]: wall_loads_N[{wi}]={pfr['wall_loads_N'][wi]} vs csv.{col}={nearest[col]} (diff={diff:.5f} > 1e-3)"
                                )

    rec.record(
        "C4_FRAME_PARITY",
        len(c4_errs) == 0 and checked_samples > 0,
        f"verified {checked_samples} sampled panel-frames" + ("" if not c4_errs else f"; {len(c4_errs)} issue(s)"),
        {"checked_samples": checked_samples, "errors": c4_errs},
    )


def _resolve_panel_csv(ps: dict[str, Any], run_csv_map: dict[str, Path]) -> Path | None:
    for path_key in ("raw_csv_path", "raw_gz_path", "csv_path"):
        val = ps.get(path_key)
        if isinstance(val, str) and val.strip():
            p = Path(val)
            p = p if p.is_absolute() else (ROOT / p)
            if p.exists():
                return p
    for id_key in ("run_dir", "run_id", "case_id"):
        val = ps.get(id_key)
        if not isinstance(val, str) or not val.strip():
            continue
        p = Path(val)
        if p.name in run_csv_map:
            return run_csv_map[p.name]
        for candidate in (val, f"climb_{val}", f"obs_{val}"):
            if candidate in run_csv_map:
                return run_csv_map[candidate]
        cand_file = (p if p.is_absolute() else (ROOT / p)) / "raw.csv.gz"
        if cand_file.exists():
            return cand_file
        cand_file2 = RUNS_DIR / val / "raw.csv.gz"
        if cand_file2.exists():
            return cand_file2
    return None


def _load_csv_for_parity(csv_path: Path) -> tuple[list[dict[str, float]] | None, str | None]:
    wanted = ("t_s", "s_T_m", "s_T", "x", "x_m", "L_FL_N", "L_FR_N", "L_RR_N", "L_RL_N")
    rows: list[dict[str, float]] = []
    try:
        with gzip.open(csv_path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "t_s" not in reader.fieldnames:
                return None, f"{_rel_str(csv_path)} missing t_s"
            cols = [c for c in wanted if c in reader.fieldnames]
            for r in reader:
                rows.append({c: float(r[c]) for c in cols})
    except Exception as exc:
        return None, f"{_rel_str(csv_path)} read error: {exc}"
    return rows, None


def main() -> int:
    parser = argparse.ArgumentParser(description="R35 Plan E independent audit verifier")
    parser.add_argument(
        "--self-check-only",
        action="store_true",
        help="Run only A1-A4 and static redline scans (no runs/videos required).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for JSON report (default: audit_report.json in full mode).",
    )
    args = parser.parse_args()

    rec = AuditRecorder()
    rec.observed_only["df_avail_gib"] = _df_avail_gib(ROOT)

    # Phase A + static redline scans (always run)
    check_a1_r17_sha(rec)
    check_a2_r9_hw2_sha(rec)
    check_a3_llvm_intact(rec)
    check_a4_dir_isolation(rec)
    static_b2_violations = check_static_b2_no_base_force(rec)
    check_static_r7_avionics(rec)

    if args.self_check_only:
        rec.record(
            "STATIC_B2_NO_BASE_FORCE",
            len(static_b2_violations) == 0,
            "zero forbidden static base/qfrc force writes" if not static_b2_violations else f"{len(static_b2_violations)} violation(s)",
            {"violations": static_b2_violations},
        )
        mode = "self_check_only"
    else:
        run_csv_map = check_b_runs(rec, static_b2_violations)
        check_c_videos(rec, run_csv_map)
        mode = "full"

    overall_pass = len(rec.failed_assertions) == 0
    report = {
        "schema_version": "r35-audit-report-v1",
        "mode": mode,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "overall_status": "PASS" if overall_pass else "FAIL",
        "passed_count": sum(1 for a in rec.assertions if a["status"] == "PASS"),
        "failed_count": len(rec.failed_assertions),
        "assertions": rec.assertions,
        "failed_assertions": rec.failed_assertions,
        "observed_only": rec.observed_only,
    }

    out_path = args.out if args.out is not None else (None if args.self_check_only else DEFAULT_REPORT_PATH)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    # Concise stdout summary
    print(f"=== R35 Plan E Independent Audit ({mode}) : {report['overall_status']} ===")
    for a in rec.assertions:
        print(f"  [{a['status']}] {a['id']}: {a['summary']}")
    if rec.observed_only["static_audit_warnings"]:
        print(f"  [INFO] static_audit_warnings: {len(rec.observed_only['static_audit_warnings'])}")
        for w in rec.observed_only["static_audit_warnings"]:
            print(f"    - ({w['code']}) {w['file']}: {w['detail']}")
    print(f"  [RECORD] df_avail_gib={rec.observed_only['df_avail_gib']} (historical 26 GiB gate relaxed)")
    if out_path is not None:
        print(f"  [REPORT] {_rel_str(out_path)}")

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
