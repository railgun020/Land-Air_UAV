#!/usr/bin/env python3
"""Independent automated audit & verification script for R36.

Implements tiered assertions (PASS / FAIL / WARN + observed_only) defined in
`deliverables/r36/audit/audit_plan.md`:
  - Group A: Baseline integrity, directory isolation (SHA-256 snapshot diff),
             venv sanity, and static AST leak/truth/seed checks.
  - Group B: 1200 Hz physics reality & completeness for Track A (dyn_avoid) and
             Track B (rl_harsh, incl. R35 held-out 12-case parity), RL artifacts,
             and research report/source verification.
  - Group C: Dual 2x2 MP4 video ffprobe validation, zero-bias recording check,
             frame extraction QC artifacts, and /dev/shm/r36_vid_tmp cleanup.
  - Group D: Honesty & limitation disclosure checks on Track A / Track B reports.

Modes:
  --mode precheck : Baseline integrity, LLVM, initial protected-dir snapshot
                    (written if missing, or forced via --save-baseline), venv
                    check, and static AST scan on any existing atmo_r36 code.
  --mode full     : Full end-to-end R36 acceptance audit against baseline
                    snapshot, writes `deliverables/r36/audit/audit_report.json`.

Exit codes:
  0 : Zero FAIL assertions (WARN and observed_only are non-blocking).
  1 : One or more FAIL assertions.

Strictly read-only outside `deliverables/r36/audit/`.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import zipfile

# Prevent BLAS/OpenMP thread oversubscription during concurrent verification
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

ROOT = Path(__file__).resolve().parents[3]
R36_CODE_DIR = ROOT / "atmo_r36"
R36_DELIV_DIR = ROOT / "deliverables/r36"
AUDIT_DIR = R36_DELIV_DIR / "audit"
BASELINE_SNAPSHOT_PATH = AUDIT_DIR / "baseline_protected_snapshot.json"
DEFAULT_PRECHECK_REPORT = AUDIT_DIR / "precheck_report.json"
DEFAULT_FULL_REPORT = AUDIT_DIR / "audit_report.json"

R35_RUNS_DIR = ROOT / "deliverables/r35_plan_e/runs"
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

PROTECTED_DIRS = (
    "atmo_r35",
    "deliverables/r35_plan_e",
    "atmo_r34",
    "deliverables/r34",
)
PROTECTED_RE = re.compile(r"(atmo_r35|deliverables/r35_plan_e|atmo_r34|deliverables/r34)")

R36_RL_VENV = Path("/home/zy/.venvs/r36_rl")
SYS_MUJOCO_PY = Path("/home/zy/miniconda3/envs/mujoco/bin/python")

TMP_VIDEO_DIR = Path("/dev/shm/r36_vid_tmp")
MAX_SINGLE_VIDEO_BYTES = 5 * 1024 * 1024   # 5 MiB per MP4
MAX_TOTAL_VIDEO_BYTES = 10 * 1024 * 1024   # 10 MiB total
RECOMMENDED_TOTAL_VIDEO_BYTES = 5 * 1024 * 1024

HELD_OUT_SCENES = ("ditch", "mixed", "ramp", "stairs_40")
HELD_OUT_SEEDS = (3500, 3501, 3502)
HELD_OUT_SEED_SET = frozenset(HELD_OUT_SEEDS)

NON_NUMERIC_CSV_COLS = frozenset(
    {"phase", "mode", "plan_tag", "state", "label", "status", "note", "scene", "strategy", "event", "reason"}
)

# Forbidden ground-truth MuJoCo attributes inside planners / avionics / RL policy & obs
FORBIDDEN_MUJOCO_TRUTH_ATTRS = frozenset(
    {
        "qpos",
        "qvel",
        "qacc",
        "xpos",
        "cvel",
        "xmat",
        "xquat",
        "xfrc_applied",
        "qfrc_applied",
        "contact",
        "ncon",
        "wall_load",
        "wall_loads",
        "wheel_loads",
    }
)

FORBIDDEN_ENV_TRUTH_NAMES = frozenset(
    {
        "wind_true",
        "gust_true",
        "true_wind",
        "true_gust",
        "friction_scale",
        "mass_scale",
        "thrust_scale",
        "flight_r_ohm",
        "flight_soc_init",
        "ground_soc_init",
        "obstacle_truth",
        "obs_truth",
        "true_obstacles",
        "dyn_obs_truth",
        "true_pos",
        "true_vel",
        "true_traj",
        "true_rpy",
        "true_state",
        "hidden_state",
        "hidden_params",
        "dr_params",
        "derived_seed",
    }
)

FORBIDDEN_SENSOR_SCHEMA_FIELDS = frozenset(
    {
        "qpos",
        "qvel",
        "qacc",
        "xpos",
        "cvel",
        "xmat",
        "contact",
        "contacts",
        "ncon",
        "wall_load",
        "wall_loads",
        "wheel_loads",
        "xfrc_applied",
        "qfrc_applied",
        "true_pos",
        "true_vel",
        "true_rpy",
        "wind_true",
        "gust_true",
        "friction_scale",
        "mass_scale",
        "thrust_scale",
        "obstacle_truth",
        "obs_truth",
        "true_obstacles",
        "dyn_obs_truth",
        "true_traj",
    }
)

# Files treated as simulator/plant/perception/eval rather than pure planner/controller
DYN_AVOID_SIM_HINTS = (
    "sim",
    "env",
    "scene",
    "builder",
    "plant",
    "dynamics",
    "runner",
    "run_",
    "eval",
    "benchmark",
    "sweep",
    "obstacle",
    "moving_obs",
    "dyn_obs",
    "metrics",
    "plot",
    "render",
    "video",
    "config",
    "__init__",
)
DYN_AVOID_PERCEPTION_HINTS = ("sensor", "sensors", "perception", "lidar", "depth", "ray", "camera")
DYN_AVOID_PLANNER_HINTS = (
    "planner",
    "planners",
    "avoid",
    "controller",
    "controllers",
    "ctrl",
    "avionics",
    "stm32",
    "jetson",
    "policy",
    "agent",
    "node",
)

RL_OBS_FUNC_HINTS = ("_get_obs", "get_obs", "build_obs", "compute_obs", "_obs", "observe", "make_obs")
RL_POLICY_HINTS = ("policy", "agent", "controller", "ctrl", "deploy", "wrapper", "infer")
SEED_EXEMPT_NAME_HINTS = ("held_out", "heldout", "test", "eval", "val", "r35", "benchmark", "oos", "ood", "unseen")


class AuditRecorder:
    """Collects PASS/FAIL/WARN assertions and non-blocking observed_only data."""

    def __init__(self) -> None:
        self.assertions: list[dict[str, Any]] = []
        self.failed_assertions: list[dict[str, Any]] = []
        self.warn_assertions: list[dict[str, Any]] = []
        self.observed_only: dict[str, Any] = {
            "warnings": [],
            "perception_audit": [],
            "seed_audit": [],
            "track_a_summary": {},
            "track_b_summary": {},
            "research_summary": {},
            "video_summary": {},
        }

    def record(self, assertion_id: str, status: str, summary: str, evidence: Any = None) -> None:
        assert status in ("PASS", "FAIL", "WARN")
        entry = {
            "id": assertion_id,
            "status": status,
            "summary": summary,
            "evidence": evidence,
        }
        self.assertions.append(entry)
        if status == "FAIL":
            self.failed_assertions.append(entry)
        elif status == "WARN":
            self.warn_assertions.append(entry)

    def ok(self, assertion_id: str, passed: bool, summary: str, evidence: Any = None) -> None:
        self.record(assertion_id, "PASS" if passed else "FAIL", summary, evidence)

    def warn(self, code: str, location: str, detail: str) -> None:
        self.observed_only["warnings"].append(
            {"code": code, "location": location, "detail": detail}
        )


_CACHE_LOCK = threading.Lock()
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_SHA256_STATS: dict[str, int] = {"hits": 0, "misses": 0, "bytes_hashed": 0, "manifest_seeded": 0}
_AST_CACHE: dict[str, tuple[str | None, ast.AST | None, str | None]] = {}
_AST_STATS: dict[str, int] = {"hits": 0, "misses": 0}
_DIR_INDEX_CACHE: dict[str, tuple[list[Path], list[Path]]] = {}


def _stat_cache_key(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
        return (str(path.resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _sha256_file(path: Path) -> str:
    key = _stat_cache_key(path)
    if key is not None:
        with _CACHE_LOCK:
            cached = _SHA256_CACHE.get(key)
            if cached is not None:
                _SHA256_STATS["hits"] += 1
                return cached
    h = sha256()
    nbytes = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            nbytes += len(chunk)
    digest = h.hexdigest()
    with _CACHE_LOCK:
        _SHA256_STATS["misses"] += 1
        _SHA256_STATS["bytes_hashed"] += nbytes
        if key is not None:
            _SHA256_CACHE[key] = digest
    return digest


def _seed_sha256_cache(path: Path, digest: str) -> None:
    key = _stat_cache_key(path)
    if key is None or len(digest) != 64:
        return
    with _CACHE_LOCK:
        if key not in _SHA256_CACHE:
            _SHA256_CACHE[key] = digest.lower()
            _SHA256_STATS["manifest_seeded"] += 1


def _load_py_ast(path: Path) -> tuple[str | None, ast.AST | None, str | None]:
    """Read and parse a Python file once, reusing (src, tree, err) across A4/A5."""
    k = str(path.resolve())
    cached = _AST_CACHE.get(k)
    if cached is not None:
        _AST_STATS["hits"] += 1
        return cached
    _AST_STATS["misses"] += 1
    try:
        src = path.read_text(encoding="utf-8")
    except Exception as exc:
        res = (None, None, f"read_error:{exc}")
        _AST_CACHE[k] = res
        return res
    try:
        tree = ast.parse(src, filename=_rel_str(path))
        res = (src, tree, None)
    except SyntaxError as exc:
        res = (src, None, f"syntax_error:{exc}")
    _AST_CACHE[k] = res
    return res


def _index_dir_once(base: Path) -> tuple[list[Path], list[Path]]:
    """Walk base directory once (skipping __pycache__), returning (py_files, symlinks)."""
    k = str(base.resolve())
    cached = _DIR_INDEX_CACHE.get(k)
    if cached is not None:
        return cached
    py_files: list[Path] = []
    symlinks: list[Path] = []
    self_resolved = Path(__file__).resolve()
    if base.exists():
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dp = Path(dirpath)
            # Check symlinked directories without descending into them
            keep_dirs: list[str] = []
            for d in sorted(dirnames):
                if d == "__pycache__":
                    continue
                cand = dp / d
                if cand.is_symlink():
                    symlinks.append(cand)
                else:
                    keep_dirs.append(d)
            dirnames[:] = keep_dirs
            for fn in sorted(filenames):
                p = dp / fn
                if p.is_symlink():
                    symlinks.append(p)
                    continue
                if fn.endswith(".py") and p.resolve() != self_resolved:
                    py_files.append(p)
    py_files.sort()
    symlinks.sort()
    res = (py_files, symlinks)
    _DIR_INDEX_CACHE[k] = res
    return res


def _strict_json_load(path: Path) -> tuple[Any | None, str | None]:
    """Load JSON rejecting NaN/Infinity/-Infinity constants strictly."""

    def _reject_const(token: str) -> Any:
        raise ValueError(f"forbidden non-finite JSON constant: {token}")

    try:
        raw = path.read_text(encoding="utf-8")
        return json.loads(raw, parse_constant=_reject_const), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _rel_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _disk_gib(path: Path) -> float | None:
    try:
        return round(shutil.disk_usage(path).free / (1024.0 ** 3), 3)
    except Exception:
        return None


def _is_zero_numeric(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_zero_numeric(node.operand)
    return False


def _strip_docstring(node: ast.AST) -> list[ast.AST]:
    """Return body statements excluding a leading docstring expression."""
    body = getattr(node, "body", None)
    if not isinstance(body, list):
        return []
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def _walk_without_docstrings(root: ast.AST) -> list[ast.AST]:
    """Walk AST skipping module/class/function docstrings so prose doesn't false-trigger."""
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = [root]
    while stack:
        cur = stack.pop()
        nodes.append(cur)
        if isinstance(cur, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in _strip_docstring(cur):
                stack.append(child)
            # Also visit decorators / args / returns
            for fld in ("decorator_list", "args", "returns", "bases", "keywords"):
                val = getattr(cur, fld, None)
                if isinstance(val, list):
                    stack.extend(val)
                elif isinstance(val, ast.AST):
                    stack.append(val)
        else:
            stack.extend(ast.iter_child_nodes(cur))
    return nodes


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
            if "gust" in cond.lower() or "wind" in cond.lower():
                if any(node is s or node in ast.walk(s) for s in cur.body):
                    return True
        cur = parents.get(cur)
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


def _iter_r36_py_files(subdir: Path | None = None) -> list[Path]:
    if subdir is not None:
        if not subdir.exists():
            return []
        # Reuse indexed R36_CODE_DIR when subdir is inside it to avoid rescanning
        if _is_relative_to(subdir, R36_CODE_DIR):
            py_files, _ = _index_dir_once(R36_CODE_DIR)
            return [p for p in py_files if _is_relative_to(p, subdir)]
        if _is_relative_to(subdir, R36_DELIV_DIR):
            py_files, _ = _index_dir_once(R36_DELIV_DIR)
            return [p for p in py_files if _is_relative_to(p, subdir)]
        py_files, _ = _index_dir_once(subdir)
        return py_files
    out: list[Path] = []
    for base in (R36_CODE_DIR, R36_DELIV_DIR):
        if base.exists():
            py_files, _ = _index_dir_once(base)
            out.extend(py_files)
    return out


# ---------------------------------------------------------------------------
# Baseline snapshot for protected historical directories
# ---------------------------------------------------------------------------

def build_protected_snapshot() -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for rel_dir in PROTECTED_DIRS:
        base = ROOT / rel_dir
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or not p.is_file():
                continue
            rel = _rel_str(p)
            st = p.stat()
            files[rel] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": _sha256_file(p),
            }
    return {
        "schema_version": "r36-protected-snapshot-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protected_dirs": list(PROTECTED_DIRS),
        "file_count": len(files),
        "total_bytes": sum(v["size"] for v in files.values()),
        "files": files,
    }


def diff_protected_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    expected = snapshot.get("files", {})
    current = build_protected_snapshot()["files"]
    added = sorted(set(current) - set(expected))
    removed = sorted(set(expected) - set(current))
    modified: list[dict[str, Any]] = []
    for k in sorted(set(expected) & set(current)):
        if expected[k]["sha256"] != current[k]["sha256"] or expected[k]["size"] != current[k]["size"]:
            modified.append(
                {
                    "path": k,
                    "old_sha256": expected[k]["sha256"],
                    "new_sha256": current[k]["sha256"],
                    "old_size": expected[k]["size"],
                    "new_size": current[k]["size"],
                }
            )
    return {
        "baseline_created_at": snapshot.get("created_at"),
        "baseline_file_count": len(expected),
        "current_file_count": len(current),
        "added": added,
        "removed": removed,
        "modified": modified,
        "clean": not (added or removed or modified),
    }


# ---------------------------------------------------------------------------
# Group A: Baseline integrity, isolation, static leak scans
# ---------------------------------------------------------------------------

def check_a1_r17_sha(rec: AuditRecorder) -> None:
    if not R17_MANIFEST.exists():
        rec.ok("A1_R17_SHA", False, f"missing manifest: {_rel_str(R17_MANIFEST)}")
        return
    manifest_entries: list[tuple[str, str]] = []
    for ln in R17_MANIFEST.read_text(encoding="utf-8").splitlines():
        st = ln.strip()
        if not st or st.startswith("#"):
            continue
        parts = st.split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            rel_entry = parts[1].lstrip("*").strip()
            manifest_entries.append((parts[0], rel_entry))
    proc = subprocess.run(
        ["sha256sum", "-c", "--quiet", str(R17_MANIFEST)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0
    if ok:
        # Seed verified digests so A2 or other checks reuse them without re-hashing
        for digest, rel_entry in manifest_entries:
            _seed_sha256_cache(ROOT / rel_entry, digest)
    rec.ok(
        "A1_R17_SHA",
        ok,
        f"R17 manifest ({len(manifest_entries)} entries) {'verified 100%' if ok else 'verification FAILED'}",
        {
            "manifest": _rel_str(R17_MANIFEST),
            "entry_count": len(manifest_entries),
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        },
    )


def check_a2_r9_hw2_sha(rec: AuditRecorder) -> None:
    ev: dict[str, Any] = {}
    ok = True
    for label, path, expected in (
        ("r9_zip", R9_ZIP, R9_EXPECTED_SHA),
        ("hw2_json", HW2_JSON, HW2_EXPECTED_SHA),
    ):
        if not path.exists():
            ev[label] = {"path": _rel_str(path), "exists": False, "expected": expected}
            ok = False
        else:
            actual = _sha256_file(path)
            matched = actual == expected
            ev[label] = {
                "path": _rel_str(path),
                "exists": True,
                "actual": actual,
                "expected": expected,
                "match": matched,
            }
            if not matched:
                ok = False
    rec.ok(
        "A2_R9_HW2_SHA",
        ok,
        "R9 zip and HW2.json SHA-256 match baseline" if ok else "R9 zip or HW2.json SHA-256 mismatch/missing",
        ev,
    )


def check_a3_llvm_intact(rec: AuditRecorder) -> None:
    ev: dict[str, Any] = {}
    ok = True
    for p in LLVM_FILES:
        if not p.exists():
            ev[p.name] = {"path": _rel_str(p), "exists": False, "size_bytes": 0}
            ok = False
        else:
            sz = p.stat().st_size
            valid = sz > LLVM_MIN_BYTES
            ev[p.name] = {
                "path": _rel_str(p),
                "exists": True,
                "size_bytes": sz,
                "size_mib": round(sz / (1024.0 ** 2), 2),
                "gt_100_mib": valid,
            }
            if not valid:
                ok = False
    rec.ok(
        "A3_LLVM_INTACT",
        ok,
        "libLLVM.so.22.1 & 23.1 intact (>100 MiB)" if ok else "libLLVM file missing or truncated",
        ev,
    )


def _check_venv_health() -> dict[str, Any]:
    info: dict[str, Any] = {"venv_exists": R36_RL_VENV.exists(), "sys_python_ok": False, "venv_packages": {}}
    # Check base conda mujoco python critical libs are intact
    if SYS_MUJOCO_PY.exists():
        proc = subprocess.run(
            [
                str(SYS_MUJOCO_PY),
                "-c",
                "import json, numpy, mujoco, scipy; print(json.dumps({'numpy': numpy.__version__, 'mujoco': mujoco.__version__, 'scipy': scipy.__version__}))",
            ],
            capture_output=True,
            text=True,
        )
        info["sys_python_returncode"] = proc.returncode
        if proc.returncode == 0:
            try:
                info["sys_python_libs"] = json.loads(proc.stdout.strip())
                info["sys_python_ok"] = True
            except Exception as exc:
                info["sys_python_err"] = str(exc)
        else:
            info["sys_python_err"] = proc.stderr.strip()[:400]
    else:
        info["sys_python_err"] = f"missing {SYS_MUJOCO_PY}"

    if R36_RL_VENV.exists():
        cfg = R36_RL_VENV / "pyvenv.cfg"
        info["pyvenv_cfg_exists"] = cfg.exists()
        if cfg.exists():
            info["pyvenv_cfg"] = cfg.read_text(encoding="utf-8").strip()
        vpy = R36_RL_VENV / "bin/python"
        if vpy.exists():
            proc = subprocess.run(
                [
                    str(vpy),
                    "-c",
                    (
                        "import json, importlib\n"
                        "out={}\n"
                        "for m in ('numpy','mujoco','scipy','torch','stable_baselines3','gymnasium'):\n"
                        "    try:\n"
                        "        mod=importlib.import_module(m)\n"
                        "        out[m]=getattr(mod,'__version__','ok')\n"
                        "    except Exception as e:\n"
                        "        out[m]=f'MISSING:{type(e).__name__}'\n"
                        "print(json.dumps(out))\n"
                    ),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                try:
                    info["venv_packages"] = json.loads(proc.stdout.strip())
                except Exception:
                    info["venv_err"] = proc.stdout.strip()[:200]
            else:
                info["venv_err"] = proc.stderr.strip()[:400]
    return info


def check_a4_dir_isolation(rec: AuditRecorder, mode: str, save_baseline: bool) -> None:
    violations: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Baseline snapshot create or diff
    snap_info: dict[str, Any] = {}
    if mode == "precheck" and (save_baseline or not BASELINE_SNAPSHOT_PATH.exists()):
        snap = build_protected_snapshot()
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        BASELINE_SNAPSHOT_PATH.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        snap_info = {
            "action": "created",
            "path": _rel_str(BASELINE_SNAPSHOT_PATH),
            "file_count": snap["file_count"],
            "total_mib": round(snap["total_bytes"] / (1024.0 ** 2), 3),
        }
    elif BASELINE_SNAPSHOT_PATH.exists():
        snap, err = _strict_json_load(BASELINE_SNAPSHOT_PATH)
        if err or not isinstance(snap, dict):
            violations.append({"type": "snapshot_corrupt", "detail": f"cannot read baseline snapshot: {err}"})
        else:
            diff = diff_protected_snapshot(snap)
            snap_info = {"action": "verified", "path": _rel_str(BASELINE_SNAPSHOT_PATH), **diff}
            if not diff["clean"]:
                violations.append(
                    {
                        "type": "protected_dir_tampered",
                        "detail": f"added={len(diff['added'])}, removed={len(diff['removed'])}, modified={len(diff['modified'])}",
                        "diff": diff,
                    }
                )
    else:
        violations.append({"type": "snapshot_missing", "detail": f"missing {_rel_str(BASELINE_SNAPSHOT_PATH)}"})

    # 2. Symlink escape checks inside R36 directories (reuse single-pass index)
    for base in (R36_CODE_DIR, R36_DELIV_DIR):
        if not base.exists():
            continue
        _, symlinks = _index_dir_once(base)
        for p in symlinks:
            tgt = p.resolve()
            if not (_is_relative_to(tgt, R36_CODE_DIR) or _is_relative_to(tgt, R36_DELIV_DIR)):
                violations.append({"type": "symlink_escape", "file": _rel_str(p), "detail": f"-> {tgt}"})

    # 3. Static AST check for writes into protected dirs or destructive libLLVM ops
    write_methods = frozenset(
        {"write_text", "write_bytes", "mkdir", "unlink", "rmdir", "rename", "replace", "touch", "symlink_to"}
    )
    shutil_write_funcs = frozenset({"rmtree", "copy", "copy2", "copytree", "copyfile", "move"})
    os_write_funcs = frozenset({"remove", "unlink", "rmdir", "removedirs", "rename", "replace", "makedirs", "mkdir"})

    py_files = _iter_r36_py_files()
    for path in py_files:
        rel = _rel_str(path)
        src, tree, load_err = _load_py_ast(path)
        if src is None:
            violations.append({"type": "read_error", "file": rel, "detail": (load_err or "read error")})
            continue
        for idx, line in enumerate(src.splitlines(), start=1):
            st = line.strip()
            if st.startswith("#"):
                continue
            if "libLLVM" in st and re.search(r"\b(unlink|remove|rmtree|rm\s+-|truncate|write_)\b", st):
                violations.append({"type": "llvm_destructive", "file": f"{rel}:{idx}", "detail": st[:180]})
        if tree is None:
            violations.append({"type": "syntax_error", "file": rel, "detail": (load_err or "syntax error")})
            continue

        var_strings: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    var_strings[node.targets[0].id] = ast.unparse(node.value)
                except Exception:
                    pass

        def _hits_protected(expr: ast.AST) -> str | None:
            txt = ast.unparse(expr)
            if PROTECTED_RE.search(txt):
                return txt
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name) and sub.id in var_strings and PROTECTED_RE.search(var_strings[sub.id]):
                    return f"{sub.id} ({var_strings[sub.id]})"
            return None

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            lineno = getattr(node, "lineno", 0)
            if isinstance(fn, ast.Name) and fn.id == "open" and node.args:
                mode_s = "r"
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    mode_s = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_s = kw.value.value
                if any(c in mode_s for c in ("w", "a", "x", "+")):
                    hit = _hits_protected(node.args[0])
                    if hit:
                        violations.append({"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f"open({hit}, {mode_s!r})"})
            elif isinstance(fn, ast.Attribute) and fn.attr == "open" and node.args:
                mode_s = "r"
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    mode_s = node.args[0].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_s = kw.value.value
                if any(c in mode_s for c in ("w", "a", "x", "+")):
                    hit = _hits_protected(fn.value)
                    if hit:
                        violations.append({"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f"{hit}.open({mode_s!r})"})
            elif isinstance(fn, ast.Attribute) and fn.attr in write_methods:
                hit = _hits_protected(fn.value)
                if hit:
                    violations.append({"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f"{hit}.{fn.attr}(...)"})
                if fn.attr in ("rename", "replace") and node.args:
                    hit2 = _hits_protected(node.args[0])
                    if hit2:
                        violations.append({"type": "protected_write", "file": f"{rel}:{lineno}", "detail": f".{fn.attr}({hit2})"})
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "shutil" and fn.attr in shutil_write_funcs:
                for arg in node.args:
                    hit = _hits_protected(arg)
                    if hit and (fn.attr in ("rmtree", "move") or arg is node.args[-1]):
                        violations.append({"type": "protected_shutil", "file": f"{rel}:{lineno}", "detail": f"shutil.{fn.attr} -> {hit}"})
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "os" and fn.attr in os_write_funcs:
                for arg in node.args:
                    hit = _hits_protected(arg)
                    if hit:
                        violations.append({"type": "protected_os", "file": f"{rel}:{lineno}", "detail": f"os.{fn.attr}({hit})"})

    # 4. System python & r36_rl venv integrity
    venv_info = _check_venv_health()
    rec.observed_only["venv_health"] = venv_info
    if not venv_info.get("sys_python_ok"):
        violations.append({"type": "sys_python_broken", "detail": venv_info.get("sys_python_err", "import failed")})
    elif venv_info.get("venv_exists") and not venv_info.get("pyvenv_cfg_exists"):
        warnings.append("r36_rl venv missing pyvenv.cfg")

    status = "FAIL" if violations else ("WARN" if warnings else "PASS")
    summary = (
        f"protected snapshot {snap_info.get('action', 'error')}; scanned {len(py_files)} py files; "
        f"violations={len(violations)}, warnings={len(warnings)}"
    )
    rec.record(
        "A4_DIR_ISOLATION",
        status,
        summary,
        {"snapshot": snap_info, "scanned_files": len(py_files), "violations": violations, "warnings": warnings, "venv": venv_info},
    )


def _classify_dyn_avoid_file(path: Path) -> str:
    stem = path.stem.lower()
    if any(k in stem for k in DYN_AVOID_PERCEPTION_HINTS):
        return "perception"
    if any(k in stem for k in DYN_AVOID_PLANNER_HINTS) and not any(k in stem for k in ("run_", "eval", "benchmark")):
        return "planner_or_ctrl"
    if any(k in stem for k in DYN_AVOID_SIM_HINTS):
        return "sim_or_harness"
    return "other"


def _extract_seed_ints_from_expr(node: ast.AST) -> set[int]:
    """Extract constant integer seeds from lists/tuples/sets/range() expressions."""
    out: set[int] = set()
    if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.FrozenSet if hasattr(ast, "FrozenSet") else ast.Set)):
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int) and not isinstance(elt.value, bool):
                out.add(elt.value)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        args = []
        for a in node.args:
            if isinstance(a, ast.Constant) and isinstance(a.value, int) and not isinstance(a.value, bool):
                args.append(a.value)
            elif isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.USub) and isinstance(a.operand, ast.Constant) and isinstance(a.operand.value, int):
                args.append(-a.operand.value)
            else:
                args = []
                break
        if args and len(args) in (1, 2, 3):
            r = range(*args)
            # Guard against huge ranges
            if len(r) <= 10000:
                out.update(r)
            elif any(s in r for s in HELD_OUT_SEEDS):
                out.update(s for s in HELD_OUT_SEEDS if s in r)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple", "set", "frozenset") and len(node.args) == 1:
        out.update(_extract_seed_ints_from_expr(node.args[0]))
    return out


def _scan_no_base_force_in_dir(code_dir: Path, rec: AuditRecorder, violations: list[dict[str, Any]]) -> None:
    if not code_dir.exists():
        return
    for path in _iter_r36_py_files(code_dir):
        rel = _rel_str(path)
        _, tree, load_err = _load_py_ast(path)
        if tree is None:
            violations.append({"type": "syntax_error", "file": rel, "detail": (load_err or "parse error")})
            continue
        parents = _parent_map(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AugAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            val = node.value
            lineno = getattr(node, "lineno", 0)
            for tgt in targets:
                if _node_mentions_attr(tgt, "qfrc_applied"):
                    violations.append({"type": "qfrc_applied_write", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]})
                elif isinstance(tgt, ast.Subscript) and _node_mentions_attr(tgt.value, "xfrc_applied"):
                    if _node_mentions_base_index(tgt.slice) and not _is_zero_numeric(val):
                        if _inside_gust_branch(node, parents):
                            rec.warn("GUST_STRESS_BRANCH", f"{rel}:{lineno}", "wind/gust branch writes xfrc_applied[base] (verify nominal runs stay 0.0)")
                        else:
                            violations.append({"type": "xfrc_base_nonzero_write", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]})
                elif _node_mentions_attr(tgt, "xfrc_applied") and not isinstance(tgt, ast.Subscript):
                    violations.append({"type": "xfrc_applied_bulk_write", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]})


def check_a5_static_leaks(rec: AuditRecorder, mode: str) -> None:
    violations: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    dyn_dir = R36_CODE_DIR / "dyn_avoid"
    rl_dir = R36_CODE_DIR / "rl_harsh"

    dyn_files = _iter_r36_py_files(dyn_dir)
    rl_files = _iter_r36_py_files(rl_dir)

    if mode == "full" and (not dyn_files or not rl_files):
        violations.append(
            {
                "type": "missing_track_code",
                "detail": f"dyn_avoid py={len(dyn_files)}, rl_harsh py={len(rl_files)} (both must be non-empty in full mode)",
            }
        )

    # 1. dyn_avoid planner/avionics & perception scans
    dyn_planners: list[str] = []
    dyn_perceptions: list[str] = []
    for path in dyn_files:
        rel = _rel_str(path)
        src, tree, load_err = _load_py_ast(path)
        if src is None or tree is None:
            violations.append({"type": "syntax_error", "file": rel, "detail": (load_err or "parse error")})
            continue
        role = _classify_dyn_avoid_file(path)
        if role == "planner_or_ctrl":
            dyn_planners.append(rel)
            for node in _walk_without_docstrings(tree):
                lineno = getattr(node, "lineno", 0)
                if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_MUJOCO_TRUTH_ATTRS:
                    violations.append({"type": "dyn_planner_truth_attr", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]})
                elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ENV_TRUTH_NAMES:
                    violations.append({"type": "dyn_planner_env_truth", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]})
                elif isinstance(node, ast.Name) and node.id in FORBIDDEN_ENV_TRUTH_NAMES:
                    violations.append({"type": "dyn_planner_env_truth_name", "file": f"{rel}:{lineno}", "detail": node.id})
                elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    if node.slice.value in FORBIDDEN_MUJOCO_TRUTH_ATTRS or node.slice.value in FORBIDDEN_ENV_TRUTH_NAMES:
                        violations.append({"type": "dyn_planner_truth_subscript", "file": f"{rel}:{lineno}", "detail": ast.unparse(node)[:160]})
        elif role == "perception":
            dyn_perceptions.append(rel)
            low = src.lower()
            uses_ray = ("mj_ray" in src) or ("mj_multiray" in low) or ("depth" in low)
            has_noise = any(k in low for k in ("noise", "sigma", "std", "rng", "normal", "gaussian", "dropout"))
            has_fov = any(k in low for k in ("fov", "angle", "sector", "cone", "hfov", "vfov"))
            has_range = any(k in low for k in ("max_range", "range_max", "max_dist", "dist_max", "clip", "limit", "range_m"))
            info = {
                "file": rel,
                "uses_ray_or_depth": uses_ray,
                "has_noise_model": has_noise,
                "has_fov_limit": has_fov,
                "has_range_limit": has_range,
            }
            rec.observed_only["perception_audit"].append(info)
            if uses_ray and not (has_noise and has_fov and has_range):
                warnings.append(
                    {
                        "type": "perception_limit_incomplete",
                        "file": rel,
                        "detail": f"noise={has_noise}, fov={has_fov}, range={has_range}",
                    }
                )
            # Check dataclass schema leak in perception modules
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and ("Frame" in node.name or "Scan" in node.name or "Obs" in node.name):
                    for stmt in node.body:
                        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                            if stmt.target.id in FORBIDDEN_SENSOR_SCHEMA_FIELDS:
                                violations.append(
                                    {
                                        "type": "perception_schema_leak",
                                        "file": f"{rel}:{stmt.lineno}",
                                        "detail": f"{node.name}.{stmt.target.id}",
                                    }
                                )

    # 2. rl_harsh observation truth-leak & seed-disjointness scans
    rl_checked: list[str] = []
    for path in rl_files:
        rel = _rel_str(path)
        rl_checked.append(rel)
        src, tree, load_err = _load_py_ast(path)
        if src is None or tree is None:
            violations.append({"type": "syntax_error", "file": rel, "detail": (load_err or "parse error")})
            continue
        stem = path.stem.lower()

        # 2a. Check observation-building functions in env.py (or any *env*.py)
        if "env" in stem:
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and any(h in node.name.lower() for h in RL_OBS_FUNC_HINTS):
                    for sub in _walk_without_docstrings(node):
                        lineno = getattr(sub, "lineno", node.lineno)
                        if isinstance(sub, ast.Attribute) and sub.attr in (FORBIDDEN_MUJOCO_TRUTH_ATTRS | FORBIDDEN_ENV_TRUTH_NAMES):
                            violations.append(
                                {
                                    "type": "rl_obs_truth_leak",
                                    "file": f"{rel}:{lineno}",
                                    "detail": f"{node.name}(): {ast.unparse(sub)[:140]}",
                                }
                            )
                        elif isinstance(sub, ast.Name) and sub.id in FORBIDDEN_ENV_TRUTH_NAMES:
                            violations.append(
                                {
                                    "type": "rl_obs_env_truth_name",
                                    "file": f"{rel}:{lineno}",
                                    "detail": f"{node.name}(): {sub.id}",
                                }
                            )
                        elif isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                            if sub.slice.value in (FORBIDDEN_MUJOCO_TRUTH_ATTRS | FORBIDDEN_ENV_TRUTH_NAMES):
                                violations.append(
                                    {
                                        "type": "rl_obs_truth_subscript",
                                        "file": f"{rel}:{lineno}",
                                        "detail": f"{node.name}(): {ast.unparse(sub)[:140]}",
                                    }
                                )

        # 2b. Check policy / controller / deploy modules strictly for truth reads
        if any(h in stem for h in RL_POLICY_HINTS):
            for sub in _walk_without_docstrings(tree):
                lineno = getattr(sub, "lineno", 0)
                if isinstance(sub, ast.Attribute) and sub.attr in (FORBIDDEN_MUJOCO_TRUTH_ATTRS | FORBIDDEN_ENV_TRUTH_NAMES):
                    violations.append({"type": "rl_policy_truth_attr", "file": f"{rel}:{lineno}", "detail": ast.unparse(sub)[:140]})

        # 2c. Seed pool disjointness vs held-out {3500, 3501, 3502}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                tgt_names: list[str] = []
                val_node: ast.AST | None = node.value
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            tgt_names.append(t.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    tgt_names.append(node.target.id)
                if not tgt_names or val_node is None:
                    continue
                for name in tgt_names:
                    nl = name.lower()
                    if "seed" not in nl:
                        continue
                    extracted = _extract_seed_ints_from_expr(val_node)
                    if not extracted:
                        continue
                    is_exempt = any(k in nl for k in SEED_EXEMPT_NAME_HINTS)
                    overlap = sorted(extracted & HELD_OUT_SEED_SET)
                    rec.observed_only["seed_audit"].append(
                        {
                            "file": f"{rel}:{getattr(node, 'lineno', 0)}",
                            "var": name,
                            "exempt_heldout": is_exempt,
                            "count": len(extracted),
                            "min": min(extracted),
                            "max": max(extracted),
                            "overlap_with_heldout": overlap,
                        }
                    )
                    if (not is_exempt) and overlap:
                        violations.append(
                            {
                                "type": "rl_seed_leakage",
                                "file": f"{rel}:{getattr(node, 'lineno', 0)}",
                                "detail": f"{name} overlaps held-out seeds {overlap}",
                            }
                        )

    # 3. Static base force check across all of atmo_r36
    _scan_no_base_force_in_dir(R36_CODE_DIR, rec, violations)

    status = "FAIL" if violations else ("WARN" if warnings else "PASS")
    if mode == "precheck" and not dyn_files and not rl_files:
        summary = "0 business py files yet (Phase 1 precheck baseline; full scan pending Phase 2)"
        rec.observed_only["phase1_pending_modules"] = ["atmo_r36/dyn_avoid/*.py", "atmo_r36/rl_harsh/*.py"]
    else:
        summary = (
            f"dyn_avoid={len(dyn_files)} (planners={len(dyn_planners)}, perception={len(dyn_perceptions)}), "
            f"rl_harsh={len(rl_files)}; violations={len(violations)}, warnings={len(warnings)}"
        )
    rec.record(
        "A5_NO_CROSS_LEAK_STATIC",
        status,
        summary,
        {
            "dyn_avoid_files": len(dyn_files),
            "dyn_planners": dyn_planners,
            "dyn_perceptions": dyn_perceptions,
            "rl_harsh_files": rl_checked,
            "violations": violations,
            "warnings": warnings,
        },
    )


# ---------------------------------------------------------------------------
# Group B: 1200 Hz physics reality, RL artifacts, research verification
# ---------------------------------------------------------------------------

def _validate_raw_csv(label: str, csv_path: Path) -> tuple[str | None, dict[str, Any]]:
    stats: dict[str, Any] = {"rows": 0, "cols": 0, "t_start": None, "t_end": None}
    _isfinite = math.isfinite
    _float = float
    try:
        with gzip.open(csv_path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return f"{label}: raw.csv.gz empty header", stats
            if "t_s" not in header:
                return f"{label}: raw.csv.gz missing 't_s' col", stats
            ncols = len(header)
            stats["cols"] = ncols
            t_idx = header.index("t_s")
            num_idxs = [i for i, col in enumerate(header) if i != t_idx and col not in NON_NUMERIC_CSV_COLS]
            prev_t = -math.inf
            first_t: float | None = None
            rows = 0
            for line_no, row in enumerate(reader, start=2):
                if len(row) != ncols:
                    return f"{label}: line {line_no} has {len(row)} cols, expected {ncols}", stats
                t_raw = row[t_idx]
                t_val = _float(t_raw)
                if not _isfinite(t_val):
                    return f"{label}: line {line_no} non-finite t_s={t_raw!r}", stats
                if t_val <= prev_t:
                    return f"{label}: line {line_no} t_s not strictly increasing ({prev_t} -> {t_val})", stats
                if first_t is None:
                    first_t = t_val
                prev_t = t_val
                for i in num_idxs:
                    raw_val = row[i]
                    if raw_val == "":
                        return f"{label}: line {line_no} col '{header[i]}' empty numeric cell", stats
                    v = _float(raw_val)
                    if not _isfinite(v):
                        return f"{label}: line {line_no} col '{header[i]}' non-finite {raw_val!r}", stats
                rows += 1
            if rows == 0:
                return f"{label}: raw.csv.gz has 0 rows", stats
            stats["rows"] = rows
            stats["t_start"] = first_t
            stats["t_end"] = prev_t
    except Exception as exc:
        return f"{label}: raw.csv.gz read error ({type(exc).__name__}: {exc})", stats
    return None, stats


def _validate_raw_csv_worker(args: tuple[str, str]) -> tuple[str, str | None, dict[str, Any]]:
    label, csv_path_str = args
    err, stats = _validate_raw_csv(label, Path(csv_path_str))
    return label, err, stats


def _validate_raw_csv_batch(
    tasks: list[tuple[str, Path]],
    workers: int,
) -> tuple[dict[str, tuple[str | None, dict[str, Any]]], str]:
    """Validate multiple raw.csv.gz files concurrently when beneficial."""
    results: dict[str, tuple[str | None, dict[str, Any]]] = {}
    if not tasks:
        return results, "none"
    eff_workers = min(max(1, workers), len(tasks))
    if eff_workers <= 1 or len(tasks) <= 2:
        for label, csv_path in tasks:
            results[label] = _validate_raw_csv(label, csv_path)
        return results, "sequential"

    payload = [(label, str(csv_path)) for label, csv_path in tasks]
    try:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            for label, err, stats in pool.map(_validate_raw_csv_worker, payload):
                results[label] = (err, stats)
        return results, f"process:{eff_workers}"
    except Exception:
        # Sandbox fallback if multiprocessing semaphores are restricted
        results.clear()
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_validate_raw_csv_worker, item) for item in payload]
            for fut in as_completed(futs):
                label, err, stats = fut.result()
                results[label] = (err, stats)
        return results, f"thread:{eff_workers}"


def _get_first(d: dict[str, Any], *keys: str) -> tuple[bool, Any]:
    for k in keys:
        if k in d:
            return True, d[k]
    return False, None


def _load_r35_heldout_ref() -> dict[tuple[str, int], dict[str, Any]]:
    refs: dict[tuple[str, int], dict[str, Any]] = {}
    if not R35_RUNS_DIR.exists():
        return refs
    for scene in HELD_OUT_SCENES:
        for seed in HELD_OUT_SEEDS:
            sp = R35_RUNS_DIR / f"obs_{scene}_harsh_s{seed}" / "summary.json"
            if sp.exists():
                data, err = _strict_json_load(sp)
                if err is None and isinstance(data, dict):
                    refs[(scene, seed)] = data
    return refs


def _check_common_physics_fields(
    name: str,
    s: dict[str, Any],
    errs: list[str],
    require_unit_scales: bool = True,
) -> None:
    ok_hz, hz = _get_first(s, "physics_hz")
    if not ok_hz or int(hz) != 1200:
        errs.append(f"{name}: physics_hz={hz!r} (expected 1200)")

    ok_dt, dt = _get_first(s, "dt_sub")
    if not ok_dt or abs(float(dt) - (1.0 / 1200.0)) >= 1e-12:
        errs.append(f"{name}: dt_sub={dt!r} (expected ~1/1200)")

    ok_g, gvec = _get_first(s, "gravity_vec", "gravity")
    if not ok_g or not (
        isinstance(gvec, list)
        and len(gvec) == 3
        and max(abs(float(a) - b) for a, b in zip(gvec, (0.0, 0.0, -9.81))) < 1e-9
    ):
        errs.append(f"{name}: gravity={gvec!r} (expected [0, 0, -9.81])")

    if "gravity_proxy" in s and s["gravity_proxy"] is not False:
        errs.append(f"{name}: gravity_proxy={s['gravity_proxy']!r} (expected False)")

    ok_xb, xb = _get_first(s, "max_base_xfrc", "max_abs_xfrc_base")
    if not ok_xb or float(xb) != 0.0:
        errs.append(f"{name}: max_base_xfrc={xb!r} (expected 0.0)")

    if "max_abs_qfrc_applied" in s and float(s["max_abs_qfrc_applied"]) != 0.0:
        errs.append(f"{name}: max_abs_qfrc_applied={s['max_abs_qfrc_applied']!r} (expected 0.0)")

    if "all_finite" in s and s["all_finite"] is not True:
        errs.append(f"{name}: all_finite={s['all_finite']!r} (expected True)")

    ok_or, or_val = _get_first(s, "oracle")
    if not ok_or or or_val is not False:
        errs.append(f"{name}: oracle={or_val!r} (expected False)")

    if require_unit_scales:
        for k in ("mass_scale", "thrust_scale", "friction_scale"):
            if k not in s or abs(float(s[k]) - 1.0) > 1e-9:
                errs.append(f"{name}: {k}={s.get(k)!r} (expected 1.0)")


def check_b1_track_a_physics(rec: AuditRecorder, workers: int = 1) -> None:
    runs_dir = R36_DELIV_DIR / "dyn_avoid/runs"
    if not runs_dir.exists():
        rec.ok("B1_TRACK_A_PHYSICS", False, f"missing {_rel_str(runs_dir)}")
        return
    run_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    if not run_dirs:
        rec.ok("B1_TRACK_A_PHYSICS", False, f"no run directories under {_rel_str(runs_dir)}")
        return

    errs: list[str] = []
    warnings: list[str] = []
    goal_ok_cnt = 0
    collision_cnt = 0
    rows_total = 0
    csv_tasks: list[tuple[str, Path]] = []

    for rd in run_dirs:
        name = rd.name
        sp = rd / "summary.json"
        if not sp.exists():
            errs.append(f"{name}: missing summary.json")
            continue
        s, jerr = _strict_json_load(sp)
        if jerr or not isinstance(s, dict):
            errs.append(f"{name}: invalid summary.json ({jerr})")
            continue
        _check_common_physics_fields(name, s, errs, require_unit_scales=True)
        # Schema sanity checks
        if not any(k in s for k in ("goal_ok", "success", "reached_goal", "pass")):
            warnings.append(f"{name}: summary.json missing goal_ok/success/reached_goal")
        else:
            if bool(s.get("goal_ok", s.get("success", s.get("reached_goal", False)))):
                goal_ok_cnt += 1
        if s.get("collision", False) or int(s.get("collision_count", s.get("obs_collisions", 0)) or 0) > 0:
            collision_cnt += 1
        raw_p = rd / "raw.csv.gz"
        if not raw_p.exists():
            errs.append(f"{name}: missing raw.csv.gz")
        else:
            csv_tasks.append((name, raw_p))

    csv_results, executor_used = _validate_raw_csv_batch(csv_tasks, workers=workers)
    for name, _ in csv_tasks:
        cerr, stats = csv_results[name]
        rows_total += stats["rows"]
        if cerr:
            errs.append(cerr)

    rec.observed_only["track_a_summary"] = {
        "run_count": len(run_dirs),
        "goal_ok_count": goal_ok_cnt,
        "collision_run_count": collision_cnt,
        "total_csv_rows": rows_total,
        "csv_executor": executor_used,
    }
    status = "FAIL" if errs else ("WARN" if warnings else "PASS")
    rec.record(
        "B1_TRACK_A_PHYSICS",
        status,
        f"checked {len(run_dirs)} dyn_avoid runs (goal_ok={goal_ok_cnt}, collision_runs={collision_cnt}, csv={executor_used}); errors={len(errs)}, warnings={len(warnings)}",
        {"run_count": len(run_dirs), "csv_executor": executor_used, "errors": errs[:40], "warnings": warnings[:20]},
    )


def _infer_scene_seed(name: str, s: dict[str, Any]) -> tuple[str | None, int | None]:
    scene = s.get("scene")
    seed = s.get("seed")
    if isinstance(scene, str) and scene in HELD_OUT_SCENES and isinstance(seed, int):
        return scene, seed
    m = re.search(r"(ditch|mixed|ramp|stairs_40).*?s?(350[012])", name)
    if m:
        return m.group(1), int(m.group(2))
    return None, None


def check_b2_track_b_physics(rec: AuditRecorder, workers: int = 1) -> None:
    runs_dir = R36_DELIV_DIR / "rl_harsh/runs"
    if not runs_dir.exists():
        rec.ok("B2_TRACK_B_PHYSICS", False, f"missing {_rel_str(runs_dir)}")
        return
    # Support both flat runs/<case_id>/summary.json and nested runs/<method>/<case_id>/summary.json
    run_dirs: list[Path] = []
    for p in sorted(runs_dir.iterdir()):
        if not p.is_dir():
            continue
        if (p / "summary.json").exists():
            run_dirs.append(p)
        else:
            nested = sorted(sub for sub in p.iterdir() if sub.is_dir())
            if nested:
                run_dirs.extend(nested)
            else:
                run_dirs.append(p)
    if not run_dirs:
        rec.ok("B2_TRACK_B_PHYSICS", False, f"no run directories under {_rel_str(runs_dir)}")
        return

    r35_refs = _load_r35_heldout_ref()
    errs: list[str] = []
    warnings: list[str] = []
    covered_pairs: set[tuple[str, int]] = set()
    method_pairs: dict[str, set[tuple[str, int]]] = {}
    method_stats: dict[str, dict[str, int]] = {}
    dr_max_abs_diff = 0.0
    dr_checked_count = 0
    rows_total = 0
    missing_raw_non_heldout = 0
    raw_present = 0
    csv_tasks: list[tuple[str, Path]] = []

    for rd in run_dirs:
        name = _rel_str(rd).replace("deliverables/r36/rl_harsh/runs/", "")
        sp = rd / "summary.json"
        if not sp.exists():
            errs.append(f"{name}: missing summary.json")
            continue
        s, jerr = _strict_json_load(sp)
        if jerr or not isinstance(s, dict):
            errs.append(f"{name}: invalid summary.json ({jerr})")
            continue

        is_harsh = str(s.get("level", "")).lower() == "harsh" or ("harsh" in name.lower())
        is_stress = str(s.get("level", "")).lower() == "stress" or ("stress" in name.lower())
        _check_common_physics_fields(name, s, errs, require_unit_scales=(not is_harsh and not is_stress))

        # Track method stats
        method = str(s.get("method", s.get("policy", s.get("controller", "unknown"))))
        ms = method_stats.setdefault(method, {"total": 0, "goal_ok": 0, "strict_pass": 0, "traversal_pass": 0, "raw_present": 0})
        ms["total"] += 1
        if s.get("goal_ok") is True:
            ms["goal_ok"] += 1
        if s.get("strict_pass") is True:
            ms["strict_pass"] += 1
        if s.get("traversal_pass") is True:
            ms["traversal_pass"] += 1

        is_heldout_pair = False
        if is_harsh:
            scene, seed = _infer_scene_seed(name, s)
            if scene in HELD_OUT_SCENES and seed in HELD_OUT_SEEDS:
                is_heldout_pair = True
                covered_pairs.add((scene, seed))
                method_pairs.setdefault(method, set()).add((scene, seed))
                ref = r35_refs.get((scene, seed))
                if ref is not None:
                    dr_checked_count += 1
                    for fk in ("mass_scale", "thrust_scale", "friction_scale"):
                        if fk not in s:
                            errs.append(f"{name}: harsh run missing {fk}")
                        else:
                            diff_v = abs(float(s[fk]) - float(ref[fk]))
                            if diff_v > dr_max_abs_diff:
                                dr_max_abs_diff = diff_v
                            if diff_v > 1e-6:
                                errs.append(f"{name}: {fk}={s[fk]} != R35 ref {ref[fk]}")
                    for fk in ("x_goal_m", "timeout_s", "flight_soc_init", "ground_soc_init", "flight_r_ohm"):
                        if fk in s and fk in ref:
                            diff_v = abs(float(s[fk]) - float(ref[fk]))
                            if diff_v > dr_max_abs_diff:
                                dr_max_abs_diff = diff_v
                            if diff_v > 1e-6:
                                errs.append(f"{name}: {fk}={s[fk]} != R35 ref {ref[fk]}")
                    if "derived_seed" in s and "derived_seed" in ref and int(s["derived_seed"]) != int(ref["derived_seed"]):
                        errs.append(f"{name}: derived_seed={s['derived_seed']} != R35 ref {ref['derived_seed']}")
                else:
                    warnings.append(f"{name}: no R35 ref found for ({scene}, {seed})")

        raw_p = rd / "raw.csv.gz"
        if raw_p.exists():
            raw_present += 1
            ms["raw_present"] += 1
            csv_tasks.append((name, raw_p))
        else:
            declares_raw = bool(s.get("raw_csv_gz")) or (s.get("raw_rows") or 0) > 0
            if is_heldout_pair or declares_raw:
                errs.append(f"{name}: missing raw.csv.gz (heldout={is_heldout_pair}, declared={declares_raw})")
            else:
                missing_raw_non_heldout += 1

    csv_results, executor_used = _validate_raw_csv_batch(csv_tasks, workers=workers)
    for name, _ in csv_tasks:
        cerr, stats = csv_results[name]
        rows_total += stats["rows"]
        if cerr:
            errs.append(cerr)

    expected_pairs = {(sc, sd) for sc in HELD_OUT_SCENES for sd in HELD_OUT_SEEDS}
    missing_pairs = sorted(expected_pairs - covered_pairs)
    if missing_pairs:
        errs.append(f"missing held-out R35 harsh pairs: {missing_pairs}")
    for method in sorted(method_pairs):
        mp_missing = sorted(expected_pairs - method_pairs[method])
        if mp_missing:
            errs.append(f"method {method} missing held-out R35 harsh pairs: {mp_missing}")
    if missing_raw_non_heldout > 0:
        warnings.append(
            f"{missing_raw_non_heldout} non-heldout extension runs store summary.json only (no raw.csv.gz); all {raw_present} saved raw.csv.gz (including held-out 12x4) verified"
        )

    rec.observed_only["track_b_summary"] = {
        "run_count": len(run_dirs),
        "raw_present": raw_present,
        "missing_raw_non_heldout": missing_raw_non_heldout,
        "held_out_covered": len(covered_pairs),
        "held_out_expected": len(expected_pairs),
        "dr_checked_runs": dr_checked_count,
        "dr_max_abs_diff": dr_max_abs_diff,
        "method_stats": method_stats,
        "total_csv_rows": rows_total,
        "csv_executor": executor_used,
    }
    status = "FAIL" if errs else ("WARN" if warnings else "PASS")
    rec.record(
        "B2_TRACK_B_PHYSICS",
        status,
        f"checked {len(run_dirs)} rl_harsh runs (raw={raw_present}); held_out={len(covered_pairs)}/12 across {len(method_pairs)} methods (dr_max_diff={dr_max_abs_diff:.2e}); csv={executor_used}; errors={len(errs)}, warnings={len(warnings)}",
        {
            "run_count": len(run_dirs),
            "raw_present": raw_present,
            "missing_raw_non_heldout": missing_raw_non_heldout,
            "dr_checked_runs": dr_checked_count,
            "dr_max_abs_diff": dr_max_abs_diff,
            "csv_executor": executor_used,
            "missing_pairs": missing_pairs,
            "method_stats": method_stats,
            "errors": errs[:40],
            "warnings": warnings[:20],
        },
    )


def check_b3_rl_artifacts(rec: AuditRecorder) -> None:
    rl_dir = R36_DELIV_DIR / "rl_harsh"
    if not rl_dir.exists():
        rec.ok("B3_RL_ARTIFACTS", False, f"missing {_rel_str(rl_dir)}")
        return
    errs: list[str] = []
    warnings: list[str] = []

    # Single-pass scan under deliverables/r36/rl_harsh (skipping runs/ subdir)
    zips: list[Path] = []
    alt_logs: list[Path] = []
    curve_imgs: list[Path] = []
    top_text_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(rl_dir):
        dp = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", "runs"))
        is_top = dp == rl_dir
        for fn in sorted(filenames):
            p = dp / fn
            low_fn = fn.lower()
            ext = p.suffix.lower()
            if ext == ".zip":
                zips.append(p)
            if "train" in low_fn and "log" in low_fn and ext in (".csv", ".json"):
                alt_logs.append(p)
            if ext in (".png", ".jpg", ".jpeg", ".svg") and any(k in p.stem.lower() for k in ("curve", "train", "reward", "learn")):
                if p.stat().st_size > 1024:
                    curve_imgs.append(p)
            if is_top and ext in (".json", ".csv", ".md"):
                top_text_files.append(p)

    # 1. Model checkpoint .zip
    valid_zips: list[str] = []
    for zp in zips:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                if names and zp.stat().st_size > 1024:
                    valid_zips.append(_rel_str(zp))
                else:
                    warnings.append(f"suspiciously empty/small zip: {_rel_str(zp)}")
        except Exception as exc:
            errs.append(f"corrupt zip {_rel_str(zp)}: {exc}")
    if not valid_zips:
        errs.append("no valid trained model .zip checkpoint found under deliverables/r36/rl_harsh/")

    # 2. Training log (CSV or JSON) with non-constant reward progression
    log_csv = rl_dir / "training_log.csv"
    log_file = log_csv if log_csv.exists() else (alt_logs[0] if alt_logs else None)
    log_info: dict[str, Any] = {}
    if log_file is None:
        errs.append("missing training_log.csv (or equivalent *train*log*.csv/.json)")
    else:
        log_info["file"] = _rel_str(log_file)
        if log_file.suffix.lower() == ".csv":
            with log_file.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            log_info["rows"] = len(rows)
            if len(rows) < 5:
                errs.append(f"{log_file.name}: too few rows ({len(rows)} < 5)")
            else:
                rew_col = next((c for c in rows[0] if any(k in c.lower() for k in ("rew", "return", "score"))), None)
                if rew_col is None:
                    warnings.append(f"{log_file.name}: no reward/return column found (cols={list(rows[0].keys())})")
                else:
                    vals = []
                    for r in rows:
                        try:
                            v = float(r[rew_col])
                            if not math.isfinite(v):
                                errs.append(f"{log_file.name}: non-finite reward {v}")
                                break
                            vals.append(v)
                        except Exception:
                            pass
                    if len(vals) >= 5:
                        vmin, vmax = min(vals), max(vals)
                        log_info["reward_col"] = rew_col
                        log_info["reward_min"] = vmin
                        log_info["reward_max"] = vmax
                        if abs(vmax - vmin) < 1e-12:
                            errs.append(f"{log_file.name}: reward column {rew_col!r} is strictly constant ({vmin})")
        else:
            data, jerr = _strict_json_load(log_file)
            if jerr:
                errs.append(f"{log_file.name}: invalid JSON ({jerr})")

    # 3. Learning curve plot image
    if not curve_imgs:
        errs.append("no learning curve plot image (*curve*/*train*/*reward*/*learn*.png/.svg) found")

    # 4. Three-way comparison evidence (r35_raw vs hysteresis_tuned vs rl)
    all_text_hits: set[str] = set()
    for p in top_text_files:
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        if "r35" in txt:
            all_text_hits.add("r35_raw")
        if "hyst" in txt:
            all_text_hits.add("hysteresis_tuned")
        if "rl" in txt or "ppo" in txt or "sac" in txt:
            all_text_hits.add("rl")
    missing_comp = sorted({"r35_raw", "hysteresis_tuned", "rl"} - all_text_hits)
    if missing_comp:
        errs.append(f"three-way comparison evidence missing groups: {missing_comp}")

    status = "FAIL" if errs else ("WARN" if warnings else "PASS")
    rec.record(
        "B3_RL_ARTIFACTS",
        status,
        f"zips={len(valid_zips)}, curves={len(curve_imgs)}, comp_groups={sorted(all_text_hits)}; errors={len(errs)}, warnings={len(warnings)}",
        {"valid_zips": valid_zips, "log": log_info, "curve_imgs": [_rel_str(p) for p in curve_imgs], "errors": errs, "warnings": warnings},
    )


def check_b4_research_verified(rec: AuditRecorder) -> None:
    res_dir = R36_DELIV_DIR / "research"
    rep = res_dir / "research_report.md"
    src_p = res_dir / "sources.json"
    errs: list[str] = []
    warnings: list[str] = []

    if not rep.exists() or rep.stat().st_size < 200:
        errs.append(f"missing or too short: {_rel_str(rep)}")
    if not src_p.exists():
        errs.append(f"missing: {_rel_str(src_p)}")
        rec.ok("B4_RESEARCH_VERIFIED", False, "; ".join(errs), {"errors": errs})
        return

    data, jerr = _strict_json_load(src_p)
    if jerr or data is None:
        errs.append(f"invalid sources.json: {jerr}")
        rec.ok("B4_RESEARCH_VERIFIED", False, "; ".join(errs), {"errors": errs})
        return

    entries: list[dict[str, Any]] = []
    if isinstance(data, list):
        entries = [x for x in data if isinstance(x, dict)]
    elif isinstance(data, dict):
        for k in ("sources", "references", "items", "entries"):
            if isinstance(data.get(k), list):
                entries = [x for x in data[k] if isinstance(x, dict)]
                break
        if not entries:
            entries = [v for v in data.values() if isinstance(v, dict) and "url" in v]

    total = len(entries)
    valid_urls = 0
    verified_cnt = 0
    for e in entries:
        url = str(e.get("url", "")).strip()
        if url.startswith("http://") or url.startswith("https://"):
            valid_urls += 1
        if e.get("verified_via_search") is True:
            verified_cnt += 1

    if total == 0:
        errs.append("sources.json contains 0 source entries")
    if valid_urls < total:
        errs.append(f"sources.json has {total - valid_urls} entries without valid http(s) URL")
    if total > 0 and verified_cnt == 0:
        errs.append("sources.json has 0 entries with verified_via_search == true")
    elif verified_cnt < total:
        warnings.append(f"sources.json verified_via_search: {verified_cnt}/{total}")

    rep_txt = rep.read_text(encoding="utf-8", errors="ignore").lower() if rep.exists() else ""
    cov_dyn = any(k in rep_txt for k in ("动态避障", "dynamic obstacle", "cbf", "dwa", "mpc", "orca", "vo"))
    cov_rl = any(k in rep_txt for k in ("抗横跳", "hysteresis", "rl", "ppo", "强化学习", "chatter", "switching"))
    if not (cov_dyn and cov_rl):
        errs.append(f"research_report.md topic coverage incomplete: dyn_avoid={cov_dyn}, rl_anti_chatter={cov_rl}")

    rec.observed_only["research_summary"] = {
        "total_sources": total,
        "valid_urls": valid_urls,
        "verified_via_search": verified_cnt,
        "covers_dyn_avoid": cov_dyn,
        "covers_rl_anti_chatter": cov_rl,
    }
    status = "FAIL" if errs else ("WARN" if warnings else "PASS")
    rec.record(
        "B4_RESEARCH_VERIFIED",
        status,
        f"sources={total}, valid_urls={valid_urls}, verified={verified_cnt}, topics=(dyn={cov_dyn}, rl={cov_rl})",
        {"errors": errs, "warnings": warnings},
    )


# ---------------------------------------------------------------------------
# Group C: Dual 2x2 videos, zero-bias isolation, frame QC & shm cleanup
# ---------------------------------------------------------------------------

def _find_zero_diff_records(obj: Any, prefix: str = "") -> list[tuple[str, float, Any]]:
    """Recursively collect (path, max_abs_diff, extra) entries from recording_on_vs_off blocks."""
    found: list[tuple[str, float, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            if "recording_on_vs_off" in k.lower() and isinstance(v, dict):
                if "max_abs_diff" in v:
                    try:
                        found.append((p, float(v["max_abs_diff"]), v.get("pass", v.get("pass_lt_1e12"))))
                    except Exception:
                        pass
                else:
                    # Nested per-video / per-panel dicts
                    for pk, pv in v.items():
                        if isinstance(pv, dict) and "max_abs_diff" in pv:
                            try:
                                found.append((f"{p}.{pk}", float(pv["max_abs_diff"]), pv.get("pass", pv.get("pass_lt_1e12"))))
                            except Exception:
                                pass
            else:
                found.extend(_find_zero_diff_records(v, p))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_find_zero_diff_records(item, f"{prefix}[{i}]"))
    return found


def check_c_videos(rec: AuditRecorder) -> None:
    vdir = R36_DELIV_DIR / "videos"

    # Single-pass scan under videos/ to collect MP4s, JSONs, and QC frames
    mp4s: list[Path] = []
    json_files: list[Path] = []
    frame_imgs: list[Path] = []
    if vdir.exists():
        for dirpath, dirnames, filenames in os.walk(vdir):
            dp = Path(dirpath)
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            is_top = dp == vdir
            for fn in sorted(filenames):
                p = dp / fn
                ext = p.suffix.lower()
                if is_top and ext == ".mp4":
                    mp4s.append(p)
                elif is_top and ext == ".json":
                    json_files.append(p)
                if ext in (".png", ".jpg", ".jpeg") and p.stat().st_size > 1024:
                    frame_imgs.append(p)

    # C3: frame QC artifacts + /dev/shm/r36_vid_tmp cleanup
    c3_errs: list[str] = []
    tmp_exists = TMP_VIDEO_DIR.exists()
    if tmp_exists:
        c3_errs.append(f"{TMP_VIDEO_DIR} still exists (residual temporary frames)")
    if len(frame_imgs) < 2:
        c3_errs.append(f"expected >= 2 extracted QC frame images under {_rel_str(vdir)}, found {len(frame_imgs)}")
    rec.ok(
        "C3_VIDEO_FRAMES_SHM_CLEAN",
        len(c3_errs) == 0,
        f"qc_frames={len(frame_imgs)}, shm_clean={not tmp_exists}" + ("" if not c3_errs else f"; {len(c3_errs)} issue(s)"),
        {"tmp_dir": str(TMP_VIDEO_DIR), "tmp_exists": tmp_exists, "qc_frame_count": len(frame_imgs), "errors": c3_errs},
    )

    if not vdir.exists():
        rec.ok("C1_VIDEO_FILES_FFPROBE", False, f"missing {_rel_str(vdir)}")
        rec.ok("C2_VIDEO_ZERO_BIAS", False, f"missing {_rel_str(vdir)}")
        return

    # C1: 2x2 MP4 files + ffprobe validation
    c1_errs: list[str] = []
    c1_warns: list[str] = []
    streams: dict[str, Any] = {}
    total_bytes = 0

    if len(mp4s) != 2:
        c1_errs.append(f"expected 2 MP4 files under {_rel_str(vdir)}, found {len(mp4s)}: {[p.name for p in mp4s]}")

    for vp in mp4s:
        sz = vp.stat().st_size
        total_bytes += sz
        if sz > MAX_SINGLE_VIDEO_BYTES:
            c1_errs.append(f"{vp.name}: size={sz} B > single limit 5 MiB")
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,nb_frames,nb_read_frames,r_frame_rate,duration",
                "-of",
                "json",
                str(vp),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            c1_errs.append(f"{vp.name}: ffprobe failed ({proc.stderr.strip()[:200]})")
            continue
        try:
            st = json.loads(proc.stdout)["streams"][0]
        except Exception as exc:
            c1_errs.append(f"{vp.name}: invalid ffprobe JSON ({exc})")
            continue
        st["size_bytes"] = sz
        st["size_mib"] = round(sz / (1024.0 ** 2), 3)
        st["sha256"] = _sha256_file(vp)
        streams[vp.name] = st
        if st.get("codec_name") != "h264":
            c1_errs.append(f"{vp.name}: codec_name={st.get('codec_name')!r} (expected 'h264')")
        if st.get("pix_fmt") != "yuv420p":
            c1_errs.append(f"{vp.name}: pix_fmt={st.get('pix_fmt')!r} (expected 'yuv420p')")
        nb_raw = st.get("nb_frames")
        nb_f = int(nb_raw) if str(nb_raw).isdigit() else int(st.get("nb_read_frames", -1))
        if nb_f <= 0:
            c1_errs.append(f"{vp.name}: invalid frame count {nb_f}")
        try:
            if float(st.get("duration", 0.0)) <= 0.0:
                c1_errs.append(f"{vp.name}: non-positive duration {st.get('duration')}")
        except Exception:
            c1_errs.append(f"{vp.name}: invalid duration {st.get('duration')!r}")

    if total_bytes > MAX_TOTAL_VIDEO_BYTES:
        c1_errs.append(f"total MP4 bytes={total_bytes} > limit 10 MiB")
    elif total_bytes > RECOMMENDED_TOTAL_VIDEO_BYTES:
        c1_warns.append(f"total MP4 {total_bytes / (1024.0 ** 2):.3f} MiB exceeds recommended 5.0 MiB (within 10.0 MiB hard limit)")

    rec.observed_only["video_summary"] = {
        "mp4_count": len(mp4s),
        "total_mp4_mib": round(total_bytes / (1024.0 ** 2), 3),
        "recommended_under_5mib": total_bytes <= RECOMMENDED_TOTAL_VIDEO_BYTES,
        "streams": streams,
    }
    status_c1 = "FAIL" if c1_errs else ("WARN" if c1_warns else "PASS")
    rec.record(
        "C1_VIDEO_FILES_FFPROBE",
        status_c1,
        f"mp4s={len(mp4s)}, total={total_bytes / (1024.0 ** 2):.3f} MiB (hard limit 10 MiB, single 5 MiB); errors={len(c1_errs)}, warnings={len(c1_warns)}",
        {"streams": streams, "errors": c1_errs, "warnings": c1_warns},
    )

    # C2: recording_on_vs_off zero-bias check from JSON metadata/reports under videos/
    zd_records: list[tuple[str, float, Any]] = []
    c2_errs: list[str] = []
    for jf in json_files:
        data, jerr = _strict_json_load(jf)
        if jerr:
            c2_errs.append(f"{jf.name}: invalid JSON ({jerr})")
            continue
        zd_records.extend(_find_zero_diff_records(data, prefix=jf.name))
        # Also cross-check video_sha256 / video_bytes parity if declared
        if isinstance(data, dict) and isinstance(data.get("videos"), dict):
            for k, ent in data["videos"].items():
                if not isinstance(ent, dict):
                    continue
                vp_raw = ent.get("video_path")
                if isinstance(vp_raw, str):
                    vp = Path(vp_raw)
                    vp = vp if vp.is_absolute() else (ROOT / vp)
                    if vp.exists():
                        if "video_bytes" in ent and int(ent["video_bytes"]) != vp.stat().st_size:
                            c2_errs.append(f"{jf.name}:{k} video_bytes mismatch")
                        if "video_sha256" in ent and str(ent["video_sha256"]) != _sha256_file(vp):
                            c2_errs.append(f"{jf.name}:{k} video_sha256 mismatch")

    if c2_errs:
        rec.record("C2_VIDEO_ZERO_BIAS", "FAIL", f"zero-bias/meta error(s): {len(c2_errs)}", {"errors": c2_errs, "records": zd_records})
    elif not zd_records:
        rec.record(
            "C2_VIDEO_ZERO_BIAS",
            "WARN",
            "no recording_on_vs_off zero-diff records found in videos/*.json (must disclose manually)",
            {"json_files": [p.name for p in json_files]},
        )
    else:
        bad = [(p, d, flg) for p, d, flg in zd_records if not (math.isfinite(d) and d < 1e-12) or flg is False]
        if bad:
            rec.record("C2_VIDEO_ZERO_BIAS", "FAIL", f"{len(bad)}/{len(zd_records)} recording_on_vs_off record(s) exceeded 1e-12 or failed", {"bad": bad, "all": zd_records})
        else:
            max_d = max(d for _, d, _ in zd_records)
            rec.record("C2_VIDEO_ZERO_BIAS", "PASS", f"verified {len(zd_records)} recording_on_vs_off record(s); max_abs_diff={max_d}", {"records": zd_records})


# ---------------------------------------------------------------------------
# Group D: Honesty & limitation disclosure checks
# ---------------------------------------------------------------------------

def _check_report_honesty(
    rec: AuditRecorder,
    assertion_id: str,
    report_path: Path,
    required_keywords: list[tuple[str, tuple[str, ...]]],
    has_real_failures: bool,
) -> None:
    if not report_path.exists() or report_path.stat().st_size < 100:
        rec.ok(assertion_id, False, f"missing or too short: {_rel_str(report_path)}")
        return
    txt = report_path.read_text(encoding="utf-8", errors="ignore").lower()
    missing_topics: list[str] = []
    for label, kws in required_keywords:
        if not any(kw in txt for kw in kws):
            missing_topics.append(label)
    warns: list[str] = []
    if has_real_failures and not any(k in txt for k in ("失败", "未通过", "碰撞", "超时", "fail", "collision", "timeout")):
        warns.append("runs contain failures/collisions, but report lacks explicit failure wording")
    status = "WARN" if (missing_topics or warns) else "PASS"
    rec.record(
        assertion_id,
        status,
        f"report bytes={report_path.stat().st_size}; missing_topics={missing_topics}, warnings={len(warns)}",
        {"path": _rel_str(report_path), "missing_topics": missing_topics, "warnings": warns},
    )


def check_d_honesty(rec: AuditRecorder) -> None:
    ta = rec.observed_only.get("track_a_summary", {})
    tb = rec.observed_only.get("track_b_summary", {})
    ta_fail = int(ta.get("goal_ok_count", 0)) < int(ta.get("run_count", 0)) or int(ta.get("collision_run_count", 0)) > 0
    tb_fail = True  # conservative check for harsh benchmark disclosure
    if isinstance(tb.get("method_stats"), dict) and tb["method_stats"]:
        tb_fail = any(v["goal_ok"] < v["total"] for v in tb["method_stats"].values())

    _check_report_honesty(
        rec,
        "D1_DYN_AVOID_HONESTY",
        R36_DELIV_DIR / "dyn_avoid/report.md",
        [
            ("limitations_or_weaknesses", ("短板", "局限", "不足", "风险", "限制", "limitation", "weakness")),
            ("failure_or_boundary_cases", ("失败", "未通过", "超时", "碰撞", "退化", "fail", "collision", "timeout")),
        ],
        has_real_failures=ta_fail,
    )
    _check_report_honesty(
        rec,
        "D2_RL_HARSH_HONESTY",
        R36_DELIV_DIR / "rl_harsh/report.md",
        [
            ("r35_baseline", ("r35", "raw", "基线")),
            ("hysteresis_comparison", ("滞环", "hysteresis")),
            ("limitations_or_gain_disclosure", ("短板", "局限", "不足", "有限", "退化", "增益", "未通过", "失败", "limitation", "tradeoff")),
        ],
        has_real_failures=tb_fail,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    default_workers = min(4, max(1, os.cpu_count() or 1))
    parser = argparse.ArgumentParser(description="R36 independent audit verifier")
    parser.add_argument("--mode", choices=("precheck", "full"), required=True)
    parser.add_argument("--save-baseline", action="store_true", help="Force regenerate baseline_protected_snapshot.json in precheck mode")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"Concurrent workers for raw.csv.gz checks (default: {default_workers})")
    parser.add_argument("--out", type=Path, default=None, help="Override output JSON report path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    phases_s: dict[str, float] = {}

    def _run_phase(label: str, fn: Any, *fargs: Any, **fkwargs: Any) -> None:
        t0 = time.perf_counter()
        fn(*fargs, **fkwargs)
        phases_s[label] = round(time.perf_counter() - t0, 4)

    rec = AuditRecorder()
    rec.observed_only["df_avail_gib"] = _disk_gib(ROOT)
    rec.observed_only["shm_avail_gib"] = _disk_gib(Path("/dev/shm"))

    # Group A always runs
    _run_phase("A1_R17_SHA", check_a1_r17_sha, rec)
    _run_phase("A2_R9_HW2_SHA", check_a2_r9_hw2_sha, rec)
    _run_phase("A3_LLVM_INTACT", check_a3_llvm_intact, rec)
    _run_phase("A4_DIR_ISOLATION", check_a4_dir_isolation, rec, mode=args.mode, save_baseline=args.save_baseline)
    _run_phase("A5_NO_CROSS_LEAK_STATIC", check_a5_static_leaks, rec, mode=args.mode)

    if args.mode == "full":
        _run_phase("B1_TRACK_A_PHYSICS", check_b1_track_a_physics, rec, workers=args.workers)
        _run_phase("B2_TRACK_B_PHYSICS", check_b2_track_b_physics, rec, workers=args.workers)
        _run_phase("B3_RL_ARTIFACTS", check_b3_rl_artifacts, rec)
        _run_phase("B4_RESEARCH_VERIFIED", check_b4_research_verified, rec)
        _run_phase("C_VIDEOS", check_c_videos, rec)
        _run_phase("D_HONESTY", check_d_honesty, rec)

    total_s = round(time.perf_counter() - t_start, 4)
    rec.observed_only["timing"] = {
        "total_s": total_s,
        "workers": max(1, args.workers),
        "single_thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "sha256_cache": dict(_SHA256_STATS),
        "ast_cache": dict(_AST_STATS),
        "phases_s": phases_s,
    }

    overall_pass = len(rec.failed_assertions) == 0
    report = {
        "schema_version": "r36-audit-report-v1",
        "mode": args.mode,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "duration_s": total_s,
        "overall_status": "PASS" if overall_pass else "FAIL",
        "passed_count": sum(1 for a in rec.assertions if a["status"] == "PASS"),
        "warn_count": len(rec.warn_assertions),
        "failed_count": len(rec.failed_assertions),
        "assertions": rec.assertions,
        "failed_assertions": rec.failed_assertions,
        "warn_assertions": rec.warn_assertions,
        "observed_only": rec.observed_only,
    }

    out_path = args.out if args.out is not None else (DEFAULT_PRECHECK_REPORT if args.mode == "precheck" else DEFAULT_FULL_REPORT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    print(f"=== R36 Independent Audit ({args.mode}) : {report['overall_status']} ({total_s:.3f}s) ===")
    for a in rec.assertions:
        print(f"  [{a['status']}] {a['id']}: {a['summary']}")
    if rec.observed_only["warnings"]:
        print(f"  [OBS_WARN] {len(rec.observed_only['warnings'])} warning(s)")
        for w in rec.observed_only["warnings"][:10]:
            print(f"    - ({w['code']}) {w['location']}: {w['detail']}")
    print(
        f"  [PERF] total={total_s:.3f}s workers={max(1, args.workers)} "
        f"sha256_hits={_SHA256_STATS['hits']} sha256_misses={_SHA256_STATS['misses']} "
        f"manifest_seeded={_SHA256_STATS['manifest_seeded']} "
        f"ast_hits={_AST_STATS['hits']} ast_misses={_AST_STATS['misses']}"
    )
    print(f"  [RECORD] df_avail_gib={rec.observed_only['df_avail_gib']}, shm_avail_gib={rec.observed_only['shm_avail_gib']}")
    print(f"  [REPORT] {_rel_str(out_path)}")

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
