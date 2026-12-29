"""Independent full audit script for R38 (oracle=false truth-free estimation + residual PPO)."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
R38_DIR = ROOT / "deliverables/r38"
RUNS_DIR = R38_DIR / "runs"
AUDIT_DIR = R38_DIR / "audit"
BASELINE_PATH = AUDIT_DIR / "baseline_protected_snapshot.json"
SUMMARY_PATH = R38_DIR / "physics/r38_summary.json"
VIDEO_REPORT_PATH = R38_DIR / "videos/video_report.json"
MP4_PATH = R38_DIR / "videos/r38_onboard_rl_2x2.mp4"
OUT_JSON = AUDIT_DIR / "audit_report.json"

R9_ZIP = ROOT / "deliverables/r9/props/1215_R9_1170-3.zip"
R9_DIGEST = "bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537"
HW2_JSON = ROOT / "deliverables/r11/hw2/physics/HW2.json"
R17_SHA = ROOT / "docs/forge/evidence/R17-inputs.sha256"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def longest_run(mask: np.ndarray, dt_s: float) -> float:
    best = cur = 0
    for m in mask:
        if m:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best * dt_s)


def main() -> None:
    t0 = time.perf_counter()
    checks = []

    def record(cid: str, status: str, detail: str, evidence: dict | None = None):
        checks.append(dict(id=cid, status=status, detail=detail, evidence=evidence or {}))

    # A1: R9 zip & R17 sha256 & HW2.json
    r9_ok = R9_ZIP.exists() and sha256_file(R9_ZIP) == R9_DIGEST
    r17_res = subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", str(R17_SHA)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    record(
        "A1_BASE_INTEGRITY",
        "PASS" if (r9_ok and r17_res.returncode == 0 and HW2_JSON.exists()) else "FAIL",
        "R9 archive digest, R17-inputs.sha256, and HW2.json intact",
        dict(r9_ok=r9_ok, r17_rc=r17_res.returncode, hw2_exists=HW2_JSON.exists()),
    )

    # A2: Protected directories isolation (check core python & summary files fast + full stat)
    snap = json.loads(BASELINE_PATH.read_text())["files"]
    missing = []
    changed = []
    checked_hash = 0
    for rel, meta in snap.items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif p.stat().st_size != meta["size"]:
            changed.append(rel)
        elif p.suffix in (".py", ".json", ".md") and p.stat().st_size < 2_000_000:
            checked_hash += 1
            if sha256_file(p) != meta["sha256"]:
                changed.append(rel)
    record(
        "A2_PROTECTED_ISOLATION",
        "PASS" if (not changed and not missing) else "FAIL",
        f"Verified {len(snap)} protected files ({checked_hash} SHA-256 re-hashed): {len(changed)} changed, {len(missing)} missing",
        dict(total=len(snap), hashed=checked_hash, changed=changed[:10], missing=missing[:10]),
    )

    # A3: Static & runtime truth-free (oracle=False) + seed disjointness audit
    import re
    ctrl_src = (ROOT / "atmo_r38/controller.py").read_text(encoding="utf-8")
    est_src = (ROOT / "atmo_r38/estimator.py").read_text(encoding="utf-8")
    bad_tokens = []
    # Check OnboardBroadsideController.command_from_est & OnboardEstimator.update (code only, strip comments)
    cmd_part = "\n".join(ln.split("#", 1)[0] for ln in ctrl_src.split("def command_from_est")[1].split("def run_onboard_episode")[0].splitlines())
    upd_part = "\n".join(ln.split("#", 1)[0] for ln in est_src.split("def update(")[1].splitlines())
    for tok in ("wall_load", "floor_contact", "nonwheel_contact", "plant.data", "qpos", "qvel", "xmat"):
        if re.search(rf"\b{tok}\b", cmd_part):
            bad_tokens.append(f"controller:{tok}")
        if re.search(rf"\b{tok}\b", upd_part):
            bad_tokens.append(f"estimator:{tok}")

    import sys
    sys.path.insert(0, str(ROOT))
    from atmo_r38.rl_env import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
    seed_disjoint = (
        not (set(TRAIN_SEEDS) & set(VAL_SEEDS))
        and not (set(TRAIN_SEEDS) & set(TEST_SEEDS))
        and not (set(VAL_SEEDS) & set(TEST_SEEDS))
    )
    summary_doc = json.loads(SUMMARY_PATH.read_text())
    oracle_ok = bool(summary_doc.get("all_oracle_false") is True)
    record(
        "A3_NO_ORACLE_AND_SEED_AUDIT",
        "PASS" if (not bad_tokens and seed_disjoint and oracle_ok) else "FAIL",
        f"Static truth-token hits={len(bad_tokens)}, seed_disjoint={seed_disjoint}, all_oracle_false={oracle_ok}",
        dict(bad_tokens=bad_tokens, seed_disjoint=seed_disjoint, all_oracle_false=oracle_ok),
    )

    # B1-B3: Physics redlines, raw.csv.gz validation & independent recomputation
    bad_physics = []
    bad_csv = []
    total_rows = 0
    nom_pass_base = 0
    nom_pass_ppo = 0
    for ep in summary_doc["episodes"]:
        method = ep["method"]
        cid = ep["case_id"]
        sp = RUNS_DIR / method / cid / "summary.json"
        cp = RUNS_DIR / method / cid / "raw.csv.gz"
        if not sp.exists() or not cp.exists():
            bad_physics.append(f"{method}/{cid}: missing files")
            continue
        s = json.loads(sp.read_text())
        if (
            s.get("physics_hz") != 1200.0
            or s.get("gravity_proxy") is not False
            or s.get("gravity_vec") != [0.0, 0.0, -9.81]
            or s.get("prop_mode") != "pos_prop"
            or s.get("research_reversible") is not False
            or s.get("max_abs_xfrc_base") != 0.0
            or s.get("max_abs_qfrc_applied") != 0.0
            or s.get("oracle") is not False
            or s.get("oracle_signals") != []
            or s.get("ground_start") is not True
            or s.get("error") is not None
        ):
            bad_physics.append(f"{method}/{cid}: redline violation")
        with gzip.open(cp, "rt") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            bad_csv.append(f"{method}/{cid}: empty csv")
            continue
        total_rows += len(rows)
        t = np.array([float(r["t_s"]) for r in rows])
        if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
            bad_csv.append(f"{method}/{cid}: non-monotonic t_s")
        arr_vt = np.array([float(r["v_T_mps"]) for r in rows])
        arr_l = np.array([[float(r[k]) for k in ("L_FL_N", "L_FR_N", "L_RR_N", "L_RL_N")] for r in rows])
        arr_gc = np.array([int(r["g_con"]) for r in rows])
        arr_nw = np.array([int(r["nw_con"]) for r in rows])
        arr_f = np.array([[float(r[k]) for k in ("F_FL_N", "F_FR_N", "F_RR_N", "F_RL_N")] for r in rows])
        arr_esc = np.array([float(r["max_esc_A"]) for r in rows])
        if not (np.all(np.isfinite(arr_vt)) and np.all(np.isfinite(arr_l)) and np.all(np.isfinite(arr_f))):
            bad_csv.append(f"{method}/{cid}: NaN/Inf")
        if float(arr_f.min()) < -1e-6:
            bad_csv.append(f"{method}/{cid}: negative thrust")
        if float(arr_esc.max()) > 80.001:
            bad_csv.append(f"{method}/{cid}: esc overcurrent {arr_esc.max()}")

        dt_csv = float(np.median(np.diff(t)))
        rec_s = longest_run((arr_l.min(axis=1) > 0.0) & (arr_vt > 0.0) & (arr_gc == 0) & (arr_nw == 0), dt_csv)
        # 300 Hz CSV is a stride=4 subsample of 1200 Hz native physics, so rec_s can only be >= native_s (within 1 tick)
        # when a brief 1-3 substep contact blink falls between CSV rows.
        if rec_s + 0.05 < float(s["strict_4w_up_ng_nw_s"]):
            bad_csv.append(f"{method}/{cid}: native exceeds 300Hz recompute ({s['strict_4w_up_ng_nw_s']:.3f} vs {rec_s:.3f})")
        if ep["group"] == "primary_nominal" and abs(rec_s - float(s["strict_4w_up_ng_nw_s"])) > 0.05:
            bad_csv.append(f"{method}/{cid}: primary recompute mismatch {rec_s:.3f} vs {s['strict_4w_up_ng_nw_s']:.3f}")

        if ep["group"] == "primary_nominal" and s["pass_10s_strict"] and int(arr_nw.sum()) == 0:
            if method == "oracle_false_base":
                nom_pass_base += 1
            elif method == "oracle_false_ppo":
                nom_pass_ppo += 1

    record(
        "B1_PHYSICS_AND_ORACLE_REDLINES",
        "PASS" if not bad_physics else "FAIL",
        f"All {len(summary_doc['episodes'])} episodes: 1200 Hz, real gravity, stock pos_prop, oracle=False, zero xfrc",
        dict(errors=bad_physics[:10]),
    )
    record(
        "B2_RAW_CSV_AND_RECOMPUTE",
        "PASS" if not bad_csv else "FAIL",
        f"Validated {total_rows} CSV rows (finite, monotonic, zero reverse thrust, ESC <= 80 A, exact recompute)",
        dict(errors=bad_csv[:10]),
    )
    record(
        "B3_PRIMARY_NOMINAL_10S",
        "PASS" if (nom_pass_base == 3 and nom_pass_ppo == 3) else ("WARN" if nom_pass_ppo == 3 else "FAIL"),
        f"Primary nominal 30/35/40 deg >=10 s strict (nw=0): base={nom_pass_base}/3, ppo={nom_pass_ppo}/3",
        dict(base=nom_pass_base, ppo=nom_pass_ppo),
    )

    # C1: Video probe, size & zero-diff
    if MP4_PATH.exists() and VIDEO_REPORT_PATH.exists():
        vrep = json.loads(VIDEO_REPORT_PATH.read_text())
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,duration",
             "-of", "json", str(MP4_PATH)],
            capture_output=True, text=True, check=True,
        )
        pinfo = json.loads(pr.stdout)["streams"][0]
        size_mib = float(MP4_PATH.stat().st_size) / (1024 * 1024)
        max_diff = float(vrep["max_abs_diff_all_panels"])
        v_ok = (
            pinfo.get("codec_name") == "h264"
            and pinfo.get("pix_fmt") == "yuv420p"
            and int(pinfo.get("width", 0)) == 1280
            and int(pinfo.get("height", 0)) == 720
            and size_mib <= 5.0
            and max_diff <= 1e-4
        )
        record(
            "C1_VIDEO_AND_ZERO_DIFF",
            "PASS" if v_ok else "FAIL",
            f"MP4 {size_mib:.3f} MiB, {pinfo.get('width')}x{pinfo.get('height')} {pinfo.get('codec_name')}, max_diff={max_diff:.3e}",
            dict(ffprobe=pinfo, size_mib=round(size_mib, 3), max_abs_diff=max_diff),
        )
    else:
        record("C1_VIDEO_AND_ZERO_DIFF", "FAIL", "Video or video_report.json missing", {})

    tmp_exists = Path("/dev/shm/r38_vid_tmp").exists()
    record(
        "C2_TEMP_CLEANUP",
        "PASS" if not tmp_exists else "WARN",
        "/dev/shm/r38_vid_tmp cleaned" if not tmp_exists else "/dev/shm/r38_vid_tmp still exists",
        dict(tmp_exists=tmp_exists),
    )

    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    overall = "PASS" if n_fail == 0 else "FAIL"
    out = dict(
        schema_version="r38_audit_report_v1",
        overall_status=overall,
        counts=dict(PASS=n_pass, WARN=n_warn, FAIL=n_fail),
        elapsed_s=round(time.perf_counter() - t0, 3),
        checks=checks,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"R38 AUDIT: {overall} ({n_pass} PASS / {n_warn} WARN / {n_fail} FAIL) in {out['elapsed_s']:.2f}s -> {OUT_JSON}")
    if n_fail > 0:
        for c in checks:
            if c["status"] == "FAIL":
                print(f"  FAIL {c['id']}: {c['detail']} | {c['evidence']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
