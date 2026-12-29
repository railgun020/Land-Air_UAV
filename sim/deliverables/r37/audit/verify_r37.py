"""Independent full audit script for R37 (stock broadside continuous ground-to-wall 10s+ climb)."""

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
R37_DIR = ROOT / "deliverables/r37"
RUNS_DIR = R37_DIR / "runs"
AUDIT_DIR = R37_DIR / "audit"
BASELINE_PATH = AUDIT_DIR / "baseline_protected_snapshot.json"
SUMMARY_PATH = R37_DIR / "physics/r37_summary.json"
VIDEO_REPORT_PATH = R37_DIR / "videos/video_report.json"
MP4_PATH = R37_DIR / "videos/r37_stock_broadside_2x2.mp4"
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


def main():
    t0 = time.perf_counter()
    checks = []

    def record(cid: str, status: str, detail: str, evidence: dict | None = None):
        checks.append(dict(id=cid, status=status, detail=detail, evidence=evidence or {}))

    # A1: R9 zip & R17 sha256 integrity
    r9_ok = R9_ZIP.exists() and sha256_file(R9_ZIP) == R9_DIGEST
    r17_res = subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", str(R17_SHA)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    record(
        "A1_BASE_INTEGRITY",
        "PASS" if (r9_ok and r17_res.returncode == 0 and HW2_JSON.exists()) else "FAIL",
        "R9 archive digest & R17-inputs.sha256 (33/33) & HW2.json intact",
        dict(r9_ok=r9_ok, r17_rc=r17_res.returncode, hw2_exists=HW2_JSON.exists()),
    )

    # A2: Protected directories zero-diff snapshot check
    snap = json.loads(BASELINE_PATH.read_text())["files"]
    changed = []
    missing = []
    for rel, meta in snap.items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif p.stat().st_size != meta["size"] or sha256_file(p) != meta["sha256"]:
            changed.append(rel)
    record(
        "A2_PROTECTED_ISOLATION",
        "PASS" if (not changed and not missing) else "FAIL",
        f"Checked {len(snap)} protected files: {len(changed)} changed, {len(missing)} missing",
        dict(total=len(snap), changed=changed[:10], missing=missing[:10]),
    )

    # B1-B3: Physics, stock hardware, CSV finiteness & independent strict-run recomputation
    summary_doc = json.loads(SUMMARY_PATH.read_text())
    bad_physics = []
    bad_csv = []
    recomputed = {}
    primary_ok = 0
    primary_total = 0
    total_rows = 0

    for c in summary_doc["cases"]:
        cid = c["case_id"]
        sp = RUNS_DIR / cid / "summary.json"
        cp = RUNS_DIR / cid / "raw.csv.gz"
        if not sp.exists() or not cp.exists():
            bad_physics.append(f"{cid}: missing files")
            continue
        s = json.loads(sp.read_text())
        errs = []
        if s.get("physics_hz") != 1200.0:
            errs.append("physics_hz!=1200")
        if s.get("gravity_proxy") is not False:
            errs.append("gravity_proxy!=False")
        if s.get("gravity_vec") != [0.0, 0.0, -9.81]:
            errs.append("gravity_vec")
        if s.get("prop_mode") != "pos_prop" or s.get("research_reversible") is not False:
            errs.append("not_stock_pos_prop")
        if s.get("max_abs_xfrc_base") != 0.0 or s.get("max_abs_qfrc_applied") != 0.0:
            errs.append("nonzero_xfrc")
        if s.get("wall_load_source") != "wall_0_only":
            errs.append("wall_load_source")
        if s.get("ground_start") is not True:
            errs.append("not_ground_start")
        if s.get("error") is not None:
            errs.append(f"error={s.get('error')}")
        if errs:
            bad_physics.append(f"{cid}: {errs}")

        # Verify raw.csv.gz finiteness, monotonicity, and independently recompute 300 Hz strict run
        with gzip.open(cp, "rt") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            bad_csv.append(f"{cid}: empty csv")
            continue
        total_rows += len(rows)
        t = np.array([float(r["t_s"]) for r in rows])
        if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
            bad_csv.append(f"{cid}: non-monotonic t_s")
        arr_vt = np.array([float(r["v_T_mps"]) for r in rows])
        arr_l = np.array([[float(r[k]) for k in ("L_FL_N", "L_FR_N", "L_RR_N", "L_RL_N")] for r in rows])
        arr_gc = np.array([int(r["g_con"]) for r in rows])
        arr_nw = np.array([int(r["nw_con"]) for r in rows])
        arr_f = np.array([[float(r[k]) for k in ("F_FL_N", "F_FR_N", "F_RR_N", "F_RL_N")] for r in rows])
        arr_esc = np.array([float(r["max_esc_A"]) for r in rows])
        if not (np.all(np.isfinite(arr_vt)) and np.all(np.isfinite(arr_l)) and np.all(np.isfinite(arr_f))):
            bad_csv.append(f"{cid}: NaN/Inf in csv")
        if float(arr_f.min()) < -1e-6:
            bad_csv.append(f"{cid}: negative thrust {arr_f.min()}")
        if float(arr_esc.max()) > 80.001:
            bad_csv.append(f"{cid}: esc overcurrent {arr_esc.max()}")

        dt_csv = float(np.median(np.diff(t)))
        rec_s = longest_run((arr_l.min(axis=1) > 0.0) & (arr_vt > 0.0) & (arr_gc == 0) & (arr_nw == 0), dt_csv)
        diff_s = abs(rec_s - float(s["strict_4w_up_ng_nw_s"]))
        recomputed[cid] = dict(
            raw_300hz_s=round(rec_s, 3),
            native_1200hz_s=round(float(s["strict_4w_up_ng_nw_s"]), 3),
            diff_s=round(diff_s, 4),
            pass_10s=bool(s["pass_10s_strict"]),
            nw_sum=int(arr_nw.sum()),
        )
        if c["group"] == "primary":
            primary_total += 1
            if s["pass_10s_strict"] and rec_s >= 10.0 and int(arr_nw.sum()) == 0:
                primary_ok += 1

    record(
        "B1_PHYSICS_REDLINES",
        "PASS" if not bad_physics else "FAIL",
        f"All {len(summary_doc['cases'])} cases: 1200 Hz, real gravity, stock pos_prop, ground_start=True, zero xfrc",
        dict(errors=bad_physics),
    )
    record(
        "B2_RAW_CSV_AND_RECOMPUTE",
        "PASS" if not bad_csv else "FAIL",
        f"Validated {total_rows} CSV rows (finite, monotonic, zero negative thrust, ESC <= 80 A)",
        dict(errors=bad_csv, recomputed=recomputed),
    )
    record(
        "B3_PRIMARY_10S_CONTINUOUS",
        "PASS" if (primary_ok == primary_total and primary_total == 3) else "FAIL",
        f"Primary targets passing >=10 s strict continuous 4w_up_ng_nw (nw=0): {primary_ok}/{primary_total}",
        dict(primary_ok=primary_ok, primary_total=primary_total),
    )

    # C1: Video probe, size, and zero-diff audit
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
            and max_diff <= 1e-6
        )
        record(
            "C1_VIDEO_AND_ZERO_DIFF",
            "PASS" if v_ok else "FAIL",
            f"MP4 {size_mib:.3f} MiB, {pinfo.get('width')}x{pinfo.get('height')} {pinfo.get('codec_name')}, max_diff={max_diff:.3e}",
            dict(ffprobe=pinfo, size_mib=round(size_mib, 3), max_abs_diff=max_diff),
        )
    else:
        record("C1_VIDEO_AND_ZERO_DIFF", "FAIL", "Video or video_report.json missing", {})

    # C2: tmp cleanup check
    tmp_exists = Path("/dev/shm/r37_vid_tmp").exists()
    record(
        "C2_TEMP_CLEANUP",
        "PASS" if not tmp_exists else "WARN",
        "/dev/shm/r37_vid_tmp cleaned" if not tmp_exists else "/dev/shm/r37_vid_tmp still exists",
        dict(tmp_exists=tmp_exists),
    )

    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    overall = "PASS" if n_fail == 0 else "FAIL"
    out = dict(
        schema_version="r37_audit_report_v1",
        overall_status=overall,
        counts=dict(PASS=n_pass, WARN=n_warn, FAIL=n_fail),
        elapsed_s=round(time.perf_counter() - t0, 3),
        checks=checks,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"R37 AUDIT: {overall} ({n_pass} PASS / {n_warn} WARN / {n_fail} FAIL) in {out['elapsed_s']:.2f}s -> {OUT_JSON}")
    if n_fail > 0:
        for c in checks:
            if c["status"] == "FAIL":
                print(f"  FAIL {c['id']}: {c['detail']} | {c['evidence']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
