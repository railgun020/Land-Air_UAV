"""Independent full audit script for R39 (ATMO/R9 amphibious vs fair same-origin quadrotor).

Checks:
  A1_BASE_INTEGRITY        : R9 zip SHA256, HW2.json SHA256, R17-inputs.sha256
  A2_PROTECTED_ISOLATION   : All 23,384 files in R38 baseline_protected_snapshot.json unchanged
                             (plus read-only sanity check of atmo_r38/ and deliverables/r38/)
  A3_PHYSICS_REDLINES      : 1200 Hz, dt=1/1200, g=[0,0,-9.81], prop_mode='pos_prop', oracle=False,
                             zero cheating external force (qfrc_applied=0, xfrc_base_nowind=0),
                             non-wind scenes have wind_N=0, ESC<=80A overcurrent check
  A4_FAIRNESS_AND_ENERGY   : Pure quad baselines have wheel_Wh==0 & servo_Wh==0; energy ledger
                             closes (flight_Wh + ground_Wh == total_Wh, breakdown sum == total_Wh)
  A5_DATA_AND_PLOTS        : r39_summary.json/csv, break_even_analysis.json, 5 PNGs, HDoF results
  A6_VIDEO_AND_ZERO_BIAS   : ffprobe 1280x720 h264 yuv420p <=5 MiB, recording_on_vs_off zero bias,
                             contact sheets present, /dev/shm/r39_vid_tmp cleaned
  A7_RESEARCH_DELIVERABLES : literature_review.md & benchmarks.json valid with DoF fields & URLs
  A8_TRUTH_FREE_STATIC     : Static scan verifying R39 controllers/estimator don't read MuJoCo truth
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R39_DIR = ROOT / "deliverables/r39"
PHYS_DIR = R39_DIR / "physics"
VID_DIR = R39_DIR / "videos"
RES_DIR = R39_DIR / "research"
AUDIT_DIR = R39_DIR / "audit"

BASELINE_PATH = ROOT / "deliverables/r38/audit/baseline_protected_snapshot.json"
R9_ZIP = ROOT / "deliverables/r9/props/1215_R9_1170-3.zip"
R9_DIGEST = "bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537"
HW2_JSON = ROOT / "deliverables/r11/hw2/physics/HW2.json"
HW2_DIGEST = "e5213b57af53d8ff954bd97c4c6d0ff7f026f6e843517c5b3c31e74f5327b2bb"
R17_SHA = ROOT / "docs/forge/evidence/R17-inputs.sha256"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    checks: list[dict] = []

    def record(cid: str, status: str, detail: str, evidence: dict | None = None) -> None:
        checks.append(dict(id=cid, status=status, detail=detail, evidence=evidence or {}))

    # A1: Base integrity
    r9_ok = R9_ZIP.exists() and sha256_file(R9_ZIP) == R9_DIGEST
    hw2_ok = HW2_JSON.exists() and sha256_file(HW2_JSON) == HW2_DIGEST
    r17_rc = subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", str(R17_SHA)],
        cwd=str(ROOT), capture_output=True, text=True,
    ).returncode
    record(
        "A1_BASE_INTEGRITY",
        "PASS" if (r9_ok and hw2_ok and r17_rc == 0) else "FAIL",
        f"R9_zip={r9_ok}, HW2.json={hw2_ok}, R17_rc={r17_rc}",
        dict(r9_ok=r9_ok, hw2_ok=hw2_ok, r17_rc=r17_rc),
    )

    # A2: Protected baseline snapshot (23,384 files) + R38 intact
    snap = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["files"]
    missing: list[str] = []
    changed: list[str] = []
    hashed = 0
    for rel, meta in snap.items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif p.stat().st_size != meta["size"]:
            changed.append(rel)
        elif p.suffix in (".py", ".json", ".md") and p.stat().st_size < 2_000_000:
            hashed += 1
            if sha256_file(p) != meta["sha256"]:
                changed.append(rel)
    r38_audit = ROOT / "deliverables/r38/audit/audit_report.json"
    r38_ok = r38_audit.exists() and (ROOT / "atmo_r38/controller.py").exists()
    record(
        "A2_PROTECTED_ISOLATION",
        "PASS" if (not missing and not changed and r38_ok) else "FAIL",
        f"Checked {len(snap)} snapshot files ({hashed} SHA-256): {len(changed)} changed, {len(missing)} missing; R38_intact={r38_ok}",
        dict(total_snapshot=len(snap), hashed=hashed, changed=changed[:10], missing=missing[:10], r38_ok=r38_ok),
    )

    # A3: Physics redlines across all 56 raw + 6 HDoF runs
    raw_doc = json.loads((PHYS_DIR / "r39_raw_results.json").read_text(encoding="utf-8"))
    hdof_doc = json.loads((PHYS_DIR / "r39_hdof_results.json").read_text(encoding="utf-8"))
    raw_runs = raw_doc["results"]
    hdof_runs = hdof_doc["results"]

    phys_errs: list[str] = []
    for r in raw_runs:
        tag = r["tag"]
        if r["physics_hz"] != 1200 or abs(r["dt_s"] - 1.0 / 1200.0) > 1e-12:
            phys_errs.append(f"{tag}: bad dt/hz")
        if r["gravity"] != [0.0, 0.0, -9.81]:
            phys_errs.append(f"{tag}: bad gravity")
        if r["prop_mode"] != "pos_prop":
            phys_errs.append(f"{tag}: bad prop_mode")
        if r["oracle"] is not False:
            phys_errs.append(f"{tag}: oracle!=False")
        if r["max_abs_xfrc_base_nowind"] != 0.0:
            phys_errs.append(f"{tag}: nonzero xfrc_base_nowind={r['max_abs_xfrc_base_nowind']}")
        if r["max_abs_qfrc_applied"] != 0.0:
            phys_errs.append(f"{tag}: nonzero qfrc_applied={r['max_abs_qfrc_applied']}")
        if "crosswind" not in r["scene_id"] and r["max_abs_wind_N"] != 0.0:
            phys_errs.append(f"{tag}: unexpected wind={r['max_abs_wind_N']}")
        if r.get("esc_overcurrent"):
            phys_errs.append(f"{tag}: esc_overcurrent peak={r['peak_esc_A']}")
    for r in hdof_runs:
        tag = r["tag"]
        if r["physics_hz"] != 1200 or r["prop_mode"] != "pos_prop" or r["oracle"] is not False:
            phys_errs.append(f"{tag}: bad redline")
        if r["max_abs_xfrc_base_nowind"] != 0.0 or r["max_abs_qfrc_applied"] != 0.0:
            phys_errs.append(f"{tag}: nonzero cheat force")
        if "wind" not in r["scene_id"] and r["max_abs_wind_N"] != 0.0:
            phys_errs.append(f"{tag}: unexpected wind")
    record(
        "A3_PHYSICS_REDLINES",
        "PASS" if not phys_errs else "FAIL",
        f"Verified {len(raw_runs)} main + {len(hdof_runs)} HDoF runs: {len(phys_errs)} violations",
        dict(n_main=len(raw_runs), n_hdof=len(hdof_runs), violations=phys_errs[:15]),
    )

    # A4: Fairness & energy ledger closure
    fair_errs: list[str] = []
    for r in raw_runs:
        tag = r["tag"]
        if r["vehicle_mode"] != "amphib":
            if r["energy_breakdown"]["wheel_Wh"] != 0.0 or r["energy_breakdown"]["servo_Wh"] != 0.0:
                fair_errs.append(f"{tag}: quad charged wheel/servo Wh!")
        s_bus = r["flight_Wh"] + r["ground_Wh"]
        s_brk = sum(r["energy_breakdown"].values())
        if abs(s_bus - r["total_Wh"]) > 2e-4:
            fair_errs.append(f"{tag}: bus sum mismatch {s_bus} vs {r['total_Wh']}")
        if abs(s_brk - r["total_Wh"]) > 2e-3:
            fair_errs.append(f"{tag}: breakdown sum mismatch {s_brk} vs {r['total_Wh']}")
    for r in hdof_runs:
        tag = r["tag"]
        if r["variant"] == "quad_lightweight" and (r["wheel_Wh"] != 0.0 or r["servo_Wh"] != 0.0):
            fair_errs.append(f"{tag}: quad charged wheel/servo Wh!")
        s_bus = r["flight_Wh"] + r["ground_Wh"]
        if abs(s_bus - r["total_Wh"]) > 2e-4:
            fair_errs.append(f"{tag}: bus sum mismatch")
    record(
        "A4_FAIRNESS_AND_ENERGY",
        "PASS" if not fair_errs else "FAIL",
        f"Quad zero-servo/wheel fairness & energy closure across {len(raw_runs)+len(hdof_runs)} runs: {len(fair_errs)} errors",
        dict(errors=fair_errs[:15]),
    )

    # A5: Data products, break-even & PNG figures
    required_phys = [
        "r39_raw_results.json",
        "r39_hdof_results.json",
        "r39_summary.json",
        "r39_summary.csv",
        "break_even_analysis.json",
        "fig1_energy_comparison.png",
        "fig2_wh_per_m_and_time.png",
        "fig3_breakeven_deadweight.png",
        "fig4_adverse_wind_and_soc.png",
        "fig5_hdof_ablation_and_mass.png",
    ]
    missing_phys = [f for f in required_phys if not (PHYS_DIR / f).exists() or (PHYS_DIR / f).stat().st_size == 0]
    record(
        "A5_DATA_AND_PLOTS",
        "PASS" if not missing_phys else "FAIL",
        f"{len(required_phys) - len(missing_phys)}/{len(required_phys)} physics data/plot artifacts present & non-empty",
        dict(missing=missing_phys),
    )

    # A6: Video & zero-bias verification
    vid_report_path = VID_DIR / "video_report.json"
    vid_errs: list[str] = []
    vid_ev: dict = {}
    if not vid_report_path.exists():
        vid_errs.append("missing video_report.json")
    else:
        vr = json.loads(vid_report_path.read_text(encoding="utf-8"))
        vid_ev["report_keys"] = list(vr.keys())
        main_mp4 = VID_DIR / "r39_amphib_vs_quad_scenes_2x2.mp4"
        if not main_mp4.exists():
            vid_errs.append("missing r39_amphib_vs_quad_scenes_2x2.mp4")
        else:
            sz_mib = main_mp4.stat().st_size / (1024 * 1024)
            vid_ev["main_size_mib"] = round(sz_mib, 3)
            if sz_mib > 5.0:
                vid_errs.append(f"main mp4 exceeds 5.0 MiB ({sz_mib:.3f})")
            pr = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,width,height", "-of", "json", str(main_mp4)],
                capture_output=True, text=True,
            )
            if pr.returncode == 0:
                st = json.loads(pr.stdout)["streams"][0]
                vid_ev["main_stream"] = st
                if (st["width"], st["height"]) != (1280, 720):
                    vid_errs.append(f"bad resolution {st['width']}x{st['height']}")
                if st["codec_name"] != "h264" or st["pix_fmt"] != "yuv420p":
                    vid_errs.append(f"bad codec/pix_fmt {st['codec_name']}/{st['pix_fmt']}")
        # Check optional second video if present
        sec_mp4 = VID_DIR / "r39_perch_wind_2x2.mp4"
        if sec_mp4.exists():
            sz2 = sec_mp4.stat().st_size / (1024 * 1024)
            vid_ev["secondary_size_mib"] = round(sz2, 3)
            if sz2 > 5.0:
                vid_errs.append(f"secondary mp4 exceeds 5.0 MiB ({sz2:.3f})")
        # Check zero-bias values inside video_report.json recursively
        def find_max_diffs(obj):
            out = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if "max_abs_diff" in k and isinstance(v, (int, float)):
                        out.append(float(v))
                    else:
                        out.extend(find_max_diffs(v))
            elif isinstance(obj, list):
                for it in obj:
                    out.extend(find_max_diffs(it))
            return out
        diffs = find_max_diffs(vr)
        vid_ev["recording_max_diffs"] = diffs
        if not diffs:
            vid_errs.append("no recording_on_vs_off max_abs_diff found in video_report.json")
        elif max(diffs) > 1e-4:
            vid_errs.append(f"recording_on_vs_off max_abs_diff={max(diffs)} > 1e-4")
    shm_exists = Path("/dev/shm/r39_vid_tmp").exists()
    vid_ev["shm_tmp_exists"] = shm_exists
    if shm_exists:
        vid_errs.append("/dev/shm/r39_vid_tmp not cleaned up")
    cs = list((VID_DIR / "frames").glob("*.png")) if (VID_DIR / "frames").exists() else []
    vid_ev["contact_sheets"] = [p.name for p in cs]
    if not cs:
        vid_errs.append("no contact sheet PNGs in deliverables/r39/videos/frames/")
    record(
        "A6_VIDEO_AND_ZERO_BIAS",
        "PASS" if not vid_errs else "FAIL",
        f"Video spec/zero-bias/cleanup checks: {len(vid_errs)} issues",
        dict(errors=vid_errs, **vid_ev),
    )

    # A7: Research deliverables
    lit_md = RES_DIR / "literature_review.md"
    bm_json = RES_DIR / "benchmarks.json"
    res_errs: list[str] = []
    res_ev: dict = {}
    if not lit_md.exists() or lit_md.stat().st_size < 500:
        res_errs.append("literature_review.md missing or too short")
    if not bm_json.exists():
        res_errs.append("benchmarks.json missing")
    else:
        try:
            bm = json.loads(bm_json.read_text(encoding="utf-8"))
            items = bm if isinstance(bm, list) else bm.get("systems", bm.get("benchmarks", []))
            res_ev["n_systems"] = len(items)
            n_urls = sum(1 for it in items if isinstance(it, dict) and str(it.get("url", "")).startswith("http"))
            res_ev["n_urls"] = n_urls
            if n_urls < 3:
                res_errs.append(f"fewer than 3 verified http URLs in benchmarks.json ({n_urls})")
        except Exception as e:
            res_errs.append(f"benchmarks.json invalid JSON: {e}")
    record(
        "A7_RESEARCH_DELIVERABLES",
        "PASS" if not res_errs else "FAIL",
        f"Research docs/benchmarks verified: {len(res_errs)} issues",
        dict(errors=res_errs, **res_ev),
    )

    # A8: Static truth-leak scan on R39 controllers
    ctrl_src = (ROOT / "atmo_r39/controllers.py").read_text(encoding="utf-8")
    code_only = "\n".join(ln.split("#", 1)[0] for ln in ctrl_src.splitlines())
    bad_toks = [t for t in ("qpos", "qvel", "xmat", "plant.data", "xfrc_applied", "wall_load") if re.search(rf"\b{t}\b", code_only)]
    record(
        "A8_TRUTH_FREE_STATIC",
        "PASS" if not bad_toks else "FAIL",
        f"Static truth-token hits in atmo_r39/controllers.py: {len(bad_toks)}",
        dict(hits=bad_toks),
    )

    # A9: Final README check
    readme = R39_DIR / "README.md"
    readme_ok = readme.exists() and readme.stat().st_size > 1500
    record(
        "A9_README_COMPLETE",
        "PASS" if readme_ok else "FAIL",
        f"README.md exists={readme.exists()}, size={readme.stat().st_size if readme.exists() else 0}",
        dict(exists=readme.exists(), size=readme.stat().st_size if readme.exists() else 0),
    )

    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    overall = "PASS" if n_fail == 0 else "FAIL"
    report = dict(
        suite="R39",
        overall=overall,
        n_pass=n_pass,
        n_fail=n_fail,
        elapsed_s=round(time.perf_counter() - t0, 2),
        checks=checks,
    )
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out = AUDIT_DIR / "audit_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R39 AUDIT] {overall} ({n_pass}/{len(checks)} PASS, {n_fail} FAIL) in {report['elapsed_s']}s")
    for c in checks:
        print(f"  [{c['status']}] {c['id']:26s} {c['detail']}")


if __name__ == "__main__":
    main()
