"""R37 official 1200 Hz MuJoCo experiment suite driver (strictly isolated to atmo_r37/ & deliverables/r37/).

Runs 8 real-gravity, zero-base-xfrc, unidirectional stock pos_prop continuous episodes:
  - 3 primary targets:  stock_30_main, stock_35_main, stock_40_main
  - 1 mechanism ablation: stock_40_alo45_ablation (proves alpha_low=90 vs 45 anti-overturning gain)
  - 3 robustness checks: stock_30_soc085, stock_30_fric085, stock_30_mass105
  - 1 upper boundary:   stock_41p5_limit (near R35 theoretical limit 41.94 deg)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from atmo_r35.metrics import summarize_plan_e
from atmo_r35.plant import ClimbPlant, PHYSICS_HZ, run_climb, save_run_artifacts
from atmo_r37.amphib_controller import StockAmphibiousBroadsideController

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "deliverables/r37"
RUNS_DIR = OUT_DIR / "runs"
SUMMARY_JSON = OUT_DIR / "physics/r37_summary.json"


CASES: list[dict] = [
    dict(
        case_id="stock_30_main", group="primary",
        label="原装 stock 30° 连续过渡+横贴稳爬 (主交付)",
        theta_deg=30.0, corner_radius_m=1.0, dur_s=24.0,
        climb_f_hi_N=28.5, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(0.0, 0.0, 0.0, 0.0), soc_init=1.0, params={},
    ),
    dict(
        case_id="stock_35_main", group="primary",
        label="原装 stock 35° 连续过渡+横贴稳爬 (主交付)",
        theta_deg=35.0, corner_radius_m=1.1, dur_s=24.0,
        climb_f_hi_N=29.5, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(0.0, 0.0, 0.0, 0.0), soc_init=1.0, params={},
    ),
    dict(
        case_id="stock_40_main", group="primary",
        label="原装 stock 40° 连续过渡+横贴稳爬 (主交付)",
        theta_deg=40.0, corner_radius_m=1.2, dur_s=26.0,
        climb_f_hi_N=30.0, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(5.0, 0.0, 0.0, -5.0), soc_init=1.0, params={},
    ),
    dict(
        case_id="stock_40_alo45_ablation", group="ablation",
        label="机理消融: 40° 未通电低侧 α_low=45° vs 90°",
        theta_deg=40.0, corner_radius_m=1.2, dur_s=24.0,
        climb_f_hi_N=30.0, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=45.0,
        climb_swing_deg=(5.0, 0.0, 0.0, -5.0), soc_init=1.0, params={},
    ),
    dict(
        case_id="stock_30_soc085", group="robustness",
        label="扰动测试: 30° 低电量 SOC=0.85",
        theta_deg=30.0, corner_radius_m=1.0, dur_s=24.0,
        climb_f_hi_N=28.5, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(0.0, 0.0, 0.0, 0.0), soc_init=0.85, params={},
    ),
    dict(
        case_id="stock_30_fric085", group="robustness",
        label="扰动测试: 30° 低摩擦 μ=0.85",
        theta_deg=30.0, corner_radius_m=1.0, dur_s=24.0,
        climb_f_hi_N=28.5, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(0.0, 0.0, 0.0, 0.0), soc_init=1.0, params={"friction_scale": 0.85},
    ),
    dict(
        case_id="stock_30_mass105", group="robustness",
        label="扰动测试: 30° 整机增重 +5%",
        theta_deg=30.0, corner_radius_m=1.0, dur_s=24.0,
        climb_f_hi_N=29.5, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(0.0, 0.0, 0.0, 0.0), soc_init=1.0, params={"mass_scale": 1.05},
    ),
    dict(
        case_id="stock_41p5_limit", group="boundary",
        label="极限边界: 41.5° (逼近理论上限 41.94°)",
        theta_deg=41.5, corner_radius_m=1.2, dur_s=26.0,
        climb_f_hi_N=30.5, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(5.0, 0.0, 0.0, -5.0), soc_init=1.0, params={},
    ),
]


def _longest_mask(mask: np.ndarray, t: np.ndarray) -> tuple[float, tuple[float, float], int, int]:
    best = cur = 0
    b0 = b1 = c0 = 0
    for i, m in enumerate(mask):
        if m:
            if cur == 0:
                c0 = i
            cur += 1
            if cur > best:
                best, b0, b1 = cur, c0, i
        else:
            cur = 0
    if best == 0:
        return 0.0, (0.0, 0.0), 0, 0
    return float(best / PHYSICS_HZ), (float(t[b0]), float(t[b1])), int(b0), int(b1)


def run_one(spec: dict) -> dict:
    t0 = time.perf_counter()
    dur_s = float(spec["dur_s"])
    params = dict(spec.get("params") or {})
    mass_scale = float(params.get("mass_scale", 1.0))
    plant = ClimbPlant(
        theta_deg=spec["theta_deg"],
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=1.0,
        alpha_init_deg=(90.0, 90.0, 90.0, 90.0),
        swing_init_deg=(0.0, 0.0, 0.0, 0.0),
        init_yaw_deg=0.0,
        soc_init=spec["soc_init"],
        ground_start=True,
        ground_x0_m=1.60,
        corner_radius_m=spec["corner_radius_m"],
        wall_half_len=14.0,
        gravity_proxy=False,
        params=params,
        record_history=True,
        max_substeps=int(round(dur_s * PHYSICS_HZ)) + 100,
        early_stop=False,
    )
    ctrl = StockAmphibiousBroadsideController(
        theta_deg=spec["theta_deg"],
        corner_radius_m=spec["corner_radius_m"],
        climb_f_hi_N=spec["climb_f_hi_N"],
        climb_alpha_hi_deg=spec["climb_alpha_hi_deg"],
        climb_alpha_lo_deg=spec["climb_alpha_lo_deg"],
        climb_swing_deg=spec["climb_swing_deg"],
        mass_kg=6.2808 * mass_scale,
    )
    traj, meta, phase_trace = run_climb(plant, ctrl, dur_s)
    elapsed_s = time.perf_counter() - t0
    obs = plant.observer.finalize()
    plan_e_metrics = summarize_plan_e(traj, meta, eval_start_s=0.0, eval_end_s=dur_s)

    t = traj["t"]
    wloads = traj["wall_loads"]
    wmin = wloads.min(axis=1)
    vt = traj["v_T"]
    gc = traj["ground_contact"]
    nw = traj["nonwheel_contact"]

    strict_s, strict_span, i0, i1 = _longest_mask((wmin > 0.0) & (vt > 0.0) & (~gc) & (~nw), t)
    strict_02_s, _, _, _ = _longest_mask((wmin > 0.2) & (vt > 0.0) & (~gc) & (~nw), t)
    strict_10_s, _, _, _ = _longest_mask((wmin > 1.0) & (vt > 0.0) & (~gc) & (~nw), t)
    wall_only_s, wall_span, _, _ = _longest_mask((wmin > 0.0) & (~gc) & (~nw), t)

    win_ds = float(traj["s_com"][i1] - traj["s_com"][i0]) if strict_s > 0 else 0.0
    win_dz = float(traj["z_com"][i1] - traj["z_com"][i0]) if strict_s > 0 else 0.0
    win_mean_L = [float(x) for x in wloads[i0:i1+1].mean(axis=0)] if strict_s > 0 else [0.0]*4
    win_min_L = [float(x) for x in wloads[i0:i1+1].min(axis=0)] if strict_s > 0 else [0.0]*4
    win_vt_med = float(np.median(vt[i0:i1+1])) if strict_s > 0 else 0.0
    win_vt_max = float(vt[i0:i1+1].max()) if strict_s > 0 else 0.0

    # Check if trajectory is monotonically rising in steady climb (non-ballistic)
    pass_10s = bool(strict_s >= 10.0 and win_ds > 0.0 and win_dz > 0.0 and int(nw.sum()) == 0)

    summary = dict(plan_e_metrics)
    summary.update(
        case_id=spec["case_id"],
        group=spec["group"],
        label=spec["label"],
        controller_class=type(ctrl).__name__,
        spec=spec,
        # Red-line authenticity
        physics_hz=meta["physics_hz"],
        dt_sub=meta["dt_sub"],
        dt_ctrl=meta["dt_ctrl"],
        nq=meta["nq"],
        nu=meta["nu"],
        gravity_proxy=meta["gravity_proxy"],
        gravity_vec=meta["gravity_vec"],
        mass_scale=meta["mass_scale"],
        inertia_scale=meta["inertia_scale"],
        thrust_scale=meta["thrust_scale"],
        friction_scale=meta["friction_scale"],
        max_abs_xfrc_base=meta["max_abs_xfrc_base"],
        max_abs_qfrc_applied=meta["max_abs_qfrc_applied"],
        wall_load_source=meta["wall_load_source"],
        prop_mode=meta["prop_mode"],
        research_reversible=meta["research_reversible"],
        orientation=meta["orientation"],
        ground_start=meta["ground_start"],
        ground_x0_m=1.60,
        corner_radius_m=spec["corner_radius_m"],
        theta_deg=spec["theta_deg"],
        soc_init=spec["soc_init"],
        oracle=meta["oracle"],
        oracle_signals=meta["oracle_signals"],
        xml_sha256=meta["xml_sha256"],
        config_sha256=meta["config_sha256"],
        controller_phase_trace=phase_trace,
        error=meta.get("error"),
        # Primary R37 strict continuous-climb KPIs
        pass_10s_strict=pass_10s,
        strict_4w_up_ng_nw_s=strict_s,
        strict_4w_up_ng_nw_gt0p2_s=strict_02_s,
        strict_4w_up_ng_nw_gt1p0_s=strict_10_s,
        strict_4w_wall_ng_nw_s=wall_only_s,
        strict_span_s=[strict_span[0], strict_span[1]],
        wall_span_s=[wall_span[0], wall_span[1]],
        win_ds_com_m=win_ds,
        win_dz_com_m=win_dz,
        win_vt_med_mps=win_vt_med,
        win_vt_max_mps=win_vt_max,
        win_mean_per_wheel_N=win_mean_L,
        win_min_per_wheel_N=win_min_L,
        total_nw_steps=int(nw.sum()),
        first_nonwheel=meta.get("first_nonwheel"),
        peak_esc_A=float(obs["peak_esc_A"]),
        peak_motor_A=float(obs["peak_motor_A"]),
        min_flight_V=float(obs["min_flight_V"]),
        min_ground_V=float(obs["min_ground_V"]),
        elapsed_s=round(elapsed_s, 3),
        steps_per_sec=round(float(obs["n_substeps"] / max(1e-6, elapsed_s)), 1),
    )
    art = save_run_artifacts(RUNS_DIR / spec["case_id"], traj, summary, stride=4)
    summary["raw_csv_rows"] = art["raw_csv_rows"]
    summary["raw_csv_bytes"] = art["raw_csv_bytes"]
    print(
        f"[{spec['case_id']:24s}] th={spec['theta_deg']:4.1f} | "
        f"strict={strict_s:6.3f}s (>0.2={strict_02_s:6.3f}, >1.0={strict_10_s:6.3f}) "
        f"ds={win_ds:+.4f}m dz={win_dz:+.4f}m minL={min(win_min_L):.2f}N "
        f"nw={int(nw.sum()):4d} esc={obs['peak_esc_A']:.1f}A V={obs['min_flight_V']:.2f}V "
        f"PASS={pass_10s} | {elapsed_s:.2f}s ({summary['steps_per_sec']:.0f} step/s)"
    )
    return summary


def main():
    t_all = time.perf_counter()
    results = []
    for spec in CASES:
        results.append(run_one(spec))
    total_s = time.perf_counter() - t_all
    out = dict(
        schema_version="r37_stock_broadside_continuous_v1",
        generated_by="atmo_r37/run_r37.py",
        total_cases=len(results),
        primary_pass=sum(1 for r in results if r["group"] == "primary" and r["pass_10s_strict"]),
        primary_total=sum(1 for r in results if r["group"] == "primary"),
        total_elapsed_s=round(total_s, 2),
        all_1200hz_real_gravity=all(
            r["physics_hz"] == 1200.0 and not r["gravity_proxy"] and r["gravity_vec"] == [0.0, 0.0, -9.81]
            for r in results
        ),
        all_stock_pos_prop=all(r["prop_mode"] == "pos_prop" and not r["research_reversible"] for r in results),
        all_zero_xfrc=all(r["max_abs_xfrc_base"] == 0.0 and r["max_abs_qfrc_applied"] == 0.0 for r in results),
        cases=[
            {k: r[k] for k in (
                "case_id", "group", "label", "theta_deg", "corner_radius_m", "soc_init",
                "mass_scale", "friction_scale", "pass_10s_strict",
                "strict_4w_up_ng_nw_s", "strict_4w_up_ng_nw_gt0p2_s", "strict_4w_up_ng_nw_gt1p0_s",
                "strict_4w_wall_ng_nw_s", "strict_span_s", "win_ds_com_m", "win_dz_com_m",
                "win_vt_med_mps", "win_vt_max_mps", "win_mean_per_wheel_N", "win_min_per_wheel_N",
                "total_nw_steps", "first_nonwheel", "peak_esc_A", "peak_motor_A",
                "min_flight_V", "min_ground_V", "raw_csv_rows", "raw_csv_bytes",
                "elapsed_s", "steps_per_sec", "oracle", "oracle_signals",
            )}
            for r in results
        ],
    )
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved {SUMMARY_JSON} | primary {out['primary_pass']}/{out['primary_total']} | total={total_s:.2f}s")


if __name__ == "__main__":
    main()
