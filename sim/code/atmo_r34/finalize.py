"""R34 deterministic single-process replay, ground-to-wall transition, and summary export."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from .controllers import (
    BackPropController,
    PosPropController,
    RevPropController,
    TransitionController,
    WheelOnlyController,
)
from .metrics import evaluate_climb
from .plant import ClimbPlant
from .scan import OUT, ROOT, _check_resources, save_compact_run
from atmo_r11.hw2.physics import KF


def _run_wall(case_name: str, spec: dict) -> dict:
    _check_resources()
    kind = spec["kind"]
    th = float(spec["theta_deg"])
    dur_s = float(spec.get("dur_s", 12.0))
    n_ticks = int(round(dur_s / 0.02))
    max_sub = n_ticks * 24 + 48
    seed = int(spec.get("seed", 3400))

    if kind == "wheel_only":
        p = ClimbPlant(th, "wheel_only", "belly", alpha_init_deg=(90.0, 90.0), seed=seed, max_substeps=max_sub)
        c = WheelOnlyController(rate=float(spec["rate"]), alpha_deg=90.0)
    elif kind == "pos_prop":
        af, ar, tfn = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"]), float(spec["target_fn_N"])
        cf, cr = math.cos(math.radians(af)), math.cos(math.radians(ar))
        w0 = [min(1300.0, math.sqrt(tfn * 0.25 / cf / KF))] * 2 + [min(1300.0, math.sqrt(tfn * 0.25 / cr / KF))] * 2
        p = ClimbPlant(th, "pos_prop", "belly", alpha_init_deg=(af, ar), init_prop_rad_s=w0, seed=seed, max_substeps=max_sub)
        c = PosPropController(
            alpha_f_deg=af, alpha_r_deg=ar, target_fn_N=tfn,
            bias_fn_f_N=float(spec.get("bias_fn_f_N", 0.0)),
            rate=float(spec.get("rate", 4.0)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 0.0)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.0)),
            ki_pitch_load=float(spec.get("ki_pitch_load", 0.0)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.0)),
            ki_roll_load=float(spec.get("ki_roll_load", 0.0)),
            kp_guard=float(spec.get("kp_guard", 0.0)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 1.0)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.85)),
            max_per_rotor_N=float(spec.get("max_per_rotor_N", 48.0)),
        )
    elif kind == "rev_prop":
        af, ar = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"])
        ff, fr = float(spec["f_f_N"]), float(spec["f_r_N"])
        eta = float(spec["eta_rev"])
        w_lim = 1260.0
        wf = max(-w_lim, -math.sqrt(abs(ff) / (KF * eta)))
        wr = max(-w_lim, -math.sqrt(abs(fr) / (KF * eta)))
        p = ClimbPlant(th, "rev_prop", "belly", eta_rev=eta, alpha_init_deg=(af, ar), init_prop_rad_s=[wf, wf, wr, wr], seed=seed, max_substeps=max_sub)
        c = RevPropController(
            alpha_f_deg=af, alpha_r_deg=ar, f_f_N=ff, f_r_N=fr, eta_rev=eta,
            rate=float(spec.get("rate", 5.8)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 1.5)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.10)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.06)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.85)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 4.0)),
        )
    elif kind == "back_prop":
        af, ar, fp = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"]), float(spec["per_prop_N"])
        w0 = math.sqrt(fp / KF)
        p = ClimbPlant(th, "pos_prop", "back", alpha_init_deg=(af, ar), init_prop_rad_s=w0, seed=seed, max_substeps=max_sub)
        c = BackPropController(alpha_f_deg=af, alpha_r_deg=ar, per_prop_N=fp, rate=float(spec.get("rate", 5.5)))
    else:
        raise ValueError(kind)

    for _ in range(n_ticks):
        p.step_direct(c.command(p))
    traj = p.trajectory()
    meta = p.meta()
    ev = evaluate_climb(traj, meta, win_start_s=2.0, win_end_s=12.0)
    # Extra diagnostic: fraction of window substeps with load < 0.2 N per wheel
    mask = (traj["t"] > 2.0 + 1e-9) & (traj["t"] <= 12.0 + 1e-9)
    L = traj["wall_loads"][mask]
    ev["mean_per_wheel_N"] = [round(float(x), 3) for x in np.mean(L, axis=0)]
    ev["pct_substeps_lt_0p2N"] = [round(float(x), 2) for x in (L < 0.2).mean(axis=0) * 100.0]

    # Use stride=4 (300 Hz) to keep total disk usage comfortably < 6 MiB across all runs
    summary = save_compact_run(OUT / "runs" / case_name, spec, traj, meta, ev, stride=4)
    print(f"[run] {case_name:28s} pass={str(ev['strict_pass']):5s} ds={ev['ds_base_m']:+6.3f} minL={ev['min_wheel_N']:5.2f} h={ev['peak_head_err_deg']:4.2f} r={ev['peak_roll_err_deg']:4.2f} mA={ev['peak_motor_A']:4.1f} eA={ev['peak_esc_A']:4.1f} minV={ev['min_flight_V']:5.2f} gz={summary['raw_csv_bytes']/1024:.0f}KiB {ev['fail_reason']}", flush=True)
    return summary


def _run_transition_case(case_name: str, spec: dict) -> dict:
    _check_resources()
    th = float(spec["theta_deg"])
    kind = spec["kind"]
    dur_s = float(spec.get("dur_s", 16.0))
    n_ticks = int(round(dur_s / 0.02))
    max_sub = n_ticks * 24 + 48
    x0 = float(spec.get("ground_x0_m", 2.85))

    if kind == "wheel_only":
        p = ClimbPlant(th, "wheel_only", "belly", ground_start=True, ground_x0_m=x0, max_substeps=max_sub)
        climb_c = WheelOnlyController(rate=float(spec["rate"]), alpha_deg=90.0)
        tc = TransitionController(climb_c, approach_rate=2.2, blend_s=0.3, target_alpha_f=90.0, target_alpha_r=90.0, use_prop=False)
    elif kind == "pos_prop":
        af, ar, tfn = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"]), float(spec["target_fn_N"])
        p = ClimbPlant(th, "pos_prop", "belly", ground_start=True, ground_x0_m=x0, max_substeps=max_sub)
        climb_c = PosPropController(
            alpha_f_deg=af, alpha_r_deg=ar, target_fn_N=tfn, rate=4.0,
            min_wheel_guard_N=0.0, kp_pitch_load=0.0, ki_pitch_load=0.0,
            kp_roll_load=0.0, ki_roll_load=0.0, kp_guard=0.0, kp_head_tilt=1.0,
            head_cap_deg=4.85, max_per_rotor_N=48.0,
        )
        tc = TransitionController(climb_c, approach_rate=2.2, blend_s=1.0, target_alpha_f=af, target_alpha_r=ar, use_prop=True)
    elif kind == "rev_prop":
        af, ar, ff, fr, eta = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"]), float(spec["f_f_N"]), float(spec["f_r_N"]), float(spec["eta_rev"])
        p = ClimbPlant(th, "rev_prop", "belly", eta_rev=eta, ground_start=True, ground_x0_m=x0, max_substeps=max_sub)
        climb_c = RevPropController(
            alpha_f_deg=af, alpha_r_deg=ar, f_f_N=ff, f_r_N=fr, eta_rev=eta,
            rate=5.8, min_wheel_guard_N=1.5, kp_pitch_load=0.10, kp_roll_load=0.06,
            head_cap_deg=4.85, kp_head_tilt=4.0,
        )
        tc = TransitionController(climb_c, approach_rate=2.2, blend_s=1.0, target_alpha_f=af, target_alpha_r=ar, use_prop=True)
    else:
        raise ValueError(kind)

    for _ in range(n_ticks):
        p.step_direct(tc.command(p))
    traj = p.trajectory()
    meta = p.meta()
    meta["wall_entered_t_s"] = tc.wall_entered_t
    if tc.wall_entered_t is not None and tc.wall_entered_t + 11.5 <= dur_s:
        ws = tc.wall_entered_t + 1.5
        we = ws + 10.0
    else:
        ws = max(0.0, dur_s - 10.0)
        we = dur_s
    ev = evaluate_climb(traj, meta, win_start_s=ws, win_end_s=we)
    ev["transition_entered_wall"] = tc.wall_entered_t is not None
    ev["wall_entered_t_s"] = tc.wall_entered_t
    ev["whole_run_nonwheel_events"] = int(np.sum(traj["nonwheel_contact"]))
    ev["max_s_T_m"] = float(np.max(traj["s_T"]))
    summary = save_compact_run(OUT / "transition" / case_name, spec, traj, meta, ev, stride=6)
    print(f"[trn] {case_name:28s} entered={str(ev['transition_entered_wall']):5s} t_in={str(round(tc.wall_entered_t,2) if tc.wall_entered_t else None):>5s} pass={str(ev['strict_pass']):5s} ds={ev.get('ds_base_m',0):+6.3f} maxS={ev['max_s_T_m']:+5.2f} nw_all={ev['whole_run_nonwheel_events']} gz={summary['raw_csv_bytes']/1024:.0f}KiB {ev['fail_reason']}", flush=True)
    return summary


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runs").mkdir(exist_ok=True)
    (OUT / "transition").mkdir(exist_ok=True)

    cases = [
        ("wheel_only_pass_6p25", dict(kind="wheel_only", theta_deg=6.25, rate=5.5)),
        ("wheel_only_fail_6p50", dict(kind="wheel_only", theta_deg=6.50, rate=5.5)),
        ("pos_prop_pass_8p50", dict(kind="pos_prop", theta_deg=8.50, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=30.0, rate=4.0, head_cap_deg=4.85)),
        ("pos_prop_fail_8p75", dict(kind="pos_prop", theta_deg=8.75, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=30.0, rate=4.0, head_cap_deg=4.85)),
        ("pos_prop_relaxed_10p00", dict(kind="pos_prop", theta_deg=10.00, alpha_f_deg=46.0, alpha_r_deg=56.0, target_fn_N=48.0, rate=4.0, kp_pitch_load=0.06, ki_pitch_load=0.15, kp_roll_load=0.06, ki_roll_load=0.15, head_cap_deg=4.78)),
        ("rev_prop_e70_pass_9p00", dict(kind="rev_prop", theta_deg=9.00, eta_rev=0.70, alpha_f_deg=65.5, alpha_r_deg=55.0, f_f_N=-35.0, f_r_N=-35.0, rate=5.8, head_cap_deg=4.85)),
        ("rev_prop_e70_fail_9p25", dict(kind="rev_prop", theta_deg=9.25, eta_rev=0.70, alpha_f_deg=61.5, alpha_r_deg=52.0, f_f_N=-35.0, f_r_N=-35.0, rate=5.8, head_cap_deg=4.92)),
        ("rev_prop_e100_pass_10p00", dict(kind="rev_prop", theta_deg=10.00, eta_rev=1.00, alpha_f_deg=61.5, alpha_r_deg=52.0, f_f_N=-45.0, f_r_N=-45.0, rate=5.8, head_cap_deg=4.92)),
        ("rev_prop_e100_fail_10p25", dict(kind="rev_prop", theta_deg=10.25, eta_rev=1.00, alpha_f_deg=61.5, alpha_r_deg=52.0, f_f_N=-45.0, f_r_N=-45.0, rate=5.8, head_cap_deg=4.92)),
        ("back_prop_pass_6p00", dict(kind="back_prop", theta_deg=6.00, alpha_f_deg=18.0, alpha_r_deg=18.0, per_prop_N=15.0, rate=5.5)),
        ("back_prop_fail_7p00", dict(kind="back_prop", theta_deg=7.00, alpha_f_deg=12.0, alpha_r_deg=22.0, per_prop_N=20.0, rate=5.5)),
    ]

    run_summaries = {}
    for name, spec in cases:
        s = _run_wall(name, spec)
        run_summaries[name] = {
            "spec": spec,
            "strict_pass": s["metrics"]["strict_pass"],
            "fail_reason": s["metrics"]["fail_reason"],
            "ds_base_m": s["metrics"]["ds_base_m"],
            "ds_com_m": s["metrics"]["ds_com_m"],
            "dz_com_m": s["metrics"]["dz_com_m"],
            "v_early_mps": s["metrics"]["v_early_mps"],
            "v_mid_mps": s["metrics"]["v_mid_mps"],
            "v_late_mps": s["metrics"]["v_late_mps"],
            "max_rollback_m": s["metrics"]["max_rollback_m"],
            "min_wheel_N": s["metrics"]["min_wheel_N"],
            "mean_per_wheel_N": s["metrics"]["mean_per_wheel_N"],
            "pct_substeps_lt_0p2N": s["metrics"]["pct_substeps_lt_0p2N"],
            "peak_head_err_deg": s["metrics"]["peak_head_err_deg"],
            "peak_roll_err_deg": s["metrics"]["peak_roll_err_deg"],
            "peak_lateral_m": s["metrics"]["peak_lateral_m"],
            "peak_motor_A": s["metrics"]["peak_motor_A"],
            "peak_esc_A": s["metrics"]["peak_esc_A"],
            "min_flight_V": s["metrics"]["min_flight_V"],
            "min_ground_V": s["metrics"]["min_ground_V"],
            "flight_Wh_end": s["metrics"]["flight_Wh_end"],
            "ground_Wh_end": s["metrics"]["ground_Wh_end"],
            "init_flight_soc": s["meta"]["init_flight_soc"],
            "init_flight_ocv_V": s["meta"]["init_flight_ocv_V"],
            "init_gamma_deg": s["meta"]["init_gamma_deg"],
            "raw_csv_bytes": s["raw_csv_bytes"],
            "raw_csv_hz": s["raw_csv_hz"],
        }

    transitions = [
        ("trn_wheel_only_6p25", dict(kind="wheel_only", theta_deg=6.25, rate=5.5, dur_s=18.0, ground_x0_m=3.10)),
        ("trn_pos_prop_8p50", dict(kind="pos_prop", theta_deg=8.50, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=30.0, dur_s=18.0, ground_x0_m=3.10)),
        ("trn_rev_prop_e70_9p00", dict(kind="rev_prop", theta_deg=9.00, eta_rev=0.70, alpha_f_deg=65.5, alpha_r_deg=55.0, f_f_N=-35.0, f_r_N=-35.0, dur_s=18.0, ground_x0_m=3.10)),
    ]
    trn_summaries = {}
    for name, spec in transitions:
        s = _run_transition_case(name, spec)
        trn_summaries[name] = {
            "spec": spec,
            "transition_entered_wall": s["metrics"]["transition_entered_wall"],
            "wall_entered_t_s": s["metrics"]["wall_entered_t_s"],
            "whole_run_nonwheel_events": s["metrics"]["whole_run_nonwheel_events"],
            "strict_pass": s["metrics"]["strict_pass"],
            "fail_reason": s["metrics"]["fail_reason"],
            "ds_base_m": s["metrics"].get("ds_base_m"),
            "min_wheel_N": s["metrics"].get("min_wheel_N"),
            "peak_head_err_deg": s["metrics"].get("peak_head_err_deg"),
            "peak_roll_err_deg": s["metrics"].get("peak_roll_err_deg"),
            "raw_csv_bytes": s["raw_csv_bytes"],
            "raw_csv_hz": s["raw_csv_hz"],
        }

    total_bytes = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    mem, disk = _check_resources(min_mem_gib=0.0, min_disk_gib=0.0)
    master = dict(
        battery_baseline=dict(
            source="deliverables/r11/hw2/physics/HW2.json",
            init_flight_soc=1.0,
            init_flight_ocv_V=16.8,
            flight_Ah=10.0,
            flight_r_ohm=0.012,
            init_ground_soc=1.0,
            init_ground_ocv_V=16.8,
            ground_Ah=4.0,
            ground_r_ohm=0.03,
            note="Matches AnglePlant / HW2.json default variables exactly.",
        ),
        strict_limits_0p25deg=dict(
            wheel_only=dict(orientation="belly", max_pass_deg=6.25, first_fail_deg=6.50, theoretical_deg=6.531),
            pos_prop=dict(orientation="belly", esc="stock_unidirectional_80A", best_alpha_deg=[60.0, 73.5], target_fn_N=30.0, max_pass_deg=8.50, first_fail_deg=8.75, relaxed_note="Under meanL>0 ignoring solref=0.008 wheel micro-bounce, 10.00 deg (46/56, Fn=48N) climbs +0.825 m."),
            rev_prop_eta070=dict(orientation="belly", research_reversible=True, motor_cap_A=65.0, eta_rev=0.70, best_alpha_deg=[65.5, 55.0], max_pass_deg=9.00, first_fail_deg=9.25, bottleneck="4S battery back-EMF droop (~-1261 rad/s, 40.6 A), not 65 A cap"),
            rev_prop_eta100=dict(orientation="belly", research_reversible=True, motor_cap_A=65.0, eta_rev=1.00, best_alpha_deg=[61.5, 52.0], max_pass_deg=10.00, first_fail_deg=10.25, bottleneck="4S battery back-EMF droop (~-1261 rad/s, 51.7 A), not 65 A cap"),
            back_prop=dict(orientation="back", alpha_limit_deg=22.0, tested_pass_deg=6.00, tested_fail_deg=7.00, note="Roll error blows up under alpha_r<=22 deg asymmetry; far below belly-down."),
        ),
        runs=run_summaries,
        transitions=trn_summaries,
        total_bytes=total_bytes,
        total_mib=round(total_bytes / (1024.0 * 1024.0), 3),
        mem_avail_gib=round(mem, 2),
        disk_free_gib=round(disk, 2),
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
    (OUT / "scan_summary.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] total_mib={master['total_mib']} mem={mem:.2f}GiB disk={disk:.2f}GiB elapsed={master['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
