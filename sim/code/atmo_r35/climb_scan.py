"""R35 Plan E systematic wall-climb sweep & real-wall verification driver.

Strictly respects isolation:
  - Writes ONLY to:
      deliverables/r35_plan_e/physics/climb_scan_summary.json
      deliverables/r35_plan_e/control/control_summary.json
      deliverables/r35_plan_e/runs/climb_*/{summary.json, raw.csv.gz}
  - Never touches plan-e-physics files (analyze_plan_e_bounds.py, bounds_summary.json, report.md).
  - Uses gravity_proxy=True ONLY for fast screening; ALL final selected runs, summary tables,
    and saved runs/climb_*/ artifacts use gravity_proxy=False, gravity=[0,0,-9.81],
    mass_scale=thrust_scale=friction_scale=1.0 at native 1200 Hz.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from .controllers import (
    DynamicSurgeWallController,
    FreeTiltPosPropController,
    FreeTiltRevPropController,
    WallApproachController,
)
from .metrics import summarize_plan_e
from .plant import (
    ClimbPlant,
    WHEEL_MAX_RAD_S,
    run_climb,
    save_run_artifacts,
    thrust_to_prop_cmd,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "deliverables/r35_plan_e"
RUNS_DIR = OUT_DIR / "runs"
CLIMB_SCAN_JSON = OUT_DIR / "physics/climb_scan_summary.json"
CONTROL_SUMMARY_JSON = OUT_DIR / "control/control_summary.json"

MAX_WORKERS = 8


def _safe_float(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _build_plant_and_ctrl(spec: dict, record_history: bool = False):
    kind = spec["kind"]
    th = float(spec["theta_deg"])
    dur_s = float(spec.get("duration_s", 12.0))
    gravity_proxy = bool(spec.get("gravity_proxy", False))
    max_substeps = int(round(dur_s * 1200.0)) + 240
    seed = int(spec.get("seed", 3500))
    corner_r = float(spec.get("corner_radius_m", 0.0))
    wall_hlen = float(spec.get("wall_half_len_m", 16.0 if th >= 60.0 else 12.0))
    init_v_T = float(spec.get("init_v_T_mps", 0.0))
    along_m = float(spec.get("along_m", 2.0))

    if kind == "pos_prop":
        af = float(spec["alpha_f_deg"])
        ar = float(spec["alpha_r_deg"])
        cf = max(0.08, math.cos(math.radians(af)))
        cr = max(0.08, math.cos(math.radians(ar)))
        f_f = spec.get("f_f_N")
        f_r = spec.get("f_r_N")
        use_max = bool(spec.get("use_max_thrust", False))
        tgt_fn = float(spec.get("target_fn_N", 48.0))
        if f_f is not None and f_r is not None:
            init_f = [float(f_f), float(f_f), float(f_r), float(f_r)]
        elif use_max:
            fn_each = 0.25 * 48.0
            init_f = [min(28.0, fn_each / cf)] * 2 + [min(28.0, fn_each / cr)] * 2
        else:
            fn_each = 0.25 * min(tgt_fn, 52.0)
            init_f = [min(28.0, fn_each / cf)] * 2 + [min(28.0, fn_each / cr)] * 2
        # Override optional explicit init_f_N
        if "init_f_N" in spec:
            iff, ifr = spec["init_f_N"]
            init_f = [float(iff), float(iff), float(ifr), float(ifr)]
        w0 = thrust_to_prop_cmd(init_f, allow_reverse=False)
        plant = ClimbPlant(
            theta_deg=th,
            prop_mode="pos_prop",
            orientation="belly",
            alpha_init_deg=(af, ar),
            init_prop_rad_s=w0,
            init_v_T_mps=init_v_T,
            along_m=along_m,
            wall_half_len=wall_hlen,
            seed=seed,
            record_history=record_history,
            max_substeps=max_substeps,
            gravity_proxy=gravity_proxy,
            early_stop=False,
        )
        ctrl = FreeTiltPosPropController(
            alpha_f_deg=af,
            alpha_r_deg=ar,
            f_f_N=f_f,
            f_r_N=f_r,
            target_fn_N=tgt_fn,
            bias_fn_f_N=float(spec.get("bias_fn_f_N", 0.0)),
            rate=float(spec.get("rate", 4.0)),
            use_max_thrust=use_max,
            max_per_rotor_N=float(spec.get("max_per_rotor_N", 40.0)),
            use_load_balance=bool(spec.get("use_load_balance", True)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.08)),
            ki_pitch_load=float(spec.get("ki_pitch_load", 0.06)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.06)),
            ki_roll_load=float(spec.get("ki_roll_load", 0.04)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 0.4)),
            kp_guard=float(spec.get("kp_guard", 0.8)),
            kp_yaw=float(spec.get("kp_yaw", 3.5)),
            kd_yaw=float(spec.get("kd_yaw", 0.9)),
            prop_yaw_kp=float(spec.get("prop_yaw_kp", 2.5)),
            prop_yaw_kd=float(spec.get("prop_yaw_kd", 0.8)),
            kd_vN=float(spec.get("kd_vN", 8.0)),
            use_vN_damping=bool(spec.get("use_vN_damping", True)),
            prop_slew_N_per_tick=float(spec.get("prop_slew_N_per_tick", 3.0)),
        )
        return plant, ctrl

    if kind == "rev_prop":
        mode = str(spec.get("mode", "belly_press"))
        eta = float(spec.get("eta_rev", 0.70))
        orient = "back" if mode == "back_unload" else "belly"
        af = float(spec["alpha_f_deg"])
        ar = float(spec["alpha_r_deg"])
        ff = float(spec.get("f_f_N", -35.0))
        fr = float(spec.get("f_r_N", -35.0))
        init_f = spec.get("init_f_N", [ff, fr])
        init_f4 = [float(init_f[0]), float(init_f[0]), float(init_f[1]), float(init_f[1])]
        w0 = thrust_to_prop_cmd(init_f4, eta_rev=eta, allow_reverse=True)
        plant = ClimbPlant(
            theta_deg=th,
            prop_mode="rev_prop",
            orientation=orient,
            eta_rev=eta,
            alpha_init_deg=(af, ar),
            init_prop_rad_s=w0,
            init_v_T_mps=init_v_T,
            along_m=along_m,
            wall_half_len=wall_hlen,
            seed=seed,
            record_history=record_history,
            max_substeps=max_substeps,
            gravity_proxy=gravity_proxy,
            early_stop=False,
        )
        ctrl = FreeTiltRevPropController(
            mode=mode,
            alpha_f_deg=af,
            alpha_r_deg=ar,
            f_f_N=ff,
            f_r_N=fr,
            eta_rev=eta,
            rate=float(spec.get("rate", 1.5)),
            use_load_balance=bool(spec.get("use_load_balance", True)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.10)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.06)),
            kp_yaw=float(spec.get("kp_yaw", 4.0)),
            kd_yaw=float(spec.get("kd_yaw", 1.0)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 0.8)),
            kp_guard=float(spec.get("kp_guard", 1.0)),
            prop_slew_N_per_tick=float(spec.get("prop_slew_N_per_tick", 3.0)),
            osc_amp_alpha_deg=float(spec.get("osc_amp_alpha_deg", 0.0)),
            osc_freq_hz=float(spec.get("osc_freq_hz", 0.0)),
        )
        return plant, ctrl

    if kind == "dynamic_surge":
        pmode = str(spec.get("prop_mode", "rev_prop"))
        eta = float(spec.get("eta_rev", 1.00))
        fly_touch = bool(spec.get("fly_touch", False))
        p_alpha = tuple(spec.get("preload_alpha_deg", (84.0, 60.0) if pmode == "rev_prop" else (32.0, 62.0)))
        s_alpha = tuple(spec.get("surge_alpha_deg", (86.0, 42.0) if pmode == "rev_prop" else (26.0, 68.0)))
        h_alpha = tuple(spec.get("hold_alpha_deg", (82.0, 70.0) if pmode == "rev_prop" else (35.0, 65.0)))
        p_f = tuple(spec.get("preload_f_N", (-20.0, -20.0) if pmode == "rev_prop" else (16.0, 26.0)))
        s_f = tuple(spec.get("surge_f_N", (-45.0, -45.0) if pmode == "rev_prop" else (32.0, 36.0)))
        h_f = tuple(spec.get("hold_f_N", (-14.0, -10.0) if pmode == "rev_prop" else (12.0, 12.0)))
        init_alpha = tuple(spec.get("alpha_init_deg", p_alpha))
        if fly_touch:
            init_f4 = [0.0] * 4
            req_4w = False
        elif "init_f_N" in spec:
            iff, ifr = spec["init_f_N"]
            init_f4 = [float(iff), float(iff), float(ifr), float(ifr)]
            req_4w = bool(spec.get("require_init_4w_load", True))
        else:
            init_f4 = [p_f[0], p_f[0], p_f[1], p_f[1]]
            req_4w = bool(spec.get("require_init_4w_load", True))
        w0 = thrust_to_prop_cmd(init_f4, eta_rev=eta, allow_reverse=(pmode == "rev_prop"))
        plant = ClimbPlant(
            theta_deg=th,
            prop_mode=pmode,
            orientation="belly",
            eta_rev=eta,
            alpha_init_deg=init_alpha,
            init_prop_rad_s=w0,
            init_v_T_mps=init_v_T,
            along_m=along_m,
            wall_half_len=wall_hlen,
            require_init_4w_load=req_4w,
            seed=seed,
            record_history=record_history,
            max_substeps=max_substeps,
            gravity_proxy=gravity_proxy,
            early_stop=False,
        )
        ctrl = DynamicSurgeWallController(
            prop_mode=pmode,
            eta_rev=eta,
            preload_alpha_deg=p_alpha,
            surge_alpha_deg=s_alpha,
            hold_alpha_deg=h_alpha,
            preload_f_N=p_f,
            surge_f_N=s_f,
            hold_f_N=h_f,
            t_preload_s=float(spec.get("t_preload_s", 0.2)),
            pulse_on_s=float(spec.get("pulse_on_s", 0.5)),
            pulse_off_s=float(spec.get("pulse_off_s", 0.3)),
            v_retrigger_mps=float(spec.get("v_retrigger_mps", 0.05)),
            wheel_rate_rad_s=float(spec.get("wheel_rate_rad_s", WHEEL_MAX_RAD_S)),
            n_recover_N=float(spec.get("n_recover_N", 0.2)),
            recover_boost_N=float(spec.get("recover_boost_N", -15.0)),
            fly_touch=fly_touch,
            fly_pitch_t_s=float(spec.get("fly_pitch_t_s", 0.8)),
            fly_alpha_deg=tuple(spec.get("fly_alpha_deg", (10.0, 22.0))),
        )
        return plant, ctrl

    if kind == "wall_approach":
        inner_spec = dict(spec["climb_spec"])
        inner_kind = inner_spec["kind"]
        pmode = "rev_prop" if inner_kind == "rev_prop" else inner_spec.get("prop_mode", "pos_prop")
        eta = float(inner_spec.get("eta_rev", 0.70))
        # Build inner controller directly
        if inner_kind == "pos_prop":
            inner_ctrl = FreeTiltPosPropController(
                alpha_f_deg=float(inner_spec["alpha_f_deg"]),
                alpha_r_deg=float(inner_spec["alpha_r_deg"]),
                f_f_N=inner_spec.get("f_f_N"),
                f_r_N=inner_spec.get("f_r_N"),
                target_fn_N=float(inner_spec.get("target_fn_N", 48.0)),
                rate=float(inner_spec.get("rate", 4.0)),
                use_max_thrust=bool(inner_spec.get("use_max_thrust", False)),
                kd_vN=float(inner_spec.get("kd_vN", 8.0)),
            )
        elif inner_kind == "rev_prop":
            inner_ctrl = FreeTiltRevPropController(
                mode=str(inner_spec.get("mode", "belly_press")),
                alpha_f_deg=float(inner_spec["alpha_f_deg"]),
                alpha_r_deg=float(inner_spec["alpha_r_deg"]),
                f_f_N=float(inner_spec.get("f_f_N", -35.0)),
                f_r_N=float(inner_spec.get("f_r_N", -35.0)),
                eta_rev=eta,
                rate=float(inner_spec.get("rate", 2.0)),
            )
        else:
            inner_ctrl = DynamicSurgeWallController(
                prop_mode=pmode,
                eta_rev=eta,
                surge_alpha_deg=tuple(inner_spec.get("surge_alpha_deg", (86.0, 42.0))),
                hold_alpha_deg=tuple(inner_spec.get("hold_alpha_deg", (82.0, 70.0))),
                surge_f_N=tuple(inner_spec.get("surge_f_N", (-45.0, -45.0))),
                hold_f_N=tuple(inner_spec.get("hold_f_N", (-14.0, -10.0))),
            )
        plant = ClimbPlant(
            theta_deg=th,
            prop_mode=pmode,
            orientation="belly",
            eta_rev=eta,
            alpha_init_deg=(90.0, 90.0),
            ground_start=True,
            ground_x0_m=float(spec.get("ground_x0_m", 2.6)),
            corner_radius_m=corner_r,
            wall_half_len=wall_hlen,
            seed=seed,
            record_history=record_history,
            max_substeps=max_substeps,
            gravity_proxy=False,
            early_stop=False,
        )
        ctrl = WallApproachController(
            climb_ctrl=inner_ctrl,
            target_theta_deg=th,
            approach_rate=float(spec.get("approach_rate", 5.5)),
            pitch_trigger_dist_m=float(spec.get("pitch_trigger_dist_m", 0.55)),
            use_prop_pitch_up=bool(spec.get("use_prop_pitch_up", True)),
            pitch_up_f_f_N=float(spec.get("pitch_up_f_f_N", 14.0)),
            pitch_up_f_r_N=float(spec.get("pitch_up_f_r_N", 4.0)),
            pitch_up_alpha_f_deg=float(spec.get("pitch_up_alpha_f_deg", 75.0)),
            climb_blend_s=float(spec.get("climb_blend_s", 0.8)),
        )
        return plant, ctrl

    raise ValueError(f"unknown spec kind: {kind}")


def eval_one(spec: dict) -> dict:
    """Worker: run one case with ObserverStats (fast, no CSV)."""
    try:
        plant, ctrl = _build_plant_and_ctrl(spec, record_history=False)
        dur_s = float(spec.get("duration_s", 12.0))
        _, meta, phase_trace = run_climb(plant, ctrl, dur_s)
        obs = plant.observer_result()
        return dict(
            ok=True,
            spec=spec,
            obs=obs,
            error=meta.get("error"),
            max_abs_xfrc_base=meta["max_abs_xfrc_base"],
            max_abs_qfrc_applied=meta["max_abs_qfrc_applied"],
            nonwheel_events=meta["nonwheel_events"],
            ground_events=meta["ground_events"],
            init_gamma_deg=meta["init_gamma_deg"],
            oracle=meta["oracle"],
            oracle_signals=meta["oracle_signals"],
            phase_trace=phase_trace,
        )
    except Exception as exc:
        return dict(ok=False, spec=spec, error=f"{type(exc).__name__}: {exc}")


def run_batch(specs: list[dict], workers: int = MAX_WORKERS, label: str = "batch") -> list[dict]:
    t0 = time.time()
    out: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_one, s) for s in specs]
        for fut in as_completed(futs):
            out.append(fut.result())
    ok_n = sum(1 for r in out if r.get("ok"))
    print(f"[{label}] {len(out)} cases ({ok_n} ok) in {time.time() - t0:.1f}s")
    return out


def score_climb(r: dict) -> tuple:
    if not r.get("ok") or r.get("error"):
        return (-1.0, -1.0, -1e9)
    o = r["obs"]
    return (
        round(o["longest_4w_up_s"], 4),
        round(o["total_4w_up_s"], 4),
        round(o["ds_longest_4w_up_m"], 4),
    )


def build_pos_screen_specs(thetas: list[float], duration_s: float = 10.0) -> list[dict]:
    specs = []
    # Span both moderate and extreme alpha differentials
    pairs = [
        (25.0, 65.0), (26.0, 72.0), (28.0, 60.0), (30.0, 65.0),
        (32.0, 58.0), (35.0, 56.0), (38.0, 62.0), (42.0, 66.0),
        (46.0, 58.0), (50.0, 64.0), (55.0, 70.0),
    ]
    for th in thetas:
        for af, ar in pairs:
            for fn in (46.0, 52.0, 56.0):
                for rate in (3.5, 5.5):
                    specs.append(dict(
                        kind="pos_prop",
                        theta_deg=th,
                        alpha_f_deg=af,
                        alpha_r_deg=ar,
                        target_fn_N=fn,
                        rate=rate,
                        kd_vN=8.0,
                        duration_s=duration_s,
                        gravity_proxy=True,
                    ))
    return specs


def build_rev_screen_specs(duration_s: float = 10.0) -> list[dict]:
    specs = []
    # belly_press: low-speed adhesive vs high-speed scrub
    bp_pairs = [(82.0, 50.0), (78.0, 46.0), (85.0, 45.0), (70.0, 46.0), (65.0, 52.0), (62.0, 52.0), (86.0, 62.0)]
    for eta in (0.70, 1.00):
        ff = -35.0 if eta < 0.9 else -45.0
        for th in (10.0, 12.0, 15.0, 18.0, 20.0, 30.0):
            for af, ar in bp_pairs:
                for rate in (1.5, 5.8):
                    specs.append(dict(
                        kind="rev_prop",
                        mode="belly_press",
                        eta_rev=eta,
                        theta_deg=th,
                        alpha_f_deg=af,
                        alpha_r_deg=ar,
                        f_f_N=ff,
                        f_r_N=ff,
                        rate=rate,
                        duration_s=duration_s,
                        gravity_proxy=True,
                    ))
        # belly_diff: lighter front, heavier rear
        for th in (10.0, 12.0, 15.0, 18.0, 20.0):
            for (af, ar) in ((85.0, 42.0), (80.0, 45.0), (72.0, 48.0)):
                for (f_f, f_r) in ((-15.0, ff), (-5.0, ff), (0.0, ff)):
                    specs.append(dict(
                        kind="rev_prop",
                        mode="belly_diff",
                        eta_rev=eta,
                        theta_deg=th,
                        alpha_f_deg=af,
                        alpha_r_deg=ar,
                        f_f_N=f_f,
                        f_r_N=f_r,
                        rate=2.0,
                        duration_s=duration_s,
                        gravity_proxy=True,
                    ))
        # back_unload
        for th in (8.0, 10.0, 12.0, 15.0):
            for (af, ar) in ((23.5, 5.5), (22.0, 10.0), (24.0, 12.0)):
                for ff_b in (-10.0, -15.0, -22.0):
                    specs.append(dict(
                        kind="rev_prop",
                        mode="back_unload",
                        eta_rev=eta,
                        theta_deg=th,
                        alpha_f_deg=af,
                        alpha_r_deg=ar,
                        f_f_N=ff_b,
                        f_r_N=ff_b,
                        rate=4.5,
                        duration_s=duration_s,
                        gravity_proxy=True,
                    ))
    return specs


def build_surge_screen_specs(duration_s: float = 8.0) -> list[dict]:
    specs = []
    # 1. rev_prop on steep & 90 deg walls (init_v_T = 0.0 main baseline)
    for th in (25.0, 30.0, 60.0, 90.0):
        for eta in (0.70, 1.00):
            f_hi = -35.0 if eta < 0.9 else -45.0
            for s_alpha in ((86.0, 42.0), (84.0, 50.0), (80.0, 38.0), (88.0, 55.0)):
                for (pon, poff) in ((0.4, 0.3), (0.6, 0.3), (1.0, 0.2)):
                    for h_f in ((-12.0, -10.0), (-20.0, -16.0)):
                        specs.append(dict(
                            kind="dynamic_surge",
                            prop_mode="rev_prop",
                            eta_rev=eta,
                            theta_deg=th,
                            preload_alpha_deg=s_alpha,
                            surge_alpha_deg=s_alpha,
                            hold_alpha_deg=(84.0, 72.0),
                            preload_f_N=(f_hi, f_hi),
                            surge_f_N=(f_hi, f_hi),
                            hold_f_N=h_f,
                            t_preload_s=0.1,
                            pulse_on_s=pon,
                            pulse_off_s=poff,
                            wheel_rate_rad_s=WHEEL_MAX_RAD_S,
                            duration_s=duration_s,
                            gravity_proxy=True,
                        ))
    # 2. wall90 rev_prop with init_v_T > 0 comparison (clearly tagged!)
    for iv in (0.5, 1.0, 2.0):
        for s_alpha in ((86.0, 42.0), (82.0, 52.0)):
            specs.append(dict(
                kind="dynamic_surge",
                prop_mode="rev_prop",
                eta_rev=1.00,
                theta_deg=90.0,
                init_v_T_mps=iv,
                preload_alpha_deg=s_alpha,
                surge_alpha_deg=s_alpha,
                hold_alpha_deg=(84.0, 72.0),
                preload_f_N=(-45.0, -45.0),
                surge_f_N=(-45.0, -45.0),
                hold_f_N=(-14.0, -12.0),
                t_preload_s=0.05,
                pulse_on_s=0.6,
                pulse_off_s=0.3,
                wheel_rate_rad_s=WHEEL_MAX_RAD_S,
                duration_s=6.0,
                gravity_proxy=True,
            ))
    return specs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["screen", "full"], default="screen")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args()

    print(f"=== R35 Plan E Climb Scan (mode={args.mode}, workers={args.workers}) ===")

    # Stage 1: pos_prop screen
    pos_thetas = [10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 25.0]
    pos_res = run_batch(build_pos_screen_specs(pos_thetas, duration_s=10.0), workers=args.workers, label="pos_screen")
    print("\n--- BEST pos_prop per theta (gravity_proxy screen) ---")
    pos_best = {}
    for th in pos_thetas:
        sub = [r for r in pos_res if r["spec"]["theta_deg"] == th]
        sub.sort(key=score_climb, reverse=True)
        b = sub[0]
        pos_best[th] = b
        if b["ok"] and not b["error"]:
            o, s = b["obs"], b["spec"]
            print(f"  th={th:4.1f}: 4w_up={o['longest_4w_up_s']:.3f}s tot_up={o['total_4w_up_s']:.3f}s "
                  f"ds={o['ds_base_m']:+.3f}m dz={o['dz_com_m']:+.3f}m minW={o['min_wheel_N']:.2f}N "
                  f"nw%={100-o['pct_no_nonwheel_contact']:.1f}% head={o['peak_head_err_deg']:.1f} roll={o['peak_roll_err_deg']:.1f} "
                  f"a=({s['alpha_f_deg']},{s['alpha_r_deg']}) fn={s['target_fn_N']} r={s['rate']}")
        else:
            print(f"  th={th:4.1f}: ERR {b.get('error')}")

    # Stage 2: rev_prop screen
    rev_res = run_batch(build_rev_screen_specs(duration_s=10.0), workers=args.workers, label="rev_screen")
    print("\n--- BEST rev_prop per (eta, mode, theta) ---")
    for eta in (0.70, 1.00):
        for mode in ("belly_press", "belly_diff", "back_unload"):
            ths = sorted({r["spec"]["theta_deg"] for r in rev_res if r["spec"]["eta_rev"] == eta and r["spec"]["mode"] == mode})
            for th in ths:
                sub = [r for r in rev_res if r["spec"]["eta_rev"] == eta and r["spec"]["mode"] == mode and r["spec"]["theta_deg"] == th]
                sub.sort(key=score_climb, reverse=True)
                b = sub[0]
                if b["ok"] and not b["error"]:
                    o, s = b["obs"], b["spec"]
                    print(f"  e={eta:.2f} {mode:11s} th={th:4.1f}: 4w_up={o['longest_4w_up_s']:.3f}s "
                          f"ds={o['ds_base_m']:+.3f}m dz={o['dz_com_m']:+.3f}m minW={o['min_wheel_N']:.2f}N "
                          f"fn={o['mean_fn_wall_N']:.1f} ft={o['mean_ft_wall_N']:.2f} "
                          f"head={o['peak_head_err_deg']:.1f} roll={o['peak_roll_err_deg']:.1f} "
                          f"a=({s['alpha_f_deg']},{s['alpha_r_deg']}) r={s['rate']} f=({s['f_f_N']},{s['f_r_N']})")
                else:
                    print(f"  e={eta:.2f} {mode:11s} th={th:4.1f}: ERR {b.get('error')}")

    # Stage 3: dynamic surge screen
    surge_res = run_batch(build_surge_screen_specs(duration_s=8.0), workers=args.workers, label="surge_screen")
    print("\n--- BEST dynamic_surge per (theta, eta, init_v_T) ---")
    for th in (25.0, 30.0, 60.0, 90.0):
        for eta in (0.70, 1.00):
            for iv in (0.0, 0.5, 1.0, 2.0):
                sub = [r for r in surge_res if r["spec"]["theta_deg"] == th and r["spec"]["eta_rev"] == eta and r["spec"].get("init_v_T_mps", 0.0) == iv]
                if not sub:
                    continue
                sub.sort(key=score_climb, reverse=True)
                b = sub[0]
                if b["ok"] and not b["error"]:
                    o, s = b["obs"], b["spec"]
                    print(f"  th={th:4.1f} e={eta:.2f} v0={iv:.1f}: 4w_up={o['longest_4w_up_s']:.3f}s 4w_w={o['longest_4w_wall_s']:.3f}s "
                          f"ds_u={o['ds_longest_4w_up_m']:+.3f}m max_s={o['max_s_T_delta_m']:+.3f}m max_z={o['max_z_com_delta_m']:+.3f}m "
                          f"a={s['surge_alpha_deg']} h={s['hold_f_N']} p=({s['pulse_on_s']},{s['pulse_off_s']})")


if __name__ == "__main__":
    main()
