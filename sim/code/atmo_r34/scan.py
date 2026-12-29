"""R34 parallel parameter tuning, angle scanning, deterministic replay, and ground-to-wall transition."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import math
import os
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
from .plant import ClimbPlant, DT_SUB, PROP_MAX_RAD_S, thrust_to_prop_cmd
from atmo_r11.hw2.physics import KF, KQ

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables/r34"


def _check_resources(min_mem_gib: float = 8.0, min_disk_gib: float = 26.0) -> tuple[float, float]:
    mem_avail_gib = 0.0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_avail_gib = float(line.split()[1]) / (1024.0 * 1024.0)
                break
    disk_free_gib = shutil.disk_usage(ROOT).free / (1024.0**3)
    if mem_avail_gib < min_mem_gib:
        raise RuntimeError(f"MemAvailable {mem_avail_gib:.2f} GiB < {min_mem_gib:.2f} GiB")
    if disk_free_gib < min_disk_gib:
        raise RuntimeError(f"Disk free {disk_free_gib:.2f} GiB < {min_disk_gib:.2f} GiB")
    return mem_avail_gib, disk_free_gib


def _force_to_steady_w(f_N: float, eta_rev: float, allow_reverse: bool) -> float:
    if not allow_reverse:
        return float(min(PROP_MAX_RAD_S, math.sqrt(max(0.0, f_N) / KF)))
    if f_N >= 0.0:
        return float(min(PROP_MAX_RAD_S, math.sqrt(f_N / KF)))
    return float(max(-PROP_MAX_RAD_S, -math.sqrt(max(0.0, -f_N) / (KF * max(1e-6, eta_rev)))))


def _build_plant_and_ctrl(spec: dict) -> tuple[ClimbPlant, object, float, float, float]:
    kind = spec["kind"]
    theta = float(spec["theta_deg"])
    seed = int(spec.get("seed", 3400))
    dur_s = float(spec.get("dur_s", 12.0))
    win_start = float(spec.get("win_start_s", 2.0))
    win_end = float(spec.get("win_end_s", 12.0))
    n_ticks = int(round(dur_s / 0.02))
    max_sub = n_ticks * 24 + 48

    if kind == "wheel_only":
        alpha = float(spec.get("alpha_deg", 90.0))
        rate = float(spec.get("rate", 5.5))
        orient = spec.get("orientation", "belly")
        plant = ClimbPlant(
            theta,
            prop_mode="wheel_only",
            orientation=orient,
            alpha_init_deg=(alpha, alpha),
            init_prop_rad_s=0.0,
            along_m=float(spec.get("along_m", 2.0)),
            seed=seed,
            max_substeps=max_sub,
        )
        ctrl = WheelOnlyController(rate=rate, alpha_deg=alpha)
    elif kind == "pos_prop":
        af = float(spec["alpha_f_deg"])
        ar = float(spec["alpha_r_deg"])
        tfn = float(spec.get("target_fn_N", spec.get("total_thrust_N", 46.0)))
        bias_fn = float(spec.get("bias_fn_f_N", 0.0))
        rate = float(spec.get("rate", 5.8))
        guard = float(spec.get("min_wheel_guard_N", 1.0))
        cf = max(0.2, math.cos(math.radians(af)))
        cr = max(0.2, math.cos(math.radians(ar)))
        fn_each = max(0.0, 0.25 * tfn)
        f0 = np.clip([
            (fn_each + 0.25 * bias_fn) / cf,
            (fn_each + 0.25 * bias_fn) / cf,
            (fn_each - 0.25 * bias_fn) / cr,
            (fn_each - 0.25 * bias_fn) / cr,
        ], 0.0, 38.0)
        w0 = [_force_to_steady_w(float(x), 0.70, False) for x in f0]
        plant = ClimbPlant(
            theta,
            prop_mode="pos_prop",
            orientation="belly",
            alpha_init_deg=(af, ar),
            init_prop_rad_s=w0,
            along_m=float(spec.get("along_m", 2.0)),
            seed=seed,
            max_substeps=max_sub,
        )
        ctrl = PosPropController(
            alpha_f_deg=af,
            alpha_r_deg=ar,
            target_fn_N=tfn,
            bias_fn_f_N=bias_fn,
            rate=rate,
            min_wheel_guard_N=guard,
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.20)),
            ki_pitch_load=float(spec.get("ki_pitch_load", 0.25)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.20)),
            ki_roll_load=float(spec.get("ki_roll_load", 0.20)),
            kp_guard=float(spec.get("kp_guard", 2.0)),
            kp_yaw=float(spec.get("kp_yaw", 4.0)),
            kd_yaw=float(spec.get("kd_yaw", 1.0)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.78)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 2.0)),
            max_per_rotor_N=float(spec.get("max_per_rotor_N", 38.0)),
        )
    elif kind == "back_prop":
        af = float(spec["alpha_f_deg"])
        ar = float(spec["alpha_r_deg"])
        fp = float(spec["per_prop_N"])
        rate = float(spec.get("rate", 5.5))
        w0 = _force_to_steady_w(fp, 0.70, False)
        plant = ClimbPlant(
            theta,
            prop_mode="pos_prop",
            orientation="back",
            alpha_init_deg=(af, ar),
            init_prop_rad_s=w0,
            along_m=float(spec.get("along_m", 2.0)),
            seed=seed,
            max_substeps=max_sub,
        )
        ctrl = BackPropController(alpha_f_deg=af, alpha_r_deg=ar, per_prop_N=fp, rate=rate)
    elif kind == "rev_prop":
        af = float(spec["alpha_f_deg"])
        ar = float(spec["alpha_r_deg"])
        ff = float(spec["f_f_N"])
        fr = float(spec["f_r_N"])
        eta = float(spec["eta_rev"])
        rate = float(spec.get("rate", 5.8))
        guard = float(spec.get("min_wheel_guard_N", 2.0))
        w0 = [
            _force_to_steady_w(ff, eta, True),
            _force_to_steady_w(ff, eta, True),
            _force_to_steady_w(fr, eta, True),
            _force_to_steady_w(fr, eta, True),
        ]
        plant = ClimbPlant(
            theta,
            prop_mode="rev_prop",
            orientation="belly",
            eta_rev=eta,
            alpha_init_deg=(af, ar),
            init_prop_rad_s=w0,
            along_m=float(spec.get("along_m", 2.0)),
            seed=seed,
            max_substeps=max_sub,
        )
        ctrl = RevPropController(
            alpha_f_deg=af,
            alpha_r_deg=ar,
            f_f_N=ff,
            f_r_N=fr,
            eta_rev=eta,
            rate=rate,
            min_wheel_guard_N=guard,
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.12)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.08)),
            kp_yaw=float(spec.get("kp_yaw", 4.0)),
            kd_yaw=float(spec.get("kd_yaw", 1.0)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.72)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 5.0)),
            max_neg_N=float(spec.get("max_neg_N", -50.0)),
            max_pos_N=float(spec.get("max_pos_N", 12.0)),
        )
    else:
        raise ValueError(f"unknown kind: {kind}")
    return plant, ctrl, dur_s, win_start, win_end


def run_one(spec: dict) -> dict:
    """Worker function: run one full 1200 Hz simulation purely in memory."""
    t0 = time.perf_counter()
    try:
        plant, ctrl, dur_s, win_start, win_end = _build_plant_and_ctrl(spec)
        n_ticks = int(round(dur_s / 0.02))
        for _ in range(n_ticks):
            plant.step_direct(ctrl.command(plant))
        traj = plant.trajectory()
        meta = plant.meta()
        ev = evaluate_climb(traj, meta, win_start_s=win_start, win_end_s=win_end)
        ev["wall_s"] = round(time.perf_counter() - t0, 2)
        ev["init_gamma_deg"] = round(meta["init_gamma_deg"], 4)
        ev["spec"] = spec
        ev["error"] = None
        return ev
    except Exception as exc:
        return dict(
            strict_pass=False,
            relaxed_climb_ok=False,
            fail_reason=f"exception:{type(exc).__name__}:{str(exc)[:120]}",
            spec=spec,
            wall_s=round(time.perf_counter() - t0, 2),
            error=repr(exc),
        )


def save_compact_run(run_dir: Path, spec: dict, traj: dict[str, np.ndarray], meta: dict, ev: dict, stride: int = 2) -> dict:
    """Save compact raw.csv.gz (<0.55 MiB) and summary.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    # stride=2 => 600 Hz (7200 rows for 12 s), guarantees compact <0.5 MiB gzip while keeping full 1200 Hz verdict in summary.json
    sl = slice(None, None, stride)
    csv_path = run_dir / "raw.csv.gz"
    header = [
        "t_s", "s_T_m", "s_com_m", "z_com_m", "y_base_m", "v_T_mps",
        "head_err_deg", "roll_err_deg",
        "L_FL_N", "L_FR_N", "L_RR_N", "L_RL_N",
        "g_con", "nw_con",
        "F_FL_N", "F_FR_N", "F_RR_N", "F_RL_N",
        "fn_wall_N", "ft_wall_N",
        "flight_V", "max_motor_A", "max_esc_A",
    ]
    n = len(traj["t"])
    idxs = range(0, n, stride)
    with gzip.open(csv_path, "wt", encoding="utf-8", compresslevel=6, newline="") as gz:
        w = csv.writer(gz)
        w.writerow(header)
        for i in idxs:
            w.writerow([
                f"{traj['t'][i]:.4f}",
                f"{traj['s_T'][i]:.4f}",
                f"{traj['s_com'][i]:.4f}",
                f"{traj['z_com'][i]:.4f}",
                f"{traj['y_base'][i]:.4f}",
                f"{traj['v_T'][i]:.4f}",
                f"{traj['head_err_deg'][i]:.3f}",
                f"{traj['max_roll_err_deg'][i]:.3f}",
                f"{traj['wall_loads'][i, 0]:.3f}",
                f"{traj['wall_loads'][i, 1]:.3f}",
                f"{traj['wall_loads'][i, 2]:.3f}",
                f"{traj['wall_loads'][i, 3]:.3f}",
                int(traj["ground_contact"][i]),
                int(traj["nonwheel_contact"][i]),
                f"{traj['thrust_N'][i, 0]:.2f}",
                f"{traj['thrust_N'][i, 1]:.2f}",
                f"{traj['thrust_N'][i, 2]:.2f}",
                f"{traj['thrust_N'][i, 3]:.2f}",
                f"{traj['fn_wall_N'][i]:.2f}",
                f"{traj['ft_wall_N'][i]:.2f}",
                f"{traj['flight_V'][i]:.3f}",
                f"{traj['max_motor_A'][i]:.2f}",
                f"{traj['max_esc_A'][i]:.2f}",
            ])
    sz = csv_path.stat().st_size
    if sz > 600 * 1024:
        # Auto-thin to stride=4 (300 Hz) if still large
        return save_compact_run(run_dir, spec, traj, meta, ev, stride=stride * 2)

    summary = dict(
        spec=spec,
        meta=meta,
        metrics=ev,
        raw_csv_gz=csv_path.name,
        raw_csv_bytes=sz,
        raw_csv_stride=stride,
        raw_csv_hz=1200 // stride,
        note_full_1200hz_evaluated=True,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_confirm(case_name: str, spec: dict, out_root: Path = OUT / "runs") -> dict:
    """Deterministic single-process replay saved to disk."""
    _check_resources()
    plant, ctrl, dur_s, win_start, win_end = _build_plant_and_ctrl(spec)
    n_ticks = int(round(dur_s / 0.02))
    for _ in range(n_ticks):
        plant.step_direct(ctrl.command(plant))
    traj = plant.trajectory()
    meta = plant.meta()
    ev = evaluate_climb(traj, meta, win_start_s=win_start, win_end_s=win_end)
    return save_compact_run(out_root / case_name, spec, traj, meta, ev)


def run_transition(case_name: str, spec: dict, out_root: Path = OUT / "transition") -> dict:
    """Single-process ground-to-wall transition run from flat ground onto inclined wall_0."""
    _check_resources()
    theta = float(spec["theta_deg"])
    kind = spec["kind"]
    dur_s = float(spec.get("dur_s", 16.0))
    n_ticks = int(round(dur_s / 0.02))
    max_sub = n_ticks * 24 + 48
    x0 = float(spec.get("ground_x0_m", 2.80))

    if kind == "wheel_only":
        climb_ctrl = WheelOnlyController(rate=float(spec.get("rate", 5.5)), alpha_deg=90.0)
        plant = ClimbPlant(theta, prop_mode="wheel_only", orientation="belly", ground_start=True, ground_x0_m=x0, max_substeps=max_sub)
        tctrl = TransitionController(climb_ctrl, approach_rate=float(spec.get("approach_rate", 2.0)), blend_s=0.4, target_alpha_f=90.0, target_alpha_r=90.0, use_prop=False)
    elif kind == "pos_prop":
        af, ar = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"])
        climb_ctrl = PosPropController(
            alpha_f_deg=af, alpha_r_deg=ar,
            total_thrust_N=float(spec["total_thrust_N"]),
            bias_f_N=float(spec.get("bias_f_N", 0.0)),
            rate=float(spec.get("rate", 5.8)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 1.8)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.25)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.15)),
            kp_guard=float(spec.get("kp_guard", 4.0)),
            kp_yaw=float(spec.get("kp_yaw", 4.0)),
            kd_yaw=float(spec.get("kd_yaw", 1.0)),
        )
        plant = ClimbPlant(theta, prop_mode="pos_prop", orientation="belly", ground_start=True, ground_x0_m=x0, max_substeps=max_sub)
        tctrl = TransitionController(climb_ctrl, approach_rate=float(spec.get("approach_rate", 2.0)), blend_s=float(spec.get("blend_s", 0.8)), target_alpha_f=af, target_alpha_r=ar, use_prop=True)
    elif kind == "rev_prop":
        af, ar = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"])
        eta = float(spec["eta_rev"])
        climb_ctrl = RevPropController(
            alpha_f_deg=af, alpha_r_deg=ar,
            f_f_N=float(spec["f_f_N"]), f_r_N=float(spec["f_r_N"]),
            eta_rev=eta, rate=float(spec.get("rate", 5.8)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 2.0)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.12)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.08)),
            kp_yaw=float(spec.get("kp_yaw", 3.5)),
            kd_yaw=float(spec.get("kd_yaw", 1.0)),
        )
        plant = ClimbPlant(theta, prop_mode="rev_prop", orientation="belly", eta_rev=eta, ground_start=True, ground_x0_m=x0, max_substeps=max_sub)
        tctrl = TransitionController(climb_ctrl, approach_rate=float(spec.get("approach_rate", 2.0)), blend_s=float(spec.get("blend_s", 0.8)), target_alpha_f=af, target_alpha_r=ar, use_prop=True)
    else:
        raise ValueError(f"unsupported transition kind: {kind}")

    for _ in range(n_ticks):
        plant.step_direct(tctrl.command(plant))
    traj = plant.trajectory()
    meta = plant.meta()
    meta["wall_entered_t_s"] = tctrl.wall_entered_t

    # If robot entered the wall, evaluate the 10 s window starting 1.5 s after wall entry (after blend settles)
    if tctrl.wall_entered_t is not None and tctrl.wall_entered_t + 11.5 <= dur_s:
        ws = tctrl.wall_entered_t + 1.5
        we = ws + 10.0
    else:
        ws = max(0.0, dur_s - 10.0)
        we = dur_s
    ev = evaluate_climb(traj, meta, win_start_s=ws, win_end_s=we)
    ev["transition_entered_wall"] = tctrl.wall_entered_t is not None
    ev["wall_entered_t_s"] = tctrl.wall_entered_t
    ev["pre_window_nonwheel_events"] = int(np.sum(traj["nonwheel_contact"][traj["t"] <= ws]))
    ev["whole_run_nonwheel_events"] = int(np.sum(traj["nonwheel_contact"]))
    return save_compact_run(out_root / case_name, spec, traj, meta, ev, stride=4)


def run_batch(specs: list[dict], max_workers: int = 8) -> list[dict]:
    _check_resources()
    results: list[dict | None] = [None] * len(specs)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(run_one, s): i for i, s in enumerate(specs)}
        for fut in as_completed(fut_map):
            i = fut_map[fut]
            results[i] = fut.result()
    return [r for r in results if r is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["wheel", "tune_pos", "tune_rev", "back_check"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    mem, disk = _check_resources()
    print(f"[start] stage={args.stage} workers={args.workers} mem_avail={mem:.2f}GiB disk_free={disk:.2f}GiB", flush=True)

    if args.stage == "wheel":
        angles = [5.0, 5.5, 6.0, 6.25, 6.5, 6.75, 7.0]
        specs = [dict(kind="wheel_only", theta_deg=a, rate=5.5, alpha_deg=90.0) for a in angles]
        res = run_batch(specs, args.workers)
        for r in res:
            a = r["spec"]["theta_deg"]
            print(f"wheel {a:5.2f}deg pass={r['strict_pass']} ds={r.get('ds_base_m',0):.3f} v={r.get('v_early_mps',0):.3f}/{r.get('v_mid_mps',0):.3f}/{r.get('v_late_mps',0):.3f} rb={r.get('max_rollback_m',0):.4f} minL={r.get('min_wheel_N',0):.2f} h={r.get('peak_head_err_deg',0):.2f} r={r.get('peak_roll_err_deg',0):.2f} reason={r['fail_reason']}", flush=True)

    elif args.stage == "tune_pos":
        # Quick systematic grid at 9.0, 9.5, 10.0 deg
        specs = []
        for theta in [9.0, 10.0]:
            for af, ar in [(45.0, 54.5), (46.0, 56.0), (48.0, 58.0), (50.0, 60.5), (55.0, 66.5)]:
                for ftot in [44.0, 52.0, 60.0, 68.0, 76.0]:
                    for bias_f in [-6.0, 0.0, 6.0]:
                        specs.append(dict(
                            kind="pos_prop", theta_deg=theta,
                            alpha_f_deg=af, alpha_r_deg=ar,
                            total_thrust_N=ftot, bias_f_N=bias_f,
                            rate=5.8, min_wheel_guard_N=1.5,
                            dur_s=8.0, win_start_s=2.0, win_end_s=8.0,
                        ))
        # Trim to keep fast: focus on bias_f=0 first + selected
        specs = [s for s in specs if s["bias_f_N"] == 0.0 or (s["alpha_f_deg"] == 46.0 and s["total_thrust_N"] in (52.0, 68.0))]
        print(f"running {len(specs)} pos_prop tune configs...", flush=True)
        res = run_batch(specs, args.workers)
        res.sort(key=lambda r: (r["spec"]["theta_deg"], r["strict_pass"], r.get("ds_base_m", -99)), reverse=True)
        for r in res[:25]:
            s = r["spec"]
            print(f"pos {s['theta_deg']:4.1f} af={s['alpha_f_deg']:4.1f} ar={s['alpha_r_deg']:4.1f} F={s['total_thrust_N']:4.1f} bf={s['bias_f_N']:+4.1f} | pass={str(r['strict_pass']):5s} relax={str(r['relaxed_climb_ok']):5s} ds={r.get('ds_base_m',0):+6.3f} minL={r.get('min_wheel_N',0):5.2f} h={r.get('peak_head_err_deg',0):5.2f} r={r.get('peak_roll_err_deg',0):5.2f} mA={r.get('peak_motor_A',0):4.1f} eA={r.get('peak_esc_A',0):4.1f} {r['fail_reason']}", flush=True)

    elif args.stage == "tune_rev":
        specs = []
        for eta in [0.70, 1.00]:
            for af, ar in [(56.0, 46.0), (60.5, 50.0), (66.5, 55.0), (73.5, 60.0), (81.0, 65.0)]:
                for ff, fr in [(-10.0, -10.0), (-20.0, -20.0), (-30.0, -30.0), (-15.0, -30.0), (-30.0, -15.0), (-25.0, 0.0), (0.0, -25.0)]:
                    if eta == 0.70 and (ff < -35 or fr < -35):
                        continue
                    specs.append(dict(
                        kind="rev_prop", theta_deg=8.5, eta_rev=eta,
                        alpha_f_deg=af, alpha_r_deg=ar,
                        f_f_N=ff, f_r_N=fr,
                        rate=5.8, min_wheel_guard_N=1.5,
                        dur_s=8.0, win_start_s=2.0, win_end_s=8.0,
                    ))
        print(f"running {len(specs)} rev_prop tune configs...", flush=True)
        res = run_batch(specs, args.workers)
        for eta in [0.70, 1.00]:
            sub = [r for r in res if r["spec"]["eta_rev"] == eta]
            sub.sort(key=lambda r: (r["strict_pass"], r["relaxed_climb_ok"], r.get("ds_base_m", -99)), reverse=True)
            print(f"=== TOP rev_prop eta={eta:.2f} @ 8.5 deg ===", flush=True)
            for r in sub[:15]:
                s = r["spec"]
                print(f"  af={s['alpha_f_deg']:4.1f} ar={s['alpha_r_deg']:4.1f} ff={s['f_f_N']:+5.1f} fr={s['f_r_N']:+5.1f} | pass={str(r['strict_pass']):5s} relax={str(r['relaxed_climb_ok']):5s} ds={r.get('ds_base_m',0):+6.3f} minL={r.get('min_wheel_N',0):5.2f} h={r.get('peak_head_err_deg',0):5.2f} r={r.get('peak_roll_err_deg',0):5.2f} mA={r.get('peak_motor_A',0):4.1f} eA={r.get('peak_esc_A',0):4.1f} {r['fail_reason']}", flush=True)

    elif args.stage == "back_check":
        specs = [
            dict(kind="back_prop", theta_deg=6.0, alpha_f_deg=18.0, alpha_r_deg=18.0, per_prop_N=15.0, rate=5.5),
            dict(kind="back_prop", theta_deg=7.0, alpha_f_deg=18.0, alpha_r_deg=18.0, per_prop_N=15.0, rate=5.5),
            dict(kind="back_prop", theta_deg=7.0, alpha_f_deg=12.0, alpha_r_deg=22.0, per_prop_N=20.0, rate=5.5),
            dict(kind="back_prop", theta_deg=8.0, alpha_f_deg=12.0, alpha_r_deg=22.0, per_prop_N=20.0, rate=5.5),
            dict(kind="back_prop", theta_deg=7.0, alpha_f_deg=16.0, alpha_r_deg=22.0, per_prop_N=20.0, rate=5.5),
            dict(kind="back_prop", theta_deg=8.0, alpha_f_deg=18.0, alpha_r_deg=18.0, per_prop_N=20.0, rate=5.5),
        ]
        res = run_batch(specs, args.workers)
        for r in res:
            s = r["spec"]
            print(f"back {s['theta_deg']:4.1f} af={s['alpha_f_deg']:4.1f} ar={s['alpha_r_deg']:4.1f} fp={s['per_prop_N']:4.1f} | pass={str(r['strict_pass']):5s} relax={str(r['relaxed_climb_ok']):5s} ds={r.get('ds_base_m',0):+6.3f} minL={r.get('min_wheel_N',0):5.2f} h={r.get('peak_head_err_deg',0):5.2f} r={r.get('peak_roll_err_deg',0):5.2f} {r['fail_reason']}", flush=True)

    print(f"[done] elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
