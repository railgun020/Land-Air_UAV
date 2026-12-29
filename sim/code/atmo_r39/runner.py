"""R39 controlled-concurrency simulation runner (1200 Hz MuJoCo, max_workers <= 2).

Executes the full R39 matrix:
  - Calibration primitives (calib_roll, calib_fly, calib_hover)
  - A. long_range_hybrid (amphib vs quad_same_hw vs quad_lightweight)
  - B. perch_and_wait (amphib vs quad_same_hw vs quad_lightweight vs quad_lw_landed)
  - C. low_ceiling_narrow + low_ceiling_wide (honest comparison)
  - D. adverse_crosswind_mild / adverse_crosswind_strong / low_soc_survival
  - E. rough_high_gap_quad_wins (honest boundary where quad_lightweight wins!)
  - Sensitivity sweep on quad_lightweight deadweight_frac (10/15/20/25/32%) in long_range_hybrid & calib_fly.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import os
from pathlib import Path
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from .avionics_bridge import R39AvionicsBridge
from .controllers import R39AmphibController, R39QuadController
from .models import get_scene_spec
from .plant import R39Plant, SUBSTEPS

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "deliverables/r39/physics"


def run_single_episode(
    scene_id: str,
    vehicle_mode: str,
    *,
    seed: int = 39000,
    deadweight_frac: float | None = None,
    run_tag: str | None = None,
    save_trace: bool = True,
    out_dir: Path | None = None,
    flight_soc_override: float | None = None,
    flight_r_override: float | None = None,
) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    spec = get_scene_spec(scene_id)
    plant = R39Plant(
        scene_id,
        vehicle_mode,
        deadweight_frac=deadweight_frac,
        for_render=False,
        flight_soc_override=flight_soc_override,
        flight_r_override=flight_r_override,
    )
    bridge = R39AvionicsBridge(seed=seed, init_pos=tuple(float(v) for v in plant.pos0))
    if vehicle_mode == "amphib":
        ctrl = R39AmphibController(spec, plant.total_mass_kg)
    else:
        ctrl = R39QuadController(spec, plant.total_mass_kg, can_land_wait=(vehicle_mode == "quad_lw_landed"))

    tag = run_tag or f"{scene_id}__{vehicle_mode}"
    trace_rows: list[dict[str, Any]] = []
    max_steps = int(round(spec.timeout_s * 1200.0))
    ctrl_steps = max_steps // SUBSTEPS

    exception_msg: str | None = None
    goal_reached = False
    goal_time_s: float | None = None

    try:
        for ck in range(ctrl_steps):
            est = bridge.sample_and_estimate(plant)
            cmd = ctrl.command(est)
            plant.apply_command(
                cmd["tilt_deg"],
                cmd["swing_deg"],
                cmd["wheel_rad_s"],
                cmd["prop_rad_s"],
            )
            for _ in range(SUBSTEPS):
                plant.step_substep()
            snap = plant.snapshot()
            snap["mode"] = ctrl.mode_label
            if save_trace:
                trace_rows.append(snap)

            x_true = float(plant.data.qpos[0])
            if scene_id == "calib_hover":
                if plant.t_s >= spec.perch_wait_s + 1.5:
                    goal_reached = True
                    goal_time_s = float(plant.t_s)
                    break
            elif x_true >= spec.goal_x_m - 0.22:
                if scene_id != "perch_and_wait" or ctrl._perch_done:
                    goal_reached = True
                    goal_time_s = float(plant.t_s)
                    break
            # Early stop if catastrophic flip/crash far below ceiling or bus collapse drop
            if plant.flipped and plant.t_s > 0.5:
                break
            if plant.bus_collapse and float(plant.data.qpos[2]) < 0.08 and plant.vehicle_mode != "amphib":
                break
    except Exception as exc:
        exception_msg = f"{type(exc).__name__}: {exc}"

    dist_m = max(1e-3, float(plant.data.qpos[0]) - float(spec.start_x_m))
    flight_Wh = float(plant.power["flight"]["Wh"])
    ground_Wh = float(plant.power["ground"]["Wh"])
    total_Wh = flight_Wh + ground_Wh
    # Strict mission success: reached goal, no flip, no bus collapse, no ceiling/wall crash
    fatal_crash = bool(plant.flipped or plant.bus_collapse or plant.ceiling_hit_steps > 5 or plant.wall_hit_steps > 10)
    if scene_id == "calib_hover":
        success = bool(goal_reached and not fatal_crash and exception_msg is None)
        wh_per_m = None
    else:
        success = bool(goal_reached and not fatal_crash and exception_msg is None)
        wh_per_m = total_Wh / dist_m if dist_m > 0.5 else None

    if save_trace and out_dir is not None and trace_rows:
        tdir = out_dir / "traces"
        tdir.mkdir(parents=True, exist_ok=True)
        gz_path = tdir / f"{tag}.csv.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trace_rows)

    res = dict(
        tag=tag,
        scene_id=scene_id,
        vehicle_mode=vehicle_mode,
        deadweight_frac=deadweight_frac,
        seed=seed,
        mass_kg=round(plant.total_mass_kg, 4),
        physics_hz=1200,
        dt_s=1.0 / 1200.0,
        gravity=[0.0, 0.0, -9.81],
        prop_mode="pos_prop",
        oracle=False,
        success=success,
        goal_reached=goal_reached,
        goal_time_s=round(goal_time_s, 3) if goal_time_s is not None else None,
        sim_time_s=round(float(plant.t_s), 3),
        final_x_m=round(float(plant.data.qpos[0]), 3),
        dist_m=round(dist_m, 3),
        path_len_m=round(float(plant.path_len_m), 3),
        flight_Wh=round(flight_Wh, 5),
        ground_Wh=round(ground_Wh, 5),
        total_Wh=round(total_Wh, 5),
        wh_per_m=round(wh_per_m, 5) if wh_per_m is not None else None,
        avg_total_W=round(total_Wh / max(1e-6, plant.t_s / 3600.0), 2),
        avg_flight_W=round(flight_Wh / max(1e-6, plant.t_s / 3600.0), 2),
        avg_ground_W=round(ground_Wh / max(1e-6, plant.t_s / 3600.0), 2),
        energy_breakdown={k: round(v, 5) for k, v in plant.energy_breakdown.items()},
        min_flight_V=round(float(plant.power["flight"]["min_V"]), 3),
        min_ground_V=round(float(plant.power["ground"]["min_V"]), 3),
        peak_flight_A=round(float(plant.power["flight"]["peak_A"]), 2),
        peak_esc_A=round(float(plant.peak_esc_A), 2),
        peak_motor_A=round(float(plant.peak_motor_A), 2),
        esc_overcurrent=bool(plant.esc_overcurrent),
        bus_collapse=bool(plant.bus_collapse),
        bus_collapse_t=round(plant.bus_collapse_t, 3) if plant.bus_collapse_t is not None else None,
        flipped=bool(plant.flipped),
        max_tilt_deg=round(float(plant.max_tilt_deg), 2),
        max_abs_y_m=round(float(plant.max_abs_y_m), 3),
        min_z_m=round(float(plant.min_z_m), 3),
        max_z_m=round(float(plant.max_z_m), 3),
        ceiling_hit_steps=int(plant.ceiling_hit_steps),
        wall_hit_steps=int(plant.wall_hit_steps),
        obstacle_hit_steps=int(plant.obstacle_hit_steps),
        nonwheel_contact_steps=int(plant.nonwheel_contact_steps),
        first_fatal_hit=plant.first_fatal_hit,
        first_nonwheel=plant.first_nonwheel,
        n_transitions=int(getattr(ctrl, "n_transitions", 0)),
        max_abs_xfrc_base_nowind=float(plant.max_abs_xfrc_base_nowind),
        max_abs_wind_N=round(float(plant.max_abs_wind_N), 3),
        max_abs_qfrc_applied=float(plant.max_abs_qfrc_applied),
        est_err_mean_m=round(bridge.err_pos_sum / max(1, bridge.n_frames), 4),
        est_err_max_m=round(bridge.err_pos_max, 4),
        xml_sha256=plant.xml_sha256,
        exception=exception_msg,
        wall_s=round(time.perf_counter() - t0_wall, 2),
    )
    if out_dir is not None:
        mdir = out_dir / "runs"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / f"{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def default_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    # 1. Calibration primitives
    jobs.append(dict(scene_id="calib_roll", vehicle_mode="amphib", tag="calib_roll__amphib"))
    for vm in ("amphib", "quad_same_hw", "quad_lightweight", "quad_lw_26pct"):
        jobs.append(dict(scene_id="calib_fly", vehicle_mode=vm, tag=f"calib_fly__{vm}"))
    for vm in ("amphib", "quad_same_hw", "quad_lightweight"):
        jobs.append(dict(scene_id="calib_hover", vehicle_mode=vm, tag=f"calib_hover__{vm}"))

    # 2. Main comparison scenarios
    for sc in ("long_range_hybrid", "low_ceiling_narrow", "low_ceiling_wide", "adverse_crosswind_mild", "adverse_crosswind_strong", "low_soc_survival", "rough_high_gap_quad_wins"):
        for vm in ("amphib", "quad_same_hw", "quad_lightweight"):
            jobs.append(dict(scene_id=sc, vehicle_mode=vm, tag=f"{sc}__{vm}"))

    # 3. Perch-and-wait (includes extra honest quad_lw_landed baseline!)
    for vm in ("amphib", "quad_same_hw", "quad_lightweight", "quad_lw_landed"):
        jobs.append(dict(scene_id="perch_and_wait", vehicle_mode=vm, tag=f"perch_and_wait__{vm}"))

    # 4. Deadweight sensitivity sweep (10%, 15%, 20%, 25% on calib_fly & long_range_hybrid)
    for frac in (0.10, 0.15, 0.20, 0.25):
        pct = int(round(frac * 100))
        jobs.append(dict(scene_id="calib_fly", vehicle_mode="quad_lightweight", deadweight_frac=frac, tag=f"calib_fly__quad_lw_{pct}pct"))
        jobs.append(dict(scene_id="long_range_hybrid", vehicle_mode="quad_lightweight", deadweight_frac=frac, tag=f"long_range_hybrid__quad_lw_{pct}pct"))
    return jobs


def _worker(job: dict[str, Any]) -> dict[str, Any]:
    return run_single_episode(
        scene_id=job["scene_id"],
        vehicle_mode=job["vehicle_mode"],
        deadweight_frac=job.get("deadweight_frac"),
        run_tag=job["tag"],
        save_trace=True,
        out_dir=OUT_DIR,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--filter", type=str, default="")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = default_jobs()
    if args.smoke:
        jobs = [
            dict(scene_id="calib_roll", vehicle_mode="amphib", tag="calib_roll__amphib"),
            dict(scene_id="calib_fly", vehicle_mode="quad_lightweight", tag="calib_fly__quad_lightweight"),
            dict(scene_id="long_range_hybrid", vehicle_mode="amphib", tag="long_range_hybrid__amphib"),
            dict(scene_id="low_ceiling_narrow", vehicle_mode="amphib", tag="low_ceiling_narrow__amphib"),
            dict(scene_id="low_ceiling_narrow", vehicle_mode="quad_lightweight", tag="low_ceiling_narrow__quad_lightweight"),
        ]
    elif args.filter:
        jobs = [j for j in jobs if args.filter in j["tag"]]

    print(f"[R39] Launching {len(jobs)} jobs with workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for j in jobs:
            r = _worker(j)
            results.append(r)
            print(f"  DONE {r['tag']:42s} ok={str(r['success']):5s} x={r['final_x_m']:5.2f} t={r['sim_time_s']:5.2f}s Wh={r['total_Wh']:6.3f} minV={r['min_flight_V']:5.2f} esc={r['peak_esc_A']:4.1f}A ({r['wall_s']:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker, j): j for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                print(f"  DONE {r['tag']:42s} ok={str(r['success']):5s} x={r['final_x_m']:5.2f} t={r['sim_time_s']:5.2f}s Wh={r['total_Wh']:6.3f} minV={r['min_flight_V']:5.2f} esc={r['peak_esc_A']:4.1f}A ({r['wall_s']:.1f}s)", flush=True)

    results.sort(key=lambda r: r["tag"])
    out_file = OUT_DIR / ("r39_smoke_results.json" if args.smoke else "r39_raw_results.json")
    out_file.write_text(json.dumps(dict(n_runs=len(results), wall_total_s=round(time.perf_counter() - t0, 2), results=results), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R39] Saved {len(results)} results to {out_file} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
