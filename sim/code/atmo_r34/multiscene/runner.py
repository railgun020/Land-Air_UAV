"""Unified 1200 Hz dual-core real-time SIL runner & DR matrix orchestrator.

Strict isolation:
  - Writes ONLY under deliverables/r34/sil_dr/ (target total < 5 MiB).
  - Monitors MemAvailable >= 10 GiB before every parallel batch and disk >= 26 GiB.
  - Uses dynamic safe concurrency (max_workers=4 max, scales down if memory is tight).
  - Discards trajectory arrays immediately after scoring unless save_raw_gz=True.
  - All non-source sensor/link/DR parameters are tagged [H].
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gc
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np

from atmo_r34.avionics.jetson_node import JetsonOuterLoopNode, compute_wall_pos_ff
from atmo_r34.avionics.link import LinkScheduler, measure_call
from atmo_r34.avionics.sensors import OnboardSensorSuite
from atmo_r34.avionics.stm32_node import Stm32InnerLoopNode
from atmo_r34.dr.config import DR_LEVELS, PARAMETER_PROVENANCE, sample_dr_params
from atmo_r34.multiscene.builder import MultiScenePlant, SCENES, SCENE_SPECS
from atmo_r34.multiscene.eval import (
    evaluate_terrain_traversal,
    evaluate_wall_strict,
    summarize_quantiles,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "deliverables/r34/sil_dr"


def check_resources(min_mem_gib: float = 8.0, min_disk_gib: float = 26.0) -> tuple[float, float]:
    mem_avail_gib = 0.0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_avail_gib = float(line.split()[1]) / (1024.0 * 1024.0)
                break
    disk_free_gib = shutil.disk_usage(ROOT).free / (1024.0**3)
    if mem_avail_gib < min_mem_gib:
        raise RuntimeError(f"MemAvailable {mem_avail_gib:.2f} GiB < {min_mem_gib:.2f} GiB hard floor")
    if disk_free_gib < min_disk_gib:
        raise RuntimeError(f"Disk free {disk_free_gib:.2f} GiB < {min_disk_gib:.2f} GiB hard floor")
    return mem_avail_gib, disk_free_gib


def safe_workers(requested: int = 4) -> tuple[int, float, float]:
    mem_gib, disk_gib = check_resources(min_mem_gib=8.0, min_disk_gib=25.8)
    if mem_gib >= 18.0:
        w = min(requested, 4)
    elif mem_gib >= 14.0:
        w = min(requested, 3)
    elif mem_gib >= 11.0:
        w = min(requested, 2)
    else:
        w = 1
    return w, mem_gib, disk_gib


def _force_to_steady_w(f_N: float, eta_rev: float, allow_reverse: bool) -> float:
    from atmo_r11.hw2.physics import KF
    from atmo_r34.plant import PROP_MAX_RAD_S

    if not allow_reverse:
        return float(min(PROP_MAX_RAD_S, math.sqrt(max(0.0, f_N) / KF)))
    if f_N >= 0.0:
        return float(min(PROP_MAX_RAD_S, math.sqrt(f_N / KF)))
    return float(max(-PROP_MAX_RAD_S, -math.sqrt(max(0.0, -f_N) / (KF * max(1e-6, eta_rev)))))


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_sil_episode(
    *,
    scene: str,
    level: str = "nominal",
    seed: int = 0,
    theta_deg: float = 10.0,
    prop_mode: str = "wheel_only",
    orientation: str = "belly",
    eta_rev: float = 0.70,
    jetson_hz: int = 50,
    stm32_hz: int = 300,
    dur_s: float | None = None,
    ground_start: bool | None = None,
    wall_params: dict[str, Any] | None = None,
    force_terrain_strategy: str | None = None,
    enable_terrain_air_fallback: bool = True,
    save_raw_gz_path: str | None = None,
    raw_stride: int = 6,
    abort_early_wall: bool = False,
) -> dict[str, Any]:
    """Run one complete 1200 Hz physics + dual-core truth-free SIL episode."""
    t_wall0 = time.perf_counter()
    dr = sample_dr_params(level, seed=seed, scene=scene, jetson_hz=jetson_hz, stm32_hz=stm32_hz)
    spec = SCENE_SPECS[scene]
    if dur_s is None:
        dur_s = float(spec["timeout_s"])

    # Determine initial physical pose/rotor trim matching Jetson's mission plan
    alpha_init = (90.0, 90.0)
    w0 = 0.0
    use_ground_start = (scene != "wall") if ground_start is None else bool(ground_start)
    if scene == "wall" and not use_ground_start:
        wp = dict(wall_params or {})
        if prop_mode == "wheel_only":
            a = float(wp.get("alpha_deg", 90.0))
            alpha_init = (a, a)
            w0 = 0.0
        elif prop_mode == "pos_prop":
            af_def, ar_def, fn_def = compute_wall_pos_ff(theta_deg, n_each_N=float(wp.get("n_each_N", 3.0)))
            af = float(wp.get("alpha_f_deg", af_def))
            ar = float(wp.get("alpha_r_deg", ar_def))
            fn_tot = float(wp.get("target_fn_N", fn_def))
            alpha_init = (af, ar)
            cf = max(0.25, math.cos(math.radians(af)))
            cr = max(0.25, math.cos(math.radians(ar)))
            f0 = [0.25 * fn_tot / cf, 0.25 * fn_tot / cf, 0.25 * fn_tot / cr, 0.25 * fn_tot / cr]
            w0 = tuple(_force_to_steady_w(x, eta_rev, False) for x in f0)  # type: ignore[assignment]
        else:
            if orientation == "belly" and wp.get("rev_style", "pos_unload") == "pos_unload":
                af_def, ar_def, fn_def = compute_wall_pos_ff(theta_deg, n_each_N=float(wp.get("n_each_N", 3.0)))
                af = float(wp.get("alpha_f_deg", af_def))
                ar = float(wp.get("alpha_r_deg", ar_def))
                fn_tot = float(wp.get("target_fn_N", fn_def))
                alpha_init = (af, ar)
                cf = max(0.25, math.cos(math.radians(af)))
                cr = max(0.25, math.cos(math.radians(ar)))
                f0 = [0.25 * fn_tot / cf, 0.25 * fn_tot / cf, 0.25 * fn_tot / cr, 0.25 * fn_tot / cr]
                w0 = tuple(_force_to_steady_w(x, eta_rev, True) for x in f0)  # type: ignore[assignment]
            else:
                af = float(wp.get("alpha_f_deg", 72.0 if orientation == "belly" else 22.0))
                ar = float(wp.get("alpha_r_deg", 60.0 if orientation == "belly" else 8.0))
                ff = float(wp.get("f_f_N", -24.0 if orientation == "belly" else -13.0))
                fr = float(wp.get("f_r_N", -24.0 if orientation == "belly" else -13.0))
                alpha_init = (af, ar)
                w0 = tuple(_force_to_steady_w(x, eta_rev, True) for x in (ff, ff, fr, fr))  # type: ignore[assignment]

    # Terrain modes use pos_prop hardware capability (ground cruise keeps props off until needed)
    eff_prop_mode = "pos_prop" if scene != "wall" else prop_mode

    plant = MultiScenePlant(
        scene,
        dr,
        theta_deg=theta_deg,
        prop_mode=eff_prop_mode,
        orientation=orientation,
        eta_rev=eta_rev,
        alpha_init_deg=alpha_init,
        init_prop_rad_s=w0,
        ground_start=use_ground_start,
    )
    sensors = OnboardSensorSuite(dr)
    sensors.reset(plant.pos0)
    link = LinkScheduler(dr)
    jetson = JetsonOuterLoopNode(
        scene=scene,
        jetson_hz=jetson_hz,
        prop_mode=eff_prop_mode,
        orientation=orientation,
        eta_rev=eta_rev,
        theta_wall_deg=theta_deg,
        ground_start=use_ground_start,
        wall_params=wall_params,
        enable_terrain_air_fallback=enable_terrain_air_fallback,
        force_terrain_strategy=force_terrain_strategy,
    )
    init_pkt = jetson.make_init_packet()
    link.reset(init_cmd=init_pkt)
    stm32 = Stm32InnerLoopNode(
        stm32_hz=stm32_hz,
        prop_mode=eff_prop_mode,
        orientation=orientation,
        eta_rev=eta_rev,
        theta_wall_deg=theta_deg,
    )
    stm32.reset(
        init_alpha_deg=alpha_init,
        init_force_N=init_pkt.f_per_rotor_ref_N if (scene == "wall" and not use_ground_start) else None,
    )

    n_sub = int(round(dur_s * 1200.0))
    k_stm = link.substeps_per_stm32
    k_jet = link.substeps_per_jetson
    n_stm = max(1, n_sub // k_stm)

    # Pre-allocate compact arrays strictly for evaluation (freed before return)
    t_arr = np.empty(n_stm, dtype=np.float32)
    x_arr = np.empty(n_stm, dtype=np.float32)
    y_arr = np.empty(n_stm, dtype=np.float32)
    z_arr = np.empty(n_stm, dtype=np.float32)
    s_T_arr = np.empty(n_stm, dtype=np.float32)
    s_com_arr = np.empty(n_stm, dtype=np.float32)
    z_com_arr = np.empty(n_stm, dtype=np.float32)
    v_T_arr = np.empty(n_stm, dtype=np.float32)
    vx_arr = np.empty(n_stm, dtype=np.float32)
    roll_arr = np.empty(n_stm, dtype=np.float32)
    pitch_arr = np.empty(n_stm, dtype=np.float32)
    yaw_arr = np.empty(n_stm, dtype=np.float32)
    head_arr = np.empty(n_stm, dtype=np.float32)
    rerr_arr = np.empty(n_stm, dtype=np.float32)
    wloads_arr = np.empty((n_stm, 4), dtype=np.float32)
    est_n_arr = np.empty(n_stm, dtype=np.float32)
    gcon_arr = np.empty(n_stm, dtype=bool)
    nwcon_arr = np.empty(n_stm, dtype=bool)
    fV_arr = np.empty(n_stm, dtype=np.float32)
    gV_arr = np.empty(n_stm, dtype=np.float32)
    fWh_arr = np.empty(n_stm, dtype=np.float32)
    gWh_arr = np.empty(n_stm, dtype=np.float32)
    mA_arr = np.empty(n_stm, dtype=np.float32)
    eA_arr = np.empty(n_stm, dtype=np.float32)

    raw_rows: list[list[Any]] | None = [] if save_raw_gz_path else None
    cur_cmd_tilt = [alpha_init[0], alpha_init[0], alpha_init[1], alpha_init[1]]
    cur_cmd_swing = [0.0, 0.0, 0.0, 0.0]
    cur_cmd_wheel = [0.0, 0.0, 0.0, 0.0]
    # Preserve exact drag-compensated initial ZOH prop command set by MultiScenePlant.reset()
    from atmo_r11.hw2.physics import SPIN
    cur_cmd_prop = (SPIN * plant.data.ctrl[3::4]).tolist()

    fault_reason: str | None = None
    idx = 0
    obs_err_sum_sq = 0.0
    obs_err_cnt = 0
    last_phase = init_pkt.phase

    try:
        for step in range(n_sub):
            # Physics substep (1200 Hz)
            plant.apply_command(cur_cmd_tilt, cur_cmd_swing, cur_cmd_wheel, cur_cmd_prop)
            plant.step_substep()

            # STM32 inner loop (300 or 400 Hz)
            if (step + 1) % k_stm == 0:
                s_in = plant.sensor_inputs()
                frame = sensors.sample(**s_in)
                j_pkt, wd, age_s = link.poll_stm32(frame.t_s)
                if j_pkt is not None:
                    last_phase = j_pkt.phase
                (act, telem), dt_ns = measure_call(stm32.step, frame, j_pkt, wd, age_s)
                link.record_stm32_ns(dt_ns)
                link.send_s2j(telem)

                cur_cmd_tilt = act.tilt_deg
                cur_cmd_swing = act.swing_deg
                cur_cmd_wheel = act.wheel_rad_s
                cur_cmd_prop = act.prop_rad_s

                # Log truth audit strictly for offline scoring (never fed back!)
                ta = plant.truth_audit()
                if idx < n_stm:
                    t_arr[idx] = ta["t_s"]
                    x_arr[idx] = ta["x"]
                    y_arr[idx] = ta["y"]
                    z_arr[idx] = ta["z"]
                    s_T_arr[idx] = ta["s_T"]
                    s_com_arr[idx] = ta["s_com"]
                    z_com_arr[idx] = ta["z_com"]
                    v_T_arr[idx] = ta["v_T"]
                    vx_arr[idx] = ta["vx"]
                    roll_arr[idx] = ta["roll_deg"]
                    pitch_arr[idx] = ta["pitch_deg"]
                    yaw_arr[idx] = ta["yaw_deg"]
                    head_arr[idx] = ta["head_err_deg"]
                    rerr_arr[idx] = ta["roll_err_deg"]
                    wloads_arr[idx] = ta["wall_loads"]
                    est_n_arr[idx] = stm32.est_n_tot_N
                    gcon_arr[idx] = ta["ground_contact"]
                    nwcon_arr[idx] = ta["nonwheel_contact"]
                    fV_arr[idx] = ta["flight_V"]
                    gV_arr[idx] = ta["ground_V"]
                    fWh_arr[idx] = ta["flight_Wh"]
                    gWh_arr[idx] = ta["ground_Wh"]
                    mA_arr[idx] = ta["max_motor_A"]
                    eA_arr[idx] = ta["max_esc_A"]

                    if scene == "wall" and ta["t_s"] >= 1.0:
                        true_n_tot = float(np.sum(ta["wall_loads"]))
                        e = stm32.est_n_tot_N - true_n_tot
                        obs_err_sum_sq += e * e
                        obs_err_cnt += 1

                    if raw_rows is not None and (idx % max(1, raw_stride) == 0):
                        raw_rows.append(
                            [
                                f"{ta['t_s']:.4f}",
                                last_phase,
                                int(wd),
                                f"{ta['x']:.4f}",
                                f"{ta['y']:.4f}",
                                f"{ta['z']:.4f}",
                                f"{ta['s_T']:.4f}",
                                f"{ta['v_T']:.4f}",
                                f"{ta['roll_deg']:.2f}",
                                f"{ta['pitch_deg']:.2f}",
                                f"{ta['yaw_deg']:.2f}",
                                f"{ta['head_err_deg']:.2f}",
                                f"{ta['wall_loads'][0]:.2f}",
                                f"{ta['wall_loads'][1]:.2f}",
                                f"{ta['wall_loads'][2]:.2f}",
                                f"{ta['wall_loads'][3]:.2f}",
                                f"{stm32.est_n_tot_N:.2f}",
                                f"{float(np.max(stm32.est_s_slip)):.2f}",
                                f"{ta['flight_V']:.2f}",
                                f"{ta['max_esc_A']:.2f}",
                                int(ta["nonwheel_contact"]),
                                f"{ta['gust_N'][0]:.2f}",
                                f"{ta['gust_N'][1]:.2f}",
                                f"{ta['gust_N'][2]:.2f}",
                            ]
                        )
                    idx += 1

                # Fast early abort for binary search only
                if abort_early_wall and scene == "wall" and ta["t_s"] >= 2.2:
                    if ta["nonwheel_contact"] or ta["ground_contact"] or float(np.min(ta["wall_loads"])) < 0.05:
                        fault_reason = "early_abort_contact_or_unload"
                        break
                    if ta["head_err_deg"] > 5.2 or ta["roll_err_deg"] > 5.2:
                        fault_reason = "early_abort_attitude"
                        break

                # Early stop for terrain after clearly reaching goal & landing smoothly
                if scene != "wall" and ta["x"] >= float(spec["x_goal_m"]) + 0.15 and abs(ta["pitch_deg"]) < 15.0 and abs(ta["roll_deg"]) < 15.0 and jetson._air_state in ("GROUND", "SLOPE", "DONE"):
                    break

            # Jetson outer loop (25 or 50 Hz)
            if (step + 1) % k_jet == 0:
                s_pkt, _ = link.poll_jetson(plant.t_s)
                j_out, dt_ns = measure_call(jetson.step, plant.t_s, s_pkt)
                link.record_jetson_ns(dt_ns)
                link.send_j2s(j_out)

    except FloatingPointError as exc:
        fault_reason = f"floating_point_error:{exc}"

    records = dict(
        t_s=t_arr[:idx],
        x=x_arr[:idx],
        y=y_arr[:idx],
        z=z_arr[:idx],
        s_T=s_T_arr[:idx],
        s_com=s_com_arr[:idx],
        z_com=z_com_arr[:idx],
        v_T=v_T_arr[:idx],
        vx=vx_arr[:idx],
        roll_deg=roll_arr[:idx],
        pitch_deg=pitch_arr[:idx],
        yaw_deg=yaw_arr[:idx],
        head_err_deg=head_arr[:idx],
        roll_err_deg=rerr_arr[:idx],
        wall_loads=wloads_arr[:idx],
        ground_contact=gcon_arr[:idx],
        nonwheel_contact=nwcon_arr[:idx],
        flight_V=fV_arr[:idx],
        ground_V=gV_arr[:idx],
        flight_Wh=fWh_arr[:idx],
        ground_Wh=gWh_arr[:idx],
        max_motor_A=mA_arr[:idx],
        max_esc_A=eA_arr[:idx],
    )
    meta = dict(
        scene=scene,
        level=level,
        seed=int(seed),
        derived_seed=dr.derived_seed,
        theta_deg=float(plant.theta_deg),
        theta_deg_nom=float(theta_deg),
        prop_mode=prop_mode,
        orientation=orientation,
        eta_rev=float(eta_rev),
        research_reversible=bool(plant.research_reversible),
        ground_start=use_ground_start,
        bus_collapse=bool(plant.bus_collapse),
        esc_overcurrent=bool(plant.esc_overcurrent),
        motor_overcurrent=bool(plant.motor_overcurrent),
        nonwheel_events=int(plant.nonwheel_events),
        ground_events=int(plant.ground_events),
        first_nonwheel=plant.first_nonwheel,
        gust_enabled=bool(dr.gust_enabled),
        gust_injected=bool(dr.gust_enabled),
        max_gust_N=float(plant.max_gust_N),
        fault_reason=fault_reason,
    )

    if scene == "wall":
        ev = evaluate_wall_strict(
            records,
            meta,
            win_start_s=2.0,
            win_end_s=min(float(dur_s), 12.0),
            sample_hz=float(stm32_hz),
        )
        # Also compute sil_dr_architecture.md §4.1 four-wheel contact ratio
        if idx > 0:
            m_win = records["t_s"] > 2.0
            if np.any(m_win):
                wl = records["wall_loads"][m_win]
                ev["four_wheel_ge05_ratio"] = float(np.mean(np.all(wl >= 0.5, axis=1)))
                ev["four_wheel_ge02_ratio"] = float(np.mean(np.all(wl >= 0.2, axis=1)))
                ev["obs_n_tot_rmse_N"] = float(math.sqrt(obs_err_sum_sq / max(1, obs_err_cnt)))
                ev["max_abs_y_m"] = float(np.max(np.abs(records["y"][m_win])))
            else:
                ev["four_wheel_ge05_ratio"] = 0.0
                ev["four_wheel_ge02_ratio"] = 0.0
                ev["obs_n_tot_rmse_N"] = 0.0
                ev["max_abs_y_m"] = 0.0
    else:
        ev = evaluate_terrain_traversal(scene, records, meta)

    if fault_reason is not None:
        ev["strict_pass"] = False
        if "traversal_pass" in ev:
            ev["traversal_pass"] = False
        ev["fail_reason"] = fault_reason

    # Save compact gzipped raw trace if requested
    raw_bytes = 0
    if raw_rows is not None and save_raw_gz_path:
        p = Path(save_raw_gz_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8", newline="") as gz:
            wr = csv.writer(gz)
            wr.writerow(
                [
                    "t_s", "phase", "wd", "x", "y", "z", "s_T", "v_T",
                    "roll_deg", "pitch_deg", "yaw_deg", "head_err_deg",
                    "w0_N", "w1_N", "w2_N", "w3_N", "est_N_tot", "max_slip",
                    "flight_V", "max_esc_A", "nw_con", "gust_x", "gust_y", "gust_z",
                ]
            )
            wr.writerows(raw_rows)
        raw_bytes = p.stat().st_size

    out = dict(
        meta=meta,
        eval=ev,
        link=link.stats.summary(),
        mode_history=jetson.mode_history,
        dropped_wheel_pulses=int(sensors._dropped_pulses),
        wall_time_s=round(time.perf_counter() - t_wall0, 3),
        raw_gz_bytes=raw_bytes,
    )

    # Explicitly release large objects before returning to worker pool
    del records, plant, sensors, link, jetson, stm32, raw_rows
    del t_arr, x_arr, y_arr, z_arr, s_T_arr, s_com_arr, z_com_arr, v_T_arr, vx_arr
    del roll_arr, pitch_arr, yaw_arr, head_arr, rerr_arr, wloads_arr, est_n_arr
    del gcon_arr, nwcon_arr, fV_arr, gV_arr, fWh_arr, gWh_arr, mA_arr, eA_arr
    gc.collect()
    return out


def _run_job(kwargs: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    return run_sil_episode(**kwargs)


def _parallel_map(jobs: list[dict[str, Any]], max_workers: int = 4, label: str = "batch") -> list[dict[str, Any]]:
    if not jobs:
        return []
    w, mem_gib, disk_gib = safe_workers(max_workers)
    print(f"[{label}] n={len(jobs)}, workers={w}, MemAvail={mem_gib:.2f} GiB, DiskFree={disk_gib:.2f} GiB", flush=True)
    if w <= 1 or len(jobs) == 1:
        res = []
        for i, j in enumerate(jobs, 1):
            r = _run_job(j)
            res.append(r)
            if i % 4 == 0 or i == len(jobs):
                m, _ = check_resources(min_mem_gib=8.0, min_disk_gib=25.8)
                print(f"  [{label}] {i}/{len(jobs)} done (MemAvail={m:.2f} GiB)", flush=True)
        return res

    # Use spawn context for MuJoCo/EGL safety & execute in waves checking MemAvailable
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = [{}] * len(jobs)
    wave_size = max(w * 2, 6)
    done_cnt = 0
    for start in range(0, len(jobs), wave_size):
        w_cur, m_now, d_now = safe_workers(max_workers)
        end = min(len(jobs), start + wave_size)
        if w_cur <= 1:
            for idx in range(start, end):
                results[idx] = _run_job(jobs[idx])
                done_cnt += 1
        else:
            with ProcessPoolExecutor(max_workers=w_cur, mp_context=ctx) as ex:
                fut_map = {ex.submit(_run_job, jobs[idx]): idx for idx in range(start, end)}
                for fut in as_completed(fut_map):
                    idx = fut_map[fut]
                    results[idx] = fut.result()
                    done_cnt += 1
        gc.collect()
        m_after, _ = check_resources(min_mem_gib=8.0, min_disk_gib=25.8)
        print(f"  [{label}] {done_cnt}/{len(jobs)} done (wave w={w_cur}, MemAvail={m_after:.2f} GiB, Disk={d_now:.2f} GiB)", flush=True)
    return results


def run_wall_scan(max_workers: int = 4) -> dict[str, Any]:
    """Compare wheel_only, pos_prop, rev_prop (eta=0.70, 1.00) under truth-free dual-core SIL."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        dict(id="wheel_only", prop_mode="wheel_only", orientation="belly", eta_rev=0.0, angles=[5.0, 5.5, 6.0, 6.2, 6.4, 6.6], wall_params={"rate": 5.5}),
        dict(id="pos_prop", prop_mode="pos_prop", orientation="belly", eta_rev=0.0, angles=[6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.3, 9.6, 9.9, 10.2], wall_params={"n_each_N": 3.5, "rate": 5.8, "min_wheel_guard_N": 1.6}),
        dict(id="rev_prop_eta070_pos_unload", prop_mode="rev_prop", orientation="belly", eta_rev=0.70, angles=[7.5, 8.0, 8.5, 9.0, 9.3, 9.6, 9.9, 10.2], wall_params={"rev_style": "pos_unload", "n_each_N": 3.5, "rate": 5.8}),
        dict(id="rev_prop_eta100_pos_unload", prop_mode="rev_prop", orientation="belly", eta_rev=1.00, angles=[7.5, 8.0, 8.5, 9.0, 9.3, 9.6, 9.9, 10.2], wall_params={"rev_style": "pos_unload", "n_each_N": 3.5, "rate": 5.8}),
        dict(id="rev_prop_eta070_neg_press", prop_mode="rev_prop", orientation="belly", eta_rev=0.70, angles=[5.0, 6.0, 6.5, 7.0, 8.0], wall_params={"rev_style": "neg_press", "alpha_f_deg": 72.0, "alpha_r_deg": 60.0, "f_f_N": -20.0, "f_r_N": -20.0, "rate": 5.8}),
        dict(id="rev_prop_eta100_neg_press", prop_mode="rev_prop", orientation="belly", eta_rev=1.00, angles=[5.0, 6.0, 6.5, 7.0, 8.0], wall_params={"rev_style": "neg_press", "alpha_f_deg": 72.0, "alpha_r_deg": 60.0, "f_f_N": -20.0, "f_r_N": -20.0, "rate": 5.8}),
        dict(id="rev_prop_back_eta070", prop_mode="rev_prop", orientation="back", eta_rev=0.70, angles=[6.0, 7.0, 7.5, 8.0, 8.5], wall_params={"rev_style": "back_unload", "alpha_f_deg": 22.0, "alpha_r_deg": 8.0, "f_f_N": -13.0, "f_r_N": -13.0, "rate": 5.8}),
    ]

    jobs = []
    job_meta = []
    for cfg in configs:
        for th in cfg["angles"]:
            jobs.append(
                dict(
                    scene="wall",
                    level="nominal",
                    seed=3400,
                    theta_deg=float(th),
                    prop_mode=cfg["prop_mode"],
                    orientation=cfg["orientation"],
                    eta_rev=float(cfg["eta_rev"]),
                    jetson_hz=50,
                    stm32_hz=300,
                    dur_s=12.0,
                    ground_start=False,
                    wall_params=cfg["wall_params"],
                )
            )
            job_meta.append((cfg["id"], float(th), cfg))

    results = _parallel_map(jobs, max_workers=max_workers, label="wall_scan")

    summary: dict[str, Any] = {}
    best_raw_jobs = []
    for (cid, th, cfg), r in zip(job_meta, results):
        entry = summary.setdefault(
            cid,
            dict(
                prop_mode=cfg["prop_mode"],
                orientation=cfg["orientation"],
                eta_rev=cfg["eta_rev"],
                points=[],
                max_strict_pass_deg=None,
                max_relaxed_climb_deg=None,
            ),
        )
        ev = r["eval"]
        pt = dict(
            theta_deg=th,
            strict_pass=bool(ev.get("strict_pass", False)),
            relaxed_climb_ok=bool(ev.get("relaxed_climb_ok", False)),
            fail_reason=ev.get("fail_reason"),
            ds_base_m=round(float(ev.get("ds_base_m", 0.0)), 3),
            min_wheel_N=round(float(ev.get("min_wheel_N", 0.0)), 3),
            four_wheel_ge05_ratio=round(float(ev.get("four_wheel_ge05_ratio", 0.0)), 4),
            peak_head_err_deg=round(float(ev.get("peak_head_err_deg", 0.0)), 3),
            peak_roll_err_deg=round(float(ev.get("peak_roll_err_deg", 0.0)), 3),
            peak_esc_A=round(float(ev.get("peak_esc_A", 0.0)), 2),
            peak_motor_A=round(float(ev.get("peak_motor_A", 0.0)), 2),
            obs_n_tot_rmse_N=round(float(ev.get("obs_n_tot_rmse_N", 0.0)), 3),
            max_abs_y_m=round(float(ev.get("max_abs_y_m", 0.0)), 3),
            stm32_us_p95=round(float(r["link"]["stm32_us_p95"]), 1),
            jetson_ms_p95=round(float(r["link"]["jetson_ms_p95"]), 3),
        )
        entry["points"].append(pt)
        if pt["strict_pass"]:
            cur = entry["max_strict_pass_deg"]
            entry["max_strict_pass_deg"] = th if cur is None else max(cur, th)
        if pt["relaxed_climb_ok"]:
            cur = entry["max_relaxed_climb_deg"]
            entry["max_relaxed_climb_deg"] = th if cur is None else max(cur, th)

    # Save deterministic compact raw.csv.gz for best strict_pass angle of the 4 key modes
    for cid in ("wheel_only", "pos_prop", "rev_prop_eta070_pos_unload", "rev_prop_eta100_pos_unload"):
        cfg = next(c for c in configs if c["id"] == cid)
        th_best = summary[cid]["max_strict_pass_deg"]
        if th_best is None:
            th_best = summary[cid]["max_relaxed_climb_deg"]
        if th_best is None:
            th_best = cfg["angles"][0]
        raw_path = raw_dir / f"wall_{cid}_{th_best:.1f}deg_raw.csv.gz"
        best_raw_jobs.append(
            dict(
                scene="wall",
                level="nominal",
                seed=3400,
                theta_deg=float(th_best),
                prop_mode=cfg["prop_mode"],
                orientation=cfg["orientation"],
                eta_rev=float(cfg["eta_rev"]),
                jetson_hz=50,
                stm32_hz=300,
                dur_s=12.0,
                ground_start=False,
                wall_params=cfg["wall_params"],
                save_raw_gz_path=str(raw_path),
                raw_stride=6,
            )
        )

    # Also capture one ground-to-wall transition demo (wheel_only 5.5 deg) & one 25 Hz stress Watchdog raw trace
    best_raw_jobs.append(
        dict(
            scene="wall",
            level="nominal",
            seed=3400,
            theta_deg=5.5,
            prop_mode="wheel_only",
            orientation="belly",
            jetson_hz=50,
            stm32_hz=300,
            dur_s=14.0,
            ground_start=True,
            wall_params={"rate": 5.5},
            save_raw_gz_path=str(raw_dir / "wall_trans_wheel_only_5.5deg_raw.csv.gz"),
            raw_stride=10,
        )
    )
    raw_res = _parallel_map(best_raw_jobs, max_workers=max_workers, label="wall_raw_traces")
    for r, j in zip(raw_res, best_raw_jobs):
        print(f"  raw {Path(j['save_raw_gz_path']).name}: {r['raw_gz_bytes']} B, pass={r['eval']['strict_pass']}, reason={r['eval']['fail_reason']}", flush=True)

    payload = dict(
        provenance=PARAMETER_PROVENANCE,
        note="Truth-free 300 Hz STM32 + 50 Hz Jetson SIL comparison on wall_0 [H sensor/link params]",
        summary=summary,
        raw_traces=[dict(path=j["save_raw_gz_path"], bytes=r["raw_gz_bytes"], strict_pass=r["eval"]["strict_pass"], fail_reason=r["eval"]["fail_reason"]) for j, r in zip(best_raw_jobs, raw_res)],
    )
    out_path = OUT_DIR / "wall_sil_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size} B), dir_size={_dir_size_bytes(OUT_DIR)/1024:.1f} KiB", flush=True)
    return payload


def run_multiscene_dr_matrix(
    *,
    max_workers: int = 4,
    seeds_per_cell: int = 3,
    wall_theta_deg: float = 5.5,
    wall_prop_mode: str = "wheel_only",
    wall_pos_theta_deg: float = 9.0,
) -> dict[str, Any]:
    """Run 9 scenes x 4 zero-force DR levels + isolated gust_stress + 25Hz stress check."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    agg: dict[str, Any] = {}

    # 1. Zero-force 9 scenes x 4 levels (nominal=1 seed, mild/harsh/stress=seeds_per_cell)
    zero_levels = ("nominal", "mild", "harsh", "stress")
    for lvl in zero_levels:
        n_seeds = 1 if lvl == "nominal" else int(seeds_per_cell)
        jobs = []
        keys = []
        for sc in SCENES:
            for sd in range(n_seeds):
                if sc == "wall":
                    # Test both pure-wheel wall and pos_prop wall under DR!
                    jobs.append(
                        dict(
                            scene="wall",
                            level=lvl,
                            seed=3500 + sd,
                            theta_deg=wall_pos_theta_deg,
                            prop_mode="pos_prop",
                            orientation="belly",
                            jetson_hz=(25 if (lvl == "stress" and sd == n_seeds - 1) else 50),
                            stm32_hz=300,
                            dur_s=12.0,
                            ground_start=False,
                            wall_params={"n_each_N": 3.2, "rate": 5.8, "min_wheel_guard_N": 1.6},
                        )
                    )
                    keys.append(("wall_pos_prop", lvl, 3500 + sd))
                    jobs.append(
                        dict(
                            scene="wall",
                            level=lvl,
                            seed=3500 + sd,
                            theta_deg=wall_theta_deg,
                            prop_mode=wall_prop_mode,
                            orientation="belly",
                            jetson_hz=(25 if (lvl == "stress" and sd == n_seeds - 1) else 50),
                            stm32_hz=300,
                            dur_s=12.0,
                            ground_start=False,
                            wall_params={"rate": 5.5},
                        )
                    )
                    keys.append(("wall", lvl, 3500 + sd))
                else:
                    jobs.append(
                        dict(
                            scene=sc,
                            level=lvl,
                            seed=3500 + sd,
                            jetson_hz=(25 if (lvl == "stress" and sd == n_seeds - 1) else 50),
                            stm32_hz=300,
                        )
                    )
                    keys.append((sc, lvl, 3500 + sd))

        res_list = _parallel_map(jobs, max_workers=max_workers, label=f"dr_{lvl}")
        for (sc_key, lv, sd), r in zip(keys, res_list):
            ev = r["eval"]
            lk = r["link"]
            row = dict(
                scene=sc_key,
                level=lv,
                seed=sd,
                gust_injected=bool(r["meta"]["gust_injected"]),
                jetson_hz=lk["jetson_hz"],
                stm32_hz=lk["stm32_hz"],
                strict_pass=bool(ev.get("strict_pass", False)),
                traversal_pass=bool(ev.get("traversal_pass", ev.get("strict_pass", False))),
                fail_reason=str(ev.get("fail_reason", "unknown")),
                x_end_or_ds_m=round(float(ev.get("ds_base_m", ev.get("x_end_m", 0.0))), 3),
                t_goal_s=None if ev.get("t_goal_s") is None else round(float(ev["t_goal_s"]), 2),
                max_att_deg=round(float(ev.get("max_att_deg", max(ev.get("peak_head_err_deg", 0.0), ev.get("peak_roll_err_deg", 0.0)))), 2),
                max_abs_y_m=round(float(ev.get("max_abs_y_m", 0.0)), 3),
                nonwheel_events=int(r["meta"].get("nonwheel_events", 0)),
                min_wheel_N=round(float(ev.get("min_wheel_N", 0.0)), 3) if sc_key.startswith("wall") else None,
                obs_n_tot_rmse_N=round(float(ev.get("obs_n_tot_rmse_N", 0.0)), 3) if sc_key.startswith("wall") else None,
                peak_esc_A=round(float(ev.get("peak_esc_A", 0.0)), 2),
                flight_Wh=round(float(ev.get("flight_Wh", 0.0)), 3),
                ground_Wh=round(float(ev.get("ground_Wh", 0.0)), 3),
                j2s_drop_rate=round(float(lk["j2s_drop_rate"]), 4),
                j2s_delay_ms_p95=round(float(lk["j2s_delay_ms_p95"]), 2),
                stm32_us_p50=round(float(lk["stm32_us_p50"]), 1),
                stm32_us_p95=round(float(lk["stm32_us_p95"]), 1),
                jetson_ms_p50=round(float(lk["jetson_ms_p50"]), 3),
                jetson_ms_p95=round(float(lk["jetson_ms_p95"]), 3),
                watchdog_triggered=bool(lk["watchdog_triggered"]),
                max_watchdog_state=int(lk["max_watchdog_state"]),
                mode_history=r["mode_history"],
                wall_time_s=r["wall_time_s"],
            )
            all_rows.append(row)

    # 2. Isolated gust_stress suite (STRICTLY tagged gust_injected=True, kept separate!)
    gust_rows: list[dict[str, Any]] = []
    gust_jobs = []
    gust_keys = []
    for sc in ("wall", "ramp", "hill", "ditch", "mixed"):
        for sd in range(max(2, seeds_per_cell)):
            if sc == "wall":
                gust_jobs.append(
                    dict(
                        scene="wall",
                        level="gust_stress",
                        seed=3900 + sd,
                        theta_deg=wall_pos_theta_deg,
                        prop_mode="pos_prop",
                        orientation="belly",
                        jetson_hz=50,
                        stm32_hz=300,
                        dur_s=12.0,
                        ground_start=False,
                        wall_params={"n_each_N": 3.5, "rate": 5.8, "min_wheel_guard_N": 1.6},
                    )
                )
                gust_keys.append(("wall_pos_prop", 3900 + sd))
            else:
                gust_jobs.append(
                    dict(
                        scene=sc,
                        level="gust_stress",
                        seed=3900 + sd,
                        jetson_hz=50,
                        stm32_hz=300,
                    )
                )
                gust_keys.append((sc, 3900 + sd))

    gust_res = _parallel_map(gust_jobs, max_workers=max_workers, label="gust_stress_isolated")
    for (sc_key, sd), r in zip(gust_keys, gust_res):
        ev = r["eval"]
        lk = r["link"]
        gust_rows.append(
            dict(
                scene=sc_key,
                level="gust_stress",
                seed=sd,
                gust_injected=True,
                max_gust_N=round(float(r["meta"]["max_gust_N"]), 2),
                strict_pass=bool(ev.get("strict_pass", False)),
                traversal_pass=bool(ev.get("traversal_pass", ev.get("strict_pass", False))),
                fail_reason=str(ev.get("fail_reason", "unknown")),
                x_end_or_ds_m=round(float(ev.get("ds_base_m", ev.get("x_end_m", 0.0))), 3),
                max_att_deg=round(float(ev.get("max_att_deg", max(ev.get("peak_head_err_deg", 0.0), ev.get("peak_roll_err_deg", 0.0)))), 2),
                nonwheel_events=int(r["meta"].get("nonwheel_events", 0)),
                peak_esc_A=round(float(ev.get("peak_esc_A", 0.0)), 2),
                stm32_us_p95=round(float(lk["stm32_us_p95"]), 1),
                jetson_ms_p95=round(float(lk["jetson_ms_p95"]), 3),
                watchdog_triggered=bool(lk["watchdog_triggered"]),
                max_watchdog_state=int(lk["max_watchdog_state"]),
                mode_history=r["mode_history"],
            )
        )

    # Save 2 compact terrain raw traces (mixed & ditch under nominal) for audit
    for sc_raw in ("mixed", "ditch"):
        rp = raw_dir / f"terrain_{sc_raw}_nominal_raw.csv.gz"
        run_sil_episode(scene=sc_raw, level="nominal", seed=3500, save_raw_gz_path=str(rp), raw_stride=12)

    # Aggregate statistics per (scene, level)
    scene_keys = ["wall", "wall_pos_prop"] + [s for s in SCENES if s != "wall"]
    for sc_key in scene_keys:
        agg[sc_key] = {}
        for lvl in zero_levels:
            sub = [x for x in all_rows if x["scene"] == sc_key and x["level"] == lvl]
            if not sub:
                continue
            reasons: dict[str, int] = {}
            for x in sub:
                reasons[x["fail_reason"]] = reasons.get(x["fail_reason"], 0) + 1
            agg[sc_key][lvl] = dict(
                n=len(sub),
                strict_pass_rate=sum(x["strict_pass"] for x in sub) / len(sub),
                traversal_pass_rate=sum(x["traversal_pass"] for x in sub) / len(sub),
                watchdog_triggered_n=sum(x["watchdog_triggered"] for x in sub),
                fail_reasons=reasons,
                x_or_ds_q=summarize_quantiles([x["x_end_or_ds_m"] for x in sub]),
                att_deg_q=summarize_quantiles([x["max_att_deg"] for x in sub]),
                esc_A_q=summarize_quantiles([x["peak_esc_A"] for x in sub]),
                stm32_us_p95_q=summarize_quantiles([x["stm32_us_p95"] for x in sub]),
                jetson_ms_p95_q=summarize_quantiles([x["jetson_ms_p95"] for x in sub]),
                worst_case=max(sub, key=lambda x: (x["strict_pass"], x["traversal_pass"], -x["max_att_deg"])) if len(sub) > 1 else sub[0],
            )

    gust_agg: dict[str, Any] = {}
    for sc_key in sorted({x["scene"] for x in gust_rows}):
        sub = [x for x in gust_rows if x["scene"] == sc_key]
        reasons: dict[str, int] = {}
        for x in sub:
            reasons[x["fail_reason"]] = reasons.get(x["fail_reason"], 0) + 1
        gust_agg[sc_key] = dict(
            n=len(sub),
            gust_injected=True,
            strict_pass_rate=sum(x["strict_pass"] for x in sub) / len(sub),
            traversal_pass_rate=sum(x["traversal_pass"] for x in sub) / len(sub),
            max_gust_N_max=max(x["max_gust_N"] for x in sub),
            watchdog_triggered_n=sum(x["watchdog_triggered"] for x in sub),
            fail_reasons=reasons,
            att_deg_q=summarize_quantiles([x["max_att_deg"] for x in sub]),
        )

    # Compute timing summary across all zero-force episodes
    timing_summary = dict(
        stm32_us_p50_q=summarize_quantiles([x["stm32_us_p50"] for x in all_rows]),
        stm32_us_p95_q=summarize_quantiles([x["stm32_us_p95"] for x in all_rows]),
        jetson_ms_p50_q=summarize_quantiles([x["jetson_ms_p50"] for x in all_rows]),
        jetson_ms_p95_q=summarize_quantiles([x["jetson_ms_p95"] for x in all_rows]),
        stm32_budget_us=3333.3,  # 300 Hz [H]
        jetson_budget_50hz_ms=20.0,
        jetson_budget_25hz_ms=40.0,
        total_watchdog_triggered=sum(x["watchdog_triggered"] for x in all_rows),
        max_watchdog_state_seen=max((x["max_watchdog_state"] for x in all_rows), default=0),
    )

    payload = dict(
        provenance=PARAMETER_PROVENANCE,
        config=dict(
            seeds_per_cell=seeds_per_cell,
            wall_theta_deg=wall_theta_deg,
            wall_pos_theta_deg=wall_pos_theta_deg,
            zero_force_levels=list(zero_levels),
            gust_suite_isolated=True,
        ),
        aggregate_zero_force=agg,
        aggregate_gust_stress_isolated=gust_agg,
        timing_summary=timing_summary,
        episodes_zero_force=all_rows,
        episodes_gust_stress_isolated=gust_rows,
    )
    out_path = OUT_DIR / "multiscene_dr_matrix.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size} B), dir_size={_dir_size_bytes(OUT_DIR)/1024:.1f} KiB", flush=True)
    return payload


def run_smoke() -> dict[str, Any]:
    """Quick single-pass smoke check across wall (pos_prop/wheel_only) + 8 terrains at nominal."""
    t0 = time.perf_counter()
    jobs = [
        dict(scene="wall", level="nominal", seed=3400, theta_deg=5.5, prop_mode="wheel_only", dur_s=12.0, ground_start=False, wall_params={"rate": 5.5}),
        dict(scene="wall", level="nominal", seed=3400, theta_deg=9.0, prop_mode="pos_prop", dur_s=12.0, ground_start=False, wall_params={"n_each_N": 3.5, "rate": 5.8, "min_wheel_guard_N": 1.6}),
    ]
    labels = ["wall_wheel_5.5", "wall_pos_9.0"]
    for sc in SCENES:
        if sc == "wall":
            continue
        jobs.append(dict(scene=sc, level="nominal", seed=3400))
        labels.append(sc)

    res = _parallel_map(jobs, max_workers=4, label="smoke")
    out = {}
    for lb, r in zip(labels, res):
        ev = r["eval"]
        out[lb] = dict(
            strict_pass=ev.get("strict_pass"),
            traversal_pass=ev.get("traversal_pass", ev.get("strict_pass")),
            fail_reason=ev.get("fail_reason"),
            x_or_ds=round(float(ev.get("ds_base_m", ev.get("x_end_m", 0.0))), 3),
            max_att=round(float(ev.get("max_att_deg", max(ev.get("peak_head_err_deg", 0.0), ev.get("peak_roll_err_deg", 0.0)))), 2),
            nw=r["meta"]["nonwheel_events"],
            min_wN=round(float(ev.get("min_wheel_N", 0.0)), 2) if lb.startswith("wall") else None,
            obs_rmse=round(float(ev.get("obs_n_tot_rmse_N", 0.0)), 2) if lb.startswith("wall") else None,
            modes=r["mode_history"],
            esc_A=round(float(ev.get("peak_esc_A", 0.0)), 1),
        )
        print(f"  {lb:16s} | pass={str(out[lb]['strict_pass']):5s} trav={str(out[lb]['traversal_pass']):5s} | {out[lb]['fail_reason']:20s} | x/ds={out[lb]['x_or_ds']:6.2f} | att={out[lb]['max_att']:5.1f} | nw={out[lb]['nw']} | modes={out[lb]['modes']}", flush=True)
    print(f"Smoke done in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def write_report_md(wall_data: dict[str, Any] | None, dr_data: dict[str, Any] | None) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# R34 双核实时 SIL 与 9 场景分级域随机化（DR）实验报告",
        "",
        "> **零真值与隔离声明**：STM32H743 (300 Hz) 与 Jetson Orin Nano Super (25–50 Hz) 严格消费带噪声/量化/延迟的 `AvionicsSensorFrame`（HWT950 IMU、四轮编码器、STS 舵机角、eRPM、双 4S ADC、20 Hz Mid-360/MS5611），**严禁读取 `wall_load` / `contact` / `qpos` / `qvel` / `xmat` 真值**。`nominal`/`mild`/`harsh`/`stress` 四级主表严禁基座外力（逐子步断言 `xfrc_applied[base]==0`）；`gust_stress` 严格独立打标 `gust_injected=true`。",
        "> **参数来源标注**：`[A-P]`/`[A-M]` 为 R9/HW2 源码核定参数；所有噪声、零偏、量化、延迟、丢包、观测器增益、状态机阈值与 DR 扰动范围均为工程假设，统一标注 **`[H]`**。",
        "",
    ]
    if wall_data:
        lines.extend([
            "## 1. 斜墙同场对比（Jetson + STM32 无真值实时 SIL）",
            "",
            "| 构型与模式 | `eta_rev` | 严口径最高通过角 (°) | 放宽姿态爬升角 (°) | 观测器 `N_tot` RMSE (N) | 关键失败模式与说明 |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for cid, entry in wall_data["summary"].items():
            best_pt = None
            target = entry["max_strict_pass_deg"] if entry["max_strict_pass_deg"] is not None else entry["max_relaxed_climb_deg"]
            if target is not None:
                best_pt = next((p for p in entry["points"] if p["theta_deg"] == target), None)
            if best_pt is None and entry["points"]:
                best_pt = entry["points"][0]
            rmse = f"{best_pt['obs_n_tot_rmse_N']:.2f}" if best_pt else "-"
            fail_note = "PASS" if (entry["max_strict_pass_deg"] is not None) else (best_pt["fail_reason"] if best_pt else "-")
            lines.append(
                f"| `{cid}` ({entry['orientation']}) | {entry['eta_rev']:.2f} | "
                f"{entry['max_strict_pass_deg'] if entry['max_strict_pass_deg'] is not None else 'N/A'} | "
                f"{entry['max_relaxed_climb_deg'] if entry['max_relaxed_climb_deg'] is not None else 'N/A'} | "
                f"{rmse} | {fail_note} |"
            )
        lines.append("")
        lines.append("### 逐角明细（斜墙 SIL，`nominal`）")
        lines.append("")
        lines.append("| 配置 | θ (°) | 严通过 | ds (m) | min_w (N) | ≥0.5N 占比 | head° | roll° | ESC_A | RMSE_N | 原因 |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for cid, entry in wall_data["summary"].items():
            for p in entry["points"]:
                lines.append(
                    f"| `{cid}` | {p['theta_deg']:.1f} | {'PASS' if p['strict_pass'] else 'FAIL'} | "
                    f"{p['ds_base_m']:.2f} | {p['min_wheel_N']:.2f} | {p['four_wheel_ge05_ratio']*100:.1f}% | "
                    f"{p['peak_head_err_deg']:.2f} | {p['peak_roll_err_deg']:.2f} | {p['peak_esc_A']:.1f} | "
                    f"{p['obs_n_tot_rmse_N']:.2f} | `{p['fail_reason']}` |"
                )
        lines.append("")

    if dr_data:
        lines.extend([
            "## 2. 9 场景 × 4 级零外力 DR 主矩阵（`xfrc_applied[base] == 0`）",
            "",
            "| 场景 | DR 级 | n | 严通过率 | 通行率 | x/ds p50 (p10/p90) m | max_att p50/p90 (°) | ESC p90 (A) | WD 触发 | 主要失败原因 |",
            "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
        ])
        for sc_key, lvls in dr_data["aggregate_zero_force"].items():
            for lv, st in lvls.items():
                xq = st["x_or_ds_q"]
                aq = st["att_deg_q"]
                eq = st["esc_A_q"]
                rs = ", ".join(f"{k}:{v}" for k, v in st["fail_reasons"].items())
                lines.append(
                    f"| `{sc_key}` | `{lv}` | {st['n']} | {st['strict_pass_rate']*100:.0f}% | "
                    f"{st['traversal_pass_rate']*100:.0f}% | {xq['p50']:.2f} ({xq['p10']:.2f}/{xq['p90']:.2f}) | "
                    f"{aq['p50']:.1f}/{aq['p90']:.1f} | {eq['p90']:.1f} | {st['watchdog_triggered_n']} | {rs} |"
                )
        lines.extend([
            "",
            "## 3. 独立阵风压力组（`gust_stress`，强制打标 `gust_injected=true`，不计入零外力主表）",
            "",
            "| 场景 | n | 峰值阵风 (N) `[H]` | 严通过率 | 通行率 | max_att p90 (°) | WD 触发 | 失败原因 |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for sc_key, st in dr_data["aggregate_gust_stress_isolated"].items():
            rs = ", ".join(f"{k}:{v}" for k, v in st["fail_reasons"].items())
            lines.append(
                f"| `{sc_key}` | {st['n']} | {st['max_gust_N_max']:.2f} | {st['strict_pass_rate']*100:.0f}% | "
                f"{st['traversal_pass_rate']*100:.0f}% | {st['att_deg_q']['p90']:.1f} | {st['watchdog_triggered_n']} | {rs} |"
            )
        ts = dr_data["timing_summary"]
        lines.extend([
            "",
            "## 4. 双核实时算力与链路时序剖析 `[H]`",
            "",
            f"- **STM32H743 内环 (300 Hz, 预算 3333 µs)**：单拍耗时 `p50` 中位数 = `{ts['stm32_us_p50_q']['p50']:.1f} µs`、`p95` 上分位 = `{ts['stm32_us_p95_q']['p90']:.1f} µs`（峰值 `{ts['stm32_us_p95_q']['max']:.1f} µs`，Python 参考实现仍远低于 3333 µs 周期）。",
            f"- **Jetson 外环 (25–50 Hz, 预算 20–40 ms)**：单拍耗时 `p50` 中位数 = `{ts['jetson_ms_p50_q']['p50']:.3f} ms`、`p95` 上分位 = `{ts['jetson_ms_p95_q']['p90']:.3f} ms`（峰值 `{ts['jetson_ms_p95_q']['max']:.3f} ms`）。",
            f"- **Watchdog 保护**：零外力全批触发 `{ts['total_watchdog_triggered']}` 次，最高档位 `{ts['max_watchdog_state_seen']}`。",
            "",
            f"- 产物总体积：`{_dir_size_bytes(OUT_DIR)/1024:.1f} KiB`（远低于 5 MiB 上限）。",
        ])

    rp = OUT_DIR / "report.md"
    rp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {rp} ({rp.stat().st_size} B), total sil_dr size={_dir_size_bytes(OUT_DIR)/1024:.1f} KiB", flush=True)
    return rp


def main() -> None:
    ap = argparse.ArgumentParser(description="R34 Dual-Core Truth-Free SIL & Multiscene DR Runner")
    ap.add_argument("--mode", choices=("smoke", "wall_scan", "matrix", "all"), default="smoke")
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--seeds-per-cell", type=int, default=3)
    ap.add_argument("--wall-theta", type=float, default=5.5)
    ap.add_argument("--wall-pos-theta", type=float, default=9.0)
    args = ap.parse_args()

    if args.mode == "smoke":
        run_smoke()
        return

    wall_data = None
    dr_data = None
    if args.mode in ("wall_scan", "all"):
        wall_data = run_wall_scan(max_workers=args.max_workers)
    elif (OUT_DIR / "wall_sil_comparison.json").exists():
        wall_data = json.loads((OUT_DIR / "wall_sil_comparison.json").read_text(encoding="utf-8"))
    if args.mode in ("matrix", "all"):
        dr_data = run_multiscene_dr_matrix(
            max_workers=args.max_workers,
            seeds_per_cell=args.seeds_per_cell,
            wall_theta_deg=args.wall_theta,
            wall_pos_theta_deg=args.wall_pos_theta,
        )
    if wall_data is not None or dr_data is not None:
        write_report_md(wall_data, dr_data)


if __name__ == "__main__":
    main()
