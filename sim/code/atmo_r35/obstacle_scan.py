"""R35 (Plan E) 14-scene obstacle traversal & harsh DR regression runner.

Runs strictly truth-free 1200 Hz MuJoCo closed-loop SIL simulations:
  - 14 nominal scenes: 8 existing R11 terrains + 6 new R35 composite obstacles
  - harsh regression: mixed, ditch, stairs_40, ramp x seeds (3500, 3501, 3502)
    for direct apples-to-apples comparison with R34 baseline.

Strict isolation & authenticity guarantees:
  - Writes ONLY to deliverables/r35_plan_e/runs/obs_*/ and
    deliverables/r35_plan_e/obstacles/obstacle_matrix.json
  - Full 1200 Hz substep metric accumulation (zero subsampling blind spots)
  - Zero external base forces (max_abs_xfrc_base == 0, max_abs_qfrc_applied == 0)
  - Truth-free avionics (oracle: false)
  - Honest recording of all failures (no omitted scenes)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gc
import gzip
from hashlib import sha256
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from atmo_r11.hw2.physics import SPIN
from atmo_r34.plant import DT_SUB, _euler_from_mat
from atmo_r34.scene import CONFIG_SHA, DIGEST
from atmo_r35.avionics.jetson_node import JetsonOuterLoopNode, TERRAIN_PLANS
from atmo_r35.avionics.link import LinkScheduler, measure_call
from atmo_r35.avionics.sensors import OnboardSensorSuite
from atmo_r35.avionics.stm32_node import Stm32InnerLoopNode
from atmo_r35.dr.config import sample_dr_params
from atmo_r35.multiscene.builder import (
    ALL_GROUND_SCENES,
    EXISTING_GROUND_SCENES,
    MultiScenePlant,
    OBSTACLE_SCENES,
    SCENE_SPECS,
)
from atmo_r35.multiscene.eval import evaluate_terrain_1200hz

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "deliverables/r35_plan_e/runs"
OUT_MATRIX = ROOT / "deliverables/r35_plan_e/obstacles/obstacle_matrix.json"
R34_MATRIX_PATH = ROOT / "deliverables/r34/sil_dr/multiscene_dr_matrix.json"


def run_obstacle_episode(
    *,
    scene: str,
    level: str = "nominal",
    seed: int = 3500,
    jetson_hz: int = 50,
    stm32_hz: int = 300,
    dur_s: float | None = None,
    raw_stride: int = 4,
    save_outputs: bool = True,
    case_id: str | None = None,
    plan_override: dict[str, Any] | None = None,
    enable_terrain_air_fallback: bool = True,
    force_terrain_strategy: str | None = None,
) -> dict[str, Any]:
    """Run one 1200 Hz truth-free obstacle episode with full-rate metric tracking."""
    t_wall0 = time.perf_counter()
    if level == "gust_stress":
        raise ValueError("gust_stress is prohibited in zero-base-force Plan E obstacle benchmarks")

    dr = sample_dr_params(level, seed=seed, scene=scene, jetson_hz=jetson_hz, stm32_hz=stm32_hz)
    spec = SCENE_SPECS[scene]
    if dur_s is None:
        dur_s = float(spec["timeout_s"])
    x_goal = float(spec["x_goal_m"])
    theta_wall = float(spec.get("theta_deg_default") or 8.0)

    if case_id is None:
        case_id = f"{scene}_nominal" if level == "nominal" else f"{scene}_{level}_s{seed}"
    run_dir = RUNS_DIR / f"obs_{case_id}"

    plant = MultiScenePlant(
        scene,
        dr,
        theta_deg=theta_wall,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=0.0,
        alpha_init_deg=(90.0, 90.0),
        init_prop_rad_s=0.0,
        ground_start=True,
    )
    sensors = OnboardSensorSuite(dr)
    sensors.reset(plant.pos0)
    link = LinkScheduler(dr)
    jetson = JetsonOuterLoopNode(
        scene=scene,
        jetson_hz=jetson_hz,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=0.0,
        theta_wall_deg=theta_wall,
        ground_start=True,
        enable_terrain_air_fallback=enable_terrain_air_fallback,
        force_terrain_strategy=force_terrain_strategy,
        plan_override=plan_override,
    )
    init_pkt = jetson.make_init_packet()
    link.reset(init_cmd=init_pkt)
    stm32 = Stm32InnerLoopNode(
        stm32_hz=stm32_hz,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=0.0,
        theta_wall_deg=theta_wall,
    )
    stm32.reset(init_alpha_deg=(90.0, 90.0), init_force_N=None)

    n_sub_max = int(round(dur_s * 1200.0))
    k_stm = link.substeps_per_stm32
    k_jet = link.substeps_per_jetson

    cur_cmd_tilt = [90.0, 90.0, 90.0, 90.0]
    cur_cmd_swing = [0.0, 0.0, 0.0, 0.0]
    cur_cmd_wheel = [0.0, 0.0, 0.0, 0.0]
    cur_cmd_prop = (SPIN * plant.data.ctrl[3::4]).tolist()

    # Full-rate 1200 Hz accumulators
    n_sub = 0
    finite_ok = True
    goal_ok = False
    t_goal_s: float | None = None
    x_start_m = float(plant.data.qpos[0])
    x_end_m = x_start_m
    x_max_m = x_start_m
    z_max_m = float(plant.data.qpos[2])
    max_roll_deg = 0.0
    max_pitch_deg = 0.0
    max_yaw_deg = 0.0
    max_abs_y_m = abs(float(plant.data.qpos[1]))
    peak_motor_A = 0.0
    peak_esc_A = 0.0
    min_flight_V = float(plant.power["flight"]["V"])
    min_ground_V = float(plant.power["ground"]["V"])
    flight_Wh = 0.0
    ground_Wh = 0.0
    nonwheel_substeps = 0
    prev_nw_events = 0
    recent_tx: deque[tuple[float, float]] = deque()

    raw_rows: list[list[Any]] = []
    fault_reason: str | None = None
    last_phase = init_pkt.phase
    last_wd = 0

    try:
        for step in range(n_sub_max):
            plant.apply_command(cur_cmd_tilt, cur_cmd_swing, cur_cmd_wheel, cur_cmd_prop)
            plant.step_substep()
            n_sub += 1

            # --- Full 1200 Hz metric accumulation ---
            d = plant.data
            px = float(d.qpos[0])
            py = float(d.qpos[1])
            pz = float(d.qpos[2])
            vx = float(d.qvel[0])
            vy = float(d.qvel[1])
            vz = float(d.qvel[2])
            R = d.xmat[plant.base].reshape(3, 3)
            roll_r, pitch_r, yaw_r = _euler_from_mat(R)
            r_deg = math.degrees(roll_r)
            p_deg = math.degrees(pitch_r)
            y_deg = math.degrees(yaw_r)
            mA = float(np.max(plant.motor_A))
            eA = float(np.max(plant.esc_A))
            fV = float(plant.power["flight"]["V"])
            gV = float(plant.power["ground"]["V"])
            t_now = plant.t_s
            f_sum = float(np.sum(plant.force))

            if not (
                math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
                and math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)
                and math.isfinite(r_deg) and math.isfinite(p_deg) and math.isfinite(y_deg)
                and math.isfinite(mA) and math.isfinite(eA)
                and math.isfinite(fV) and math.isfinite(gV) and math.isfinite(f_sum)
            ):
                finite_ok = False
                fault_reason = "numerical_nonfinite"
                break

            x_end_m = px
            if px > x_max_m:
                x_max_m = px
            if pz > z_max_m:
                z_max_m = pz
            if abs(py) > max_abs_y_m:
                max_abs_y_m = abs(py)
            if abs(r_deg) > max_roll_deg:
                max_roll_deg = abs(r_deg)
            if abs(p_deg) > max_pitch_deg:
                max_pitch_deg = abs(p_deg)
            if abs(y_deg) > max_yaw_deg:
                max_yaw_deg = abs(y_deg)
            if mA > peak_motor_A:
                peak_motor_A = mA
            if eA > peak_esc_A:
                peak_esc_A = eA
            if fV < min_flight_V:
                min_flight_V = fV
            if gV < min_ground_V:
                min_ground_V = gV
            flight_Wh = float(plant.power["flight"]["Wh"])
            ground_Wh = float(plant.power["ground"]["Wh"])

            nw_this_step = 1 if plant.nonwheel_events > prev_nw_events else 0
            if nw_this_step:
                nonwheel_substeps += 1
            prev_nw_events = plant.nonwheel_events

            if not goal_ok and px >= x_goal:
                goal_ok = True
                t_goal_s = t_now

            # Keep 3 s window for stall check
            recent_tx.append((t_now, px))
            while recent_tx and t_now - recent_tx[0][0] > 3.05:
                recent_tx.popleft()

            # Save compact raw row (default stride=4 -> 300 Hz)
            if save_outputs and (step % max(1, raw_stride) == 0):
                from atmo_r11.hw2.physics import SIDE
                alpha_avg = float(np.mean(-SIDE * np.rad2deg(d.qpos[plant.q[0]])))
                raw_rows.append(
                    [
                        f"{t_now:.5f}",
                        last_phase,
                        int(last_wd),
                        f"{px:.4f}",
                        f"{py:.4f}",
                        f"{pz:.4f}",
                        f"{vx:.4f}",
                        f"{vy:.4f}",
                        f"{vz:.4f}",
                        f"{r_deg:.2f}",
                        f"{p_deg:.2f}",
                        f"{y_deg:.2f}",
                        f"{alpha_avg:.2f}",
                        f"{fV:.3f}",
                        f"{gV:.3f}",
                        f"{mA:.2f}",
                        f"{eA:.2f}",
                        f"{f_sum:.2f}",
                        nw_this_step,
                    ]
                )

            # --- STM32 inner loop ---
            if (step + 1) % k_stm == 0:
                s_in = plant.sensor_inputs()
                frame = sensors.sample(**s_in)
                j_pkt, wd, age_s = link.poll_stm32(frame.t_s)
                last_wd = int(wd)
                if j_pkt is not None:
                    last_phase = j_pkt.phase
                (act, telem), dt_ns = measure_call(stm32.step, frame, j_pkt, wd, age_s)
                link.record_stm32_ns(dt_ns)
                link.send_s2j(telem)

                cur_cmd_tilt = act.tilt_deg
                cur_cmd_swing = act.swing_deg
                cur_cmd_wheel = act.wheel_rad_s
                cur_cmd_prop = act.prop_rad_s

                # Clean early stop once clearly past goal and settled on ground/wall
                if (
                    goal_ok
                    and px >= x_goal + 0.20
                    and abs(p_deg) < 15.0
                    and abs(r_deg) < 15.0
                    and jetson._air_state in ("GROUND", "SLOPE", "STEP_HOP", "ASYM_MORPH", "DONE", "WALL_CLIMB")
                ):
                    break

            # --- Jetson outer loop ---
            if (step + 1) % k_jet == 0:
                s_pkt, _ = link.poll_jetson(plant.t_s)
                j_out, dt_ns = measure_call(jetson.step, plant.t_s, s_pkt)
                link.record_jetson_ns(dt_ns)
                link.send_j2s(j_out)

    except FloatingPointError as exc:
        fault_reason = f"floating_point_error:{exc}"

    stalled = False
    if not goal_ok and len(recent_tx) >= 2 and (recent_tx[-1][0] - recent_tx[0][0]) >= 2.8:
        if (recent_tx[-1][1] - recent_tx[0][1]) < 0.05:
            stalled = True

    full_stats = dict(
        n_substeps=n_sub,
        finite_ok=finite_ok,
        goal_ok=goal_ok,
        t_goal_s=t_goal_s,
        t_end_s=float(plant.t_s),
        x_start_m=x_start_m,
        x_end_m=x_end_m,
        x_max_m=x_max_m,
        z_max_m=z_max_m,
        max_roll_deg=max_roll_deg,
        max_pitch_deg=max_pitch_deg,
        max_yaw_deg=max_yaw_deg,
        max_abs_y_m=max_abs_y_m,
        nonwheel_substeps=nonwheel_substeps,
        stalled=stalled,
        peak_motor_A=peak_motor_A,
        peak_esc_A=peak_esc_A,
        min_flight_V=min_flight_V,
        min_ground_V=min_ground_V,
        flight_Wh=flight_Wh,
        ground_Wh=ground_Wh,
    )
    meta = dict(
        scene=scene,
        level=level,
        seed=int(seed),
        derived_seed=dr.derived_seed,
        bus_collapse=bool(plant.bus_collapse),
        esc_overcurrent=bool(plant.esc_overcurrent),
        motor_overcurrent=bool(plant.motor_overcurrent),
        nonwheel_events=int(plant.nonwheel_events),
        ground_events=int(plant.ground_events),
        first_nonwheel=plant.first_nonwheel,
    )
    ev = evaluate_terrain_1200hz(scene, full_stats, meta)
    if fault_reason is not None:
        ev["strict_pass"] = False
        ev["traversal_pass"] = False
        ev["fail_reason"] = fault_reason

    gravity_vec = [float(x) for x in plant.model.opt.gravity]
    lk = link.stats.summary()
    wall_time_s = round(time.perf_counter() - t_wall0, 3)

    summary = dict(
        case_id=case_id,
        scene=scene,
        scene_group=("new_obstacle" if scene in OBSTACLE_SCENES else "existing_r11"),
        level=level,
        seed=int(seed),
        derived_seed=int(dr.derived_seed),
        oracle=False,
        strategy=str(force_terrain_strategy or (plan_override or {}).get("strategy") or TERRAIN_PLANS[scene]["strategy"]),
        # --- Audit B1-B3 redline fields ---
        dt_sub=float(plant.model.opt.timestep),
        physics_hz=int(round(1.0 / float(plant.model.opt.timestep))),
        nq=int(plant.model.nq),
        nu=int(plant.model.nu),
        n_substeps=int(n_sub),
        max_abs_xfrc_base=float(plant.max_abs_xfrc_base),
        max_abs_qfrc_applied=float(plant.max_abs_qfrc_applied),
        gravity_vec=gravity_vec,
        gravity_proxy=False,
        mass_scale=float(dr.mass_scale),
        thrust_scale=float(dr.thrust_scale),
        friction_scale=float(dr.mu_scale),
        flight_soc_init=float(dr.flight_soc),
        ground_soc_init=float(dr.ground_soc),
        flight_r_ohm=float(dr.flight_r_ohm),
        jetson_hz=int(jetson_hz),
        stm32_hz=int(stm32_hz),
        xml_sha256=plant.xml_sha256,
        r9_zip_sha256=DIGEST,
        hw2_json_sha256=CONFIG_SHA,
        # --- Audit D1 required obstacle core metrics ---
        x_goal_m=ev["x_goal_m"],
        goal_ok=ev["goal_ok"],
        max_roll_deg=round(ev["max_roll_deg"], 3),
        max_pitch_deg=round(ev["max_pitch_deg"], 3),
        no_flip=ev["no_flip"],
        nonwheel_events=ev["nonwheel_events"],
        t_goal_s=(None if ev["t_goal_s"] is None else round(ev["t_goal_s"], 4)),
        peak_motor_A=round(ev["peak_motor_A"], 3),
        peak_esc_A=round(ev["peak_esc_A"], 3),
        min_flight_V=round(ev["min_flight_V"], 3),
        min_ground_V=round(ev["min_ground_V"], 3),
        # --- Detailed diagnostics ---
        x_start_m=round(ev["x_start_m"], 4),
        x_end_m=round(ev["x_end_m"], 4),
        x_max_m=round(ev["x_max_m"], 4),
        z_max_m=round(ev["z_max_m"], 4),
        dx_m=round(ev["dx_m"], 4),
        t_end_s=round(ev["t_end_s"], 4),
        timeout_s=float(dur_s),
        max_yaw_deg=round(ev["max_yaw_deg"], 3),
        max_att_deg=round(ev["max_att_deg"], 3),
        max_abs_y_m=round(ev["max_abs_y_m"], 4),
        in_corridor=ev["in_corridor"],
        nonwheel_ok=ev["nonwheel_ok"],
        nonwheel_substeps=ev["nonwheel_substeps"],
        nonwheel_contact_ratio=round(ev["nonwheel_contact_ratio"], 6),
        first_nonwheel=ev["first_nonwheel"],
        stalled=ev["stalled"],
        bus_collapse=ev["bus_collapse"],
        esc_overcurrent=ev["esc_overcurrent"],
        motor_overcurrent=ev["motor_overcurrent"],
        elec_ok=ev["elec_ok"],
        strict_pass=ev["strict_pass"],
        traversal_pass=ev["traversal_pass"],
        fail_reason=ev["fail_reason"],
        flight_Wh=round(ev["flight_Wh"], 4),
        ground_Wh=round(ev["ground_Wh"], 4),
        mode_history=jetson.mode_history,
        watchdog_triggered=bool(lk["watchdog_triggered"]),
        max_watchdog_state=int(lk["max_watchdog_state"]),
        j2s_drop_rate=round(float(lk["j2s_drop_rate"]), 4),
        dropped_wheel_pulses=int(sensors._dropped_pulses),
        observed_only=dict(
            esc_gt_65A_warning=bool(ev["peak_esc_A"] > 65.0),
            motor_gt_65A_warning=bool(ev["peak_motor_A"] > 65.0),
            wall_time_s=wall_time_s,
            raw_stride=int(raw_stride),
            raw_hz=(1200.0 / max(1, raw_stride)),
            raw_rows=len(raw_rows),
        ),
    )

    if save_outputs:
        run_dir.mkdir(parents=True, exist_ok=True)
        raw_path = run_dir / "raw.csv.gz"
        with gzip.open(raw_path, "wt", encoding="utf-8", newline="") as gz:
            wr = csv.writer(gz)
            wr.writerow(
                [
                    "t_s", "phase", "wd", "x", "y", "z", "vx", "vy", "vz",
                    "roll_deg", "pitch_deg", "yaw_deg", "alpha_avg_deg",
                    "flight_V", "ground_V", "max_motor_A", "max_esc_A",
                    "thrust_sum_N", "nw_con",
                ]
            )
            wr.writerows(raw_rows)
        summary["raw_gz_path"] = str(raw_path.relative_to(ROOT))
        summary["raw_gz_bytes"] = int(raw_path.stat().st_size)
        sum_path = run_dir / "summary.json"
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["summary_path"] = str(sum_path.relative_to(ROOT))

    # Release memory promptly
    del plant, sensors, link, jetson, stm32, raw_rows
    gc.collect()
    return summary


def _worker(kwargs: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["MUJOCO_GL"] = "egl"
    return run_obstacle_episode(**kwargs)


def _load_r34_baseline() -> dict[str, Any]:
    if not R34_MATRIX_PATH.exists():
        return {"nominal": {}, "harsh": {}}
    d = json.loads(R34_MATRIX_PATH.read_text(encoding="utf-8"))
    nom: dict[str, Any] = {}
    harsh: dict[str, list[dict[str, Any]]] = {}
    for r in d.get("episodes_zero_force", []):
        sc = r["scene"]
        if sc.startswith("wall"):
            continue
        if r["level"] == "nominal":
            nom[sc] = r
        elif r["level"] == "harsh":
            harsh.setdefault(sc, []).append(r)
    return {"nominal": nom, "harsh": harsh}


def _mem_avail_gib() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def _parallel_run(jobs: list[dict[str, Any]], max_workers: int = 4, label: str = "scan") -> list[dict[str, Any]]:
    if not jobs:
        return []
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = [{}] * len(jobs)
    done = 0
    ctx = mp.get_context("spawn")
    idx = 0
    while idx < len(jobs):
        mem_gib = _mem_avail_gib()
        # Each MuJoCo R9 compile peaks at ~2.9 GiB RSS; keep conservative cap to avoid sibling OOM
        if mem_gib >= 20.0:
            w = min(max_workers, 2)
        else:
            w = 1
        end = min(len(jobs), idx + w)
        print(f"[{label}] wave {idx+1}..{end}/{len(jobs)} with w={w} (MemAvail={mem_gib:.2f} GiB)...", flush=True)
        if w <= 1:
            for i in range(idx, end):
                r = _worker(jobs[i])
                results[i] = r
                done += 1
                print(
                    f"  [{done}/{len(jobs)}] {r['case_id']:30s} pass={r['strict_pass']!s:5s} trav={r['traversal_pass']!s:5s} "
                    f"reason={r['fail_reason']:18s} x={r['x_end_m']:6.3f}/{r['x_goal_m']:.1f} t={str(r['t_goal_s']):6s} "
                    f"r={r['max_roll_deg']:5.2f} p={r['max_pitch_deg']:5.2f} y={r['max_abs_y_m']:5.3f} yaw={r['max_yaw_deg']:5.2f} "
                    f"nw={r['nonwheel_events']:4d} esc={r['peak_esc_A']:5.2f} V={r['min_flight_V']:5.2f} ({r['observed_only']['wall_time_s']:.1f}s)",
                    flush=True,
                )
        else:
            # Fresh pool per wave guarantees OS reclaims full ~2.9 GiB RSS per MuJoCo worker
            with ProcessPoolExecutor(max_workers=w, mp_context=ctx) as ex:
                fut_map = {ex.submit(_worker, jobs[i]): i for i in range(idx, end)}
                for fut in as_completed(fut_map):
                    i = fut_map[fut]
                    r = fut.result()
                    results[i] = r
                    done += 1
                    print(
                        f"  [{done}/{len(jobs)}] {r['case_id']:30s} pass={r['strict_pass']!s:5s} trav={r['traversal_pass']!s:5s} "
                        f"reason={r['fail_reason']:18s} x={r['x_end_m']:6.3f}/{r['x_goal_m']:.1f} t={str(r['t_goal_s']):6s} "
                        f"r={r['max_roll_deg']:5.2f} p={r['max_pitch_deg']:5.2f} y={r['max_abs_y_m']:5.3f} yaw={r['max_yaw_deg']:5.2f} "
                        f"nw={r['nonwheel_events']:4d} esc={r['peak_esc_A']:5.2f} V={r['min_flight_V']:5.2f} ({r['observed_only']['wall_time_s']:.1f}s)",
                        flush=True,
                    )
        idx = end
    print(f"[{label}] finished {len(jobs)} episodes in {time.perf_counter() - t0:.1f}s", flush=True)
    return results


def build_matrix_json(
    nominal_results: list[dict[str, Any]],
    harsh_results: list[dict[str, Any]],
) -> dict[str, Any]:
    r34 = _load_r34_baseline()

    # R34 vs R35 nominal comparison
    nom_cmp: list[dict[str, Any]] = []
    for r in nominal_results:
        sc = r["scene"]
        b = r34["nominal"].get(sc)
        entry = dict(
            scene=sc,
            group=r["scene_group"],
            case_id=r["case_id"],
            strategy=r["strategy"],
            r35_strict_pass=r["strict_pass"],
            r35_traversal_pass=r["traversal_pass"],
            r35_fail_reason=r["fail_reason"],
            x_end_m=r["x_end_m"],
            x_goal_m=r["x_goal_m"],
            t_goal_s=r["t_goal_s"],
            max_roll_deg=r["max_roll_deg"],
            max_pitch_deg=r["max_pitch_deg"],
            max_yaw_deg=r["max_yaw_deg"],
            max_abs_y_m=r["max_abs_y_m"],
            nonwheel_events=r["nonwheel_events"],
            peak_motor_A=r["peak_motor_A"],
            peak_esc_A=r["peak_esc_A"],
            min_flight_V=r["min_flight_V"],
            min_ground_V=r["min_ground_V"],
            flight_Wh=r["flight_Wh"],
            ground_Wh=r["ground_Wh"],
            mode_history=r["mode_history"],
            summary_path=r.get("summary_path"),
            raw_gz_path=r.get("raw_gz_path"),
            r34_baseline=(
                None
                if b is None
                else dict(
                    strict_pass=b["strict_pass"],
                    traversal_pass=b["traversal_pass"],
                    fail_reason=b["fail_reason"],
                    t_goal_s=b["t_goal_s"],
                    max_att_deg=b["max_att_deg"],
                    max_abs_y_m=b["max_abs_y_m"],
                    nonwheel_events=b["nonwheel_events"],
                    peak_esc_A=b["peak_esc_A"],
                )
            ),
        )
        nom_cmp.append(entry)

    # R34 vs R35 harsh regression comparison
    harsh_cmp: list[dict[str, Any]] = []
    for r in harsh_results:
        sc = r["scene"]
        sd = r["seed"]
        b_list = r34["harsh"].get(sc, [])
        b = next((x for x in b_list if int(x["seed"]) == int(sd)), None)
        harsh_cmp.append(
            dict(
                scene=sc,
                seed=sd,
                case_id=r["case_id"],
                r35_strict_pass=r["strict_pass"],
                r35_traversal_pass=r["traversal_pass"],
                r35_fail_reason=r["fail_reason"],
                x_end_m=r["x_end_m"],
                x_goal_m=r["x_goal_m"],
                t_goal_s=r["t_goal_s"],
                max_roll_deg=r["max_roll_deg"],
                max_pitch_deg=r["max_pitch_deg"],
                max_yaw_deg=r["max_yaw_deg"],
                max_abs_y_m=r["max_abs_y_m"],
                nonwheel_events=r["nonwheel_events"],
                stalled=r["stalled"],
                no_flip=r["no_flip"],
                peak_esc_A=r["peak_esc_A"],
                min_flight_V=r["min_flight_V"],
                watchdog_triggered=r["watchdog_triggered"],
                max_watchdog_state=r["max_watchdog_state"],
                mode_history=r["mode_history"],
                summary_path=r.get("summary_path"),
                r34_baseline=(
                    None
                    if b is None
                    else dict(
                        strict_pass=b["strict_pass"],
                        traversal_pass=b["traversal_pass"],
                        fail_reason=b["fail_reason"],
                        x_end_or_ds_m=b["x_end_or_ds_m"],
                        t_goal_s=b["t_goal_s"],
                        max_att_deg=b["max_att_deg"],
                        max_abs_y_m=b["max_abs_y_m"],
                        nonwheel_events=b["nonwheel_events"],
                        peak_esc_A=b["peak_esc_A"],
                        max_watchdog_state=b["max_watchdog_state"],
                    )
                ),
            )
        )

    failures = [
        dict(
            case_id=r["case_id"],
            scene=r["scene"],
            level=r["level"],
            seed=r["seed"],
            fail_reason=r["fail_reason"],
            goal_ok=r["goal_ok"],
            no_flip=r["no_flip"],
            in_corridor=r["in_corridor"],
            nonwheel_events=r["nonwheel_events"],
            first_nonwheel=r["first_nonwheel"],
            stalled=r["stalled"],
            x_end_m=r["x_end_m"],
            x_goal_m=r["x_goal_m"],
            max_abs_y_m=r["max_abs_y_m"],
            max_yaw_deg=r["max_yaw_deg"],
            max_roll_deg=r["max_roll_deg"],
            max_pitch_deg=r["max_pitch_deg"],
            mode_history=r["mode_history"],
        )
        for r in (nominal_results + harsh_results)
        if not r["strict_pass"]
    ]

    nom_strict = sum(1 for r in nominal_results if r["strict_pass"])
    nom_trav = sum(1 for r in nominal_results if r["traversal_pass"])
    nom_exist = [r for r in nominal_results if r["scene"] in EXISTING_GROUND_SCENES]
    nom_new = [r for r in nominal_results if r["scene"] in OBSTACLE_SCENES]

    harsh_strict = sum(1 for r in harsh_results if r["strict_pass"])
    harsh_trav = sum(1 for r in harsh_results if r["traversal_pass"])
    harsh_stalled = sum(1 for r in harsh_results if r["stalled"])
    harsh_flips = sum(1 for r in harsh_results if not r["no_flip"])

    r34_harsh_strict = sum(1 for h in harsh_cmp if h["r34_baseline"] and h["r34_baseline"]["strict_pass"])
    r34_harsh_stalled = sum(1 for h in harsh_cmp if h["r34_baseline"] and h["r34_baseline"]["fail_reason"] == "stalled")
    r34_harsh_flips = sum(1 for h in harsh_cmp if h["r34_baseline"] and h["r34_baseline"]["fail_reason"] == "flip_over")

    # Verify authenticity redlines across every produced episode
    all_eps = nominal_results + harsh_results
    redlines = dict(
        all_dt_1200hz=all(abs(r["dt_sub"] - 1.0 / 1200.0) < 1e-12 and r["physics_hz"] == 1200 for r in all_eps),
        all_nq27_nu16=all(r["nq"] == 27 and r["nu"] == 16 for r in all_eps),
        all_zero_base_force=all(r["max_abs_xfrc_base"] == 0.0 and r["max_abs_qfrc_applied"] == 0.0 for r in all_eps),
        all_real_gravity=all((not r["gravity_proxy"]) and max(abs(a - b) for a, b in zip(r["gravity_vec"], [0.0, 0.0, -9.81])) < 1e-9 for r in all_eps),
        all_nominal_unit_scales=all(
            r["mass_scale"] == 1.0 and r["thrust_scale"] == 1.0 and r["friction_scale"] == 1.0
            for r in nominal_results
        ),
        all_truth_free=all(r["oracle"] is False for r in all_eps),
        r9_zip_sha256=DIGEST,
        hw2_json_sha256=CONFIG_SHA,
    )

    return dict(
        schema_version="r35-obstacle-matrix-v1",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        oracle=False,
        physics_hz=1200,
        dt_sub=DT_SUB,
        redline_checks=redlines,
        summary=dict(
            nominal_total=len(nominal_results),
            nominal_strict_pass=nom_strict,
            nominal_traversal_pass=nom_trav,
            nominal_strict_rate=round(nom_strict / max(1, len(nominal_results)), 4),
            nominal_traversal_rate=round(nom_trav / max(1, len(nominal_results)), 4),
            existing_8_strict_pass=sum(1 for r in nom_exist if r["strict_pass"]),
            existing_8_traversal_pass=sum(1 for r in nom_exist if r["traversal_pass"]),
            new_6_strict_pass=sum(1 for r in nom_new if r["strict_pass"]),
            new_6_traversal_pass=sum(1 for r in nom_new if r["traversal_pass"]),
            harsh_total=len(harsh_results),
            harsh_strict_pass=harsh_strict,
            harsh_traversal_pass=harsh_trav,
            harsh_stalled=harsh_stalled,
            harsh_flips=harsh_flips,
            r34_nominal_8_strict_pass=sum(1 for r in r34["nominal"].values() if r["strict_pass"]),
            r34_harsh_matched_total=sum(1 for h in harsh_cmp if h["r34_baseline"] is not None),
            r34_harsh_matched_strict_pass=r34_harsh_strict,
            r34_harsh_matched_stalled=r34_harsh_stalled,
            r34_harsh_matched_flips=r34_harsh_flips,
        ),
        nominal_14=nom_cmp,
        harsh_regression=harsh_cmp,
        failures_analysis=failures,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only-nominal", action="store_true")
    parser.add_argument("--only-harsh", action="store_true")
    parser.add_argument("--scenes", type=str, default="", help="Comma-separated subset for quick iteration")
    parser.add_argument("--harsh-seeds", type=str, default="3500,3501,3502")
    parser.add_argument("--harsh-scenes", type=str, default="mixed,ditch,stairs_40,ramp")
    parser.add_argument("--raw-stride", type=int, default=4)
    parser.add_argument("--no-write-matrix", action="store_true")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["MUJOCO_GL"] = "egl"

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()] if args.scenes else list(ALL_GROUND_SCENES)
    harsh_scenes = [s.strip() for s in args.harsh_scenes.split(",") if s.strip()]
    harsh_seeds = [int(x.strip()) for x in args.harsh_seeds.split(",") if x.strip()]

    nominal_results: list[dict[str, Any]] = []
    harsh_results: list[dict[str, Any]] = []

    if not args.only_harsh:
        nom_jobs = [
            dict(
                scene=sc,
                level="nominal",
                seed=3500,
                raw_stride=args.raw_stride,
                save_outputs=True,
                case_id=f"{sc}_nominal",
            )
            for sc in scenes
        ]
        nominal_results = _parallel_run(nom_jobs, max_workers=args.workers, label="r35_nominal_14")

    if not args.only_nominal:
        harsh_jobs = [
            dict(
                scene=sc,
                level="harsh",
                seed=sd,
                raw_stride=args.raw_stride,
                save_outputs=True,
                case_id=f"{sc}_harsh_s{sd}",
            )
            for sc in harsh_scenes
            for sd in harsh_seeds
        ]
        harsh_results = _parallel_run(harsh_jobs, max_workers=args.workers, label="r35_harsh_reg")

    if not args.no_write_matrix:
        matrix = build_matrix_json(nominal_results, harsh_results)
        OUT_MATRIX.parent.mkdir(parents=True, exist_ok=True)
        OUT_MATRIX.write_text(json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved matrix: {OUT_MATRIX} ({OUT_MATRIX.stat().st_size} B)")
        print("Summary:", json.dumps(matrix["summary"], ensure_ascii=False))
        print("Redlines:", json.dumps(matrix["redline_checks"], ensure_ascii=False))


if __name__ == "__main__":
    main()
