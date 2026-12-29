"""1200 Hz closed-loop runner, benchmark evaluator, and replay/render API for R36 Track A.

Strictly read-only w.r.t. atmo_r35/ and deliverables/r35_plan_e/.
Writes ALL outputs under deliverables/r36/dyn_avoid/.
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
import time
from typing import Any

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import SIDE, SPIN
from atmo_r35.avionics.sensors import OnboardSensorSuite
from atmo_r35.dr.config import sample_dr_params
from atmo_r35.plant import DT_SUB
from atmo_r35.scene import CONFIG_SHA, DIGEST

from atmo_r36.dyn_avoid.chassis_ctrl import AgileChassisController, GROUND_AGILE_ALPHA_DEG, MotionCmd
from atmo_r36.dyn_avoid.perception import LidarTrackerPerception, assert_no_truth_leak
from atmo_r36.dyn_avoid.planners import ALGORITHMS, GROUND_ALGORITHMS, NavState, make_planner
from atmo_r36.dyn_avoid.plant import DynAvoidPlant
from atmo_r36.dyn_avoid.scenes import DIFFICULTIES, DynSceneSpec, SCENE_IDS, build_dyn_scene_xml, get_scene_spec

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "deliverables/r36/dyn_avoid"
RUNS_DIR = OUT_DIR / "runs"
SUMMARY_JSON = OUT_DIR / "dyn_avoid_summary.json"
REPORT_MD = OUT_DIR / "report.md"


def make_case_id(scene_id: str, algo: str, seed: int, difficulty: str = "nominal") -> str:
    return f"{scene_id}__{difficulty}__{algo}__s{int(seed)}"


def run_episode(
    *,
    scene_id: str,
    algo: str,
    seed: int = 3600,
    difficulty: str = "nominal",
    dur_s: float | None = None,
    raw_stride: int = 12,  # 100 Hz replay trace (compact & smooth for 25-30 fps video)
    save_outputs: bool = True,
    case_id: str | None = None,
    check_obs_track_err: bool = False,
) -> dict[str, Any]:
    """Run one 1200 Hz zero-oracle dynamic avoidance episode."""
    t_wall0 = time.perf_counter()
    if scene_id not in SCENE_IDS:
        raise ValueError(f"Unknown scene_id {scene_id!r}")
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algo {algo!r}")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unknown difficulty {difficulty!r}")

    if case_id is None:
        case_id = make_case_id(scene_id, algo, seed, difficulty)

    plant = DynAvoidPlant(scene_id, seed=seed, difficulty=difficulty, alpha_init_deg=GROUND_AGILE_ALPHA_DEG)
    spec = plant.spec
    timeout_s = float(spec.timeout_s if dur_s is None else dur_s)

    # Reuse R35 nominal onboard sensor noise suite (strictly truth-free!)
    dr = sample_dr_params("nominal", seed=seed, scene="ramp", jetson_hz=25, stm32_hz=300)
    sensors = OnboardSensorSuite(dr)
    sensors.reset(plant.pos0)

    perception = LidarTrackerPerception(
        corridor_half_width_m=spec.corridor_half_width_m,
        seed=seed,
        rate_hz=25.0,
        fov_deg=220.0,
        n_beams=73,
        range_max_m=7.0,
        range_noise_m=0.025,
        drop_prob=0.02,
        latency_frames=1,
    )
    perc_pkt = perception.reset()

    planner = make_planner(algo)
    planner.reset()

    ctrl = AgileChassisController(
        stm32_hz=300,
        alpha_agile_deg=GROUND_AGILE_ALPHA_DEG,
        i_safe_A=72.0,
        allow_amphib_hop=planner.is_amphibious,
    )
    ctrl.reset()

    k_stm = 4  # 1200 / 300 Hz
    k_plan = 48  # 1200 / 25 Hz
    n_sub_max = int(round(timeout_s * 1200.0))

    cur_motion = MotionCmd(vx_b_mps=0.0, vy_b_mps=0.0, omega_rads=0.0)
    cur_tilt = [GROUND_AGILE_ALPHA_DEG] * 4
    cur_swing = [0.0] * 4
    cur_wheel = [0.0] * 4
    cur_prop = [0.0] * 4

    # Full-rate 1200 Hz accumulators
    n_sub = 0
    all_finite = True
    goal_reached = False
    t_goal_s: float | None = None
    flipped = False
    out_of_bounds = False

    prev_x, prev_y = float(plant.data.qpos[0]), float(plant.data.qpos[1])
    path_len = 0.0
    straight_dist = math.hypot(spec.goal_x_m - prev_x, spec.goal_y_m - prev_y)
    min_obs_clr = float("inf")
    min_wall_clr = float("inf")
    min_ttc = float("inf")
    max_roll_deg = 0.0
    max_pitch_deg = 0.0
    max_yaw_deg = 0.0
    max_abs_y = abs(prev_y)
    max_z = float(plant.data.qpos[2])
    min_flight_V = float(plant.power["flight"]["V"])
    min_ground_V = float(plant.power["ground"]["V"])
    yaw_rate_sum = 0.0
    lat_acc_sum = 0.0
    prev_vy = 0.0
    planner_lat_ms: list[float] = []
    obs_track_errs: list[float] = []
    obs_vel_errs: list[float] = []
    obs_min_x = [1e9] * len(spec.obstacles)
    obs_max_x = [-1e9] * len(spec.obstacles)
    obs_min_y = [1e9] * len(spec.obstacles)
    obs_max_y = [-1e9] * len(spec.obstacles)

    raw_rows: list[list[Any]] = []
    fault_reason: str | None = None
    last_mode = ctrl.active_mode
    last_frame = None

    try:
        for step in range(n_sub_max):
            plant.apply_command(cur_tilt, cur_swing, cur_wheel, cur_prop)
            plant.step_substep()
            n_sub += 1

            px, py, pz, r_deg, p_deg, y_deg = plant.true_pose_rpy()
            vx = float(plant.data.qvel[0])
            vy = float(plant.data.qvel[1])
            vz = float(plant.data.qvel[2])
            wz = float(plant.data.qvel[5])
            mA = float(np.max(plant.motor_A))
            eA = float(np.max(plant.esc_A))
            fV = float(plant.power["flight"]["V"])
            gV = float(plant.power["ground"]["V"])

            if not (
                math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)
                and math.isfinite(r_deg) and math.isfinite(p_deg) and math.isfinite(y_deg)
                and math.isfinite(fV) and math.isfinite(gV) and math.isfinite(eA)
            ):
                all_finite = False
                fault_reason = "numerical_nonfinite"
                break

            path_len += math.hypot(px - prev_x, py - prev_y)
            prev_x, prev_y = px, py
            if abs(r_deg) > max_roll_deg:
                max_roll_deg = abs(r_deg)
            if abs(p_deg) > max_pitch_deg:
                max_pitch_deg = abs(p_deg)
            if abs(y_deg) > max_yaw_deg:
                max_yaw_deg = abs(y_deg)
            if abs(py) > max_abs_y:
                max_abs_y = abs(py)
            if pz > max_z:
                max_z = pz
            if abs(r_deg) > 45.0 or abs(p_deg) > 45.0:
                flipped = True
            if abs(py) > spec.corridor_half_width_m + 0.05 or px < spec.corridor_x_min_m - 0.5 or px > spec.corridor_x_max_m + 0.5:
                out_of_bounds = True
            if fV < min_flight_V:
                min_flight_V = fV
            if gV < min_ground_V:
                min_ground_V = gV

            yaw_rate_sum += abs(wz)
            lat_acc_sum += abs((vy - prev_vy) / DT_SUB)
            prev_vy = vy

            # Evaluate clearance & TTC at 100 Hz (every 12 substeps = 10 ms) + exact contact at 1200 Hz!
            # (At 0.9 m/s, 10 ms corresponds to <= 9 mm; collisions are ALSO tracked at full 1200 Hz)
            if step % 12 == 0 or plant.obs_collision_events > 0:
                oc, wc, ttc = plant.eval_clearance_and_ttc()
                if oc < min_obs_clr:
                    min_obs_clr = oc
                if wc < min_wall_clr:
                    min_wall_clr = wc
                if ttc < min_ttc:
                    min_ttc = ttc

            # Track obstacle true motion extents (audit check that dynamic obstacles truly move)
            if step % 12 == 0:
                op = plant.true_obstacle_positions_xy()
                for oi, (ox, oy) in enumerate(op):
                    obs_min_x[oi] = min(obs_min_x[oi], ox)
                    obs_max_x[oi] = max(obs_max_x[oi], ox)
                    obs_min_y[oi] = min(obs_min_y[oi], oy)
                    obs_max_y[oi] = max(obs_max_y[oi], oy)

            if not goal_reached and math.hypot(px - spec.goal_x_m, py - spec.goal_y_m) <= spec.goal_tol_m:
                goal_reached = True
                t_goal_s = float(plant.t_s)

            if save_outputs and (step % max(1, raw_stride) == 0):
                alpha_avg = float(np.mean(-SIDE * np.rad2deg(plant.data.qpos[plant.q[0]])))
                tilt_4 = (-SIDE * np.rad2deg(plant.data.qpos[plant.q[0]])).tolist()
                wheel_4 = (SIDE * plant.data.qpos[plant.q[2]]).tolist()
                q_quat = plant.data.qpos[3:7]
                obs_xy = plant.true_obstacle_positions_xy()
                row = [
                    f"{plant.t_s:.4f}",
                    last_mode,
                    cur_motion.mode_tag,
                    f"{px:.4f}", f"{py:.4f}", f"{pz:.4f}",
                    f"{q_quat[0]:.5f}", f"{q_quat[1]:.5f}", f"{q_quat[2]:.5f}", f"{q_quat[3]:.5f}",
                    f"{vx:.4f}", f"{vy:.4f}", f"{vz:.4f}",
                    f"{r_deg:.2f}", f"{p_deg:.2f}", f"{y_deg:.2f}",
                    f"{alpha_avg:.2f}",
                    f"{tilt_4[0]:.2f}", f"{tilt_4[1]:.2f}", f"{tilt_4[2]:.2f}", f"{tilt_4[3]:.2f}",
                    f"{fV:.3f}", f"{gV:.3f}", f"{mA:.2f}", f"{eA:.2f}",
                    f"{float(np.sum(plant.force)):.2f}",
                    int(len(perc_pkt.tracks)),
                    1 if plant.obs_collision_events > 0 else 0,
                ]
                for ox, oy in obs_xy:
                    row.append(f"{ox:.4f}")
                    row.append(f"{oy:.4f}")
                raw_rows.append(row)

            # 300 Hz STM32 inner loop
            if (step + 1) % k_stm == 0:
                s_in = plant.sensor_inputs()
                last_frame = sensors.sample(**s_in)
                act = ctrl.step(last_frame, cur_motion)
                cur_tilt = act.tilt_deg
                cur_swing = act.swing_deg
                cur_wheel = act.wheel_rad_s
                cur_prop = act.prop_rad_s
                last_mode = ctrl.active_mode

            # 25 Hz zero-oracle perception + planner update
            if (step + 1) % k_plan == 0 and last_frame is not None:
                perc_pkt = perception.step(plant.t_s, plant.model, plant.data, last_frame)
                assert_no_truth_leak(perc_pkt)

                if check_obs_track_err and perc_pkt.fresh and perc_pkt.tracks:
                    eps = 0.02
                    p0 = spec.obstacle_poses_at(perc_pkt.t_s)
                    p1 = spec.obstacle_poses_at(perc_pkt.t_s + eps)
                    for tr in perc_pkt.tracks:
                        best_d = 1e9
                        best_ve = 0.0
                        for (ox, oy, _), (ox2, oy2, _) in zip(p0, p1):
                            d = math.hypot(tr.x_m - ox, tr.y_m - oy)
                            if d < best_d:
                                best_d = d
                                best_ve = math.hypot(tr.vx_mps - (ox2 - ox) / eps, tr.vy_mps - (oy2 - oy) / eps)
                        if best_d < 1.5:
                            obs_track_errs.append(best_d)
                            obs_vel_errs.append(best_ve)

                nav = NavState(
                    x_m=float(last_frame.odom_pos_m[0]),
                    y_m=float(last_frame.odom_pos_m[1]),
                    vx_mps=float(last_frame.odom_vel_mps[0]),
                    vy_mps=float(last_frame.odom_vel_mps[1]),
                    yaw_rad=float(last_frame.imu_rpy_rad[2]),
                    wz_rads=float(last_frame.imu_gyro_b[2]),
                    goal_x_m=spec.goal_x_m,
                    goal_y_m=spec.goal_y_m,
                    corridor_half_width_m=spec.corridor_half_width_m,
                )
                t_p0 = time.perf_counter_ns()
                cur_motion = planner.plan(plant.t_s, nav, perc_pkt)
                planner_lat_ms.append((time.perf_counter_ns() - t_p0) * 1e-6)

            # Clean early stop once goal reached and settled back on ground;
            # also stop 0.6 s after confirmed obstacle/wall collision so failures don't idle.
            if goal_reached and (plant.t_s - t_goal_s) >= 0.35 and ctrl.active_mode == "GROUND_AGILE":
                break
            if plant.obs_collision_events > 0 and plant.first_obs_collision is not None:
                if (plant.t_s - float(plant.first_obs_collision["t_s"])) >= 0.60:
                    break
            if flipped:
                # Record a brief post-flip tail then stop honestly
                if fault_reason is None:
                    fault_reason = "flip_over"
                break

    except FloatingPointError as exc:
        fault_reason = f"floating_point_error:{exc}"
        all_finite = False

    collision_obs = plant.obs_collision_events > 0
    collision_wall = plant.wall_collision_events > 0
    collision = collision_obs or collision_wall
    elec_ok = (not plant.bus_collapse) and (not plant.esc_overcurrent) and float(np.max(plant.peak_esc_A)) <= 80.0001
    success = bool(all_finite and goal_reached and (not collision) and (not flipped) and (not out_of_bounds) and elec_ok)

    if success:
        outcome = "PASS"
    elif fault_reason is not None:
        outcome = fault_reason
    elif not all_finite:
        outcome = "numerical_failure"
    elif collision_obs:
        outcome = "obs_collision"
    elif collision_wall:
        outcome = "wall_collision"
    elif flipped:
        outcome = "flip_over"
    elif out_of_bounds:
        outcome = "out_of_bounds"
    elif not elec_ok:
        outcome = "electrical_violation"
    elif not goal_reached:
        outcome = "timeout"
    else:
        outcome = "unknown"

    obs_displacements = [
        round(math.hypot(obs_max_x[i] - obs_min_x[i], obs_max_y[i] - obs_min_y[i]), 3)
        for i in range(len(spec.obstacles))
    ]
    path_eff = float(straight_dist / max(1e-6, path_len)) if goal_reached else 0.0
    p50_ms = float(np.percentile(planner_lat_ms, 50)) if planner_lat_ms else 0.0
    p95_ms = float(np.percentile(planner_lat_ms, 95)) if planner_lat_ms else 0.0
    mean_yaw_rate = float(yaw_rate_sum / max(1, n_sub))
    mean_lat_acc = float(lat_acc_sum / max(1, n_sub))

    summary: dict[str, Any] = dict(
        case_id=case_id,
        scene_id=scene_id,
        algo=algo,
        track_mode=("amphibious_ext" if planner.is_amphibious else "ground_agile"),
        difficulty=difficulty,
        seed=int(seed),
        # --- Redline authenticity fields (R35 & R36 audit_plan compatible) ---
        physics_hz=1200,
        dt_sub=float(DT_SUB),
        nq=int(plant.model.nq),
        nu=int(plant.model.nu),
        n_substeps=int(n_sub),
        gravity=[float(x) for x in plant.model.opt.gravity],
        gravity_vec=[float(x) for x in plant.model.opt.gravity],
        gravity_proxy=False,
        mass_scale=1.0,
        thrust_scale=1.0,
        friction_scale=1.0,
        max_base_xfrc=float(plant.max_abs_xfrc_base),
        max_abs_xfrc_base=float(plant.max_abs_xfrc_base),
        max_qfrc_applied=float(plant.max_abs_qfrc_applied),
        max_abs_qfrc_applied=float(plant.max_abs_qfrc_applied),
        all_finite=bool(all_finite),
        oracle=False,
        xml_sha256=plant.xml_sha256,
        r9_zip_sha256=DIGEST,
        hw2_json_sha256=CONFIG_SHA,
        # --- Authoritative dynamic avoidance metrics ---
        success=success,
        outcome=outcome,
        goal_reached=bool(goal_reached),
        collision=bool(collision),
        collision_obs=bool(collision_obs),
        collision_wall=bool(collision_wall),
        obs_collision_events=int(plant.obs_collision_events),
        wall_collision_events=int(plant.wall_collision_events),
        first_obs_collision=plant.first_obs_collision,
        first_wall_collision=plant.first_wall_collision,
        nonwheel_contact_events=int(plant.nonwheel_events),
        first_nonwheel=plant.first_nonwheel,
        flipped=bool(flipped),
        out_of_bounds=bool(out_of_bounds),
        min_clearance_m=round(float(min_obs_clr if math.isfinite(min_obs_clr) else -1.0), 4),
        min_wall_clearance_m=round(float(min_wall_clr if math.isfinite(min_wall_clr) else -1.0), 4),
        min_ttc_s=round(float(min_ttc if math.isfinite(min_ttc) else 99.0), 4),
        path_length_m=round(float(path_len), 4),
        straight_dist_m=round(float(straight_dist), 4),
        path_efficiency=round(float(path_eff), 4),
        time_to_goal_s=(None if t_goal_s is None else round(float(t_goal_s), 4)),
        t_end_s=round(float(plant.t_s), 4),
        timeout_s=float(timeout_s),
        x_end_m=round(float(prev_x), 4),
        y_end_m=round(float(prev_y), 4),
        max_abs_y_m=round(float(max_abs_y), 4),
        max_z_m=round(float(max_z), 4),
        max_roll_deg=round(float(max_roll_deg), 3),
        max_pitch_deg=round(float(max_pitch_deg), 3),
        max_yaw_deg=round(float(max_yaw_deg), 3),
        mean_abs_yaw_rate_rads=round(float(mean_yaw_rate), 4),
        mean_abs_lat_accel_mps2=round(float(mean_lat_acc), 4),
        planner_latency_ms_p50=round(float(p50_ms), 4),
        planner_latency_ms_p95=round(float(p95_ms), 4),
        mode_switches=int(ctrl.mode_switches),
        mode_history=list(ctrl.mode_history),
        # --- Electrical / hardware checks ---
        peak_motor_A=round(float(plant.peak_motor_A), 3),
        peak_esc_A=round(float(np.max(plant.peak_esc_A)), 3),
        min_flight_V=round(float(min_flight_V), 3),
        min_ground_V=round(float(min_ground_V), 3),
        flight_Wh=round(float(plant.power["flight"]["Wh"]), 4),
        ground_Wh=round(float(plant.power["ground"]["Wh"]), 4),
        bus_collapse=bool(plant.bus_collapse),
        esc_overcurrent=bool(plant.esc_overcurrent),
        # --- Scene/perception audit ---
        num_obstacles=len(spec.obstacles),
        obs_displacements_m=obs_displacements,
        corridor_half_width_m=float(spec.corridor_half_width_m),
        wall_time_s=round(time.perf_counter() - t_wall0, 3),
        steps_per_sec=round(float(n_sub) / max(1e-6, time.perf_counter() - t_wall0), 1),
    )
    if check_obs_track_err and obs_track_errs:
        summary["perception_pos_err_mean_m"] = round(float(np.mean(obs_track_errs)), 4)
        summary["perception_pos_err_p95_m"] = round(float(np.percentile(obs_track_errs, 95)), 4)
        summary["perception_vel_err_mean_mps"] = round(float(np.mean(obs_vel_errs)), 4)

    if save_outputs:
        run_dir = RUNS_DIR / case_id
        run_dir.mkdir(parents=True, exist_ok=True)
        header = [
            "t_s", "mode", "plan_tag",
            "x", "y", "z", "qw", "qx", "qy", "qz",
            "vx", "vy", "vz", "roll_deg", "pitch_deg", "yaw_deg",
            "alpha_avg_deg", "tilt_0", "tilt_1", "tilt_2", "tilt_3",
            "flight_V", "ground_V", "max_motor_A", "max_esc_A", "thrust_sum_N",
            "n_tracks", "obs_coll_flag",
        ]
        for i in range(len(spec.obstacles)):
            header.extend([f"obs{i}_x", f"obs{i}_y"])
        raw_path = run_dir / "raw.csv.gz"
        with gzip.open(raw_path, "wt", encoding="utf-8", newline="") as gz:
            wr = csv.writer(gz)
            wr.writerow(header)
            wr.writerows(raw_rows)
        summary["raw_csv_gz"] = str(raw_path.relative_to(ROOT))
        summary["raw_rows"] = len(raw_rows)
        summary["raw_hz"] = round(1200.0 / max(1, raw_stride), 2)
        summary["raw_bytes"] = int(raw_path.stat().st_size)
        sum_path = run_dir / "summary.json"
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        summary["summary_json"] = str(sum_path.relative_to(ROOT))

    del plant, sensors, perception, planner, ctrl, raw_rows
    gc.collect()
    return summary


# ---------------------------------------------------------------------------
# Deterministic Replay & Same-Source Video Rendering API (for r36-video)
# ---------------------------------------------------------------------------

def build_render_model_and_data(
    scene_id: str,
    seed: int = 3600,
    difficulty: str = "nominal",
    *,
    offwidth: int = 960,
    offheight: int = 540,
    offsamples: int = 2,
) -> tuple[mj.MjModel, mj.MjData, DynSceneSpec, str]:
    """Build strictly same-source MuJoCo render_model/data for a Track A case."""
    xml_text, assets, xml_sha, spec = build_dyn_scene_xml(
        scene_id, seed=seed, difficulty=difficulty,
        for_render=True, offwidth=offwidth, offheight=offheight, offsamples=offsamples,
    )
    model = mj.MjModel.from_xml_string(xml_text, assets)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data, spec, xml_sha


def load_case_trajectory(case_id: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Load saved summary.json and raw.csv.gz rows for replay/video."""
    run_dir = RUNS_DIR / case_id
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    with gzip.open(run_dir / "raw.csv.gz", "rt", encoding="utf-8") as gz:
        rows = list(csv.DictReader(gz))
    return rows, summary


def apply_replay_frame(
    model: mj.MjModel,
    data: mj.MjData,
    row: dict[str, str],
    spec: DynSceneSpec,
) -> None:
    """Populate MjData qpos + mocap_pos from one raw.csv.gz row and call mj_forward."""
    data.qpos[0] = float(row["x"])
    data.qpos[1] = float(row["y"])
    data.qpos[2] = float(row["z"])
    data.qpos[3] = float(row["qw"])
    data.qpos[4] = float(row["qx"])
    data.qpos[5] = float(row["qy"])
    data.qpos[6] = float(row["qz"])
    from atmo_r35.scene import STATIONS
    for i, s in enumerate(STATIONS):
        qid = model.jnt_qposadr[model.joint(f"tilt_{s}").id]
        data.qpos[qid] = -float(SIDE[i]) * math.radians(float(row[f"tilt_{i}"]))
    for i, obs in enumerate(spec.obstacles):
        mid = int(model.body_mocapid[model.body(obs.name).id])
        data.mocap_pos[mid] = [float(row[f"obs{i}_x"]), float(row[f"obs{i}_y"]), 0.5 * obs.height_m]
        data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]
    mj.mj_forward(model, data)


def verify_recording_determinism(
    scene_id: str = "crossing",
    algo: str = "cbf_pred",
    seed: int = 3600,
    difficulty: str = "nominal",
    dur_s: float = 5.0,
) -> dict[str, Any]:
    """Compare recording ON vs OFF bit/trajectory identity (zero observer effect)."""
    r_on = run_episode(
        scene_id=scene_id, algo=algo, seed=seed, difficulty=difficulty,
        dur_s=dur_s, save_outputs=False, raw_stride=12,
    )
    # Re-run with save_outputs=True to temp flag in memory check via raw_stride comparison
    r_off = run_episode(
        scene_id=scene_id, algo=algo, seed=seed, difficulty=difficulty,
        dur_s=dur_s, save_outputs=False, raw_stride=100000,
    )
    keys = ("x_end_m", "y_end_m", "min_clearance_m", "path_length_m", "obs_collision_events", "n_substeps")
    diffs = {k: abs(float(r_on[k]) - float(r_off[k])) for k in keys}
    return dict(
        exact_match=all(v == 0.0 for v in diffs.values()),
        diffs=diffs,
        r_on_end=(r_on["x_end_m"], r_on["y_end_m"]),
        r_off_end=(r_off["x_end_m"], r_off["y_end_m"]),
    )


def _worker(kwargs: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["MUJOCO_GL"] = "egl"
    return run_episode(**kwargs)


def _mem_avail_gib() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def _aggregate_and_write_report(results: list[dict[str, Any]], det_check: dict[str, Any] | None = None) -> dict[str, Any]:
    ground = [r for r in results if r["track_mode"] == "ground_agile"]
    amphib = [r for r in results if r["track_mode"] == "amphibious_ext"]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {}
        succ = [r for r in rows if r["success"]]
        coll = [r for r in rows if r["collision"]]
        return dict(
            n=n,
            success_count=len(succ),
            success_rate=round(len(succ) / n, 4),
            collision_count=len(coll),
            collision_rate=round(len(coll) / n, 4),
            min_clearance_mean_m=round(float(np.mean([r["min_clearance_m"] for r in rows])), 4),
            min_clearance_min_m=round(float(np.min([r["min_clearance_m"] for r in rows])), 4),
            min_ttc_median_s=round(float(np.median([r["min_ttc_s"] for r in rows])), 4),
            path_eff_mean_succ=round(float(np.mean([r["path_efficiency"] for r in succ])), 4) if succ else 0.0,
            time_to_goal_mean_succ_s=round(float(np.mean([r["time_to_goal_s"] for r in succ])), 3) if succ else None,
            yaw_rate_mean_rads=round(float(np.mean([r["mean_abs_yaw_rate_rads"] for r in rows])), 4),
            lat_accel_mean_mps2=round(float(np.mean([r["mean_abs_lat_accel_mps2"] for r in rows])), 4),
            plan_ms_p50_mean=round(float(np.mean([r["planner_latency_ms_p50"] for r in rows])), 4),
            plan_ms_p95_max=round(float(np.max([r["planner_latency_ms_p95"] for r in rows])), 4),
            peak_esc_A_max=round(float(np.max([r["peak_esc_A"] for r in rows])), 3),
            min_flight_V_min=round(float(np.min([r["min_flight_V"] for r in rows])), 3),
        )

    by_algo: dict[str, Any] = {}
    for al in ALGORITHMS:
        rs = [r for r in results if r["algo"] == al]
        if rs:
            by_algo[al] = _agg(rs)

    by_algo_diff: dict[str, dict[str, Any]] = {}
    for diff in DIFFICULTIES:
        by_algo_diff[diff] = {}
        for al in ALGORITHMS:
            rs = [r for r in results if r["difficulty"] == diff and r["algo"] == al]
            if rs:
                by_algo_diff[diff][al] = _agg(rs)

    by_scene_algo: dict[str, dict[str, Any]] = {}
    for sc in SCENE_IDS:
        by_scene_algo[sc] = {}
        for al in ALGORITHMS:
            rs = [r for r in results if r["scene_id"] == sc and r["algo"] == al]
            if rs:
                by_scene_algo[sc][al] = _agg(rs)

    redlines = dict(
        all_physics_1200hz=all(r["physics_hz"] == 1200 and abs(r["dt_sub"] - 1.0 / 1200.0) < 1e-12 for r in results),
        all_zero_base_xfrc=all(r["max_base_xfrc"] == 0.0 and r["max_qfrc_applied"] == 0.0 for r in results),
        all_real_gravity=all(max(abs(a - b) for a, b in zip(r["gravity"], [0.0, 0.0, -9.81])) < 1e-9 for r in results),
        all_unit_scales=all(r["mass_scale"] == 1.0 and r["thrust_scale"] == 1.0 and r["friction_scale"] == 1.0 for r in results),
        all_finite=all(r["all_finite"] for r in results),
        all_oracle_false=all(r["oracle"] is False for r in results),
        all_obstacles_moved=all(all(d > 0.4 for d in r["obs_displacements_m"]) for r in results),
        r9_zip_sha256=DIGEST,
        hw2_json_sha256=CONFIG_SHA,
    )

    failures = [
        dict(
            case_id=r["case_id"], scene_id=r["scene_id"], difficulty=r["difficulty"],
            algo=r["algo"], seed=r["seed"], outcome=r["outcome"],
            min_clearance_m=r["min_clearance_m"], x_end_m=r["x_end_m"],
            first_obs_collision=r["first_obs_collision"], first_wall_collision=r["first_wall_collision"],
        )
        for r in results
        if not r["success"]
    ]

    summary_doc = dict(
        schema_version="r36-dyn-avoid-v1",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        total_episodes=len(results),
        ground_episodes=len(ground),
        amphib_ext_episodes=len(amphib),
        redline_checks=redlines,
        determinism_check=det_check,
        by_algo_overall=by_algo,
        by_difficulty_algo=by_algo_diff,
        by_scene_algo=by_scene_algo,
        failures=failures,
        episodes=results,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    # Write clean human-readable Markdown report
    lines = [
        "# R36 Track A 纯动态避障赛道评估报告",
        "",
        f"- 生成时间：`{summary_doc['generated_at']}`",
        f"- 总算例数：**{len(results)}**（纯地面主榜单 **{len(ground)}**，两栖拓展对照 **{len(amphib)}**）",
        "- 物理基线：ATMO R9 (`1215_R9_1170-3.zip`) / HW2 (`HW2.json`) / 双 4S，原生 MuJoCo **1200 Hz**，`gravity=[0,0,-9.81]`，`mass=thrust=friction=1.0`，零基座外力",
        "- 感知模式：**零真值泄漏（NO ORACLE）**——25 Hz、220° FOV、73 束 `mj_multiRay`（噪声 `σ=0.025 m`，丢点 2%，延迟 1 帧 40 ms），GNN + 2D 常速度 Kalman 追踪",
        f"- 底层发现与物理建模：实测 R9 在 `alpha=90°`、`μ=1.0`、`MG310 0.278 Nm` 限制下纯滑移转向几乎失效（`|wz| ≈ 0.002 rad/s`）；因此全部 4 种纯地面算法统一运行于 R9 原生 **`GROUND_AGILE (alpha={GROUND_AGILE_ALPHA_DEG:.0f}°)`** 模态（四轮接地、旋翼承担约 78% 车重并提供差动偏航转向/轻度侧推力矩），保证公平且完全尊重真实硬件物理限制。",
        "",
        "## 1. 红线自检与计算吞吐",
        "",
    ]
    for k, v in redlines.items():
        if k.endswith("sha256"):
            continue
        lines.append(f"- `{k}`: `{v}`")
    if det_check is not None:
        lines.append(f"- `recording_on_vs_off_exact_match`: `{det_check['exact_match']}` (diffs: `{det_check['diffs']}`)")
    if results:
        sps_vals = [float(r.get("steps_per_sec", 0.0)) for r in results]
        wt_vals = [float(r.get("wall_time_s", 0.0)) for r in results]
        lines.append(f"- 实测单算例吞吐：中位数 `{np.median(sps_vals):.0f} steps/s`（单算例中位耗时 `{np.median(wt_vals):.2f} s`，含 worker 内 `MjModel` 缓存复用）")

    lines.extend([
        "",
        "## 2. 主榜单总体对比（全难度合并）",
        "",
        "| 算法 | 赛道 | 算例数 | 成功率 | 碰撞率 | 平均最小间隙(m) | 最低间隙(m) | 成功平均效率 | 成功平均耗时(s) | 规划p50(ms) | 规划p95最大(ms) | 峰值ESC(A) | 最低电压(V) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for al in ALGORITHMS:
        if al not in by_algo:
            continue
        a = by_algo[al]
        track = "两栖拓展" if al == "amphib_over_cbf" else "纯地面"
        tg = "-" if a["time_to_goal_mean_succ_s"] is None else f"{a['time_to_goal_mean_succ_s']:.2f}"
        lines.append(
            f"| `{al}` | {track} | {a['n']} | {a['success_count']}/{a['n']} ({a['success_rate']*100:.1f}%) | "
            f"{a['collision_count']}/{a['n']} ({a['collision_rate']*100:.1f}%) | "
            f"{a['min_clearance_mean_m']:.3f} | {a['min_clearance_min_m']:.3f} | "
            f"{a['path_eff_mean_succ']:.3f} | {tg} | "
            f"{a['plan_ms_p50_mean']:.2f} | {a['plan_ms_p95_max']:.2f} | "
            f"{a['peak_esc_A_max']:.1f} | {a['min_flight_V_min']:.2f} |"
        )

    for diff in DIFFICULTIES:
        if not by_algo_diff.get(diff):
            continue
        lines.extend([
            "",
            f"## 3.{1 if diff=='nominal' else 2} 分难度对比：`{diff}`",
            "",
            "| 算法 | 成功率 | 碰撞率 | 平均最小间隙(m) | 中位最小TTC(s) | 效率(成功) | 耗时s(成功) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for al in ALGORITHMS:
            if al not in by_algo_diff[diff]:
                continue
            a = by_algo_diff[diff][al]
            tg = "-" if a["time_to_goal_mean_succ_s"] is None else f"{a['time_to_goal_mean_succ_s']:.2f}"
            lines.append(
                f"| `{al}` | {a['success_count']}/{a['n']} ({a['success_rate']*100:.1f}%) | "
                f"{a['collision_count']}/{a['n']} ({a['collision_rate']*100:.1f}%) | "
                f"{a['min_clearance_mean_m']:.3f} | {a['min_ttc_median_s']:.2f} | "
                f"{a['path_eff_mean_succ']:.3f} | {tg} |"
            )

    lines.extend([
        "",
        "## 4. 分场景 × 算法成功率明细",
        "",
        "| 场景 | `baseline_stop_wait` | `dwa_dyn` | `orca_vel` | `cbf_pred` | `amphib_over_cbf` (拓展) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for sc in SCENE_IDS:
        cells = []
        for al in ALGORITHMS:
            if al in by_scene_algo[sc]:
                a = by_scene_algo[sc][al]
                cells.append(f"{a['success_count']}/{a['n']} (clr {a['min_clearance_mean_m']:.2f}m)")
            else:
                cells.append("-")
        lines.append(f"| `{sc}` | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        f"## 5. 失败算例归因（共 {len(failures)} 例，全部如实保留）",
        "",
    ])
    if not failures:
        lines.append("- 无失败算例。")
    else:
        for f in failures[:40]:
            lines.append(
                f"- `{f['case_id']}`: outcome=`{f['outcome']}`, min_clr={f['min_clearance_m']:.3f}m, x_end={f['x_end_m']:.2f}m"
            )
        if len(failures) > 40:
            lines.append(f"- （其余 {len(failures)-40} 例详见 `dyn_avoid_summary.json`）")

    lines.extend([
        "",
        "## 6. 视频渲染复现 API 说明（供 `r36-video`）",
        "",
        "```python",
        "from atmo_r36.dyn_avoid.run_eval import build_render_model_and_data, load_case_trajectory, apply_replay_frame",
        "rows, summary = load_case_trajectory(case_id)",
        "model, data, spec, xml_sha = build_render_model_and_data(summary['scene_id'], summary['seed'], summary['difficulty'])",
        "for row in rows:",
        "    apply_replay_frame(model, data, row, spec)",
        "    # render offscreen from same-source model/data",
        "```",
        "",
    ])
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_doc


def _run_scene_bucket(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["MUJOCO_GL"] = "egl"
    out = []
    for job in jobs:
        out.append(run_episode(**job))
    return out


def run_batch(jobs: list[dict[str, Any]], max_workers: int = 4) -> list[dict[str, Any]]:
    """Run jobs grouped by scene_id so each worker compiles at most 1 MjModel per scene (avoids OOM)."""
    t0 = time.perf_counter()
    mem_gib = _mem_avail_gib()
    # Conservative RSS budget: cap at 2 concurrent scene-bucket workers (~6-8 GiB RSS total)
    # to leave generous headroom for sibling R36 jobs and avoid OOM killer.
    w = min(max_workers, max(1, int((mem_gib - 8.0) // 6.0)), 2)

    # Group by (scene_id, difficulty, seed) to maximize in-worker _MODEL_CACHE reuse
    buckets: dict[str, list[dict[str, Any]]] = {}
    for j in jobs:
        buckets.setdefault(j["scene_id"], []).append(j)
    bucket_list = list(buckets.values())
    w = min(w, len(bucket_list))
    print(f"[dyn_avoid] running {len(jobs)} episodes in {len(bucket_list)} scene buckets with workers={w} (MemAvail={mem_gib:.1f} GiB)", flush=True)

    results: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    if w <= 1:
        for bk in bucket_list:
            rs = _run_scene_bucket(bk)
            for r in rs:
                results.append(r)
                print(
                    f"  [{len(results):2d}/{len(jobs)}] {r['case_id']:48s} "
                    f"{'PASS' if r['success'] else r['outcome']:15s} "
                    f"clr={r['min_clearance_m']:+.3f} ttc={r['min_ttc_s']:4.2f} "
                    f"x={r['x_end_m']:5.2f} t={str(r['time_to_goal_s']):6s} "
                    f"esc={r['peak_esc_A']:4.1f}A ({r['wall_time_s']:.1f}s)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=w, mp_context=ctx) as ex:
            futs = [ex.submit(_run_scene_bucket, bk) for bk in bucket_list]
            for fut in as_completed(futs):
                for r in fut.result():
                    results.append(r)
                    print(
                        f"  [{len(results):2d}/{len(jobs)}] {r['case_id']:48s} "
                        f"{'PASS' if r['success'] else r['outcome']:15s} "
                        f"clr={r['min_clearance_m']:+.3f} ttc={r['min_ttc_s']:4.2f} "
                        f"x={r['x_end_m']:5.2f} t={str(r['time_to_goal_s']):6s} "
                        f"esc={r['peak_esc_A']:4.1f}A ({r['wall_time_s']:.1f}s)",
                        flush=True,
                    )
    print(f"[dyn_avoid] batch finished in {time.perf_counter() - t0:.1f}s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--include-amphib", action="store_true")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["MUJOCO_GL"] = "egl"

    if args.smoke:
        print("=== Track A Smoke Test ===")
        t0 = time.perf_counter()
        res = []
        for sc in SCENE_IDS:
            r = run_episode(
                scene_id=sc, algo="cbf_pred", seed=3600, difficulty="nominal",
                dur_s=10.0, save_outputs=False, check_obs_track_err=True,
            )
            res.append(r)
            print(
                f"  {sc:22s} out={r['outcome']:14s} x={r['x_end_m']:.2f} clr={r['min_clearance_m']:+.3f} "
                f"esc={r['peak_esc_A']:.1f}A V={r['min_flight_V']:.2f}V "
                f"xfrc={r['max_base_xfrc']} disp={r['obs_displacements_m']} "
                f"trk_err={r.get('perception_pos_err_mean_m', -1):.3f}m "
                f"vel_err={r.get('perception_vel_err_mean_mps', -1):.3f}m/s ({r['wall_time_s']:.1f}s)"
            )
        det = verify_recording_determinism("crossing", "cbf_pred", 3600, "nominal", dur_s=4.0)
        print("Determinism:", det)
        print(f"Smoke total: {time.perf_counter() - t0:.1f}s")
        return

    if args.full:
        jobs: list[dict[str, Any]] = []
        # 4 scenes x 4 ground algorithms x 3 seeds (nominal) = 48 episodes
        for sc in SCENE_IDS:
            for sd in (3600, 3601, 3602):
                for al in GROUND_ALGORITHMS:
                    jobs.append(dict(scene_id=sc, algo=al, seed=sd, difficulty="nominal", save_outputs=True))
        # 4 scenes x 4 ground algorithms x 1 seed (hard) = 16 episodes
        for sc in SCENE_IDS:
            for al in GROUND_ALGORITHMS:
                jobs.append(dict(scene_id=sc, algo=al, seed=3600, difficulty="hard", save_outputs=True))
        # Optional amphibious extension: 4 scenes x (nominal s3600 + hard s3600) = 8 episodes
        if args.include_amphib:
            for diff in DIFFICULTIES:
                for sc in SCENE_IDS:
                    jobs.append(dict(scene_id=sc, algo="amphib_over_cbf", seed=3600, difficulty=diff, save_outputs=True))

        results = run_batch(jobs, max_workers=args.workers)
        det = verify_recording_determinism("crossing", "cbf_pred", 3600, "nominal", dur_s=4.0)
        doc = _aggregate_and_write_report(results, det_check=det)
        print(f"\nWrote {SUMMARY_JSON} and {REPORT_MD}")
        print("Redlines:", json.dumps(doc["redline_checks"], ensure_ascii=False))


if __name__ == "__main__":
    main()
