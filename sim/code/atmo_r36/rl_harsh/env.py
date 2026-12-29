"""Gymnasium environment & 1200 Hz simulation runner for R36 Track B (NO ORACLE).

Strictly obeys:
  - Read-only reuse of `atmo_r35/` (`MultiScenePlant`, `OnboardSensorSuite`,
    `LinkScheduler`, `sample_dr_params`, `evaluate_terrain_1200hz`).
  - Native 1200 Hz MuJoCo physics (`dt_sub = 1/1200 s`), `gravity=[0,0,-9.81]`,
    `max_abs_xfrc_base == 0.0`, `max_abs_qfrc_applied == 0.0`.
  - Strict NO ORACLE observation space: populated ONLY from `Stm32ToJetsonPacket`
    sensor/observer estimates + outer-loop internal FSM memory + previous action.
  - Zero train/test leakage: train seeds `36000..36199`, val seeds `36500..36507`,
    completely disjoint from held-out R35 test seeds `3500..3502`, generalization
    test seeds `3700..3702`, and stress test seeds `3800..3802`.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from atmo_r11.hw2.physics import SIDE, SPIN
from atmo_r34.plant import _euler_from_mat
from atmo_r34.scene import CONFIG_SHA, DIGEST
from atmo_r35.avionics.jetson_node import JetsonOuterLoopNode, TERRAIN_PLANS
from atmo_r35.avionics.link import LinkScheduler, measure_call
from atmo_r35.avionics.sensors import OnboardSensorSuite, assert_no_truth_leak
from atmo_r35.avionics.stm32_node import Stm32InnerLoopNode
from atmo_r35.dr.config import DRConfig, sample_dr_params
from atmo_r35.multiscene.builder import MultiScenePlant, OBSTACLE_SCENES, SCENE_SPECS
from atmo_r35.multiscene.eval import evaluate_terrain_1200hz

from atmo_r36.rl_harsh.controllers import (
    HysteresisJetsonNode,
    NEUTRAL_RESIDUAL,
    SmoothBusStm32,
)

HARSH_SCENES: tuple[str, ...] = ("mixed", "ditch", "stairs_40", "ramp")
TRAIN_SEEDS: tuple[int, ...] = tuple(range(36000, 36200))
VAL_SEEDS: tuple[int, ...] = tuple(range(36500, 36508))
HELDOUT_HARSH_SEEDS: tuple[int, ...] = (3500, 3501, 3502)
UNSEEN_HARSH_SEEDS: tuple[int, ...] = (3700, 3701, 3702)
UNSEEN_STRESS_SEEDS: tuple[int, ...] = (3800, 3801, 3802)

# Verify disjointness at import time
_FORBIDDEN_TEST_SEEDS = set(HELDOUT_HARSH_SEEDS) | set(UNSEEN_HARSH_SEEDS) | set(UNSEEN_STRESS_SEEDS)
assert not (set(TRAIN_SEEDS) & _FORBIDDEN_TEST_SEEDS), "Train/Test seed overlap!"
assert not (set(VAL_SEEDS) & _FORBIDDEN_TEST_SEEDS), "Val/Test seed overlap!"

PHASE_LIST: tuple[str, ...] = (
    "INIT_CALIB",
    "GROUND_CRUISE",
    "SLOPE_ASSIST",
    "AIR_PREP",
    "AIR_TAKEOFF",
    "AIR_CRUISE",
    "AIR_LAND",
)
PHASE_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(PHASE_LIST)}
# 29 truth-free sensor/FSM features + 6 prev action = 35 dims
OBS_DIM = 35
ACT_DIM = 6
DECISION_HZ = 10
SUBSTEPS_PER_DECISION = 1200 // DECISION_HZ  # 120 substeps = 0.10 s = 5 Jetson ticks = 30 STM32 ticks

# Per-process MjModel cache for fast training resets (exact XML/mesh reuse).
# Evaluation with `use_model_cache=False` builds fresh MultiScenePlant directly.
_PLANT_MODEL_CACHE: dict[str, MultiScenePlant] = {}


def action_to_residual(action: np.ndarray) -> dict[str, float]:
    """Zero-centered bounded mapping: action=0 exactly matches neutral `smoothbus_fsm`."""
    a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    return {
        "yaw_ref_offset_rad": float(0.32 * a[0]),
        "vx_scale": float(1.0 + 0.32 * a[1]),
        "h_ref_offset_m": float(0.40 * a[2]),
        "vz_ref_offset_mps": float(0.22 * a[3]),
        "i_cap_A": float(56.0 + 11.0 * a[4]),
        "mode_bias": float(a[5]),
    }


def build_obs_from_telem(
    telem,
    *,
    x_start: float,
    x_goal: float,
    z0_ref: float,
    phase: str,
    dwell_s: float,
    mode_switches: int,
    prev_flight_V: float,
    dt_decision: float,
    prev_action: np.ndarray,
    scene: str,
) -> np.ndarray:
    """Construct STRICTLY TRUTH-FREE 35-D observation vector."""
    if telem is None:
        return np.zeros(OBS_DIM, dtype=np.float32)

    assert_no_truth_leak(telem)
    s = telem.sensor
    px, py, pz = s.odom_pos_m
    vx, vy, vz = s.odom_vel_mps
    roll, pitch, yaw = s.imu_rpy_rad
    gx, gy, gz = s.imu_gyro_b
    wheel_bar = float(np.mean(s.wheel_vel_rad_s))
    tilt_arr = np.asarray(s.tilt_deg, dtype=np.float32)
    tilt_bar = float(np.mean(tilt_arr))
    tilt_spread = float(np.max(tilt_arr) - np.min(tilt_arr))
    prop_max = float(np.max(np.abs(s.prop_rad_s)))
    fV = float(s.flight_V)
    dV_dt = (fV - prev_flight_V) / max(1e-3, dt_decision)
    fA = float(s.flight_A)

    ph_oh = np.zeros(len(PHASE_LIST), dtype=np.float32)
    ph_oh[PHASE_TO_IDX.get(phase, 1)] = 1.0

    # Scene encoding is just known task waypoint metadata (NOT hidden terrain heights/friction)
    plan = TERRAIN_PLANS[scene]
    air_x0 = float(plan.get("air_x_start") or 0.0)
    air_x1 = float(plan.get("air_x_end") or x_goal)
    dist_to_air0 = float(np.clip((air_x0 - px) / 5.0, -2.0, 2.0))
    dist_to_air1 = float(np.clip((air_x1 - px) / 5.0, -2.0, 2.0))

    vec = np.array(
        [
            np.clip((px - x_start) / 10.0, -1.0, 2.0),
            np.clip((x_goal - px) / 10.0, -1.0, 2.0),
            np.clip(py / 2.0, -2.0, 2.0),
            np.clip((pz - z0_ref) / 2.0, -1.0, 2.0),
            np.clip(vx / 2.0, -2.0, 2.0),
            np.clip(vy / 2.0, -2.0, 2.0),
            np.clip(vz / 2.0, -2.0, 2.0),
            np.clip(roll, -1.5, 1.5),
            np.clip(pitch, -1.5, 1.5),
            math.sin(yaw),
            math.cos(yaw),
            np.clip(gx / 3.0, -2.0, 2.0),
            np.clip(gy / 3.0, -2.0, 2.0),
            np.clip(gz / 3.0, -2.0, 2.0),
            np.clip(wheel_bar / 6.0, -2.0, 2.0),
            np.clip(tilt_bar / 90.0, 0.0, 1.2),
            np.clip(tilt_spread / 30.0, 0.0, 2.0),
            np.clip((fV - 14.0) / 4.0, -2.5, 1.5),
            np.clip(dV_dt / 8.0, -2.5, 2.5),
            np.clip(prop_max / 1600.0, 0.0, 1.2),
            np.clip(fA / 150.0, 0.0, 2.5),
            dist_to_air0,
            dist_to_air1,
            np.clip(dwell_s / 4.0, 0.0, 3.0),
            np.clip(mode_switches / 15.0, 0.0, 2.0),
            float(telem.est_slip_flag),
            np.clip(float(telem.est_f_wall_N) / 80.0, -1.0, 2.0),
            # Encode compact current phase scalar + key air flag
            float(PHASE_TO_IDX.get(phase, 1)) / float(len(PHASE_LIST) - 1),
            1.0 if phase in ("AIR_TAKEOFF", "AIR_CRUISE", "AIR_LAND") else 0.0,
        ],
        dtype=np.float32,
    )
    obs = np.concatenate([vec, np.asarray(prev_action, dtype=np.float32)], axis=0)
    assert obs.shape == (OBS_DIM,), f"Expected {(OBS_DIM,)}, got {obs.shape}"
    return np.nan_to_num(obs, nan=0.0, posinf=2.0, neginf=-2.0)


def _apply_dr_to_cached_plant(plant: MultiScenePlant, dr: DRConfig, base_props: dict[str, np.ndarray]) -> None:
    """Fast reset of cached MultiScenePlant model parameters for a new DRConfig."""
    m = plant.model
    plant.dr = dr
    m.body_mass[:] = base_props["body_mass"] * float(dr.mass_scale)
    m.body_inertia[:] = base_props["body_inertia"] * float(dr.inertia_scale)
    # Restore base body_ipos and apply com offset
    m.body_ipos[:] = base_props["body_ipos"]
    if any(abs(c) > 1e-12 for c in dr.com_offset_m):
        m.body_ipos[plant.base] = base_props["body_ipos"][plant.base] + np.asarray(dr.com_offset_m, dtype=float)
    m.geom_friction[:] = base_props["geom_friction"]
    m.geom_friction[:, 0] *= float(dr.mu_scale)
    m.geom_friction[:, 1] *= float(dr.mu_torsion_scale)
    m.geom_solref[:] = base_props["geom_solref"]
    m.geom_solimp[:] = base_props["geom_solimp"]
    if dr.level != "nominal":
        env_mask = m.geom_bodyid == 0
        m.geom_solref[env_mask, 0] = float(dr.solref_timeconst)
        m.geom_solref[env_mask, 1] = float(dr.solref_dampratio)
        m.geom_solimp[env_mask, 0] = float(dr.solimp_dmin)
        m.geom_solimp[env_mask, 1] = float(dr.solimp_dmax)
        m.geom_solimp[env_mask, 2] = float(dr.solimp_width)
    plant._motor_scale = float(dr.thrust_scale) * np.asarray(dr.motor_thrust_scale, dtype=float)
    plant._wheel_scale = float(dr.wheel_torque_scale) * np.asarray(dr.wheel_mismatch, dtype=float)
    plant._servo_lag_s = float(dr.servo_lag_s)
    default_x0 = float(SCENE_SPECS[plant.scene]["ground_x0_m"])
    plant.ground_x0_m = float(default_x0 + (dr.init_along_jitter_m if plant.ground_start else 0.0))
    plant.reset()


class HarshAntiChatterEnv(gym.Env):
    """10 Hz RL residual control over 1200 Hz MuJoCo + 300 Hz SmoothBusStm32 + 50 Hz Jetson."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        scenes: tuple[str, ...] = HARSH_SCENES,
        seed_pool: tuple[int, ...] = TRAIN_SEEDS,
        level_probs: dict[str, float] | None = None,
        decision_hz: int = DECISION_HZ,
        max_dur_s: float = 24.0,
        use_model_cache: bool = True,
        rng_seed: int = 0,
    ):
        super().__init__()
        self.scenes = tuple(scenes)
        self.seed_pool = tuple(int(s) for s in seed_pool)
        self.level_probs = level_probs or {"harsh": 0.72, "stress": 0.16, "mild": 0.08, "nominal": 0.04}
        self._levels = list(self.level_probs.keys())
        probs = np.array([self.level_probs[k] for k in self._levels], dtype=float)
        self._probs = probs / probs.sum()

        self.decision_hz = int(decision_hz)
        self.dt_decision = 1.0 / float(self.decision_hz)
        self.substeps_per_decision = 1200 // self.decision_hz
        self.max_dur_s = float(max_dur_s)
        self.use_model_cache = bool(use_model_cache)
        self._rng = np.random.default_rng(rng_seed)

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)

        self._base_props_cache: dict[str, dict[str, np.ndarray]] = {}
        self._plant_cache: dict[str, MultiScenePlant] = {}

        # Active episode state
        self.plant: MultiScenePlant | None = None
        self.sensors: OnboardSensorSuite | None = None
        self.link: LinkScheduler | None = None
        self.jetson: HysteresisJetsonNode | None = None
        self.stm32: SmoothBusStm32 | None = None
        self.scene: str = self.scenes[0]
        self.dr: DRConfig | None = None
        self._x_goal = 10.0
        self._x_start = 0.8
        self._z0_ref = 0.42
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._prev_telem = None
        self._prev_flight_V = 16.0
        self._prev_x_est = 0.8
        self._prev_switches = 0
        self._prev_nw_events = 0
        self._last_phase = "INIT_CALIB"
        self._last_wd = 0
        self._cur_tilt = [90.0] * 4
        self._cur_swing = [0.0] * 4
        self._cur_wheel = [0.0] * 4
        self._cur_prop = [0.0] * 4
        self._recent_tx: deque[tuple[float, float]] = deque()
        self._ep_reward = 0.0
        self._ep_steps = 0

    def _get_plant(self, scene: str, dr: DRConfig) -> MultiScenePlant:
        if not self.use_model_cache:
            return MultiScenePlant(
                scene, dr, theta_deg=8.0, prop_mode="pos_prop",
                orientation="belly", eta_rev=0.0, alpha_init_deg=(90.0, 90.0),
                init_prop_rad_s=0.0, ground_start=True,
            )
        if scene not in self._plant_cache:
            # Keep at most 1 compiled R9 MjModel (~2.7 GB RSS) per worker process to prevent OOM!
            if self._plant_cache:
                import gc
                self._plant_cache.clear()
                self._base_props_cache.clear()
                gc.collect()
            nom_dr = sample_dr_params("nominal", seed=0, scene=scene)
            p = MultiScenePlant(
                scene, nom_dr, theta_deg=8.0, prop_mode="pos_prop",
                orientation="belly", eta_rev=0.0, alpha_init_deg=(90.0, 90.0),
                init_prop_rad_s=0.0, ground_start=True,
            )
            self._plant_cache[scene] = p
            self._base_props_cache[scene] = {
                "body_mass": p.model.body_mass.copy(),
                "body_inertia": p.model.body_inertia.copy(),
                "body_ipos": p.model.body_ipos.copy(),
                "geom_friction": p.model.geom_friction.copy(),
                "geom_solref": p.model.geom_solref.copy(),
                "geom_solimp": p.model.geom_solimp.copy(),
            }
        p = self._plant_cache[scene]
        _apply_dr_to_cached_plant(p, dr, self._base_props_cache[scene])
        return p

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        if "scene" in opts:
            scene = str(opts["scene"])
        else:
            scene = str(self._rng.choice(self.scenes))
        if "level" in opts:
            level = str(opts["level"])
        else:
            level = str(self._rng.choice(self._levels, p=self._probs))
        if "dr_seed" in opts:
            dr_seed = int(opts["dr_seed"])
        else:
            dr_seed = int(self._rng.choice(self.seed_pool))

        self.scene = scene
        self.dr = sample_dr_params(level, seed=dr_seed, scene=scene, jetson_hz=50, stm32_hz=300)
        self._x_goal = float(SCENE_SPECS[scene]["x_goal_m"])
        self.plant = self._get_plant(scene, self.dr)
        self._x_start = float(self.plant.data.qpos[0])
        self._z0_ref = float(self.plant.pos0[2])

        self.sensors = OnboardSensorSuite(self.dr)
        self.sensors.reset(self.plant.pos0)
        self.link = LinkScheduler(self.dr)
        self.jetson = HysteresisJetsonNode(
            scene=scene,
            jetson_hz=50,
            prop_mode="pos_prop",
            orientation="belly",
            eta_rev=0.0,
            theta_wall_deg=8.0,
            ground_start=True,
            min_dwell_s=0.45,
            slope_hold_s=2.40,
            takeoff_timeout_s=5.50,
            max_takeoff_retries=2,
            enable_fallback_loop_guard=True,
            use_smooth_bus_extras=True,
        )
        init_pkt = self.jetson.make_init_packet()
        self.link.reset(init_cmd=init_pkt)
        self.stm32 = SmoothBusStm32(
            stm32_hz=300, prop_mode="pos_prop", orientation="belly",
            eta_rev=0.0, theta_wall_deg=8.0, default_i_cap_A=56.0,
        )
        self.stm32.reset(init_alpha_deg=(90.0, 90.0), init_force_N=None)

        self._cur_tilt = [90.0] * 4
        self._cur_swing = [0.0] * 4
        self._cur_wheel = [0.0] * 4
        self._cur_prop = (SPIN * self.plant.data.ctrl[3::4]).tolist()
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._prev_telem = None
        self._prev_flight_V = float(self.plant.power["flight"]["V"])
        self._prev_x_est = self._x_start
        self._prev_switches = 0
        self._prev_nw_events = 0
        self._last_phase = init_pkt.phase
        self._last_wd = 0
        self._recent_tx.clear()
        self._ep_reward = 0.0
        self._ep_steps = 0

        # Warm up 1 initial STM32/Jetson tick so obs is valid immediately
        s_in = self.plant.sensor_inputs()
        frame = self.sensors.sample(**s_in)
        jp, wd, age = self.link.poll_stm32(frame.t_s)
        _, tel = self.stm32.step(frame, jp, wd, age)
        self.link.send_s2j(tel)
        self._prev_telem = tel
        obs = build_obs_from_telem(
            tel,
            x_start=self._x_start,
            x_goal=self._x_goal,
            z0_ref=self._z0_ref,
            phase=self._last_phase,
            dwell_s=0.0,
            mode_switches=0,
            prev_flight_V=self._prev_flight_V,
            dt_decision=self.dt_decision,
            prev_action=self._prev_action,
            scene=self.scene,
        )
        return obs, {"scene": scene, "level": level, "dr_seed": dr_seed}

    def step(self, action: np.ndarray):
        assert self.plant is not None and self.jetson is not None and self.stm32 is not None
        assert self.sensors is not None and self.link is not None

        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        residual = action_to_residual(a)
        self.jetson.set_residual(residual)

        k_stm = self.link.substeps_per_stm32  # 4
        k_jet = self.link.substeps_per_jetson  # 24

        fault = False
        min_V_step = 99.0
        max_esc_step = 0.0
        max_abs_y_step = 0.0
        max_yaw_rad_step = 0.0
        max_att_rad_step = 0.0
        nw_step = 0
        goal_hit = False

        base_step = self.plant.steps
        try:
            for i in range(self.substeps_per_decision):
                step = base_step + i
                self.plant.apply_command(self._cur_tilt, self._cur_swing, self._cur_wheel, self._cur_prop)
                self.plant.step_substep()

                d = self.plant.data
                px = float(d.qpos[0])
                py = abs(float(d.qpos[1]))
                if py > max_abs_y_step:
                    max_abs_y_step = py
                fV = float(self.plant.power["flight"]["V"])
                if fV < min_V_step:
                    min_V_step = fV
                eA = float(np.max(self.plant.esc_A))
                if eA > max_esc_step:
                    max_esc_step = eA
                if px >= self._x_goal:
                    goal_hit = True

                if (step + 1) % k_stm == 0:
                    s_in = self.plant.sensor_inputs()
                    frame = self.sensors.sample(**s_in)
                    jp, wd, age = self.link.poll_stm32(frame.t_s)
                    self._last_wd = int(wd)
                    if jp is not None:
                        self._last_phase = jp.phase
                    act, tel = self.stm32.step(frame, jp, wd, age)
                    self.link.send_s2j(tel)
                    self._prev_telem = tel
                    self._cur_tilt = act.tilt_deg
                    self._cur_swing = act.swing_deg
                    self._cur_wheel = act.wheel_rad_s
                    self._cur_prop = act.prop_rad_s

                    R = d.xmat[self.plant.base].reshape(3, 3)
                    rr, pr, yr = _euler_from_mat(R)
                    max_att_rad_step = max(max_att_rad_step, abs(rr), abs(pr))
                    max_yaw_rad_step = max(max_yaw_rad_step, abs(yr))

                if (step + 1) % k_jet == 0:
                    sp, _ = self.link.poll_jetson(self.plant.t_s)
                    j_out = self.jetson.step(self.plant.t_s, sp)
                    self.link.send_j2s(j_out)
        except FloatingPointError:
            fault = True

        nw_total = int(self.plant.nonwheel_events)
        nw_step = max(0, nw_total - self._prev_nw_events)
        self._prev_nw_events = nw_total

        px_now = float(self.plant.data.qpos[0]) if not fault else self._prev_x_est
        dx = px_now - self._prev_x_est
        self._prev_x_est = px_now

        switches_now = int(self.jetson.mode_switches)
        d_sw = max(0, switches_now - self._prev_switches)
        self._prev_switches = switches_now

        self._recent_tx.append((float(self.plant.t_s), px_now))
        while self._recent_tx and self.plant.t_s - self._recent_tx[0][0] > 4.55:
            self._recent_tx.popleft()
        stalled_early = (
            (not goal_hit)
            and len(self._recent_tx) >= 2
            and (self._recent_tx[-1][0] - self._recent_tx[0][0]) >= 4.4
            and (self._recent_tx[-1][1] - self._recent_tx[0][1]) < 0.06
        )

        # Truth-free observation BEFORE reward/done
        obs = build_obs_from_telem(
            self._prev_telem,
            x_start=self._x_start,
            x_goal=self._x_goal,
            z0_ref=self._z0_ref,
            phase=self._last_phase,
            dwell_s=self.jetson.dwell_s,
            mode_switches=switches_now,
            prev_flight_V=self._prev_flight_V,
            dt_decision=self.dt_decision,
            prev_action=a,
            scene=self.scene,
        )
        if self._prev_telem is not None:
            self._prev_flight_V = float(self._prev_telem.sensor.flight_V)

        # --- Reward shaping (transparent, physics-grounded) ---
        reward = 0.0
        reward += 2.6 * float(np.clip(dx, -0.5, 0.5))
        # Strong anti-chattering penalty
        if d_sw > 0:
            pen = 1.2 if switches_now <= 6 else 2.8
            reward -= pen * d_sw
        # Corridor & heading discipline
        reward -= 0.25 * (max_abs_y_step ** 2)
        reward -= 0.20 * max(0.0, max_abs_y_step - 0.35)
        reward -= 0.32 * (max_yaw_rad_step ** 2)
        if max_yaw_rad_step > 0.52:  # > 30 deg
            reward -= 0.30 * (max_yaw_rad_step - 0.52)
        # Attitude stability
        reward -= 0.15 * (max_att_rad_step ** 2)
        # Non-wheel contact avoidance (targets mixed/ramp scraping!)
        if nw_step > 0:
            reward -= min(2.0, 0.12 * nw_step + 0.50)
        # Electrical margin preservation
        if min_V_step < 12.2:
            reward -= 0.20 * (12.2 - min_V_step)
        if max_esc_step > 68.0:
            reward -= 0.04 * (max_esc_step - 68.0)
        # Smooth residual action & stay close to zero baseline unless beneficial
        da = a - self._prev_action
        reward -= 0.05 * float(np.dot(da, da))
        reward -= 0.012 * float(np.dot(a, a))
        reward -= 0.02  # mild time pressure

        self._prev_action = a.copy()
        self._ep_steps += 1

        # Early termination on flip / departure / stall / fault / goal-settled
        flipped = max_att_rad_step > math.radians(45.0)
        departed = max_abs_y_step > 2.0
        goal_done = goal_hit and (
            px_now >= self._x_goal + 0.18
            or self.jetson._air_state in ("DONE", "GROUND", "SLOPE")
        )
        truncated = bool(self.plant.t_s >= self.max_dur_s - 1e-6)
        terminated = False

        if fault or flipped or departed:
            reward -= 25.0
            terminated = True
        elif stalled_early:
            reward -= 12.0
            terminated = True
        elif goal_done:
            reward += 18.0
            if nw_total == 0:
                reward += 10.0
            if max_yaw_rad_step < math.radians(30.0):
                reward += 3.0
            terminated = True

        # Scale reward cleanly by 0.1 so PPO value_loss stays well-conditioned without stateful VecNormalize
        reward_scaled = float(0.1 * reward)
        self._ep_reward += reward
        info: dict[str, Any] = {}
        if terminated or truncated:
            info = {
                "scene": self.scene,
                "level": self.dr.level,
                "dr_seed": self.dr.seed,
                "goal_ok": bool(goal_hit),
                "strict_ok": bool(goal_hit and (not flipped) and (not departed) and (not fault) and nw_total == 0),
                "traversal_ok": bool(goal_hit and (not flipped) and (not departed) and (not fault)),
                "mode_switches": switches_now,
                "nonwheel_events": nw_total,
                "max_abs_y_m": float(max_abs_y_step),
                "max_yaw_deg": float(math.degrees(max_yaw_rad_step)),
                "x_end_m": float(px_now),
                "t_end_s": float(self.plant.t_s),
                "ep_reward": float(self._ep_reward),
                "fault": bool(fault or flipped or departed or stalled_early),
            }
        return obs, reward_scaled, terminated, truncated, info


def run_eval_episode(
    *,
    method: str,
    scene: str,
    level: str,
    seed: int,
    policy=None,
    dur_s: float | None = None,
    raw_stride: int = 4,
    save_raw: bool = True,
    jetson_hz: int = 50,
    stm32_hz: int = 300,
) -> tuple[dict[str, Any], list[list[Any]]]:
    """Run one authoritative 1200 Hz evaluation episode (ZERO model caching, exact R35 DR).

    Supported `method`:
      - `r35_raw`          : exact R35 `JetsonOuterLoopNode` + native `Stm32InnerLoopNode`
      - `hysteresis_tuned` : `HysteresisJetsonNode` + native `Stm32InnerLoopNode`
      - `smoothbus_fsm`    : `HysteresisJetsonNode` + `SmoothBusStm32` (neutral residual=0)
      - `residual_ppo`     : `HysteresisJetsonNode` + `SmoothBusStm32` + 10 Hz RL policy
    """
    import time

    t_wall0 = time.perf_counter()
    dr = sample_dr_params(level, seed=seed, scene=scene, jetson_hz=jetson_hz, stm32_hz=stm32_hz)
    spec = SCENE_SPECS[scene]
    if dur_s is None:
        dur_s = float(spec["timeout_s"])
    x_goal = float(spec["x_goal_m"])
    theta_wall = float(spec.get("theta_deg_default") or 8.0)

    plant = MultiScenePlant(
        scene, dr, theta_deg=theta_wall, prop_mode="pos_prop",
        orientation="belly", eta_rev=0.0, alpha_init_deg=(90.0, 90.0),
        init_prop_rad_s=0.0, ground_start=True,
    )
    sensors = OnboardSensorSuite(dr)
    sensors.reset(plant.pos0)
    link = LinkScheduler(dr)

    if method == "r35_raw":
        jetson = JetsonOuterLoopNode(
            scene=scene, jetson_hz=jetson_hz, prop_mode="pos_prop",
            orientation="belly", eta_rev=0.0, theta_wall_deg=theta_wall, ground_start=True,
        )
        stm32 = Stm32InnerLoopNode(
            stm32_hz=stm32_hz, prop_mode="pos_prop", orientation="belly",
            eta_rev=0.0, theta_wall_deg=theta_wall,
        )
    elif method == "hysteresis_tuned":
        jetson = HysteresisJetsonNode(
            scene=scene, jetson_hz=jetson_hz, prop_mode="pos_prop",
            orientation="belly", eta_rev=0.0, theta_wall_deg=theta_wall, ground_start=True,
            min_dwell_s=0.45, slope_hold_s=2.40, takeoff_timeout_s=3.20,
            max_takeoff_retries=2, enable_fallback_loop_guard=True, use_smooth_bus_extras=False,
        )
        stm32 = Stm32InnerLoopNode(
            stm32_hz=stm32_hz, prop_mode="pos_prop", orientation="belly",
            eta_rev=0.0, theta_wall_deg=theta_wall,
        )
    elif method in ("smoothbus_fsm", "residual_ppo"):
        jetson = HysteresisJetsonNode(
            scene=scene, jetson_hz=jetson_hz, prop_mode="pos_prop",
            orientation="belly", eta_rev=0.0, theta_wall_deg=theta_wall, ground_start=True,
            min_dwell_s=0.45, slope_hold_s=2.40, takeoff_timeout_s=5.50,
            max_takeoff_retries=2, enable_fallback_loop_guard=True,
            use_smooth_bus_extras=(method == "residual_ppo"),
        )
        stm32 = SmoothBusStm32(
            stm32_hz=stm32_hz, prop_mode="pos_prop", orientation="belly",
            eta_rev=0.0, theta_wall_deg=theta_wall, default_i_cap_A=56.0,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    init_pkt = jetson.make_init_packet()
    link.reset(init_cmd=init_pkt)
    stm32.reset(init_alpha_deg=(90.0, 90.0), init_force_N=None)

    n_sub_max = int(round(dur_s * 1200.0))
    k_stm = link.substeps_per_stm32
    k_jet = link.substeps_per_jetson
    k_rl = SUBSTEPS_PER_DECISION

    cur_cmd_tilt = [90.0, 90.0, 90.0, 90.0]
    cur_cmd_swing = [0.0, 0.0, 0.0, 0.0]
    cur_cmd_wheel = [0.0, 0.0, 0.0, 0.0]
    cur_cmd_prop = (SPIN * plant.data.ctrl[3::4]).tolist()

    n_sub = 0
    finite_ok = True
    goal_ok = False
    t_goal_s: float | None = None
    x_start_m = float(plant.data.qpos[0])
    z0_ref = float(plant.pos0[2])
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
    mode_history: list[str] = [init_pkt.phase]
    prev_telem = None
    prev_flight_V = min_flight_V
    prev_action = np.zeros(ACT_DIM, dtype=np.float32)
    rl_latencies_ms: list[float] = []
    rl_actions_abs: list[float] = []

    try:
        for step in range(n_sub_max):
            # 10 Hz RL outer-loop residual decision (strictly truth-free obs)
            if method == "residual_ppo" and policy is not None and (step % k_rl == 0) and prev_telem is not None:
                obs = build_obs_from_telem(
                    prev_telem,
                    x_start=x_start_m,
                    x_goal=x_goal,
                    z0_ref=z0_ref,
                    phase=last_phase,
                    dwell_s=jetson.dwell_s,
                    mode_switches=max(0, len(mode_history) - 1),
                    prev_flight_V=prev_flight_V,
                    dt_decision=1.0 / float(DECISION_HZ),
                    prev_action=prev_action,
                    scene=scene,
                )
                prev_flight_V = float(prev_telem.sensor.flight_V)
                t0_rl = time.perf_counter_ns()
                act_rl, _ = policy.predict(obs, deterministic=True)
                rl_latencies_ms.append((time.perf_counter_ns() - t0_rl) * 1e-6)
                act_rl = np.clip(np.asarray(act_rl, dtype=np.float32), -1.0, 1.0)
                prev_action = act_rl
                rl_actions_abs.append(float(np.mean(np.abs(act_rl))))
                jetson.set_residual(action_to_residual(act_rl))

            plant.apply_command(cur_cmd_tilt, cur_cmd_swing, cur_cmd_wheel, cur_cmd_prop)
            plant.step_substep()
            n_sub += 1

            d = plant.data
            px, py, pz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
            vx, vy, vz = float(d.qvel[0]), float(d.qvel[1]), float(d.qvel[2])
            R = d.xmat[plant.base].reshape(3, 3)
            roll_r, pitch_r, yaw_r = _euler_from_mat(R)
            r_deg, p_deg, y_deg = math.degrees(roll_r), math.degrees(pitch_r), math.degrees(yaw_r)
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

            recent_tx.append((t_now, px))
            while recent_tx and t_now - recent_tx[0][0] > 3.05:
                recent_tx.popleft()

            if save_raw and (step % max(1, raw_stride) == 0):
                alpha_avg = float(np.mean(-SIDE * np.rad2deg(d.qpos[plant.q[0]])))
                raw_rows.append([
                    f"{t_now:.5f}", last_phase, int(last_wd),
                    f"{px:.4f}", f"{py:.4f}", f"{pz:.4f}",
                    f"{vx:.4f}", f"{vy:.4f}", f"{vz:.4f}",
                    f"{r_deg:.2f}", f"{p_deg:.2f}", f"{y_deg:.2f}",
                    f"{alpha_avg:.2f}", f"{fV:.3f}", f"{gV:.3f}",
                    f"{mA:.2f}", f"{eA:.2f}", f"{f_sum:.2f}", nw_this_step,
                ])

            if (step + 1) % k_stm == 0:
                s_in = plant.sensor_inputs()
                frame = sensors.sample(**s_in)
                jp, wd, age_s = link.poll_stm32(frame.t_s)
                last_wd = int(wd)
                if jp is not None:
                    last_phase = jp.phase
                (act, telem), dt_ns = measure_call(stm32.step, frame, jp, wd, age_s)
                link.record_stm32_ns(dt_ns)
                link.send_s2j(telem)
                prev_telem = telem
                cur_cmd_tilt = act.tilt_deg
                cur_cmd_swing = act.swing_deg
                cur_cmd_wheel = act.wheel_rad_s
                cur_cmd_prop = act.prop_rad_s

                if (
                    goal_ok
                    and px >= x_goal + 0.20
                    and abs(p_deg) < 15.0
                    and abs(r_deg) < 15.0
                    and jetson._air_state in ("GROUND", "SLOPE", "STEP_HOP", "ASYM_MORPH", "DONE", "WALL_CLIMB")
                ):
                    break

            if (step + 1) % k_jet == 0:
                sp, _ = link.poll_jetson(plant.t_s)
                j_out, dt_ns = measure_call(jetson.step, plant.t_s, sp)
                link.record_jetson_ns(dt_ns)
                link.send_j2s(j_out)
                if j_out.phase != mode_history[-1]:
                    mode_history.append(j_out.phase)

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
        scene=scene, level=level, seed=int(seed), derived_seed=dr.derived_seed,
        bus_collapse=bool(plant.bus_collapse), esc_overcurrent=bool(plant.esc_overcurrent),
        motor_overcurrent=bool(plant.motor_overcurrent), nonwheel_events=int(plant.nonwheel_events),
        ground_events=int(plant.ground_events), first_nonwheel=plant.first_nonwheel,
    )
    ev = evaluate_terrain_1200hz(scene, full_stats, meta)
    if fault_reason is not None:
        ev["strict_pass"] = False
        ev["traversal_pass"] = False
        ev["fail_reason"] = fault_reason

    case_id = f"{scene}_nominal" if level == "nominal" else f"{scene}_{level}_s{seed}"
    lk = link.stats.summary()
    summary = dict(
        case_id=case_id,
        method=method,
        scene=scene,
        scene_group=("new_obstacle" if scene in OBSTACLE_SCENES else "existing_r11"),
        level=level,
        seed=int(seed),
        derived_seed=int(dr.derived_seed),
        oracle=False,
        dt_sub=float(plant.model.opt.timestep),
        physics_hz=int(round(1.0 / float(plant.model.opt.timestep))),
        nq=int(plant.model.nq),
        nu=int(plant.model.nu),
        n_substeps=int(n_sub),
        max_abs_xfrc_base=float(plant.max_abs_xfrc_base),
        max_abs_qfrc_applied=float(plant.max_abs_qfrc_applied),
        gravity_vec=[float(x) for x in plant.model.opt.gravity],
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
        mode_history=mode_history,
        mode_switches=max(0, len(mode_history) - 1),
        policy_latency_ms_p50=(float(np.percentile(rl_latencies_ms, 50)) if rl_latencies_ms else 0.0),
        policy_latency_ms_p95=(float(np.percentile(rl_latencies_ms, 95)) if rl_latencies_ms else 0.0),
        policy_latency_ms_max=(max(rl_latencies_ms) if rl_latencies_ms else 0.0),
        rl_mean_abs_action=(float(np.mean(rl_actions_abs)) if rl_actions_abs else 0.0),
        watchdog_triggered=bool(lk["watchdog_triggered"]),
        max_watchdog_state=int(lk["max_watchdog_state"]),
        j2s_drop_rate=round(float(lk["j2s_drop_rate"]), 4),
        dropped_wheel_pulses=int(sensors._dropped_pulses),
        wall_time_s=round(time.perf_counter() - t_wall0, 3),
        **ev,
    )
    return summary, raw_rows
