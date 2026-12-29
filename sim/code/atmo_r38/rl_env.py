"""Gymnasium RL environment for R38 strictly truth-free (oracle=false) residual control.

Features:
  - 10 Hz RL outer-loop residual over 50 Hz `OnboardBroadsideController` +
    300 Hz `OnboardEstimator` + 1200 Hz MuJoCo `ClimbPlant` (stock `pos_prop`, real gravity,
    zero base xfrc).
  - Strictly truth-free 37-D observation vector built ONLY from `EstimatorState` + internal
    FSM memory + known static wall angle `theta_deg` + previous action.
  - Per-worker MjModel caching pinned to a single `(theta_deg, corner_radius_m)` so each
    worker uses only ~2.8 GB RSS and resets in ~5 ms.
  - Strict train / val / test seed disjointness asserted at import time.
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import SIDE, SPIN
from atmo_r35.plant import ClimbPlant, DT_SUB, PHYSICS_HZ, SUBSTEPS
from atmo_r38.controller import ACT_DIM, OnboardBroadsideController, action_to_residual
from atmo_r38.estimator import EstimatorState, OnboardEstimator
from atmo_r38.sensors import (
    ClimbSensorBridge,
    dr_to_plant_params,
    make_r38_dr,
)

PHASE_LIST: tuple[str, ...] = (
    "GROUND_DRIVE",
    "PREP_TURN",
    "AIR_APPROACH",
    "SLOPE_ATTACH",
    "ATTACH_TRANSITION",
    "STEADY_CLIMB_10S",
)
PHASE_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(PHASE_LIST)}

OBS_DIM = 37
DECISION_HZ = 10
TICKS_PER_DECISION = 5  # 5 * 24 = 120 substeps = 0.10 s

# Strict disjoint seed splits
TRAIN_SEEDS: tuple[int, ...] = tuple(range(38000, 38200))
VAL_SEEDS: tuple[int, ...] = (38500, 38501, 38502, 38503)
TEST_SEEDS: tuple[int, ...] = (38900, 38901, 38902)

assert not (set(TRAIN_SEEDS) & set(VAL_SEEDS))
assert not (set(TRAIN_SEEDS) & set(TEST_SEEDS))
assert not (set(VAL_SEEDS) & set(TEST_SEEDS))

THETA_PRESETS: dict[float, dict[str, Any]] = {
    30.0: dict(corner_radius_m=1.0, climb_f_hi_N=28.5, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0, climb_swing_deg=(0.0, 0.0, 0.0, 0.0), dur_s=24.0),
    35.0: dict(corner_radius_m=1.1, climb_f_hi_N=29.5, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0, climb_swing_deg=(0.0, 0.0, 0.0, 0.0), dur_s=24.0),
    40.0: dict(corner_radius_m=1.2, climb_f_hi_N=30.0, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0, climb_swing_deg=(5.0, 0.0, 0.0, -5.0), dur_s=25.0),
}


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def build_obs_from_est(
    est: EstimatorState,
    ctrl: OnboardBroadsideController,
    prev_action: np.ndarray,
) -> np.ndarray:
    """Strictly truth-free 37-D observation vector for RL policy."""
    tilt = est.tilt_est_deg
    tilt_mean = float(np.mean(tilt))
    tilt_hl_diff = float(0.5 * (tilt[0] + tilt[3]) - 0.5 * (tilt[1] + tilt[2]))
    psi_err = _wrap_pi(est.psi_wall_est - math.radians(-90.0))

    vec = np.array(
        [
            (ctrl.theta_deg - 35.0) / 10.0,
            float(PHASE_TO_IDX.get(ctrl.phase, 0)) / float(len(PHASE_LIST) - 1),
            np.clip(ctrl.phase_elapsed_s / 15.0, 0.0, 1.5),
            1.0 if est.on_wall_est else 0.0,
            1.0 if est.on_floor_est else 0.0,
            np.clip(est.fn_wall_est / 60.0, -1.0, 2.0),
            np.clip(est.fz_floor_est / 60.0, -1.0, 2.0),
            np.clip((est.s_T_est - 1.80) / 1.5, -2.0, 2.0),
            np.clip((est.d_N_est - 0.43) / 0.3, -2.0, 3.0),
            np.clip(float(est.pos_est[1]) / 0.8, -2.0, 2.0),
            np.clip(est.v_T_est / 0.5, -2.0, 2.0),
            np.clip(est.v_N_est / 0.5, -2.0, 2.0),
            np.clip(est.v_S_est / 0.5, -2.0, 2.0),
            np.clip(psi_err / 0.35, -3.0, 3.0),
            np.clip(est.omega_N_est / 1.5, -2.5, 2.5),
            np.clip(est.roll_est / 0.6, -2.5, 2.5),
            np.clip(est.pitch_est / 0.8, -2.5, 2.5),
            np.clip(float(est.omega_b_est[0]) / 2.0, -2.5, 2.5),
            np.clip(float(est.omega_b_est[1]) / 2.0, -2.5, 2.5),
            np.clip(float(est.omega_b_est[2]) / 2.0, -2.5, 2.5),
            np.clip(float(est.sf_b_est[0]) / 12.0, -2.5, 2.5),
            np.clip(float(est.sf_b_est[1]) / 12.0, -2.5, 2.5),
            np.clip(float(est.sf_b_est[2]) / 12.0, -2.5, 2.5),
            np.clip((tilt_mean - 60.0) / 30.0, -2.0, 1.5),
            np.clip(tilt_hl_diff / 40.0, -2.0, 2.0),
            np.clip(float(est.prop_est_rad_s[0]) / 1600.0, 0.0, 1.2),
            np.clip(float(est.prop_est_rad_s[3]) / 1600.0, 0.0, 1.2),
            np.clip((est.flight_V_est - 14.5) / 3.0, -2.5, 1.5),
            np.clip(est.dV_dt_est / 5.0, -2.5, 2.5),
            np.clip(est.flight_A_est / 80.0, 0.0, 2.5),
            np.clip((est.ground_V_est - 14.5) / 3.0, -2.5, 1.5),
        ],
        dtype=np.float32,
    )
    pa = np.clip(np.asarray(prev_action, dtype=np.float32), -1.0, 1.0)
    obs = np.concatenate([vec, pa], axis=0)
    assert obs.shape == (OBS_DIM,), f"Expected ({OBS_DIM},), got {obs.shape}"
    return np.nan_to_num(obs, nan=0.0, posinf=3.0, neginf=-3.0)


class R38BroadsideRLEnv(gym.Env):
    """Single-slope cached 1200 Hz MuJoCo Gymnasium env for truth-free residual PPO."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        theta_deg: float = 30.0,
        seed_pool: tuple[int, ...] = TRAIN_SEEDS,
        level_probs: dict[str, float] | None = None,
        max_dur_s: float = 24.0,
        rng_seed: int = 0,
        rl_only_climb_rollout: bool = False,
    ):
        super().__init__()
        self.theta_deg = float(theta_deg)
        preset = THETA_PRESETS[self.theta_deg]
        self.corner_radius_m = float(preset["corner_radius_m"])
        self.preset = preset
        self.seed_pool = tuple(int(s) for s in seed_pool)
        self.level_probs = level_probs or {"nominal": 0.20, "mild": 0.40, "harsh": 0.40}
        self._levels = list(self.level_probs.keys())
        probs = np.array([self.level_probs[k] for k in self._levels], dtype=float)
        self._probs = probs / probs.sum()
        self.max_dur_s = float(max_dur_s)
        self.rl_only_climb_rollout = bool(rl_only_climb_rollout)
        self._rng = np.random.default_rng(rng_seed)

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)

        # Build ONE cached ClimbPlant for this worker's fixed slope angle
        nom_dr = make_r38_dr("nominal", seed=0, theta_deg=self.theta_deg)
        self.plant = ClimbPlant(
            theta_deg=self.theta_deg,
            prop_mode="pos_prop",
            orientation="belly",
            eta_rev=1.0,
            alpha_init_deg=(90.0, 90.0, 90.0, 90.0),
            swing_init_deg=(0.0, 0.0, 0.0, 0.0),
            init_yaw_deg=0.0,
            soc_init=1.0,
            ground_start=True,
            ground_x0_m=1.60,
            corner_radius_m=self.corner_radius_m,
            wall_half_len=14.0,
            gravity_proxy=False,
            params=dr_to_plant_params(nom_dr),
            record_history=False,
            early_stop=False,
        )
        m = self.plant.model
        self._base_mass = m.body_mass.copy()
        self._base_inertia = m.body_inertia.copy()
        self._base_ipos = m.body_ipos.copy()
        self._base_friction = m.geom_friction.copy()

        self.bridge: ClimbSensorBridge | None = None
        self.estimator: OnboardEstimator | None = None
        self.ctrl: OnboardBroadsideController | None = None
        self._cur_est: EstimatorState | None = None
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._strict_cur_steps = 0
        self._strict_best_steps = 0
        self._total_nw = 0
        self._dr_level = "nominal"
        self._dr_seed = 0

    def _apply_dr(self, dr) -> None:
        m = self.plant.model
        self.plant.params.update(dr_to_plant_params(dr))
        m.body_mass[:] = self._base_mass * float(dr.mass_scale)
        m.body_inertia[:] = self._base_inertia * float(dr.inertia_scale)
        m.body_ipos[:] = self._base_ipos
        if dr.level != "nominal":
            com_off = np.clip(np.asarray(dr.com_offset_m, dtype=float), -0.008, 0.008)
            m.body_ipos[self.plant.base] = self._base_ipos[self.plant.base] + com_off
        m.geom_friction[:] = self._base_friction
        m.geom_friction[:, 0] *= float(dr.mu_scale)
        mj.mj_resetData(m, self.plant.data)
        mj.mj_setConst(m, self.plant.data)
        self.plant.soc_init = float(dr.flight_soc)
        self.plant.reset()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opts = options or {}
        level = str(opts.get("level", self._rng.choice(self._levels, p=self._probs)))
        dr_seed = int(opts.get("dr_seed", self._rng.choice(self.seed_pool)))
        soc_ov = opts.get("soc_override")
        mass_ov = opts.get("mass_scale_override")
        fric_ov = opts.get("friction_scale_override")

        dr = make_r38_dr(
            level=level,
            seed=dr_seed,
            theta_deg=self.theta_deg,
            soc_override=soc_ov,
            mass_scale_override=mass_ov,
            friction_scale_override=fric_ov,
        )
        self._dr_level = level
        self._dr_seed = dr_seed
        self._apply_dr(dr)

        self.bridge = ClimbSensorBridge(dr)
        frame0 = self.bridge.reset(self.plant)
        self.estimator = OnboardEstimator(
            theta_deg=self.theta_deg,
            mass_nom_kg=6.2808,
            init_pos_m=(1.60, 0.0, float(self.plant.pos0[2])),
        )
        self._cur_est = self.estimator.update(frame0)
        self.ctrl = OnboardBroadsideController(
            theta_deg=self.theta_deg,
            corner_radius_m=self.corner_radius_m,
            climb_f_hi_N=float(self.preset["climb_f_hi_N"]),
            climb_alpha_hi_deg=float(self.preset["climb_alpha_hi_deg"]),
            climb_alpha_lo_deg=float(self.preset["climb_alpha_lo_deg"]),
            climb_swing_deg=self.preset["climb_swing_deg"],
            mass_nom_kg=6.2808,
        )
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self._strict_cur_steps = 0
        self._strict_best_steps = 0
        self._total_nw = 0
        if self.rl_only_climb_rollout:
            # Advance continuously from ground start using the truth-free base controller
            # until entering STEADY_CLIMB_10S so EVERY PPO transition acts on the wall climb!
            p = self.plant
            max_pre_ticks = int(round(12.0 / 0.02))
            for _ in range(max_pre_ticks):
                if self.ctrl.phase in ("ATTACH_TRANSITION", "STEADY_CLIMB_10S"):
                    break
                cmd = self.ctrl.command_from_est(self._cur_est)
                p.touch[:] = False
                for s in range(SUBSTEPS):
                    p._control(cmd)
                    p._aero()
                    p._limits()
                    mj.mj_step(p.model, p.data)
                    p._ledger()
                    p.steps += 1
                    self.bridge.accumulate_substep(p)
                    _, _, has_g, has_nw = p._contacts(record_events=True)
                    if has_nw:
                        self._total_nw += 1
                    if (s + 1) % 4 == 0:
                        frame = self.bridge.sample_frame(p)
                        self._cur_est = self.estimator.update(frame)
                mj.mj_forward(p.model, p.data)
                p.i += 1
        obs = build_obs_from_est(self._cur_est, self.ctrl, self._prev_action)
        return obs, {"theta_deg": self.theta_deg, "level": level, "dr_seed": dr_seed}

    def step(self, action: np.ndarray):
        assert self.bridge is not None and self.estimator is not None and self.ctrl is not None and self._cur_est is not None
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        # Only let residual actuate during attach-transition/steady-climb so transit stays rock-solid
        if self.ctrl.phase in ("ATTACH_TRANSITION", "STEADY_CLIMB_10S"):
            self.ctrl.set_residual(action_to_residual(a))
        else:
            self.ctrl.set_residual(None)

        p = self.plant
        fault = False
        nw_step = 0
        strict_frac_cnt = 0
        gt10_frac_cnt = 0
        min_l_step = 999.0
        min_fV_step = 99.0
        max_esc_step = 0.0
        max_psi_err_step = 0.0
        max_vS_step = 0.0
        ds_step = 0.0
        s0 = float(np.dot(p.data.qpos[:3] - p.wall_origin, p.T))

        try:
            for _ in range(TICKS_PER_DECISION):
                cmd = self.ctrl.command_from_est(self._cur_est)
                p.touch[:] = False
                for s in range(SUBSTEPS):
                    p._control(cmd)
                    p._aero()
                    p._limits()
                    mj.mj_step(p.model, p.data)
                    p._ledger()
                    p.steps += 1
                    self.bridge.accumulate_substep(p)
                    _, _, has_g, has_nw = p._contacts(record_events=True)
                    if has_nw:
                        nw_step += 1
                    wmin = float(np.min(p.wall_load))
                    vT = float(np.dot(p.data.qvel[:3], p.T))
                    if wmin < min_l_step:
                        min_l_step = wmin
                    if wmin > 0.0 and vT > 0.0 and (not has_g) and (not has_nw):
                        strict_frac_cnt += 1
                        self._strict_cur_steps += 1
                        if self._strict_cur_steps > self._strict_best_steps:
                            self._strict_best_steps = self._strict_cur_steps
                        if wmin > 1.0:
                            gt10_frac_cnt += 1
                    else:
                        self._strict_cur_steps = 0
                    fV = float(p.power["flight"]["V"])
                    eA = float(np.max(p.esc_A))
                    if fV < min_fV_step:
                        min_fV_step = fV
                    if eA > max_esc_step:
                        max_esc_step = eA
                    if (s + 1) % 4 == 0:
                        frame = self.bridge.sample_frame(p)
                        self._cur_est = self.estimator.update(frame)
                mj.mj_forward(p.model, p.data)
                p.i += 1
                if p.data.warning.number.any() or not np.isfinite(p.data.qpos).all():
                    raise FloatingPointError("unstable plant")
            s1 = float(np.dot(p.data.qpos[:3] - p.wall_origin, p.T))
            ds_step = s1 - s0
            max_psi_err_step = abs(_wrap_pi(self._cur_est.psi_wall_est - math.radians(-90.0)))
            max_vS_step = abs(self._cur_est.v_S_est)
        except FloatingPointError:
            fault = True

        self._total_nw += nw_step
        t_now = float(p.steps * DT_SUB)
        obs = build_obs_from_est(self._cur_est, self.ctrl, a)

        # Physics-grounded reward (ONLY in training loop, never in obs)
        n_sub_dec = float(TICKS_PER_DECISION * SUBSTEPS)
        frac_strict = strict_frac_cnt / n_sub_dec
        frac_gt10 = gt10_frac_cnt / n_sub_dec
        reward = 0.0
        if self.ctrl.phase in ("ATTACH_TRANSITION", "STEADY_CLIMB_10S"):
            reward += 0.80 * frac_strict + 0.30 * frac_gt10
            if frac_strict > 0.5:
                reward += 0.04 * min(max(0.0, min_l_step), 6.0)
                reward += 1.5 * float(np.clip(ds_step, -0.02, 0.05))
            else:
                reward -= 0.45
            reward -= 0.35 * (max_psi_err_step ** 2)
            reward -= 0.25 * (max_vS_step ** 2)
        if nw_step > 0:
            reward -= min(2.0, 0.04 * nw_step + 0.40)
        if min_fV_step < 12.2:
            reward -= 0.35 * (12.2 - min_fV_step)
        if max_esc_step > 68.0:
            reward -= 0.04 * (max_esc_step - 68.0)

        # Smoothness & conservative deviation from baseline
        da = a - self._prev_action
        if self.ctrl.phase in ("SLOPE_ATTACH", "ATTACH_TRANSITION", "STEADY_CLIMB_10S"):
            reward -= 0.08 * float(np.dot(da, da))
            reward -= 0.02 * float(np.dot(a, a))
        else:
            reward -= 0.01 * float(np.dot(a, a))
        self._prev_action = a.copy()

        # Termination checks
        R = p.data.xmat[p.base].reshape(3, 3) if not fault else np.eye(3)
        z_up = float(R[2, 2])
        flipped = (not fault) and (z_up < 0.20)
        far_off = (not fault) and (abs(float(p.data.qpos[1])) > 3.0)
        terminated = False
        truncated = t_now >= self.max_dur_s - 1e-6

        if fault or flipped or far_off:
            reward -= 15.0
            terminated = True
        elif truncated:
            strict_s = float(self._strict_best_steps / PHYSICS_HZ)
            if strict_s >= 10.0 and self._total_nw == 0:
                reward += 10.0 + min(4.0, 0.5 * (strict_s - 10.0))
            elif strict_s >= 10.0:
                reward += 5.0

        info: dict[str, Any] = {}
        if terminated or truncated:
            info = {
                "theta_deg": self.theta_deg,
                "level": self._dr_level,
                "dr_seed": self._dr_seed,
                "strict_4w_up_ng_nw_s": float(self._strict_best_steps / PHYSICS_HZ),
                "total_nw_steps": int(self._total_nw),
                "pass_10s": bool((self._strict_best_steps / PHYSICS_HZ) >= 10.0 and self._total_nw == 0),
                "fault": bool(fault or flipped or far_off),
            }
        return obs, float(0.1 * reward), terminated, truncated, info
