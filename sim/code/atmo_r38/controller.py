"""R38 strictly truth-free onboard controller (oracle=false) with bounded residual RL hook.

Key design:
  - Identical 6-phase continuous mission structure as R37:
      GROUND_DRIVE -> PREP_TURN -> AIR_APPROACH -> SLOPE_ATTACH ->
      ATTACH_TRANSITION -> STEADY_CLIMB_10S
  - `self.oracle = False`, `self.oracle_signals = []`.
  - Reads ONLY `EstimatorState` (derived exclusively from `AvionicsSensorFrame` + static
    known wall geometry prior). NEVER receives `plant`, `qpos`, `qvel`, `xmat`, `wall_load`,
    or `floor_contact`.
  - Supports zero-centered bounded 6-D residual action injection (`residual=None` or zeros
    produces the exact `oracle_false_base` baseline).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from atmo_r35.plant import WHEEL_MAX_RAD_S, thrust_to_prop_cmd
from atmo_r35.scene import WALL_ORIGIN, wall_frame
from atmo_r38.estimator import EstimatorState

NEUTRAL_RESIDUAL: dict[str, float] = {
    "d_f_hi_N": 0.0,
    "d_f_diff_N": 0.0,
    "d_alpha_hi_deg": 0.0,
    "d_alpha_lo_deg": 0.0,
    "d_w_s": 0.0,
    "d_steer": 0.0,
}

ACT_DIM = 6


def action_to_residual(action: np.ndarray) -> dict[str, float]:
    """Map normalized RL action in [-1, 1]^6 -> bounded smooth physical residuals (0 -> neutral)."""
    a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    return {
        "d_f_hi_N": float(3.5 * a[0] + 0.5 * max(0.0, float(a[0]))),  # [-3.5, +4.0] N thrust trim
        "d_f_diff_N": float(2.5 * a[1]),       # +/- 2.5 N high-side yaw differential trim
        "d_alpha_hi_deg": float(2.5 * a[2]),   # +/- 2.5 deg high-side tilt trim (clamped <= 90)
        "d_alpha_lo_deg": float(3.0 * a[3]),   # +/- 3.0 deg low-side tilt trim (clamped <= 90)
        "d_w_s": float(0.5 * a[4]),            # +/- 0.5 rad/s lateral slip wheel trim
        "d_steer": float(0.6 * a[5]),          # +/- 0.6 rad/s yaw steering wheel trim
    }


def _slew(prev: np.ndarray | None, target: np.ndarray, max_delta: float) -> np.ndarray:
    tgt = np.asarray(target, dtype=float)
    if prev is None:
        return tgt.copy()
    return prev + np.clip(tgt - prev, -max_delta, max_delta)


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class OnboardBroadsideController:
    """Strictly truth-free (oracle=false) broadside continuous climb controller."""

    def __init__(
        self,
        theta_deg: float = 30.0,
        corner_radius_m: float = 1.0,
        drive_stop_x: float = 2.65,
        target_land_s_T: float = 1.80,
        climb_f_hi_N: float = 28.5,
        climb_alpha_hi_deg: float = 88.0,
        climb_alpha_lo_deg: float = 90.0,
        climb_swing_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        mass_nom_kg: float = 6.2808,
        yaw_kp: float = 22.0,
        yaw_ki: float = 28.0,
        yaw_kd: float = 4.5,
    ):
        self.theta_deg = float(theta_deg)
        self.th_rad = math.radians(self.theta_deg)
        self.corner_radius_m = float(corner_radius_m)
        self.drive_stop_x = float(drive_stop_x)
        self.target_land_s_T = float(target_land_s_T)
        self.climb_f_hi_N = float(climb_f_hi_N)
        self.climb_alpha_hi_deg = float(climb_alpha_hi_deg)
        self.climb_alpha_lo_deg = float(climb_alpha_lo_deg)
        self.climb_swing_deg = np.asarray(climb_swing_deg, dtype=float)
        self.mass_nom_kg = float(mass_nom_kg)
        self.yaw_kp = float(yaw_kp)
        self.yaw_ki = float(yaw_ki)
        self.yaw_kd = float(yaw_kd)
        self._ccw_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)

        # Static known wall geometry prior (no hidden DR, no truth)
        self.T, self.N, _, _ = wall_frame(self.theta_deg, gravity_proxy=False)
        self.S = np.cross(self.N, self.T)
        self.wall_origin = WALL_ORIGIN.copy()

        # Explicit oracle=False contract
        self.oracle = False
        self.oracle_signals: list[str] = []
        self.reset()

    def reset(self) -> None:
        self.phase = "GROUND_DRIVE"
        self._phase_t0 = 0.0
        self._prev_f: np.ndarray | None = None
        self._prev_tilt: np.ndarray | None = None
        self._blend_f0: np.ndarray | None = None
        self._blend_tilt0: np.ndarray | None = None
        self._int_psi = 0.0
        self._turn_ok_s = 0.0
        self._hover_ok_s = 0.0
        self._prev_t: float | None = None
        self._residual = dict(NEUTRAL_RESIDUAL)
        self.land_t: float | None = None

    def set_residual(self, residual: dict[str, float] | None, *, lpf_alpha: float = 0.25) -> None:
        """Apply bounded residual with gentle 1st-order LPF (eliminates 10 Hz exploration chatter)."""
        if residual is None:
            for k in NEUTRAL_RESIDUAL:
                self._residual[k] = (1.0 - lpf_alpha) * self._residual[k]
                if abs(self._residual[k]) < 1e-6:
                    self._residual[k] = 0.0
        else:
            for k in NEUTRAL_RESIDUAL:
                tgt = float(residual.get(k, 0.0))
                self._residual[k] = (1.0 - lpf_alpha) * self._residual[k] + lpf_alpha * tgt

    @property
    def phase_elapsed_s(self) -> float:
        return 0.0 if self._prev_t is None else max(0.0, self._prev_t - self._phase_t0)

    def _enter(self, name: str, t: float) -> None:
        self.phase = name
        self._phase_t0 = t
        self._turn_ok_s = 0.0
        self._hover_ok_s = 0.0

    def _cmd(self, tilt_tgt, swing_tgt, w_cmd, f_tgt, min_tilt=0.0, slew_f=6.0, slew_t=6.0) -> dict[str, Any]:
        f_tgt = np.clip(np.asarray(f_tgt, float), 0.0, 42.0)
        tilt_tgt = np.clip(np.asarray(tilt_tgt, float), min_tilt, 90.0)
        f_cmd = _slew(self._prev_f, f_tgt, slew_f)
        t_cmd = _slew(self._prev_tilt, tilt_tgt, slew_t)
        self._prev_f = f_cmd.copy()
        self._prev_tilt = t_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=1.0, allow_reverse=False)
        return dict(
            tilt_deg=t_cmd.tolist(),
            swing_deg=np.clip(swing_tgt, -5.0, 5.0).tolist(),
            wheel_rad_s=np.clip(w_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S).tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )

    def _so3_quad_cmd(self, R_des, R, w_body, a_vec, min_F=16.0, max_F=108.0) -> np.ndarray:
        R_err = 0.5 * (R_des.T @ R - R.T @ R_des)
        e_rot = np.array([R_err[2, 1], R_err[0, 2], R_err[1, 0]], float)
        tau_x = float(np.clip(-(14.0 * e_rot[0] + 4.5 * w_body[0]), -9.0, 9.0))
        tau_y = float(np.clip(-(14.0 * e_rot[1] + 4.5 * w_body[1]), -9.0, 9.0))
        tau_z = float(np.clip(-(12.0 * e_rot[2] + 4.0 * w_body[2]), -7.0, 7.0))
        F_tot = float(np.clip(self.mass_nom_kg * float(np.dot(a_vec, R[:, 2])), min_F, max_F))
        f0 = 0.25 * F_tot
        return np.array([
            f0 + 0.5 * tau_x - 0.5 * tau_y - 0.5 * tau_z,
            f0 - 0.5 * tau_x - 0.5 * tau_y + 0.5 * tau_z,
            f0 - 0.5 * tau_x + 0.5 * tau_y - 0.5 * tau_z,
            f0 + 0.5 * tau_x + 0.5 * tau_y + 0.5 * tau_z,
        ], dtype=float)

    def command_from_est(self, est: EstimatorState) -> dict[str, Any]:
        """Compute actuator command solely from truth-free `EstimatorState`."""
        t = float(est.t_s)
        dt = 0.02 if self._prev_t is None else float(np.clip(t - self._prev_t, 0.001, 0.05))
        self._prev_t = t

        pos = est.pos_est
        vel = est.vel_est
        x, y = float(pos[0]), float(pos[1])
        vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
        s_T = float(est.s_T_est)
        d_N = float(est.d_N_est)
        R = est.R_est
        w_body = est.omega_b_est
        w_world = est.omega_w_est
        yaw = float(est.yaw_est)
        res = self._residual

        # 1. GROUND_DRIVE: wheel drive at psi=0 deg (alpha=90 deg, props off)
        if self.phase == "GROUND_DRIVE":
            steer = float(np.clip(3.0 * yaw + 0.6 * w_world[2], -1.5, 1.5))
            dist = self.drive_stop_x - x
            rate = 5.5 if dist > 0.35 else max(0.0, 5.5 * dist / 0.35)
            if dist <= 0.05 or (x >= self.drive_stop_x - 0.15 and abs(vx) < 0.12) or (t - self._phase_t0) >= 3.2:
                self._enter("PREP_TURN", t)
            return self._cmd([90.0] * 4, [0.0] * 4, [rate + steer, rate - steer, rate - steer, rate + steer], [0.0] * 4, min_tilt=26.0)

        # 2. PREP_TURN: keep tilt at 60 deg with smooth thrust ramp (generous servo ground clearance)
        if self.phase == "PREP_TURN":
            err = _wrap_pi(yaw - math.radians(-90.0))
            wz = float(w_world[2])
            df = float(np.clip(-(28.0 * err + 6.0 * wz), -16.0, 16.0))
            f_tgt = np.clip(18.5 + df * self._ccw_sign, 0.0, 34.0)
            steer = float(np.clip(4.0 * err + 1.0 * wz, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S))
            if abs(math.degrees(err)) <= 4.5 and abs(wz) <= 0.45:
                self._turn_ok_s += dt
            else:
                self._turn_ok_s = max(0.0, self._turn_ok_s - dt)
            if ((t - self._phase_t0) >= 0.32 and self._turn_ok_s >= 0.04) or (t - self._phase_t0) >= 2.6:
                self._enter("AIR_APPROACH", t)
            return self._cmd([60.0] * 4, [0.0] * 4, [steer, -steer, -steer, steer], f_tgt, min_tilt=48.0, slew_f=4.0)

        # 3. AIR_APPROACH: first fold tilt cleanly to 0 deg at hover-balance thrust (17.5 N/rotor)
        #    so neither oblique kick nor belly touch occurs, then full SO(3) flight to target_land_s_T.
        if self.phase == "AIR_APPROACH":
            max_tilt_now = float(np.max(np.abs(est.tilt_est_deg)))
            if (t - self._phase_t0) < 0.24 and max_tilt_now > 12.0:
                return self._cmd([0.0] * 4, [0.0] * 4, [0.0] * 4, [17.5] * 4, min_tilt=0.0, slew_f=6.0, slew_t=10.0)
            s_err = self.target_land_s_T - s_T
            speed = float(np.linalg.norm(vel))
            d_N_tgt = 0.422 + (0.14 if (abs(s_err) < 0.30 and speed < 0.65) else 0.32)
            target_p = self.wall_origin + self.target_land_s_T * self.T + d_N_tgt * self.N
            ep = target_p - pos
            ax_des = float(np.clip(2.4 * ep[0] - 2.9 * vx, -4.5, 4.5))
            ay_des = float(np.clip(2.4 * ep[1] - 2.9 * vy, -3.5, 3.5))
            az_des = float(np.clip(7.0 * ep[2] - 4.6 * vz + 9.81, 3.5, 16.5))
            a_vec = np.array([ax_des, ay_des, az_des], float)
            z_des = a_vec / max(1e-6, float(np.linalg.norm(a_vec)))
            x_ref = np.array([0.0, -1.0, 0.0], float)
            y_des = np.cross(z_des, x_ref)
            y_des /= max(1e-6, float(np.linalg.norm(y_des)))
            x_des = np.cross(y_des, z_des)
            R_des = np.column_stack([x_des, y_des, z_des])
            f_tgt = self._so3_quad_cmd(R_des, R, w_body, a_vec)

            if abs(s_err) < 0.25 and abs(y) < 0.25 and abs(d_N - (0.422 + 0.14)) < 0.12 and speed < 0.45:
                self._hover_ok_s += dt
            else:
                self._hover_ok_s = max(0.0, self._hover_ok_s - dt)
            if self._hover_ok_s >= 0.06 or (t - self._phase_t0) >= 6.0:
                self._blend_f0 = self._prev_f.copy() if self._prev_f is not None else f_tgt.copy()
                self._blend_tilt0 = self._prev_tilt.copy() if self._prev_tilt is not None else np.zeros(4)
                self.land_t = t
                self._enter("SLOPE_ATTACH", t)
            return self._cmd([0.0] * 4, [0.0] * 4, [0.0] * 4, f_tgt, min_tilt=0.0)

        # 4. SLOPE_ATTACH: rotate cleanly onto R_wall while deploying wheels first (sensor-only contact check!)
        if self.phase == "SLOPE_ATTACH":
            R_wall = np.column_stack([-self.S, self.T, self.N])
            dt_p = t - self._phase_t0
            u_fold = _smoothstep(dt_p / 0.30)
            a_hi_t = float(np.clip(self.climb_alpha_hi_deg + res["d_alpha_hi_deg"], 80.0, 90.0))
            a_lo_t = float(np.clip(self.climb_alpha_lo_deg + res["d_alpha_lo_deg"], 78.0, 90.0))
            tilt_tgt = (1.0 - u_fold) * np.full(4, 32.0) + u_fold * np.array([a_hi_t, a_lo_t, a_lo_t, a_hi_t], float)
            err_psi = _wrap_pi(est.psi_wall_est - math.radians(-90.0))
            omega_N = float(est.omega_N_est)
            dy_air = float(np.clip(8.0 * err_psi + 2.5 * omega_N, -5.0, 5.0))
            f_attach = self._so3_quad_cmd(R_wall, R, w_body, (9.81 * math.cos(self.th_rad) - 2.5) * self.N, min_F=16.0, max_F=62.0)
            f_hi_base = float(np.clip(self.climb_f_hi_N + res["d_f_hi_N"], 18.0, 42.0))
            f_climb = np.array([f_hi_base - dy_air, 0.0, 0.0, f_hi_base + dy_air], float)
            u_f = _smoothstep((dt_p - 0.10) / 0.30)
            f_tgt = (1.0 - u_f) * f_attach + u_f * f_climb
            # Strictly truth-free attach confirmation (specific-force balance + geometry, NO wall_load!)
            if (dt_p >= 0.28 and est.on_wall_est and not est.on_floor_est) or dt_p >= 0.52:
                self._blend_f0 = self._prev_f.copy() if self._prev_f is not None else f_climb.copy()
                self._blend_tilt0 = self._prev_tilt.copy() if self._prev_tilt is not None else tilt_tgt.copy()
                self._enter("ATTACH_TRANSITION", t)
            return self._cmd(tilt_tgt, self.climb_swing_deg * u_fold, [0.0] * 4, f_tgt, min_tilt=28.0, slew_f=12.0, slew_t=15.0)

        # 5. ATTACH_TRANSITION & 6. STEADY_CLIMB_10S (truth-free PID + bounded RL residual!)
        err_psi = _wrap_pi(est.psi_wall_est - math.radians(-90.0))
        omega_N = float(est.omega_N_est)
        v_S = float(est.v_S_est)
        self._int_psi = float(np.clip(self._int_psi + err_psi * dt, -0.5, 0.5))
        dy = float(np.clip(self.yaw_kp * err_psi + self.yaw_ki * self._int_psi + self.yaw_kd * omega_N + res["d_f_diff_N"], -9.5, 9.5))
        f_hi = float(np.clip(self.climb_f_hi_N + res["d_f_hi_N"], 18.0, 42.0))
        a_hi = float(np.clip(self.climb_alpha_hi_deg + res["d_alpha_hi_deg"], 80.0, 90.0))
        a_lo = float(np.clip(self.climb_alpha_lo_deg + res["d_alpha_lo_deg"], 78.0, 90.0))
        f_steady = np.array([f_hi - dy, 0.0, 0.0, f_hi + dy], float)
        tilt_steady = np.array([a_hi, a_lo, a_lo, a_hi], float)
        steer = float(np.clip(2.0 * err_psi + 0.5 * omega_N + res["d_steer"], -2.2, 2.2))
        w_s = float(np.clip(1.5 * v_S + res["d_w_s"], -1.2, 1.2))

        if self.phase == "ATTACH_TRANSITION":
            u = _smoothstep((t - self._phase_t0) / 0.35)
            f_tgt = (1.0 - u) * self._blend_f0 + u * f_steady
            tilt_tgt = (1.0 - u) * self._blend_tilt0 + u * tilt_steady
            if u >= 1.0:
                self._enter("STEADY_CLIMB_10S", t)
            return self._cmd(tilt_tgt, self.climb_swing_deg, [w_s - steer, w_s + steer, w_s + steer, w_s - steer], f_tgt, min_tilt=28.0, slew_f=12.0, slew_t=12.0)

        return self._cmd(tilt_steady, self.climb_swing_deg, [w_s - steer, w_s + steer, w_s + steer, w_s - steer], f_steady, min_tilt=28.0)


def run_onboard_episode(
    plant,
    bridge,
    estimator: OnboardEstimator,
    ctrl: OnboardBroadsideController,
    duration_s: float,
    *,
    policy=None,
    obs_builder=None,
    decision_every_ticks: int = 5,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any], list[dict[str, Any]]]:
    """Run a 1200 Hz closed-loop episode with strictly separated physics/sensor/control boundary.

    - Physics advances 1200 Hz substeps (`SUBSTEPS=24` per 50 Hz control tick).
    - `bridge.accumulate_substep(plant)` runs per 1200 Hz substep (physics side).
    - `bridge.sample_frame(plant)` runs every 4 substeps (300 Hz STM32 rate) to feed `estimator.update(frame)`.
    - `ctrl.command_from_est(est)` runs every 24 substeps (50 Hz Jetson rate) — ZERO access to `plant`!
    - Optional RL `policy` runs every `decision_every_ticks` control ticks (10 Hz) on truth-free obs.
    """
    from atmo_r35.plant import DT_CTRL, DT_SUB, PHYSICS_HZ, SUBSTEPS

    frame0 = bridge.reset(plant)
    est = estimator.update(frame0)
    ctrl.reset()

    n_ticks = int(round(float(duration_s) / DT_CTRL))
    phase_trace: list[dict[str, Any]] = []
    last_phase = None
    error: str | None = None
    prev_action = np.zeros(ACT_DIM, dtype=np.float32)
    rl_latencies_ms: list[float] = []
    rl_abs_actions: list[float] = []

    import time
    import mujoco as mj
    from atmo_r11.hw2.physics import SIDE, SPIN
    for tick in range(n_ticks):
        ph = ctrl.phase
        if ph != last_phase:
            phase_trace.append(dict(t_s=round(float(plant.steps * DT_SUB), 4), phase=str(ph)))
            last_phase = ph

        try:
            # Optional 10 Hz residual RL inference (strictly truth-free observation, gated to climb phases)
            if policy is not None and obs_builder is not None and (tick % decision_every_ticks == 0):
                if ctrl.phase in ("ATTACH_TRANSITION", "STEADY_CLIMB_10S"):
                    obs = obs_builder(est, ctrl, prev_action)
                    t0_ns = time.perf_counter_ns()
                    act, _ = policy.predict(obs, deterministic=True)
                    rl_latencies_ms.append((time.perf_counter_ns() - t0_ns) * 1e-6)
                    act = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
                    prev_action = act
                    rl_abs_actions.append(float(np.mean(np.abs(act))))
                    ctrl.set_residual(action_to_residual(act))
                else:
                    ctrl.set_residual(None)

            cmd = ctrl.command_from_est(est)

            # Advance 24 physics substeps (300 Hz sensor sampling every 4 substeps)
            plant.touch[:] = False
            for s in range(SUBSTEPS):
                plant._control(cmd)
                plant._aero()
                plant._limits()
                mj.mj_step(plant.model, plant.data)
                plant._ledger()
                plant.steps += 1
                bridge.accumulate_substep(plant)

                # Record exact 1200 Hz history matching ClimbPlant.step_direct
                fn_wall, ft_wall, has_ground, has_nonwheel = plant._contacts(record_events=True)
                d = plant.data
                pos = d.qpos[:3]
                vel = d.qvel[:3]
                com = d.subtree_com[plant.base]
                head_err, roll_err = plant.attitude_errors()
                s_delta = plant.signed_delta_deg()
                t_s = plant.steps * DT_SUB
                s_T = float(np.dot(pos - plant.wall_origin, plant.T))
                s_com = float(np.dot(com - plant.wall_origin, plant.T))
                z_com_phys = float(com[2])
                max_m_A = float(np.max(plant.motor_A))
                max_e_A = float(np.max(plant.esc_A))
                f_V = float(plant.power["flight"]["V"])
                g_V = float(plant.power["ground"]["V"])
                tilt_now = -SIDE * np.rad2deg(d.qpos[plant.q[0]])

                if plant.record_history and plant._idx < plant.max_substeps:
                    k = plant._idx
                    b = plant._buf
                    b["t"][k] = t_s
                    b["pos"][k] = pos
                    b["s_T"][k] = s_T
                    b["s_com"][k] = s_com
                    b["z_base"][k] = float(pos[2])
                    b["z_com"][k] = z_com_phys
                    b["y_base"][k] = float(pos[1])
                    b["v_T"][k] = float(np.dot(vel, plant.T))
                    b["v_N"][k] = float(np.dot(vel, plant.N))
                    b["head_err_deg"][k] = head_err
                    b["max_roll_err_deg"][k] = roll_err
                    b["signed_delta_deg"][k] = s_delta
                    b["wheel_loads"][k] = plant.load
                    b["wall_loads"][k] = plant.wall_load
                    b["ground_contact"][k] = has_ground
                    b["nonwheel_contact"][k] = has_nonwheel
                    b["fn_wall_N"][k] = fn_wall
                    b["ft_wall_N"][k] = ft_wall
                    b["thrust_N"][k] = plant.force
                    b["prop_rad_s"][k] = SPIN * d.qvel[plant.v[3]]
                    b["tilt_deg"][k] = tilt_now
                    b["tilt_tau_Nm"][k] = -SIDE * d.actuator_force[::4]
                    b["swing_deg"][k] = np.rad2deg(d.qpos[plant.q[1]])
                    b["wheel_rad_s"][k] = SIDE * d.qvel[plant.v[2]]
                    b["wheel_tau_Nm"][k] = SIDE * d.actuator_force[2::4]
                    b["flight_V"][k] = f_V
                    b["flight_A"][k] = float(plant.power["flight"]["A"])
                    b["flight_Wh"][k] = float(plant.power["flight"]["Wh"])
                    b["ground_V"][k] = g_V
                    b["ground_A"][k] = float(plant.power["ground"]["A"])
                    b["ground_Wh"][k] = float(plant.power["ground"]["Wh"])
                    b["max_motor_A"][k] = max_m_A
                    b["max_esc_A"][k] = max_e_A
                    plant._idx = k + 1

                lmin = float(np.min(plant.load))
                if lmin < plant.min_wheel_N:
                    plant.min_wheel_N = lmin

                plant.observer.update(
                    t_s, s_T, s_com, z_com_phys, float(pos[1]), float(np.dot(vel, plant.T)),
                    head_err, roll_err, s_delta, plant.wall_load, has_ground, has_nonwheel,
                    fn_wall, ft_wall, plant.force, tilt_now, max_m_A, max_e_A, f_V, g_V,
                )

                # 300 Hz sensor sampling -> onboard estimator update
                if (s + 1) % 4 == 0:
                    frame = bridge.sample_frame(plant)
                    est = estimator.update(frame)

            mj.mj_forward(plant.model, plant.data)
            plant.i += 1
            if plant.data.warning.number.any() or not np.isfinite(plant.data.qpos).all():
                raise FloatingPointError("unstable plant")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break

    if ctrl.phase != last_phase:
        phase_trace.append(dict(t_s=round(float(plant.steps * DT_SUB), 4), phase=str(ctrl.phase)))

    meta = plant.meta()
    meta["controller_phase_trace"] = phase_trace
    meta["error"] = error
    meta["oracle"] = False
    meta["oracle_signals"] = []
    meta["sensor_frames"] = int(bridge.stats.n_frames)
    meta["odom_updates"] = int(bridge.stats.n_odom_updates)
    meta["dropped_wheel_pulses"] = int(bridge.stats.dropped_wheel_pulses)
    meta["rl_policy_used"] = bool(policy is not None)
    meta["rl_latency_ms_p50"] = float(np.median(rl_latencies_ms)) if rl_latencies_ms else 0.0
    meta["rl_mean_abs_action"] = float(np.mean(rl_abs_actions)) if rl_abs_actions else 0.0
    traj = plant.trajectory() if plant.record_history else None
    return traj, meta, phase_trace
