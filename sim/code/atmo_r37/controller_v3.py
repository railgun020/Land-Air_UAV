"""R37 Stock broadside continuous ground -> turn -> slope transition -> 10s climb (v3 clean kinematics)."""

from __future__ import annotations

import math
import numpy as np

from atmo_r35.plant import ClimbPlant, WHEEL_MAX_RAD_S, thrust_to_prop_cmd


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


class StockBroadsideTransitionV3:
    """Physically aligned ground -> yaw(-90) -> attitude-matched fillet transition -> 10s stock climb."""

    def __init__(
        self,
        theta_deg: float = 30.0,
        wall_origin_x: float = 4.0,
        corner_radius_m: float = 1.0,
        drive_stop_x: float = 3.00,
        drive_wheel_rad_s: float = 5.5,
        turn_target_yaw_deg: float = -90.0,
        turn_lift_per_prop_N: float = 17.5,
        turn_diff_max_N: float = 12.0,
        turn_yaw_kp: float = 25.0,
        turn_yaw_kd: float = 6.0,
        turn_done_err_deg: float = 4.0,
        turn_done_wz_rad_s: float = 0.4,
        turn_max_s: float = 3.5,
        # Phase 3: attitude-matched transition onto wall_0
        trans_v_target_mps: float = 0.65,
        trans_alpha_hi_base: float = 55.0,
        trans_alpha_lo_base: float = 35.0,
        trans_f_base_hi: float = 24.0,
        trans_f_base_lo: float = 14.0,
        trans_s_done_m: float = 1.0,
        trans_max_s: float = 6.0,
        trans_blend_s: float = 0.8,
        # Phase 4: pure stock broadside steady climb on wall_0
        climb_f_hi_N: float = 28.0,
        climb_alpha_hi_deg: float = 88.0,
        climb_alpha_lo_deg: float = 90.0,
        climb_swing_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        climb_prop_yaw_kp: float = 1.2,
        climb_prop_yaw_kd: float = 0.4,
        climb_wheel_kp: float = 1.2,
        climb_wheel_kd: float = 0.4,
        prop_slew_N_per_tick: float = 4.0,
        tilt_slew_deg_per_tick: float = 4.0,
        settle_min_load_N: float = 0.05,
        # Optional tiny push to land flat on wall_0 before turning off FR/RR
        land_press_N: float = 12.0,
    ):
        self.theta_deg = float(theta_deg)
        self.wall_origin_x = float(wall_origin_x)
        self.corner_radius_m = float(corner_radius_m)
        self.d_tan = self.corner_radius_m * math.tan(0.5 * math.radians(self.theta_deg))
        self.x_arc_start = self.wall_origin_x - self.d_tan
        self.x_arc_end = self.wall_origin_x + self.d_tan * math.cos(math.radians(self.theta_deg))

        self.drive_stop_x = float(drive_stop_x)
        self.drive_wheel_rad_s = float(drive_wheel_rad_s)
        self.turn_target_yaw_deg = float(turn_target_yaw_deg)
        self.turn_lift_per_prop_N = float(turn_lift_per_prop_N)
        self.turn_diff_max_N = float(turn_diff_max_N)
        self.turn_yaw_kp = float(turn_yaw_kp)
        self.turn_yaw_kd = float(turn_yaw_kd)
        self.turn_done_err_deg = float(turn_done_err_deg)
        self.turn_done_wz_rad_s = float(turn_done_wz_rad_s)
        self.turn_max_s = float(turn_max_s)

        self.trans_v_target_mps = float(trans_v_target_mps)
        self.trans_alpha_hi_base = float(trans_alpha_hi_base)
        self.trans_alpha_lo_base = float(trans_alpha_lo_base)
        self.trans_f_base_hi = float(trans_f_base_hi)
        self.trans_f_base_lo = float(trans_f_base_lo)
        self.trans_s_done_m = float(trans_s_done_m)
        self.trans_max_s = float(trans_max_s)
        self.trans_blend_s = float(trans_blend_s)

        self.climb_f_hi_N = float(climb_f_hi_N)
        self.climb_alpha_hi_deg = float(climb_alpha_hi_deg)
        self.climb_alpha_lo_deg = float(climb_alpha_lo_deg)
        self.climb_swing_deg = np.asarray(climb_swing_deg, dtype=float)
        self.climb_prop_yaw_kp = float(climb_prop_yaw_kp)
        self.climb_prop_yaw_kd = float(climb_prop_yaw_kd)
        self.climb_wheel_kp = float(climb_wheel_kp)
        self.climb_wheel_kd = float(climb_wheel_kd)

        self.prop_slew_N_per_tick = float(prop_slew_N_per_tick)
        self.tilt_slew_deg_per_tick = float(tilt_slew_deg_per_tick)
        self.settle_min_load_N = float(settle_min_load_N)
        self.land_press_N = float(land_press_N)

        self.oracle = True
        self.oracle_signals = ["qpos_x", "xmat_truth", "gyro_truth", "vel_truth", "wall_load", "floor_contact"]
        self._ccw_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)
        self.reset()

    def reset(self) -> None:
        self.phase = "GROUND_DRIVE"
        self._phase_t0 = 0.0
        self._prev_f: np.ndarray | None = None
        self._prev_tilt: np.ndarray | None = None
        self._wall_streak = 0
        self._blend_f0: np.ndarray | None = None
        self._blend_tilt0: np.ndarray | None = None
        self.turn_entered_t: float | None = None
        self.trans_entered_t: float | None = None
        self.blend_entered_t: float | None = None
        self.steady_entered_t: float | None = None

    def _enter(self, name: str, t: float) -> None:
        self.phase = name
        self._phase_t0 = t

    def _world_yaw_err(self, plant: ClimbPlant, target_deg: float) -> tuple[float, float]:
        d = plant.data
        R = d.xmat[plant.base].reshape(3, 3)
        heading = R[:, 0]
        yaw = math.atan2(float(heading[1]), float(heading[0]))
        err = _wrap_pi(yaw - math.radians(target_deg))
        wz = float((R @ d.qvel[3:6])[2])
        return err, wz

    def _wall_yaw_err(self, plant: ClimbPlant, target_deg: float) -> tuple[float, float]:
        d = plant.data
        R = d.xmat[plant.base].reshape(3, 3)
        heading = R[:, 0]
        S = np.cross(plant.N, plant.T)
        psi = math.atan2(float(np.dot(heading, S)), float(np.dot(heading, plant.T)))
        err = _wrap_pi(psi - math.radians(target_deg))
        omega_N = float(np.dot(R @ d.qvel[3:6], plant.N))
        return err, omega_N

    def _slope_angle_and_rate(self, plant: ClimbPlant) -> tuple[float, float]:
        """Signed angle of chassis +Y_b above horizontal (+ = high side FL/RL raised up toward slope)."""
        d = plant.data
        R = d.xmat[plant.base].reshape(3, 3)
        y_b = R[:, 1]
        phi = math.atan2(float(y_b[2]), float(math.hypot(y_b[0], y_b[1])))
        w_world = R @ d.qvel[3:6]
        dphi = -float(w_world[1])  # raising +X toward +Z is negative rotation around +Y_world
        return phi, dphi

    def _on_floor(self, plant: ClimbPlant) -> bool:
        fid = plant.floor_id
        for c in plant.data.contact:
            if int(c.geom1) == fid or int(c.geom2) == fid:
                return True
        return False

    def _finish_cmd(
        self,
        tilt_tgt: np.ndarray,
        swing_tgt: np.ndarray,
        wheel_cmd: np.ndarray,
        f_tgt: np.ndarray,
    ) -> dict:
        f_tgt = np.clip(np.asarray(f_tgt, dtype=float), 0.0, 45.0)
        tilt_tgt = np.clip(np.asarray(tilt_tgt, dtype=float), 26.0, 90.0)
        f_cmd = _slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
        t_cmd = _slew(self._prev_tilt, tilt_tgt, self.tilt_slew_deg_per_tick)
        self._prev_f = f_cmd.copy()
        self._prev_tilt = t_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=1.0, allow_reverse=False)
        w_cmd = np.clip(wheel_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(
            tilt_deg=t_cmd.tolist(),
            swing_deg=np.clip(swing_tgt, -5.0, 5.0).tolist(),
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        x = float(plant.data.qpos[0])
        vx = float(plant.data.qvel[0])
        pos = plant.data.qpos[:3]
        vel = plant.data.qvel[:3]
        s_T = float(np.dot(pos - plant.wall_origin, plant.T))
        v_T = float(np.dot(vel, plant.T))
        d_N = float(np.dot(pos - plant.wall_origin, plant.N))
        loads = np.asarray(plant.wall_load, dtype=float)
        on_floor = self._on_floor(plant)
        all_wall = bool(np.all(loads > self.settle_min_load_N))

        # Phase 1: GROUND_DRIVE
        if self.phase == "GROUND_DRIVE":
            err, wz = self._world_yaw_err(plant, 0.0)
            steer = float(np.clip(3.0 * err + 0.6 * wz, -1.5, 1.5))
            dist_left = self.drive_stop_x - x
            rate = self.drive_wheel_rad_s if dist_left > 0.35 else max(0.0, self.drive_wheel_rad_s * (dist_left / 0.35))
            if dist_left <= 0.04 or (x >= self.drive_stop_x - 0.12 and abs(vx) < 0.08):
                self.turn_entered_t = t
                self._enter("GROUND_TURN", t)
            w_cmd = np.array([rate + steer, rate - steer, rate - steer, rate + steer], dtype=float)
            return self._finish_cmd(np.full(4, 90.0), np.zeros(4), w_cmd, np.zeros(4))

        # Phase 2: GROUND_TURN
        if self.phase == "GROUND_TURN":
            err, wz = self._world_yaw_err(plant, self.turn_target_yaw_deg)
            tau_cmd = -(self.turn_yaw_kp * err + self.turn_yaw_kd * wz)
            df = float(np.clip(tau_cmd, -self.turn_diff_max_N, self.turn_diff_max_N))
            f_tgt = np.clip(self.turn_lift_per_prop_N + df * self._ccw_sign, 0.0, 28.0)
            steer = float(np.clip(4.0 * err + 1.0 * wz, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S))
            w_cmd = np.array([steer, -steer, -steer, steer], dtype=float)
            if (
                (t - self._phase_t0) >= 0.3
                and abs(math.degrees(err)) <= self.turn_done_err_deg
                and abs(wz) <= self.turn_done_wz_rad_s
            ) or (t - self._phase_t0) >= self.turn_max_s:
                self.trans_entered_t = t
                self._enter("RAMP_TRANSITION", t)
            return self._finish_cmd(np.full(4, 35.0), np.zeros(4), w_cmd, f_tgt)

        # Phase 3: RAMP_TRANSITION (simple, physically verified broadside climb alignment!)
        if self.phase == "RAMP_TRANSITION":
            err_psi, omega_N = self._wall_yaw_err(plant, self.turn_target_yaw_deg)
            phi, dphi = self._slope_angle_and_rate(plant)
            th_rad = math.radians(self.theta_deg)
            # Target slope angle: smoothly ramp 0 -> theta_deg as chassis crosses arc
            u_arc = float(np.clip((x - self.x_arc_start) / max(0.3, self.x_arc_end - self.x_arc_start + 0.25), 0.0, 1.0))
            phi_tgt = u_arc * th_rad
            e_phi = phi - phi_tgt  # + means high side (+Y_b) raised too high; - means low!

            # NOTE (empirically verified sign on R9!):
            # At psi=-90, FL/RL (+Y_b) and FR/RR (-Y_b) BOTH exert vertical lift around +Z_b.
            # Raising FL/RL lift (more F_hi OR smaller alpha_hi) pushes +Y_b UP => +dphi!
            # Raising FR/RR lift (more F_lo OR smaller alpha_lo) pushes -Y_b UP => -dphi!
            # Therefore, to FIX e_phi < 0 (high side too low): ADD to F_hi (or lower alpha_hi), SUB from F_lo!
            tau_phi = -(28.0 * e_phi + 9.0 * dphi)  # >0 means need +dphi (lift high side FL/RL!)
            tau_phi = float(np.clip(tau_phi, -14.0, 14.0))

            # Forward speed command along +T
            v_now = max(vx, v_T) if on_floor else v_T
            v_err = self.trans_v_target_mps - v_now
            drive = float(np.clip(10.0 * v_err, -6.0, 8.0))

            # Base lift + forward drive with CORRECT sign attitude stabilization!
            f_hi = float(np.clip(self.trans_f_base_hi + 0.6 * drive + 0.6 * tau_phi, 6.0, 32.0))
            f_lo = float(np.clip(self.trans_f_base_lo - 0.3 * drive - 0.6 * tau_phi, 0.0, 28.0))

            # Tilt angles: keep symmetric-ish & safe (26..90 deg). Lower alpha_hi gives more +Z_b lift!
            a_hi = float(np.clip(self.trans_alpha_hi_base - 0.8 * tau_phi + 12.0 * u_arc, 30.0, 88.0))
            a_lo = float(np.clip(self.trans_alpha_lo_base + 15.0 * u_arc, 30.0, 75.0))

            # Yaw regulation with high-side front/rear differential
            dy = float(np.clip(2.0 * err_psi + 0.7 * omega_N, -3.5, 3.5))
            f_tgt = np.array([f_hi + dy, f_lo, f_lo, f_hi - dy], dtype=float)
            tilt_tgt = np.array([a_hi, a_lo, a_lo, a_hi], dtype=float)

            steer = float(np.clip(1.5 * err_psi + 0.5 * omega_N, -1.5, 1.5))
            w_cmd = np.array([steer, -steer, -steer, steer], dtype=float)

            # Once past the arc (s_T >= d_tan + 0.45) and roughly aligned with wall_0, enter LAND_ON_WALL
            if (s_T >= self.trans_s_done_m and not on_floor) or (all_wall and not on_floor and s_T >= self.d_tan + 0.35):
                self._wall_streak += 1
            else:
                self._wall_streak = 0
            if self._wall_streak >= 6 or (t - self._phase_t0) >= self.trans_max_s:
                self._blend_f0 = self._prev_f.copy() if self._prev_f is not None else f_tgt.copy()
                self._blend_tilt0 = self._prev_tilt.copy() if self._prev_tilt is not None else tilt_tgt.copy()
                self.blend_entered_t = t
                self._enter("ATTACH_BLEND", t)
            return self._finish_cmd(tilt_tgt, np.zeros(4), w_cmd, f_tgt)

        # Phase 4: ATTACH_BLEND (smoothly settle all 4 wheels onto wall_0 & ramp FR/RR to 0, alpha_lo -> 90)
        if self.phase == "ATTACH_BLEND":
            u = _smoothstep((t - self._phase_t0) / max(0.05, self.trans_blend_s))
            err_psi, omega_N = self._wall_yaw_err(plant, self.turn_target_yaw_deg)
            dy = float(np.clip(self.climb_prop_yaw_kp * err_psi + self.climb_prop_yaw_kd * omega_N, -2.5, 2.5))
            f_steady = np.array([self.climb_f_hi_N + dy, 0.0, 0.0, self.climb_f_hi_N - dy], dtype=float)
            tilt_steady = np.array([
                self.climb_alpha_hi_deg,
                self.climb_alpha_lo_deg,
                self.climb_alpha_lo_deg,
                self.climb_alpha_hi_deg,
            ], dtype=float)
            f_tgt = (1.0 - u) * self._blend_f0 + u * f_steady
            tilt_tgt = (1.0 - u) * self._blend_tilt0 + u * tilt_steady
            swing_tgt = u * self.climb_swing_deg
            steer = float(np.clip(self.climb_wheel_kp * err_psi + self.climb_wheel_kd * omega_N, -1.5, 1.5))
            w_cmd = np.array([steer, -steer, -steer, steer], dtype=float)
            if u >= 1.0:
                self.steady_entered_t = t
                self._enter("STEADY_CLIMB_10S", t)
            return self._finish_cmd(tilt_tgt, swing_tgt, w_cmd, f_tgt)

        # Phase 5: STEADY_CLIMB_10S (pure stock broadside steady climb)
        err_psi, omega_N = self._wall_yaw_err(plant, self.turn_target_yaw_deg)
        dy = float(np.clip(self.climb_prop_yaw_kp * err_psi + self.climb_prop_yaw_kd * omega_N, -2.5, 2.5))
        f_tgt = np.array([self.climb_f_hi_N + dy, 0.0, 0.0, self.climb_f_hi_N - dy], dtype=float)
        tilt_tgt = np.array([
            self.climb_alpha_hi_deg,
            self.climb_alpha_lo_deg,
            self.climb_alpha_lo_deg,
            self.climb_alpha_hi_deg,
        ], dtype=float)
        steer = float(np.clip(self.climb_wheel_kp * err_psi + self.climb_wheel_kd * omega_N, -1.5, 1.5))
        w_cmd = np.array([steer, -steer, -steer, steer], dtype=float)
        return self._finish_cmd(tilt_tgt, self.climb_swing_deg, w_cmd, f_tgt)
