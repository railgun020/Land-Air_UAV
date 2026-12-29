"""R37 Stock (unidirectional pos_prop) continuous ground-to-wall broadside controller.

4 continuous phases inside a SINGLE 1200 Hz MuJoCo episode (no resets, no teleports, zero base xfrc):
  1. GROUND_DRIVE:      wheel-drive straight on flat floor (z=0, psi=0 deg) toward approach point.
  2. GROUND_TURN:       brake & yaw smoothly to broadside psi=-90 deg (heading = -Y_world)
                        using gentle prop weight-relief (< mg) + differential reaction torque + wheel steer.
  3. RAMP_TRANSITION:   broadside (psi=-90 deg) pull across tangent circular fillet (wall_arc_*)
                        onto wall_0 (theta_deg=30/40) with low-side FR/RR weight-relief (alpha >= 30 deg
                        for zero non-wheel contact), smoothly tapering FR/RR off once onto wall_0.
  4. STEADY_CLIMB_10S:  pure stock broadside steady climb on wall_0 with FR/RR thrust=0 and alpha_low=90 deg
                        (maximizing high-side FL/RL normal load margin) for >= 10 s continuous 4-wheel rise.
"""

from __future__ import annotations

import math
import numpy as np

from atmo_r11.hw2.physics import SPIN
from atmo_r35.plant import ClimbPlant, DT_CTRL, WHEEL_MAX_RAD_S, thrust_to_prop_cmd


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


class StockBroadsideTransitionController:
    """Continuous ground -> yaw(-90) -> fillet transition -> 10 s steady climb (stock pos_prop)."""

    def __init__(
        self,
        theta_deg: float = 30.0,
        wall_origin_x: float = 4.0,
        corner_radius_m: float = 1.0,
        # Phase 1: ground drive
        drive_stop_x: float = 2.95,
        drive_wheel_rad_s: float = 5.5,
        # Phase 2: ground turn to psi = -90 deg
        turn_target_yaw_deg: float = -90.0,
        turn_lift_per_prop_N: float = 10.0,
        turn_diff_max_N: float = 6.0,
        turn_yaw_kp: float = 8.0,
        turn_yaw_kd: float = 3.0,
        turn_wheel_kp: float = 4.0,
        turn_wheel_kd: float = 1.0,
        turn_done_err_deg: float = 3.0,
        turn_done_wz_rad_s: float = 0.25,
        turn_min_s: float = 0.3,
        turn_max_s: float = 4.0,
        # Phase 3: broadside fillet transition onto wall_0
        trans_f_hi_N: float = 26.0,
        trans_f_lo_N: float = 14.0,
        trans_alpha_hi_deg: float = 88.0,
        trans_alpha_lo_deg: float = 35.0,
        trans_max_vT_mps: float = 0.45,
        trans_s_target_m: float | None = None,
        trans_blend_s: float = 0.9,
        trans_yaw_prop_kp: float = 1.8,
        trans_yaw_prop_kd: float = 0.6,
        trans_wheel_kp: float = 1.5,
        trans_wheel_kd: float = 0.5,
        trans_pitch_kp: float = 0.0,
        trans_max_s: float = 6.0,
        # Phase 4: steady broadside climb on wall_0
        climb_f_hi_N: float = 28.0,
        climb_alpha_hi_deg: float = 88.0,
        climb_alpha_lo_deg: float = 90.0,
        climb_swing_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        climb_prop_yaw_kp: float = 1.2,
        climb_prop_yaw_kd: float = 0.4,
        climb_wheel_kp: float = 1.2,
        climb_wheel_kd: float = 0.4,
        # Common slew / safety
        prop_slew_N_per_tick: float = 4.0,
        tilt_slew_deg_per_tick: float = 4.0,
        settle_min_load_N: float = 0.05,
    ):
        self.theta_deg = float(theta_deg)
        self.wall_origin_x = float(wall_origin_x)
        self.corner_radius_m = float(corner_radius_m)
        d_tan = self.corner_radius_m * math.tan(0.5 * math.radians(self.theta_deg))
        self.d_tan = d_tan
        self.drive_stop_x = float(drive_stop_x)
        self.drive_wheel_rad_s = float(drive_wheel_rad_s)

        self.turn_target_yaw_deg = float(turn_target_yaw_deg)
        self.turn_lift_per_prop_N = float(turn_lift_per_prop_N)
        self.turn_diff_max_N = float(turn_diff_max_N)
        self.turn_yaw_kp = float(turn_yaw_kp)
        self.turn_yaw_kd = float(turn_yaw_kd)
        self.turn_wheel_kp = float(turn_wheel_kp)
        self.turn_wheel_kd = float(turn_wheel_kd)
        self.turn_done_err_deg = float(turn_done_err_deg)
        self.turn_done_wz_rad_s = float(turn_done_wz_rad_s)
        self.turn_min_s = float(turn_min_s)
        self.turn_max_s = float(turn_max_s)

        self.trans_f_hi_N = float(trans_f_hi_N)
        self.trans_f_lo_N = float(trans_f_lo_N)
        self.trans_alpha_hi_deg = float(trans_alpha_hi_deg)
        self.trans_alpha_lo_deg = float(trans_alpha_lo_deg)
        self.trans_max_vT_mps = float(trans_max_vT_mps)
        self.trans_s_target_m = float(trans_s_target_m) if trans_s_target_m is not None else float(d_tan + 0.35)
        self.trans_blend_s = float(trans_blend_s)
        self.trans_yaw_prop_kp = float(trans_yaw_prop_kp)
        self.trans_yaw_prop_kd = float(trans_yaw_prop_kd)
        self.trans_wheel_kp = float(trans_wheel_kp)
        self.trans_wheel_kd = float(trans_wheel_kd)
        self.trans_pitch_kp = float(trans_pitch_kp)
        self.trans_max_s = float(trans_max_s)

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

        # Explicitly declare state-feedback signals used by this controller (honest disclosure!)
        self.oracle = True
        self.oracle_signals = ["qpos_x", "xmat_truth", "gyro_truth", "vel_truth", "wall_load", "floor_contact"]
        # Empirically verified on R9 MuJoCo (at alpha=35 deg belly-down):
        # FL(0)+RR(2) > FR(1)+RL(3) produces STRONG +CCW (+d_yaw) via tilt-coupled horizontal couple!
        # FR(1)+RL(3) > FL(0)+RR(2) produces STRONG -CW  (-d_yaw)!
        self._ccw_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)
        self.reset()

    def reset(self) -> None:
        self.phase = "GROUND_DRIVE"
        self._phase_t0 = 0.0
        self._prev_f: np.ndarray | None = None
        self._prev_tilt: np.ndarray | None = None
        self._wall_streak = 0
        self.turn_entered_t: float | None = None
        self.trans_entered_t: float | None = None
        self.blend_entered_t: float | None = None
        self.steady_entered_t: float | None = None
        self._blend_f0: np.ndarray | None = None
        self._blend_tilt0: np.ndarray | None = None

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

    def _on_floor(self, plant: ClimbPlant) -> bool:
        fid = plant.floor_id
        for c in plant.data.contact:
            if int(c.geom1) == fid or int(c.geom2) == fid:
                return True
        return False

    def _on_arc(self, plant: ClimbPlant) -> bool:
        for c in plant.data.contact:
            n1 = plant.labels[int(c.geom1)]
            n2 = plant.labels[int(c.geom2)]
            if n1.startswith("wall_arc_") or n2.startswith("wall_arc_"):
                return True
        return False

    def _finish_cmd(self, tilt_tgt: np.ndarray, swing_tgt: np.ndarray, wheel_cmd: np.ndarray, f_tgt: np.ndarray) -> dict:
        f_tgt = np.clip(np.asarray(f_tgt, dtype=float), 0.0, 45.0)
        tilt_tgt = np.clip(np.asarray(tilt_tgt, dtype=float), 26.0, 90.0)  # >= 26 deg guarantees belly-down clearance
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
        v_T = float(np.dot(plant.data.qvel[:3], plant.T))
        s_T = float(np.dot(plant.data.qpos[:3] - plant.wall_origin, plant.T))
        loads = np.asarray(plant.wall_load, dtype=float)
        on_floor = self._on_floor(plant)
        all_wall = bool(np.all(loads > self.settle_min_load_N))

        # ------------------------------------------------------------------
        # Phase 1: GROUND_DRIVE (normal wheel-only forward drive at psi=0)
        # ------------------------------------------------------------------
        if self.phase == "GROUND_DRIVE":
            err, wz = self._world_yaw_err(plant, 0.0)
            steer = float(np.clip(3.0 * err + 0.6 * wz, -1.5, 1.5))
            dist_left = self.drive_stop_x - x
            # Smoothly decelerate to avoid overshooting into the arc at psi=0
            rate = self.drive_wheel_rad_s if dist_left > 0.35 else max(0.0, self.drive_wheel_rad_s * (dist_left / 0.35))
            if dist_left <= 0.04 or (x >= self.drive_stop_x - 0.12 and abs(vx) < 0.08):
                self.turn_entered_t = t
                self._enter("GROUND_TURN", t)
            w_cmd = np.array([rate + steer, rate - steer, rate - steer, rate + steer], dtype=float)
            return self._finish_cmd(
                np.full(4, 90.0), np.zeros(4), w_cmd, np.zeros(4)
            )

        # ------------------------------------------------------------------
        # Phase 2: GROUND_TURN (yaw from 0 -> -90 deg on flat floor)
        # ------------------------------------------------------------------
        if self.phase == "GROUND_TURN":
            err, wz = self._world_yaw_err(plant, self.turn_target_yaw_deg)
            # Need torque opposing err (+err -> CW -> negative tau_Z)
            tau_cmd = -(self.turn_yaw_kp * err + self.turn_yaw_kd * wz)
            df = float(np.clip(tau_cmd, -self.turn_diff_max_N, self.turn_diff_max_N))
            # Mild vertical weight-relief so wheels pivot cleanly without excessive tire scrub
            # Keep total lift < mg (61.6 N) so chassis stays gently on ground!
            f_tgt = self.turn_lift_per_prop_N + df * self._ccw_sign
            f_tgt = np.clip(f_tgt, 0.0, 28.0)

            # Differential wheel spin in yaw direction (positive steer turns CW = right)
            steer = float(np.clip(self.turn_wheel_kp * err + self.turn_wheel_kd * wz, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S))
            w_cmd = np.array([steer, -steer, -steer, steer], dtype=float)
            # Upright props (alpha=30 deg? No: for pure vertical thrust in belly-down, alpha=0 deg!
            # WAIT: belly-down clearance allows alpha >= 24.7 deg ONLY when touching wall with tilt facing wall;
            # on flat ground, verify alpha=0 vs 26 deg: alpha=0 points straight UP (+Z)! Wait—let's check!
            # On flat ground, alpha=0 deg is normal flight hover orientation (props on top, pointing +Z),
            # clearance is huge! Wait: the guard in _finish_cmd clamped >=26, so allow 0..90 for GROUND_TURN!
            if (
                (t - self._phase_t0) >= self.turn_min_s
                and abs(math.degrees(err)) <= self.turn_done_err_deg
                and abs(wz) <= self.turn_done_wz_rad_s
            ) or (t - self._phase_t0) >= self.turn_max_s:
                self.trans_entered_t = t
                self._enter("RAMP_TRANSITION", t)
            # Directly build command at alpha=35 deg (nw=0, strong tilt-coupled yaw couple, gentle lift relief < mg)
            f_cmd = _slew(self._prev_f, np.clip(f_tgt, 0.0, 45.0), self.prop_slew_N_per_tick)
            t_cmd = _slew(self._prev_tilt, np.full(4, 35.0), self.tilt_slew_deg_per_tick)
            self._prev_f = f_cmd.copy()
            self._prev_tilt = t_cmd.copy()
            prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=1.0, allow_reverse=False)
            return dict(
                tilt_deg=t_cmd.tolist(),
                swing_deg=[0.0, 0.0, 0.0, 0.0],
                wheel_rad_s=np.clip(w_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S).tolist(),
                prop_rad_s=prop_cmd.tolist(),
            )

        # ------------------------------------------------------------------
        # Phase 3: RAMP_TRANSITION (broadside pull smoothly across wall_arc onto wall_0)
        # ------------------------------------------------------------------
        if self.phase == "RAMP_TRANSITION":
            err_psi, omega_N = self._wall_yaw_err(plant, self.turn_target_yaw_deg)
            # Smooth speed-regulated pull across flat floor + tangent fillet onto wall_0
            v_now = max(vx, v_T) if on_floor else v_T
            if on_floor:
                # Extra weight relief while crossing flat/arc lateral scrub zone
                v_err = self.trans_max_vT_mps - v_now
                relief = float(np.clip(10.0 * v_err, -8.0, 10.0))
                f_hi = float(np.clip(self.trans_f_hi_N + 0.5 * relief, 16.0, 34.0))
                f_lo = float(np.clip(self.trans_f_lo_N + relief, 6.0, 28.0))
            else:
                v_scale = float(np.clip(1.0 - 1.5 * max(0.0, v_now - 0.5 * self.trans_max_vT_mps), 0.50, 1.0))
                f_hi = self.trans_f_hi_N * v_scale
                f_lo = self.trans_f_lo_N * v_scale

            # Once all 4 wheels are on wall_0 and completely off floor, start tapering FR/RR off!
            if all_wall and not on_floor:
                self._wall_streak += 1
            else:
                self._wall_streak = 0

            dy = float(np.clip(self.trans_yaw_prop_kp * err_psi + self.trans_yaw_prop_kd * omega_N, -3.5, 3.5))
            # For psi=-90 belly, FL/RL push +X(+T) and FR/RR push -X(-T) & +Z(+N).
            # If we have already climbed onto arc/slope (s_T > d_tan - 0.15) with low speed, cut FR/RR smoothly.
            f_tgt = np.array([
                f_hi + dy,
                f_lo,
                f_lo,
                f_hi - dy,
            ], dtype=float)
            tilt_tgt = np.array([
                self.trans_alpha_hi_deg,
                self.trans_alpha_lo_deg,
                self.trans_alpha_lo_deg,
                self.trans_alpha_hi_deg,
            ], dtype=float)
            steer = float(np.clip(self.trans_wheel_kp * err_psi + self.trans_wheel_kd * omega_N, -1.5, 1.5))
            w_cmd = np.array([steer, -steer, -steer, steer], dtype=float)

            if (self._wall_streak >= 8 and s_T >= self.d_tan) or (t - self._phase_t0) >= self.trans_max_s:
                self.blend_entered_t = t
                self._blend_f0 = self._prev_f.copy() if self._prev_f is not None else f_tgt.copy()
                self._blend_tilt0 = self._prev_tilt.copy() if self._prev_tilt is not None else tilt_tgt.copy()
                self._enter("ATTACH_BLEND", t)
            return self._finish_cmd(tilt_tgt, np.zeros(4), w_cmd, f_tgt)

        # ------------------------------------------------------------------
        # Phase 4: ATTACH_BLEND (smoothly ramp FR/RR off & alpha_low -> 90 deg on wall_0)
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # Phase 5: STEADY_CLIMB_10S (pure stock broadside steady climb)
        # ------------------------------------------------------------------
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
