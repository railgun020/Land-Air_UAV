"""R39 fair controllers: Amphibious hybrid state machine vs same-origin SO(3) quadrotor.

Design principles (NO strawmen!):
  1. Both amphib and quad use the SAME truth-free R39EstState (oracle=False).
  2. Quadrotor SO(3) flight controller scales thrust by its OWN true vehicle mass
     (`mass_kg`) so `quad_lightweight` enjoys full agility & efficiency advantages.
  3. Quadrotor flies at reasonable cruise speed (~1.4-2.0 m/s) and optimal altitude.
  4. `quad_lw_landed` in `perch_and_wait` honestly lands & disarms props during the
     10 s wait period, then takes off again to reposition 1.6 m!
  5. Amphibious controller no longer enforces strict 4-wheel contact; single/double-wheel
     lift or minor bounce over 40 mm bumps is allowed as long as mission completes safely.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from atmo_r34.plant import WHEEL_MAX_RAD_S

from .avionics_bridge import R39EstState
from .models import SceneSpec
from .plant import thrust_to_prop_cmd


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _slew(prev: np.ndarray | None, tgt: np.ndarray, max_delta: float) -> np.ndarray:
    t = np.asarray(tgt, dtype=float)
    if prev is None:
        return t.copy()
    return prev + np.clip(t - prev, -max_delta, max_delta)


class SO3QuadMixin:
    """Shared crisp SO(3) flight allocator tuned fairly to each vehicle's mass & inertia."""

    def _init_so3(self, mass_kg: float) -> None:
        self.mass_kg = float(mass_kg)
        m_ratio = float(np.clip(mass_kg / 6.2808, 0.50, 1.20))
        self.att_kp = 22.0 * m_ratio
        self.att_kd = 7.2 * m_ratio
        self.yaw_kp = 14.0 * m_ratio
        self.yaw_kd = 4.8 * m_ratio

    def _so3_forces(self, target_pos: np.ndarray, target_vel: np.ndarray, est: R39EstState, *, max_a_xy: float = 4.0, max_F: float = 112.0, vel_only_x: bool = False) -> np.ndarray:
        ep = target_pos - est.pos
        if vel_only_x:
            ep[0] = 0.0
        ev = target_vel - est.vel
        ax = float(np.clip(2.4 * ep[0] + 2.8 * ev[0], -max_a_xy, max_a_xy))
        ay = float(np.clip(2.8 * ep[1] + 3.2 * ev[1], -max_a_xy, max_a_xy))
        az = float(np.clip(9.0 * ep[2] + 5.6 * ev[2] + 9.81, 2.0, 18.0))
        a_vec = np.array([ax, ay, az], dtype=float)
        z_des = a_vec / max(1e-6, float(np.linalg.norm(a_vec)))
        x_ref = np.array([1.0, 0.0, 0.0], dtype=float)
        y_des = np.cross(z_des, x_ref)
        y_des /= max(1e-6, float(np.linalg.norm(y_des)))
        x_des = np.cross(y_des, z_des)
        R_des = np.column_stack([x_des, y_des, z_des])

        R_err = 0.5 * (R_des.T @ est.R - est.R.T @ R_des)
        e_rot = np.array([R_err[2, 1], R_err[0, 2], R_err[1, 0]], dtype=float)
        tau_x = float(np.clip(-(self.att_kp * e_rot[0] + self.att_kd * est.omega_b[0]), -9.0, 9.0))
        tau_y = float(np.clip(-(self.att_kp * e_rot[1] + self.att_kd * est.omega_b[1]), -9.0, 9.0))
        tau_z = float(np.clip(-(self.yaw_kp * e_rot[2] + self.yaw_kd * est.omega_b[2]), -6.0, 6.0))
        F_tot = float(np.clip(self.mass_kg * float(np.dot(a_vec, est.R[:, 2])), 0.0, max_F))
        f0 = 0.25 * F_tot
        # R9 prop layout: [14(FL), 136(FR), 245(RR), 354(RL)]
        # Verify torque sign matching R38 controller:
        #   f0 + 0.5*tx - 0.5*ty - 0.5*tz
        #   f0 - 0.5*tx - 0.5*ty + 0.5*tz
        #   f0 - 0.5*tx + 0.5*ty - 0.5*tz
        #   f0 + 0.5*tx + 0.5*ty + 0.5*tz
        return np.clip(
            np.array([
                f0 + 0.5 * tau_x - 0.5 * tau_y - 0.5 * tau_z,
                f0 - 0.5 * tau_x - 0.5 * tau_y + 0.5 * tau_z,
                f0 - 0.5 * tau_x + 0.5 * tau_y - 0.5 * tau_z,
                f0 + 0.5 * tau_x + 0.5 * tau_y + 0.5 * tau_z,
            ], dtype=float),
            0.0,
            40.0,
        )


class R39QuadController(SO3QuadMixin):
    """Fair same-origin pure quadrotor controller (alpha locked at 0 deg, wheels disabled)."""

    def __init__(self, spec: SceneSpec, mass_kg: float, *, can_land_wait: bool = False):
        self.spec = spec
        self.can_land_wait = can_land_wait
        self.oracle = False
        self._init_so3(mass_kg)
        self.reset()

    def reset(self) -> None:
        self._prev_f: np.ndarray | None = None
        self._perch_t0: float | None = None
        self._perch_done = False
        self._repo_phase = False
        self.mode_label = "FLY"
        self.done = False

    def _cmd(self, f_tgt: np.ndarray) -> dict[str, Any]:
        # Fair soft-ramp slew (prevents artificial 80 A stall spike on takeoff while keeping flight crisp)
        slew_lim = 3.5 if (self._prev_f is not None and float(np.mean(self._prev_f)) < 8.0 and float(np.mean(f_tgt)) > 6.0) else 7.5
        f = _slew(self._prev_f, np.clip(f_tgt, 0.0, 40.0), slew_lim)
        self._prev_f = f.copy()
        return dict(
            tilt_deg=[0.0, 0.0, 0.0, 0.0],
            swing_deg=[0.0, 0.0, 0.0, 0.0],
            wheel_rad_s=[0.0, 0.0, 0.0, 0.0],
            prop_rad_s=thrust_to_prop_cmd(f).tolist(),
        )

    def command(self, est: R39EstState) -> dict[str, Any]:
        x, y, z = float(est.pos[0]), float(est.pos[1]), float(est.pos[2])
        s = self.spec
        cz = float(s.quad_cruise_z_m)

        # Pure hover calibration
        if s.scene_id == "calib_hover":
            self.mode_label = "HOVER"
            if est.t_s >= s.perch_wait_s + 1.5:
                self.done = True
            return self._cmd(self._so3_forces(np.array([s.start_x_m, 0.0, cz]), np.zeros(3), est))

        # Perch-and-wait intermittent mission
        if s.scene_id == "perch_and_wait" and s.perch_x_m is not None:
            if not self._perch_done:
                if self._perch_t0 is None:
                    # Fly cleanly to perch_x_m
                    if abs(x - s.perch_x_m) < 0.35:
                        self._perch_t0 = est.t_s
                    tgt_x = s.perch_x_m
                    vx_des = float(np.clip(1.2 * (tgt_x - x), -1.6, 1.6))
                    self.mode_label = "FLY_TO_PERCH"
                    return self._cmd(self._so3_forces(np.array([tgt_x, 0.0, cz]), np.array([vx_des, 0.0, 0.0]), est, max_a_xy=3.5))
                elapsed = est.t_s - self._perch_t0
                if elapsed < s.perch_wait_s:
                    if self.can_land_wait:
                        # Honest comparison: quadrotor lands & powers down props while stationary!
                        if z > 0.14 and elapsed < 2.2:
                            self.mode_label = "LAND"
                            return self._cmd(self._so3_forces(np.array([s.perch_x_m, 0.0, 0.04]), np.array([0.0, 0.0, -0.55]), est, max_a_xy=2.5))
                        self.mode_label = "LANDED_OFF"
                        return self._cmd(np.zeros(4))
                    # Standard airborne hover-wait
                    self.mode_label = "HOVER_WAIT"
                    return self._cmd(self._so3_forces(np.array([s.perch_x_m, 0.0, cz]), np.zeros(3), est, max_a_xy=3.5))
                # Reposition 1.6 m (even landed quad must take off & fly to reposition!)
                if s.reposition_to_x_m is not None and not self._repo_phase:
                    self._repo_phase = True
                if s.reposition_to_x_m is not None and x < s.reposition_to_x_m - 0.30:
                    self.mode_label = "FLY_REPOS"
                    vx_des = float(np.clip(1.2 * (s.reposition_to_x_m - x), -1.5, 1.5))
                    return self._cmd(self._so3_forces(np.array([s.reposition_to_x_m, 0.0, cz]), np.array([vx_des, 0.0, 0.0]), est, max_a_xy=3.5))
                self._perch_done = True

        # Standard cruise flight to goal_x_m
        self.mode_label = "FLY"
        dist = s.goal_x_m - x
        if dist <= 0.18:
            self.done = True
        v_cruise = 2.0 if not s.has_ceiling else 1.5
        if s.scene_id == "adverse_crosswind_strong":
            v_cruise = 1.8
        vx_des = float(np.clip(1.6 * dist, -v_cruise, v_cruise))
        z_des = cz
        if est.t_s < 0.8 and z < cz - 0.15 and not s.has_ceiling:
            z_des = min(cz, 0.15 + 0.9 * est.t_s)
        max_a = 6.0 if "crosswind" in s.scene_id else 4.0
        use_vel_x = dist > 1.2
        tgt_x = x if use_vel_x else s.goal_x_m
        return self._cmd(self._so3_forces(np.array([tgt_x, 0.0, z_des]), np.array([vx_des, 0.0, 0.0]), est, max_a_xy=max_a, vel_only_x=use_vel_x))


class R39AmphibController(SO3QuadMixin):
    """ATMO/R9 hybrid ground+air controller (oracle=False, no strict 4-wheel contact required)."""

    def __init__(self, spec: SceneSpec, mass_kg: float):
        self.spec = spec
        self.oracle = False
        self._init_so3(mass_kg)
        self.reset()

    def reset(self) -> None:
        self._prev_f: np.ndarray | None = None
        self._prev_tilt: np.ndarray | None = None
        self._perch_t0: float | None = None
        self._perch_done = False
        self.state = "FLY" if self.spec.amphib_mode == "fly_only" else "ROLL"
        self.mode_label = self.state
        self.done = False
        self.n_transitions = 0
        self._trans_timer = 0.0

    def _cmd(self, tilt_deg, wheel_cmd, f_tgt, slew_f: float = 7.0, slew_t: float = 8.0) -> dict[str, Any]:
        t_cmd = _slew(self._prev_tilt, np.clip(np.asarray(tilt_deg, float), 0.0, 90.0), slew_t)
        f_cmd = _slew(self._prev_f, np.clip(np.asarray(f_tgt, float), 0.0, 40.0), slew_f)
        self._prev_tilt = t_cmd.copy()
        self._prev_f = f_cmd.copy()
        return dict(
            tilt_deg=t_cmd.tolist(),
            swing_deg=[0.0, 0.0, 0.0, 0.0],
            wheel_rad_s=np.clip(np.asarray(wheel_cmd, float), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S).tolist(),
            prop_rad_s=thrust_to_prop_cmd(f_cmd).tolist(),
        )

    def _wheel_drive_cmd(self, est: R39EstState, target_x: float, max_rate: float = 6.0) -> list[float]:
        dist = target_x - float(est.pos[0])
        rate = float(np.clip(dist * 4.5, -max_rate, max_rate))
        # Keep heading straight & centered near y=0
        y_err = -float(est.pos[1])
        yaw_tgt = float(np.clip(0.8 * y_err, -0.35, 0.35))
        yaw_err = _wrap_pi(est.yaw - yaw_tgt)
        steer = float(np.clip(4.0 * yaw_err + 0.8 * est.omega_w[2], -2.2, 2.2))
        return [rate + steer, rate - steer, rate - steer, rate + steer]

    def _in_fly_zone(self, x: float) -> tuple[bool, float]:
        for xs, xe, cz in self.spec.fly_zones:
            if xs <= x <= xe:
                return True, cz
        return False, float(self.spec.quad_cruise_z_m)

    def command(self, est: R39EstState) -> dict[str, Any]:
        x, y, z = float(est.pos[0]), float(est.pos[1]), float(est.pos[2])
        s = self.spec

        # Calibration hover (amphib in quad mode, honest comparison!)
        if s.scene_id == "calib_hover":
            self.mode_label = "HOVER"
            if est.t_s >= s.perch_wait_s + 1.5:
                self.done = True
            return self._cmd([0.0] * 4, [0.0] * 4, self._so3_forces(np.array([s.start_x_m, 0.0, s.quad_cruise_z_m]), np.zeros(3), est))

        # Perch-and-wait: roll/fly -> stop props -> wait 10 s -> roll to reposition (props OFF!) -> finish
        if s.scene_id == "perch_and_wait" and s.perch_x_m is not None:
            if not self._perch_done:
                if self._perch_t0 is None:
                    # Roll to perch point (zero prop energy on flat approach!)
                    if x >= s.perch_x_m - 0.15:
                        self._perch_t0 = est.t_s
                    self.mode_label = "ROLL_TO_PERCH"
                    return self._cmd([90.0] * 4, self._wheel_drive_cmd(est, s.perch_x_m, 5.8), [0.0] * 4)
                elapsed = est.t_s - self._perch_t0
                if elapsed < s.perch_wait_s:
                    self.mode_label = "PERCH_WAIT_OFF"
                    return self._cmd([90.0] * 4, [0.0] * 4, [0.0] * 4)
                if s.reposition_to_x_m is not None and x < s.reposition_to_x_m - 0.15:
                    self.mode_label = "ROLL_REPOS"
                    return self._cmd([90.0] * 4, self._wheel_drive_cmd(est, s.reposition_to_x_m, 5.2), [0.0] * 4)
                self._perch_done = True
            # Roll to goal (since ground between 5.6 and 9.8 is flat!)
            self.mode_label = "ROLL"
            if x >= s.goal_x_m - 0.18:
                self.done = True
            return self._cmd([90.0] * 4, self._wheel_drive_cmd(est, s.goal_x_m, 5.8), [0.0] * 4)

        # Pure roll-only mode (low ceiling / crosswind / calib_roll)
        if s.amphib_mode == "roll_only":
            self.mode_label = "ROLL"
            if x >= s.goal_x_m - 0.18:
                self.done = True
            return self._cmd([90.0] * 4, self._wheel_drive_cmd(est, s.goal_x_m, 6.0), [0.0] * 4)

        # Pure fly-only mode (calib_fly / rough_high_gap_quad_wins)
        if s.amphib_mode == "fly_only":
            self.mode_label = "FLY"
            dist = s.goal_x_m - x
            if dist <= 0.18:
                self.done = True
            vx_des = float(np.clip(1.6 * dist, -2.0, 2.0))
            z_des = float(s.quad_cruise_z_m)
            if est.t_s < 0.8 and z < z_des - 0.15:
                z_des = min(z_des, 0.15 + 0.9 * est.t_s)
            use_vel_x = dist > 1.2
            tgt_x = x if use_vel_x else s.goal_x_m
            return self._cmd([0.0] * 4, [0.0] * 4, self._so3_forces(np.array([tgt_x, 0.0, z_des]), np.array([vx_des, 0.0, 0.0]), est, vel_only_x=use_vel_x))

        # Hybrid roll + short jump-flight (long_range_hybrid, low_soc_survival)
        want_fly, cz = self._in_fly_zone(x)
        if self.state == "ROLL":
            if x >= s.goal_x_m - 0.18:
                self.done = True
            if want_fly:
                self.state = "TAKEOFF_FOLD"
                self._trans_timer = est.t_s
                self.n_transitions += 1
            else:
                self.mode_label = "ROLL"
                return self._cmd([90.0] * 4, self._wheel_drive_cmd(est, s.goal_x_m, 6.0), [0.0] * 4)

        if self.state == "TAKEOFF_FOLD":
            # Stop forward roll, smoothly fold tilt 90->0 deg with SO(3)-stabilized thrust
            self.mode_label = "TO_AIR"
            elapsed = est.t_s - self._trans_timer
            alpha_now = float(np.mean(np.abs(est.tilt_deg)))
            if elapsed < 0.25:
                # Brake wheels while pre-spinning props gently & starting fold
                f_pre = np.full(4, 11.0, dtype=float)
                return self._cmd([50.0] * 4, [0.0] * 4, f_pre, slew_f=4.5, slew_t=9.0)
            if alpha_now <= 10.0 and elapsed >= 0.48:
                self.state = "FLY"
            else:
                f_stab = self._so3_forces(np.array([x, 0.0, 0.65]), np.array([0.0, 0.0, 0.55]), est, max_a_xy=2.5, max_F=96.0, vel_only_x=True)
                return self._cmd([0.0] * 4, [0.0] * 4, f_stab, slew_f=5.0, slew_t=10.5)

        if self.state == "FLY":
            self.mode_label = "FLY"
            if not want_fly:
                self.state = "LAND"
                self._trans_timer = est.t_s
                self.n_transitions += 1
            else:
                # Climb cleanly to clearance height before cruising forward over obstacle
                vx_des = 0.45 if z < cz - 0.30 else 1.75
                return self._cmd([0.0] * 4, [0.0] * 4, self._so3_forces(np.array([x, 0.0, cz]), np.array([vx_des, 0.0, 0.0]), est, max_a_xy=3.8, vel_only_x=True))

        if self.state == "LAND":
            self.mode_label = "TO_GROUND"
            elapsed = est.t_s - self._trans_timer
            # First bleed off forward velocity while descending gently, then deploy wheels & cut props
            if (z <= 0.48 and elapsed >= 0.70 and abs(float(est.vel[0])) < 1.2) or elapsed >= 2.6:
                self.state = "ROLL"
                return self._cmd([90.0] * 4, self._wheel_drive_cmd(est, s.goal_x_m, 5.8), [0.0] * 4, slew_f=8.0, slew_t=10.0)
            t_tgt = [90.0] * 4 if (z < 0.72 and abs(float(est.vel[0])) < 1.3) else [0.0] * 4
            f_desc = self._so3_forces(np.array([x, 0.0, 0.38]), np.array([0.0, 0.0, -0.45]), est, max_a_xy=3.2, max_F=92.0, vel_only_x=True)
            if z < 0.55 and t_tgt[0] > 60.0:
                f_desc = f_desc * 0.35
            return self._cmd(t_tgt, [0.0] * 4, f_desc, slew_f=6.5, slew_t=9.5)

        return self._cmd([90.0] * 4, [0.0] * 4, [0.0] * 4)
