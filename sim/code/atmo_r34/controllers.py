"""R34 closed-loop 50 Hz controllers for inclined-wall straight climb."""

from __future__ import annotations

import math
import numpy as np

from .plant import ClimbPlant, WHEEL_MAX_RAD_S, thrust_to_prop_cmd


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, x))
    return u * u * (3.0 - 2.0 * u)


def _heading_yaw_terms(plant: ClimbPlant) -> tuple[float, float]:
    """Return (head_y, omega_N) where head_y > 0 means nose drifted toward world +Y (left)."""
    d = plant.data
    heading = d.xmat[plant.base, 0::3]
    head_y = float(heading[1])
    # World angular velocity projected onto wall outward normal N
    omega_N = float(np.dot(d.xmat[plant.base].reshape(3, 3) @ d.qvel[3:6], plant.N))
    return head_y, omega_N


class WheelOnlyController:
    """Pure wheel drive straight climb (props forced to 0)."""

    def __init__(self, rate: float = 5.5, alpha_deg: float = 90.0, kp_yaw: float = 4.0, kd_yaw: float = 0.8):
        self.rate = float(rate)
        self.alpha_deg = float(alpha_deg)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)

    def command(self, plant: ClimbPlant) -> dict:
        head_y, omega_N = _heading_yaw_terms(plant)
        # Positive steer = turn right (decrease left wheel speed, increase right wheel speed)
        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -1.5, 1.5))
        if plant.orientation == "belly":
            w_l = self.rate - steer
            w_r = self.rate + steer
        else:
            # Back-down: forward along +T requires negative wheel_rad_s
            w_l = -(self.rate - steer)
            w_r = -(self.rate + steer)
        w_cmd = np.clip([w_l, w_r, w_r, w_l], -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(
            tilt_deg=[self.alpha_deg] * 4,
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=[0.0] * 4,
        )


class PosPropController:
    """Belly-down unidirectional positive-thrust controller with LPF cos(alpha)-compensated load balancing."""

    def __init__(
        self,
        alpha_f_deg: float = 46.0,
        alpha_r_deg: float = 56.0,
        target_fn_N: float = 44.0,
        bias_fn_f_N: float = 0.0,
        rate: float = 5.8,
        min_wheel_guard_N: float = 1.2,
        kp_pitch_load: float = 0.06,
        ki_pitch_load: float = 0.12,
        kp_roll_load: float = 0.06,
        ki_roll_load: float = 0.12,
        kp_guard: float = 1.5,
        kp_yaw: float = 3.5,
        kd_yaw: float = 0.9,
        head_cap_deg: float = 4.75,
        kp_head_tilt: float = 1.5,
        max_per_rotor_N: float = 32.0,
    ):
        self.alpha_f = float(alpha_f_deg)
        self.alpha_r = float(alpha_r_deg)
        self.target_fn_N = float(target_fn_N)
        self.bias_fn_f_N = float(bias_fn_f_N)
        self.rate = float(rate)
        self.min_wheel_guard_N = float(min_wheel_guard_N)
        self.kp_pitch_load = float(kp_pitch_load)
        self.ki_pitch_load = float(ki_pitch_load)
        self.kp_roll_load = float(kp_roll_load)
        self.ki_roll_load = float(ki_roll_load)
        self.kp_guard = float(kp_guard)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.head_cap_deg = float(head_cap_deg)
        self.kp_head_tilt = float(kp_head_tilt)
        self.max_per_rotor_N = float(max_per_rotor_N)
        self._trim_fn = 0.0
        self._trim_p = 0.0
        self._trim_r = 0.0
        self._trim_y = 0.0
        self._d_alpha = 0.0
        self._lpf_load: np.ndarray | None = None
        self._lpf_head: float | None = None
        self._prev_f: np.ndarray | None = None

    def command(self, plant: ClimbPlant) -> dict:
        loads_raw = np.asarray(plant.wall_load, dtype=float)
        if self._lpf_load is None:
            self._lpf_load = loads_raw.copy()
        else:
            self._lpf_load = 0.85 * self._lpf_load + 0.15 * loads_raw
        loads = self._lpf_load
        n_f = float(loads[0] + loads[1])
        n_r = float(loads[2] + loads[3])
        n_l = float(loads[0] + loads[3])
        n_ri = float(loads[1] + loads[2])
        n_min = float(np.min(loads))

        # Attitude guard (filtered, slew-limited)
        head_err_raw, _ = plant.attitude_errors()
        self._lpf_head = head_err_raw if self._lpf_head is None else (0.85 * self._lpf_head + 0.15 * head_err_raw)
        err_h = self._lpf_head - self.head_cap_deg
        da_step = self.kp_head_tilt * err_h * 0.02 if err_h > 0.0 else 0.4 * err_h * 0.02
        self._d_alpha = float(np.clip(self._d_alpha + np.clip(da_step, -0.08, 0.08), -1.0, 4.0))
        af_c = float(np.clip(self.alpha_f + 0.5 * self._d_alpha, 40.0, 88.0))
        ar_c = float(np.clip(self.alpha_r - 0.5 * self._d_alpha, 42.0, 89.0))
        cf = max(0.25, math.cos(math.radians(af_c)))
        cr = max(0.25, math.cos(math.radians(ar_c)))

        # Gentle total-normal-thrust guard when min wheel load drops below threshold
        eg = self.min_wheel_guard_N - n_min
        if eg > 0.0:
            self._trim_fn = float(np.clip(self._trim_fn + self.kp_guard * eg * 0.02, 0.0, self.target_fn_N))
        else:
            self._trim_fn = max(0.0, self._trim_fn + 0.3 * eg * 0.02)

        # Balance normal loads smoothly in wall-normal force units (N)
        self._trim_p = float(np.clip(self._trim_p + self.ki_pitch_load * (n_f - n_r) * 0.02, -12.0, 12.0))
        self._trim_r = float(np.clip(self._trim_r + self.ki_roll_load * (n_l - n_ri) * 0.02, -8.0, 8.0))

        # Prop lateral-force yaw mix: at tilt alpha, (r x F_side)_z = +x*sin(alpha)*SPIN*df
        # (+0.24 m >> -KQ = -0.019 m), so NEGATIVE dy_n*SPIN turns RIGHT to cancel head_y > 0!
        head_y, omega_N = _heading_yaw_terms(plant)
        self._trim_y = float(np.clip(self._trim_y - 3.0 * head_y * 0.02, -3.0, 3.0))
        dy_n = float(np.clip(-4.0 * head_y - 1.0 * omega_N + self._trim_y, -4.0, 4.0))

        fn_tot = max(0.0, self.target_fn_N - self._trim_fn)
        dp_n = 0.25 * (self.bias_fn_f_N + self.kp_pitch_load * (n_f - n_r) + self._trim_p)
        dr_n = 0.25 * (self.kp_roll_load * (n_l - n_ri) + self._trim_r)
        fn_each = 0.25 * fn_tot

        fn_cmd = np.array([
            fn_each + dp_n + dr_n + 0.25 * dy_n,  # FL (SPIN=+1)
            fn_each + dp_n - dr_n - 0.25 * dy_n,  # FR (SPIN=-1)
            fn_each - dp_n - dr_n + 0.25 * dy_n,  # RR (SPIN=+1)
            fn_each - dp_n + dr_n - 0.25 * dy_n,  # RL (SPIN=-1)
        ], dtype=float)
        f_tgt = np.clip(fn_cmd / np.array([cf, cf, cr, cr]), 0.0, self.max_per_rotor_N)
        if self._prev_f is None:
            f_cmd = f_tgt
        else:
            f_cmd = self._prev_f + np.clip(f_tgt - self._prev_f, -1.2, 1.2)
        self._prev_f = f_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, allow_reverse=False)

        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -1.5, 1.5))
        w_cmd = np.clip([self.rate - steer, self.rate + steer, self.rate + steer, self.rate - steer], -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)

        return dict(
            tilt_deg=[af_c, af_c, ar_c, ar_c],
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )


class BackPropController:
    """Back-down positive-thrust controller (for R15-style comparison)."""

    def __init__(
        self,
        alpha_f_deg: float = 18.0,
        alpha_r_deg: float = 18.0,
        per_prop_N: float = 20.0,
        rate: float = 5.5,
        kp_yaw: float = 4.0,
        kd_yaw: float = 0.8,
        kp_pitch_load: float = 0.15,
    ):
        self.alpha_f = float(alpha_f_deg)
        self.alpha_r = float(alpha_r_deg)
        self.per_prop_N = float(per_prop_N)
        self.rate = float(rate)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.kp_pitch_load = float(kp_pitch_load)

    def command(self, plant: ClimbPlant) -> dict:
        loads = plant.wall_load
        # In back-down, positive thrust presses wheels INTO wall. If N_f < N_r, increase front thrust.
        dp = float(np.clip(self.kp_pitch_load * ((loads[2] + loads[3]) - (loads[0] + loads[1])), -8.0, 8.0))
        f_cmd = np.clip([self.per_prop_N + dp, self.per_prop_N + dp, self.per_prop_N - dp, self.per_prop_N - dp], 0.0, 35.0)
        prop_cmd = thrust_to_prop_cmd(f_cmd, allow_reverse=False)
        head_y, omega_N = _heading_yaw_terms(plant)
        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -1.5, 1.5))
        w_cmd = np.clip([-(self.rate - steer), -(self.rate + steer), -(self.rate + steer), -(self.rate - steer)], -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(
            tilt_deg=[self.alpha_f, self.alpha_f, self.alpha_r, self.alpha_r],
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )


class RevPropController:
    """Research reversible-prop controller (belly-down, alpha_f > alpha_r -> nose into wall).

    Includes real-time head_err tilt compensation (cancels elastic arm flex under high press load)
    and wheel-load balancing.
    """

    def __init__(
        self,
        alpha_f_deg: float = 72.0,
        alpha_r_deg: float = 60.0,
        f_f_N: float = -35.0,
        f_r_N: float = -35.0,
        eta_rev: float = 0.70,
        rate: float = 5.8,
        min_wheel_guard_N: float = 2.0,
        kp_pitch_load: float = 0.12,
        kp_roll_load: float = 0.08,
        kp_yaw: float = 4.0,
        kd_yaw: float = 1.0,
        head_cap_deg: float = 4.72,
        kp_head_tilt: float = 5.0,
        max_pos_N: float = 10.0,
        max_neg_N: float = -50.0,
    ):
        self.alpha_f = float(alpha_f_deg)
        self.alpha_r = float(alpha_r_deg)
        self.f_f_N = float(f_f_N)
        self.f_r_N = float(f_r_N)
        self.eta_rev = float(eta_rev)
        self.rate = float(rate)
        self.min_wheel_guard_N = float(min_wheel_guard_N)
        self.kp_pitch_load = float(kp_pitch_load)
        self.kp_roll_load = float(kp_roll_load)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.head_cap_deg = float(head_cap_deg)
        self.kp_head_tilt = float(kp_head_tilt)
        self.max_pos_N = float(max_pos_N)
        self.max_neg_N = float(max_neg_N)
        self._guard_neg = 0.0
        self._d_alpha = 0.0
        self._trim_y = 0.0
        self._lpf_load: np.ndarray | None = None
        self._lpf_head: float | None = None
        self._prev_f: np.ndarray | None = None

    def command(self, plant: ClimbPlant) -> dict:
        loads_raw = np.asarray(plant.wall_load, dtype=float)
        if self._lpf_load is None:
            self._lpf_load = loads_raw.copy()
        else:
            self._lpf_load = 0.85 * self._lpf_load + 0.15 * loads_raw
        loads = self._lpf_load
        n_f = float(loads[0] + loads[1])
        n_r = float(loads[2] + loads[3])
        n_l = float(loads[0] + loads[3])
        n_ri = float(loads[1] + loads[2])
        n_min = float(np.min(loads))

        # Elastic flex under press load widens head_err; smoothly regulate af - ar so head_err <= head_cap_deg
        head_err_raw, _ = plant.attitude_errors()
        self._lpf_head = head_err_raw if self._lpf_head is None else (0.85 * self._lpf_head + 0.15 * head_err_raw)
        err_h = self._lpf_head - self.head_cap_deg
        da_step = self.kp_head_tilt * err_h * 0.02 if err_h > 0.0 else 0.8 * err_h * 0.02
        self._d_alpha = float(np.clip(self._d_alpha + np.clip(da_step, -0.10, 0.10), -2.0, 6.0))
        af_c = float(np.clip(self.alpha_f - 0.5 * self._d_alpha, 42.0, 89.0))
        ar_c = float(np.clip(self.alpha_r + 0.5 * self._d_alpha, 40.0, 88.0))

        eg = self.min_wheel_guard_N - n_min
        if eg > 0.0:
            self._guard_neg = float(np.clip(self._guard_neg + 1.0 * eg * 0.02, 0.0, 10.0))
        else:
            self._guard_neg = max(0.0, self._guard_neg + 0.3 * eg * 0.02)

        dp = float(np.clip(self.kp_pitch_load * (n_f - n_r), -6.0, 6.0))
        dr = float(np.clip(self.kp_roll_load * (n_l - n_ri), -4.0, 4.0))

        head_y, omega_N = _heading_yaw_terms(plant)
        self._trim_y = float(np.clip(self._trim_y - 3.0 * head_y * 0.02, -4.0, 4.0))
        dy = float(np.clip(-4.0 * head_y - 1.0 * omega_N + self._trim_y, -5.0, 5.0))

        f_tgt = np.array([
            self.f_f_N - self._guard_neg + dp + dr + dy,
            self.f_f_N - self._guard_neg + dp - dr - dy,
            self.f_r_N - self._guard_neg - dp - dr + dy,
            self.f_r_N - self._guard_neg - dp + dr - dy,
        ], dtype=float)
        f_tgt = np.clip(f_tgt, self.max_neg_N, self.max_pos_N)
        if self._prev_f is None:
            f_cmd = f_tgt
        else:
            f_cmd = self._prev_f + np.clip(f_tgt - self._prev_f, -1.5, 1.5)
        self._prev_f = f_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=self.eta_rev, allow_reverse=True)

        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -2.0, 2.0))
        w_cmd = np.clip([self.rate - steer, self.rate + steer, self.rate + steer, self.rate - steer], -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)

        return dict(
            tilt_deg=[af_c, af_c, ar_c, ar_c],
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )


class TransitionController:
    """Ground-to-wall transition wrapper around a steady wall-climb controller."""

    def __init__(
        self,
        climb_ctrl,
        approach_rate: float = 2.0,
        blend_s: float = 0.8,
        target_alpha_f: float = 90.0,
        target_alpha_r: float = 90.0,
        use_prop: bool = False,
    ):
        self.climb_ctrl = climb_ctrl
        self.approach_rate = float(approach_rate)
        self.blend_s = float(blend_s)
        self.target_alpha_f = float(target_alpha_f)
        self.target_alpha_r = float(target_alpha_r)
        self.use_prop = bool(use_prop)
        self.wall_entered_t: float | None = None
        self._wall_streak = 0

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        loads = plant.wall_load
        # Check if floor contact is completely gone and all 4 wheels are on wall_0
        on_floor = any(
            (int(c.geom1) == plant.floor_id or int(c.geom2) == plant.floor_id)
            for c in plant.data.contact
        )
        all_wall = bool(np.all(loads > 0.1))

        if self.wall_entered_t is None:
            if all_wall and not on_floor:
                self._wall_streak += 1
                if self._wall_streak >= 3:
                    self.wall_entered_t = t
            else:
                self._wall_streak = 0

            # Approach phase: straight at alpha=90 deg, zero thrust
            head_y, omega_N = _heading_yaw_terms(plant)
            steer = float(np.clip(3.0 * head_y + 0.5 * omega_N, -1.0, 1.0))
            rate = self.approach_rate
            if all_wall:
                rate = max(rate, 4.0)
            w_cmd = np.clip([rate - steer, rate + steer, rate + steer, rate - steer], -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
            return dict(
                tilt_deg=[90.0] * 4,
                swing_deg=[0.0] * 4,
                wheel_rad_s=w_cmd.tolist(),
                prop_rad_s=[0.0] * 4,
            )

        # Blend phase into steady wall-climb controller
        u = _smoothstep((t - self.wall_entered_t) / max(1e-3, self.blend_s))
        c_cmd = self.climb_ctrl.command(plant)
        af = 90.0 + u * (self.target_alpha_f - 90.0)
        ar = 90.0 + u * (self.target_alpha_r - 90.0)
        w_cmd = (1.0 - u) * self.approach_rate + u * np.asarray(c_cmd["wheel_rad_s"], dtype=float)
        if self.use_prop:
            p_cmd = u * np.asarray(c_cmd["prop_rad_s"], dtype=float)
        else:
            p_cmd = np.zeros(4)
        return dict(
            tilt_deg=[af, af, ar, ar],
            swing_deg=[0.0] * 4,
            wheel_rad_s=np.clip(w_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S).tolist(),
            prop_rad_s=p_cmd.tolist(),
        )
