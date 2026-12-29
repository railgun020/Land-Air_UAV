"""R35 Plan E unconstrained closed-loop controllers (design.md Section 3).

Implements:
  - FreeTiltPosPropController: belly-down positive-thrust climb without head_cap lock
  - FreeTiltRevPropController: reversible-prop (belly_press / belly_diff / back_unload)
  - DynamicSurgeWallController: 4-phase pulse-and-surge for steep / 90 deg walls
  - WallApproachController: 5-phase ground-to-wall approach (10 deg .. 90 deg)

Every controller exposes:
  - `phase: str`
  - `oracle: bool` and `oracle_signals: list[str]` (honest audit_plan.md R7 tagging)
  - `reset()`
  - `command(plant) -> dict`
"""

from __future__ import annotations

import math
import numpy as np

from .plant import ClimbPlant, DT_CTRL, WHEEL_MAX_RAD_S, thrust_to_prop_cmd


def smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


def slew(prev: np.ndarray | None, target: np.ndarray, max_step: float) -> np.ndarray:
    tgt = np.asarray(target, dtype=float)
    if prev is None:
        return tgt.copy()
    return prev + np.clip(tgt - prev, -float(max_step), float(max_step))


def lpf(prev: np.ndarray | None, raw: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if prev is None:
        return arr.copy()
    a = float(alpha)
    return (1.0 - a) * prev + a * arr


def roll_sign_from_alpha(alpha_deg: float, is_belly: bool) -> float:
    """Empirical roll-load gain sign from MuJoCo Jacobian sweep.

    For belly-down, +dF on left rotors (FL/RL) unloads left wheels for alpha < 60 deg
    (dL_L < 0), crosses zero near alpha ~ 62 deg, and REVERSES for alpha > 64 deg
    because lateral jet torque overtakes normal-thrust lever arm.
    For back-down (alpha <= 25 deg), +dF presses left wheels into wall (dL_L > 0).
    """
    if not is_belly:
        return -1.0
    if alpha_deg <= 58.0:
        return 1.0
    if alpha_deg >= 66.0:
        return -1.0
    # Smooth linear taper through the ~62 deg sign-reversal deadband
    return float((62.0 - alpha_deg) / 4.0)


def heading_yaw_terms(plant: ClimbPlant) -> tuple[float, float]:
    """Return (head_y, omega_N) where head_y > 0 means nose drifted toward world +Y (left)."""
    d = plant.data
    heading = d.xmat[plant.base, 0::3]
    head_y = float(heading[1])
    omega_N = float(np.dot(d.xmat[plant.base].reshape(3, 3) @ d.qvel[3:6], plant.N))
    return head_y, omega_N


class FreeTiltPosPropController:
    """R35 unconstrained belly-down positive-thrust climb controller (no head_cap lock)."""

    def __init__(
        self,
        alpha_f_deg: float = 32.0,
        alpha_r_deg: float = 64.0,
        f_f_N: float | None = None,
        f_r_N: float | None = None,
        target_fn_N: float = 52.0,
        bias_fn_f_N: float = 0.0,
        rate: float = 4.4,
        use_max_thrust: bool = False,
        max_per_rotor_N: float = 40.0,
        use_load_balance: bool = True,
        kp_pitch_load: float = 0.08,
        ki_pitch_load: float = 0.06,
        kp_roll_load: float = 0.08,
        ki_roll_load: float = 0.06,
        min_wheel_guard_N: float = 0.4,
        kp_guard: float = 0.8,
        kp_yaw: float = 3.5,
        kd_yaw: float = 0.9,
        prop_yaw_kp: float = 4.0,
        prop_yaw_kd: float = 1.0,
        prop_slew_N_per_tick: float = 3.0,
        alpha_min_deg: float = 15.0,
        alpha_max_deg: float = 89.0,
        kd_vN: float = 8.0,
        load_lpf_alpha: float = 0.25,
        use_vN_damping: bool = True,
    ):
        self.alpha_f_deg = float(alpha_f_deg)
        self.alpha_r_deg = float(alpha_r_deg)
        self.f_f_N = None if f_f_N is None else float(f_f_N)
        self.f_r_N = None if f_r_N is None else float(f_r_N)
        self.target_fn_N = float(target_fn_N)
        self.bias_fn_f_N = float(bias_fn_f_N)
        self.rate = float(rate)
        self.use_max_thrust = bool(use_max_thrust)
        self.max_per_rotor_N = float(max_per_rotor_N)
        self.use_load_balance = bool(use_load_balance)
        self.kp_pitch_load = float(kp_pitch_load)
        self.ki_pitch_load = float(ki_pitch_load)
        self.kp_roll_load = float(kp_roll_load)
        self.ki_roll_load = float(ki_roll_load)
        self.min_wheel_guard_N = float(min_wheel_guard_N)
        self.kp_guard = float(kp_guard)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.prop_yaw_kp = float(prop_yaw_kp)
        self.prop_yaw_kd = float(prop_yaw_kd)
        self.prop_slew_N_per_tick = float(prop_slew_N_per_tick)
        self.alpha_min_deg = float(alpha_min_deg)
        self.alpha_max_deg = float(alpha_max_deg)
        self.kd_vN = float(kd_vN)
        self.load_lpf_alpha = float(load_lpf_alpha)
        self.use_vN_damping = bool(use_vN_damping)
        self.oracle_signals: list[str] = ["xmat_truth", "gyro_truth"]
        if self.use_load_balance or (self.f_f_N is None and not self.use_max_thrust and self.kp_guard > 0.0):
            self.oracle_signals.append("wall_load")
        if self.use_vN_damping and self.kd_vN > 0.0 and self.f_f_N is None and not self.use_max_thrust:
            self.oracle_signals.append("v_N")
        self.oracle = True
        self.reset()

    def reset(self) -> None:
        self.phase = "FREE_CLIMB"
        self._lpf_load: np.ndarray | None = None
        self._prev_f: np.ndarray | None = None
        self._trim_fn = 0.0
        self._trim_p = 0.0
        self._trim_r = 0.0
        self._trim_y = 0.0

    def command(self, plant: ClimbPlant) -> dict:
        af = float(np.clip(self.alpha_f_deg, self.alpha_min_deg, self.alpha_max_deg))
        ar = float(np.clip(self.alpha_r_deg, self.alpha_min_deg, self.alpha_max_deg))
        cf = max(0.08, math.cos(math.radians(af)))
        cr = max(0.08, math.cos(math.radians(ar)))

        loads_needed = self.use_load_balance or (
            not self.use_max_thrust and self.f_f_N is None and self.kp_guard > 0.0
        )
        if loads_needed:
            self._lpf_load = lpf(self._lpf_load, plant.wall_load, alpha=self.load_lpf_alpha)
            loads = self._lpf_load
            n_f = float(loads[0] + loads[1])
            n_r = float(loads[2] + loads[3])
            n_l = float(loads[0] + loads[3])
            n_ri = float(loads[1] + loads[2])
            n_min = float(np.min(loads))
        else:
            n_f = n_r = n_l = n_ri = n_min = 0.0

        if self.use_max_thrust:
            f_base = np.full(4, self.max_per_rotor_N, dtype=float)
        elif self.f_f_N is not None and self.f_r_N is not None:
            f_base = np.array([self.f_f_N, self.f_f_N, self.f_r_N, self.f_r_N], dtype=float)
        else:
            v_N = max(0.0, float(np.dot(plant.data.qvel[:3], plant.N))) if self.use_vN_damping else 0.0
            eg = max(0.0, self.min_wheel_guard_N - n_min)
            if eg > 0.0:
                self._trim_fn = float(np.clip(self._trim_fn + self.kp_guard * eg * DT_CTRL, 0.0, 22.0))
            else:
                self._trim_fn = max(0.0, self._trim_fn - 0.5 * DT_CTRL)
            fn_tot = max(0.0, self.target_fn_N - self._trim_fn - self.kd_vN * v_N)
            fn_f = 0.25 * (fn_tot + self.bias_fn_f_N)
            fn_r = 0.25 * (fn_tot - self.bias_fn_f_N)
            f_base = np.array([fn_f / cf, fn_f / cf, fn_r / cr, fn_r / cr], dtype=float)

        dp = dr = 0.0
        if self.use_load_balance:
            r_sign = roll_sign_from_alpha(0.5 * (af + ar), is_belly=True)
            self._trim_p = float(np.clip(self._trim_p + self.ki_pitch_load * (n_f - n_r) * DT_CTRL, -12.0, 12.0))
            self._trim_r = float(np.clip(self._trim_r + r_sign * self.ki_roll_load * (n_l - n_ri) * DT_CTRL, -8.0, 8.0))
            dp = 0.25 * (self.kp_pitch_load * (n_f - n_r) + self._trim_p)
            dr = 0.25 * (r_sign * self.kp_roll_load * (n_l - n_ri) + self._trim_r)

        head_y, omega_N = heading_yaw_terms(plant)
        # Empirically verified on MuJoCo (25..85 deg): belly +FLRR (+dy) turns RIGHT (d head_y < 0).
        # Therefore head_y > 0 (nose drifted left) requires POSITIVE dy to turn right.
        self._trim_y = float(np.clip(self._trim_y + 1.5 * head_y * DT_CTRL, -3.0, 3.0))
        dy = float(np.clip(self.prop_yaw_kp * head_y + self.prop_yaw_kd * omega_N + self._trim_y, -5.0, 5.0))

        # Positive thrust belly-down: +dp lifts front (reduces nose-in delta), +dr lifts left
        # Wait: verify design.md 1.2! If n_f > n_r (front heavy), increase front positive thrust to unload front.
        f_tgt = np.clip(
            f_base + np.array([dp + dr + 0.25 * dy, dp - dr - 0.25 * dy, -dp - dr + 0.25 * dy, -dp + dr - 0.25 * dy]),
            0.0,
            self.max_per_rotor_N,
        )
        f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
        self._prev_f = f_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, allow_reverse=False)

        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -2.0, 2.0))
        w_cmd = np.clip(
            [self.rate - steer, self.rate + steer, self.rate + steer, self.rate - steer],
            -WHEEL_MAX_RAD_S,
            WHEEL_MAX_RAD_S,
        )
        return dict(
            tilt_deg=[af, af, ar, ar],
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )


class FreeTiltRevPropController:
    """R35 unconstrained reversible-prop controller (belly_press / belly_diff / back_unload)."""

    def __init__(
        self,
        mode: str = "belly_press",
        alpha_f_deg: float = 82.0,
        alpha_r_deg: float = 50.0,
        f_f_N: float = -35.0,
        f_r_N: float = -35.0,
        eta_rev: float = 0.70,
        rate: float = 1.5,
        use_load_balance: bool = True,
        kp_pitch_load: float = 0.10,
        kp_roll_load: float = 0.08,
        kp_yaw: float = 4.0,
        kd_yaw: float = 1.0,
        max_pos_N: float = 35.0,
        max_neg_N: float = -50.0,
        min_wheel_guard_N: float = 0.8,
        kp_guard: float = 1.0,
        prop_slew_N_per_tick: float = 3.0,
        osc_amp_alpha_deg: float = 0.0,
        osc_freq_hz: float = 0.0,
        load_lpf_alpha: float = 0.20,
    ):
        if mode not in ("belly_press", "belly_diff", "back_unload"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.alpha_f_deg = float(alpha_f_deg)
        self.alpha_r_deg = float(alpha_r_deg)
        self.f_f_N = float(f_f_N)
        self.f_r_N = float(f_r_N)
        self.eta_rev = float(eta_rev)
        self.rate = float(rate)
        self.use_load_balance = bool(use_load_balance)
        self.kp_pitch_load = float(kp_pitch_load)
        self.kp_roll_load = float(kp_roll_load)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.max_pos_N = float(max_pos_N)
        self.max_neg_N = float(max_neg_N)
        self.min_wheel_guard_N = float(min_wheel_guard_N)
        self.kp_guard = float(kp_guard)
        self.prop_slew_N_per_tick = float(prop_slew_N_per_tick)
        self.osc_amp_alpha_deg = float(osc_amp_alpha_deg)
        self.osc_freq_hz = float(osc_freq_hz)
        self.load_lpf_alpha = float(load_lpf_alpha)
        self.oracle_signals: list[str] = ["xmat_truth", "gyro_truth"]
        if self.use_load_balance or self.kp_guard > 0.0:
            self.oracle_signals.append("wall_load")
        self.oracle = True
        self.reset()

    def reset(self) -> None:
        self.phase = f"REV_{self.mode.upper()}"
        self._lpf_load: np.ndarray | None = None
        self._prev_f: np.ndarray | None = None
        self._guard = 0.0
        self._trim_y = 0.0

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        da_osc = (
            self.osc_amp_alpha_deg * math.sin(2.0 * math.pi * self.osc_freq_hz * t)
            if self.osc_freq_hz > 0.0 and self.osc_amp_alpha_deg != 0.0
            else 0.0
        )
        af = float(np.clip(self.alpha_f_deg + da_osc, 0.0, 90.0))
        ar = float(np.clip(self.alpha_r_deg - da_osc, 0.0, 90.0))

        is_belly = plant.orientation == "belly"
        # s_press = +1 when negative F presses wheels INTO wall (belly); -1 when negative F unloads (back)
        s_press = 1.0 if is_belly else -1.0

        if self.use_load_balance or self.kp_guard > 0.0:
            self._lpf_load = lpf(self._lpf_load, plant.wall_load, alpha=self.load_lpf_alpha)
            loads = self._lpf_load
            n_f = float(loads[0] + loads[1])
            n_r = float(loads[2] + loads[3])
            n_l = float(loads[0] + loads[3])
            n_ri = float(loads[1] + loads[2])
            n_min = float(np.min(loads))
        else:
            n_f = n_r = n_l = n_ri = n_min = 0.0

        if self.kp_guard > 0.0:
            eg = max(0.0, self.min_wheel_guard_N - n_min)
            if eg > 0.0:
                self._guard = float(np.clip(self._guard + self.kp_guard * eg * DT_CTRL, 0.0, 12.0))
            else:
                self._guard = max(0.0, self._guard - 0.3 * DT_CTRL)
        else:
            self._guard = 0.0

        dp = dr = 0.0
        if self.use_load_balance:
            r_sign = roll_sign_from_alpha(0.5 * (af + ar), is_belly=is_belly)
            # If front heavy (n_f > n_r): belly adds +F (less press); back adds -F (more unload)
            dp = float(np.clip(s_press * self.kp_pitch_load * (n_f - n_r), -8.0, 8.0))
            dr = float(np.clip(r_sign * self.kp_roll_load * (n_l - n_ri), -6.0, 6.0))

        head_y, omega_N = heading_yaw_terms(plant)
        # Empirically verified on MuJoCo:
        #   belly: +FLRR (+dy) turns RIGHT (d head_y < 0) -> dy = +kp*head_y + kd*omega_N
        #   back:  +FLRR (+dy) turns LEFT  (d head_y > 0) -> dy = -kp*head_y - kd*omega_N
        dy_sign = 1.0 if is_belly else -1.0
        self._trim_y = float(np.clip(self._trim_y + dy_sign * 1.5 * head_y * DT_CTRL, -3.5, 3.5))
        dy = float(np.clip(dy_sign * (2.5 * head_y + 0.8 * omega_N) + self._trim_y, -5.0, 5.0))

        f_base = np.array([self.f_f_N, self.f_f_N, self.f_r_N, self.f_r_N], dtype=float) - s_press * self._guard
        f_tgt = np.clip(
            f_base + np.array([dp + dr + 0.25 * dy, dp - dr - 0.25 * dy, -dp - dr + 0.25 * dy, -dp + dr - 0.25 * dy]),
            self.max_neg_N,
            self.max_pos_N,
        )
        f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
        self._prev_f = f_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=self.eta_rev, allow_reverse=True)

        w_sign = 1.0 if is_belly else -1.0
        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -2.0, 2.0))
        if is_belly:
            # World +Y is FL/RL (left); turn right (head_y>0) -> FL/RL slower, FR/RR faster
            w_cmd = [self.rate - steer, self.rate + steer, self.rate + steer, self.rate - steer]
        else:
            # Back-down flipped around X: FL/RL are on world -Y (right), FR/RR are on world +Y (left)
            # Forward along +T requires negative wheel_rad_s. Turn right -> world left (FR/RR) faster mag, right slower
            w_cmd = [w_sign * (self.rate + steer), w_sign * (self.rate - steer), w_sign * (self.rate - steer), w_sign * (self.rate + steer)]
        w_cmd = np.clip(w_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(
            tilt_deg=[af, af, ar, ar],
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )


class DynamicSurgeWallController:
    """R35 4-phase dynamic pulse-and-surge controller for steep / 90 deg vertical walls.

    Supports `prop_mode='rev_prop'` (press-and-surge primary) and `prop_mode='pos_prop'`
    (including optional `fly_touch=True` vertical launch & wall brush comparison).
    """

    def __init__(
        self,
        prop_mode: str = "rev_prop",
        eta_rev: float = 0.70,
        preload_alpha_deg: tuple[float, float] = (86.0, 86.0),
        surge_alpha_deg: tuple[float, float] = (84.0, 42.0),
        hold_alpha_deg: tuple[float, float] = (82.0, 72.0),
        preload_f_N: tuple[float, float] = (-18.0, -18.0),
        surge_f_N: tuple[float, float] = (-45.0, -45.0),
        hold_f_N: tuple[float, float] = (-14.0, -10.0),
        t_preload_s: float = 0.25,
        pulse_on_s: float = 0.50,
        pulse_off_s: float = 0.30,
        v_retrigger_mps: float = 0.05,
        wheel_rate_rad_s: float = WHEEL_MAX_RAD_S,
        n_recover_N: float = 0.2,
        recover_boost_N: float = -15.0,
        kp_yaw: float = 4.5,
        kd_yaw: float = 1.2,
        prop_slew_N_per_tick: float = 8.0,
        fly_touch: bool = False,
        fly_pitch_t_s: float = 0.8,
        fly_alpha_deg: tuple[float, float] = (20.0, 35.0),
    ):
        if prop_mode not in ("rev_prop", "pos_prop"):
            raise ValueError(f"unsupported prop_mode: {prop_mode}")
        self.prop_mode = prop_mode
        self.eta_rev = float(eta_rev)
        self.preload_alpha_deg = (float(preload_alpha_deg[0]), float(preload_alpha_deg[1]))
        self.surge_alpha_deg = (float(surge_alpha_deg[0]), float(surge_alpha_deg[1]))
        self.hold_alpha_deg = (float(hold_alpha_deg[0]), float(hold_alpha_deg[1]))
        self.preload_f_N = (float(preload_f_N[0]), float(preload_f_N[1]))
        self.surge_f_N = (float(surge_f_N[0]), float(surge_f_N[1]))
        self.hold_f_N = (float(hold_f_N[0]), float(hold_f_N[1]))
        self.t_preload_s = float(t_preload_s)
        self.pulse_on_s = float(pulse_on_s)
        self.pulse_off_s = float(pulse_off_s)
        self.v_retrigger_mps = float(v_retrigger_mps)
        self.wheel_rate_rad_s = float(wheel_rate_rad_s)
        self.n_recover_N = float(n_recover_N)
        self.recover_boost_N = float(recover_boost_N)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.prop_slew_N_per_tick = float(prop_slew_N_per_tick)
        self.fly_touch = bool(fly_touch)
        self.fly_pitch_t_s = float(fly_pitch_t_s)
        self.fly_alpha_deg = (float(fly_alpha_deg[0]), float(fly_alpha_deg[1]))
        self.oracle_signals = ["xmat_truth", "gyro_truth"] if self.fly_touch else ["wall_load", "v_T", "xmat_truth", "gyro_truth"]
        self.oracle = True
        self.reset()

    def reset(self) -> None:
        self.phase = "FLY_LAUNCH" if self.fly_touch else "PRELOAD_CHARGE"
        self._phase_t0 = 0.0
        self._prev_f: np.ndarray | None = None

    def _enter(self, name: str, t: float) -> None:
        self.phase = name
        self._phase_t0 = t

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        dt_in_phase = t - self._phase_t0
        head_y, omega_N = heading_yaw_terms(plant)
        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -2.5, 2.5))

        if self.fly_touch:
            # Explicit flight-dominated comparison on pos_prop (vertical launch -> brush wall)
            if t < self.fly_pitch_t_s:
                self.phase = "FLY_LAUNCH"
                af, ar = self.fly_alpha_deg
                ff, fr = self.surge_f_N
            else:
                self.phase = "FLY_BRUSH"
                af, ar = self.hold_alpha_deg
                ff, fr = self.hold_f_N
            f_tgt = np.clip(np.array([ff, ff, fr, fr], dtype=float), 0.0, 40.0)
            f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
            self._prev_f = f_cmd.copy()
            prop_cmd = thrust_to_prop_cmd(f_cmd, allow_reverse=False)
            w_cmd = np.clip(
                [self.wheel_rate_rad_s - steer, self.wheel_rate_rad_s + steer, self.wheel_rate_rad_s + steer, self.wheel_rate_rad_s - steer],
                -WHEEL_MAX_RAD_S,
                WHEEL_MAX_RAD_S,
            )
            return dict(
                tilt_deg=[af, af, ar, ar],
                swing_deg=[0.0] * 4,
                wheel_rad_s=w_cmd.tolist(),
                prop_rad_s=prop_cmd.tolist(),
            )

        v_T = float(np.dot(plant.data.qvel[:3], plant.T))
        loads = np.asarray(plant.wall_load, dtype=float)
        n_min = float(np.min(loads))

        if self.phase == "PRELOAD_CHARGE":
            if dt_in_phase >= self.t_preload_s:
                self._enter("SURGE_PULSE", t)
        elif self.phase == "SURGE_PULSE":
            if dt_in_phase >= self.pulse_on_s:
                self._enter("STICK_HOLD", t)
        elif self.phase == "STICK_HOLD":
            if n_min < self.n_recover_N and self.prop_mode == "rev_prop":
                self._enter("RECOVERY", t)
            elif dt_in_phase >= self.pulse_off_s or v_T < self.v_retrigger_mps:
                self._enter("SURGE_PULSE", t)
        elif self.phase == "RECOVERY":
            if n_min >= 1.5 or dt_in_phase >= 0.25:
                self._enter("SURGE_PULSE", t)

        if self.phase == "PRELOAD_CHARGE":
            (af, ar), (ff, fr) = self.preload_alpha_deg, self.preload_f_N
        elif self.phase == "SURGE_PULSE":
            (af, ar), (ff, fr) = self.surge_alpha_deg, self.surge_f_N
        elif self.phase == "STICK_HOLD":
            (af, ar), (ff, fr) = self.hold_alpha_deg, self.hold_f_N
        else:
            (af, ar) = self.hold_alpha_deg
            nf = float(loads[0] + loads[1])
            nr = float(loads[2] + loads[3])
            ff = self.hold_f_N[0] + (self.recover_boost_N if nf <= nr else 0.0)
            fr = self.hold_f_N[1] + (self.recover_boost_N if nr < nf else 0.0)

        dy_sign = 1.0 if plant.orientation == "belly" else -1.0
        dy = float(np.clip(dy_sign * (2.5 * head_y + 0.8 * omega_N), -6.0, 6.0))
        f_tgt = np.array([ff + 0.25 * dy, ff - 0.25 * dy, fr + 0.25 * dy, fr - 0.25 * dy], dtype=float)
        if self.prop_mode == "pos_prop":
            f_tgt = np.clip(f_tgt, 0.0, 40.0)
            f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
            self._prev_f = f_cmd.copy()
            prop_cmd = thrust_to_prop_cmd(f_cmd, allow_reverse=False)
        else:
            f_tgt = np.clip(f_tgt, -50.0, 35.0)
            f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
            self._prev_f = f_cmd.copy()
            prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=self.eta_rev, allow_reverse=True)

        w_sign = 1.0 if plant.orientation == "belly" else -1.0
        w_cmd = np.clip(
            w_sign * np.array([
                self.wheel_rate_rad_s - steer,
                self.wheel_rate_rad_s + steer,
                self.wheel_rate_rad_s + steer,
                self.wheel_rate_rad_s - steer,
            ]),
            -WHEEL_MAX_RAD_S,
            WHEEL_MAX_RAD_S,
        )
        return dict(
            tilt_deg=[af, af, ar, ar],
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )


class WallApproachController:
    """R35 5-phase ground-to-wall approach controller (10 deg .. 90 deg)."""

    def __init__(
        self,
        climb_ctrl,
        target_theta_deg: float = 15.0,
        approach_rate: float = 5.5,
        pitch_trigger_dist_m: float = 0.65,
        use_prop_pitch_up: bool = True,
        pitch_up_f_f_N: float = 18.0,
        pitch_up_f_r_N: float = 4.0,
        pitch_up_alpha_f_deg: float = 75.0,
        climb_blend_s: float = 0.8,
        settle_min_load_N: float = 0.1,
        attach_confirm_ticks: int = 3,
        wall_origin_x: float = 4.0,
    ):
        self.climb_ctrl = climb_ctrl
        self.target_theta_deg = float(target_theta_deg)
        self.approach_rate = float(approach_rate)
        self.pitch_trigger_dist_m = float(pitch_trigger_dist_m)
        self.use_prop_pitch_up = bool(use_prop_pitch_up)
        self.pitch_up_f_f_N = float(pitch_up_f_f_N)
        self.pitch_up_f_r_N = float(pitch_up_f_r_N)
        self.pitch_up_alpha_f_deg = float(pitch_up_alpha_f_deg)
        self.climb_blend_s = float(climb_blend_s)
        self.settle_min_load_N = float(settle_min_load_N)
        self.attach_confirm_ticks = int(attach_confirm_ticks)
        self.wall_origin_x = float(wall_origin_x)
        child_sigs = list(getattr(climb_ctrl, "oracle_signals", []))
        self.oracle_signals = sorted(set(["wall_load", "floor_contact", "qpos_x"] + child_sigs))
        self.oracle = True
        self.reset()

    def reset(self) -> None:
        self.phase = "APPROACH"
        self._phase_t0 = 0.0
        self._attach_streak = 0
        self.wall_entered_t: float | None = None
        if hasattr(self.climb_ctrl, "reset"):
            self.climb_ctrl.reset()

    def _enter(self, name: str, t: float) -> None:
        self.phase = name
        self._phase_t0 = t

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        x_base = float(plant.data.qpos[0])
        loads = np.asarray(plant.wall_load, dtype=float)
        on_floor = any(
            (int(c.geom1) == plant.floor_id or int(c.geom2) == plant.floor_id)
            for c in plant.data.contact
        )
        front_wall = bool(loads[0] > 0.05 or loads[1] > 0.05)
        all_wall = bool(np.all(loads > self.settle_min_load_N))

        head_y, omega_N = heading_yaw_terms(plant)
        steer = float(np.clip(3.5 * head_y + 0.8 * omega_N, -1.5, 1.5))

        def _w_cmd(rate: float) -> list[float]:
            return np.clip(
                [rate - steer, rate + steer, rate + steer, rate - steer],
                -WHEEL_MAX_RAD_S,
                WHEEL_MAX_RAD_S,
            ).tolist()

        if self.phase == "APPROACH":
            if (self.wall_origin_x - x_base) <= self.pitch_trigger_dist_m or front_wall:
                self._enter("NOSE_PITCH_UP", t)
            return dict(
                tilt_deg=[90.0] * 4,
                swing_deg=[0.0] * 4,
                wheel_rad_s=_w_cmd(self.approach_rate),
                prop_rad_s=[0.0] * 4,
            )

        if self.phase == "NOSE_PITCH_UP":
            f_cmd = (
                np.array([self.pitch_up_f_f_N, self.pitch_up_f_f_N, self.pitch_up_f_r_N, self.pitch_up_f_r_N])
                if self.use_prop_pitch_up
                else np.zeros(4)
            )
            alpha_p = self.pitch_up_alpha_f_deg if self.use_prop_pitch_up else 90.0
            prop_cmd = thrust_to_prop_cmd(
                f_cmd,
                eta_rev=plant.eta_rev if plant.eta_rev > 0.0 else 0.70,
                allow_reverse=plant.research_reversible,
            )
            if (front_wall and (not on_floor or self.target_theta_deg <= 30.0)) or (
                not on_floor and (t - self._phase_t0) > 0.3
            ):
                self._enter("CLIMB_TRANSITION", t)
            return dict(
                tilt_deg=[alpha_p, alpha_p, 90.0, 90.0],
                swing_deg=[0.0] * 4,
                wheel_rad_s=_w_cmd(WHEEL_MAX_RAD_S),
                prop_rad_s=prop_cmd.tolist(),
            )

        if self.phase == "CLIMB_TRANSITION":
            if all_wall and not on_floor:
                self._attach_streak += 1
                if self._attach_streak >= self.attach_confirm_ticks:
                    self.wall_entered_t = t
                    self._enter("ATTACH_SETTLE", t)
            else:
                self._attach_streak = 0
            c_cmd = self.climb_ctrl.command(plant)
            u = smoothstep((t - self._phase_t0) / max(0.05, self.climb_blend_s))
            tilt = (1.0 - u) * np.array([80.0, 80.0, 90.0, 90.0]) + u * np.asarray(c_cmd["tilt_deg"], dtype=float)
            prop = u * np.asarray(c_cmd["prop_rad_s"], dtype=float)
            wheel = (1.0 - u) * WHEEL_MAX_RAD_S + u * np.asarray(c_cmd["wheel_rad_s"], dtype=float)
            return dict(
                tilt_deg=tilt.tolist(),
                swing_deg=[0.0] * 4,
                wheel_rad_s=np.clip(wheel, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S).tolist(),
                prop_rad_s=prop.tolist(),
            )

        if self.phase == "ATTACH_SETTLE" and (t - self._phase_t0) >= 0.4:
            self._enter("HANDOFF", t)
        return self.climb_ctrl.command(plant)


class BroadsideWallController:
    """R35 Plan E broadside (psi = +-90 deg) wall-climbing controller.

    Exploits R9's +X_b tilt hinge axis: turning the chassis broadside (psi = +-90 deg)
    aligns the tilt axis with wall horizontal S so rotor thrust points directly along +T.
    Supports:
      - mode="stock":     Belly-down psi=-90 deg, FL/RL positive thrust only (up to ~41.9 deg)
      - mode="rev_070":   Belly-down psi=+90 deg, FL/RL rev + FR/RR pos (up to ~81.8 deg)
      - mode="rev_100":   Belly-down psi=+90 deg, FL/RL rev + FR/RR pos (straight up 90 deg!)
      - mode="back_static": Back-down psi=-90 deg, 4x positive thrust static wall hold (90 deg)
    """

    def __init__(
        self,
        mode: str = "rev_100",
        target_yaw_deg: float = 90.0,
        alpha_deg: tuple[float, float, float, float] = (85.0, 90.0, 90.0, 85.0),
        swing_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        forces_N: tuple[float, float, float, float] = (-28.5, 28.5, 28.5, -28.5),
        eta_rev: float = 1.00,
        wheel_base_rad_s: float = 0.0,
        kp_yaw: float = 1.8,
        kd_yaw: float = 0.6,
        use_high_side_guard: bool = False,
        min_high_N: float = 0.35,
        guard_alpha_max_deg: float = 4.0,
        kp_guard_alpha: float = 1.5,
        prop_slew_N_per_tick: float = 8.0,
        use_prop_yaw_trim: bool = True,
        prop_yaw_kp: float = 1.2,
        prop_yaw_kd: float = 0.4,
    ):
        self.mode = str(mode)
        self.target_yaw_deg = float(target_yaw_deg)
        self.alpha_deg = np.asarray(alpha_deg, dtype=float)
        self.swing_deg = np.asarray(swing_deg, dtype=float)
        self.forces_N = np.asarray(forces_N, dtype=float)
        self.eta_rev = float(eta_rev)
        self.wheel_base_rad_s = float(wheel_base_rad_s)
        self.kp_yaw = float(kp_yaw)
        self.kd_yaw = float(kd_yaw)
        self.use_high_side_guard = bool(use_high_side_guard)
        self.min_high_N = float(min_high_N)
        self.guard_alpha_max_deg = float(guard_alpha_max_deg)
        self.kp_guard_alpha = float(kp_guard_alpha)
        self.prop_slew_N_per_tick = float(prop_slew_N_per_tick)
        self.use_prop_yaw_trim = bool(use_prop_yaw_trim)
        self.prop_yaw_kp = float(prop_yaw_kp)
        self.prop_yaw_kd = float(prop_yaw_kd)
        sigs = ["xmat_truth", "gyro_truth"]
        if self.use_high_side_guard:
            sigs.append("wall_load")
        self.oracle_signals = sigs
        self.oracle = True
        self.reset()

    def reset(self) -> None:
        self.phase = f"BROADSIDE_{self.mode.upper()}"
        self._prev_f: np.ndarray | None = None
        self._guard_da = 0.0
        self._lpf_load: np.ndarray | None = None

    def _yaw_error_rad(self, plant: ClimbPlant) -> tuple[float, float]:
        d = plant.data
        R = d.xmat[plant.base].reshape(3, 3)
        heading = R[:, 0]
        S = np.cross(plant.N, plant.T)
        psi = math.atan2(float(np.dot(heading, S)), float(np.dot(heading, plant.T)))
        tgt = math.radians(self.target_yaw_deg)
        err = math.atan2(math.sin(psi - tgt), math.cos(psi - tgt))
        omega_N = float(np.dot(R @ d.qvel[3:6], plant.N))
        return err, omega_N

    def command(self, plant: ClimbPlant) -> dict:
        is_belly = plant.orientation == "belly"
        allow_rev = plant.research_reversible
        err_psi, omega_N = self._yaw_error_rad(plant)

        alpha_cmd = self.alpha_deg.copy()
        if self.use_high_side_guard:
            self._lpf_load = lpf(self._lpf_load, plant.wall_load, alpha=0.25)
            loads = self._lpf_load
            # For psi=+90 belly: high side (+T) is FR/RR (idx 1,2), low side is FL/RL (idx 0,3)
            # For psi=-90 belly: high side (+T) is FL/RL (idx 0,3), low side is FR/RR (idx 1,2)
            if self.target_yaw_deg >= 0.0:
                hi_min = min(float(loads[1]), float(loads[2]))
                low_idx = (0, 3)
            else:
                hi_min = min(float(loads[0]), float(loads[3]))
                low_idx = (1, 2)
            eg = self.min_high_N - hi_min
            if eg > 0.0:
                self._guard_da = float(np.clip(self._guard_da + self.kp_guard_alpha * eg * DT_CTRL, 0.0, self.guard_alpha_max_deg))
            else:
                self._guard_da = max(0.0, self._guard_da - 0.5 * DT_CTRL)
            if is_belly:
                # Reducing alpha on low side (rev thrust) tilts thrust slightly inward toward -N (presses more)
                for idx in low_idx:
                    alpha_cmd[idx] = max(25.0, alpha_cmd[idx] - self._guard_da)
        alpha_cmd = np.clip(alpha_cmd, 0.0, 90.0)

        f_tgt = self.forces_N.copy()
        if self.use_prop_yaw_trim:
            # Tiny front-rear differential along +X_b produces yaw moment around N when thrust points along +-Y_b
            # For psi=+90 belly: +F_T on FL/FR (front +X_b = +S) vs RL/RR (rear -X_b = -S) rotates CW around +N (decreases psi)
            dy = float(np.clip(self.prop_yaw_kp * err_psi + self.prop_yaw_kd * omega_N, -2.5, 2.5))
            if self.target_yaw_deg >= 0.0 and is_belly:
                # FL(-), FR(+) are front; RR(+), RL(-) are rear. Decreasing psi needs more +T at rear -> subtract from front +T
                f_tgt += np.array([dy, -dy, dy, -dy], dtype=float)
            elif self.target_yaw_deg < 0.0 and is_belly:
                # psi=-90 belly: FL/RL active positive thrust (+T); decreasing psi needs more +T at front (FL)
                f_tgt += np.array([dy, 0.0, 0.0, -dy], dtype=float)
            else:
                f_tgt += np.array([0.0, 0.0, 0.0, 0.0], dtype=float)

        if allow_rev:
            f_tgt = np.clip(f_tgt, -50.0, 40.0)
        else:
            f_tgt = np.clip(f_tgt, 0.0, 45.0)
        f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
        self._prev_f = f_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=self.eta_rev, allow_reverse=allow_rev)

        # Gentle wheel differential yaw stabilization (wheels roll along wall horizontal S!)
        steer = float(np.clip(self.kp_yaw * err_psi + self.kd_yaw * omega_N, -1.5, 1.5))
        if is_belly:
            # err_psi > 0 means turned too CCW around +N -> turn CW (left wheels slower, right wheels faster)
            w_cmd = [
                self.wheel_base_rad_s + steer,
                self.wheel_base_rad_s - steer,
                self.wheel_base_rad_s - steer,
                self.wheel_base_rad_s + steer,
            ]
        else:
            # Back-down flipped around X
            w_cmd = [
                -(self.wheel_base_rad_s + steer),
                -(self.wheel_base_rad_s - steer),
                -(self.wheel_base_rad_s - steer),
                -(self.wheel_base_rad_s + steer),
            ]
        w_cmd = np.clip(w_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(
            tilt_deg=alpha_cmd.tolist(),
            swing_deg=self.swing_deg.tolist(),
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )

