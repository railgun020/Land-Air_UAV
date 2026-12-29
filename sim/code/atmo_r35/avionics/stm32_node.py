"""Pixhawk 6C / STM32H743 300/400 Hz truth-free real-time inner loop & load observer (R35).

R35 P0/P1/P2 upgrades over R34 (strictly truth-free, zero plant imports):
  - P0: Eliminated yaw_arm deadzone (angle in [0.20, 1.02]) and zero-crossing sign flip
        using Tikhonov-regularized smooth allocation + PID yaw damping across morphing.
  - P0: Removed unconditional `az = max(az, 15.0)` climb spike; rotated world-frame velocity
        error via R(yaw)^T in AIR_CRUISE and paused forward speed when |yaw_err| > 20 deg.
  - P0: Dynamic thrust headroom budgeting so collective thrust never starves roll/pitch/yaw
        differential authority under harsh/stress bus voltage sag.
  - P0: Safe Watchdog HOLD_DERATE in air modes (never freezes tilt in high-angle transition).
  - P0: Wheel-assisted escape when paused at 36 deg low-voltage takeoff (paired with Jetson
        timeout fallback to SLOPE_ASSIST).
  - P1: STEP_HOP_ASSIST mode with IMU shock detection (a_x < -4 m/s^2) and front-heavy lift.
  - P1: ASYM_MORPH mode (widened track at alpha=62 deg + active roll differential prop damping).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from atmo_r11.hw2.physics import FRONT, KF, KQ, KT, SIDE, SPIN
from atmo_r35.avionics.link import (
    JetsonToStm32Packet,
    Stm32ToJetsonPacket,
    WatchdogState,
)
from atmo_r35.avionics.sensors import AvionicsSensorFrame, assert_no_truth_leak

NOMINAL_MASS_KG = 6.2808
GRAVITY_MPS2 = 9.81
WHEEL_RADIUS_M = 0.159
WHEEL_MAX_RAD_S = 6.042
PROP_MAX_RAD_S = 1600.0
X_WHEEL_HALF_M = 0.32415
I_XX_NOM = 0.24
I_YY_NOM = 0.36


def _rot_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _wall_frame_vectors(theta_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    th = math.radians(theta_deg)
    T = np.array([math.cos(th), 0.0, math.sin(th)], dtype=float)
    S = np.array([0.0, 1.0, 0.0], dtype=float)
    N = np.array([-math.sin(th), 0.0, math.cos(th)], dtype=float)
    return T, S, N


def _thrust_to_prop_cmd(force_N: np.ndarray, eta_rev: float = 0.70, allow_reverse: bool = False) -> np.ndarray:
    f = np.asarray(force_N, dtype=float)
    if not allow_reverse:
        f = np.maximum(0.0, f)
        w = np.sqrt(f / KF)
        cmd = np.where(f > 1e-9, w + (KQ * f) / 0.009, 0.0)
        return np.clip(cmd, 0.0, PROP_MAX_RAD_S)
    pos = f >= 0.0
    w = np.where(
        pos,
        np.sqrt(np.maximum(0.0, f) / KF),
        -np.sqrt(np.maximum(0.0, -f) / (KF * max(1e-6, eta_rev))),
    )
    cmd = np.where(np.abs(f) > 1e-9, w + (KQ * f) / 0.009, 0.0)
    return np.clip(cmd, -PROP_MAX_RAD_S, PROP_MAX_RAD_S)


class BiquadLPF:
    def __init__(self, fs_hz: float, fc_hz: float, dim: int):
        k = math.tan(math.pi * min(fc_hz, 0.45 * fs_hz) / fs_hz)
        k2 = k * k
        sq2 = math.sqrt(2.0)
        norm = 1.0 / (1.0 + sq2 * k + k2)
        self.b0 = k2 * norm
        self.b1 = 2.0 * self.b0
        self.b2 = self.b0
        self.a1 = 2.0 * (k2 - 1.0) * norm
        self.a2 = (1.0 - sq2 * k + k2) * norm
        self.dim = int(dim)
        self.reset()

    def reset(self, val: np.ndarray | None = None) -> None:
        self._init = val is not None
        if val is None:
            self.x1 = np.zeros(self.dim, dtype=float)
            self.x2 = np.zeros(self.dim, dtype=float)
            self.y1 = np.zeros(self.dim, dtype=float)
            self.y2 = np.zeros(self.dim, dtype=float)
        else:
            v = np.asarray(val, dtype=float)
            self.x1 = v.copy()
            self.x2 = v.copy()
            self.y1 = v.copy()
            self.y2 = v.copy()

    def step(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=float)
        if not self._init:
            self.reset(xv)
            return xv.copy()
        y = self.b0 * xv + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2
        self.x2 = self.x1
        self.x1 = xv
        self.y2 = self.y1
        self.y1 = y
        return y


class DirtyDerivative:
    def __init__(self, dt_s: float, fc_hz: float, dim: int):
        self.dt = float(dt_s)
        self.alpha = math.exp(-2.0 * math.pi * fc_hz * self.dt)
        self.dim = int(dim)
        self.reset()

    def reset(self) -> None:
        self._init = False
        self._prev_x = np.zeros(self.dim, dtype=float)
        self._d = np.zeros(self.dim, dtype=float)

    def step(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=float)
        if not self._init:
            self._init = True
            self._prev_x = xv.copy()
            self._d = np.zeros(self.dim, dtype=float)
            return self._d.copy()
        raw = (xv - self._prev_x) / max(1e-6, self.dt)
        self._prev_x = xv.copy()
        self._d = self.alpha * self._d + (1.0 - self.alpha) * raw
        return self._d.copy()


@dataclass
class ActuatorCmd:
    tilt_deg: list[float]
    swing_deg: list[float]
    wheel_rad_s: list[float]
    prop_rad_s: list[float]


class Stm32InnerLoopNode:
    def __init__(
        self,
        *,
        stm32_hz: int = 300,
        prop_mode: str = "wheel_only",
        orientation: str = "belly",
        eta_rev: float = 0.70,
        theta_wall_deg: float = 0.0,
        i_safe_A: float | None = None,
    ):
        self.stm32_hz = int(stm32_hz)
        self.dt = 1.0 / float(self.stm32_hz)
        self.prop_mode = prop_mode
        self.orientation = orientation
        self.eta_rev = float(eta_rev)
        self.allow_rev = prop_mode == "rev_prop"
        self.theta_wall_deg = float(theta_wall_deg)
        self.i_safe_A = (64.0 if self.allow_rev else 72.0) if i_safe_A is None else float(i_safe_A)

        self._lpf_acc = BiquadLPF(self.stm32_hz, 18.0, 3)
        self._lpf_gyr = BiquadLPF(self.stm32_hz, 35.0, 3)
        self._lpf_whl = BiquadLPF(self.stm32_hz, 22.0, 4)
        self._d_gyr = DirtyDerivative(self.dt, 15.0, 3)
        self._d_whl = DirtyDerivative(self.dt, 15.0, 4)

        self.reset()

    def reset(
        self,
        init_alpha_deg: float | tuple[float, float] = 90.0,
        init_force_N: tuple[float, float, float, float] | None = None,
    ) -> None:
        self._lpf_acc.reset()
        self._lpf_gyr.reset()
        self._lpf_whl.reset()
        self._d_gyr.reset()
        self._d_whl.reset()

        self._tx_seq = 0
        self._last_t_s = 0.0
        self._bf_N = 0.0
        self._vn_hat = 0.0
        self._guard_dump_N = 0.0
        self._int_p_N = 0.0
        self._int_r_N = 0.0
        self._int_y_wall = 0.0
        self._d_alpha_head = 0.0

        self._air_zint = 0.0
        self._air_yaw_int = 0.0
        self._air_yawref: float | None = None
        self._air_cross = 0.0
        self._air_landed = False
        self._air_land_streak = 0
        self._step_pulse_t = 0.0
        if isinstance(init_alpha_deg, (tuple, list)):
            af0, ar0 = float(init_alpha_deg[0]), float(init_alpha_deg[1])
            self._tilt_state = np.array([af0, af0, ar0, ar0], dtype=float)
        else:
            self._tilt_state = np.full(4, float(init_alpha_deg), dtype=float)
        self._prev_f = np.asarray(init_force_N, dtype=float).copy() if init_force_N is not None else np.zeros(4, dtype=float)
        self._prev_wheel_cmd = np.zeros(4, dtype=float)

        self.est_n_tot_N = 0.0
        self.est_f_contact_b = np.zeros(3, dtype=float)
        self.est_dn_fr_N = 0.0
        self.est_dn_lr_N = 0.0
        self.est_s_slip = np.zeros(4, dtype=float)
        self.est_s_all = 0.0
        self.est_vn_mps = 0.0
        self.est_delta_deg = 0.0
        self.est_head_y = 0.0
        self.est_omega_N = 0.0
        self.est_omega_S = 0.0
        self.est_omega_T = 0.0
        self.est_head_err_deg = 0.0
        self.est_landed_impact = False

    def _estimate_loads_and_slip(
        self,
        sensor: AvionicsSensorFrame,
        theta_deg: float,
        is_wall: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a_f = self._lpf_acc.step(np.asarray(sensor.imu_specific_force_b, dtype=float))
        g_f = self._lpf_gyr.step(np.asarray(sensor.imu_gyro_b, dtype=float))
        w_f = self._lpf_whl.step(np.asarray(sensor.wheel_vel_rad_s, dtype=float))
        g_dot = self._d_gyr.step(g_f)
        w_dot = self._d_whl.step(w_f)

        tilt_deg = np.asarray(sensor.tilt_deg, dtype=float)
        tilt_rad = np.deg2rad(tilt_deg)
        a_bar = float(np.mean(tilt_rad))
        pr = np.asarray(sensor.prop_rad_s, dtype=float)

        c_b = np.array([-0.0018, 0.0, 0.0338 - 0.1729 * math.sin(a_bar)], dtype=float)
        a_com_b = a_f + np.cross(g_dot, c_b) + np.cross(g_f, np.cross(g_f, c_b))

        if self.prop_mode == "wheel_only":
            f_est = np.zeros(4, dtype=float)
        elif self.prop_mode == "pos_prop":
            f_est = KF * pr * np.maximum(0.0, pr)
            f_est[pr < 1.0] = 0.0
        else:
            f_est = KF * pr * np.abs(pr) * np.where(pr < 0.0, self.eta_rev, 1.0)
            f_est[np.abs(pr) < 1.0] = 0.0

        F_prop_b = np.zeros(3, dtype=float)
        M_prop_b = np.zeros(3, dtype=float)
        for j in range(4):
            aj = np.array([0.0, float(SIDE[j]) * math.sin(tilt_rad[j]), math.cos(tilt_rad[j])], dtype=float)
            rj = np.array(
                [float(FRONT[j]) * X_WHEEL_HALF_M, float(SIDE[j]) * (0.346 * math.cos(tilt_rad[j]) + 0.180 * math.sin(tilt_rad[j])), 0.0],
                dtype=float,
            ) - c_b
            fj = f_est[j] * aj
            F_prop_b += fj
            M_prop_b += np.cross(rj, fj)

        f_c_b = NOMINAL_MASS_KG * a_com_b - F_prop_b
        roll, pitch, yaw = sensor.imu_rpy_rad
        R_wb = _rot_from_euler_xyz(roll, pitch, yaw)

        if is_wall and theta_deg > 0.5:
            T_w, S_w, N_w = _wall_frame_vectors(theta_deg)
        else:
            T_w = np.array([1.0, 0.0, 0.0])
            S_w = np.array([0.0, 1.0, 0.0])
            N_w = np.array([0.0, 0.0, 1.0])

        N_b = R_wb.T @ N_w
        n_tot_raw = float(np.dot(f_c_b, N_b))

        X_b_w = R_wb[:, 0]
        Y_b_w = R_wb[:, 1]
        Z_b_w = R_wb[:, 2]
        omega_w = R_wb @ g_f
        self.est_head_y = float(X_b_w[1])
        self.est_omega_N = float(np.dot(omega_w, N_w))
        self.est_omega_S = float(np.dot(omega_w, S_w))
        self.est_omega_T = float(np.dot(omega_w, T_w))
        dot_h = float(np.clip(np.dot(X_b_w, T_w), -1.0, 1.0))
        self.est_head_err_deg = math.degrees(math.acos(dot_h))

        if self.orientation == "belly":
            delta_rad = math.atan2(-float(np.dot(X_b_w, N_w)), float(np.dot(X_b_w, T_w)))
            phi_w = math.atan2(float(np.dot(Y_b_w, N_w)), float(np.dot(Z_b_w, N_w)))
        else:
            delta_rad = math.atan2(float(np.dot(X_b_w, N_w)), float(np.dot(X_b_w, T_w)))
            phi_w = math.atan2(-float(np.dot(Y_b_w, N_w)), -float(np.dot(Z_b_w, N_w)))
        self.est_delta_deg = math.degrees(delta_rad)

        w_sign = 1.0 if self.orientation == "belly" else -1.0
        w_fwd = w_sign * w_f
        w_dot_fwd = w_sign * w_dot
        s_slip = np.zeros(4, dtype=float)
        for j in range(4):
            others = np.delete(w_fwd, j)
            w_med = float(np.median(others))
            dw = float(w_fwd[j] - w_med)
            s_slip[j] = float(
                np.clip(max(0.0, dw - 0.55) / 0.65 + max(0.0, float(w_dot_fwd[j]) - 6.0) / 8.0, 0.0, 1.0)
            )
        self.est_s_slip = s_slip

        if is_wall and sensor.t_s >= 0.25 and float(np.max(s_slip)) < 0.25 and abs(float(np.dot(omega_w, S_w))) < 0.08:
            n_eq = NOMINAL_MASS_KG * GRAVITY_MPS2 * math.cos(math.radians(theta_deg)) - float(np.dot(F_prop_b, N_b))
            alpha_cal = self.dt / 4.0
            self._bf_N = float(np.clip(self._bf_N + alpha_cal * ((n_tot_raw - n_eq) - self._bf_N), -15.0, 15.0))

        self.est_n_tot_N = n_tot_raw - self._bf_N
        self.est_f_contact_b = f_c_b

        w_bar = float(np.mean(w_fwd))
        self.est_s_all = 1.0 if (is_wall and w_bar > 5.0 and self.est_n_tot_N < 6.0) else 0.0

        af_bar = float(np.mean(tilt_deg[:2]))
        ar_bar = float(np.mean(tilt_deg[2:]))
        delta_geom_rad = math.radians(0.472 * (ar_bar - af_bar)) if self.orientation == "belly" else math.radians(0.20 * (ar_bar - af_bar))
        y_w = 0.346 * math.cos(a_bar) + 0.180 * math.sin(a_bar)
        h_cg = 0.205
        dn_fr_e = float(np.clip((M_prop_b[1] - I_YY_NOM * g_dot[1] + h_cg * f_c_b[0]) / X_WHEEL_HALF_M, -25.0, 25.0))
        dn_lr_e = float(np.clip((I_XX_NOM * g_dot[0] - M_prop_b[0]) / max(0.15, y_w), -20.0, 20.0))
        if self.orientation == "belly":
            self.est_dn_fr_N = 0.65 * dn_fr_e + 80.0 * (delta_rad - delta_geom_rad)
            self.est_dn_lr_N = 0.65 * dn_lr_e - 120.0 * phi_w
        else:
            self.est_dn_fr_N = -0.65 * dn_fr_e - 110.0 * (delta_rad - delta_geom_rad)
            self.est_dn_lr_N = -0.65 * dn_lr_e + 100.0 * phi_w

        a_N_net = float(np.dot(a_com_b, N_b)) - GRAVITY_MPS2 * math.cos(math.radians(theta_deg if is_wall else 0.0))
        self._vn_hat = math.exp(-self.dt / 0.25) * self._vn_hat + a_N_net * self.dt
        self.est_vn_mps = self._vn_hat

        self.est_landed_impact = bool(abs(float(a_f[2]) - GRAVITY_MPS2) > 3.5 and float(np.linalg.norm(g_f)) < 0.8)
        return a_f, g_f, w_fwd, omega_w

    def _slew_tilt(self, target_deg: np.ndarray, max_rate_dps: float) -> np.ndarray:
        step = max_rate_dps * self.dt
        self._tilt_state = np.clip(self._tilt_state + np.clip(target_deg - self._tilt_state, -step, step), 0.0, 90.0)
        return self._tilt_state.copy()

    def _current_and_voltage_guard(self, f_cmd: np.ndarray, prop_meas: np.ndarray, flight_V: float, allow_rev: bool) -> np.ndarray:
        # Smooth low-voltage derating (less cliff-like than R34's 0.35 floor at 11.8 V)
        if flight_V > 1.0 and flight_V < 12.8:
            v_scale = float(np.clip((flight_V - 11.2) / 1.6, 0.45, 1.0))
            f_cmd = f_cmd * v_scale
        w_req = _thrust_to_prop_cmd(f_cmd, eta_rev=self.eta_rev, allow_reverse=allow_rev)
        idle_A = np.minimum(2.0, np.abs(prop_meas) / 460.0)
        dw_up = np.maximum(20.0, (self.i_safe_A - idle_A) * KT / 0.009)
        if allow_rev:
            w_cmd = np.clip(w_req, np.maximum(-PROP_MAX_RAD_S, prop_meas - dw_up), np.minimum(PROP_MAX_RAD_S, prop_meas + dw_up))
        else:
            w_cmd = np.clip(w_req, np.maximum(0.0, prop_meas - 250.0), np.minimum(PROP_MAX_RAD_S, prop_meas + dw_up))
        return w_cmd

    def _est_max_rotor_force_N(self, prop_meas: np.ndarray, flight_V: float) -> float:
        """Conservative truth-free estimate of sustainable per-rotor thrust headroom [N]."""
        if flight_V <= 1.0:
            return 30.0
        # Under voltage sag (< 13.8 V), scale headroom gently so collective thrust leaves room for attitude delta
        v_frac = float(np.clip((flight_V - 11.5) / 3.5, 0.50, 1.0))
        return 22.0 + 14.0 * v_frac

    def step(
        self,
        sensor: AvionicsSensorFrame,
        cmd: JetsonToStm32Packet | None,
        wd: WatchdogState,
        age_s: float,
    ) -> tuple[ActuatorCmd, Stm32ToJetsonPacket]:
        assert_no_truth_leak(sensor)
        self._last_t_s = float(sensor.t_s)
        if cmd is not None:
            assert_no_truth_leak(cmd)

        mode = cmd.mode if cmd is not None else "init"
        is_wall = mode.startswith("wall")
        theta_deg = float(cmd.extra.get("theta_wall_deg", self.theta_wall_deg)) if cmd is not None else self.theta_wall_deg

        a_f, g_f, w_fwd, omega_w = self._estimate_loads_and_slip(sensor, theta_deg=theta_deg, is_wall=is_wall)
        prop_meas = np.asarray(sensor.prop_rad_s, dtype=float)
        tilt_meas = np.asarray(sensor.tilt_deg, dtype=float)
        roll, pitch, yaw = sensor.imu_rpy_rad

        if cmd is None or mode == "init":
            tilt_out = self._slew_tilt(np.full(4, float(self._tilt_state[0])), 20.0)
            act = ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=[0.0] * 4, prop_rad_s=[0.0] * 4)
            return act, self._make_telem(sensor, wd)

        in_hold = wd == WatchdogState.HOLD_DERATE
        in_failsafe = wd in (WatchdogState.SAFE_HOLD, WatchdogState.E_STOP)
        w_ref = float(cmd.wheel_rate_ref_rad_s)
        af_ref = float(cmd.alpha_f_ref_deg)
        ar_ref = float(cmd.alpha_r_ref_deg)
        f_ff = np.asarray(cmd.f_per_rotor_ref_N, dtype=float).copy()
        yaw_rate_gain = 1.0

        # P0 fix: Do NOT freeze tilt in high-angle air transition on HOLD_DERATE!
        if in_hold and not mode.startswith("air"):
            af_ref = float(self._tilt_state[0])
            ar_ref = float(self._tilt_state[2])
            w_ref *= math.exp(-max(0.0, age_s - 0.06) / 0.12)
            yaw_rate_gain = 0.0
        elif in_hold and mode == "air_prep":
            w_ref = 0.0
            yaw_rate_gain = 0.0

        if in_failsafe:
            act = self._failsafe_control(mode, cmd, sensor, a_f, g_f, f_ff, tilt_meas, prop_meas)
        elif mode == "wall_wheel_only":
            act = self._wall_wheel_only(af_ref, ar_ref, w_ref, yaw_rate_gain)
        elif mode == "wall_pos_prop":
            act = self._wall_pos_prop(cmd, af_ref, ar_ref, w_ref, yaw_rate_gain, prop_meas, sensor.flight_V, w_fwd)
        elif mode == "wall_rev_prop":
            act = self._wall_rev_prop(cmd, af_ref, ar_ref, w_ref, yaw_rate_gain, prop_meas, sensor.flight_V, w_fwd)
        elif mode in ("ground", "slope", "air_prep", "step_hop", "asym_morph"):
            act = self._ground_or_slope(cmd, af_ref, ar_ref, w_ref, yaw_rate_gain, prop_meas, sensor.flight_V, a_f, g_f, roll, pitch, yaw, w_fwd)
        elif mode in ("air_takeoff", "air_cruise", "air_land"):
            act = self._air_control(cmd, sensor, g_f, roll, pitch, yaw, tilt_meas, prop_meas, mode, in_hold)
        else:
            tilt_out = self._slew_tilt(np.array([af_ref, af_ref, ar_ref, ar_ref]), 25.0)
            act = ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=[0.0] * 4, prop_rad_s=[0.0] * 4)

        return act, self._make_telem(sensor, wd)

    def _make_telem(self, sensor: AvionicsSensorFrame, wd: WatchdogState) -> Stm32ToJetsonPacket:
        self._tx_seq += 1
        pkt = Stm32ToJetsonPacket(
            seq=self._tx_seq,
            t_tx_s=sensor.t_s,
            sensor=sensor,
            est_f_wall_N=float(self.est_n_tot_N),
            est_f_wall_vec_b=(float(self.est_f_contact_b[0]), float(self.est_f_contact_b[1]), float(self.est_f_contact_b[2])),
            est_slip_flag=bool(np.max(self.est_s_slip) > 0.30),
            est_detach_flag=bool(self.est_s_all > 0.5 or self.est_n_tot_N < 4.0),
            watchdog_state=int(wd),
        )
        assert_no_truth_leak(pkt)
        return pkt

    def _failsafe_control(
        self,
        mode: str,
        cmd: JetsonToStm32Packet,
        sensor: AvionicsSensorFrame,
        a_f: np.ndarray,
        g_f: np.ndarray,
        f_ff: np.ndarray,
        tilt_meas: np.ndarray,
        prop_meas: np.ndarray,
    ) -> ActuatorCmd:
        if mode.startswith("wall"):
            tilt_out = self._tilt_state.copy()
            if self.prop_mode == "wheel_only":
                f_cmd = np.zeros(4)
            elif self.prop_mode == "pos_prop":
                f_cmd = np.maximum(0.0, self._prev_f - 12.0 * self.dt)
            else:
                f_cmd = self._prev_f + np.clip(np.clip(f_ff, -12.0, 0.0) - self._prev_f, -12.0 * self.dt, 12.0 * self.dt)
            self._prev_f = f_cmd.copy()
            p_cmd = self._current_and_voltage_guard(f_cmd, prop_meas, sensor.flight_V, self.allow_rev) if self.prop_mode != "wheel_only" else np.zeros(4)
            self._prev_wheel_cmd *= max(0.0, 1.0 - 2.0 * self.dt)
            return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=np.zeros(4).tolist(), prop_rad_s=p_cmd.tolist())

        if mode in ("air_takeoff", "air_cruise", "air_land"):
            h_est = float(sensor.odom_pos_m[2] - float(cmd.extra.get("z0_ref_m", 0.0)))
            if self._air_landed:
                tilt_out = self._slew_tilt(np.full(4, 90.0), 100.0)
                self._prev_f = np.maximum(0.0, self._prev_f - 25.0 * self.dt)
                p_cmd = self._current_and_voltage_guard(self._prev_f, prop_meas, sensor.flight_V, False)
                return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=[0.0] * 4, prop_rad_s=p_cmd.tolist())
            if self.est_landed_impact and h_est < 0.25:
                self._air_land_streak += 1
                if self._air_land_streak >= 8:
                    self._air_landed = True
            else:
                self._air_land_streak = 0
            # P0 fix: If airborne, drive tilt safely toward 0 deg (hover) while descending gently!
            if h_est >= 0.09:
                tilt_out = self._slew_tilt(np.zeros(4), 70.0)
            else:
                tilt_out = self._slew_tilt(np.full(4, 90.0), 40.0)
            roll, pitch, _ = sensor.imu_rpy_rad
            angle = float(np.mean(np.deg2rad(tilt_meas)))
            thrust = min(22.0, NOMINAL_MASS_KG * 9.35 / (4.0 * max(0.58, math.cos(angle) * math.cos(roll) * math.cos(pitch))))
            mx = -30.0 * roll - 6.0 * float(g_f[0])
            my = -55.0 * pitch - 11.0 * float(g_f[1])
            gain = max(0.3, math.cos(angle))
            delta = SIDE * mx / (4.0 * 0.30 * gain) - FRONT * my / (4.0 * 0.325 * gain)
            f_cmd = np.clip(thrust + np.clip(delta, -6.0, 6.0), 0.0, 28.0)
            self._prev_f = f_cmd.copy()
            p_cmd = self._current_and_voltage_guard(f_cmd, prop_meas, sensor.flight_V, False)
            return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=[0.0] * 4, prop_rad_s=p_cmd.tolist())

        tilt_out = self._slew_tilt(np.full(4, 90.0), 30.0)
        f_cmd = np.maximum(0.0, self._prev_f - 20.0 * self.dt)
        self._prev_f = f_cmd.copy()
        p_cmd = self._current_and_voltage_guard(f_cmd, prop_meas, sensor.flight_V, False) if self.prop_mode != "wheel_only" else np.zeros(4)
        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=[0.0] * 4, prop_rad_s=p_cmd.tolist())

    def _wall_wheel_only(self, af_ref: float, ar_ref: float, w_ref: float, yaw_gain: float) -> ActuatorCmd:
        tilt_out = self._slew_tilt(np.array([af_ref, af_ref, ar_ref, ar_ref]), 18.0)
        steer = float(np.clip(yaw_gain * 4.0 * self.est_head_y + 0.8 * self.est_omega_N, -1.5, 1.5))
        if self.orientation == "belly":
            w_cmd = np.array([w_ref - steer, w_ref + steer, w_ref + steer, w_ref - steer])
        else:
            w_cmd = -np.array([w_ref - steer, w_ref + steer, w_ref + steer, w_ref - steer])
        w_cmd = np.clip(w_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=w_cmd.tolist(), prop_rad_s=[0.0] * 4)

    def _wall_pos_prop(
        self,
        cmd: JetsonToStm32Packet,
        af_ref: float,
        ar_ref: float,
        w_ref: float,
        yaw_gain: float,
        prop_meas: np.ndarray,
        flight_V: float,
        w_fwd: np.ndarray,
    ) -> ActuatorCmd:
        err_h = self.est_head_err_deg - float(cmd.head_cap_deg)
        da_step = 3.0 * err_h * self.dt if err_h > 0.0 else 0.8 * err_h * self.dt
        self._d_alpha_head = float(np.clip(self._d_alpha_head + np.clip(da_step, -0.025, 0.025), -1.0, 5.0))
        af_c = float(np.clip(af_ref + 0.5 * self._d_alpha_head, 40.0, 88.0))
        ar_c = float(np.clip(ar_ref - 0.5 * self._d_alpha_head, 42.0, 89.0))
        tilt_out = self._slew_tilt(np.array([af_c, af_c, ar_c, ar_c]), 18.0)
        cf = max(0.25, math.cos(math.radians(float(tilt_out[0]))))
        cr = max(0.25, math.cos(math.radians(float(tilt_out[2]))))

        fn_tot_ff = max(0.0, float(cmd.fn_total_ref_N))
        n_guard = float(cmd.extra.get("n_guard_N", 10.5))
        if float(self._last_t_s) >= 0.15:
            e_N = max(0.0, n_guard - self.est_n_tot_N) + 22.0 * max(0.0, self.est_vn_mps - 0.015) + 6.0 * self.est_s_all
            if e_N > 0.0:
                self._guard_dump_N = float(np.clip(self._guard_dump_N + min(30.0, 4.5 * e_N) * self.dt, 0.0, fn_tot_ff))
            else:
                self._guard_dump_N = max(0.0, self._guard_dump_N - 4.0 * self.dt)
        else:
            self._guard_dump_N = 0.0

        if bool(cmd.extra.get("golden_trim", False)):
            u_p = float(np.clip(float(cmd.extra.get("bias_fn_f_N", 0.0)) + 4.0 * self.est_omega_S, -10.0, 10.0))
            u_r = float(np.clip(-4.0 * self.est_omega_T, -8.0, 8.0))
        else:
            self._int_p_N = float(np.clip(self._int_p_N + 0.08 * self.est_dn_fr_N * self.dt, -10.0, 10.0))
            self._int_r_N = float(np.clip(self._int_r_N + 0.08 * self.est_dn_lr_N * self.dt, -6.0, 6.0))
            bias_f = float(cmd.extra.get("bias_fn_f_N", 0.0))
            u_p = float(np.clip(bias_f + 0.08 * self.est_dn_fr_N + self._int_p_N + 10.0 * self.est_omega_S, -14.0, 14.0))
            u_r = float(np.clip(0.08 * self.est_dn_lr_N + self._int_r_N - 10.0 * self.est_omega_T, -10.0, 10.0))

        self._int_y_wall = float(np.clip(self._int_y_wall - 3.0 * self.est_head_y * self.dt * yaw_gain, -3.0, 3.0))
        dy_n = float(np.clip(-4.0 * yaw_gain * self.est_head_y - 1.0 * self.est_omega_N + self._int_y_wall, -4.0, 4.0))

        fn_tot = max(0.0, fn_tot_ff - self._guard_dump_N)
        fn_each = 0.25 * fn_tot
        fn_cmd = np.array(
            [
                fn_each + 0.25 * u_p + 0.25 * u_r + 0.25 * dy_n,
                fn_each + 0.25 * u_p - 0.25 * u_r - 0.25 * dy_n,
                fn_each - 0.25 * u_p - 0.25 * u_r + 0.25 * dy_n,
                fn_each - 0.25 * u_p + 0.25 * u_r - 0.25 * dy_n,
            ],
            dtype=float,
        )
        f_slip = np.zeros(4) if bool(cmd.extra.get("golden_trim", False)) else (-4.0 * self.est_s_slip)
        max_r = float(cmd.extra.get("max_per_rotor_N", 34.0))
        f_tgt = np.clip(fn_cmd / np.array([cf, cf, cr, cr]) + f_slip, 0.0, max_r)
        f_cmd = self._prev_f + np.clip(f_tgt - self._prev_f, -120.0 * self.dt, 45.0 * self.dt)
        self._prev_f = f_cmd.copy()
        p_cmd = self._current_and_voltage_guard(f_cmd, prop_meas, flight_V, allow_rev=False)

        steer = float(np.clip(yaw_gain * 3.8 * self.est_head_y + 0.9 * self.est_omega_N, -1.5, 1.5))
        w_raw = np.array([w_ref - steer, w_ref + steer, w_ref + steer, w_ref - steer], dtype=float)
        for j in range(4):
            if self.est_s_slip[j] > 0.35:
                w_med = float(np.median(np.delete(w_fwd, j)))
                w_raw[j] = min(w_raw[j], min(4.40, w_med + 0.55))
        w_cmd = np.clip(w_raw, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=w_cmd.tolist(), prop_rad_s=p_cmd.tolist())

    def _wall_rev_prop(
        self,
        cmd: JetsonToStm32Packet,
        af_ref: float,
        ar_ref: float,
        w_ref: float,
        yaw_gain: float,
        prop_meas: np.ndarray,
        flight_V: float,
        w_fwd: np.ndarray,
    ) -> ActuatorCmd:
        err_h = self.est_head_err_deg - float(cmd.head_cap_deg)
        da_step = 5.5 * err_h * self.dt if err_h > 0.0 else 0.8 * err_h * self.dt
        self._d_alpha_head = float(np.clip(self._d_alpha_head + np.clip(da_step, -0.025, 0.025), -2.0, 6.0))
        if self.orientation == "belly":
            if af_ref >= ar_ref:
                af_c = float(np.clip(af_ref - 0.5 * self._d_alpha_head, 42.0, 89.0))
                ar_c = float(np.clip(ar_ref + 0.5 * self._d_alpha_head, 40.0, 88.0))
            else:
                af_c = float(np.clip(af_ref + 0.5 * self._d_alpha_head, 40.0, 88.0))
                ar_c = float(np.clip(ar_ref - 0.5 * self._d_alpha_head, 42.0, 89.0))
        else:
            af_c = float(np.clip(af_ref - 0.5 * self._d_alpha_head, 3.0, 24.5))
            ar_c = float(np.clip(ar_ref + 0.5 * self._d_alpha_head, 3.0, 24.5))
        tilt_out = self._slew_tilt(np.array([af_c, af_c, ar_c, ar_c]), 18.0)

        f_ff = np.asarray(cmd.f_per_rotor_ref_N, dtype=float)
        n_guard = float(cmd.extra.get("n_guard_N", 10.5))
        e_N = max(0.0, n_guard - self.est_n_tot_N) + 18.0 * max(0.0, self.est_vn_mps - 0.015) + 5.0 * self.est_s_all
        if e_N > 0.0:
            self._guard_dump_N = float(np.clip(self._guard_dump_N + min(20.0, 3.0 * e_N) * self.dt, 0.0, 10.0))
        else:
            self._guard_dump_N = max(0.0, self._guard_dump_N - 3.0 * self.dt)

        is_pos_unload = float(np.mean(f_ff)) > 0.0 and self.orientation == "belly"
        if is_pos_unload:
            cf = max(0.25, math.cos(math.radians(float(tilt_out[0]))))
            cr = max(0.25, math.cos(math.radians(float(tilt_out[2]))))
            guard_vec = -self._guard_dump_N * np.array([1.0 / cf, 1.0 / cf, 1.0 / cr, 1.0 / cr])
            slip_vec = -4.0 * self.est_s_slip
        elif self.orientation == "back":
            guard_vec = +self._guard_dump_N * np.ones(4)
            slip_vec = +4.0 * self.est_s_slip
        else:
            guard_vec = -self._guard_dump_N * np.ones(4)
            slip_vec = np.zeros(4)

        dp = float(np.clip(0.06 * self.est_dn_fr_N + 6.0 * self.est_omega_S, -6.0, 6.0))
        dr = float(np.clip(0.06 * self.est_dn_lr_N - 6.0 * self.est_omega_T, -4.0, 4.0))
        self._int_y_wall = float(np.clip(self._int_y_wall - 3.0 * self.est_head_y * self.dt * yaw_gain, -4.0, 4.0))
        dy = float(np.clip(-4.0 * yaw_gain * self.est_head_y - 1.0 * self.est_omega_N + self._int_y_wall, -5.0, 5.0))
        if self.orientation == "back":
            dp, dr, dy = -dp, -dr, -dy
        elif not is_pos_unload:
            dp = float(np.clip(6.0 * self.est_omega_S, -4.0, 4.0))
            dr = float(np.clip(-6.0 * self.est_omega_T, -3.0, 3.0))

        f_tgt = np.array(
            [
                f_ff[0] + guard_vec[0] + slip_vec[0] + dp + dr + dy,
                f_ff[1] + guard_vec[1] + slip_vec[1] + dp - dr - dy,
                f_ff[2] + guard_vec[2] + slip_vec[2] - dp - dr + dy,
                f_ff[3] + guard_vec[3] + slip_vec[3] - dp + dr - dy,
            ],
            dtype=float,
        )
        max_neg = float(cmd.extra.get("max_neg_N", -50.0))
        max_pos = float(cmd.extra.get("max_pos_N", 34.0 if is_pos_unload else 10.0))
        f_tgt = np.clip(f_tgt, max_neg, max_pos)
        f_cmd = self._prev_f + np.clip(f_tgt - self._prev_f, -90.0 * self.dt, 45.0 * self.dt)
        self._prev_f = f_cmd.copy()
        p_cmd = self._current_and_voltage_guard(f_cmd, prop_meas, flight_V, allow_rev=True)

        steer = float(np.clip(yaw_gain * 4.0 * self.est_head_y + 1.0 * self.est_omega_N, -2.0, 2.0))
        if self.orientation == "belly":
            w_raw = np.array([w_ref - steer, w_ref + steer, w_ref + steer, w_ref - steer])
        else:
            w_raw = -np.array([w_ref - steer, w_ref + steer, w_ref + steer, w_ref - steer])
        w_cmd = np.clip(w_raw, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=w_cmd.tolist(), prop_rad_s=p_cmd.tolist())

    def _ground_or_slope(
        self,
        cmd: JetsonToStm32Packet,
        af_ref: float,
        ar_ref: float,
        w_ref: float,
        yaw_gain: float,
        prop_meas: np.ndarray,
        flight_V: float,
        a_f: np.ndarray,
        g_f: np.ndarray,
        roll: float,
        pitch: float,
        yaw: float,
        w_fwd: np.ndarray,
    ) -> ActuatorCmd:
        self._air_zint = 0.0
        self._air_yaw_int = 0.0
        self._air_yawref = None
        self._air_cross = 0.0
        self._air_landed = False
        self._air_land_streak = 0

        max_rate = float(cmd.extra.get("tilt_rate_dps", 75.0))
        tilt_out = self._slew_tilt(np.array([af_ref, af_ref, ar_ref, ar_ref]), max_rate)

        yaw_err = math.atan2(math.sin(float(cmd.yaw_ref_rad) - yaw), math.cos(float(cmd.yaw_ref_rad) - yaw))
        # Strict negative feedback: verified FL/RL = w-steer, FR/RR = w+steer turns LEFT (+yaw)
        # => positive yaw_err (need LEFT turn) requires positive steer!
        steer_gain = 6.0 if cmd.mode in ("asym_morph", "step_hop") else 4.8
        steer = float(np.clip(yaw_gain * (steer_gain * yaw_err - 1.2 * self.est_omega_N), -2.5, 2.5))
        w_raw = np.array([w_ref - steer, w_ref + steer, w_ref + steer, w_ref - steer], dtype=float)
        # Slip-rate limiting on rocky/uneven slopes
        if cmd.mode in ("slope", "step_hop", "asym_morph"):
            for j in range(4):
                if self.est_s_slip[j] > 0.35:
                    w_med = float(np.median(np.delete(w_fwd, j)))
                    w_raw[j] = min(w_raw[j], max(0.0, w_med + 0.6))
        w_cmd = np.clip(w_raw, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)

        if not cmd.use_prop or self.prop_mode == "wheel_only":
            f_tgt = np.zeros(4)
            self._prev_f = self._prev_f + np.clip(f_tgt - self._prev_f, -60.0 * self.dt, 40.0 * self.dt)
            p_cmd = self._current_and_voltage_guard(self._prev_f, prop_meas, flight_V, False) if float(np.max(self._prev_f)) > 0.2 else np.zeros(4)
        else:
            f_ff = np.asarray(cmd.f_per_rotor_ref_N, dtype=float).copy()
            wx, wy = float(g_f[0]), float(g_f[1])

            if cmd.mode == "step_hop":
                # P1: Detect frontal curb impact (a_x < -4 m/s^2 or sharp pitch spike) -> brief front-lift pulse
                if float(a_f[0]) < -4.0 or abs(wy) > 1.2:
                    self._step_pulse_t = 0.28
                else:
                    self._step_pulse_t = max(0.0, self._step_pulse_t - self.dt)
                pulse = 7.0 if self._step_pulse_t > 0.0 else 0.0
                dp = float(np.clip(pulse - 18.0 * pitch - 6.0 * wy, -8.0, 12.0))
                dr = float(np.clip(-20.0 * roll - 5.0 * wx, -6.0, 6.0))
                dy = float(np.clip(4.0 * yaw_err - 1.2 * self.est_omega_N, -3.5, 3.5))
                guard = max(0.0, 5.0 - self.est_n_tot_N) * 0.45
            elif cmd.mode == "asym_morph":
                # P1: Active differential roll prop damping + strong prop yaw hold countering morph scrub torque
                dp = float(np.clip(-16.0 * pitch - 5.0 * wy, -5.0, 5.0))
                dr = float(np.clip(-28.0 * roll - 6.5 * wx, -8.0, 8.0))
                dy = float(np.clip(7.5 * yaw_err - 2.0 * self.est_omega_N, -5.5, 5.5))
                guard = max(0.0, 6.0 - self.est_n_tot_N) * 0.5
            else:
                guard = max(0.0, 6.0 - self.est_n_tot_N) * 0.5
                dp = float(np.clip(0.05 * self.est_dn_fr_N - 4.0 * wy, -5.0, 5.0))
                dr = float(np.clip(0.05 * self.est_dn_lr_N - 4.0 * wx, -4.0, 4.0))
                dy = float(np.clip(5.0 * yaw_err - 1.5 * self.est_omega_N, -4.5, 4.5))

            f_tgt = np.clip(
                np.array(
                    [
                        f_ff[0] - guard + dp + dr + dy,
                        f_ff[1] - guard + dp - dr - dy,
                        f_ff[2] - guard - dp - dr + dy,
                        f_ff[3] - guard - dp + dr - dy,
                    ]
                ),
                0.0,
                32.0,
            )
            self._prev_f = self._prev_f + np.clip(f_tgt - self._prev_f, -90.0 * self.dt, 60.0 * self.dt)
            p_cmd = self._current_and_voltage_guard(self._prev_f, prop_meas, flight_V, False)

        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=w_cmd.tolist(), prop_rad_s=p_cmd.tolist())

    def _air_control(
        self,
        cmd: JetsonToStm32Packet,
        sensor: AvionicsSensorFrame,
        g_f: np.ndarray,
        roll: float,
        pitch: float,
        yaw: float,
        tilt_meas: np.ndarray,
        prop_meas: np.ndarray,
        mode: str,
        in_hold: bool,
    ) -> ActuatorCmd:
        """300 Hz truth-free flight inner loop with P0 fixes."""
        deploy = mode == "air_land"
        cur_alpha_deg = float(np.mean(tilt_meas))
        # Use gentler tilt rate while wheels still scrub ground (> 58 deg) to reduce morph yaw kick
        tilt_rate = 106.0 if deploy else (58.0 if cur_alpha_deg > 58.0 else 100.0)
        target_alpha = 90.0 if deploy else 0.0
        h_est = float(sensor.odom_pos_m[2] - float(cmd.extra.get("z0_ref_m", 0.0)))
        tk_elapsed = float(cmd.extra.get("takeoff_elapsed_s", 0.0))

        # P0 Watchdog HOLD_DERATE fix: NEVER freeze tilt in high-angle air transition
        if in_hold:
            if not deploy and h_est >= 0.09:
                tilt_out = self._slew_tilt(np.zeros(4), 65.0)
            elif deploy and abs(roll) < 0.31 and abs(pitch) < 0.31:
                tilt_out = self._slew_tilt(np.full(4, 90.0), 55.0)
            elif not deploy:
                tilt_out = self._slew_tilt(np.full(4, 36.0), 40.0)
            else:
                tilt_out = self._slew_tilt(np.zeros(4), 50.0)
        elif not deploy and float(np.mean(tilt_meas)) <= 36.0 and h_est < 0.09:
            # Stay at safe 36 deg clearance while waiting to lift off
            tilt_out = self._tilt_state.copy()
        elif deploy and (abs(roll) > 0.28 or abs(pitch) > 0.28) and h_est > 0.14:
            # Hold morphing slightly if attitude is perturbed mid-air during landing
            tilt_out = self._slew_tilt(np.zeros(4), 55.0)
        else:
            tilt_out = self._slew_tilt(np.full(4, target_alpha), tilt_rate)

        angle = float(np.mean(np.deg2rad(tilt_meas)))
        wx, wy, wz = float(g_f[0]), float(g_f[1]), float(g_f[2])

        # Wheel gentle spin ready for landing; also gentle wheel assist if stuck at 36 deg on takeoff
        vx_w = float(cmd.extra.get("vx_ref_mps", 0.0))
        if deploy and angle > 1.2:
            wheel_out = np.clip([vx_w / WHEEL_RADIUS_M] * 4, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        elif not deploy and angle > 0.55 and tk_elapsed > 0.6 and h_est < 0.09:
            wheel_out = np.full(4, 2.5, dtype=float)
        else:
            wheel_out = np.zeros(4, dtype=float)

        # Avoid abrupt prop cutoff during landing if still tilted or airborne
        if deploy and angle > 1.23 and (h_est < 0.18 or (abs(roll) < 0.20 and abs(pitch) < 0.20)):
            self._air_zint = 0.0
            self._air_yaw_int = 0.0
            self._air_yawref = None
            self._air_cross = 0.0
            self._prev_f.fill(0.0)
            return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=wheel_out.tolist(), prop_rad_s=[0.0] * 4)

        if not deploy and angle > 1.02:
            self._air_zint = 0.0
            self._air_yaw_int = 0.0
            self._air_yawref = yaw
            self._air_cross = 0.0
            self._prev_f.fill(0.0)
            return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=wheel_out.tolist(), prop_rad_s=[0.0] * 4)

        vz_est = float(sensor.odom_vel_mps[2])
        vx_est = float(sensor.odom_vel_mps[0])
        vy_est = float(sensor.odom_vel_mps[1])
        h_ref = float(cmd.extra.get("height_ref_m", 0.85))
        vz_ff = float(min(0.50, float(cmd.extra.get("vz_ref_mps", 0.0))))
        y_err = float(cmd.extra.get("y_ref_m", 0.0)) - float(sensor.odom_pos_m[1])

        vref = float(np.clip(1.55 * (h_ref - h_est) + vz_ff, -0.9, 1.35))
        if deploy:
            vref = -0.37
        err_vz = vref - vz_est
        if angle < 0.40:
            self._air_zint = float(np.clip(self._air_zint + err_vz * self.dt, -0.9, 0.9))

        # P0 fix: Removed unconditional `az = max(az, 15.0)` spike! Smooth ramp during takeoff morph.
        az = GRAVITY_MPS2 + float(np.clip(4.0 * err_vz + 1.8 * self._air_zint, -5.0, 5.2))
        if not deploy and 0.40 < angle <= 1.02:
            # Smooth bounded climb acceleration (no hard 15.0 m/s^2 overshoot to 2.77 m)
            az = float(np.clip(az, GRAVITY_MPS2, GRAVITY_MPS2 + 3.6))

        thrust = NOMINAL_MASS_KG * az / (4.0 * max(0.52, math.cos(angle) * math.cos(roll) * math.cos(pitch)))
        if not deploy and angle > 0.86:
            thrust *= float(np.clip((1.02 - angle) / 0.16, 0.30, 1.0))
        if deploy:
            thrust = min(thrust, 26.0)

        if self._air_yawref is None:
            self._air_yawref = float(cmd.yaw_ref_rad)
        yaw_ref = float(cmd.yaw_ref_rad)
        yaw_err = math.atan2(math.sin(yaw_ref - yaw), math.cos(yaw_ref - yaw))

        # P0 fix: World-frame velocity error rotated by R(yaw)^T; pause forward speed when |yaw_err| > 20 deg
        abs_yerr_deg = math.degrees(abs(yaw_err))
        if mode == "air_cruise":
            if abs_yerr_deg >= 20.0:
                vx_scale = 0.0
            elif abs_yerr_deg <= 10.0:
                vx_scale = 1.0
            else:
                vx_scale = (20.0 - abs_yerr_deg) / 10.0
            vx_w_ref = vx_w * vx_scale
        else:
            vx_w_ref = vx_w * (0.2 if abs_yerr_deg > 18.0 else 1.0)

        vy_w_ref = float(np.clip(1.25 * y_err, -0.75, 0.75))
        ex_w = vx_w_ref - vx_est
        ey_w = vy_w_ref - vy_est
        cy, sy = math.cos(yaw), math.sin(yaw)
        ex_b = cy * ex_w + sy * ey_w
        ey_b = -sy * ex_w + cy * ey_w

        # Integrate body-frame cross-track drift cleanly (with anti-windup)
        drift = -ey_b
        if angle < 0.35:
            self._air_cross = float(np.clip(self._air_cross + drift * self.dt, -0.8, 0.8))

        rref = float(np.clip(0.26 * drift + 0.12 * self._air_cross, -0.32, 0.32))
        pref = float(np.clip(0.20 * ex_b, -0.32, 0.32))
        if angle > 0.35:
            rref *= 0.10
            pref *= 0.10

        mx = 35.0 * (rref - roll) - 6.0 * wx
        my = 65.0 * (pref - pitch) - 11.0 * wy

        # P0 fix: Smooth PID yaw control across ALL angles <= 1.02 rad (no [0.20, 1.02] deadzone!)
        if angle < 0.30:
            self._air_yaw_int = float(np.clip(self._air_yaw_int + yaw_err * self.dt, -0.35, 0.35))
        else:
            self._air_yaw_int *= max(0.0, 1.0 - 2.0 * self.dt)
        mzlim = 0.85 if angle < 0.20 else 0.55
        mz = float(np.clip(12.0 * yaw_err + 1.5 * self._air_yaw_int - 4.5 * wz, -mzlim, mzlim))

        yaw_arm = 0.32 * math.sin(angle) - KQ * math.cos(angle)
        eps_arm = 0.018
        yaw_mix_raw = (mz / 4.0) * yaw_arm / (yaw_arm * yaw_arm + eps_arm * eps_arm)
        yaw_mix_lim = 5.5 if angle < 0.25 else 3.5
        yaw_mix = float(np.clip(yaw_mix_raw, -yaw_mix_lim, yaw_mix_lim))

        gain = max(0.30, math.cos(angle))
        delta = np.clip(
            SIDE * mx / (4.0 * 0.30 * gain) - FRONT * my / (4.0 * 0.325 * gain) + SPIN * yaw_mix,
            -8.5,
            8.5,
        )

        # P0 fix: Reserve differential attitude headroom under voltage sag / max thrust limit
        f_max_est = min(KT * 80.0 / KQ, self._est_max_rotor_force_N(prop_meas, sensor.flight_V))
        d_max = float(np.max(delta))
        if thrust + d_max > f_max_est:
            thrust = max(0.0, f_max_est - d_max)
        f_cmd = np.clip(thrust + delta, 0.0, f_max_est)
        self._prev_f = f_cmd.copy()
        p_cmd = self._current_and_voltage_guard(f_cmd, prop_meas, sensor.flight_V, allow_rev=False)
        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=wheel_out.tolist(), prop_rad_s=p_cmd.tolist())
