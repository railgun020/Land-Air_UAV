"""Physically grounded STM32 (300 Hz) low-level chassis controller for R36 Track A.

Engineering basis (verified in MuJoCo 1200 Hz against R9/HW2 specs):
  - At alpha = 90 deg with mu = 1.0 and MG310 wheel torque cap (0.278 Nm), R9's 1.8:1
    wheelbase-to-track ratio resists pure skid-steering (|wz| ~ 0.002 rad/s).
  - By morphing to R9's native GROUND_AGILE tilt posture (alpha = 52 deg), the 4 rotors
    provide steady vertical unloading (~44 N of 61.6 N weight, leaving ~4.4 N/wheel positive
    ground contact), active roll/pitch damping, and strong differential yaw + bounded lateral
    crabbing thrust while remaining strictly grounded inside dual 4S current/voltage limits.
  - Optional AMPHIB_HOP mode (used ONLY by the amphibious extension planner `amphib_over_cbf`)
    transitions alpha -> 0 deg to vault low overhead clearance above dynamic obstacles (z=1.70 m)
    before descending cleanly back into GROUND_AGILE.

Strictly truth-free: consumes ONLY AvionicsSensorFrame + MotionCmd.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from atmo_r11.hw2.physics import FRONT, KF, KQ, KT, SIDE, SPIN
from atmo_r35.avionics.sensors import AvionicsSensorFrame, assert_no_truth_leak

NOMINAL_MASS_KG = 6.2808
GRAVITY_MPS2 = 9.81
WHEEL_RADIUS_M = 0.159
WHEEL_MAX_RAD_S = 6.042
PROP_MAX_RAD_S = 1600.0
GROUND_AGILE_ALPHA_DEG = 50.0


@dataclass(frozen=True)
class MotionCmd:
    """Unified high-level velocity command from any dynamic avoidance planner."""

    vx_b_mps: float  # Desired forward velocity in body frame [m/s]
    vy_b_mps: float  # Desired lateral velocity in body frame (+ = LEFT) [m/s]
    omega_rads: float  # Desired yaw rate (+ = CCW/LEFT) [rad/s]
    emergency_stop: bool = False
    hop_req: bool = False  # Strictly for amphibious extension planner
    mode_tag: str = "GROUND_CRUISE"


@dataclass(frozen=True)
class ActuatorCmd:
    tilt_deg: list[float]
    swing_deg: list[float]
    wheel_rad_s: list[float]
    prop_rad_s: list[float]


def _thrust_to_prop_cmd(force_N: np.ndarray) -> np.ndarray:
    f = np.maximum(0.0, np.asarray(force_N, dtype=float))
    w = np.sqrt(f / KF)
    cmd = np.where(f > 1e-9, w + (KQ * f) / 0.009, 0.0)
    return np.clip(cmd, 0.0, PROP_MAX_RAD_S)


class AgileChassisController:
    """300 Hz truth-free STM32 controller supporting GROUND_AGILE and AMPHIB_HOP."""

    def __init__(
        self,
        *,
        stm32_hz: int = 300,
        alpha_agile_deg: float = GROUND_AGILE_ALPHA_DEG,
        i_safe_A: float = 72.0,
        allow_amphib_hop: bool = False,
        hop_cruise_z_m: float = 1.72,
    ):
        self.stm32_hz = int(stm32_hz)
        self.dt = 1.0 / float(self.stm32_hz)
        self.alpha_agile_deg = float(alpha_agile_deg)
        self.i_safe_A = float(i_safe_A)
        self.allow_amphib_hop = bool(allow_amphib_hop)
        self.hop_cruise_z_m = float(hop_cruise_z_m)
        self.reset()

    def reset(self) -> None:
        self._tilt_state = np.full(4, self.alpha_agile_deg, dtype=float)
        self._prev_f = np.zeros(4, dtype=float)
        self._yaw_target = 0.0
        self._air_state = "GROUND"  # GROUND | HOP_TAKEOFF | HOP_CRUISE | HOP_LAND
        self._hop_t = 0.0
        self._hop_x0 = 0.0
        self._air_zint = 0.0
        self._air_yaw_int = 0.0
        self._land_low_streak = 0
        self._z0_ref: float | None = None
        self.mode_switches = 0
        self._last_mode = "GROUND_AGILE"
        self.mode_history: list[str] = ["GROUND_AGILE"]

    @property
    def active_mode(self) -> str:
        return self._last_mode

    def _set_mode(self, name: str) -> None:
        if name != self._last_mode:
            self.mode_switches += 1
            self._last_mode = name
            self.mode_history.append(name)

    def _slew_tilt(self, target_deg: np.ndarray, max_rate_dps: float) -> np.ndarray:
        step = max_rate_dps * self.dt
        self._tilt_state = np.clip(self._tilt_state + np.clip(target_deg - self._tilt_state, -step, step), 0.0, 90.0)
        return self._tilt_state.copy()

    def _current_guard(self, f_cmd: np.ndarray, prop_meas: np.ndarray, flight_V: float) -> np.ndarray:
        if flight_V > 1.0 and flight_V < 12.8:
            v_scale = float(np.clip((flight_V - 11.2) / 1.6, 0.45, 1.0))
            f_cmd = f_cmd * v_scale
        w_req = _thrust_to_prop_cmd(f_cmd)
        idle_A = np.minimum(2.0, np.maximum(0.0, prop_meas) / 460.0)
        dw_up = np.maximum(20.0, (self.i_safe_A - idle_A) * KT / 0.009)
        return np.clip(w_req, np.maximum(0.0, prop_meas - 260.0), np.minimum(PROP_MAX_RAD_S, prop_meas + dw_up))

    def step(self, sensor: AvionicsSensorFrame, cmd: MotionCmd) -> ActuatorCmd:
        assert_no_truth_leak(sensor)
        if self._z0_ref is None:
            self._z0_ref = float(sensor.odom_pos_m[2])

        roll, pitch, yaw = sensor.imu_rpy_rad
        wx, wy, wz = (float(sensor.imu_gyro_b[0]), float(sensor.imu_gyro_b[1]), float(sensor.imu_gyro_b[2]))
        prop_meas = np.asarray(sensor.prop_rad_s, dtype=float)
        tilt_meas = np.asarray(sensor.tilt_deg, dtype=float)
        flight_V = float(sensor.flight_V)

        # Optional amphibious vault state machine (disabled for all 4 ground algorithms)
        if self.allow_amphib_hop:
            x_est = float(sensor.odom_pos_m[0])
            h_est = float(sensor.odom_pos_m[2] - self._z0_ref)
            vz_est = float(sensor.odom_vel_mps[2])
            if self._air_state == "GROUND" and cmd.hop_req:
                self._air_state = "HOP_PREP"
                self._hop_t = float(sensor.t_s)
                self._set_mode("AMPHIB_PREP")
            elif self._air_state == "HOP_PREP":
                # Brake cleanly & square up heading on ground before tilting to 0 deg (prevents flip!)
                dt_p = float(sensor.t_s) - self._hop_t
                spd_xy = math.hypot(float(sensor.odom_vel_mps[0]), float(sensor.odom_vel_mps[1]))
                if (dt_p >= 0.25 and spd_xy < 0.16 and abs(yaw) < 0.18) or dt_p >= 0.85:
                    self._air_state = "HOP_TAKEOFF"
                    self._hop_t = float(sensor.t_s)
                    self._hop_x0 = x_est
                    self._air_zint = 0.0
                    self._air_yaw_int = 0.0
                    self._yaw_target = 0.0
                    self._set_mode("AMPHIB_TAKEOFF")
                else:
                    # Force brake in ground agile mode
                    cmd = MotionCmd(vx_b_mps=0.0, vy_b_mps=0.0, omega_rads=float(np.clip(-2.0 * yaw - 0.5 * wz, -0.8, 0.8)), emergency_stop=True, mode_tag="HOP_PREP")
            elif self._air_state == "HOP_TAKEOFF":
                if h_est >= (self.hop_cruise_z_m - self._z0_ref - 0.16) and float(np.mean(tilt_meas)) < 12.0:
                    self._air_state = "HOP_CRUISE"
                    self._hop_t = float(sensor.t_s)
                    self._set_mode("AMPHIB_CRUISE")
                elif float(sensor.t_s) - self._hop_t > 3.2:
                    self._air_state = "HOP_LAND"
                    self._hop_t = float(sensor.t_s)
                    self._set_mode("AMPHIB_LAND")
            elif self._air_state == "HOP_CRUISE":
                # Cruise forward over dynamic obstacle until clear distance reached
                if (x_est - self._hop_x0 >= 3.2 and not cmd.hop_req) or (float(sensor.t_s) - self._hop_t > 4.5):
                    self._air_state = "HOP_LAND"
                    self._hop_t = float(sensor.t_s)
                    self._land_low_streak = 0
                    self._set_mode("AMPHIB_LAND")
            elif self._air_state == "HOP_LAND":
                if h_est < 0.25 and abs(vz_est) < 0.12 and float(sensor.t_s) - self._hop_t > 0.5:
                    self._land_low_streak += 1
                else:
                    self._land_low_streak = 0
                if self._land_low_streak >= 18 or float(sensor.t_s) - self._hop_t > 4.5:
                    self._air_state = "GROUND"
                    self._set_mode("GROUND_AGILE")

            if self._air_state not in ("GROUND", "HOP_PREP"):
                return self._step_air(sensor, cmd, roll, pitch, yaw, wx, wy, wz, tilt_meas, prop_meas, flight_V)

        # ---- Pure Ground Agile Mode (alpha = 52 deg, 4 wheels grounded) ----
        self._set_mode("GROUND_AGILE")
        tilt_out = self._slew_tilt(np.full(4, self.alpha_agile_deg), 85.0)
        ca = max(0.35, math.cos(math.radians(float(np.mean(tilt_out)))))

        # Velocity in body frame from noisy odometry
        vx_w, vy_w = float(sensor.odom_vel_mps[0]), float(sensor.odom_vel_mps[1])
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx_b = cy * vx_w + sy * vy_w
        vy_b = -sy * vx_w + cy * vy_w

        if cmd.emergency_stop:
            vx_tgt = 0.0
            vy_tgt = 0.0
            om_tgt = 0.0
        else:
            vx_tgt = float(np.clip(cmd.vx_b_mps, -0.55, 0.92))
            vy_tgt = float(np.clip(cmd.vy_b_mps, -0.65, 0.65))
            om_tgt = float(np.clip(cmd.omega_rads, -1.2, 1.2))

        # Wheel velocity command (light yaw differential + forward speed tracking)
        w_fwd = vx_tgt / WHEEL_RADIUS_M
        steer_w = float(np.clip(1.8 * (om_tgt - wz), -1.6, 1.6))
        w_cmd = np.clip(
            np.array([w_fwd - steer_w, w_fwd + steer_w, w_fwd + steer_w, w_fwd - steer_w]),
            -WHEEL_MAX_RAD_S,
            WHEEL_MAX_RAD_S,
        )
        if cmd.emergency_stop and abs(vx_b) > 0.06:
            # Gentle active reverse braking pulse within torque limits
            w_cmd = np.clip(np.full(4, -np.sign(vx_b) * min(4.2, abs(vx_b) * 6.0)), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)

        # Unload ~78% of body weight (48.0 N vertical -> ~13.6 N remaining = ~3.4 N/wheel grounded!)
        # Leaves generous thrust headroom for agile differential yaw steering while staying grounded
        fz_unload = 48.0 if not cmd.emergency_stop else 24.0
        f_base = float(np.clip(fz_unload / (4.0 * ca), 0.0, 19.2))

        # Rotor differential channels:
        #   prop_14(FL) pushes +Y, prop_136(FR) pushes -Y, prop_245(RR) pushes -Y, prop_354(RL) pushes +Y
        #   => +dy on (FL, RR) and -dy on (FR, RL) generates +Z (CCW/LEFT) yaw torque!
        #   => +dlat on (FL, RL) and -dlat on (FR, RR) generates +Y (LEFT) lateral assist!
        dy = float(np.clip(10.5 * om_tgt + 5.0 * (om_tgt - wz), -5.8, 5.8))
        dlat = float(np.clip(3.2 * (vy_tgt - vy_b) + 1.8 * vy_tgt, -2.6, 2.6))
        if cmd.emergency_stop:
            dlat = 0.0
            dy = float(np.clip(-3.5 * wz, -3.0, 3.0))

        # Active pitch/roll stabilization keeps all 4 wheels firmly planted (no rollover)
        dp = float(np.clip(-18.0 * pitch - 4.5 * wy, -4.5, 4.5))
        dr = float(np.clip(-28.0 * roll - 6.5 * wx, -6.5, 6.5))

        f_tgt = np.array(
            [
                f_base + dy + dlat + dp + dr,  # FL (14)
                f_base - dy - dlat + dp - dr,  # FR (136)
                f_base + dy - dlat - dp - dr,  # RR (245)
                f_base - dy + dlat - dp + dr,  # RL (354)
            ],
            dtype=float,
        )
        # Cap collective below liftoff threshold (~23.9 N at alpha=50 deg => Fz_tot ~61.6 N)
        f_tgt = np.clip(f_tgt, 0.0, 23.2)
        f_cmd = self._prev_f + np.clip(f_tgt - self._prev_f, -110.0 * self.dt, 90.0 * self.dt)
        self._prev_f = f_cmd.copy()
        p_cmd = self._current_guard(f_cmd, prop_meas, flight_V)
        return ActuatorCmd(
            tilt_deg=tilt_out.tolist(),
            swing_deg=[0.0] * 4,
            wheel_rad_s=w_cmd.tolist(),
            prop_rad_s=p_cmd.tolist(),
        )

    def _step_air(
        self,
        sensor: AvionicsSensorFrame,
        cmd: MotionCmd,
        roll: float,
        pitch: float,
        yaw: float,
        wx: float,
        wy: float,
        wz: float,
        tilt_meas: np.ndarray,
        prop_meas: np.ndarray,
        flight_V: float,
    ) -> ActuatorCmd:
        deploy = self._air_state == "HOP_LAND"
        target_alpha = 90.0 if deploy else 0.0
        cur_alpha = float(np.mean(tilt_meas))
        h_est = float(sensor.odom_pos_m[2] - self._z0_ref)
        tilt_rate = 100.0 if deploy else (62.0 if cur_alpha > 52.0 else 100.0)
        if not deploy and cur_alpha <= 34.0 and h_est < 0.08:
            tilt_out = self._tilt_state.copy()
        else:
            tilt_out = self._slew_tilt(np.full(4, target_alpha), tilt_rate)

        angle = float(np.mean(np.deg2rad(tilt_meas)))
        wheel_out = np.zeros(4, dtype=float)
        if deploy and angle > 1.25:
            self._prev_f.fill(0.0)
            return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=[0.0] * 4, prop_rad_s=[0.0] * 4)

        vx_w = float(sensor.odom_vel_mps[0])
        vy_w = float(sensor.odom_vel_mps[1])
        vz_w = float(sensor.odom_vel_mps[2])
        h_ref = 0.0 if deploy else (self.hop_cruise_z_m - self._z0_ref)
        vz_ff = -0.40 if deploy else 0.55
        vref = -0.40 if deploy else float(np.clip(1.6 * (h_ref - h_est) + vz_ff, -0.8, 1.2))
        err_vz = vref - vz_w
        if angle < 0.40:
            self._air_zint = float(np.clip(self._air_zint + err_vz * self.dt, -0.8, 0.8))
        az = GRAVITY_MPS2 + float(np.clip(4.2 * err_vz + 1.8 * self._air_zint, -4.8, 5.5))
        if not deploy and 0.40 < angle <= 1.02:
            az = float(np.clip(az, GRAVITY_MPS2, GRAVITY_MPS2 + 4.0))
        thrust = NOMINAL_MASS_KG * az / (4.0 * max(0.50, math.cos(angle) * math.cos(roll) * math.cos(pitch)))
        if deploy:
            thrust = min(thrust, 24.0)

        vx_ref = 0.95 if self._air_state == "HOP_CRUISE" else (0.45 if deploy else 0.0)
        vy_ref = float(np.clip(-1.0 * float(sensor.odom_pos_m[1]), -0.45, 0.45))
        cy, sy = math.cos(yaw), math.sin(yaw)
        ex_b = cy * (vx_ref - vx_w) + sy * (vy_ref - vy_w)
        ey_b = -sy * (vx_ref - vx_w) + cy * (vy_ref - vy_w)
        rref = float(np.clip(-0.24 * ey_b, -0.28, 0.28))
        pref = float(np.clip(0.20 * ex_b, -0.28, 0.28))
        if angle > 0.35:
            rref *= 0.1
            pref *= 0.1

        mx = 35.0 * (rref - roll) - 6.0 * wx
        my = 62.0 * (pref - pitch) - 11.0 * wy
        yaw_err = math.atan2(math.sin(-yaw), math.cos(-yaw))
        mz = float(np.clip(11.0 * yaw_err - 4.2 * wz, -0.75, 0.75))
        yaw_arm = 0.32 * math.sin(angle) - KQ * math.cos(angle)
        yaw_mix = float(np.clip((mz / 4.0) * yaw_arm / (yaw_arm * yaw_arm + 0.018 * 0.018), -4.5, 4.5))
        gain = max(0.32, math.cos(angle))
        delta = np.clip(
            SIDE * mx / (4.0 * 0.30 * gain) - FRONT * my / (4.0 * 0.325 * gain) + SPIN * yaw_mix,
            -8.0,
            8.0,
        )
        f_max = 31.0
        d_max = float(np.max(delta))
        if thrust + d_max > f_max:
            thrust = max(0.0, f_max - d_max)
        f_cmd = np.clip(thrust + delta, 0.0, f_max)
        self._prev_f = f_cmd.copy()
        p_cmd = self._current_guard(f_cmd, prop_meas, flight_V)
        return ActuatorCmd(tilt_deg=tilt_out.tolist(), swing_deg=[0.0] * 4, wheel_rad_s=wheel_out.tolist(), prop_rad_s=p_cmd.tolist())
