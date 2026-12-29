"""Strictly truth-free onboard sensor simulator based on R11-HW2.md BOM.

BOM hardware mapped here:
  - WitMotion HWT950 IMU [A-M] (specific force, gyro, filtered RPY/quat)
  - 4x MG310 wheel encoders [A-M] (quantization + occasional pulse drops)
  - 4x STS3095 tilt & 4x STS3250 swing servo angle feedback [A-M]
  - 4x ESC tach/RPM telemetry [H]
  - Dual 4S voltage/current ADCs [A-M] (flight + ground buses)
  - Low-rate 20 Hz odometry / MS5611 barometer relative altitude [H]

ZERO ground-truth exposure: wall_load, contact forces, contact flags, true qpos/qvel,
and true world poses are STRICTLY EXCLUDED from AvionicsSensorFrame and checked by
assert_no_truth_leak() both statically on field names and dynamically at runtime.
All noise/bias/quantization/mounting parameters are engineering assumptions [H].
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
import math
from typing import Any

import numpy as np

from atmo_r34.dr.config import DRConfig

# Fields that MUST NEVER appear in any sensor frame or controller packet
FORBIDDEN_TRUTH_KEYS: frozenset[str] = frozenset(
    {
        "wall_load",
        "wall_loads",
        "wheel_loads",
        "load",
        "loads",
        "contact",
        "contacts",
        "ncon",
        "qpos",
        "qvel",
        "qacc",
        "fn_wall",
        "fn_wall_N",
        "ft_wall",
        "ft_wall_N",
        "nonwheel_contact",
        "ground_contact",
        "true_pos",
        "true_vel",
        "true_rpy",
        "xfrc_applied",
        "qfrc_applied",
        "thrust_true",
        "thrust_N",
    }
)


def _rot_euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _euler_from_rot(R: np.ndarray) -> tuple[float, float, float]:
    yaw = math.atan2(R[1, 0], R[0, 0])
    pitch = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    roll = math.atan2(R[2, 1], R[2, 2])
    return roll, pitch, yaw


def _quat_from_rot(R: np.ndarray) -> tuple[float, float, float, float]:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (0.25 * s, float((R[2, 1] - R[1, 2]) / s), float((R[0, 2] - R[2, 0]) / s), float((R[1, 0] - R[0, 1]) / s))
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return (float((R[2, 1] - R[1, 2]) / s), 0.25 * s, float((R[0, 1] + R[1, 0]) / s), float((R[0, 2] + R[2, 0]) / s))
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return (float((R[0, 2] - R[2, 0]) / s), float((R[0, 1] + R[1, 0]) / s), 0.25 * s, float((R[1, 2] + R[2, 1]) / s))
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return (float((R[1, 0] - R[0, 1]) / s), float((R[0, 2] + R[2, 0]) / s), float((R[1, 2] + R[2, 1]) / s), 0.25 * s)


def _quantize(val: np.ndarray, step: float) -> np.ndarray:
    if step <= 0.0:
        return val
    return np.round(val / step) * step


@dataclass(frozen=True)
class AvionicsSensorFrame:
    """Strict truth-free sensor measurement frame passed to STM32 / Jetson controllers."""

    t_s: float
    seq: int
    sensor_valid: bool

    # WitMotion HWT950 IMU (specific force = R^T (a_world - g_world), body frame m/s^2)
    imu_specific_force_b: tuple[float, float, float]
    imu_gyro_b: tuple[float, float, float]
    imu_rpy_rad: tuple[float, float, float]
    imu_quat_wxyz: tuple[float, float, float, float]
    imu_fresh: bool

    # 4x MG310 wheel encoders (FL, FR, RR, RL; positive = robot forward)
    wheel_pos_rad: tuple[float, float, float, float]
    wheel_vel_rad_s: tuple[float, float, float, float]
    wheel_enc_ok: tuple[bool, bool, bool, bool]

    # 4x STS3095 tilt & 4x STS3250 swing servo feedback (deg)
    tilt_deg: tuple[float, float, float, float]
    swing_deg: tuple[float, float, float, float]

    # 4x ESC tach feedback (rad/s, positive = forward-thrust spin)
    prop_rad_s: tuple[float, float, float, float]

    # Dual 4S ADC voltage / current measurements
    flight_V: float
    flight_A: float
    ground_V: float
    ground_A: float

    # Low-rate 20 Hz odometry / MS5611 relative baro altitude (ZOH between updates)
    odom_fresh: bool
    odom_pos_m: tuple[float, float, float]
    odom_vel_mps: tuple[float, float, float]
    baro_alt_m: float

    # Diagnostics
    dropped_wheel_pulses: int


# Static module-import guard ensuring AvionicsSensorFrame schema has zero truth fields
_FRAME_FIELDS = {f.name for f in fields(AvionicsSensorFrame)}
if _FRAME_FIELDS & FORBIDDEN_TRUTH_KEYS:
    raise RuntimeError(f"Truth field leak in AvionicsSensorFrame schema: {_FRAME_FIELDS & FORBIDDEN_TRUTH_KEYS}")


def assert_no_truth_leak(obj: Any, _path: str = "root") -> None:
    """Recursively verify that no forbidden ground-truth key exists in a sensor/packet object."""
    if isinstance(obj, AvionicsSensorFrame):
        names = {f.name for f in fields(obj)}
        bad = names & FORBIDDEN_TRUTH_KEYS
        if bad:
            raise AssertionError(f"Truth leak detected in AvionicsSensorFrame at {_path}: {sorted(bad)}")
        return
    if hasattr(obj, "__dataclass_fields__"):
        for name in obj.__dataclass_fields__:
            if name in FORBIDDEN_TRUTH_KEYS:
                raise AssertionError(f"Truth leak detected at {_path}.{name}")
            assert_no_truth_leak(getattr(obj, name), f"{_path}.{name}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_TRUTH_KEYS:
                raise AssertionError(f"Truth leak detected at {_path}[{k!r}]")
            assert_no_truth_leak(v, f"{_path}[{k!r}]")
        return


class OnboardSensorSuite:
    """Generates noisy, quantized, biased, mounting-misaligned AvionicsSensorFrame objects.

    Note: Reads raw MuJoCo physical state internally strictly inside the physics boundary,
    and outputs ONLY AvionicsSensorFrame to the avionics/controller layer.
    """

    def __init__(self, dr: DRConfig, seed_offset: int = 7001):
        self.dr = dr
        self.rng = np.random.default_rng(dr.derived_seed + seed_offset)
        rx, ry, rz = np.deg2rad(dr.imu_mount_err_deg)
        self._R_mount = _rot_euler_xyz(float(rx), float(ry), float(rz))
        self._seq = 0
        self._dropped_pulses = 0
        self._last_wheel_pos = np.zeros(4, dtype=float)
        self._last_wheel_vel = np.zeros(4, dtype=float)
        self._last_odom_t = -1e9
        self._odom_period_s = 1.0 / max(1.0, float(dr.odom_rate_hz))
        self._odom_pos = (0.0, 0.0, 0.0)
        self._odom_vel = (0.0, 0.0, 0.0)
        self._baro_alt = 0.0
        self._z0_ref: float | None = None
        # [H] Level-dependent sensor latency (samples @ stm32_hz) & HWT950 attitude lag (sil_dr_architecture.md §1.4, §5.1)
        _delay_table = {
            "nominal": (0, 0, 0, 0.0, 0.0),
            "mild": (1, 1, 1, 0.035, 0.008),
            "harsh": (1, 2, 2, 0.055, 0.014),
            "stress": (1, 3, 2, 0.080, 0.022),
            "gust_stress": (1, 2, 2, 0.055, 0.014),
        }
        d_imu, d_srv, d_esc, odom_d_s, tau_hwt_s = _delay_table.get(dr.level, (0, 0, 0, 0.0, 0.0))
        self._d_imu = d_imu
        self._d_srv = d_srv
        self._d_esc = d_esc
        self._odom_delay_s = odom_d_s
        self._tau_hwt_s = tau_hwt_s
        self._q_imu: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=max(2, d_imu + 2))
        self._q_srv: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=max(2, d_srv + 2))
        self._q_esc: deque[np.ndarray] = deque(maxlen=max(2, d_esc + 2))
        self._q_odom: deque[tuple[float, np.ndarray, np.ndarray, float]] = deque(maxlen=16)
        self._lpf_rpy: np.ndarray | None = None

    def reset(self, init_pos_world: np.ndarray | None = None) -> None:
        self._seq = 0
        self._dropped_pulses = 0
        self._last_wheel_pos = np.zeros(4, dtype=float)
        self._last_wheel_vel = np.zeros(4, dtype=float)
        self._last_odom_t = -1e9
        self._z0_ref = float(init_pos_world[2]) if init_pos_world is not None else None
        self._odom_pos = (0.0, 0.0, 0.0) if init_pos_world is None else tuple(float(x) for x in init_pos_world)
        self._odom_vel = (0.0, 0.0, 0.0)
        self._baro_alt = 0.0
        self._q_imu.clear()
        self._q_srv.clear()
        self._q_esc.clear()
        self._q_odom.clear()
        self._lpf_rpy = None

    def sample(
        self,
        *,
        t_s: float,
        R_wb: np.ndarray,
        specific_force_w: np.ndarray,
        gyro_b: np.ndarray,
        wheel_pos_rad: np.ndarray,
        wheel_vel_rad_s: np.ndarray,
        tilt_deg: np.ndarray,
        swing_deg: np.ndarray,
        prop_rad_s: np.ndarray,
        flight_V: float,
        flight_A: float,
        ground_V: float,
        ground_A: float,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
    ) -> AvionicsSensorFrame:
        """Sample one truth-free AvionicsSensorFrame at STM32 rate."""
        dr = self.dr
        rng = self.rng
        self._seq += 1

        if self._z0_ref is None:
            self._z0_ref = float(pos_w[2])

        # Specific force in IMU frame: R_mount @ R_wb^T @ (a_world - g_world)
        sf_b = self._R_mount @ (R_wb.T @ specific_force_w)
        if dr.sensors_enabled:
            sf_b = sf_b + np.asarray(dr.imu_accel_bias_mps2) + rng.normal(0.0, dr.imu_accel_noise_mps2, size=3)

        # Gyro in IMU frame
        g_b = self._R_mount @ gyro_b
        if dr.sensors_enabled:
            g_b = g_b + np.asarray(dr.imu_gyro_bias_rads) + rng.normal(0.0, dr.imu_gyro_noise_rads, size=3)

        # IMU attitude (mounting error + bias + noise + [H] HWT950 1st-order filter lag)
        R_imu = R_wb @ self._R_mount.T
        if dr.sensors_enabled:
            br, bp, by = np.deg2rad(dr.imu_att_bias_deg)
            nr, np_, ny = np.deg2rad(rng.normal(0.0, dr.imu_att_noise_deg, size=3))
            R_imu = _rot_euler_xyz(float(nr + br), float(np_ + bp), float(ny + by)) @ R_imu
        rpy_raw = np.asarray(_euler_from_rot(R_imu), dtype=float)
        if self._tau_hwt_s > 1e-6:
            dt_mcu = 1.0 / max(1.0, float(dr.stm32_hz))
            a_lag = dt_mcu / (self._tau_hwt_s + dt_mcu)
            if self._lpf_rpy is None:
                self._lpf_rpy = rpy_raw.copy()
            else:
                diff = (rpy_raw - self._lpf_rpy + math.pi) % (2.0 * math.pi) - math.pi
                self._lpf_rpy = self._lpf_rpy + a_lag * diff
            rpy_meas = self._lpf_rpy.copy()
        else:
            rpy_meas = rpy_raw

        # [H] 16-bit quantization on HWT950 IMU (±16g accel, ±2000 deg/s gyro)
        if dr.sensors_enabled:
            sf_b = _quantize(sf_b, 4.79e-3)
            g_b = _quantize(g_b, 1.065e-3)

        # [H] IMU latency ring buffer (d_imu=0 -> latest sample, d_imu>0 -> delayed sample)
        self._q_imu.append((sf_b, g_b, rpy_meas))
        if self._d_imu == 0 or len(self._q_imu) <= self._d_imu:
            sf_b, g_b, rpy_meas = self._q_imu[-1] if self._d_imu == 0 else self._q_imu[0]
        else:
            sf_b, g_b, rpy_meas = self._q_imu[-1 - self._d_imu]
        rpy = (float(rpy_meas[0]), float(rpy_meas[1]), float(rpy_meas[2]))
        quat = _quat_from_rot(_rot_euler_xyz(rpy[0], rpy[1], rpy[2]))

        # Wheel encoders with quantization + occasional pulse drop
        wp = np.asarray(wheel_pos_rad, dtype=float).copy()
        wv = np.asarray(wheel_vel_rad_s, dtype=float).copy()
        enc_ok = []
        for k in range(4):
            if dr.sensors_enabled and dr.wheel_drop_prob > 0.0 and rng.random() < dr.wheel_drop_prob:
                wp[k] = self._last_wheel_pos[k]
                wv[k] = self._last_wheel_vel[k]
                self._dropped_pulses += 1
                enc_ok.append(False)
            else:
                if dr.sensors_enabled:
                    wp[k] = float(_quantize(wp[k], dr.wheel_enc_quant_rad))
                    wv[k] = float(wv[k] + rng.normal(0.0, dr.wheel_enc_noise_rads))
                self._last_wheel_pos[k] = wp[k]
                self._last_wheel_vel[k] = wv[k]
                enc_ok.append(True)

        # Servo angle feedback (+ [H] RS485/bus polling delay)
        td = np.asarray(tilt_deg, dtype=float).copy()
        sd = np.asarray(swing_deg, dtype=float).copy()
        if dr.sensors_enabled:
            td = _quantize(td + np.asarray(dr.servo_pos_bias_deg) + rng.normal(0.0, dr.servo_pos_noise_deg, size=4), dr.servo_pos_quant_deg)
            sd = _quantize(sd + np.asarray(dr.servo_pos_noise_deg) * rng.normal(size=4), dr.servo_pos_quant_deg)
        self._q_srv.append((td, sd))
        if self._d_srv == 0 or len(self._q_srv) <= self._d_srv:
            td, sd = self._q_srv[-1] if self._d_srv == 0 else self._q_srv[0]
        else:
            td, sd = self._q_srv[-1 - self._d_srv]

        # ESC RPM telemetry (+ [H] 2 rad/s quantization + latency)
        pr = np.asarray(prop_rad_s, dtype=float).copy()
        if dr.sensors_enabled and dr.prop_rpm_noise_rads > 0.0:
            pr = _quantize(pr + rng.normal(0.0, dr.prop_rpm_noise_rads, size=4), 2.0)
        self._q_esc.append(pr)
        if self._d_esc == 0 or len(self._q_esc) <= self._d_esc:
            pr = self._q_esc[-1] if self._d_esc == 0 else self._q_esc[0]
        else:
            pr = self._q_esc[-1 - self._d_esc]

        # Dual 4S ADC
        fV, fA = float(flight_V), float(flight_A)
        gV, gA = float(ground_V), float(ground_A)
        if dr.sensors_enabled:
            fV = max(0.0, fV + dr.bus_v_bias_V[0] + float(rng.normal(0.0, dr.bus_v_noise_V)))
            gV = max(0.0, gV + dr.bus_v_bias_V[1] + float(rng.normal(0.0, dr.bus_v_noise_V)))
            fA = max(0.0, fA + dr.bus_i_bias_A[0] + float(rng.normal(0.0, dr.bus_i_noise_A)))
            gA = max(0.0, gA + dr.bus_i_bias_A[1] + float(rng.normal(0.0, dr.bus_i_noise_A)))

        # Low-rate 20 Hz odometry / MS5611 barometer (ZOH + [H] transport delay)
        odom_tick = (t_s - self._last_odom_t) >= (self._odom_period_s - 1e-9)
        if odom_tick:
            self._last_odom_t = t_s
            op = np.asarray(pos_w, dtype=float).copy()
            ov = np.asarray(vel_w, dtype=float).copy()
            alt = float(pos_w[2] - self._z0_ref)
            if dr.sensors_enabled:
                op = op + rng.normal(0.0, dr.odom_pos_noise_m, size=3)
                ov = ov + rng.normal(0.0, dr.odom_vel_noise_mps, size=3)
                alt = float(alt + rng.normal(0.0, dr.baro_noise_m))
            self._q_odom.append((t_s + self._odom_delay_s, op, ov, alt))
        odom_fresh = False
        while self._q_odom and self._q_odom[0][0] <= t_s + 1e-9:
            _, op, ov, alt = self._q_odom.popleft()
            self._odom_pos = (float(op[0]), float(op[1]), float(op[2]))
            self._odom_vel = (float(ov[0]), float(ov[1]), float(ov[2]))
            self._baro_alt = alt
            odom_fresh = True

        frame = AvionicsSensorFrame(
            t_s=float(t_s),
            seq=self._seq,
            sensor_valid=True,
            imu_specific_force_b=(float(sf_b[0]), float(sf_b[1]), float(sf_b[2])),
            imu_gyro_b=(float(g_b[0]), float(g_b[1]), float(g_b[2])),
            imu_rpy_rad=(float(rpy[0]), float(rpy[1]), float(rpy[2])),
            imu_quat_wxyz=quat,
            imu_fresh=True,
            wheel_pos_rad=(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3])),
            wheel_vel_rad_s=(float(wv[0]), float(wv[1]), float(wv[2]), float(wv[3])),
            wheel_enc_ok=(enc_ok[0], enc_ok[1], enc_ok[2], enc_ok[3]),
            tilt_deg=(float(td[0]), float(td[1]), float(td[2]), float(td[3])),
            swing_deg=(float(sd[0]), float(sd[1]), float(sd[2]), float(sd[3])),
            prop_rad_s=(float(pr[0]), float(pr[1]), float(pr[2]), float(pr[3])),
            flight_V=fV,
            flight_A=fA,
            ground_V=gV,
            ground_A=gA,
            odom_fresh=odom_fresh,
            odom_pos_m=self._odom_pos,
            odom_vel_mps=self._odom_vel,
            baro_alt_m=self._baro_alt,
            dropped_wheel_pulses=self._dropped_pulses,
        )
        assert_no_truth_leak(frame)
        return frame
