"""Truth-free onboard sensor & complementary estimator bridge for R39 (oracle=False).

Reuses atmo_r35.avionics.sensors.OnboardSensorSuite and enforces assert_no_truth_leak()
on every emitted sensor frame. Zero exposure of qpos/qvel/xmat/contacts/wind truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from atmo_r35.avionics.sensors import AvionicsSensorFrame, OnboardSensorSuite, assert_no_truth_leak
from atmo_r35.dr.config import sample_dr_params

from .plant import R39Plant

G_WORLD = np.array([0.0, 0.0, -9.81], dtype=float)


def _rot_euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class R39EstState:
    t_s: float
    pos: np.ndarray
    vel: np.ndarray
    R: np.ndarray
    roll: float
    pitch: float
    yaw: float
    omega_b: np.ndarray
    omega_w: np.ndarray
    tilt_deg: np.ndarray
    flight_V: float
    flight_A: float
    ground_V: float
    ground_A: float


class R39AvionicsBridge:
    """Pairs R35 OnboardSensorSuite with a lightweight complementary IMU+Odom estimator."""

    def __init__(self, seed: int = 39000, *, init_pos: tuple[float, float, float] = (0.8, 0.0, 0.42)):
        self.dr = sample_dr_params("nominal", seed=seed, scene="ramp", jetson_hz=50, stm32_hz=300)
        self.suite = OnboardSensorSuite(self.dr, seed_offset=9001)
        self.oracle = False
        self.oracle_signals: list[str] = []
        self._init_pos = np.asarray(init_pos, dtype=float)
        self.reset(init_pos=init_pos)

    def reset(self, init_pos: tuple[float, float, float] | np.ndarray | None = None) -> None:
        p0 = self._init_pos if init_pos is None else np.asarray(init_pos, dtype=float)
        self.suite.reset(init_pos_world=p0.copy())
        self._last_t: float | None = None
        self._pos = p0.copy()
        self._vel = np.zeros(3, dtype=float)
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._R = np.eye(3, dtype=float)
        self._omega_b = np.zeros(3, dtype=float)
        self._tilt = np.zeros(4, dtype=float)
        self.n_frames = 0
        self.n_odom_updates = 0
        self.err_pos_sum = 0.0
        self.err_pos_max = 0.0

    def sample_and_estimate(self, plant: R39Plant) -> R39EstState:
        """Read sensor_inputs from plant, synthesize noisy packet, update estimator."""
        inp = plant.sensor_inputs()
        frame: AvionicsSensorFrame = self.suite.sample(**inp)
        assert_no_truth_leak(frame)
        self.n_frames += 1

        t = float(frame.t_s)
        if self._last_t is None:
            dt = 0.0
            self._last_t = t
            self._roll, self._pitch, self._yaw = (float(x) for x in frame.imu_rpy_rad)
            self._R = _rot_euler_xyz(self._roll, self._pitch, self._yaw)
            self._omega_b = np.asarray(frame.imu_gyro_b, dtype=float)
            self._tilt = np.asarray(frame.tilt_deg, dtype=float)
            if frame.odom_fresh:
                self._pos = np.asarray(frame.odom_pos_m, dtype=float)
                self._vel = np.asarray(frame.odom_vel_mps, dtype=float)
        else:
            dt = float(np.clip(t - self._last_t, 0.0, 0.05))
            self._last_t = t
            rr, pr, yr = (float(x) for x in frame.imu_rpy_rad)
            a_att = dt / (0.010 + dt) if dt > 0 else 1.0
            self._roll = _wrap_pi(self._roll + a_att * _wrap_pi(rr - self._roll))
            self._pitch = _wrap_pi(self._pitch + a_att * _wrap_pi(pr - self._pitch))
            self._yaw = _wrap_pi(self._yaw + a_att * _wrap_pi(yr - self._yaw))
            self._R = _rot_euler_xyz(self._roll, self._pitch, self._yaw)
            self._omega_b = 0.55 * np.asarray(frame.imu_gyro_b, dtype=float) + 0.45 * self._omega_b
            self._tilt = 0.5 * np.asarray(frame.tilt_deg, dtype=float) + 0.5 * self._tilt

            sf_b = np.asarray(frame.imu_specific_force_b, dtype=float)
            a_w = np.clip(self._R @ sf_b + G_WORLD, -15.0, 15.0)
            if dt > 0.0:
                self._vel = self._vel + 0.70 * a_w * dt
                self._pos = self._pos + self._vel * dt
            if frame.odom_fresh:
                self._pos = self._pos + 0.72 * (np.asarray(frame.odom_pos_m, dtype=float) - self._pos)
                self._vel = self._vel + 0.60 * (np.asarray(frame.odom_vel_mps, dtype=float) - self._vel)
                self.n_odom_updates += 1

        # Audit-only tracking of estimation error (never returned to controller)
        true_pos = np.asarray(inp["pos_w"], dtype=float)
        err = float(np.linalg.norm(self._pos - true_pos))
        self.err_pos_sum += err
        self.err_pos_max = max(self.err_pos_max, err)

        return R39EstState(
            t_s=t,
            pos=self._pos.copy(),
            vel=self._vel.copy(),
            R=self._R.copy(),
            roll=self._roll,
            pitch=self._pitch,
            yaw=self._yaw,
            omega_b=self._omega_b.copy(),
            omega_w=(self._R @ self._omega_b).copy(),
            tilt_deg=self._tilt.copy(),
            flight_V=float(frame.flight_V),
            flight_A=float(frame.flight_A),
            ground_V=float(frame.ground_V),
            ground_A=float(frame.ground_A),
        )
