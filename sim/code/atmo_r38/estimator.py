"""Strictly truth-free onboard state estimator for R38 (oracle=false).

Inputs ONLY:
  1. `AvionicsSensorFrame` (HWT950 IMU, 4x MG310 encoders, 4x STS3095/3250 servos,
     4x ESC tach, dual 4S ADCs, 20 Hz odometry / MS5611 barometer).
  2. Known static task geometry prior (`theta_deg`, `wall_origin`, `T`, `N`, `S`,
     nominal vehicle mass `mass_nom_kg`, nominal prop coefficient `KF`).

ZERO access to: MuJoCo `data`, `qpos`, `qvel`, `xmat`, `wall_load`, `wheel_loads`,
`floor_contact`, `nonwheel_contact`, or any hidden DR perturbation.

Contact / wall-attachment inference (NO load cells!):
  Uses specific-force force-balance residual:
      F_ext_est = m_nom * (R_est @ sf_est) - sum_i F_prop_i(omega_esc_i) * z_prop_i(R_est, tilt_i, swing_i)
  Projecting onto wall normal N yields `fn_wall_est`, and onto world Z yields `fz_floor_est`.
  Combined with geometric proximity (`d_N_est`), this reliably detects wheel-first wall
  attachment without any contact oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from atmo_r11.hw2.physics import KF
from atmo_r35.avionics.sensors import AvionicsSensorFrame, assert_no_truth_leak
from atmo_r35.scene import WALL_ORIGIN, wall_frame

G_WORLD = np.array([0.0, 0.0, -9.81], dtype=float)
SIDE_SIGN = np.array([1.0, -1.0, -1.0, 1.0], dtype=float)  # FL, FR, RR, RL
WHEEL_RADIUS_M = 0.159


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


def _prop_axes_world(R_wb: np.ndarray, tilt_deg: np.ndarray, swing_deg: np.ndarray) -> np.ndarray:
    """Compute approximate world-frame thrust unit vector for each of the 4 rotors (FL, FR, RR, RL).

    In ATMO R9 belly frame:
      - alpha = 0 deg -> prop axis points along +Z_body (hover / quadrotor mode)
      - alpha = 90 deg -> prop axis points outward laterally ±Y_body (tilted into wall when broadside)
      - In ClimbPlant: joint tilt angle = -SIDE * alpha_rad around body X axis.
        Check orientation: for FL (SIDE=+1), tilt=-alpha around +X tilts +Z toward +Y;
        for FR (SIDE=-1), tilt=+alpha around +X tilts +Z toward -Y.
    """
    axes = np.empty((4, 3), dtype=float)
    for i in range(4):
        rx = -SIDE_SIGN[i] * math.radians(float(tilt_deg[i]))
        # Swing rotates around body Z slightly (small angle <= 5 deg)
        rz = math.radians(float(swing_deg[i]))
        cx, sx = math.cos(rx), math.sin(rx)
        cz, sz = math.cos(rz), math.sin(rz)
        # Local prop +Z rotated by Rz(swing) @ Rx(tilt)
        # Rx(rx) @ [0, 0, 1] = [0, -sin(rx), cos(rx)]
        z_local = np.array([-sz * (-sx), cz * (-sx), cx], dtype=float)
        axes[i] = R_wb @ z_local
    return axes


@dataclass
class EstimatorState:
    """Truth-free estimated robot state consumed by controllers and RL policies."""

    t_s: float
    pos_est: np.ndarray          # (3,) world frame m
    vel_est: np.ndarray          # (3,) world frame m/s
    R_est: np.ndarray            # (3,3) body -> world rotation
    roll_est: float              # rad
    pitch_est: float             # rad
    yaw_est: float               # rad
    omega_b_est: np.ndarray      # (3,) body angular vel rad/s (filtered)
    omega_w_est: np.ndarray      # (3,) world angular vel rad/s (filtered)
    sf_b_est: np.ndarray         # (3,) filtered body specific force m/s^2
    s_T_est: float               # m along wall tangent +T
    d_N_est: float               # m normal to wall along +N
    v_T_est: float               # m/s along +T
    v_N_est: float               # m/s along +N
    v_S_est: float               # m/s along +S = N x T
    psi_wall_est: float          # rad, heading angle on wall plane (target = -pi/2)
    omega_N_est: float           # rad/s, angular rate about wall normal +N
    tilt_est_deg: np.ndarray     # (4,)
    swing_est_deg: np.ndarray    # (4,)
    wheel_vel_est: np.ndarray    # (4,)
    prop_est_rad_s: np.ndarray   # (4,)
    est_thrust_N: np.ndarray     # (4,) from ESC RPM tach
    fn_wall_est: float           # N estimated normal contact force on wall (specific-force balance)
    fz_floor_est: float          # N estimated vertical contact force on floor
    on_wall_est: bool            # debounced sensor-only wall-attachment indicator
    on_floor_est: bool           # debounced sensor-only floor-contact indicator
    flight_V_est: float
    flight_A_est: float
    ground_V_est: float
    ground_A_est: float
    dV_dt_est: float
    odom_age_s: float


class OnboardEstimator:
    """Complementary IMU + 20 Hz odometry + wheel encoder + specific-force contact estimator."""

    def __init__(
        self,
        theta_deg: float,
        *,
        mass_nom_kg: float = 6.2808,
        init_pos_m: tuple[float, float, float] = (1.60, 0.0, 0.422),
    ):
        self.theta_deg = float(theta_deg)
        self.T, self.N, _, _ = wall_frame(self.theta_deg, gravity_proxy=False)
        self.S = np.cross(self.N, self.T)
        self.wall_origin = WALL_ORIGIN.copy()
        self.mass_nom_kg = float(mass_nom_kg)
        self.init_pos_m = np.asarray(init_pos_m, dtype=float)
        self.reset()

    def reset(self) -> None:
        self._last_t: float | None = None
        self._pos = self.init_pos_m.copy()
        self._vel = np.zeros(3, dtype=float)
        self._R = np.eye(3, dtype=float)
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._omega_b = np.zeros(3, dtype=float)
        self._sf_b = np.array([0.0, 0.0, 9.81], dtype=float)
        self._fn_wall_f = 0.0
        self._fz_floor_f = self.mass_nom_kg * 9.81
        self._wall_confirm_s = 0.0
        self._floor_confirm_s = 0.0
        self._on_wall = False
        self._on_floor = True
        self._last_odom_t = 0.0
        self._last_fV = 16.8
        self._dV_dt = 0.0
        self._tilt_f = np.full(4, 90.0, dtype=float)
        self._swing_f = np.zeros(4, dtype=float)
        self._prop_f = np.zeros(4, dtype=float)
        self._wheel_f = np.zeros(4, dtype=float)
        self.state: EstimatorState | None = None

    def update(self, frame: AvionicsSensorFrame) -> EstimatorState:
        """Process one strictly truth-free `AvionicsSensorFrame`."""
        assert_no_truth_leak(frame)
        t = float(frame.t_s)
        if self._last_t is None:
            dt = 0.0
            self._last_t = t
            self._last_odom_t = t
            self._last_fV = float(frame.flight_V)
            if frame.odom_fresh:
                self._pos = np.asarray(frame.odom_pos_m, dtype=float)
                self._vel = np.asarray(frame.odom_vel_mps, dtype=float)
            self._roll, self._pitch, self._yaw = (float(x) for x in frame.imu_rpy_rad)
            self._R = _rot_euler_xyz(self._roll, self._pitch, self._yaw)
            self._omega_b = np.asarray(frame.imu_gyro_b, dtype=float)
            self._sf_b = np.asarray(frame.imu_specific_force_b, dtype=float)
            self._tilt_f = np.asarray(frame.tilt_deg, dtype=float)
            self._swing_f = np.asarray(frame.swing_deg, dtype=float)
            self._prop_f = np.asarray(frame.prop_rad_s, dtype=float)
            self._wheel_f = np.asarray(frame.wheel_vel_rad_s, dtype=float)
        else:
            dt = float(np.clip(t - self._last_t, 0.0, 0.05))
            self._last_t = t

            # 1. Low-pass filter high-rate IMU gyro, specific force, and servo/ESC/wheel readings
            a_g = dt / (0.018 + dt) if dt > 0 else 1.0
            a_sf = dt / (0.030 + dt) if dt > 0 else 1.0
            a_srv = dt / (0.015 + dt) if dt > 0 else 1.0
            self._omega_b = self._omega_b + a_g * (np.asarray(frame.imu_gyro_b, dtype=float) - self._omega_b)
            self._sf_b = self._sf_b + a_sf * (np.asarray(frame.imu_specific_force_b, dtype=float) - self._sf_b)
            self._tilt_f = self._tilt_f + a_srv * (np.asarray(frame.tilt_deg, dtype=float) - self._tilt_f)
            self._swing_f = self._swing_f + a_srv * (np.asarray(frame.swing_deg, dtype=float) - self._swing_f)
            self._prop_f = self._prop_f + a_srv * (np.asarray(frame.prop_rad_s, dtype=float) - self._prop_f)
            self._wheel_f = self._wheel_f + a_srv * (np.asarray(frame.wheel_vel_rad_s, dtype=float) - self._wheel_f)

            # 2. Attitude: blend HWT950 filtered RPY (anchors drift) with gyro rate smoothly
            rr, pr, yr = (float(x) for x in frame.imu_rpy_rad)
            a_att = dt / (0.012 + dt) if dt > 0 else 1.0
            self._roll = _wrap_pi(self._roll + a_att * _wrap_pi(rr - self._roll))
            self._pitch = _wrap_pi(self._pitch + a_att * _wrap_pi(pr - self._pitch))
            self._yaw = _wrap_pi(self._yaw + a_att * _wrap_pi(yr - self._yaw))
            self._R = _rot_euler_xyz(self._roll, self._pitch, self._yaw)

            # 3. Position & velocity prediction via IMU specific force (rotated to world + g)
            a_w_imu = self._R @ self._sf_b + G_WORLD
            # Gentle damping on open-loop accel integration to avoid drift between odom ticks
            a_w_clamped = np.clip(a_w_imu, -12.0, 12.0)
            if dt > 0.0:
                self._vel = self._vel + 0.65 * a_w_clamped * dt
                self._pos = self._pos + self._vel * dt

            # 4. 20 Hz Odometry / Barometer complementary correction
            if frame.odom_fresh:
                op = np.asarray(frame.odom_pos_m, dtype=float)
                ov = np.asarray(frame.odom_vel_mps, dtype=float)
                # Blend aggressively enough to kill IMU drift while rejecting single-tick noise
                self._pos = self._pos + 0.65 * (op - self._pos)
                self._vel = self._vel + 0.55 * (ov - self._vel)
                self._last_odom_t = t

            # 5. Battery voltage slope (filtered)
            if dt > 1e-4:
                dv_raw = (float(frame.flight_V) - self._last_fV) / dt
                a_v = dt / (0.08 + dt)
                self._dV_dt = self._dV_dt + a_v * (dv_raw - self._dV_dt)
            self._last_fV = float(frame.flight_V)

        # Wall-frame kinematic quantities
        rel = self._pos - self.wall_origin
        s_T_est = float(np.dot(rel, self.T))
        d_N_est = float(np.dot(rel, self.N))
        v_T_est = float(np.dot(self._vel, self.T))
        v_N_est = float(np.dot(self._vel, self.N))
        v_S_est = float(np.dot(self._vel, self.S))

        omega_w = self._R @ self._omega_b
        heading = self._R[:, 0]
        psi_wall = math.atan2(float(np.dot(heading, self.S)), float(np.dot(heading, self.T)))
        omega_N = float(np.dot(omega_w, self.N))

        # 6. Truth-free contact force estimation (specific-force balance minus ESC thrust)
        w_esc = np.maximum(0.0, self._prop_f)
        est_thrust = KF * w_esc * w_esc
        est_thrust[w_esc < 1.0] = 0.0
        prop_axes = _prop_axes_world(self._R, self._tilt_f, self._swing_f)
        f_prop_total_w = np.sum(prop_axes * est_thrust[:, None], axis=0)
        f_ext_w = self.mass_nom_kg * (self._R @ self._sf_b) - f_prop_total_w

        fn_raw = float(np.dot(f_ext_w, self.N))
        fz_raw = float(f_ext_w[2])
        a_fn = dt / (0.045 + dt) if dt > 0 else 1.0
        self._fn_wall_f = self._fn_wall_f + a_fn * (fn_raw - self._fn_wall_f)
        self._fz_floor_f = self._fz_floor_f + a_fn * (fz_raw - self._fz_floor_f)

        # Debounced geometric + force-balance contact inference (NO contact sensor/oracle!)
        near_wall = (0.30 <= d_N_est <= 0.56) and (s_T_est > 0.2) and (abs(v_N_est) < 0.85)
        wall_hit = near_wall and (self._fn_wall_f > 8.0)
        if wall_hit:
            self._wall_confirm_s += dt
        else:
            self._wall_confirm_s = max(0.0, self._wall_confirm_s - 2.0 * dt)
        if self._wall_confirm_s >= 0.08:
            self._on_wall = True
        elif self._wall_confirm_s <= 0.01 and not near_wall:
            self._on_wall = False

        near_floor = (0.20 <= self._pos[2] <= 0.52) and (self._pos[0] < 3.6) and (abs(self._vel[2]) < 0.6)
        floor_hit = near_floor and (self._fz_floor_f > 6.0)
        if floor_hit:
            self._floor_confirm_s += dt
        else:
            self._floor_confirm_s = max(0.0, self._floor_confirm_s - 2.0 * dt)
        self._on_floor = self._floor_confirm_s >= 0.04

        st = EstimatorState(
            t_s=t,
            pos_est=self._pos.copy(),
            vel_est=self._vel.copy(),
            R_est=self._R.copy(),
            roll_est=self._roll,
            pitch_est=self._pitch,
            yaw_est=self._yaw,
            omega_b_est=self._omega_b.copy(),
            omega_w_est=omega_w.copy(),
            sf_b_est=self._sf_b.copy(),
            s_T_est=s_T_est,
            d_N_est=d_N_est,
            v_T_est=v_T_est,
            v_N_est=v_N_est,
            v_S_est=v_S_est,
            psi_wall_est=psi_wall,
            omega_N_est=omega_N,
            tilt_est_deg=self._tilt_f.copy(),
            swing_est_deg=self._swing_f.copy(),
            wheel_vel_est=self._wheel_f.copy(),
            prop_est_rad_s=self._prop_f.copy(),
            est_thrust_N=est_thrust.copy(),
            fn_wall_est=float(self._fn_wall_f),
            fz_floor_est=float(self._fz_floor_f),
            on_wall_est=bool(self._on_wall),
            on_floor_est=bool(self._on_floor),
            flight_V_est=float(frame.flight_V),
            flight_A_est=float(frame.flight_A),
            ground_V_est=float(frame.ground_V),
            ground_A_est=float(frame.ground_A),
            dV_dt_est=float(self._dV_dt),
            odom_age_s=float(max(0.0, t - self._last_odom_t)),
        )
        self.state = st
        return st
