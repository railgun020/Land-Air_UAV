"""R35 Plan E 1200 Hz free-base MuJoCo plant with pure-observer telemetry.

Key upgrades over atmo_r34/plant.py:
  - Supports 0 < theta_deg <= 90.0 (wall90) and optional corner_radius_m fillet.
  - Widens _solve_wall_pose gamma clamp from [-0.35, 0.35] to [-0.45, 0.45] rad (+-25.8 deg).
  - Defaults early_stop=False (no failure interception inside the physics loop).
  - Replaces OnlineStats with pure-observer ObserverStats tracking 4-tier (0.0/0.1/0.2/0.5 N)
    four-wheel wall_0 contact and upward climb runs at native 1200 Hz.
  - Records max_abs_xfrc_base, max_abs_qfrc_applied, wall_load_source="wall_0_only",
    gravity_vec, mass/thrust/friction scales, and init_v_T_mps transparently.
  - Supports optional initial tangential velocity init_v_T_mps (main baseline = 0.0).
"""

from __future__ import annotations

from copy import deepcopy
import csv
import gzip
import json
import math
import os
from pathlib import Path
import threading

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import (
    CONFIG_SHA,
    GEAR,
    KF,
    KQ,
    KT,
    RM,
    SIDE,
    SPIN,
    STATIONS,
)

from .scene import (
    DEFAULTS,
    PROXY_WALL_ORIGIN,
    WALL_HALF_LEN,
    WALL_ORIGIN,
    build_model,
    rotated_gravity,
    wall_frame,
)

PROP_MODES = ("wheel_only", "pos_prop", "rev_prop")
ORIENTATIONS = ("belly", "back")

SUBSTEPS = 24
DT_SUB = 1.0 / 1200.0
DT_CTRL = SUBSTEPS * DT_SUB
PHYSICS_HZ = 1200.0
WHEEL_MAX_RAD_S = 6.042
PROP_MAX_RAD_S = 1600.0
WHEEL_RADIUS = 0.159
WHEEL_HALF_WIDTH = 0.019

_OBS_THRESHOLDS = (
    ("gt0p0", 0.0),
    ("gt0p1", 0.1),
    ("gt0p2", 0.2),
    ("gt0p5", 0.5),
)

_POSE_CACHE_LOCK = threading.Lock()
_POSE_CACHE: dict[tuple, tuple[float, float, np.ndarray]] = {}


def _quat_from_ry(ry: float) -> np.ndarray:
    h = 0.5 * ry
    return np.array([math.cos(h), 0.0, math.sin(h), 0.0], dtype=float)


def _quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    a = a / n
    h = 0.5 * float(angle_rad)
    s = math.sin(h)
    return np.array([math.cos(h), a[0] * s, a[1] * s, a[2] * s], dtype=float)


def _quat_from_rxy(rx: float, ry: float) -> np.ndarray:
    return _quat_mul(_quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), rx), _quat_from_ry(ry))


def _quat_back(theta_rad: float, gamma_rad: float, roll_rad: float = 0.0) -> np.ndarray:
    a = 0.5 * theta_rad
    q0 = np.array([0.0, math.cos(a), 0.0, math.sin(a)], dtype=float)
    hg = 0.5 * gamma_rad
    qg = np.array([math.cos(hg), 0.0, math.sin(hg), 0.0], dtype=float)
    qr = _quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), roll_rad)
    return _quat_mul(_quat_mul(q0, qg), qr)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _euler_from_mat(R: np.ndarray) -> tuple[float, float, float]:
    yaw = math.atan2(R[1, 0], R[0, 0])
    pitch = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    roll = math.atan2(R[2, 1], R[2, 2])
    return roll, pitch, yaw


def thrust_to_prop_cmd(
    force_N: np.ndarray | float,
    eta_rev: float = 0.70,
    allow_reverse: bool = False,
) -> np.ndarray:
    f = np.broadcast_to(np.asarray(force_N, dtype=float), (4,)).copy()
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


class ObserverStats:
    """Pure-observer 1200 Hz accumulator (zero interception, zero early stop)."""

    def __init__(self) -> None:
        self.n = 0
        self.t0 = 0.0
        self.t_last = 0.0
        self.s0 = None
        self.s_last = 0.0
        self.sc0 = None
        self.sc_last = 0.0
        self.zc0 = None
        self.zc_last = 0.0
        self.y0 = None
        self.peak_lat = 0.0
        self.s_max = -1e18
        self.z_max = -1e18
        self.s_max_rel = -1e18
        self.z_max_rel = -1e18
        self.s_max_t = 0.0
        self.z_max_t = 0.0
        self.s_max_4w_ng = 0.0
        self.z_max_4w_ng = 0.0
        self.any_4w_ng = False
        self.max_rollback = 0.0
        self.peak_v_T = -1e18
        self.v_T_sum = 0.0
        self.min_wheel_N = float("inf")
        self.min_per_wheel = [float("inf")] * 4
        self.load_sum = np.zeros(4, dtype=float)
        self.lt_0p2_cnt = np.zeros(4, dtype=np.int64)
        self.gt_0_cnt = np.zeros(4, dtype=np.int64)
        self.n_ground = 0
        self.n_nonwheel = 0
        self.n_floor_wall = 0
        self.fn_sum = 0.0
        self.ft_sum = 0.0
        self.peak_head = 0.0
        self.head_sum = 0.0
        self.peak_roll = 0.0
        self.delta_min = float("inf")
        self.delta_max = -float("inf")
        self.thrust_sum = np.zeros(4, dtype=float)
        self.tilt_sum = np.zeros(4, dtype=float)
        self.peak_motor_A = 0.0
        self.peak_esc_A = 0.0
        self.min_flight_V = float("inf")
        self.min_ground_V = float("inf")

        # 4-tier run trackers
        self._wall_tot = [0] * 4
        self._wall_cur = [0] * 4
        self._wall_best = [0] * 4
        self._wall_cur_s0 = [0.0] * 4
        self._wall_cur_zc0 = [0.0] * 4
        self._wall_cur_t0 = [0.0] * 4
        self._wall_best_span = [None] * 4

        self._up_tot = [0] * 4
        self._up_cur = [0] * 4
        self._up_best = [0] * 4
        self._up_cur_s0 = [0.0] * 4
        self._up_cur_zc0 = [0.0] * 4
        self._up_cur_t0 = [0.0] * 4
        self._up_best_span = [None] * 4

    def update(
        self,
        t_s: float,
        s_T: float,
        s_com: float,
        z_com: float,
        y_base: float,
        v_T: float,
        head_err: float,
        roll_err: float,
        signed_delta_deg: float,
        wall_loads: np.ndarray,
        has_ground: bool,
        has_nonwheel: bool,
        fn_wall: float,
        ft_wall: float,
        thrust_N: np.ndarray,
        tilt_deg: np.ndarray,
        motor_A: float,
        esc_A: float,
        flight_V: float,
        ground_V: float,
    ) -> None:
        if self.n == 0:
            self.t0 = t_s
            self.s0 = s_T
            self.sc0 = s_com
            self.zc0 = z_com
            self.y0 = y_base
        self.n += 1
        self.t_last = t_s
        self.s_last = s_T
        self.sc_last = s_com
        self.zc_last = z_com

        ds_rel = s_T - self.s0
        dz_rel = z_com - self.zc0
        if ds_rel > self.s_max_rel:
            self.s_max_rel = ds_rel
            self.s_max_t = t_s
        if dz_rel > self.z_max_rel:
            self.z_max_rel = dz_rel
            self.z_max_t = t_s
        if s_T > self.s_max:
            self.s_max = s_T
        if z_com > self.z_max:
            self.z_max = z_com
        rb = self.s_max - s_T
        if rb > self.max_rollback:
            self.max_rollback = rb

        lat = abs(y_base - self.y0)
        if lat > self.peak_lat:
            self.peak_lat = lat
        if v_T > self.peak_v_T:
            self.peak_v_T = v_T
        self.v_T_sum += v_T

        lmin = float(np.min(wall_loads))
        if lmin < self.min_wheel_N:
            self.min_wheel_N = lmin
        for i in range(4):
            li = float(wall_loads[i])
            if li < self.min_per_wheel[i]:
                self.min_per_wheel[i] = li
            self.load_sum[i] += li
            if li < 0.2:
                self.lt_0p2_cnt[i] += 1
            if li > 0.0:
                self.gt_0_cnt[i] += 1

        if has_ground:
            self.n_ground += 1
            if lmin > 0.0 or float(np.max(wall_loads)) > 0.0:
                self.n_floor_wall += 1
        if has_nonwheel:
            self.n_nonwheel += 1
        if (not has_ground) and (lmin > 0.0):
            if not self.any_4w_ng or ds_rel > self.s_max_4w_ng:
                self.s_max_4w_ng = ds_rel
            if not self.any_4w_ng or dz_rel > self.z_max_4w_ng:
                self.z_max_4w_ng = dz_rel
            self.any_4w_ng = True

        self.fn_sum += fn_wall
        self.ft_sum += ft_wall
        if head_err > self.peak_head:
            self.peak_head = head_err
        self.head_sum += head_err
        if roll_err > self.peak_roll:
            self.peak_roll = roll_err
        if signed_delta_deg < self.delta_min:
            self.delta_min = signed_delta_deg
        if signed_delta_deg > self.delta_max:
            self.delta_max = signed_delta_deg
        self.thrust_sum += thrust_N
        self.tilt_sum += tilt_deg
        if motor_A > self.peak_motor_A:
            self.peak_motor_A = motor_A
        if esc_A > self.peak_esc_A:
            self.peak_esc_A = esc_A
        if flight_V < self.min_flight_V:
            self.min_flight_V = flight_V
        if ground_V < self.min_ground_V:
            self.min_ground_V = ground_V

        # 4-tier run tracking
        is_up = v_T > 0.0
        for idx, (_, thr) in enumerate(_OBS_THRESHOLDS):
            ok_w = lmin > thr
            if ok_w:
                self._wall_tot[idx] += 1
                if self._wall_cur[idx] == 0:
                    self._wall_cur_t0[idx] = t_s
                    self._wall_cur_s0[idx] = s_T
                    self._wall_cur_zc0[idx] = z_com
                self._wall_cur[idx] += 1
                if self._wall_cur[idx] > self._wall_best[idx]:
                    self._wall_best[idx] = self._wall_cur[idx]
                    self._wall_best_span[idx] = (
                        self._wall_cur_t0[idx],
                        t_s,
                        s_T - self._wall_cur_s0[idx],
                        z_com - self._wall_cur_zc0[idx],
                    )
            else:
                self._wall_cur[idx] = 0

            if ok_w and is_up:
                self._up_tot[idx] += 1
                if self._up_cur[idx] == 0:
                    self._up_cur_t0[idx] = t_s
                    self._up_cur_s0[idx] = s_T
                    self._up_cur_zc0[idx] = z_com
                self._up_cur[idx] += 1
                if self._up_cur[idx] > self._up_best[idx]:
                    self._up_best[idx] = self._up_cur[idx]
                    self._up_best_span[idx] = (
                        self._up_cur_t0[idx],
                        t_s,
                        s_T - self._up_cur_s0[idx],
                        z_com - self._up_cur_zc0[idx],
                    )
            else:
                self._up_cur[idx] = 0

    def finalize(self) -> dict:
        if self.n == 0:
            return dict(n_substeps=0)
        n = float(self.n)
        tiers = {}
        for idx, (key, thr) in enumerate(_OBS_THRESHOLDS):
            ws = self._wall_best_span[idx]
            us = self._up_best_span[idx]
            tiers[key] = dict(
                threshold_N=thr,
                total_4w_wall_steps=int(self._wall_tot[idx]),
                total_4w_wall_s=float(self._wall_tot[idx] / PHYSICS_HZ),
                pct_4w_wall=float(100.0 * self._wall_tot[idx] / n),
                longest_4w_wall_steps=int(self._wall_best[idx]),
                longest_4w_wall_s=float(self._wall_best[idx] / PHYSICS_HZ),
                longest_4w_wall_span=None if ws is None else dict(
                    t_start_s=float(ws[0]), t_end_s=float(ws[1]), ds_base_m=float(ws[2]), dz_com_m=float(ws[3])
                ),
                total_4w_up_steps=int(self._up_tot[idx]),
                total_4w_up_s=float(self._up_tot[idx] / PHYSICS_HZ),
                pct_4w_up=float(100.0 * self._up_tot[idx] / n),
                longest_4w_up_steps=int(self._up_best[idx]),
                longest_4w_up_s=float(self._up_best[idx] / PHYSICS_HZ),
                longest_4w_up_span=None if us is None else dict(
                    t_start_s=float(us[0]), t_end_s=float(us[1]), ds_base_m=float(us[2]), dz_com_m=float(us[3])
                ),
            )
        w0 = tiers["gt0p0"]
        u0s = w0["longest_4w_up_span"]
        return dict(
            n_substeps=self.n,
            duration_s=float(self.t_last - self.t0),
            ds_base_m=float(self.s_last - self.s0),
            ds_com_m=float(self.sc_last - self.sc0),
            dz_com_m=float(self.zc_last - self.zc0),
            max_s_T_delta_m=float(self.s_max_rel),
            max_z_com_delta_m=float(self.z_max_rel),
            max_s_T_4w_noground_m=float(self.s_max_4w_ng if self.any_4w_ng else 0.0),
            max_z_com_4w_noground_m=float(self.z_max_4w_ng if self.any_4w_ng else 0.0),
            peak_v_T_mps=float(self.peak_v_T),
            mean_v_T_mps=float(self.v_T_sum / n),
            max_rollback_m=float(self.max_rollback),
            four_wheel_wall=tiers,
            longest_4w_wall_s=w0["longest_4w_wall_s"],
            total_4w_wall_s=w0["total_4w_wall_s"],
            longest_4w_up_s=w0["longest_4w_up_s"],
            total_4w_up_s=w0["total_4w_up_s"],
            ds_longest_4w_up_m=float(u0s["ds_base_m"]) if u0s else 0.0,
            dz_longest_4w_up_m=float(u0s["dz_com_m"]) if u0s else 0.0,
            min_wheel_N=float(self.min_wheel_N),
            min_per_wheel_N=[float(x) for x in self.min_per_wheel],
            mean_per_wheel_N=[float(x / n) for x in self.load_sum],
            pct_lt_0p2N=[float(100.0 * c / n) for c in self.lt_0p2_cnt],
            pct_gt_0N=[float(100.0 * c / n) for c in self.gt_0_cnt],
            pct_no_ground_contact=float(100.0 * (self.n - self.n_ground) / n),
            pct_no_nonwheel_contact=float(100.0 * (self.n - self.n_nonwheel) / n),
            floor_wall_overlap_s=float(self.n_floor_wall / PHYSICS_HZ),
            mean_fn_wall_N=float(self.fn_sum / n),
            mean_ft_wall_N=float(self.ft_sum / n),
            peak_head_err_deg=float(self.peak_head),
            mean_head_err_deg=float(self.head_sum / n),
            peak_roll_err_deg=float(self.peak_roll),
            signed_delta_deg_min=float(self.delta_min),
            signed_delta_deg_max=float(self.delta_max),
            peak_lateral_m=float(self.peak_lat),
            mean_thrust_per_N=[float(x / n) for x in self.thrust_sum],
            mean_tilt_deg=[float(x / n) for x in self.tilt_sum],
            peak_motor_A=float(self.peak_motor_A),
            peak_esc_A=float(self.peak_esc_A),
            min_flight_V=float(self.min_flight_V),
            min_ground_V=float(self.min_ground_V),
        )


class ClimbPlant:
    """Free-base 1200 Hz MuJoCo plant on an inclined/vertical wall (or horizontal gravity proxy)."""

    def __init__(
        self,
        theta_deg: float,
        prop_mode: str = "wheel_only",
        orientation: str = "belly",
        eta_rev: float = 0.70,
        alpha_init_deg: tuple[float, ...] = (50.0, 50.0),
        swing_init_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        init_yaw_deg: float = 0.0,
        soc_init: float | None = None,
        init_prop_rad_s: tuple[float, float, float, float] | float = 0.0,
        init_v_T_mps: float = 0.0,
        along_m: float = 2.0,
        ground_start: bool = False,
        ground_x0_m: float = 2.60,
        corner_radius_m: float = 0.0,
        wall_half_len: float = WALL_HALF_LEN,
        require_init_4w_load: bool = True,
        seed: int = 3500,
        params: dict | None = None,
        record_history: bool = True,
        max_substeps: int = 18000,
        gravity_proxy: bool = False,
        early_stop: bool = False,
        use_model_cache: bool = True,
    ):
        if prop_mode not in PROP_MODES:
            raise ValueError(f"prop_mode must be in {PROP_MODES}, got {prop_mode!r}")
        if orientation not in ORIENTATIONS:
            raise ValueError(f"orientation must be in {ORIENTATIONS}, got {orientation!r}")
        if not (0.0 < float(eta_rev) <= 1.0):
            raise ValueError(f"eta_rev must be in (0, 1], got {eta_rev}")
        if ground_start and gravity_proxy:
            raise ValueError("ground_start requires real wall geometry (gravity_proxy=False)")
        if float(corner_radius_m) > 0.0 and gravity_proxy:
            raise ValueError("corner_radius_m requires real wall geometry (gravity_proxy=False)")

        self.theta_deg = float(theta_deg)
        self.prop_mode = prop_mode
        self.research_reversible = prop_mode == "rev_prop"
        self.orientation = orientation
        self.eta_rev = float(eta_rev) if self.research_reversible else 0.0
        if len(alpha_init_deg) == 2:
            self.alpha_init_deg = (
                float(alpha_init_deg[0]),
                float(alpha_init_deg[0]),
                float(alpha_init_deg[1]),
                float(alpha_init_deg[1]),
            )
        elif len(alpha_init_deg) == 4:
            self.alpha_init_deg = tuple(float(x) for x in alpha_init_deg)
        else:
            raise ValueError("alpha_init_deg must have len 2 or len 4")
        self.swing_init_deg = tuple(float(x) for x in swing_init_deg)
        if len(self.swing_init_deg) != 4:
            raise ValueError("swing_init_deg must have len 4")
        self.init_yaw_deg = float(init_yaw_deg)
        if np.ndim(init_prop_rad_s) == 0:
            self.init_prop_rad_s = np.full(4, float(init_prop_rad_s), dtype=float)
        else:
            self.init_prop_rad_s = np.asarray(init_prop_rad_s, dtype=float)
        if self.init_prop_rad_s.shape != (4,):
            raise ValueError("init_prop_rad_s must be scalar or len-4")
        self.init_v_T_mps = float(init_v_T_mps)
        self.along_m = float(along_m)
        self.ground_start = bool(ground_start)
        self.ground_x0_m = float(ground_x0_m)
        self.corner_radius_m = float(corner_radius_m)
        self.wall_half_len = float(wall_half_len)
        self.require_init_4w_load = bool(require_init_4w_load)
        self.seed = int(seed)
        self.record_history = bool(record_history)
        self.max_substeps = int(max_substeps)
        self.gravity_proxy = bool(gravity_proxy)
        self.early_stop = bool(early_stop)  # Always False in Plan E default

        p = {**DEFAULTS, **(params or {})}
        if soc_init is not None:
            p["flight_soc"] = float(soc_init)
        self.soc_init = float(p["flight_soc"])
        if prop_mode == "wheel_only":
            p["props_off"] = True
        self.params = p

        for key in ("mass_scale", "inertia_scale", "thrust_scale", "friction_scale"):
            if not (0.0 < p[key] < np.inf):
                raise ValueError(f"invalid {key}")
        for bus in ("flight", "ground"):
            if not 0.0 <= p[bus + "_soc"] <= 1.0 or not 0.0001 <= p[bus + "_r_ohm"] <= 0.2:
                raise ValueError(f"invalid {bus} battery param")

        self.T, self.N, self.wall_center, self.wall_ry = wall_frame(
            self.theta_deg, gravity_proxy=self.gravity_proxy, wall_half_len=self.wall_half_len
        )
        self.wall_origin = PROXY_WALL_ORIGIN.copy() if self.gravity_proxy else WALL_ORIGIN.copy()
        self.model, self.xml_sha256 = build_model(
            self.theta_deg,
            self.params,
            gravity_proxy=self.gravity_proxy,
            wall_half_len=self.wall_half_len,
            corner_radius_m=self.corner_radius_m,
            use_cache=use_model_cache,
        )
        m = self.model
        if self.gravity_proxy:
            m.opt.gravity[:] = rotated_gravity(self.theta_deg)
        self.data = mj.MjData(m)

        self.base = m.body("base").id
        self.wall_id = m.geom("wall_0").id
        self.floor_id = m.geom("floor").id
        self.wheel_geom_ids = [m.geom("wheel_geom_" + s).id for s in STATIONS]
        self.wheels = {gid: i for i, gid in enumerate(self.wheel_geom_ids)}
        self.props = np.array([m.body("prop_" + s).id for s in STATIONS])
        self.labels = [m.geom(i).name for i in range(m.ngeom)]
        self.robot = m.geom_bodyid != 0

        ids = np.array(
            [[m.joint(name + "_" + s).id for s in STATIONS] for name in ("tilt", "swing", "wheel", "prop")]
        )
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]

        self.init_flight_soc = float(self.params["flight_soc"])
        self.init_ground_soc = float(self.params["ground_soc"])
        self.init_flight_ocv = 12.8 + 4.0 * self.init_flight_soc
        self.init_ground_ocv = 12.8 + 4.0 * self.init_ground_soc

        self.observer = ObserverStats()
        self.max_abs_xfrc_base = 0.0
        self.max_abs_qfrc_applied = 0.0
        self.aborted = False
        self.reset()

    def wheel_wall_gaps(self) -> np.ndarray:
        d, m = self.data, self.model
        ids = self.wheel_geom_ids
        axes = d.geom_xmat[ids, 2::3]
        a = axes @ self.N
        ext = m.geom_size[ids, 0] * np.sqrt(np.maximum(0.0, 1.0 - a * a)) + m.geom_size[ids, 1] * np.abs(a)
        return (d.geom_xpos[ids] - self.wall_origin) @ self.N - ext

    def wheel_floor_gaps(self) -> np.ndarray:
        d, m = self.data, self.model
        ids = self.wheel_geom_ids
        a = d.geom_xmat[ids, 8]
        ext = m.geom_size[ids, 0] * np.sqrt(np.maximum(0.0, 1.0 - a * a)) + m.geom_size[ids, 1] * np.abs(a)
        return d.geom_xpos[ids, 2] - ext

    def _orientation_quat(self, gamma_rad: float, roll_rad: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
        th = 0.0 if self.gravity_proxy else math.radians(self.theta_deg)
        if self.orientation == "belly":
            q_base = _quat_mul(_quat_from_ry(-th + gamma_rad), _quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), roll_rad))
        else:
            q_base = _quat_back(th, gamma_rad, roll_rad=roll_rad)
        if abs(yaw_deg) > 1e-12:
            q_yaw = _quat_from_axis_angle(self.N, math.radians(yaw_deg))
            return _quat_mul(q_yaw, q_base)
        return q_base

    def _solve_wall_pose(
        self,
        alpha4_deg: tuple[float, float, float, float],
        swing4_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> tuple[float, float, float, np.ndarray]:
        """Cached damped-Newton solver for 4-wheel wall contact pose (handles asymmetric 4-corner alpha/swing).

        Solves (pitch gamma, roll) at psi=0 so all 4 wheels contact wall_0 evenly; caller then
        applies rotational invariance around +N for any init_yaw_deg (matches analyze_plan_e_bounds.py).
        """
        key = (
            tuple(round(float(x), 4) for x in alpha4_deg),
            tuple(round(float(x), 4) for x in swing4_deg),
            self.orientation,
        )
        with _POSE_CACHE_LOCK:
            cached = _POSE_CACHE.get(key)
        if cached is not None:
            return cached[0], cached[1], cached[2], cached[3].copy()

        m, d = self.model, self.data
        base_alpha = np.asarray(alpha4_deg, dtype=float)
        base_swing = np.deg2rad(np.asarray(swing4_deg, dtype=float))
        d.qpos[self.q[1]] = base_swing
        d.qvel[:] = 0.0

        def eval_gap(gamma: float, roll: float, alpha_deg: np.ndarray) -> np.ndarray:
            d.qpos[self.q[0]] = -SIDE * np.deg2rad(alpha_deg)
            d.qpos[self.q[1]] = base_swing
            d.qpos[:3] = self.wall_origin + self.along_m * self.T + 0.45 * self.N
            d.qpos[3:7] = self._orientation_quat(gamma, roll_rad=roll, yaw_deg=0.0)
            mj.mj_forward(m, d)
            return self.wheel_wall_gaps()

        gamma = 0.0
        roll = 0.0
        for _ in range(16):
            g0 = eval_gap(gamma, roll, base_alpha)
            res_p = float(0.5 * (g0[0] + g0[1]) - 0.5 * (g0[2] + g0[3]))
            res_r = float(0.5 * (g0[0] + g0[3]) - 0.5 * (g0[1] + g0[2]))
            if max(abs(res_p), abs(res_r)) < 1e-7:
                break
            eps = 1e-4
            gp = eval_gap(gamma + eps, roll, base_alpha)
            gr = eval_gap(gamma, roll + eps, base_alpha)
            J = np.array([
                [(0.5 * (gp[0] + gp[1]) - 0.5 * (gp[2] + gp[3]) - res_p) / eps,
                 (0.5 * (gr[0] + gr[1]) - 0.5 * (gr[2] + gr[3]) - res_p) / eps],
                [(0.5 * (gp[0] + gp[3]) - 0.5 * (gp[1] + gp[2]) - res_r) / eps,
                 (0.5 * (gr[0] + gr[3]) - 0.5 * (gr[1] + gr[2]) - res_r) / eps],
            ], dtype=float)
            try:
                step = np.linalg.solve(J + 1e-6 * np.eye(2), np.array([-res_p, -res_r]))
            except np.linalg.LinAlgError:
                break
            gamma = float(np.clip(gamma + np.clip(step[0], -0.15, 0.15), -0.45, 0.45))
            roll = float(np.clip(roll + np.clip(step[1], -0.15, 0.15), -0.45, 0.45))

        # Tiny per-wheel trim (skip if near 0/90 limit with big asymmetry) to absorb R9 0.33 mm CAD asymmetry
        trim = base_alpha.copy()
        for _ in range(8):
            gaps = eval_gap(gamma, roll, trim)
            err = gaps - float(np.mean(gaps))
            if float(np.max(np.abs(err))) < 2e-6:
                break
            dg = np.empty(4)
            for k in range(4):
                t2 = trim.copy()
                step_d = -0.1 if trim[k] > 89.5 else 0.1
                t2[k] += step_d
                dg[k] = (eval_gap(gamma, roll, t2)[k] - gaps[k]) / step_d
                if abs(dg[k]) < 1e-5:
                    dg[k] = 1e-5
            trim = np.clip(trim + 0.8 * np.clip(-err / dg, -0.4, 0.4), 0.0, 90.0)

        gaps = eval_gap(gamma, roll, trim)
        dist_N = 0.45 - float(np.max(gaps)) - 5.0e-5
        result = (float(dist_N), float(gamma), float(roll), trim.copy())
        with _POSE_CACHE_LOCK:
            _POSE_CACHE[key] = result
        return result[0], result[1], result[2], result[3].copy()

    def _solve_ground_pose(self, alpha_deg: float = 90.0) -> tuple[float, np.ndarray]:
        m, d = self.model, self.data
        d.qpos[:3] = [self.ground_x0_m, 0.0, 0.45]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.q[1]] = 0.0
        d.qvel[:] = 0.0
        trim = np.full(4, float(alpha_deg), dtype=float)
        for _ in range(6):
            d.qpos[self.q[0]] = -SIDE * np.deg2rad(trim)
            mj.mj_forward(m, d)
            gaps = self.wheel_floor_gaps()
            err = gaps - float(np.mean(gaps))
            if float(np.max(np.abs(err))) < 2e-6:
                break
            dg = np.empty(4)
            for k in range(4):
                t2 = trim.copy()
                step_d = -0.1 if trim[k] > 89.5 else 0.1
                t2[k] += step_d
                d.qpos[self.q[0]] = -SIDE * np.deg2rad(t2)
                mj.mj_forward(m, d)
                dg[k] = (self.wheel_floor_gaps()[k] - gaps[k]) / step_d
                if abs(dg[k]) < 1e-5:
                    dg[k] = 1e-5
            trim = np.clip(trim + 0.8 * np.clip(-err / dg, -0.5, 0.5), 5.0, 90.0)
        d.qpos[self.q[0]] = -SIDE * np.deg2rad(trim)
        mj.mj_forward(m, d)
        gaps = self.wheel_floor_gaps()
        return 0.45 - float(np.max(gaps)) - 4.0e-5, trim

    def reset(self) -> dict:
        m, d = self.model, self.data
        self.rng = np.random.default_rng(self.seed)
        if self.gravity_proxy:
            m.opt.gravity[:] = rotated_gravity(self.theta_deg)

        self.power = {
            name: dict(
                soc=self.params[name + "_soc"],
                V=12.8 + 4.0 * self.params[name + "_soc"],
                A=0.0, W=0.0, Wh=0.0, Ah=0.0, peak_A=0.0,
                min_V=12.8 + 4.0 * self.params[name + "_soc"],
            )
            for name in ("flight", "ground")
        }
        self.esc_A = np.zeros(4)
        self.motor_A = np.zeros(4)
        self.idle_A = np.zeros(4)
        self.peak_motor_A = 0.0
        self.peak_esc_A = np.zeros(4)
        self.drive_vel = np.zeros(4)
        self.force = np.zeros(4)
        self.load = np.zeros(4)
        self.wall_load = np.zeros(4)
        self.touch = np.zeros(4, dtype=bool)
        self.min_wheel_N = float("inf")
        self.bus_collapse = False
        self.esc_overcurrent = False
        self.motor_overcurrent = False
        self.nonwheel_events = 0
        self.ground_events = 0
        self.first_nonwheel = None
        self.first_ground = None
        self.max_abs_xfrc_base = 0.0
        self.max_abs_qfrc_applied = 0.0
        self.aborted = False
        self.observer = ObserverStats()

        mj.mj_resetData(m, d)

        if self.ground_start:
            z_init, trim = self._solve_ground_pose(self.alpha_init_deg[0] if self.alpha_init_deg else 90.0)
            d.qpos[:3] = [self.ground_x0_m, 0.0, z_init]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            self.init_gamma_deg = 0.0
            self.init_roll_deg = 0.0
            self.init_dist_m = z_init
            self.init_trim_deg = trim.tolist()
            tilt_rad = -SIDE * np.deg2rad(trim)
            swing_rad = np.zeros(4)
            w0 = np.zeros(4)
            ctrl_w = np.zeros(4)
        else:
            dist_N, gamma_rad, roll_rad, trim = self._solve_wall_pose(self.alpha_init_deg, self.swing_init_deg)
            self.init_gamma_deg = math.degrees(gamma_rad)
            self.init_roll_deg = math.degrees(roll_rad)
            self.init_dist_m = float(dist_N)
            self.init_trim_deg = trim.tolist()
            d.qpos[:3] = self.wall_origin + self.along_m * self.T + dist_N * self.N
            d.qpos[3:7] = self._orientation_quat(gamma_rad, roll_rad=roll_rad, yaw_deg=self.init_yaw_deg)
            tilt_rad = -SIDE * np.deg2rad(trim)
            swing_rad = np.deg2rad(np.asarray(self.swing_init_deg, dtype=float))
            if self.prop_mode == "wheel_only":
                w0 = np.zeros(4)
                ctrl_w = np.zeros(4)
            elif self.prop_mode == "pos_prop":
                w0 = np.clip(self.init_prop_rad_s, 0.0, PROP_MAX_RAD_S)
                f0 = KF * w0 * w0 * self.params["thrust_scale"]
                f0[w0 < 1.0] = 0.0
                ctrl_w = np.clip(np.where(w0 >= 1.0, w0 + (f0 * KQ) / 0.009, 0.0), 0.0, PROP_MAX_RAD_S)
            else:
                w0 = np.clip(self.init_prop_rad_s, -PROP_MAX_RAD_S, PROP_MAX_RAD_S)
                f0 = KF * w0 * np.abs(w0) * np.where(w0 < 0.0, self.eta_rev, 1.0) * self.params["thrust_scale"]
                f0[np.abs(w0) < 1.0] = 0.0
                ctrl_w = np.clip(
                    np.where(np.abs(w0) >= 1.0, w0 + (f0 * KQ) / 0.009, 0.0),
                    -PROP_MAX_RAD_S,
                    PROP_MAX_RAD_S,
                )

        d.qpos[self.q[0]] = tilt_rad
        d.qpos[self.q[1]] = swing_rad
        d.qpos[self.q[2]] = 0.0
        d.qpos[self.q[3]] = 0.0
        d.qvel[:] = 0.0
        if not self.ground_start and self.init_v_T_mps != 0.0:
            d.qvel[:3] = self.init_v_T_mps * self.T
        d.qvel[self.v[3]] = SPIN * w0
        d.ctrl[::4] = tilt_rad
        d.ctrl[1::4] = swing_rad
        d.ctrl[2::4] = 0.0
        d.ctrl[3::4] = SPIN * ctrl_w

        mj.mj_forward(m, d)
        self._aero()
        self._limits()
        mj.mj_forward(m, d)

        self._contacts(record_events=False)
        self.initial_contacts = [
            dict(geom_a=self.labels[int(c.geom1)], geom_b=self.labels[int(c.geom2)], dist_m=float(c.dist))
            for c in d.contact
        ]
        if not self.ground_start and self.require_init_4w_load:
            if not np.all(self.wall_load > 0.0):
                raise RuntimeError(
                    f"initial wall load not all positive: {self.wall_load.tolist()} at alpha={self.alpha_init_deg}"
                )
        elif self.ground_start:
            if not np.all(self.load > 0.0):
                raise RuntimeError(f"initial ground load not all positive: {self.load.tolist()}")

        self.pos0 = d.qpos[:3].copy()
        self.s_T0 = float(np.dot(self.pos0 - self.wall_origin, self.T))
        self.z0 = float(self.pos0[2])
        self.com0 = d.subtree_com[self.base].copy()
        self.s_com0 = float(np.dot(self.com0 - self.wall_origin, self.T))
        self.z_com0 = float(self.com0[2])

        self.i = 0
        self.steps = 0

        if self.record_history:
            n = self.max_substeps
            self._idx = 0
            self._buf = {
                "t": np.empty(n, dtype=np.float64),
                "s_T": np.empty(n, dtype=np.float64),
                "s_com": np.empty(n, dtype=np.float64),
                "z_base": np.empty(n, dtype=np.float64),
                "z_com": np.empty(n, dtype=np.float64),
                "y_base": np.empty(n, dtype=np.float64),
                "v_T": np.empty(n, dtype=np.float64),
                "v_N": np.empty(n, dtype=np.float64),
                "head_err_deg": np.empty(n, dtype=np.float64),
                "max_roll_err_deg": np.empty(n, dtype=np.float64),
                "signed_delta_deg": np.empty(n, dtype=np.float64),
                "wheel_loads": np.empty((n, 4), dtype=np.float64),
                "wall_loads": np.empty((n, 4), dtype=np.float64),
                "ground_contact": np.empty(n, dtype=bool),
                "nonwheel_contact": np.empty(n, dtype=bool),
                "fn_wall_N": np.empty(n, dtype=np.float64),
                "ft_wall_N": np.empty(n, dtype=np.float64),
                "thrust_N": np.empty((n, 4), dtype=np.float64),
                "prop_rad_s": np.empty((n, 4), dtype=np.float64),
                "tilt_deg": np.empty((n, 4), dtype=np.float64),
                "tilt_tau_Nm": np.empty((n, 4), dtype=np.float64),
                "swing_deg": np.empty((n, 4), dtype=np.float64),
                "wheel_rad_s": np.empty((n, 4), dtype=np.float64),
                "wheel_tau_Nm": np.empty((n, 4), dtype=np.float64),
                "flight_V": np.empty(n, dtype=np.float64),
                "flight_A": np.empty(n, dtype=np.float64),
                "flight_Wh": np.empty(n, dtype=np.float64),
                "ground_V": np.empty(n, dtype=np.float64),
                "ground_A": np.empty(n, dtype=np.float64),
                "ground_Wh": np.empty(n, dtype=np.float64),
                "max_motor_A": np.empty(n, dtype=np.float64),
                "max_esc_A": np.empty(n, dtype=np.float64),
                "pos": np.empty((n, 3), dtype=np.float64),
            }
        else:
            self._buf = {}
            self._idx = 0

        self._sense()
        return self.obs

    def _aero(self) -> None:
        d = self.data
        xb = float(np.max(np.abs(d.xfrc_applied[self.base])))
        qa = float(np.max(np.abs(d.qfrc_applied)))
        if xb > self.max_abs_xfrc_base:
            self.max_abs_xfrc_base = xb
        if qa > self.max_abs_qfrc_applied:
            self.max_abs_qfrc_applied = qa
        assert xb == 0.0, f"forbidden xfrc_applied on base: {xb}"
        assert qa == 0.0, f"forbidden qfrc_applied: {qa}"

        w = d.qvel[self.v[3]] * SPIN
        if self.prop_mode == "wheel_only" or self.params["props_off"]:
            f = np.zeros(4)
        elif self.prop_mode == "pos_prop":
            f = KF * w * w * self.params["thrust_scale"]
            f[w < 1.0] = 0.0
        else:
            f = KF * w * np.abs(w) * np.where(w < 0.0, self.eta_rev, 1.0) * self.params["thrust_scale"]
            f[np.abs(w) < 1.0] = 0.0
        self.force = f
        axis = d.xmat[self.props, 2::3]
        d.xfrc_applied[self.props, :3] = axis * f[:, None]
        d.xfrc_applied[self.props, 3:] = axis * (-SPIN * KQ * f)[:, None]

    def _limits(self) -> None:
        d, m = self.data, self.model
        f, g = self.power["flight"], self.power["ground"]
        vel = d.qvel[self.v]
        emf = KT * np.abs(vel[3])

        if self.prop_mode == "wheel_only" or self.params["props_off"] or f["soc"] <= 0.0:
            self.idle_A = np.zeros(4)
            cap = np.zeros(4)
        elif self.prop_mode == "pos_prop":
            self.idle_A = np.minimum(2.0, np.maximum(0.0, vel[3] * SPIN / 460.0))
            ocv = 12.8 + 4.0 * f["soc"]
            R = self.params["flight_r_ohm"]
            request = np.clip((d.ctrl[3::4] - vel[3]) * SPIN * 0.009 / KT + self.idle_A, self.idle_A, 80.0)
            hi = ocv
            lo = ocv * 0.5
            for _ in range(14):
                v = 0.5 * (hi + lo)
                I = np.minimum(request, np.maximum(self.idle_A, (0.965 * v - emf) / RM))
                P = float(((emf + RM * I) * I).sum()) / 0.965
                if P * R > v * (ocv - v):
                    hi = v
                else:
                    lo = v
            if lo == ocv * 0.5:
                self.bus_collapse = True
                raise FloatingPointError("flight bus collapse")
            cap = KT * np.maximum(0.0, np.minimum(request, (0.965 * lo - emf) / RM) - self.idle_A)
        else:
            self.idle_A = np.minimum(2.0, np.abs(vel[3]) / 460.0)
            ocv = 12.8 + 4.0 * f["soc"]
            R = self.params["flight_r_ohm"]
            request = np.minimum(65.0, self.idle_A + np.abs(d.ctrl[3::4] - vel[3]) * 0.009 / KT)
            hi = ocv
            lo = ocv * 0.5
            for _ in range(15):
                v = 0.5 * (hi + lo)
                I = np.minimum(request, np.maximum(self.idle_A, (0.965 * v - emf) / RM))
                P = float(((emf + RM * I) * I).sum()) / 0.965
                if P * R > v * (ocv - v):
                    hi = v
                else:
                    lo = v
            if lo == ocv * 0.5:
                self.bus_collapse = True
                raise FloatingPointError("flight bus collapse")
            cap = KT * np.maximum(0.0, np.minimum(request, (0.965 * lo - emf) / RM) - self.idle_A)

        w = np.abs(vel[2]) * GEAR
        V = min(7.4, 0.94 * g["V"]) if g["soc"] > 0.0 else 0.0
        wheel = np.minimum(0.0392 * V / 7.4, 0.147 * np.maximum(0.0, V / 7.4 - w / 52.36)) * GEAR * 0.82
        v12 = min(12.0, 0.94 * g["V"]) / 12.0 if g["soc"] > 0.0 else 0.0
        t = np.minimum(6.0 * v12, 9.0 * np.maximum(0.0, v12 - np.abs(vel[0]) / 6.0))
        s = np.minimum(1.569 * v12, 4.903 * np.maximum(0.0, v12 - np.abs(vel[1]) / 7.874))
        limits = m.actuator_forcerange.reshape(4, 4, 2)
        limits[:, 0, 1] = t
        limits[:, 1, 1] = s
        limits[:, 2, 1] = wheel
        limits[:, 3, 1] = cap
        limits[:, :, 0] = -limits[:, :, 1]
        if self.prop_mode == "pos_prop":
            limits[::2, 3, 0] = 0.0
            limits[1::2, 3, 1] = 0.0
        self.drive_vel = vel

    def _ledger(self) -> None:
        tau = self.data.actuator_force.reshape(4, 4).T
        if self.prop_mode == "wheel_only":
            self.motor_A = np.zeros(4)
            p_flight = 0.0
            p = np.zeros(4)
        else:
            self.motor_A = np.abs(tau[3]) / KT + self.idle_A
            max_m = float(np.max(self.motor_A))
            if max_m > self.peak_motor_A:
                self.peak_motor_A = max_m
            if self.research_reversible and max_m > 65.0001:
                self.motor_overcurrent = True
            p = (KT * np.abs(self.drive_vel[3]) * self.motor_A + RM * self.motor_A**2) / 0.965
            p_flight = float(p.sum())

        a = np.abs(tau[:3])
        mech = np.maximum(0.0, tau[:3] * self.drive_vel[:3])
        ground = 5.0 + float(mech.sum() / 0.70 + 2.0 * a[0].sum() + 3.0 * a[1].sum() + 4.0 * a[2].sum()) / 0.9
        for name, P, Ah in (("flight", p_flight, 10.0), ("ground", ground, 4.0)):
            bus = self.power[name]
            ocv = 12.8 + 4.0 * bus["soc"]
            R = self.params[name + "_r_ohm"]
            disc = ocv**2 - 4.0 * R * P
            if disc < 0.0:
                self.bus_collapse = True
                raise FloatingPointError(name + " bus collapse")
            V = 0.5 * (ocv + math.sqrt(disc))
            A = P / V if bus["soc"] > 0.0 else 0.0
            if name == "flight":
                self.esc_A = p / V if V > 0.0 else np.zeros(4)
                np.maximum(self.peak_esc_A, self.esc_A, out=self.peak_esc_A)
                if float(np.max(self.esc_A)) > 80.000001:
                    self.esc_overcurrent = True
            dq = A / 4320000.0
            bus["V"] = V
            bus["A"] = A
            bus["W"] = V * A
            bus["soc"] = max(0.0, bus["soc"] - dq / Ah)
            bus["Ah"] += dq
            bus["Wh"] += V * dq
            if A > bus["peak_A"]:
                bus["peak_A"] = A
            if V < bus["min_V"]:
                bus["min_V"] = V

    def _contacts(self, record_events: bool = True) -> tuple[float, float, bool, bool]:
        d, m = self.data, self.model
        self.load.fill(0.0)
        self.wall_load.fill(0.0)
        fn_wall = 0.0
        ft_wall = 0.0
        has_ground = False
        has_nonwheel = False
        f6 = np.empty(6)

        for j in range(d.ncon):
            c = d.contact[j]
            a, b = int(c.geom1), int(c.geom2)
            sign_on_robot = -1.0
            if not self.robot[a]:
                a, b = b, a
                sign_on_robot = 1.0
            mj.mj_contactForce(m, d, j, f6)
            frame = c.frame.reshape(3, 3)
            f_world = sign_on_robot * (f6[:3] @ frame)
            is_wheel = a in self.wheels
            if is_wheel:
                wi = self.wheels[a]
                self.touch[wi] = True
                self.load[wi] += f6[0]
                if b == self.wall_id:
                    self.wall_load[wi] += f6[0]
            if b == self.wall_id:
                fn_wall += float(np.dot(f_world, self.N))
                ft_wall += float(np.dot(f_world, self.T))
            if b == self.floor_id:
                has_ground = True
                if record_events:
                    self.ground_events += 1
                    if self.first_ground is None:
                        self.first_ground = dict(step=self.steps, t_s=self.steps * DT_SUB, geom=self.labels[a])
            if not is_wheel:
                has_nonwheel = True
                if record_events:
                    self.nonwheel_events += 1
                    if self.first_nonwheel is None:
                        self.first_nonwheel = dict(
                            step=self.steps,
                            t_s=self.steps * DT_SUB,
                            geom_a=self.labels[a],
                            geom_b=self.labels[b],
                        )
        return fn_wall, ft_wall, has_ground, has_nonwheel

    def attitude_errors(self) -> tuple[float, float]:
        d = self.data
        heading = d.xmat[self.base, 0::3]
        dot_h = float(np.clip(np.dot(heading, self.T), -1.0, 1.0))
        head_err_deg = math.degrees(math.acos(dot_h))

        axes = d.geom_xmat[self.wheel_geom_ids, 2::3]
        sign = SIDE[:, None] if self.orientation == "belly" else -SIDE[:, None]
        roll = np.cross(axes, self.N) * sign
        norms = np.linalg.norm(roll, axis=1)
        dots = np.where(norms > 1e-12, (roll @ self.T) / np.maximum(1e-12, norms), 0.0)
        dots = np.clip(dots, -1.0, 1.0)
        max_roll_err_deg = float(np.degrees(np.arccos(np.min(dots))))
        return head_err_deg, max_roll_err_deg

    def signed_delta_deg(self) -> float:
        """Signed nose pitch relative to wall tangent +T (+ = nose into wall toward -N)."""
        heading = self.data.xmat[self.base, 0::3]
        return math.degrees(math.atan2(float(np.dot(heading, -self.N)), float(np.dot(heading, self.T))))

    def _sense(self) -> None:
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)
        roll, pitch, yaw = _euler_from_mat(R)
        head_err, roll_err = self.attitude_errors()
        pos = d.qpos[:3]
        vel = d.qvel[:3]
        self.raw = dict(
            t=self.i * DT_CTRL,
            pos=pos.tolist(),
            vel=vel.tolist(),
            gyro=d.qvel[3:6].tolist(),
            rpy=[roll, pitch, yaw],
            s_T=float(np.dot(pos - self.wall_origin, self.T)),
            v_T=float(np.dot(vel, self.T)),
            v_N=float(np.dot(vel, self.N)),
            head_err_deg=head_err,
            max_roll_err_deg=roll_err,
            signed_delta_deg=self.signed_delta_deg(),
            wheel_rad_s=(SIDE * d.qvel[self.v[2]]).tolist(),
            prop_rad_s=(SPIN * d.qvel[self.v[3]]).tolist(),
            tilt_deg=(-SIDE * np.rad2deg(d.qpos[self.q[0]])).tolist(),
            wheel_loads=self.load.tolist(),
            wall_loads=self.wall_load.tolist(),
            touch=self.touch.tolist(),
        )
        self.obs = self.raw

    def _control(self, cmd: dict) -> None:
        tilt_deg = np.asarray(cmd["tilt_deg"], dtype=float)
        swing_deg = np.asarray(cmd.get("swing_deg", (0.0, 0.0, 0.0, 0.0)), dtype=float)
        wheel_rad_s = np.asarray(cmd["wheel_rad_s"], dtype=float)
        prop_rad_s = np.asarray(cmd["prop_rad_s"], dtype=float)
        d = self.data
        d.ctrl[::4] = -SIDE * np.deg2rad(tilt_deg)
        d.ctrl[1::4] = np.deg2rad(swing_deg)
        d.ctrl[2::4] = np.clip(SIDE * wheel_rad_s, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        if self.prop_mode == "wheel_only":
            d.ctrl[3::4] = 0.0
        elif self.prop_mode == "pos_prop":
            d.ctrl[3::4] = SPIN * np.clip(prop_rad_s, 0.0, PROP_MAX_RAD_S)
        else:
            d.ctrl[3::4] = SPIN * np.clip(prop_rad_s, -PROP_MAX_RAD_S, PROP_MAX_RAD_S)

    def step_direct(self, cmd: dict) -> dict:
        m, d = self.model, self.data
        self.touch[:] = False
        for _ in range(SUBSTEPS):
            self._control(cmd)
            self._aero()
            self._limits()
            mj.mj_step(m, d)
            self._ledger()
            self.steps += 1

            fn_wall, ft_wall, has_ground, has_nonwheel = self._contacts(record_events=True)
            pos = d.qpos[:3]
            vel = d.qvel[:3]
            com = d.subtree_com[self.base]
            head_err, roll_err = self.attitude_errors()
            s_delta = self.signed_delta_deg()
            t_s = self.steps * DT_SUB
            s_T = float(np.dot(pos - self.wall_origin, self.T))
            s_com = float(np.dot(com - self.wall_origin, self.T))
            if self.gravity_proxy:
                th = math.radians(self.theta_deg)
                z_com_phys = float(s_com * math.sin(th) + (com[2] - self.wall_origin[2]) * math.cos(th))
            else:
                z_com_phys = float(com[2])
            max_m_A = float(np.max(self.motor_A))
            max_e_A = float(np.max(self.esc_A))
            f_V = float(self.power["flight"]["V"])
            g_V = float(self.power["ground"]["V"])
            tilt_now = -SIDE * np.rad2deg(d.qpos[self.q[0]])

            if self.record_history and self._idx < self.max_substeps:
                k = self._idx
                b = self._buf
                b["t"][k] = t_s
                b["pos"][k] = pos
                b["s_T"][k] = s_T
                b["s_com"][k] = s_com
                b["z_base"][k] = float(pos[2])
                b["z_com"][k] = z_com_phys
                b["y_base"][k] = float(pos[1])
                b["v_T"][k] = float(np.dot(vel, self.T))
                b["v_N"][k] = float(np.dot(vel, self.N))
                b["head_err_deg"][k] = head_err
                b["max_roll_err_deg"][k] = roll_err
                b["signed_delta_deg"][k] = s_delta
                b["wheel_loads"][k] = self.load
                b["wall_loads"][k] = self.wall_load
                b["ground_contact"][k] = has_ground
                b["nonwheel_contact"][k] = has_nonwheel
                b["fn_wall_N"][k] = fn_wall
                b["ft_wall_N"][k] = ft_wall
                b["thrust_N"][k] = self.force
                b["prop_rad_s"][k] = SPIN * d.qvel[self.v[3]]
                b["tilt_deg"][k] = tilt_now
                b["tilt_tau_Nm"][k] = -SIDE * d.actuator_force[::4]
                b["swing_deg"][k] = np.rad2deg(d.qpos[self.q[1]])
                b["wheel_rad_s"][k] = SIDE * d.qvel[self.v[2]]
                b["wheel_tau_Nm"][k] = SIDE * d.actuator_force[2::4]
                b["flight_V"][k] = f_V
                b["flight_A"][k] = float(self.power["flight"]["A"])
                b["flight_Wh"][k] = float(self.power["flight"]["Wh"])
                b["ground_V"][k] = g_V
                b["ground_A"][k] = float(self.power["ground"]["A"])
                b["ground_Wh"][k] = float(self.power["ground"]["Wh"])
                b["max_motor_A"][k] = max_m_A
                b["max_esc_A"][k] = max_e_A
                self._idx = k + 1

            lmin = float(np.min(self.load))
            if lmin < self.min_wheel_N:
                self.min_wheel_N = lmin

            self.observer.update(
                t_s,
                s_T,
                s_com,
                z_com_phys,
                float(pos[1]),
                float(np.dot(vel, self.T)),
                head_err,
                roll_err,
                s_delta,
                self.wall_load,
                has_ground,
                has_nonwheel,
                fn_wall,
                ft_wall,
                self.force,
                tilt_now,
                max_m_A,
                max_e_A,
                f_V,
                g_V,
            )

        mj.mj_forward(m, d)
        self.i += 1
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("unstable plant")
        self._sense()
        return self.obs

    def observer_result(self) -> dict:
        return self.observer.finalize()

    def trajectory(self) -> dict[str, np.ndarray]:
        if not self.record_history:
            raise RuntimeError("record_history was False")
        n = self._idx
        return {k: v[:n].copy() for k, v in self._buf.items()}

    def meta(self) -> dict:
        return dict(
            theta_deg=self.theta_deg,
            gravity_proxy=self.gravity_proxy,
            gravity_vec=[float(x) for x in self.model.opt.gravity],
            physics_hz=int(PHYSICS_HZ),
            dt_sub=float(DT_SUB),
            dt_ctrl=float(DT_CTRL),
            nq=int(self.model.nq),
            nu=int(self.model.nu),
            mass_scale=float(self.params["mass_scale"]),
            inertia_scale=float(self.params["inertia_scale"]),
            thrust_scale=float(self.params["thrust_scale"]),
            friction_scale=float(self.params["friction_scale"]),
            wall_load_source="wall_0_only",
            wall_half_len_m=self.wall_half_len,
            corner_radius_m=self.corner_radius_m,
            max_abs_xfrc_base=float(self.max_abs_xfrc_base),
            max_abs_qfrc_applied=float(self.max_abs_qfrc_applied),
            prop_mode=self.prop_mode,
            research_reversible=self.research_reversible,
            orientation=self.orientation,
            eta_rev=self.eta_rev,
            alpha_init_deg=list(self.alpha_init_deg),
            swing_init_deg=list(self.swing_init_deg),
            init_yaw_deg=self.init_yaw_deg,
            init_gamma_deg=self.init_gamma_deg,
            init_roll_deg=getattr(self, "init_roll_deg", 0.0),
            soc_init=self.soc_init,
            init_prop_rad_s=self.init_prop_rad_s.tolist(),
            init_v_T_mps=self.init_v_T_mps,
            require_init_4w_load=self.require_init_4w_load,
            along_m=self.along_m,
            ground_start=self.ground_start,
            ground_x0_m=self.ground_x0_m,
            seed=self.seed,
            mass_kg=float(self.model.body_mass.sum()),
            xml_sha256=self.xml_sha256,
            config_sha256=CONFIG_SHA,
            init_flight_soc=self.init_flight_soc,
            init_flight_ocv_V=self.init_flight_ocv,
            init_ground_soc=self.init_ground_soc,
            init_ground_ocv_V=self.init_ground_ocv,
            init_dist_m=self.init_dist_m,
            initial_contacts=deepcopy(self.initial_contacts),
            nonwheel_events=self.nonwheel_events,
            ground_events=self.ground_events,
            first_nonwheel=self.first_nonwheel,
            first_ground=self.first_ground,
            peak_motor_A=float(self.peak_motor_A),
            peak_esc_A=float(np.max(self.peak_esc_A)),
            min_flight_V=float(self.power["flight"]["min_V"]),
            min_ground_V=float(self.power["ground"]["min_V"]),
            flight_Wh=float(self.power["flight"]["Wh"]),
            ground_Wh=float(self.power["ground"]["Wh"]),
            bus_collapse=self.bus_collapse,
            esc_overcurrent=self.esc_overcurrent,
            motor_overcurrent=self.motor_overcurrent,
        )


def run_climb(
    plant: ClimbPlant,
    ctrl,
    duration_s: float,
) -> tuple[dict[str, np.ndarray] | None, dict, list[dict]]:
    """Run closed-loop control for duration_s and track controller phase trace."""
    n_ticks = int(round(float(duration_s) / DT_CTRL))
    phase_trace: list[dict] = []
    last_phase = None
    error: str | None = None
    for tick in range(n_ticks):
        ph = getattr(ctrl, "phase", None)
        if ph is not None and ph != last_phase:
            phase_trace.append(dict(t_s=round(float(plant.data.time), 4), phase=str(ph)))
            last_phase = ph
        try:
            cmd = ctrl.command(plant)
            plant.step_direct(cmd)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
    ph = getattr(ctrl, "phase", None)
    if ph is not None and ph != last_phase:
        phase_trace.append(dict(t_s=round(float(plant.data.time), 4), phase=str(ph)))

    meta = plant.meta()
    meta["controller_phase_trace"] = phase_trace
    meta["error"] = error
    meta["oracle"] = bool(getattr(ctrl, "oracle", True))
    meta["oracle_signals"] = list(getattr(ctrl, "oracle_signals", []))
    traj = plant.trajectory() if plant.record_history else None
    return traj, meta, phase_trace


CSV_HEADER = [
    "t_s",
    "s_T_m",
    "s_com_m",
    "z_com_m",
    "y_base_m",
    "v_T_mps",
    "v_N_mps",
    "head_err_deg",
    "roll_err_deg",
    "delta_deg",
    "L_FL_N",
    "L_FR_N",
    "L_RR_N",
    "L_RL_N",
    "g_con",
    "nw_con",
    "F_FL_N",
    "F_FR_N",
    "F_RR_N",
    "F_RL_N",
    "tilt_FL_deg",
    "tilt_FR_deg",
    "tilt_RR_deg",
    "tilt_RL_deg",
    "w_FL_rad_s",
    "w_FR_rad_s",
    "w_RR_rad_s",
    "w_RL_rad_s",
    "fn_wall_N",
    "ft_wall_N",
    "flight_V",
    "ground_V",
    "max_motor_A",
    "max_esc_A",
]


def save_run_artifacts(
    out_dir: str | Path,
    traj: dict[str, np.ndarray],
    summary: dict,
    stride: int = 4,
) -> dict:
    """Write compact raw.csv.gz (stride=4 -> 300 Hz) and strict-finite summary.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "raw.csv.gz"
    n = int(traj["t"].shape[0])
    idx = np.arange(0, n, int(stride))
    with gzip.open(csv_path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for k in idx:
            w.writerow([
                f"{traj['t'][k]:.5f}",
                f"{traj['s_T'][k]:.5f}",
                f"{traj['s_com'][k]:.5f}",
                f"{traj['z_com'][k]:.5f}",
                f"{traj['y_base'][k]:.5f}",
                f"{traj['v_T'][k]:.5f}",
                f"{traj['v_N'][k]:.5f}",
                f"{traj['head_err_deg'][k]:.4f}",
                f"{traj['max_roll_err_deg'][k]:.4f}",
                f"{traj['signed_delta_deg'][k]:.4f}",
                f"{traj['wall_loads'][k, 0]:.4f}",
                f"{traj['wall_loads'][k, 1]:.4f}",
                f"{traj['wall_loads'][k, 2]:.4f}",
                f"{traj['wall_loads'][k, 3]:.4f}",
                "1" if traj["ground_contact"][k] else "0",
                "1" if traj["nonwheel_contact"][k] else "0",
                f"{traj['thrust_N'][k, 0]:.3f}",
                f"{traj['thrust_N'][k, 1]:.3f}",
                f"{traj['thrust_N'][k, 2]:.3f}",
                f"{traj['thrust_N'][k, 3]:.3f}",
                f"{traj['tilt_deg'][k, 0]:.3f}",
                f"{traj['tilt_deg'][k, 1]:.3f}",
                f"{traj['tilt_deg'][k, 2]:.3f}",
                f"{traj['tilt_deg'][k, 3]:.3f}",
                f"{traj['wheel_rad_s'][k, 0]:.4f}",
                f"{traj['wheel_rad_s'][k, 1]:.4f}",
                f"{traj['wheel_rad_s'][k, 2]:.4f}",
                f"{traj['wheel_rad_s'][k, 3]:.4f}",
                f"{traj['fn_wall_N'][k]:.4f}",
                f"{traj['ft_wall_N'][k]:.4f}",
                f"{traj['flight_V'][k]:.4f}",
                f"{traj['ground_V'][k]:.4f}",
                f"{traj['max_motor_A'][k]:.4f}",
                f"{traj['max_esc_A'][k]:.4f}",
            ])

    summary_out = dict(summary)
    summary_out["raw_csv_hz"] = int(round(PHYSICS_HZ / stride))
    summary_out["raw_csv_rows"] = int(idx.shape[0])
    summary_out["raw_csv_bytes"] = int(csv_path.stat().st_size)

    sum_path = out / "summary.json"
    text = json.dumps(summary_out, indent=2, ensure_ascii=False, allow_nan=False)
    sum_path.write_text(text + "\n", encoding="utf-8")
    return dict(
        csv_path=str(csv_path),
        summary_path=str(sum_path),
        raw_csv_bytes=summary_out["raw_csv_bytes"],
        raw_csv_rows=summary_out["raw_csv_rows"],
    )
