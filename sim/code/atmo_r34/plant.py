"""R34 1200 Hz free-base MuJoCo plant for inclined-wall straight-climb study.

Upgraded with:
  - Process-level pose cache for _solve_wall_pose (damped Newton instead of 36-step bisection)
  - Optional gravity_proxy mode (fixed horizontal wall_0 + rotated gravity) for zero-recompile tuning/bisection
  - Optional 1200 Hz online early-stop circuit breaker (early_stop=True)
  - Zero-allocation online scalar telemetry accumulator when record_history=False
"""

from copy import deepcopy
import math
import os
import threading

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import (
    CONFIG_SHA,
    FRONT,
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
WHEEL_MAX_RAD_S = 6.042
PROP_MAX_RAD_S = 1600.0
WHEEL_RADIUS = 0.159
WHEEL_HALF_WIDTH = 0.019

_POSE_CACHE_LOCK = threading.Lock()
_POSE_CACHE: dict[tuple, tuple[float, float, np.ndarray]] = {}


def _quat_from_ry(ry: float) -> np.ndarray:
    h = 0.5 * ry
    return np.array([math.cos(h), 0.0, math.sin(h), 0.0], dtype=float)


def _quat_back(theta_rad: float, gamma_rad: float) -> np.ndarray:
    a = 0.5 * theta_rad
    q0 = np.array([0.0, math.cos(a), 0.0, math.sin(a)], dtype=float)
    hg = 0.5 * gamma_rad
    qg = np.array([math.cos(hg), 0.0, math.sin(hg), 0.0], dtype=float)
    return _quat_mul(q0, qg)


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


def thrust_to_prop_cmd(force_N: np.ndarray | float, eta_rev: float = 0.70, allow_reverse: bool = False) -> np.ndarray:
    f = np.broadcast_to(np.asarray(force_N, dtype=float), (4,)).copy()
    if not allow_reverse:
        f = np.maximum(0.0, f)
        w = np.sqrt(f / KF)
        cmd = np.where(f > 1e-9, w + (KQ * f) / 0.009, 0.0)
        return np.clip(cmd, 0.0, PROP_MAX_RAD_S)
    pos = f >= 0.0
    w = np.where(pos, np.sqrt(np.maximum(0.0, f) / KF), -np.sqrt(np.maximum(0.0, -f) / (KF * max(1e-6, eta_rev))))
    cmd = np.where(np.abs(f) > 1e-9, w + (KQ * f) / 0.009, 0.0)
    return np.clip(cmd, -PROP_MAX_RAD_S, PROP_MAX_RAD_S)


class OnlineStats:
    """Zero-allocation scalar accumulator for strict 10 s evaluation & early stopping."""

    def __init__(self, win_start_s: float = 2.0, win_end_s: float = 12.0, min_load_N: float = 0.2):
        self.win_start_s = float(win_start_s)
        self.win_end_s = float(win_end_s)
        self.min_load_N = float(min_load_N)
        self.n_win = 0
        self.s0 = None
        self.s_last = 0.0
        self.sc0 = None
        self.sc_last = 0.0
        self.zc0 = None
        self.zc_last = 0.0
        self.y0 = None
        self.peak_lat = 0.0
        self.s_max = -1e18
        self.max_rollback = 0.0
        self.min_wheel_N = float("inf")
        self.min_per_wheel = [float("inf")] * 4
        self.load_sum = np.zeros(4, dtype=float)
        self.fn_sum = 0.0
        self.ft_sum = 0.0
        self.peak_head = 0.0
        self.peak_roll = 0.0
        self.peak_motor_A = 0.0
        self.peak_esc_A = 0.0
        self.min_flight_V = float("inf")
        self.ground_hit = False
        self.nonwheel_hit = False
        self.unload_streak = 0
        self.first_unload_t = None
        self.first_violation_t = None
        self.fail_reason = "PASS"
        self.early_stopped = False
        self.early_stop_t = None
        # Segment checkpoints (1/3, 2/3, 3/3)
        dur = self.win_end_s - self.win_start_s
        self.t1 = self.win_start_s + dur / 3.0
        self.t2 = self.win_start_s + 2.0 * dur / 3.0
        self.s_t1 = None
        self.s_t2 = None
        self.t_start_actual = None
        self.t_t1_actual = None
        self.t_t2_actual = None
        self.t_end_actual = None
        # 1 s rolling rollback detector
        self._sec_s_ref = None
        self._sec_t_ref = None

    def update(
        self,
        t_s: float,
        s_T: float,
        s_com: float,
        z_com: float,
        y_base: float,
        head_err: float,
        roll_err: float,
        wall_loads: np.ndarray,
        has_ground: bool,
        has_nonwheel: bool,
        fn_wall: float,
        ft_wall: float,
        motor_A: float,
        esc_A: float,
        flight_V: float,
        early_stop: bool = False,
    ) -> bool:
        """Update stats; return True if early-stop circuit breaker trips."""
        if t_s <= self.win_start_s + 1e-9 or t_s > self.win_end_s + 1e-9:
            return False

        self.n_win += 1
        if self.s0 is None:
            self.s0 = s_T
            self.sc0 = s_com
            self.zc0 = z_com
            self.y0 = y_base
            self.t_start_actual = t_s
            self._sec_s_ref = s_T
            self._sec_t_ref = t_s

        self.s_last = s_T
        self.sc_last = s_com
        self.zc_last = z_com
        self.t_end_actual = t_s
        if self.s_t1 is None and t_s >= self.t1 - 1e-9:
            self.s_t1 = s_T
            self.t_t1_actual = t_s
        if self.s_t2 is None and t_s >= self.t2 - 1e-9:
            self.s_t2 = s_T
            self.t_t2_actual = t_s

        lat = abs(y_base - self.y0)
        if lat > self.peak_lat:
            self.peak_lat = lat
        if s_T > self.s_max:
            self.s_max = s_T
        rb = self.s_max - s_T
        if rb > self.max_rollback:
            self.max_rollback = rb

        lmin = float(np.min(wall_loads))
        if lmin < self.min_wheel_N:
            self.min_wheel_N = lmin
        for i in range(4):
            li = float(wall_loads[i])
            if li < self.min_per_wheel[i]:
                self.min_per_wheel[i] = li
        self.load_sum += wall_loads
        self.fn_sum += fn_wall
        self.ft_sum += ft_wall

        if head_err > self.peak_head:
            self.peak_head = head_err
        if roll_err > self.peak_roll:
            self.peak_roll = roll_err
        if motor_A > self.peak_motor_A:
            self.peak_motor_A = motor_A
        if esc_A > self.peak_esc_A:
            self.peak_esc_A = esc_A
        if flight_V < self.min_flight_V:
            self.min_flight_V = flight_V

        if has_ground:
            self.ground_hit = True
            if self.first_violation_t is None:
                self.first_violation_t = t_s
                self.fail_reason = "ground_contact"
            if early_stop:
                self.early_stopped = True
                self.early_stop_t = t_s
                return True

        if has_nonwheel:
            self.nonwheel_hit = True
            if self.first_violation_t is None:
                self.first_violation_t = t_s
                self.fail_reason = "nonwheel_contact"
            if early_stop:
                self.early_stopped = True
                self.early_stop_t = t_s
                return True

        if lmin < self.min_load_N:
            self.unload_streak += 1
            if self.first_unload_t is None:
                self.first_unload_t = t_s
            if self.first_violation_t is None:
                self.first_violation_t = t_s
                self.fail_reason = f"wheel_unload(min={lmin:.3f}N)"
            if early_stop and self.unload_streak >= 24:  # > 20 ms sustained unload
                self.early_stopped = True
                self.early_stop_t = t_s
                return True
        else:
            self.unload_streak = 0

        if head_err > 5.0:
            if self.first_violation_t is None:
                self.first_violation_t = t_s
                self.fail_reason = f"head_err>5.0deg(peak={head_err:.2f})"
            if early_stop and head_err > 5.05:
                self.early_stopped = True
                self.early_stop_t = t_s
                return True

        if roll_err > 5.0:
            if self.first_violation_t is None:
                self.first_violation_t = t_s
                self.fail_reason = f"roll_err>5.0deg(peak={roll_err:.2f})"
            if early_stop and roll_err > 5.05:
                self.early_stopped = True
                self.early_stop_t = t_s
                return True

        if rb >= 0.02:
            if self.first_violation_t is None:
                self.first_violation_t = t_s
                self.fail_reason = f"rollback>=0.02m(max={rb:.3f})"
            if early_stop and rb >= 0.04:
                self.early_stopped = True
                self.early_stop_t = t_s
                return True

        if early_stop and self._sec_t_ref is not None and (t_s - self._sec_t_ref) >= 1.0:
            if s_T - self._sec_s_ref < -0.05:
                self.early_stopped = True
                self.early_stop_t = t_s
                if self.first_violation_t is None:
                    self.first_violation_t = t_s
                    self.fail_reason = "sliding_back"
                return True
            self._sec_s_ref = s_T
            self._sec_t_ref = t_s

        return False

    def finalize(self, meta: dict) -> dict:
        expected_n = int(round((self.win_end_s - self.win_start_s) * 1200.0))
        if self.n_win == 0 or self.s0 is None:
            return dict(
                strict_pass=False,
                fail_reason=self.fail_reason if self.fail_reason != "PASS" else "incomplete_window",
                early_stopped=self.early_stopped,
                early_stop_t_s=self.early_stop_t,
                n_window_substeps=self.n_win,
            )
        ds_base = float(self.s_last - self.s0)
        ds_com = float(self.sc_last - self.sc0)
        dz_com = float(self.zc_last - self.zc0)
        complete = (not self.early_stopped) and (self.n_win >= expected_n - 1)
        if complete and self.s_t1 is not None and self.s_t2 is not None:
            v_early = (self.s_t1 - self.s0) / max(1e-6, self.t_t1_actual - self.t_start_actual)
            v_mid = (self.s_t2 - self.s_t1) / max(1e-6, self.t_t2_actual - self.t_t1_actual)
            v_late = (self.s_last - self.s_t2) / max(1e-6, self.t_end_actual - self.t_t2_actual)
        else:
            v_early = v_mid = v_late = 0.0

        load_ok = self.min_wheel_N >= self.min_load_N
        head_ok = self.peak_head <= 5.0
        roll_ok = self.peak_roll <= 5.0
        ground_ok = not self.ground_hit
        nonwheel_ok = not self.nonwheel_hit
        rollback_ok = self.max_rollback < 0.02
        elec_ok = (
            not meta.get("bus_collapse", False)
            and not meta.get("esc_overcurrent", False)
            and not meta.get("motor_overcurrent", False)
            and self.peak_esc_A <= 80.0001
            and (not meta.get("research_reversible", False) or self.peak_motor_A <= 65.0001)
        )
        progress_ok = (
            complete
            and ds_base >= 0.5
            and ds_com >= 0.5
            and dz_com > 0.0
            and v_early >= 0.05
            and v_mid >= 0.05
            and v_late >= 0.05
            and v_late >= 0.5 * v_mid
            and rollback_ok
        )
        strict_pass = complete and load_ok and ground_ok and nonwheel_ok and head_ok and roll_ok and progress_ok and elec_ok
        fail_reason = self.fail_reason
        if not strict_pass and fail_reason == "PASS":
            if not complete:
                fail_reason = "early_stopped_or_incomplete"
            elif ds_base < 0.5 or ds_com < 0.5:
                fail_reason = f"insufficient_climb(ds_base={ds_base:.3f})"
            elif min(v_early, v_mid, v_late) < 0.05:
                fail_reason = f"low_speed(v={v_early:.3f}/{v_mid:.3f}/{v_late:.3f})"
            elif v_late < 0.5 * v_mid:
                fail_reason = f"decelerating(v_mid={v_mid:.3f},v_late={v_late:.3f})"
            elif not elec_ok:
                fail_reason = "electrical_violation"

        return dict(
            strict_pass=strict_pass,
            fail_reason=fail_reason,
            first_violation_t_s=self.first_violation_t,
            early_stopped=self.early_stopped,
            early_stop_t_s=self.early_stop_t,
            n_window_substeps=self.n_win,
            ds_base_m=ds_base,
            ds_com_m=ds_com,
            dz_com_m=dz_com,
            v_early_mps=v_early,
            v_mid_mps=v_mid,
            v_late_mps=v_late,
            max_rollback_m=self.max_rollback,
            min_wheel_N=self.min_wheel_N,
            mean_per_wheel_N=[float(x) for x in self.load_sum / max(1, self.n_win)],
            peak_head_err_deg=self.peak_head,
            peak_roll_err_deg=self.peak_roll,
            peak_lateral_m=self.peak_lat,
            mean_fn_wall_N=self.fn_sum / max(1, self.n_win),
            mean_ft_wall_N=self.ft_sum / max(1, self.n_win),
            peak_motor_A=self.peak_motor_A,
            peak_esc_A=self.peak_esc_A,
            min_flight_V=self.min_flight_V,
        )


class ClimbPlant:
    """Free-base 1200 Hz MuJoCo plant on a 24 m inclined wall (or horizontal gravity proxy)."""

    def __init__(
        self,
        theta_deg: float,
        prop_mode: str = "wheel_only",
        orientation: str = "belly",
        eta_rev: float = 0.70,
        alpha_init_deg: tuple[float, float] = (50.0, 50.0),
        init_prop_rad_s: tuple[float, float, float, float] | float = 0.0,
        along_m: float = 2.0,
        ground_start: bool = False,
        ground_x0_m: float = 2.60,
        seed: int = 3400,
        params: dict | None = None,
        record_history: bool = True,
        max_substeps: int = 16800,
        gravity_proxy: bool = False,
        early_stop: bool = False,
        use_model_cache: bool = True,
        win_start_s: float = 2.0,
        win_end_s: float = 12.0,
    ):
        if prop_mode not in PROP_MODES:
            raise ValueError(f"prop_mode must be in {PROP_MODES}, got {prop_mode!r}")
        if orientation not in ORIENTATIONS:
            raise ValueError(f"orientation must be in {ORIENTATIONS}, got {orientation!r}")
        if not (0.0 < float(eta_rev) <= 1.0):
            raise ValueError(f"eta_rev must be in (0, 1], got {eta_rev}")
        if ground_start and gravity_proxy:
            raise ValueError("ground_start requires real inclined wall geometry (gravity_proxy=False)")

        self.theta_deg = float(theta_deg)
        self.prop_mode = prop_mode
        self.research_reversible = prop_mode == "rev_prop"
        self.orientation = orientation
        self.eta_rev = float(eta_rev) if self.research_reversible else 0.0
        self.alpha_init_deg = (float(alpha_init_deg[0]), float(alpha_init_deg[1]))
        if np.ndim(init_prop_rad_s) == 0:
            self.init_prop_rad_s = np.full(4, float(init_prop_rad_s), dtype=float)
        else:
            self.init_prop_rad_s = np.asarray(init_prop_rad_s, dtype=float)
        if self.init_prop_rad_s.shape != (4,):
            raise ValueError("init_prop_rad_s must be scalar or len-4")
        self.along_m = float(along_m)
        self.ground_start = bool(ground_start)
        self.ground_x0_m = float(ground_x0_m)
        self.seed = int(seed)
        self.record_history = bool(record_history)
        self.max_substeps = int(max_substeps)
        self.gravity_proxy = bool(gravity_proxy)
        self.early_stop = bool(early_stop)
        self.win_start_s = float(win_start_s)
        self.win_end_s = float(win_end_s)

        p = {**DEFAULTS, **(params or {})}
        if prop_mode == "wheel_only":
            p["props_off"] = True
        self.params = p

        for key in ("mass_scale", "inertia_scale", "thrust_scale", "friction_scale"):
            if not (0.0 < p[key] < np.inf):
                raise ValueError(f"invalid {key}")
        for bus in ("flight", "ground"):
            if not 0.0 <= p[bus + "_soc"] <= 1.0 or not 0.0001 <= p[bus + "_r_ohm"] <= 0.2:
                raise ValueError(f"invalid {bus} battery param")

        self.T, self.N, self.wall_center, self.wall_ry = wall_frame(self.theta_deg, gravity_proxy=self.gravity_proxy)
        self.wall_origin = PROXY_WALL_ORIGIN.copy() if self.gravity_proxy else WALL_ORIGIN.copy()
        self.model, self.xml_sha256 = build_model(
            self.theta_deg, self.params, gravity_proxy=self.gravity_proxy, use_cache=use_model_cache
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

        self.online = OnlineStats(win_start_s=self.win_start_s, win_end_s=self.win_end_s)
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

    def _orientation_quat(self, gamma_rad: float) -> np.ndarray:
        th = 0.0 if self.gravity_proxy else math.radians(self.theta_deg)
        if self.orientation == "belly":
            return _quat_from_ry(-th + gamma_rad)
        return _quat_back(th, gamma_rad)

    def _solve_wall_pose(self, alpha_f_deg: float, alpha_r_deg: float) -> tuple[float, float, np.ndarray]:
        """Cached damped-Newton solver for symmetric 4-wheel wall contact pose."""
        key = (round(float(alpha_f_deg), 4), round(float(alpha_r_deg), 4), self.orientation)
        with _POSE_CACHE_LOCK:
            cached = _POSE_CACHE.get(key)
        if cached is not None:
            return cached[0], cached[1], cached[2].copy()

        m, d = self.model, self.data
        base_alpha = np.array([alpha_f_deg, alpha_f_deg, alpha_r_deg, alpha_r_deg], dtype=float)
        d.qpos[self.q[1]] = 0.0
        d.qvel[:] = 0.0

        def eval_gap(gamma: float, alpha_deg: np.ndarray) -> np.ndarray:
            d.qpos[self.q[0]] = -SIDE * np.deg2rad(alpha_deg)
            d.qpos[:3] = self.wall_origin + self.along_m * self.T + 0.35 * self.N
            d.qpos[3:7] = self._orientation_quat(gamma)
            mj.mj_forward(m, d)
            return self.wheel_wall_gaps()

        # 5-step damped Newton on gamma (fast, converges to <1e-7 m in 3-4 iters)
        gamma = 0.0
        for _ in range(8):
            g0 = eval_gap(gamma, base_alpha)
            res = float(np.mean(g0[:2]) - np.mean(g0[2:]))
            if abs(res) < 1e-7:
                break
            eps = 1e-4
            gp = eval_gap(gamma + eps, base_alpha)
            resp = float(np.mean(gp[:2]) - np.mean(gp[2:]))
            jac = (resp - res) / eps
            if abs(jac) < 1e-5:
                break
            gamma = float(np.clip(gamma - res / jac, -0.35, 0.35))

        # Per-wheel fine trim (~0.04 deg) to absorb R9 0.33 mm CAD asymmetry
        trim = base_alpha.copy()
        for _ in range(6):
            gaps = eval_gap(gamma, trim)
            err = gaps - float(np.mean(gaps))
            if float(np.max(np.abs(err))) < 2e-6:
                break
            dg = np.empty(4)
            for k in range(4):
                t2 = trim.copy()
                step_d = -0.1 if trim[k] > 89.5 else 0.1
                t2[k] += step_d
                dg[k] = (eval_gap(gamma, t2)[k] - gaps[k]) / step_d
                if abs(dg[k]) < 1e-5:
                    dg[k] = 1e-5
            trim = np.clip(trim + 0.8 * np.clip(-err / dg, -0.5, 0.5), 5.0, 90.0)

        gaps = eval_gap(gamma, trim)
        dist_N = 0.35 - float(np.max(gaps)) - 4.0e-5
        result = (float(dist_N), float(gamma), trim.copy())
        with _POSE_CACHE_LOCK:
            _POSE_CACHE[key] = result
        return result[0], result[1], result[2].copy()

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
        self.aborted = False
        self.online = OnlineStats(win_start_s=self.win_start_s, win_end_s=self.win_end_s)

        mj.mj_resetData(m, d)

        if self.ground_start:
            z_init, trim = self._solve_ground_pose(90.0)
            d.qpos[:3] = [self.ground_x0_m, 0.0, z_init]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            self.init_gamma_deg = 0.0
            self.init_dist_m = z_init
            self.init_trim_deg = trim.tolist()
            tilt_rad = -SIDE * np.deg2rad(trim)
            w0 = np.zeros(4)
            ctrl_w = np.zeros(4)
        else:
            af, ar = self.alpha_init_deg
            dist_N, gamma_rad, trim = self._solve_wall_pose(af, ar)
            self.init_gamma_deg = math.degrees(gamma_rad)
            self.init_dist_m = float(dist_N)
            self.init_trim_deg = trim.tolist()
            d.qpos[:3] = self.wall_origin + self.along_m * self.T + dist_N * self.N
            d.qpos[3:7] = self._orientation_quat(gamma_rad)
            tilt_rad = -SIDE * np.deg2rad(trim)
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
                ctrl_w = np.clip(np.where(np.abs(w0) >= 1.0, w0 + (f0 * KQ) / 0.009, 0.0), -PROP_MAX_RAD_S, PROP_MAX_RAD_S)

        d.qpos[self.q[0]] = tilt_rad
        d.qpos[self.q[1]] = 0.0
        d.qpos[self.q[2]] = 0.0
        d.qpos[self.q[3]] = 0.0
        d.qvel[:] = 0.0
        d.qvel[self.v[3]] = SPIN * w0
        d.ctrl[::4] = tilt_rad
        d.ctrl[1::4] = 0.0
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
        if not self.ground_start:
            if not np.all(self.wall_load > 0.0):
                raise RuntimeError(f"initial wall load not all positive: {self.wall_load.tolist()} at alpha={self.alpha_init_deg}")
        else:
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
                "wheel_loads": np.empty((n, 4), dtype=np.float64),
                "wall_loads": np.empty((n, 4), dtype=np.float64),
                "ground_contact": np.empty(n, dtype=bool),
                "nonwheel_contact": np.empty(n, dtype=bool),
                "fn_wall_N": np.empty(n, dtype=np.float64),
                "ft_wall_N": np.empty(n, dtype=np.float64),
                "thrust_N": np.empty((n, 4), dtype=np.float64),
                "prop_rad_s": np.empty((n, 4), dtype=np.float64),
                "tilt_deg": np.empty((n, 4), dtype=np.float64),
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
        assert not np.any(d.xfrc_applied[self.base]), "forbidden xfrc_applied on base"
        assert not np.any(d.qfrc_applied), "forbidden qfrc_applied"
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
                            step=self.steps, t_s=self.steps * DT_SUB, geom_a=self.labels[a], geom_b=self.labels[b]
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
            t_s = self.steps * DT_SUB
            s_T = float(np.dot(pos - self.wall_origin, self.T))
            s_com = float(np.dot(com - self.wall_origin, self.T))
            # Physical vertical elevation z_com in world frame (for gravity_proxy, elevation along -g direction)
            if self.gravity_proxy:
                th = math.radians(self.theta_deg)
                z_com_phys = float(s_com * math.sin(th) + (com[2] - self.wall_origin[2]) * math.cos(th))
            else:
                z_com_phys = float(com[2])
            max_m_A = float(np.max(self.motor_A))
            max_e_A = float(np.max(self.esc_A))
            f_V = self.power["flight"]["V"]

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
                b["wheel_loads"][k] = self.load
                b["wall_loads"][k] = self.wall_load
                b["ground_contact"][k] = has_ground
                b["nonwheel_contact"][k] = has_nonwheel
                b["fn_wall_N"][k] = fn_wall
                b["ft_wall_N"][k] = ft_wall
                b["thrust_N"][k] = self.force
                b["prop_rad_s"][k] = SPIN * d.qvel[self.v[3]]
                b["tilt_deg"][k] = -SIDE * np.rad2deg(d.qpos[self.q[0]])
                b["wheel_rad_s"][k] = SIDE * d.qvel[self.v[2]]
                b["wheel_tau_Nm"][k] = SIDE * d.actuator_force[2::4]
                b["flight_V"][k] = f_V
                b["flight_A"][k] = self.power["flight"]["A"]
                b["flight_Wh"][k] = self.power["flight"]["Wh"]
                b["ground_V"][k] = self.power["ground"]["V"]
                b["ground_A"][k] = self.power["ground"]["A"]
                b["ground_Wh"][k] = self.power["ground"]["Wh"]
                b["max_motor_A"][k] = max_m_A
                b["max_esc_A"][k] = max_e_A
                self._idx = k + 1

            lmin = float(np.min(self.load))
            if lmin < self.min_wheel_N:
                self.min_wheel_N = lmin

            tripped = self.online.update(
                t_s, s_T, s_com, z_com_phys, float(pos[1]), head_err, roll_err,
                self.wall_load, has_ground, has_nonwheel, fn_wall, ft_wall,
                max_m_A, max_e_A, f_V, early_stop=self.early_stop,
            )
            if tripped:
                self.aborted = True
                break

        mj.mj_forward(m, d)
        self.i += 1
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("unstable plant")
        self._sense()
        return self.obs

    def online_result(self) -> dict:
        return self.online.finalize(self.meta())

    def trajectory(self) -> dict[str, np.ndarray]:
        if not self.record_history:
            raise RuntimeError("record_history was False")
        n = self._idx
        return {k: v[:n].copy() for k, v in self._buf.items()}

    def meta(self) -> dict:
        return dict(
            theta_deg=self.theta_deg,
            gravity_proxy=self.gravity_proxy,
            prop_mode=self.prop_mode,
            research_reversible=self.research_reversible,
            orientation=self.orientation,
            eta_rev=self.eta_rev,
            alpha_init_deg=list(self.alpha_init_deg),
            init_gamma_deg=self.init_gamma_deg,
            init_prop_rad_s=self.init_prop_rad_s.tolist(),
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
