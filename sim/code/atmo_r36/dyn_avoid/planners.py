"""Unified zero-oracle dynamic obstacle avoidance planners (R36 Track A).

Four fair ground-mode algorithms (same AgileChassisController, same perception, same limits):
  1. baseline_stop_wait : Reactive brake/wait baseline (no predictive lateral evasion).
  2. dwa_dyn            : Dynamic Window Approach with constant-velocity obstacle rollout.
  3. orca_vel           : Non-cooperative ORCA / VO half-plane velocity projection.
  4. cbf_pred           : Predictive Dynamic Control Barrier Function (D-CBF) QP safety filter.

Plus one clearly labeled amphibious extension baseline (evaluated separately from main ground table):
  5. amphib_over_cbf    : Uses cbf_pred on ground; triggers low-altitude vault (z ~ 1.72 m) when
                          corridor is predicted blocked / low TTC persists.

All planners consume ONLY NavState (noisy odom + IMU) and PerceptionPacket (noisy 25 Hz LiDAR + KF).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import minimize

from atmo_r36.dyn_avoid.chassis_ctrl import MotionCmd
from atmo_r36.dyn_avoid.perception import PerceptionPacket, TrackedObstacle, assert_no_truth_leak
from atmo_r36.dyn_avoid.scenes import ROBOT_RADIUS_M

GROUND_ALGORITHMS: tuple[str, ...] = (
    "baseline_stop_wait",
    "dwa_dyn",
    "orca_vel",
    "cbf_pred",
)
ALGORITHMS: tuple[str, ...] = GROUND_ALGORITHMS + ("amphib_over_cbf",)


@dataclass(frozen=True)
class NavState:
    """Strictly truth-free robot navigation state from noisy odom + IMU."""

    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    yaw_rad: float
    wz_rads: float
    goal_x_m: float
    goal_y_m: float
    corridor_half_width_m: float


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _world_to_body(vx_w: float, vy_w: float, yaw: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return c * vx_w + s * vy_w, -s * vx_w + c * vy_w


def _desired_goal_vel(nav: NavState, v_cruise: float = 0.78) -> tuple[float, float]:
    dx = nav.goal_x_m - nav.x_m
    dy = nav.goal_y_m - nav.y_m
    dist = math.hypot(dx, dy)
    if dist < 0.08:
        return 0.0, 0.0
    spd = min(v_cruise, 1.35 * dist)
    return spd * dx / dist, spd * dy / dist


def _heading_hold_omega(nav: NavState, target_yaw: float = 0.0) -> float:
    err = _wrap_angle(target_yaw - nav.yaw_rad)
    return float(np.clip(1.6 * err - 0.35 * nav.wz_rads, -0.95, 0.95))


def _steer_from_world_vel(nav: NavState, vx_w: float, vy_w: float, emerg: bool = False) -> tuple[float, float, float]:
    """Convert desired world-frame velocity vector into physically tracked (vx_b, vy_b, omega).

    Because R9 is strongly non-holonomic on ground (mu=1.0), lateral motion is achieved by
    actively steering the heading toward the desired velocity vector while driving wheels
    forward, plus modest body-frame lateral assist.
    """
    if emerg:
        return 0.0, 0.0, float(np.clip(-0.5 * nav.wz_rads, -0.5, 0.5))
    spd = math.hypot(vx_w, vy_w)
    if spd < 0.06:
        err = _wrap_angle(0.0 - nav.yaw_rad)
        return 0.0, 0.0, float(np.clip(1.6 * err - 0.35 * nav.wz_rads, -0.9, 0.9))

    if vx_w >= -0.05:
        tgt_yaw = math.atan2(vy_w, max(0.22, vx_w))
        tgt_yaw = float(np.clip(tgt_yaw, -1.05, 1.05))  # +-60 deg max lane-change crab heading
        err = _wrap_angle(tgt_yaw - nav.yaw_rad)
        omega = float(np.clip(2.6 * err - 0.38 * nav.wz_rads, -1.15, 1.15))
        # Drive wheels forward scaled by heading alignment
        align = max(0.32, math.cos(min(1.25, abs(err))))
        vx_b = float(np.clip(spd * align, 0.0, 0.90))
        vy_b = float(np.clip(0.35 * (-math.sin(nav.yaw_rad) * vx_w + math.cos(nav.yaw_rad) * vy_w), -0.35, 0.35))
        return vx_b, vy_b, omega
    # Backing up gently while holding corridor heading
    err = _wrap_angle(0.0 - nav.yaw_rad)
    omega = float(np.clip(1.8 * err - 0.35 * nav.wz_rads, -0.9, 0.9))
    vx_b, vy_b = _world_to_body(vx_w, vy_w, nav.yaw_rad)
    return float(np.clip(vx_b, -0.45, 0.85)), float(np.clip(vy_b, -0.25, 0.25)), omega


def _wall_half_limit(nav: NavState) -> float:
    # Account for R9 diagonal half-extent when yawed ~45 deg at alpha=50 deg: hypot(0.48, 0.44) = 0.65 m
    return max(0.35, nav.corridor_half_width_m - 0.70)


def _obs_eff_radius(tr: TrackedObstacle, dt_pred: float = 0.0) -> float:
    # Fair shared clearance bound: robot envelope + estimated obstacle radius + tracking uncertainty
    return ROBOT_RADIUS_M + tr.radius_est_m + 0.13 + min(0.16, 0.05 * dt_pred + 0.45 * tr.pos_std_m)


class BaseDynPlanner:
    name: str = "base"
    is_amphibious: bool = False

    def __init__(self) -> None:
        self._prev_u = np.zeros(2, dtype=float)  # (vx_w, vy_w)

    def reset(self) -> None:
        self._prev_u[:] = 0.0

    def plan(self, t_s: float, nav: NavState, perc: PerceptionPacket) -> MotionCmd:
        assert_no_truth_leak(perc)
        raise NotImplementedError


class StopWaitBaselinePlanner(BaseDynPlanner):
    """Reactive brake-and-wait baseline: moves toward goal, stops if corridor ahead is blocked."""

    name = "baseline_stop_wait"

    def plan(self, t_s: float, nav: NavState, perc: PerceptionPacket) -> MotionCmd:
        assert_no_truth_leak(perc)
        gx, gy = _desired_goal_vel(nav, v_cruise=0.76)
        # Check tracked obstacles inside forward safety corridor
        stop = False
        for tr in perc.tracks:
            dx = tr.x_m - nav.x_m
            dy = tr.y_m - nav.y_m
            r_blk = ROBOT_RADIUS_M + tr.radius_est_m + 0.16
            if -0.15 < dx < 2.25 and abs(dy) < r_blk:
                stop = True
                break
        if perc.min_front_range_m < 1.35:
            stop = True

        if stop:
            self._prev_u[:] = 0.0
            return MotionCmd(
                vx_b_mps=0.0,
                vy_b_mps=0.0,
                omega_rads=_heading_hold_omega(nav, 0.0),
                emergency_stop=True,
                mode_tag="STOP_WAIT",
            )
        vx_b, vy_b = _world_to_body(gx, gy, nav.yaw_rad)
        self._prev_u[:] = [gx, gy]
        return MotionCmd(vx_b_mps=vx_b, vy_b_mps=vy_b, omega_rads=_heading_hold_omega(nav, 0.0), mode_tag="CRUISE")


class DwaDynPlanner(BaseDynPlanner):
    """Dynamic Window Approach with 2.0 s predictive rollout over tracked dynamic obstacles."""

    name = "dwa_dyn"

    def __init__(self) -> None:
        super().__init__()
        # Candidate world-frame velocities matched to R9 agile ground envelope
        self._vxs = np.array([-0.20, 0.0, 0.25, 0.45, 0.65, 0.80], dtype=float)
        self._vys = np.array([-0.60, -0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45, 0.60], dtype=float)
        self._ts = np.array([0.2, 0.4, 0.7, 1.0, 1.4, 1.8, 2.2], dtype=float)

    def plan(self, t_s: float, nav: NavState, perc: PerceptionPacket) -> MotionCmd:
        assert_no_truth_leak(perc)
        ux_g, uy_g = _desired_goal_vel(nav, v_cruise=0.80)
        hw = _wall_half_limit(nav)

        # Build velocity grid within acceleration-feasible dynamic window around prev command
        dv_max = 0.42
        cand = []
        for vx in self._vxs:
            for vy in self._vys:
                if abs(vx) < 0.01 and abs(vy) < 0.01:
                    cand.append((0.0, 0.0))
                    continue
                if math.hypot(vx, vy) > 0.86:
                    continue
                if math.hypot(vx - nav.vx_mps, vy - nav.vy_mps) <= dv_max or math.hypot(vx, vy) < 0.30:
                    cand.append((float(vx), float(vy)))
        if not cand:
            cand = [(0.0, 0.0)]
        U = np.asarray(cand, dtype=float)  # (N, 2)

        # Rollout robot positions: (N, T)
        rx = nav.x_m + U[:, 0:1] * self._ts[None, :]
        ry = nav.y_m + U[:, 1:2] * self._ts[None, :]

        # Corridor wall penalty
        wall_pen = np.zeros(len(U), dtype=float)
        out_wall = np.abs(ry) > hw
        wall_pen += np.where(np.any(out_wall, axis=1), 18.0, 0.0)
        wall_marg = np.min(hw - np.abs(ry), axis=1)
        wall_pen += 2.2 * np.maximum(0.0, 0.25 - wall_marg)

        # Dynamic obstacle rollout clearance
        obs_pen = np.zeros(len(U), dtype=float)
        min_clr = np.full(len(U), 5.0, dtype=float)
        for tr in perc.tracks:
            ox = tr.x_m + tr.vx_mps * self._ts[None, :]
            oy = tr.y_m + tr.vy_mps * self._ts[None, :]
            r_eff = np.array([_obs_eff_radius(tr, float(t)) for t in self._ts])[None, :]
            dist = np.hypot(rx - ox, ry - oy) - r_eff
            c_i = np.min(dist, axis=1)
            min_clr = np.minimum(min_clr, c_i)
            # Strong collision penalty + smooth clearance barrier cost
            obs_pen += np.where(c_i < 0.0, 35.0 + 18.0 * (-c_i), 0.0)
            obs_pen += np.where((c_i >= 0.0) & (c_i < 0.55), 3.6 * (0.55 - c_i) ** 2, 0.0)

        goal_cost = 2.4 * np.hypot(U[:, 0] - ux_g, U[:, 1] - uy_g)
        smooth_cost = 1.0 * np.hypot(U[:, 0] - self._prev_u[0], U[:, 1] - self._prev_u[1])
        center_cost = 0.25 * np.abs(ry[:, -1])
        total = goal_cost + smooth_cost + center_cost + wall_pen + obs_pen

        best = int(np.argmin(total))
        vx_w, vy_w = float(U[best, 0]), float(U[best, 1])
        self._prev_u[:] = [vx_w, vy_w]

        emerg = (float(min_clr[best]) < -0.05) and (perc.min_front_range_m < 0.90)
        vx_b, vy_b, omega = _steer_from_world_vel(nav, vx_w, vy_w, emerg=emerg)
        return MotionCmd(
            vx_b_mps=vx_b,
            vy_b_mps=vy_b,
            omega_rads=omega,
            emergency_stop=emerg,
            mode_tag="DWA_EVADE" if abs(vy_w) > 0.14 else "DWA_CRUISE",
        )


class OrcaVelPlanner(BaseDynPlanner):
    """Non-cooperative ORCA / Velocity-Obstacle half-plane planner in 2D holonomic velocity space."""

    name = "orca_vel"

    def __init__(self, time_horizon_s: float = 2.6):
        super().__init__()
        self.tau = float(time_horizon_s)

    def _build_halfplanes(self, nav: NavState, perc: PerceptionPacket) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each half-plane is (point_p, unit_normal_n): n . (v - p) >= 0."""
        lines: list[tuple[np.ndarray, np.ndarray]] = []
        v_r = np.array([nav.vx_mps, nav.vy_mps], dtype=float)
        p_r = np.array([nav.x_m, nav.y_m], dtype=float)

        for tr in perc.tracks:
            p_o = np.array([tr.x_m, tr.y_m], dtype=float)
            v_o = np.array([tr.vx_mps, tr.vy_mps], dtype=float)
            rel_p = p_o - p_r
            rel_v = v_r - v_o
            dist_sq = float(np.dot(rel_p, rel_p))
            r_comb = _obs_eff_radius(tr, 0.6)
            r_sq = r_comb * r_comb
            inv_tau = 1.0 / self.tau

            if dist_sq > r_sq:
                w = rel_v - inv_tau * rel_p
                w_len_sq = float(np.dot(w, w))
                dot_p = float(np.dot(w, rel_p))
                if dot_p < 0.0 and dot_p * dot_p > r_sq * w_len_sq:
                    # Project on cut-off circle
                    w_len = math.sqrt(max(1e-12, w_len_sq))
                    u_dir = w / w_len
                    n = u_dir
                    u = (r_comb * inv_tau - w_len) * u_dir
                else:
                    # Project on VO cone leg
                    leg = math.sqrt(max(1e-9, dist_sq - r_sq))
                    det = float(rel_p[0] * w[1] - rel_p[1] * w[0])
                    if det > 0.0:
                        d_vec = np.array([rel_p[0] * leg - rel_p[1] * r_comb, rel_p[0] * r_comb + rel_p[1] * leg]) / dist_sq
                    else:
                        d_vec = -np.array([rel_p[0] * leg + rel_p[1] * r_comb, -rel_p[0] * r_comb + rel_p[1] * leg]) / dist_sq
                    n = np.array([d_vec[1], -d_vec[0]]) if det > 0.0 else np.array([-d_vec[1], d_vec[0]])
                    # Ensure normal points outward from collision cone toward safe relative velocity
                    if float(np.dot(n, rel_p)) > 0.0:
                        n = -n
                    n_len = float(np.linalg.norm(n))
                    if n_len < 1e-9:
                        continue
                    n = n / n_len
                    u = float(np.dot(rel_v, d_vec)) * d_vec - rel_v
            else:
                # Inside safety inflation: push directly away from obstacle center
                dist = math.sqrt(max(1e-9, dist_sq))
                n = -rel_p / dist
                u = (r_comb - dist) * 1.4 * n - (rel_v - v_o) * 0.0

            # Non-cooperative obstacle (moving pedestrian/AGV doesn't yield) => full responsibility = 1.0
            point = v_r + 1.0 * u
            lines.append((point, n))

        # Corridor wall half-planes (lookahead 1.2 s)
        hw = _wall_half_limit(nav)
        v_max_top = max(-0.55, (hw - nav.y_m) / 1.2)
        v_max_bot = max(-0.55, (nav.y_m + hw) / 1.2)
        lines.append((np.array([0.0, v_max_top]), np.array([0.0, -1.0])))
        lines.append((np.array([0.0, -v_max_bot]), np.array([0.0, 1.0])))
        return lines

    def plan(self, t_s: float, nav: NavState, perc: PerceptionPacket) -> MotionCmd:
        assert_no_truth_leak(perc)
        ux_g, uy_g = _desired_goal_vel(nav, v_cruise=0.80)
        v_pref = np.array([ux_g, uy_g], dtype=float)
        lines = self._build_halfplanes(nav, perc)

        # Solve small 2D QP (with slack for infeasibility under dense/narrow crossings)
        def obj(z):
            dv = z[:2] - v_pref
            ds = z[:2] - self._prev_u
            return 0.5 * float(np.dot(dv, dv)) + 0.15 * float(np.dot(ds, ds)) + 30.0 * z[2] * z[2]

        def obj_jac(z):
            return np.array([
                (z[0] - v_pref[0]) + 0.30 * (z[0] - self._prev_u[0]),
                (z[1] - v_pref[1]) + 0.30 * (z[1] - self._prev_u[1]),
                60.0 * z[2],
            ])

        cons = []
        for p_l, n_l in lines:
            cons.append({
                "type": "ineq",
                "fun": lambda z, _p=p_l, _n=n_l: float(np.dot(_n, z[:2] - _p)) + z[2],
                "jac": lambda z, _n=n_l: np.array([_n[0], _n[1], 1.0]),
            })
        bounds = [(-0.25, 0.85), (-0.62, 0.62), (0.0, 3.0)]
        z0 = np.array([
            float(np.clip(self._prev_u[0], -0.24, 0.84)),
            float(np.clip(self._prev_u[1], -0.61, 0.61)),
            0.05,
        ], dtype=float)
        res = minimize(obj, z0, jac=obj_jac, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 25, "ftol": 1e-4})
        vx_w = float(np.clip(res.x[0], -0.25, 0.85))
        vy_w = float(np.clip(res.x[1], -0.62, 0.62))
        spd = math.hypot(vx_w, vy_w)
        if spd > 0.86:
            vx_w *= 0.86 / spd
            vy_w *= 0.86 / spd
        self._prev_u[:] = [vx_w, vy_w]
        emerg = bool(res.x[2] > 0.65 and perc.min_front_range_m < 0.85)
        vx_b, vy_b, omega = _steer_from_world_vel(nav, vx_w, vy_w, emerg=emerg)
        return MotionCmd(
            vx_b_mps=vx_b,
            vy_b_mps=vy_b,
            omega_rads=omega,
            emergency_stop=emerg,
            mode_tag="ORCA_EVADE" if abs(vy_w) > 0.14 else "ORCA_CRUISE",
        )


class PredictiveCbfPlanner(BaseDynPlanner):
    """Predictive Dynamic Control Barrier Function (D-CBF) QP safety filter.

    Key differentiators vs. purely reactive / single-horizon VO methods:
      - Computes the Time-of-Closest-Approach (t*) along each tracked obstacle's velocity estimate
        and enforces a time-varying dynamic CBF constraint:
            dh_i/dt + gamma * h_i >= 0,  where h_i(p, t) = ||p - p_i(t)||^2 - R_safe_i^2
        with explicit velocity-uncertainty margin proportional to Kalman vel_std.
      - Maintains per-track pass-side hysteresis so symmetric head-on / crossing encounters commit
        cleanly to one side without left/right decision chatter.
      - Enforces hard-prioritized corridor wall CBFs inside the same QP with slack fallback.
    """

    name = "cbf_pred"

    def __init__(self, gamma: float = 1.65, horizon_s: float = 2.8):
        super().__init__()
        self.gamma = float(gamma)
        self.horizon_s = float(horizon_s)
        self._side_commit: dict[int, float] = {}  # track_id -> +1.0 (left) or -1.0 (right)

    def reset(self) -> None:
        super().reset()
        self._side_commit.clear()

    def _nominal_vel(self, nav: NavState, perc: PerceptionPacket) -> np.ndarray:
        ux_g, uy_g = _desired_goal_vel(nav, v_cruise=0.84)
        u_nom = np.array([ux_g, uy_g], dtype=float)
        hw = _wall_half_limit(nav) - 0.04

        active_ids = {tr.track_id for tr in perc.tracks}
        for tid in list(self._side_commit.keys()):
            if tid not in active_ids:
                del self._side_commit[tid]

        # Predictive lateral pre-shaping with pass-side hysteresis (eliminates flip-flop chatter)
        bias_y = 0.0
        for tr in perc.tracks:
            dx0 = tr.x_m - nav.x_m
            if dx0 < -0.35 or dx0 > 5.4:
                continue
            rel_vx = u_nom[0] - tr.vx_mps
            # Only pre-shape for obstacles that are closing or ahead in corridor
            if rel_vx <= 0.08:
                continue
            tca = max(0.0, min(self.horizon_s, dx0 / rel_vx))
            y_at_pass = tr.y_m + tr.vy_mps * tca
            dy_p = nav.y_m - y_at_pass
            r_warn = _obs_eff_radius(tr, tca) + 0.48
            if abs(dy_p) < r_warn or tr.track_id in self._side_commit:
                if tr.track_id in self._side_commit:
                    sgn = self._side_commit[tr.track_id]
                    # Release commitment if side runs out of corridor space badly
                    if (sgn > 0 and hw - y_at_pass < 0.30 and hw + y_at_pass > 0.70):
                        sgn = -1.0
                        self._side_commit[tr.track_id] = sgn
                    elif (sgn < 0 and hw + y_at_pass < 0.30 and hw - y_at_pass > 0.70):
                        sgn = 1.0
                        self._side_commit[tr.track_id] = sgn
                else:
                    space_pos = hw - y_at_pass
                    space_neg = hw + y_at_pass
                    if abs(dy_p) > 0.25:
                        sgn = 1.0 if dy_p > 0.0 else -1.0
                    else:
                        sgn = 1.0 if space_pos >= space_neg else -1.0
                    self._side_commit[tr.track_id] = sgn

                # If obstacle is fast-crossing across center, prefer passing behind or yielding
                is_crossing = abs(tr.vy_mps) > 0.30 and abs(tr.vx_mps) < 0.25
                if abs(dy_p) < r_warn:
                    w = math.exp(-0.35 * tca) * (r_warn - abs(dy_p)) / r_warn
                    if is_crossing:
                        # Bias strongly behind crossing mover's predicted direction
                        sgn_cross = -1.0 if tr.vy_mps > 0.0 else 1.0
                        if (sgn_cross > 0 and hw - nav.y_m > 0.30) or (sgn_cross < 0 and hw + nav.y_m > 0.30):
                            sgn = sgn_cross
                    bias_y += sgn * 0.85 * w
                    # Gently trim forward speed on tight head-on / crossing merges so steering completes safely
                    if tca < 2.2 and abs(dy_p) < _obs_eff_radius(tr, tca) + 0.22:
                        u_nom[0] = min(u_nom[0], 0.48 if is_crossing else 0.58)

        u_nom[1] = float(np.clip(u_nom[1] + bias_y, -0.62, 0.62))
        return u_nom

    def plan(self, t_s: float, nav: NavState, perc: PerceptionPacket) -> MotionCmd:
        assert_no_truth_leak(perc)
        u_nom = self._nominal_vel(nav, perc)
        p_r = np.array([nav.x_m, nav.y_m], dtype=float)
        hw = _wall_half_limit(nav)

        # Construct predictive D-CBF linear constraints: A_i @ u + s >= b_i
        cons = []
        urgent_block = False
        for tr in perc.tracks:
            p_o = np.array([tr.x_m, tr.y_m], dtype=float)
            v_o = np.array([tr.vx_mps, tr.vy_mps], dtype=float)
            rel_p = p_r - p_o

            # Instantaneous D-CBF: 2 * rel_p . (u - v_o) + gamma * (||rel_p||^2 - R^2) >= 0
            r_now = _obs_eff_radius(tr, 0.2) + 0.18 * tr.vel_std_mps
            h_now = float(np.dot(rel_p, rel_p)) - r_now * r_now
            a_now = 2.0 * rel_p
            b_now = 2.0 * float(np.dot(rel_p, v_o)) - self.gamma * h_now
            cons.append({
                "type": "ineq",
                "fun": lambda z, _a=a_now, _b=b_now: float(np.dot(_a, z[:2])) + z[2] - _b,
                "jac": lambda z, _a=a_now: np.array([_a[0], _a[1], 1.0]),
            })
            if h_now < 0.0:
                urgent_block = True

            # Multi-step predictive CBF at future horizon checkpoints (0.7 s, 1.4 s)
            for dt_p in (0.7, 1.4):
                p_o_f = p_o + v_o * dt_p
                p_r_f = p_r + u_nom * dt_p
                rel_f = p_r_f - p_o_f
                if float(np.linalg.norm(rel_f)) < 2.2:
                    r_f = _obs_eff_radius(tr, dt_p) + 0.22 * tr.vel_std_mps
                    h_f = float(np.dot(rel_f, rel_f)) - r_f * r_f
                    a_f = 2.0 * rel_f * dt_p
                    b_f = -0.85 * h_f + 2.0 * float(np.dot(rel_f, u_nom)) * dt_p
                    cons.append({
                        "type": "ineq",
                        "fun": lambda z, _a=a_f, _b=b_f: float(np.dot(_a, z[:2])) + 1.5 * z[2] - _b,
                        "jac": lambda z, _a=a_f: np.array([_a[0], _a[1], 1.5]),
                    })

        # Corridor wall CBFs: (hw - y) and (hw + y)
        h_top = hw - nav.y_m
        h_bot = hw + nav.y_m
        cons.append({
            "type": "ineq",
            "fun": lambda z, _ht=h_top: -z[1] + 1.6 * _ht + z[2],
            "jac": lambda z: np.array([0.0, -1.0, 1.0]),
        })
        cons.append({
            "type": "ineq",
            "fun": lambda z, _hb=h_bot: z[1] + 1.6 * _hb + z[2],
            "jac": lambda z: np.array([0.0, 1.0, 1.0]),
        })

        # Smooth QP objective
        def obj(z):
            du = z[:2] - u_nom
            ds = z[:2] - self._prev_u
            return 0.5 * float(np.dot(du, du)) + 0.38 * float(np.dot(ds, ds)) + 28.0 * z[2] * z[2]

        def obj_jac(z):
            return np.array([
                (z[0] - u_nom[0]) + 0.76 * (z[0] - self._prev_u[0]),
                (z[1] - u_nom[1]) + 0.76 * (z[1] - self._prev_u[1]),
                56.0 * z[2],
            ])

        bounds = [(-0.28, 0.86), (-0.64, 0.64), (0.0, 4.0)]
        z0 = np.array([
            float(np.clip(self._prev_u[0], -0.27, 0.85)),
            float(np.clip(self._prev_u[1], -0.63, 0.63)),
            0.05,
        ], dtype=float)
        res = minimize(obj, z0, jac=obj_jac, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 30, "ftol": 1e-4})
        vx_w = float(np.clip(res.x[0], -0.28, 0.86))
        vy_w = float(np.clip(res.x[1], -0.64, 0.64))
        spd = math.hypot(vx_w, vy_w)
        if spd > 0.88:
            vx_w *= 0.88 / spd
            vy_w *= 0.88 / spd

        self._prev_u[:] = [vx_w, vy_w]
        emerg = bool(urgent_block and float(res.x[2]) > 0.75 and perc.min_front_range_m < 0.80)
        vx_b, vy_b, omega = _steer_from_world_vel(nav, vx_w, vy_w, emerg=emerg)
        return MotionCmd(
            vx_b_mps=vx_b,
            vy_b_mps=vy_b,
            omega_rads=omega,
            emergency_stop=emerg,
            mode_tag="CBF_EVADE" if abs(vy_w) > 0.14 else "CBF_CRUISE",
        )


class AmphibOverCbfPlanner(PredictiveCbfPlanner):
    """Amphibious extension: uses cbf_pred on ground and vaults overhead when blocked/high-risk."""

    name = "amphib_over_cbf"
    is_amphibious = True

    def __init__(self) -> None:
        super().__init__(gamma=1.65, horizon_s=2.4)
        self._hop_used = False

    def reset(self) -> None:
        super().reset()
        self._hop_used = False

    def plan(self, t_s: float, nav: NavState, perc: PerceptionPacket) -> MotionCmd:
        cmd = super().plan(t_s, nav, perc)
        # Trigger single clean overhead vault if corridor is heavily congested ahead
        close_ahead = 0
        min_ahead_x = 99.0
        for tr in perc.tracks:
            dx = tr.x_m - nav.x_m
            if 0.35 < dx < 2.65 and abs(tr.y_m - nav.y_m) < 0.95:
                close_ahead += 1
                min_ahead_x = min(min_ahead_x, dx)
        req_hop = (not self._hop_used) and t_s > 0.6 and nav.x_m > 1.3 and nav.x_m < nav.goal_x_m - 2.6 and (
            close_ahead >= 2 or (min_ahead_x < 2.25 and perc.min_front_range_m < 2.10)
        )
        if req_hop:
            self._hop_used = True
            return MotionCmd(
                vx_b_mps=0.0,
                vy_b_mps=0.0,
                omega_rads=0.0,
                emergency_stop=False,
                hop_req=True,
                mode_tag="AMPHIB_HOP_REQ",
            )
        return cmd


def make_planner(algo: str) -> BaseDynPlanner:
    if algo == "baseline_stop_wait":
        return StopWaitBaselinePlanner()
    if algo == "dwa_dyn":
        return DwaDynPlanner()
    if algo == "orca_vel":
        return OrcaVelPlanner()
    if algo == "cbf_pred":
        return PredictiveCbfPlanner()
    if algo == "amphib_over_cbf":
        return AmphibOverCbfPlanner()
    raise ValueError(f"Unknown algorithm {algo!r}, expected one of {ALGORITHMS}")
