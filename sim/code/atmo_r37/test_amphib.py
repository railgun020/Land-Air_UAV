"""Stock R9/HW2 amphibious continuous ground-drive -> yaw(-90) -> gentle slope landing -> 10s+ steady climb."""

from __future__ import annotations

import math
import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from atmo_r35.plant import ClimbPlant, WHEEL_MAX_RAD_S, run_climb, thrust_to_prop_cmd
from atmo_r37.controller_v3 import _slew, _smoothstep, _wrap_pi


class StockAmphibiousWallController:
    """Continuous ground -> yaw(-90) -> hover over wall_0 -> gentle slope landing -> 10s+ broadside climb."""

    def __init__(
        self,
        theta_deg: float = 30.0,
        corner_radius_m: float = 1.0,
        drive_stop_x: float = 2.65,
        target_land_s_T: float = 1.80,
        climb_f_hi_N: float = 28.0,
        climb_alpha_hi_deg: float = 88.0,
        climb_alpha_lo_deg: float = 90.0,
        climb_swing_deg: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ):
        self.theta_deg = float(theta_deg)
        self.th_rad = math.radians(self.theta_deg)
        self.corner_radius_m = float(corner_radius_m)
        self.drive_stop_x = float(drive_stop_x)
        self.target_land_s_T = float(target_land_s_T)
        self.climb_f_hi_N = float(climb_f_hi_N)
        self.climb_alpha_hi_deg = float(climb_alpha_hi_deg)
        self.climb_alpha_lo_deg = float(climb_alpha_lo_deg)
        self.climb_swing_deg = np.asarray(climb_swing_deg, dtype=float)
        self._ccw_sign = np.array([1.0, -1.0, 1.0, -1.0], dtype=float)
        self.oracle = True
        self.oracle_signals = ["qpos", "vel", "xmat_truth", "gyro_truth", "wall_load", "floor_contact"]
        self.reset()

    def reset(self) -> None:
        self.phase = "GROUND_DRIVE"
        self._phase_t0 = 0.0
        self._prev_f: np.ndarray | None = None
        self._prev_tilt: np.ndarray | None = None
        self._wall_streak = 0
        self._blend_f0: np.ndarray | None = None
        self._blend_tilt0: np.ndarray | None = None
        self._int_psi = 0.0
        self.land_t: float | None = None

    def _enter(self, name: str, t: float) -> None:
        self.phase = name
        self._phase_t0 = t

    def _on_floor(self, plant: ClimbPlant) -> bool:
        fid = plant.floor_id
        return any(int(c.geom1) == fid or int(c.geom2) == fid for c in plant.data.contact)

    def _rpy_and_w(self, plant: ClimbPlant):
        d = plant.data
        R = d.xmat[plant.base].reshape(3, 3)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        w_body = d.qvel[3:6]
        w_world = R @ w_body
        return yaw, w_body, w_world, R

    def _cmd(self, tilt_tgt, swing_tgt, w_cmd, f_tgt, min_tilt=0.0, slew_f=6.0, slew_t=6.0):
        f_tgt = np.clip(np.asarray(f_tgt, float), 0.0, 42.0)
        tilt_tgt = np.clip(np.asarray(tilt_tgt, float), min_tilt, 90.0)
        f_cmd = _slew(self._prev_f, f_tgt, slew_f)
        t_cmd = _slew(self._prev_tilt, tilt_tgt, slew_t)
        self._prev_f = f_cmd.copy()
        self._prev_tilt = t_cmd.copy()
        prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=1.0, allow_reverse=False)
        return dict(
            tilt_deg=t_cmd.tolist(),
            swing_deg=np.clip(swing_tgt, -5.0, 5.0).tolist(),
            wheel_rad_s=np.clip(w_cmd, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S).tolist(),
            prop_rad_s=prop_cmd.tolist(),
        )

    def _wall_yaw_err(self, plant: ClimbPlant, target_deg: float = -90.0):
        d = plant.data
        R = d.xmat[plant.base].reshape(3, 3)
        heading = R[:, 0]
        S = np.cross(plant.N, plant.T)
        psi = math.atan2(float(np.dot(heading, S)), float(np.dot(heading, plant.T)))
        err = _wrap_pi(psi - math.radians(target_deg))
        omega_N = float(np.dot(R @ d.qvel[3:6], plant.N))
        return err, omega_N

    def _so3_quad_cmd(self, R_des, R, w_body, a_vec, min_F=16.0, max_F=108.0):
        R_err = 0.5 * (R_des.T @ R - R.T @ R_des)
        e_rot = np.array([R_err[2, 1], R_err[0, 2], R_err[1, 0]], float)
        tau_x = float(np.clip(-(14.0 * e_rot[0] + 4.5 * w_body[0]), -9.0, 9.0))
        tau_y = float(np.clip(-(14.0 * e_rot[1] + 4.5 * w_body[1]), -9.0, 9.0))
        tau_z = float(np.clip(-(12.0 * e_rot[2] + 4.0 * w_body[2]), -7.0, 7.0))
        F_tot = float(np.clip(6.2808 * float(np.dot(a_vec, R[:, 2])), min_F, max_F))
        f0 = 0.25 * F_tot
        return np.array([
            f0 + 0.5 * tau_x - 0.5 * tau_y - 0.5 * tau_z,
            f0 - 0.5 * tau_x - 0.5 * tau_y + 0.5 * tau_z,
            f0 - 0.5 * tau_x + 0.5 * tau_y - 0.5 * tau_z,
            f0 + 0.5 * tau_x + 0.5 * tau_y + 0.5 * tau_z,
        ], dtype=float)

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        pos = plant.data.qpos[:3]
        vel = plant.data.qvel[:3]
        x, y = float(pos[0]), float(pos[1])
        vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
        s_T = float(np.dot(pos - plant.wall_origin, plant.T))
        d_N = float(np.dot(pos - plant.wall_origin, plant.N))
        loads = np.asarray(plant.wall_load, float)
        on_floor = self._on_floor(plant)
        all_wall = bool(np.all(loads > 0.05))
        yaw, w_body, w_world, R = self._rpy_and_w(plant)

        # 1. GROUND_DRIVE: wheel drive at psi=0 deg (alpha=90 deg, props off)
        if self.phase == "GROUND_DRIVE":
            steer = float(np.clip(3.0 * yaw + 0.6 * w_world[2], -1.5, 1.5))
            dist = self.drive_stop_x - x
            rate = 5.5 if dist > 0.35 else max(0.0, 5.5 * dist / 0.35)
            if dist <= 0.05 or (x >= self.drive_stop_x - 0.15 and abs(vx) < 0.1):
                self._enter("PREP_TURN", t)
            return self._cmd([90]*4, [0]*4, [rate+steer, rate-steer, rate-steer, rate+steer], [0]*4, min_tilt=26.0)

        # 2. PREP_TURN: fold tilt to 35 deg (nw=0) & yaw smoothly on ground to psi=-90 deg
        if self.phase == "PREP_TURN":
            err = _wrap_pi(yaw - math.radians(-90.0))
            wz = float(w_world[2])
            df = float(np.clip(-(25.0 * err + 6.0 * wz), -12.0, 12.0))
            f_tgt = np.clip(17.5 + df * self._ccw_sign, 0.0, 28.0)
            steer = float(np.clip(4.0 * err + 1.0 * wz, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S))
            if ((t - self._phase_t0) >= 0.3 and abs(math.degrees(err)) <= 4.0 and abs(wz) <= 0.4) or (t - self._phase_t0) >= 2.5:
                self._enter("AIR_APPROACH", t)
            return self._cmd([35]*4, [0]*4, [steer, -steer, -steer, steer], f_tgt, min_tilt=26.0)

        # 3. AIR_APPROACH: hover cleanly above wall_0 at target_land_s_T (never tilts to R_wall prematurely!)
        if self.phase == "AIR_APPROACH":
            s_err = self.target_land_s_T - s_T
            speed = float(np.linalg.norm(vel))
            d_N_tgt = 0.422 + (0.14 if (abs(s_err) < 0.30 and speed < 0.65) else 0.30)
            target_p = plant.wall_origin + self.target_land_s_T * plant.T + d_N_tgt * plant.N
            ep = target_p - pos
            ax_des = float(np.clip(2.4 * ep[0] - 2.8 * vx, -4.5, 4.5))
            ay_des = float(np.clip(2.4 * ep[1] - 2.8 * vy, -3.5, 3.5))
            az_des = float(np.clip(7.0 * ep[2] - 4.5 * vz + 9.81, 3.5, 16.5))
            a_vec = np.array([ax_des, ay_des, az_des], float)
            z_des = a_vec / max(1e-6, float(np.linalg.norm(a_vec)))
            x_ref = np.array([0.0, -1.0, 0.0], float)
            y_des = np.cross(z_des, x_ref)
            y_des /= max(1e-6, float(np.linalg.norm(y_des)))
            x_des = np.cross(y_des, z_des)
            R_des = np.column_stack([x_des, y_des, z_des])
            f_tgt = self._so3_quad_cmd(R_des, R, w_body, a_vec)

            if (abs(s_err) < 0.25 and abs(y) < 0.25 and abs(d_N - (0.422 + 0.14)) < 0.12 and speed < 0.45) or (t - self._phase_t0) >= 5.0:
                self._blend_f0 = self._prev_f.copy() if self._prev_f is not None else f_tgt.copy()
                self._blend_tilt0 = self._prev_tilt.copy() if self._prev_tilt is not None else np.zeros(4)
                self.land_t = t
                self._enter("SLOPE_ATTACH", t)
            return self._cmd([0.0]*4, [0.0]*4, [0.0]*4, f_tgt, min_tilt=0.0)

        # 4. SLOPE_ATTACH: rotate cleanly onto R_wall WHILE deploying wheels (alpha >= 30 deg!)
        #    so wheels ALWAYS touch wall_0 first (zero base/swing collision!) and FL/RL arrest downslope slide immediately!
        if self.phase == "SLOPE_ATTACH":
            S = np.cross(plant.N, plant.T)
            R_wall = np.column_stack([-S, plant.T, plant.N])
            R_err = 0.5 * (R_wall.T @ R - R.T @ R_wall)
            e_rot = np.array([R_err[2, 1], R_err[0, 2], R_err[1, 0]], float)
            tau_x = float(np.clip(-(14.0 * e_rot[0] + 4.5 * w_body[0]), -8.0, 8.0))
            tau_y = float(np.clip(-(14.0 * e_rot[1] + 4.5 * w_body[1]), -8.0, 8.0))
            tau_z = float(np.clip(-(10.0 * e_rot[2] + 3.5 * w_body[2]), -6.0, 6.0))

            dt_p = t - self._phase_t0
            u_fold = _smoothstep(dt_p / 0.30)
            # Deploy wheels immediately (32 deg -> 88/90 deg) so chassis clearance is >= 0.42 m on touchdown!
            tilt_tgt = (1.0 - u_fold) * np.full(4, 32.0) + u_fold * np.array([
                self.climb_alpha_hi_deg, self.climb_alpha_lo_deg, self.climb_alpha_lo_deg, self.climb_alpha_hi_deg
            ], float)

            # During the first 0.25 s, apply balanced normal support (at alpha ~32 deg props still lift along +N!)
            # then smoothly hand off to pure high-side climb thrust WITH ACTIVE YAW PD so psi stays locked at -90.0!
            err_psi, omega_N = self._wall_yaw_err(plant, -90.0)
            dy_air = float(np.clip(8.0 * err_psi + 2.5 * omega_N, -5.0, 5.0))
            f_attach = self._so3_quad_cmd(R_wall, R, w_body, (9.81 * math.cos(self.th_rad) - 2.5) * plant.N, min_F=16.0, max_F=62.0)
            f_climb = np.array([self.climb_f_hi_N - dy_air, 0.0, 0.0, self.climb_f_hi_N + dy_air], float)
            u_f = _smoothstep((dt_p - 0.10) / 0.30)
            f_tgt = (1.0 - u_f) * f_attach + u_f * f_climb

            if (all_wall and not on_floor) or dt_p >= 0.50:
                self._blend_f0 = self._prev_f.copy() if self._prev_f is not None else f_climb.copy()
                self._blend_tilt0 = self._prev_tilt.copy() if self._prev_tilt is not None else tilt_tgt.copy()
                self._enter("ATTACH_TRANSITION", t)
            return self._cmd(tilt_tgt, self.climb_swing_deg * u_fold, [0.0]*4, f_tgt, min_tilt=28.0, slew_f=12.0, slew_t=15.0)

        # 5. ATTACH_TRANSITION: finish tiny settle ramp into pure steady climb
        if self.phase == "ATTACH_TRANSITION":
            u = _smoothstep((t - self._phase_t0) / 0.35)
            err_psi, omega_N = self._wall_yaw_err(plant, -90.0)
            S = np.cross(plant.N, plant.T)
            v_S = float(np.dot(vel, S))
            # Integrator only drives yaw prop diff cleanly to erase touchdown yaw offset fast!
            self._int_psi = float(np.clip(self._int_psi + err_psi * 0.02, -0.5, 0.5))
            dy = float(np.clip(22.0 * err_psi + 28.0 * self._int_psi + 4.5 * omega_N, -8.0, 8.0))
            f_steady = np.array([self.climb_f_hi_N - dy, 0.0, 0.0, self.climb_f_hi_N + dy], float)
            tilt_steady = np.array([self.climb_alpha_hi_deg, self.climb_alpha_lo_deg, self.climb_alpha_lo_deg, self.climb_alpha_hi_deg], float)
            f_tgt = (1.0 - u) * self._blend_f0 + u * f_steady
            tilt_tgt = (1.0 - u) * self._blend_tilt0 + u * tilt_steady
            swing_tgt = self.climb_swing_deg
            steer = float(np.clip(2.0 * err_psi + 0.5 * omega_N, -1.5, 1.5))
            w_s = float(np.clip(1.5 * v_S, -0.8, 0.8))
            if u >= 1.0:
                self._enter("STEADY_CLIMB_10S", t)
            return self._cmd(tilt_tgt, swing_tgt, [w_s - steer, w_s + steer, w_s + steer, w_s - steer], f_tgt, min_tilt=28.0, slew_f=12.0, slew_t=12.0)

        # 6. STEADY_CLIMB_10S: pure stock broadside steady climb on wall_0
        err_psi, omega_N = self._wall_yaw_err(plant, -90.0)
        S = np.cross(plant.N, plant.T)
        v_S = float(np.dot(vel, S))
        self._int_psi = float(np.clip(self._int_psi + err_psi * 0.02, -0.5, 0.5))
        dy = float(np.clip(22.0 * err_psi + 28.0 * self._int_psi + 4.5 * omega_N, -8.0, 8.0))
        f_tgt = np.array([self.climb_f_hi_N - dy, 0.0, 0.0, self.climb_f_hi_N + dy], float)
        tilt_tgt = np.array([self.climb_alpha_hi_deg, self.climb_alpha_lo_deg, self.climb_alpha_lo_deg, self.climb_alpha_hi_deg], float)
        steer = float(np.clip(2.0 * err_psi + 0.5 * omega_N, -1.5, 1.5))
        w_s = float(np.clip(1.5 * v_S, -0.8, 0.8))
        return self._cmd(tilt_tgt, self.climb_swing_deg, [w_s - steer, w_s + steer, w_s + steer, w_s - steer], f_tgt, min_tilt=28.0)


def test_case(name, theta_deg, R, dur_s=24.0, **kw):
    t0 = time.perf_counter()
    p = ClimbPlant(
        theta_deg=theta_deg, prop_mode="pos_prop", orientation="belly", eta_rev=1.0,
        alpha_init_deg=(90, 90, 90, 90), swing_init_deg=(0, 0, 0, 0), init_yaw_deg=0.0,
        ground_start=True, ground_x0_m=1.60, corner_radius_m=R, wall_half_len=14.0,
        gravity_proxy=False, record_history=True,
        max_substeps=int(round(dur_s * 1200)) + 100, early_stop=False,
    )
    c = StockAmphibiousWallController(theta_deg=theta_deg, corner_radius_m=R, **kw)
    traj, meta, phase_trace = run_climb(p, c, dur_s)
    dt = time.perf_counter() - t0
    obs = p.observer.finalize()
    t = traj["t"]
    wloads = traj["wall_loads"]
    wmin = wloads.min(axis=1)
    vt = traj["v_T"]
    gc = traj["ground_contact"]
    nw = traj["nonwheel_contact"]

    def longest(mask):
        best = cur = 0; b0 = b1 = c0 = 0
        for i, m in enumerate(mask):
            if m:
                if cur == 0: c0 = i
                cur += 1
                if cur > best: best, b0, b1 = cur, c0, i
            else:
                cur = 0
        return best / 1200.0, (float(t[b0]), float(t[b1])) if best else (0.0, 0.0), b0, b1

    ls, sp, i0, i1 = longest((wmin > 0.0) & (vt > 0.0) & (~gc) & (~nw))
    ls02, _, _, _ = longest((wmin > 0.2) & (vt > 0.0) & (~gc) & (~nw))
    ds_win = float(traj["s_com"][i1] - traj["s_com"][i0]) if ls > 0 else 0.0
    dz_win = float(traj["z_com"][i1] - traj["z_com"][i0]) if ls > 0 else 0.0
    print(f"\n=== [{name}] theta={theta_deg} R={R} | {dt:.2f}s ({obs['n_substeps']/dt:.0f} step/s) ===")
    print(f"  phases: {phase_trace}")
    print(f"  STRICT 4w_up_ng_nw: {ls:.3f}s [{sp[0]:.2f}..{sp[1]:.2f}s] (>0.2N: {ls02:.3f}s)")
    print(f"  win ds_com={ds_win:+.4f}m dz_com={dz_win:+.4f}m max_s_T={traj['s_T'].max():.3f} end_pos={np.round(traj['pos'][-1],2).tolist()}")
    print(f"  nw_steps={int(nw.sum())} first_nw={meta.get('first_nonwheel')} esc={obs['peak_esc_A']:.1f}A min_V={obs['min_flight_V']:.2f}V xfrc={p.max_abs_xfrc_base}")
    if ls > 0:
        print(f"  win meanL={np.round(wloads[i0:i1+1].mean(axis=0),2).tolist()} minL={np.round(wloads[i0:i1+1].min(axis=0),2).tolist()} vT_med={np.median(vt[i0:i1+1]):.4f}")
    for tm in (1.0, 2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 14.0, 18.0, 23.0):
        idx = min(len(t) - 1, int(round(tm * 1200)))
        if t[idx] > dur_s: continue
        print(f"    t={t[idx]:5.2f} pos={np.round(traj['pos'][idx],2).tolist()} s_T={traj['s_T'][idx]:+5.2f} v_T={vt[idx]:+5.3f} L={np.round(wloads[idx],1).tolist()} g={int(gc[idx])} nw={int(nw[idx])} F={np.round(traj['thrust_N'][idx],1).tolist()}")


def main():
    test_case("amphib_30_final", 30.0, 1.0, dur_s=24.0, target_land_s_T=1.80, climb_f_hi_N=28.5, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0)
    test_case("amphib_35_final", 35.0, 1.1, dur_s=24.0, target_land_s_T=1.80, climb_f_hi_N=29.5, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0)
    test_case("amphib_40_final", 40.0, 1.2, dur_s=24.0, target_land_s_T=1.80, climb_f_hi_N=30.0, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0, climb_swing_deg=(5.0, 0.0, 0.0, -5.0))


if __name__ == "__main__":
    main()
