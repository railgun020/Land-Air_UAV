"""1200 Hz free-base MuJoCo plant for R36 Track A pure dynamic obstacle avoidance.

Strictly reuses R9/HW2 physics parameters & dual 4S electrical ledger from R35:
  - dt = 1/1200 s (physics_hz = 1200)
  - gravity = [0, 0, -9.81]
  - mass_scale = thrust_scale = friction_scale = 1.0
  - Zero external base forces: d.xfrc_applied[base, :] and d.qfrc_applied[:] are NEVER written
    with nonzero values; we only read & record max_abs_xfrc_base / max_abs_qfrc_applied.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import GEAR, KF, KQ, KT, RM, SIDE, SPIN, STATIONS
from atmo_r35.plant import (
    DT_SUB,
    PHYSICS_HZ,
    PROP_MAX_RAD_S,
    WHEEL_MAX_RAD_S,
    _euler_from_mat,
)
from atmo_r35.scene import CONFIG_SHA, DIGEST, HW

from atmo_r36.dyn_avoid.scenes import (
    OBS_HEIGHT_M,
    build_dyn_scene_xml,
)


_MODEL_CACHE: dict[tuple[str, int, str], tuple[mj.MjModel, str, Any]] = {}


def _robot_body_subtree(model: mj.MjModel, root_name: str = "base") -> set[int]:
    root_id = model.body(root_name).id
    ids = {root_id}
    changed = True
    while changed:
        changed = False
        for bid in range(model.nbody):
            if bid not in ids and int(model.body_parentid[bid]) in ids:
                ids.add(bid)
                changed = True
    return ids


class DynAvoidPlant:
    """1200 Hz free-base R9/HW2 plant with moving mocap obstacles and exact surface clearance."""

    def __init__(
        self,
        scene_id: str,
        seed: int = 3600,
        difficulty: str = "nominal",
        *,
        alpha_init_deg: float = 52.0,
        flight_soc: float | None = None,
        ground_soc: float | None = None,
    ):
        self.scene_id = scene_id
        self.seed = int(seed)
        self.difficulty = difficulty
        self.alpha_init_deg = float(alpha_init_deg)

        cache_key = (scene_id, self.seed, difficulty)
        hit = _MODEL_CACHE.get(cache_key)
        if hit is None:
            xml_text, assets, xml_sha, spec = build_dyn_scene_xml(
                scene_id, seed=seed, difficulty=difficulty, for_render=False
            )
            model = mj.MjModel.from_xml_string(xml_text, assets)
            assert model.nq == 27 and model.nu == 16
            assert abs(model.opt.timestep - DT_SUB) < 1e-12
            hv_chk = HW["variables"]
            expected_nom = 6.7308 - 0.8 + float(hv_chk["ground_mass_kg"]) + float(hv_chk["payload_kg"])
            assert abs(float(model.body_mass.sum()) - expected_nom) < 1e-6
            hit = (model, xml_sha, spec)
            if len(_MODEL_CACHE) >= 32:
                _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
            _MODEL_CACHE[cache_key] = hit

        self.model, self.xml_sha256, self.spec = hit
        self.data = mj.MjData(self.model)
        hv = HW["variables"]

        self.flight_r_ohm = float(hv["flight_r_ohm"])
        self.ground_r_ohm = float(hv["ground_r_ohm"])
        self.hotel_W = float(HW["H"]["hotel_W"])
        self.init_flight_soc = float(hv["flight_soc"]) if flight_soc is None else float(flight_soc)
        self.init_ground_soc = float(hv["ground_soc"]) if ground_soc is None else float(ground_soc)

        m = self.model
        self.base = m.body("base").id
        self.floor_id = m.geom("floor").id
        self.robot_body_ids = _robot_body_subtree(m, "base")
        self.robot_geom_mask = np.array(
            [int(m.geom_bodyid[i]) in self.robot_body_ids for i in range(m.ngeom)], dtype=bool
        )
        self.wheel_geom_ids = [m.geom("wheel_geom_" + s).id for s in STATIONS]
        self.wheels = {gid: i for i, gid in enumerate(self.wheel_geom_ids)}
        self.props = np.array([m.body("prop_" + s).id for s in STATIONS])
        self.labels = [m.geom(i).name for i in range(m.ngeom)]

        self.obs_body_ids = [m.body(o.name).id for o in self.spec.obstacles]
        self.obs_mocap_ids = [int(m.body_mocapid[bid]) for bid in self.obs_body_ids]
        self.obs_geom_ids = [m.geom(f"{o.name}_geom").id for o in self.spec.obstacles]
        self.obs_geom_set = set(self.obs_geom_ids)
        self.obs_radii = np.array([float(o.radius_m) for o in self.spec.obstacles], dtype=float)
        self.obs_heights = np.array([float(o.height_m) for o in self.spec.obstacles], dtype=float)

        self.wall_geom_ids = [m.geom("corridor_wall_0").id, m.geom("corridor_wall_1").id]
        self.wall_geom_set = set(self.wall_geom_ids)

        ids = np.array(
            [[m.joint(name + "_" + s).id for s in STATIONS] for name in ("tilt", "swing", "wheel", "prop")]
        )
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]

        # True physical footprint sample points at alpha=50 deg (half-len ~0.49 m, half-wid ~0.44 m
        # including deployed wheels & prop guards) so clearance matches 1200 Hz MuJoCo collisions.
        self._footprint_pts_b = np.array(
            [
                [0.48, 0.44], [0.48, -0.44], [-0.48, 0.44], [-0.48, -0.44],
                [0.50, 0.0], [-0.50, 0.0], [0.0, 0.44], [0.0, -0.44],
                [0.32, 0.45], [0.32, -0.45], [-0.32, 0.45], [-0.32, -0.45],
                [0.49, 0.24], [0.49, -0.24], [-0.49, 0.24], [-0.49, -0.24],
            ],
            dtype=float,
        )
        self.reset()

    def _wheel_floor_gaps(self) -> np.ndarray:
        d, m = self.data, self.model
        ids = self.wheel_geom_ids
        a = d.geom_xmat[ids, 8]
        ext = m.geom_size[ids, 0] * np.sqrt(np.maximum(0.0, 1.0 - a * a)) + m.geom_size[ids, 1] * np.abs(a)
        return d.geom_xpos[ids, 2] - ext

    def _solve_ground_pose(self, alpha_deg: float) -> tuple[float, np.ndarray]:
        m, d = self.model, self.data
        d.qpos[:3] = [self.spec.start_x_m, self.spec.start_y_m, 0.45]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.q[1]] = 0.0
        d.qvel[:] = 0.0
        trim = np.full(4, float(alpha_deg), dtype=float)
        for _ in range(12):
            d.qpos[self.q[0]] = -SIDE * np.deg2rad(trim)
            mj.mj_forward(m, d)
            gaps = self._wheel_floor_gaps()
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
                dg[k] = (self._wheel_floor_gaps()[k] - gaps[k]) / step_d
                if abs(dg[k]) < 1e-5:
                    dg[k] = 1e-5
            trim = np.clip(trim + 0.8 * np.clip(-err / dg, -0.5, 0.5), 25.0, 90.0)
        d.qpos[self.q[0]] = -SIDE * np.deg2rad(trim)
        mj.mj_forward(m, d)
        gaps = self._wheel_floor_gaps()
        return 0.45 - float(np.max(gaps)) - 5.0e-5, trim

    def reset(self) -> None:
        m, d = self.model, self.data
        mj.mj_resetData(m, d)

        self.power = {
            "flight": dict(
                soc=self.init_flight_soc,
                V=12.8 + 4.0 * self.init_flight_soc,
                A=0.0, W=0.0, Wh=0.0, Ah=0.0, peak_A=0.0,
                min_V=12.8 + 4.0 * self.init_flight_soc,
            ),
            "ground": dict(
                soc=self.init_ground_soc,
                V=12.8 + 4.0 * self.init_ground_soc,
                A=0.0, W=0.0, Wh=0.0, Ah=0.0, peak_A=0.0,
                min_V=12.8 + 4.0 * self.init_ground_soc,
            ),
        }
        self.esc_A = np.zeros(4)
        self.motor_A = np.zeros(4)
        self.idle_A = np.zeros(4)
        self.peak_motor_A = 0.0
        self.peak_esc_A = np.zeros(4)
        self.drive_vel = np.zeros(4)
        self.force = np.zeros(4)
        self.load = np.zeros(4)
        self.touch = np.zeros(4, dtype=bool)
        self.bus_collapse = False
        self.esc_overcurrent = False
        self.nonwheel_events = 0
        self.obs_collision_events = 0
        self.wall_collision_events = 0
        self.first_obs_collision: dict[str, Any] | None = None
        self.first_wall_collision: dict[str, Any] | None = None
        self.first_nonwheel: dict[str, Any] | None = None
        self.max_abs_xfrc_base = 0.0
        self.max_abs_qfrc_applied = 0.0

        z_init, trim = self._solve_ground_pose(self.alpha_init_deg)
        d.qpos[:3] = [self.spec.start_x_m, self.spec.start_y_m, z_init]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        tilt_rad = -SIDE * np.deg2rad(trim)
        d.qpos[self.q[0]] = tilt_rad
        d.qpos[self.q[1]] = 0.0
        d.qpos[self.q[2]] = 0.0
        d.qpos[self.q[3]] = 0.0
        d.qvel[:] = 0.0
        d.ctrl[::4] = tilt_rad
        d.ctrl[1::4] = 0.0
        d.ctrl[2::4] = 0.0
        d.ctrl[3::4] = 0.0

        self.steps = 0
        self.t_s = 0.0
        self._update_obstacles(0.0)
        mj.mj_forward(m, d)
        self._aero()
        self._limits()
        mj.mj_forward(m, d)
        self._contacts(record_events=False)

        self.pos0 = d.qpos[:3].copy()
        self._last_vel_w = d.qvel[:3].copy()
        self._sf_accum_w = np.zeros(3, dtype=float)
        self._sf_count = 0

    def _update_obstacles(self, t_s: float) -> None:
        """Advance moving mocap obstacles deterministically from scene definition."""
        d = self.data
        poses = self.spec.obstacle_poses_at(t_s)
        for mid, (ox, oy, oz) in zip(self.obs_mocap_ids, poses):
            d.mocap_pos[mid] = [ox, oy, oz]
            d.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

    def _aero(self) -> None:
        d = self.data
        # READ-ONLY audit — we never clear or write base/qfrc_applied!
        xb = float(np.max(np.abs(d.xfrc_applied[self.base])))
        qa = float(np.max(np.abs(d.qfrc_applied)))
        if xb > self.max_abs_xfrc_base:
            self.max_abs_xfrc_base = xb
        if qa > self.max_abs_qfrc_applied:
            self.max_abs_qfrc_applied = qa
        if xb != 0.0:
            raise AssertionError(f"forbidden xfrc_applied on base: {xb}")
        if qa != 0.0:
            raise AssertionError(f"forbidden qfrc_applied: {qa}")

        w = d.qvel[self.v[3]] * SPIN
        f = KF * w * w
        f[w < 1.0] = 0.0
        self.force = f
        axis = d.xmat[self.props, 2::3]
        d.xfrc_applied[self.props, :3] = axis * f[:, None]
        d.xfrc_applied[self.props, 3:] = axis * (-SPIN * KQ * f)[:, None]

    def _limits(self) -> None:
        d, m = self.data, self.model
        f, g = self.power["flight"], self.power["ground"]
        vel = d.qvel[self.v]
        emf = KT * np.abs(vel[3])

        if f["soc"] <= 0.0:
            self.idle_A = np.zeros(4)
            cap = np.zeros(4)
        else:
            self.idle_A = np.minimum(2.0, np.maximum(0.0, vel[3] * SPIN / 460.0))
            ocv = 12.8 + 4.0 * f["soc"]
            R = self.flight_r_ohm
            request = np.clip((d.ctrl[3::4] - vel[3]) * SPIN * 0.009 / KT + self.idle_A, self.idle_A, 80.0)
            hi, lo = ocv, ocv * 0.5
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
        limits[::2, 3, 0] = 0.0
        limits[1::2, 3, 1] = 0.0
        self.drive_vel = vel

    def _ledger(self) -> None:
        tau = self.data.actuator_force.reshape(4, 4).T
        self.motor_A = np.abs(tau[3]) / KT + self.idle_A
        max_m = float(np.max(self.motor_A))
        if max_m > self.peak_motor_A:
            self.peak_motor_A = max_m
        p = (KT * np.abs(self.drive_vel[3]) * self.motor_A + RM * self.motor_A**2) / 0.965
        p_flight = float(p.sum())

        a = np.abs(tau[:3])
        mech = np.maximum(0.0, tau[:3] * self.drive_vel[:3])
        ground = self.hotel_W + float(mech.sum() / 0.70 + 2.0 * a[0].sum() + 3.0 * a[1].sum() + 4.0 * a[2].sum()) / 0.9
        for name, P, Ah, R in (
            ("flight", p_flight, 10.0, self.flight_r_ohm),
            ("ground", ground, 4.0, self.ground_r_ohm),
        ):
            bus = self.power[name]
            ocv = 12.8 + 4.0 * bus["soc"]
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

    def _contacts(self, record_events: bool = True) -> None:
        d, m = self.data, self.model
        self.load.fill(0.0)
        self.touch[:] = False
        f6 = np.empty(6)
        for j in range(d.ncon):
            c = d.contact[j]
            a, b = int(c.geom1), int(c.geom2)
            a_rob = bool(self.robot_geom_mask[a])
            b_rob = bool(self.robot_geom_mask[b])
            if a_rob == b_rob:
                continue
            if not a_rob:
                a, b = b, a
            mj.mj_contactForce(m, d, j, f6)
            is_wheel = a in self.wheels
            if is_wheel:
                wi = self.wheels[a]
                self.touch[wi] = True
                self.load[wi] += f6[0]
            if record_events:
                if b in self.obs_geom_set:
                    self.obs_collision_events += 1
                    if self.first_obs_collision is None:
                        self.first_obs_collision = dict(
                            step=self.steps, t_s=round(self.t_s, 4),
                            robot_geom=self.labels[a], obs_geom=self.labels[b],
                            force_N=round(float(abs(f6[0])), 3),
                        )
                if b in self.wall_geom_set:
                    self.wall_collision_events += 1
                    if self.first_wall_collision is None:
                        self.first_wall_collision = dict(
                            step=self.steps, t_s=round(self.t_s, 4),
                            robot_geom=self.labels[a], wall_geom=self.labels[b],
                            force_N=round(float(abs(f6[0])), 3),
                        )
                if not is_wheel:
                    self.nonwheel_events += 1
                    if self.first_nonwheel is None:
                        self.first_nonwheel = dict(
                            step=self.steps, t_s=round(self.t_s, 4),
                            geom_a=self.labels[a], geom_b=self.labels[b],
                        )

    def apply_command(self, tilt_deg, swing_deg, wheel_rad_s, prop_rad_s) -> None:
        d = self.data
        d.ctrl[::4] = -SIDE * np.deg2rad(np.asarray(tilt_deg, dtype=float))
        d.ctrl[1::4] = np.deg2rad(np.asarray(swing_deg, dtype=float))
        d.ctrl[2::4] = np.clip(SIDE * np.asarray(wheel_rad_s, dtype=float), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        d.ctrl[3::4] = SPIN * np.clip(np.asarray(prop_rad_s, dtype=float), 0.0, PROP_MAX_RAD_S)

    def step_substep(self) -> None:
        m, d = self.model, self.data
        v_prev = self._last_vel_w
        next_t = (self.steps + 1) * DT_SUB
        self._update_obstacles(next_t)
        self._aero()
        self._limits()
        mj.mj_step(m, d)
        self._ledger()
        self.steps += 1
        self.t_s = self.steps * DT_SUB
        self._contacts(record_events=True)
        v_now = d.qvel[:3].copy()
        a_world = (v_now - v_prev) / DT_SUB
        self._last_vel_w = v_now
        self._sf_accum_w += a_world - m.opt.gravity
        self._sf_count += 1
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError("unstable plant")

    def pop_avg_specific_force_w(self) -> np.ndarray:
        if self._sf_count == 0:
            return -self.model.opt.gravity.copy()
        val = self._sf_accum_w / float(self._sf_count)
        self._sf_accum_w[:] = 0.0
        self._sf_count = 0
        return val

    def sensor_inputs(self) -> dict[str, Any]:
        d = self.data
        R_wb = d.xmat[self.base].reshape(3, 3).copy()
        return dict(
            t_s=self.t_s,
            R_wb=R_wb,
            specific_force_w=self.pop_avg_specific_force_w(),
            gyro_b=d.qvel[3:6].copy(),
            wheel_pos_rad=(SIDE * d.qpos[self.q[2]]).copy(),
            wheel_vel_rad_s=(SIDE * d.qvel[self.v[2]]).copy(),
            tilt_deg=(-SIDE * np.rad2deg(d.qpos[self.q[0]])).copy(),
            swing_deg=np.rad2deg(d.qpos[self.q[1]]).copy(),
            prop_rad_s=(SPIN * d.qvel[self.v[3]]).copy(),
            flight_V=float(self.power["flight"]["V"]),
            flight_A=float(self.power["flight"]["A"]),
            ground_V=float(self.power["ground"]["V"]),
            ground_A=float(self.power["ground"]["A"]),
            pos_w=d.qpos[:3].copy(),
            vel_w=d.qvel[:3].copy(),
        )

    def eval_clearance_and_ttc(self) -> tuple[float, float, float]:
        """POST-HOC EVALUATION ONLY: compute (min_obs_clearance_m, min_wall_clearance_m, min_ttc_s)."""
        d = self.data
        px, py, pz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
        vx, vy = float(d.qvel[0]), float(d.qvel[1])
        R = d.xmat[self.base].reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        cy, sy = math.cos(yaw), math.sin(yaw)

        # World-frame footprint perimeter samples of R9 robot
        fx = px + cy * self._footprint_pts_b[:, 0] - sy * self._footprint_pts_b[:, 1]
        fy = py + sy * self._footprint_pts_b[:, 0] + cy * self._footprint_pts_b[:, 1]
        # Lowest physical body point (~wheel bottom)
        z_bot = min(float(d.geom_xpos[wid, 2]) - 0.159 for wid in self.wheel_geom_ids)

        # Corridor wall clearance
        hw = float(self.spec.corridor_half_width_m)
        wall_clr = float(min(hw - np.max(fy), hw + np.min(fy)))

        # Dynamic obstacle true positions & finite-diff velocities (eval only!)
        min_obs_clr = float("inf")
        min_ttc = float("inf")
        eps = 0.02
        p_now = self.spec.obstacle_poses_at(self.t_s)
        p_nxt = self.spec.obstacle_poses_at(self.t_s + eps)
        for i, ((ox, oy, _), (ox2, oy2, _)) in enumerate(zip(p_now, p_nxt)):
            r_o = float(self.obs_radii[i])
            h_o = float(self.obs_heights[i])
            d_xy = np.hypot(fx - ox, fy - oy) - r_o
            clr_xy = float(np.min(d_xy))
            if z_bot > h_o:
                clr = math.hypot(max(0.0, clr_xy), z_bot - h_o)
            else:
                clr = clr_xy
            if clr < min_obs_clr:
                min_obs_clr = clr

            # 2D TTC estimate using circular envelope R_rob=0.52 m (alpha=50 deg)
            if z_bot <= h_o + 0.05:
                ovx = (ox2 - ox) / eps
                ovy = (oy2 - oy) / eps
                rx, ry = px - ox, py - oy
                dvx, dvy = vx - ovx, vy - ovy
                dist_c = math.hypot(rx, ry)
                r_comb = 0.52 + r_o
                if dist_c <= r_comb:
                    min_ttc = 0.0
                else:
                    closing = -(rx * dvx + ry * dvy) / max(1e-9, dist_c)
                    if closing > 0.02:
                        ttc = (dist_c - r_comb) / closing
                        if ttc < min_ttc:
                            min_ttc = ttc

        return min_obs_clr, wall_clr, min_ttc

    def true_obstacle_positions_xy(self) -> list[list[float]]:
        """POST-HOC EVALUATION / VIDEO REPLAY ONLY."""
        return [[float(self.data.mocap_pos[mid, 0]), float(self.data.mocap_pos[mid, 1])] for mid in self.obs_mocap_ids]

    def true_pose_rpy(self) -> tuple[float, float, float, float, float, float]:
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)
        r, p, y = _euler_from_mat(R)
        return (
            float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]),
            math.degrees(r), math.degrees(p), math.degrees(y),
        )
