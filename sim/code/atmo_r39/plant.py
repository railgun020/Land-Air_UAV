"""R39 native 1200 Hz free-base MuJoCo plant with separated energy ledger & fair wind auditing.

Physics red lines enforced strictly:
  - dt = 1/1200 s (1200 Hz), gravity = [0, 0, -9.81]
  - prop_mode = "pos_prop" (unidirectional positive thrust only, zero reverse thrust)
  - Zero cheating external forces: max_abs_qfrc_applied == 0.0;
    max_abs_xfrc_base == 0.0 outside explicit environmental wind corridors!
  - Full dual-4S electrical ledger:
      flight bus (10 Ah, 12.8+4*SOC, R=flight_r_ohm) -> ESC + prop motor power (P_flight_W, Wh)
      ground bus (4 Ah,  12.8+4*SOC, R=ground_r_ohm) -> wheel + tilt/swing servo + hotel power (P_ground_W, Wh)
"""

from __future__ import annotations

import math
from typing import Any

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import GEAR, KF, KQ, KT, RM, SIDE, SPIN, STATIONS
from atmo_r34.plant import DT_SUB, PROP_MAX_RAD_S, WHEEL_MAX_RAD_S, _euler_from_mat
from atmo_r34.scene import HW

from .models import SceneSpec, build_r39_model

PHYSICS_HZ = 1200.0
SUBSTEPS = 24
DT_CTRL = SUBSTEPS * DT_SUB  # 0.02 s (50 Hz control)


def thrust_to_prop_cmd(force_N: np.ndarray | float) -> np.ndarray:
    """Strictly unidirectional positive-thrust command (prop_mode='pos_prop')."""
    f = np.maximum(0.0, np.broadcast_to(np.asarray(force_N, dtype=float), (4,)).copy())
    w = np.sqrt(f / KF)
    cmd = np.where(f > 1e-9, w + (KQ * f) / 0.009, 0.0)
    return np.clip(cmd, 0.0, PROP_MAX_RAD_S)


class R39Plant:
    """1200 Hz free-base simulation plant for R39 fair amphibious vs quadrotor benchmarks."""

    def __init__(
        self,
        scene_id: str,
        vehicle_mode: str = "amphib",
        *,
        alpha_init_deg: float | None = None,
        deadweight_frac: float | None = None,
        for_render: bool = False,
        flight_soc_override: float | None = None,
        flight_r_override: float | None = None,
    ):
        self.scene_id = scene_id
        self.vehicle_mode = vehicle_mode
        self.prop_mode = "pos_prop"
        self.model, self.xml_sha256, self.spec, self.total_mass_kg = build_r39_model(
            scene_id, vehicle_mode, deadweight_frac=deadweight_frac, for_render=for_render
        )
        self.data = mj.MjData(self.model)
        self.is_quad = vehicle_mode != "amphib"
        if alpha_init_deg is None:
            self.alpha_init_deg = 0.0 if self.is_quad else (0.0 if self.spec.amphib_mode == "fly_only" else 90.0)
        else:
            self.alpha_init_deg = float(alpha_init_deg)

        self.flight_soc0 = float(self.spec.flight_soc if flight_soc_override is None else flight_soc_override)
        self.ground_soc0 = float(self.spec.ground_soc)
        self.flight_r_ohm = float(self.spec.flight_r_ohm if flight_r_override is None else flight_r_override)
        self.ground_r_ohm = float(self.spec.ground_r_ohm)
        self.hotel_W = float(HW["H"]["hotel_W"])

        m = self.model
        self.base = m.body("base").id
        self.floor_id = m.geom("floor").id
        self.wheel_geom_ids = [m.geom("wheel_geom_" + s).id for s in STATIONS]
        self.wheels = {gid: i for i, gid in enumerate(self.wheel_geom_ids)}
        self.props = np.array([m.body("prop_" + s).id for s in STATIONS])
        self.labels = [m.geom(i).name for i in range(m.ngeom)]
        self.robot_mask = m.geom_bodyid != 0

        ids = np.array([[m.joint(name + "_" + s).id for s in STATIONS] for name in ("tilt", "swing", "wheel", "prop")])
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.reset()

    def _wheel_gaps(self) -> np.ndarray:
        d, m = self.data, self.model
        ids = self.wheel_geom_ids
        a = d.geom_xmat[ids, 8]
        ext = m.geom_size[ids, 0] * np.sqrt(np.maximum(0.0, 1.0 - a * a)) + m.geom_size[ids, 1] * np.abs(a)
        return d.geom_xpos[ids, 2] - ext

    def reset(self) -> None:
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        self.steps = 0
        self.t_s = 0.0
        self.bus_collapse = False
        self.bus_collapse_t: float | None = None
        self.esc_overcurrent = False
        self.esc_overcurrent_peak_A = 0.0
        self.max_abs_xfrc_base_nowind = 0.0
        self.max_abs_wind_N = 0.0
        self.max_abs_qfrc_applied = 0.0
        self.last_wind_vec = np.zeros(3)

        self.power = {
            "flight": dict(soc=self.flight_soc0, V=12.8 + 4.0 * self.flight_soc0, A=0.0, W=0.0, Wh=0.0, Ah=0.0, peak_A=0.0, min_V=12.8 + 4.0 * self.flight_soc0),
            "ground": dict(soc=self.ground_soc0, V=12.8 + 4.0 * self.ground_soc0, A=0.0, W=0.0, Wh=0.0, Ah=0.0, peak_A=0.0, min_V=12.8 + 4.0 * self.ground_soc0),
        }
        # Separated power subsystem integrators (Wh)
        self.energy_breakdown = dict(
            prop_Wh=0.0,
            wheel_Wh=0.0,
            servo_Wh=0.0,
            hotel_Wh=0.0,
        )
        self.esc_A = np.zeros(4)
        self.motor_A = np.zeros(4)
        self.idle_A = np.zeros(4)
        self.peak_esc_A = 0.0
        self.peak_motor_A = 0.0
        self.force = np.zeros(4)
        self.load = np.zeros(4)
        self.touch = np.zeros(4, dtype=bool)
        self.drive_vel = np.zeros(4)

        # Contact & safety event counters
        self.nonwheel_contact_steps = 0
        self.ceiling_hit_steps = 0
        self.wall_hit_steps = 0
        self.obstacle_hit_steps = 0
        self.first_fatal_hit: str | None = None
        self.first_nonwheel: str | None = None
        self.max_tilt_deg = 0.0
        self.flipped = False
        self.min_z_m = 99.0
        self.max_z_m = -99.0
        self.max_abs_y_m = 0.0
        self.path_len_m = 0.0

        # Initial placement on ground (no teleport after reset!)
        z_start = 0.45 if self.alpha_init_deg > 20.0 else 0.35
        d.qpos[:3] = [self.spec.start_x_m, 0.0, z_start]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        tilt_rad = -SIDE * np.deg2rad(np.full(4, self.alpha_init_deg))
        d.qpos[self.q[0]] = tilt_rad
        d.qpos[self.q[1]] = 0.0
        d.qpos[self.q[2]] = 0.0
        d.qpos[self.q[3]] = 0.0
        d.qvel[:] = 0.0
        if self.alpha_init_deg > 20.0:
            mj.mj_forward(m, d)
            gaps = self._wheel_gaps()
            d.qpos[2] = z_start - float(np.max(gaps)) - 4e-5
        else:
            # Flat alpha=0 quad starts resting slightly above floor (base bottom is ~-0.034 m)
            d.qpos[2] = 0.045
        d.ctrl[::4] = tilt_rad
        d.ctrl[1::4] = 0.0
        d.ctrl[2::4] = 0.0
        d.ctrl[3::4] = 0.0

        mj.mj_forward(m, d)
        self._aero()
        self._limits()
        mj.mj_forward(m, d)
        self._contacts(record=False)
        self.pos0 = d.qpos[:3].copy()
        self._prev_pos = self.pos0.copy()
        self._last_vel_w = d.qvel[:3].copy()
        self._sf_accum_w = np.zeros(3, dtype=float)
        self._sf_count = 0

    def _aero(self) -> None:
        d = self.data
        qfrc_abs = float(np.max(np.abs(d.qfrc_applied)))
        self.max_abs_qfrc_applied = max(self.max_abs_qfrc_applied, qfrc_abs)
        assert qfrc_abs == 0.0, "forbidden qfrc_applied"

        # Environmental wind (strictly equal field for both amphib and quad)
        x_now = float(d.qpos[0])
        wind_vec = self.spec.wind.force_at(x_now, self.t_s)
        if np.any(wind_vec != 0.0):
            d.xfrc_applied[self.base, :3] = wind_vec
            d.xfrc_applied[self.base, 3:] = 0.0
            self.last_wind_vec = wind_vec
            self.max_abs_wind_N = max(self.max_abs_wind_N, float(np.linalg.norm(wind_vec)))
        else:
            d.xfrc_applied[self.base, :] = 0.0
            self.last_wind_vec = np.zeros(3)
            xb = float(np.max(np.abs(d.xfrc_applied[self.base])))
            self.max_abs_xfrc_base_nowind = max(self.max_abs_xfrc_base_nowind, xb)
            assert xb == 0.0, "forbidden xfrc_applied on base outside wind corridor"

        w = d.qvel[self.v[3]] * SPIN
        f = KF * w * w
        f[w < 1.0] = 0.0
        self.force = f
        axis = d.xmat[self.props, 2::3]
        d.xfrc_applied[self.props, :3] = axis * f[:, None]
        d.xfrc_applied[self.props, 3:] = axis * (-SPIN * KQ * f)[:, None]

    def _limits(self) -> None:
        d, m = self.data, self.model
        fl, gr = self.power["flight"], self.power["ground"]
        vel = d.qvel[self.v]
        emf = KT * np.abs(vel[3])

        if fl["soc"] <= 0.0 or self.bus_collapse:
            self.idle_A = np.zeros(4)
            cap = np.zeros(4)
        else:
            self.idle_A = np.minimum(2.0, np.maximum(0.0, vel[3] * SPIN / 460.0))
            ocv = 12.8 + 4.0 * fl["soc"]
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
            if lo <= ocv * 0.5 + 1e-9:
                self.bus_collapse = True
                if self.bus_collapse_t is None:
                    self.bus_collapse_t = self.t_s
                cap = np.zeros(4)
            else:
                cap = KT * np.maximum(0.0, np.minimum(request, (0.965 * lo - emf) / RM) - self.idle_A)

        w = np.abs(vel[2]) * GEAR
        V = min(7.4, 0.94 * gr["V"]) if gr["soc"] > 0.0 else 0.0
        wheel_lim = np.minimum(0.0392 * V / 7.4, 0.147 * np.maximum(0.0, V / 7.4 - w / 52.36)) * GEAR * 0.82
        v12 = min(12.0, 0.94 * gr["V"]) / 12.0 if gr["soc"] > 0.0 else 0.0
        t_lim = np.minimum(6.0 * v12, 9.0 * np.maximum(0.0, v12 - np.abs(vel[0]) / 6.0))
        s_lim = np.minimum(1.569 * v12, 4.903 * np.maximum(0.0, v12 - np.abs(vel[1]) / 7.874))
        if self.is_quad:
            wheel_lim = np.zeros(4)

        limits = m.actuator_forcerange.reshape(4, 4, 2)
        limits[:, 0, 1] = t_lim
        limits[:, 1, 1] = s_lim
        limits[:, 2, 1] = wheel_lim
        limits[:, 3, 1] = cap
        limits[:, :, 0] = -limits[:, :, 1]
        # Strict pos_prop unidirectional torque bounds
        limits[::2, 3, 0] = 0.0
        limits[1::2, 3, 1] = 0.0
        self.drive_vel = vel

    def _ledger(self) -> None:
        tau = self.data.actuator_force.reshape(4, 4).T
        if self.bus_collapse:
            self.motor_A = np.zeros(4)
            p_prop = np.zeros(4)
            p_flight = 0.0
        else:
            self.motor_A = np.abs(tau[3]) / KT + self.idle_A
            max_m = float(np.max(self.motor_A))
            self.peak_motor_A = max(self.peak_motor_A, max_m)
            p_prop = (KT * np.abs(self.drive_vel[3]) * self.motor_A + RM * self.motor_A ** 2) / 0.965
            p_flight = float(p_prop.sum())

        a = np.abs(tau[:3])
        mech = np.maximum(0.0, tau[:3] * self.drive_vel[:3])
        # Fair comparison: pure quadrotor has NO tilt/swing/wheel servos -> zero ground actuator power!
        if self.is_quad:
            p_servo = 0.0
            p_wheel = 0.0
        else:
            p_servo = float((mech[:2].sum() / 0.70 + 2.0 * a[0].sum() + 3.0 * a[1].sum()) / 0.9)
            p_wheel = float((mech[2].sum() / 0.70 + 4.0 * a[2].sum()) / 0.9)
        p_hotel = self.hotel_W
        p_ground_total = p_hotel + p_servo + p_wheel

        dt_h = DT_SUB / 3600.0
        self.energy_breakdown["prop_Wh"] += p_flight * dt_h
        self.energy_breakdown["wheel_Wh"] += p_wheel * dt_h
        self.energy_breakdown["servo_Wh"] += p_servo * dt_h
        self.energy_breakdown["hotel_Wh"] += p_hotel * dt_h

        for name, P, Ah, R in (("flight", p_flight, 10.0, self.flight_r_ohm), ("ground", p_ground_total, 4.0, self.ground_r_ohm)):
            bus = self.power[name]
            ocv = 12.8 + 4.0 * bus["soc"]
            disc = ocv ** 2 - 4.0 * R * P
            if disc < 0.0:
                if name == "flight":
                    self.bus_collapse = True
                    if self.bus_collapse_t is None:
                        self.bus_collapse_t = self.t_s
                V = max(0.5 * ocv, 1.0)
                A = 0.0
            else:
                V = 0.5 * (ocv + math.sqrt(disc))
                A = P / V if bus["soc"] > 0.0 else 0.0
            if name == "flight":
                self.esc_A = p_prop / V if V > 0.0 else np.zeros(4)
                pk = float(np.max(self.esc_A))
                self.peak_esc_A = max(self.peak_esc_A, pk)
                if pk > 80.000001:
                    self.esc_overcurrent = True
                    self.esc_overcurrent_peak_A = max(self.esc_overcurrent_peak_A, pk)
            dq = A * dt_h
            bus.update(
                V=V,
                A=A,
                W=V * A,
                soc=max(0.0, bus["soc"] - dq / Ah),
                Ah=bus["Ah"] + dq,
                Wh=bus["Wh"] + V * dq,
                peak_A=max(bus["peak_A"], A),
                min_V=min(bus["min_V"], V),
            )

    def _contacts(self, record: bool = True) -> None:
        d, m = self.data, self.model
        self.load.fill(0.0)
        self.touch[:] = False
        f6 = np.empty(6)
        hit_nw = False
        hit_ceil = False
        hit_wall = False
        hit_obs = False
        for j in range(d.ncon):
            c = d.contact[j]
            a, b = int(c.geom1), int(c.geom2)
            if not self.robot_mask[a]:
                a, b = b, a
            mj.mj_contactForce(m, d, j, f6)
            is_wheel = a in self.wheels
            if is_wheel:
                wi = self.wheels[a]
                self.touch[wi] = True
                self.load[wi] += f6[0]
            if not record:
                continue
            bname = self.labels[b]
            aname = self.labels[a]
            if "ceiling" in bname and f6[0] > 0.5:
                hit_ceil = True
                if self.first_fatal_hit is None:
                    self.first_fatal_hit = f"{aname}->{bname}@{self.t_s:.2f}s"
            if ("corridor_wall" in bname or "wind_wall" in bname) and f6[0] > 1.0:
                hit_wall = True
                if self.first_fatal_hit is None:
                    self.first_fatal_hit = f"{aname}->{bname}@{self.t_s:.2f}s"
            if any(k in bname for k in ("obs_step", "obs_lip", "low_soc_barrier", "boulder_", "high_bar_")) and (not is_wheel or f6[0] > 2.0):
                hit_obs = True
            if not is_wheel and f6[0] > 0.2:
                hit_nw = True
                if self.first_nonwheel is None:
                    self.first_nonwheel = f"{aname}->{bname}@{self.t_s:.2f}s"
        if record:
            if hit_nw:
                self.nonwheel_contact_steps += 1
            if hit_ceil:
                self.ceiling_hit_steps += 1
            if hit_wall:
                self.wall_hit_steps += 1
            if hit_obs:
                self.obstacle_hit_steps += 1

    def apply_command(self, tilt_deg, swing_deg, wheel_rad_s, prop_rad_s) -> None:
        d = self.data
        t_deg = np.zeros(4) if self.is_quad else np.clip(np.asarray(tilt_deg, float), 0.0, 90.0)
        d.ctrl[::4] = -SIDE * np.deg2rad(t_deg)
        d.ctrl[1::4] = np.deg2rad(np.clip(np.asarray(swing_deg, float), -5.0, 5.0))
        if self.is_quad:
            d.ctrl[2::4] = 0.0
        else:
            d.ctrl[2::4] = np.clip(SIDE * np.asarray(wheel_rad_s, float), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        d.ctrl[3::4] = SPIN * np.clip(np.asarray(prop_rad_s, float), 0.0, PROP_MAX_RAD_S)

    def step_substep(self) -> None:
        m, d = self.model, self.data
        v_prev = self._last_vel_w
        self._aero()
        self._limits()
        mj.mj_step(m, d)
        self._ledger()
        self.steps += 1
        self.t_s = self.steps * DT_SUB
        self._contacts(record=True)

        pos = d.qpos[:3].copy()
        self.path_len_m += float(np.linalg.norm(pos - self._prev_pos))
        self._prev_pos = pos
        self.min_z_m = min(self.min_z_m, float(pos[2]))
        self.max_z_m = max(self.max_z_m, float(pos[2]))
        self.max_abs_y_m = max(self.max_abs_y_m, abs(float(pos[1])))

        R = d.xmat[self.base].reshape(3, 3)
        roll, pitch, _ = _euler_from_mat(R)
        tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))
        self.max_tilt_deg = max(self.max_tilt_deg, tilt)
        if tilt > 70.0:
            self.flipped = True

        v_now = d.qvel[:3].copy()
        a_world = (v_now - v_prev) / DT_SUB
        self._last_vel_w = v_now
        self._sf_accum_w += a_world - m.opt.gravity
        self._sf_count += 1

        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("non-finite MuJoCo state")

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

    def snapshot(self) -> dict[str, Any]:
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)
        roll, pitch, yaw = _euler_from_mat(R)
        pos = d.qpos[:3]
        vel = d.qvel[:3]
        return dict(
            t_s=round(self.t_s, 5),
            x=round(float(pos[0]), 5),
            y=round(float(pos[1]), 5),
            z=round(float(pos[2]), 5),
            vx=round(float(vel[0]), 4),
            vy=round(float(vel[1]), 4),
            vz=round(float(vel[2]), 4),
            roll_deg=round(math.degrees(roll), 2),
            pitch_deg=round(math.degrees(pitch), 2),
            yaw_deg=round(math.degrees(yaw), 2),
            alpha_mean_deg=round(float(np.mean(-SIDE * np.rad2deg(d.qpos[self.q[0]]))), 2),
            flight_V=round(float(self.power["flight"]["V"]), 3),
            flight_A=round(float(self.power["flight"]["A"]), 3),
            flight_W=round(float(self.power["flight"]["W"]), 2),
            flight_Wh=round(float(self.power["flight"]["Wh"]), 5),
            ground_V=round(float(self.power["ground"]["V"]), 3),
            ground_W=round(float(self.power["ground"]["W"]), 2),
            ground_Wh=round(float(self.power["ground"]["Wh"]), 5),
            max_esc_A=round(float(np.max(self.esc_A)), 3),
            wind_fy_N=round(float(self.last_wind_vec[1]), 3),
            n_wheels_touch=int(np.sum(self.touch)),
        )
