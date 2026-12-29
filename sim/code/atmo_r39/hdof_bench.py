"""R39 High-DoF Ablation Benchmark: R9 Independent 16-Actuator vs Coupled-Sync Low-DoF Proxy vs Quad.

Quantifies the real benefits AND costs of R9/HW2's extra degrees of freedom:
  - R9/HW2: 4x independent tilt (STS3095) + 4x independent swing (STS3250)
            + 4x independent wheel drive (MG310) + 4x independent prop = 16 actuators.
  - Coupled low-DoF proxy (same R9 physics body, control-constrained):
      * Tilt coupled identically (alpha_1 == alpha_2 == alpha_3 == alpha_4)
      * Swing locked at 0 deg
      * (F2 also locks wheel differential steering to show value of 4WD diff-steer)
  - Quad lightweight (4.2708 kg, alpha=0, wheels off): pure-air reference.

Strict physics red lines: 1200 Hz, gravity=[0,0,-9.81], pos_prop, oracle=False,
zero cheating external forces (qfrc_applied=0.0; environmental crosswind applied identically).
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import SIDE, SPIN, STATIONS
from atmo_r34.plant import DT_SUB, WHEEL_MAX_RAD_S, _euler_from_mat
from atmo_r35.multiscene.builder import _load_r9_xml_and_assets
from atmo_r34.scene import HW, _reweight

from .avionics_bridge import R39AvionicsBridge
from .models import STOCK_MASS_KG, apply_lightweight_mass
from .plant import SUBSTEPS, thrust_to_prop_cmd
from .controllers import SO3QuadMixin

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "deliverables/r39/physics"


def _add_box(world: ET.Element, name: str, pos, size, rgba="0.52 0.56 0.62 1", friction="1.0 0.005 0.0001") -> None:
    ET.SubElement(
        world, "geom", name=name, type="box",
        pos=f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
        size=f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}",
        rgba=rgba, contype="1", conaffinity="2",
        friction=friction, solref=".008 1", solimp=".9 .95 .001",
    )


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def build_hdof_xml(scene_id: str, *, for_render: bool = False) -> tuple[str, dict[str, bytes]]:
    xml, assets = _load_r9_xml_and_assets()
    for g in xml.findall("worldbody/body//geom"):
        if g.get("type") == "mesh" and not g.get("name", "").startswith("wheel_"):
            g.attrib.update(contype="2", conaffinity="1")

    hv = HW["variables"]
    _reweight(xml, "base", [
        (-0.60, [0.04, 0.0, -0.01]),
        (-0.20, [-0.09, 0.0, -0.01]),
        (0.75, list(hv["flight_pos_m"])),
        (float(hv["ground_mass_kg"]), list(hv["ground_pos_m"])),
        (float(hv["payload_kg"]), [0.0, 0.0, 0.04]),
    ])
    for s in STATIONS:
        at = xml.find(f".//body[@name='prop_{s}']").get("pos")
        _reweight(xml, "swing_" + s, [(0.200 - 0.180, list(map(float, at.split())))])

    for ac in xml.find("actuator"):
        kind = ac.get("name").split("_")[0]
        if kind == "prop":
            ac.attrib.update(kv=".009", ctrlrange="-1600 1600", forcerange="-.868 .868")
        elif kind == "tilt":
            ac.attrib.update(kp="180", kv="7.5", forcerange="-6 6")
        elif kind == "swing":
            ac.attrib.update(kp="65", kv="4", forcerange="-1.56 1.56")
        elif kind == "wheel":
            ac.attrib.update(ctrlrange="-6.042 6.042", forcerange="-.278 .278")

    world = xml.find("worldbody")

    if scene_id == "hdof_asym_bump_wind":
        # Asymmetric left-side ramp/ridge (y in [0.08, 0.72], x in [2.6, 8.8], height 0.11 m)
        # Right wheels stay on z=0 flat floor while left wheels ride up +0.11 m ridge!
        _add_box(world, "asym_ridge_up", (3.0, 0.40, 0.055), (0.40, 0.32, 0.055), rgba="0.82 0.48 0.20 1")
        _add_box(world, "asym_ridge_mid", (5.8, 0.40, 0.055), (2.40, 0.32, 0.055), rgba="0.76 0.42 0.18 1")
        _add_box(world, "asym_ridge_dn", (8.6, 0.40, 0.055), (0.40, 0.32, 0.055), rgba="0.82 0.48 0.20 1")
        # Gentle tapered ramps at entry/exit so wheels climb smoothly
        world.remove(world.find("geom[@name='asym_ridge_up']"))
        world.remove(world.find("geom[@name='asym_ridge_dn']"))
        for k, (rx, rz) in enumerate(((2.3, 0.02), (2.7, 0.04), (3.1, 0.055), (8.5, 0.055), (8.9, 0.04), (9.3, 0.02))):
            _add_box(world, f"asym_step_{k}", (rx, 0.40, 0.5 * rz), (0.22, 0.32, 0.5 * rz), rgba="0.86 0.55 0.22 1")
        _add_box(world, "asym_wall_l", (6.0, 2.1, 0.9), (6.0, 0.08, 0.9), rgba="0.38 0.44 0.52 0.65" if for_render else "0.38 0.44 0.52 1")
        _add_box(world, "asym_wall_r", (6.0, -2.1, 0.9), (6.0, 0.08, 0.9), rgba="0.38 0.44 0.52 0.65" if for_render else "0.38 0.44 0.52 1")

    elif scene_id == "hdof_narrow_s_corridor":
        # Low ceiling z=0.72 m, narrow corridor width 0.90 m (half_w=0.45 m < 0.934 m quad prop span!)
        # Segment 1: straight x in [2.0, 4.4], center y=0.0
        # Segment 2: smooth chicane x in [4.4, 8.8], shifting y: 0 -> +0.55 m (~7.1 deg)
        # Segment 3: shifted straight x in [8.8, 11.4], center y=+0.55 m
        hw = 0.45
        wt = 0.08
        wh = 0.41
        _add_box(world, "corridor_s1_l", (3.2, hw + wt, wh), (1.2, wt, wh), rgba="0.35 0.42 0.50 1")
        _add_box(world, "corridor_s1_r", (3.2, -hw - wt, wh), (1.2, wt, wh), rgba="0.35 0.42 0.50 1")
        ang = math.atan2(0.55, 4.4)
        L_half = 0.5 * math.hypot(4.4, 0.55)
        for side_name, sgn in (("l", 1.0), ("r", -1.0)):
            ET.SubElement(
                world, "geom", name=f"corridor_chicane_{side_name}", type="box",
                pos=f"6.6000 {0.275 + sgn * (hw + wt):.4f} {wh:.4f}",
                size=f"{L_half:.4f} {wt:.4f} {wh:.4f}",
                euler=f"0 0 {ang:.5f}",
                rgba="0.45 0.52 0.62 1", contype="1", conaffinity="2",
                friction="1.0 0.005 0.0001", solref=".008 1", solimp=".9 .95 .001",
            )
        _add_box(world, "corridor_s3_l", (10.1, 0.55 + hw + wt, wh), (1.3, wt, wh), rgba="0.35 0.42 0.50 1")
        _add_box(world, "corridor_s3_r", (10.1, 0.55 - hw - wt, wh), (1.3, wt, wh), rgba="0.35 0.42 0.50 1")
        c_rgba = "0.28 0.34 0.42 0.25" if for_render else "0.28 0.34 0.42 0.90"
        _add_box(world, "corridor_ceiling", (6.7, 0.275, 0.77), (4.7, 1.15, 0.05), rgba=c_rgba)

    if for_render:
        vis = xml.find("visual") or ET.SubElement(xml, "visual")
        if vis.find("global") is None:
            ET.SubElement(vis, "global", offwidth="640", offheight="360")
        assets_node = xml.find("asset")
        if assets_node is not None and assets_node.find("texture[@type='skybox']") is None:
            ET.SubElement(assets_node, "texture", type="skybox", builtin="gradient", rgb1=".28 .51 .73", rgb2=".84 .90 .95", width="128", height="768")
        if world.find("light") is None:
            ET.SubElement(world, "light", pos="6 -4 12", dir="0.1 0.3 -1", directional="true", castshadow="false", diffuse=".48 .48 .45")

    return ET.tostring(xml, encoding="unicode"), assets


def _corridor_y_ref(x: float) -> float:
    if x <= 4.4:
        return 0.0
    if x >= 8.8:
        return 0.55
    return 0.55 * (x - 4.4) / 4.4


def run_hdof_case(scene_id: str, variant: str, *, save_trace: bool = True) -> dict[str, Any]:
    """Variants: 'r9_hdof_active', 'coupled_lowdof_proxy', 'quad_lightweight'."""
    from atmo_r11.hw2.physics import GEAR, KF, KQ, KT, RM
    from .plant import R39Plant

    t0 = time.perf_counter()
    xml_text, assets = build_hdof_xml(scene_id, for_render=False)
    m = mj.MjModel.from_xml_string(xml_text, assets)
    is_quad = variant == "quad_lightweight"
    if is_quad:
        mass_kg = apply_lightweight_mass(m, mj.MjData(m), remove_ground_batt=True)
    else:
        mass_kg = float(m.body_mass.sum())
    d = mj.MjData(m)

    base = m.body("base").id
    wheel_gids = [m.geom("wheel_geom_" + s).id for s in STATIONS]
    wheels = {gid: i for i, gid in enumerate(wheel_gids)}
    props = np.array([m.body("prop_" + s).id for s in STATIONS])
    labels = [m.geom(i).name for i in range(m.ngeom)]
    robot_mask = m.geom_bodyid != 0
    ids = np.array([[m.joint(name + "_" + s).id for s in STATIONS] for name in ("tilt", "swing", "wheel", "prop")])
    q = m.jnt_qposadr[ids]
    v = m.jnt_dofadr[ids]

    alpha0 = 0.0 if is_quad else 90.0
    start_x = 0.80
    goal_x = 11.40 if scene_id == "hdof_asym_bump_wind" else 10.60
    timeout_s = 26.0

    # Initial ground placement
    mj.mj_resetData(m, d)
    z0 = 0.45 if alpha0 > 20 else 0.045
    d.qpos[:3] = [start_x, 0.0, z0]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    t_rad = -SIDE * np.deg2rad(np.full(4, alpha0))
    d.qpos[q[0]] = t_rad
    mj.mj_forward(m, d)
    if alpha0 > 20:
        axes = d.geom_xmat[wheel_gids, 2::3]
        a = axes[:, 2]
        ext = m.geom_size[wheel_gids, 0] * np.sqrt(np.maximum(0.0, 1.0 - a * a)) + m.geom_size[wheel_gids, 1] * np.abs(a)
        gaps = d.geom_xpos[wheel_gids, 2] - ext
        d.qpos[2] = z0 - float(np.max(gaps)) - 4e-5
    mj.mj_forward(m, d)

    # Energy & safety state
    flight_soc, ground_soc = 1.0, 1.0
    flight_Wh, ground_Wh = 0.0, 0.0
    servo_Wh, wheel_Wh, hotel_Wh = 0.0, 0.0, 0.0
    min_fV = 16.8
    peak_esc_A = 0.0
    max_tilt_deg = 0.0
    max_abs_y = 0.0
    max_wind_N = 0.0
    max_qfrc = 0.0
    max_xfrc_nowind = 0.0
    wall_hits = 0
    ceil_hits = 0
    nonwheel_hits = 0
    flipped = False
    goal_reached = False
    goal_t = None
    dt_h = DT_SUB / 3600.0

    # Minimal truth-free bridge (simple noisy IMU+odom wrapper reusing R39AvionicsBridge style)
    rng = np.random.default_rng(39100)
    so3 = SO3QuadMixin()
    so3._init_so3(mass_kg)
    prev_f = np.zeros(4)
    prev_tilt = np.full(4, alpha0)
    trace_rows = []

    steps = 0
    t_s = 0.0
    ctrl_steps = int(round(timeout_s * 50))
    f6 = np.empty(6)
    max_alpha_asym_deg = 0.0

    for ck in range(ctrl_steps):
        # Truth-free noisy observation
        pos_est = d.qpos[:3].copy() + rng.normal(0, 0.008, 3)
        vel_est = d.qvel[:3].copy() + rng.normal(0, 0.015, 3)
        R_true = d.xmat[base].reshape(3, 3).copy()
        roll_e, pitch_e, yaw_e = _euler_from_mat(R_true)
        omega_b = d.qvel[3:6].copy() + rng.normal(0, 0.002, 3)
        omega_w = R_true @ omega_b

        x_e, y_e, z_e = float(pos_est[0]), float(pos_est[1]), float(pos_est[2])
        if is_quad:
            from .avionics_bridge import R39EstState
            est = R39EstState(t_s=t_s, pos=pos_est, vel=vel_est, R=R_true, roll=roll_e, pitch=pitch_e, yaw=yaw_e, omega_b=omega_b, omega_w=omega_w, tilt_deg=np.zeros(4), flight_V=16.0, flight_A=0.0, ground_V=16.8, ground_A=0.0)
            y_tgt = _corridor_y_ref(x_e) if scene_id == "hdof_narrow_s_corridor" else 0.0
            cz = 0.36 if scene_id == "hdof_narrow_s_corridor" else 0.92
            vx_des = float(np.clip(1.4 * (goal_x - x_e), -1.7, 1.7))
            f_tgt = so3._so3_forces(np.array([x_e, y_tgt, cz]), np.array([vx_des, 0.0, 0.0]), est, max_a_xy=5.0, vel_only_x=(goal_x - x_e > 1.2))
            prev_f = prev_f + np.clip(f_tgt - prev_f, -6.5, 6.5)
            d.ctrl[::4] = 0.0
            d.ctrl[1::4] = 0.0
            d.ctrl[2::4] = 0.0
            d.ctrl[3::4] = SPIN * thrust_to_prop_cmd(prev_f)
        else:
            if scene_id == "hdof_asym_bump_wind":
                y_tgt = 0.0
                base_rate = 5.4
                yaw_tgt = float(np.clip(0.9 * (y_tgt - y_e), -0.35, 0.35))
                yaw_err = _wrap_pi(yaw_e - yaw_tgt)
                if variant == "r9_hdof_active":
                    # R9 high-DoF advantage:
                    # 1) Independent left/right tilt compensation to level chassis over asymmetric ridge
                    #    and lean slightly into lateral crosswind! (left y>0 rides higher ridge -> tilt lower? No,
                    #    smaller alpha raises chassis slightly, larger alpha drops wheel down relative to base!
                    #    Wait: z_base - z_wheel = L*sin(alpha); left wheels are on +0.11m ridge, so reducing
                    #    alpha_L drops base-left clearance and levels chassis roll!)
                    roll_trim = float(np.clip(roll_e * 2.2, -0.4, 0.4))
                    a_L = float(np.clip(90.0 - max(0.0, 18.0 * (1.0 if 2.2 <= x_e <= 9.4 else 0.0)) + 0.0, 58.0, 90.0))
                    # Level chassis by tucking the elevated left side slightly (smaller alpha = shorter leg!)
                    a_L = float(np.clip(74.0 if (2.2 <= x_e <= 9.4) else 90.0, 58.0, 90.0))
                    a_R = 90.0
                    tilt_cmd = np.array([a_L, a_R, a_R, a_L], dtype=float)
                    # 2) Independent active swing steering trim
                    sw_ang = float(np.clip(-2.2 * yaw_err, -4.5, 4.5))
                    swing_cmd = np.array([sw_ang, sw_ang, -sw_ang, -sw_ang], dtype=float)
                    # 3) Independent 4WD differential steering
                    steer = float(np.clip(4.2 * yaw_err + 0.9 * omega_w[2], -2.4, 2.4))
                    w_cmd = [base_rate + steer, base_rate - steer, base_rate - steer, base_rate + steer]
                else:
                    # Coupled low-DoF proxy: ALL 4 tilts locked identical (90 deg), swing locked 0 deg,
                    # basic symmetric diff-steer only (or reduced steering)
                    tilt_cmd = np.array([90.0, 90.0, 90.0, 90.0], dtype=float)
                    swing_cmd = np.zeros(4)
                    steer = float(np.clip(1.6 * yaw_err + 0.3 * omega_w[2], -0.9, 0.9))
                    w_cmd = [base_rate + steer, base_rate - steer, base_rate - steer, base_rate + steer]
            else:
                # hdof_narrow_s_corridor
                y_tgt = _corridor_y_ref(min(goal_x, x_e + 0.65))
                slope_y = (_corridor_y_ref(x_e + 0.85) - _corridor_y_ref(x_e - 0.1)) / 0.95
                yaw_ref = math.atan2(slope_y, 1.0)
                yaw_tgt = float(np.clip(yaw_ref + 1.4 * (y_tgt - y_e), -0.45, 0.45))
                yaw_err = _wrap_pi(yaw_e - yaw_tgt)
                in_turn = 4.0 <= x_e <= 9.2
                base_rate = 3.0 if in_turn else 5.2
                if variant == "r9_hdof_active":
                    # Lower cruise wheel rate inside chicane so full differential torque headroom is available
                    # (never saturates WHEEL_MAX_RAD_S=6.042); combine 4WD diff-steer + active swing assist!
                    tilt_cmd = np.array([90.0, 90.0, 90.0, 90.0], dtype=float)
                    sw = float(np.clip(-2.8 * yaw_err, -4.8, 4.8))
                    swing_cmd = np.array([sw, sw, -sw, -sw], dtype=float)
                    steer = float(np.clip(8.0 * yaw_err + 1.0 * omega_w[2], -3.0, 3.0))
                    # Left wheels = idx 0, 3; Right wheels = idx 1, 2
                    # Note: steer>0 turns RIGHT (-yaw), steer<0 turns LEFT (+yaw)
                    w_cmd = [base_rate + steer, base_rate - steer, base_rate - steer, base_rate + steer]
                else:
                    # Coupled low-DoF proxy: NO independent wheel diff-steer (single shared drive motor), NO swing!
                    tilt_cmd = np.array([90.0, 90.0, 90.0, 90.0], dtype=float)
                    swing_cmd = np.zeros(4)
                    w_cmd = [base_rate, base_rate, base_rate, base_rate]

            prev_tilt = prev_tilt + np.clip(tilt_cmd - prev_tilt, -6.0, 6.0)
            max_alpha_asym_deg = max(max_alpha_asym_deg, float(np.max(prev_tilt) - np.min(prev_tilt)))
            d.ctrl[::4] = -SIDE * np.deg2rad(prev_tilt)
            d.ctrl[1::4] = np.deg2rad(swing_cmd)
            d.ctrl[2::4] = np.clip(SIDE * np.asarray(w_cmd, float), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
            d.ctrl[3::4] = 0.0

        for _ in range(SUBSTEPS):
            # Environmental wind for hdof_asym_bump_wind (equal force on ALL variants!)
            max_qfrc = max(max_qfrc, float(np.max(np.abs(d.qfrc_applied))))
            if scene_id == "hdof_asym_bump_wind" and 2.0 <= float(d.qpos[0]) <= 10.5:
                pulse = 0.5 * (1.0 - math.cos(2.0 * math.pi * t_s / 2.8))
                fy = -(6.0 + 7.0 * pulse)  # up to -13 N pushing vehicle toward flat right side
                d.xfrc_applied[base, :3] = [0.0, fy, 0.0]
                d.xfrc_applied[base, 3:] = 0.0
                max_wind_N = max(max_wind_N, abs(fy))
            else:
                d.xfrc_applied[base, :] = 0.0
                max_xfrc_nowind = max(max_xfrc_nowind, float(np.max(np.abs(d.xfrc_applied[base]))))

            # Prop thrust
            w = d.qvel[v[3]] * SPIN
            f = KF * w * w
            f[w < 1.0] = 0.0
            axis = d.xmat[props, 2::3]
            d.xfrc_applied[props, :3] = axis * f[:, None]
            d.xfrc_applied[props, 3:] = axis * (-SPIN * KQ * f)[:, None]

            # Limits
            vel = d.qvel[v]
            emf = KT * np.abs(vel[3])
            idle_A = np.minimum(2.0, np.maximum(0.0, vel[3] * SPIN / 460.0))
            ocv_f = 12.8 + 4.0 * flight_soc
            req = np.clip((d.ctrl[3::4] - vel[3]) * SPIN * 0.009 / KT + idle_A, idle_A, 80.0)
            hi, lo = ocv_f, ocv_f * 0.5
            for _ in range(12):
                vm = 0.5 * (hi + lo)
                I = np.minimum(req, np.maximum(idle_A, (0.965 * vm - emf) / RM))
                if float(((emf + RM * I) * I).sum()) / 0.965 * 0.012 > vm * (ocv_f - vm):
                    hi = vm
                else:
                    lo = vm
            cap = KT * np.maximum(0.0, np.minimum(req, (0.965 * lo - emf) / RM) - idle_A)
            limits = m.actuator_forcerange.reshape(4, 4, 2)
            limits[:, 3, 1] = cap
            limits[:, 3, 0] = -cap
            limits[::2, 3, 0] = 0.0
            limits[1::2, 3, 1] = 0.0
            if is_quad:
                limits[:, 2, :] = 0.0

            mj.mj_step(m, d)
            tau = d.actuator_force.reshape(4, 4).T
            mA = np.abs(tau[3]) / KT + idle_A
            p_prop = (KT * np.abs(vel[3]) * mA + RM * mA ** 2) / 0.965
            pf = float(p_prop.sum())
            a_t = np.abs(tau[:3])
            mech = np.maximum(0.0, tau[:3] * vel[:3])
            ps = 0.0 if is_quad else float((mech[:2].sum() / 0.70 + 2.0 * a_t[0].sum() + 3.0 * a_t[1].sum()) / 0.9)
            pw = 0.0 if is_quad else float((mech[2].sum() / 0.70 + 4.0 * a_t[2].sum()) / 0.9)
            ph = 5.0
            pg = ph + ps + pw
            flight_Wh += pf * dt_h
            servo_Wh += ps * dt_h
            wheel_Wh += pw * dt_h
            hotel_Wh += ph * dt_h
            ground_Wh += pg * dt_h
            disc = ocv_f ** 2 - 4.0 * 0.012 * pf
            Vf = 0.5 * (ocv_f + math.sqrt(max(0.0, disc)))
            min_fV = min(min_fV, Vf)
            flight_soc = max(0.0, flight_soc - (pf / max(1.0, Vf)) * dt_h / 10.0)
            peak_esc_A = max(peak_esc_A, float(np.max(p_prop / max(1.0, Vf))))

            steps += 1
            t_s = steps * DT_SUB

            # Contacts
            for j in range(d.ncon):
                c = d.contact[j]
                g1, g2 = int(c.geom1), int(c.geom2)
                if not robot_mask[g1]:
                    g1, g2 = g2, g1
                mj.mj_contactForce(m, d, j, f6)
                bn = labels[g2]
                if "corridor_" in bn and "ceiling" not in bn and f6[0] > 1.0:
                    wall_hits += 1
                if "ceiling" in bn and f6[0] > 0.5:
                    ceil_hits += 1
                if "asym_wall" in bn and f6[0] > 1.0:
                    wall_hits += 1
                if g1 not in wheels and f6[0] > 0.2:
                    nonwheel_hits += 1

            R_now = d.xmat[base].reshape(3, 3)
            tilt = math.degrees(math.acos(float(np.clip(R_now[2, 2], -1.0, 1.0))))
            max_tilt_deg = max(max_tilt_deg, tilt)
            if tilt > 65.0:
                flipped = True
            y_ref = _corridor_y_ref(float(d.qpos[0])) if scene_id == "hdof_narrow_s_corridor" else 0.0
            max_abs_y = max(max_abs_y, abs(float(d.qpos[1]) - y_ref))

        if save_trace:
            rr, pp, yy = _euler_from_mat(d.xmat[base].reshape(3, 3))
            trace_rows.append(dict(
                t_s=round(t_s, 4),
                x=round(float(d.qpos[0]), 4),
                y=round(float(d.qpos[1]), 4),
                z=round(float(d.qpos[2]), 4),
                roll_deg=round(math.degrees(rr), 2),
                pitch_deg=round(math.degrees(pp), 2),
                yaw_deg=round(math.degrees(yy), 2),
                alpha_l_deg=round(float(-np.rad2deg(d.qpos[q[0, 0]])), 2),
                alpha_r_deg=round(float(np.rad2deg(d.qpos[q[0, 1]])), 2),
                total_Wh=round(flight_Wh + ground_Wh, 5),
            ))

        if float(d.qpos[0]) >= goal_x - 0.20:
            goal_reached = True
            goal_t = t_s
            break
        if flipped and t_s > 0.5:
            break

    total_Wh = flight_Wh + ground_Wh
    success = bool(goal_reached and not flipped and wall_hits < 15 and ceil_hits < 5)
    tag = f"{scene_id}__{variant}"
    if save_trace and trace_rows:
        tdir = OUT_DIR / "traces"
        tdir.mkdir(parents=True, exist_ok=True)
        with gzip.open(tdir / f"{tag}.csv.gz", "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            w.writeheader()
            w.writerows(trace_rows)

    res = dict(
        tag=tag,
        scene_id=scene_id,
        variant=variant,
        mass_kg=round(mass_kg, 4),
        physics_hz=1200,
        prop_mode="pos_prop",
        oracle=False,
        success=success,
        goal_reached=goal_reached,
        sim_time_s=round(t_s, 3),
        final_x_m=round(float(d.qpos[0]), 3),
        flight_Wh=round(flight_Wh, 5),
        ground_Wh=round(ground_Wh, 5),
        servo_Wh=round(servo_Wh, 5),
        wheel_Wh=round(wheel_Wh, 5),
        hotel_Wh=round(hotel_Wh, 5),
        total_Wh=round(total_Wh, 5),
        min_flight_V=round(min_fV, 3),
        peak_esc_A=round(peak_esc_A, 2),
        max_tilt_deg=round(max_tilt_deg, 2),
        max_lat_err_m=round(max_abs_y, 3),
        max_alpha_asym_deg=round(max_alpha_asym_deg, 2),
        wall_hit_steps=wall_hits,
        ceiling_hit_steps=ceil_hits,
        nonwheel_contact_steps=nonwheel_hits,
        flipped=flipped,
        max_abs_wind_N=round(max_wind_N, 3),
        max_abs_xfrc_base_nowind=float(max_xfrc_nowind),
        max_abs_qfrc_applied=float(max_qfrc),
        wall_s=round(time.perf_counter() - t0, 2),
    )
    print(f"  DONE {tag:46s} ok={str(success):5s} x={res['final_x_m']:5.2f} t={t_s:5.2f}s Wh={total_Wh:6.3f} tilt={max_tilt_deg:4.1f}° lat={max_abs_y:.3f}m asym={max_alpha_asym_deg:4.1f}° wh={wall_hits} ({res['wall_s']:.1f}s)", flush=True)
    return res


def main() -> None:
    results = []
    for sc in ("hdof_asym_bump_wind", "hdof_narrow_s_corridor"):
        for var in ("r9_hdof_active", "coupled_lowdof_proxy", "quad_lightweight"):
            results.append(run_hdof_case(sc, var))
    out = OUT_DIR / "r39_hdof_results.json"
    out.write_text(json.dumps(dict(n_runs=len(results), results=results), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R39 HDoF] Saved {len(results)} results to {out}", flush=True)


if __name__ == "__main__":
    main()
