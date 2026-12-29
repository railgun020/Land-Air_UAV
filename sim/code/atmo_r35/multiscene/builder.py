"""Unified 15-scene MuJoCo builder & 1200 Hz free-base plant for R35 (Plan E).

Covers:
  - wall                    : 24 m inclined wall (wall_0)
  - 8 existing R11 terrains : ramp, hill, roll, ditch, stairs_20, stairs_40, rocks, mixed
  - 6 new R35 obstacles     : curb_80, speed_bumps, ditch_ramp, asym_bump, rocky_ramp,
                              wall_obstacle_approach (chained curb+rocks+apron+wall_0)

Exposes build_multiscene_xml() so downstream render/video tools can construct a
strictly same-source render_model (only adding contype=0, conaffinity=0 visual markers).

STRICT SAFETY:
  - R9 zip and HW2.json SHA256 verified on load.
  - Zero edits to R9/HW2/R11/R34 or sibling atmo_r35 files.
  - d.xfrc_applied[base] and d.qfrc_applied are STRICTLY ZERO outside isolated gust_stress.
"""

from __future__ import annotations

from hashlib import sha256
import math
from typing import Any
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import GEAR, KF, KQ, KT, RM, SIDE, SPIN, STATIONS
from atmo_r11.scene import fields as r11_fields
from atmo_r34.plant import (
    DT_SUB,
    PROP_MAX_RAD_S,
    PROP_MODES,
    WHEEL_MAX_RAD_S,
    _euler_from_mat,
    _quat_back,
    _quat_from_ry,
)
from atmo_r34.scene import (
    CONFIG_SHA,
    DIGEST,
    HW,
    SNAP,
    SOURCE,
    WALL_HALF_LEN,
    WALL_HALF_THICK,
    WALL_HALF_WIDTH,
    WALL_ORIGIN,
    _reweight,
    wall_frame,
)
from atmo_r35.dr.config import DRConfig, sample_dr_params
from atmo_r35.obstacles import (
    ALL_GROUND_SCENES,
    EXISTING_GROUND_SCENES,
    OBSTACLE_SCENES,
    OBSTACLE_SPECS,
    attach_obstacle,
    get_obstacle_spec,
    obstacle_wall_origin,
)

SCENES: tuple[str, ...] = ("wall",) + ALL_GROUND_SCENES

_R9_CACHE: tuple[str, dict[str, bytes]] | None = None


def _load_r9_xml_and_assets() -> tuple[ET.Element, dict[str, bytes]]:
    global _R9_CACHE
    if _R9_CACHE is None:
        raw_zip = SOURCE.read_bytes()
        if sha256(raw_zip).hexdigest() != DIGEST:
            raise ValueError("R9 source archive SHA256 mismatch")
        if sha256(SNAP.read_bytes()).hexdigest() != CONFIG_SHA:
            raise ValueError("HW2.json SHA256 mismatch")
        with ZipFile(SOURCE) as z:
            xml_text = z.read("model.xml").decode("utf-8")
            root = ET.fromstring(xml_text)
            assets = {g.get("file"): z.read(g.get("file")) for g in root.findall("asset/mesh")}
        _R9_CACHE = (xml_text, assets)
    xml_text, assets = _R9_CACHE
    return ET.fromstring(xml_text), dict(assets)


SCENE_SPECS: dict[str, dict[str, Any]] = {
    "wall": dict(
        source="atmo_r34/scene.py wall_0 (24 m)",
        x_goal_m=None,
        timeout_s=12.0,
        ground_x0_m=2.60,
        max_slope_deg=None,
        note="10 s straight-climb window [2.0, 12.0] s",
    ),
    "ramp": dict(
        source="atmo_r11/scene/fields.py PROFILES['ramp']",
        x_goal_m=10.6,
        timeout_s=24.0,
        ground_x0_m=0.80,
        max_slope_deg=14.04,
        note="Up/flat/down ramp x=[2.0, 10.0] m, peak z=0.75 m",
    ),
    "hill": dict(
        source="atmo_r11/scene/fields.py PROFILES['hill']",
        x_goal_m=10.6,
        timeout_s=26.0,
        ground_x0_m=0.80,
        max_slope_deg=20.14,
        note="Convex hill x=[2.0, 10.0] m, actual peak z=1.10 m",
    ),
    "roll": dict(
        source="atmo_r11/scene/fields.py PROFILES['roll']",
        x_goal_m=8.6,
        timeout_s=22.0,
        ground_x0_m=0.80,
        max_slope_deg=7.97,
        note="3-wave undulating profile x=[2.0, 8.0] m",
    ),
    "ditch": dict(
        source="atmo_r11/scene/fields.py PROFILES['ditch']",
        x_goal_m=9.8,
        timeout_s=24.0,
        ground_x0_m=0.80,
        max_slope_deg=11.31,
        note="R11 'ditch' fixture (ramp-up/1.2m gap/ramp-down x=[2.0, 9.2] m)",
    ),
    "stairs_20": dict(
        source="atmo_r11/scene/fields.py RISE['stairs_20']",
        x_goal_m=6.6,
        timeout_s=20.0,
        ground_x0_m=0.80,
        max_slope_deg=None,
        note="8 steps (20 mm rise, peak 80 mm) x=[2.0, 6.0] m",
    ),
    "stairs_40": dict(
        source="atmo_r11/scene/fields.py RISE['stairs_40']",
        x_goal_m=6.6,
        timeout_s=22.0,
        ground_x0_m=0.80,
        max_slope_deg=None,
        note="8 steps (40 mm rise, peak 160 mm) x=[2.0, 6.0] m",
    ),
    "rocks": dict(
        source="atmo_r11/scene/fields.py 'rocks'",
        x_goal_m=6.0,
        timeout_s=22.0,
        ground_x0_m=0.80,
        max_slope_deg=None,
        note="6 staggered sphere boulders r=0.12..0.23 m x=[2.0, 5.2] m",
    ),
    "mixed": dict(
        source="atmo_r11/scene/fields.py 'mixed'",
        x_goal_m=10.3,
        timeout_s=26.0,
        ground_x0_m=0.80,
        max_slope_deg=7.97,
        note="roll profile + 2 sphere boulders at x=8.75, 9.50 m",
    ),
}
for _sc in OBSTACLE_SCENES:
    SCENE_SPECS[_sc] = get_obstacle_spec(_sc)


def build_multiscene_xml(
    scene: str,
    dr: DRConfig | None = None,
    theta_deg: float | None = None,
) -> tuple[str, dict[str, bytes], str, DRConfig]:
    """Generate the verified R9/HW2 MuJoCo XML + mesh assets for any of the 15 scenes.

    Downstream video rendering MUST derive render_model from this exact returned XML
    (adding only contype=0, conaffinity=0 visual markers and offscreen visual settings).
    """
    if scene not in SCENES:
        raise ValueError(f"Unknown scene {scene!r}, expected one of {SCENES}")
    if dr is None:
        dr = sample_dr_params("nominal", seed=0, scene=scene)
    if theta_deg is None:
        theta_deg = float(OBSTACLE_SPECS[scene].get("theta_deg_default", 20.0)) if scene in OBSTACLE_SPECS else 20.0

    xml, assets = _load_r9_xml_and_assets()

    for g in xml.findall("worldbody/body//geom"):
        if g.get("type") == "mesh" and not g.get("name", "").startswith("wheel_"):
            g.attrib.update(contype="2", conaffinity="1")

    hv = HW["variables"]
    reweight_pts: list[tuple[float, list[float]]] = [
        (-0.60, [0.04, 0.0, -0.01]),
        (-0.20, [-0.09, 0.0, -0.01]),
        (0.75, list(hv["flight_pos_m"])),
        (float(hv["ground_mass_kg"]), list(hv["ground_pos_m"])),
        (float(hv["payload_kg"]), [0.0, 0.0, 0.04]),
    ]
    _reweight(xml, "base", reweight_pts)
    for s in STATIONS:
        at = xml.find(f".//body[@name='prop_{s}']").get("pos")
        _reweight(xml, "swing_" + s, [(0.200 - 0.180, list(map(float, at.split())))])

    if any(abs(c) > 1e-12 for c in dr.com_offset_m):
        base_in = xml.find(".//body[@name='base']/inertial")
        c_old = np.array(list(map(float, base_in.get("pos").split())))
        c_new = c_old + np.asarray(dr.com_offset_m, dtype=float)
        base_in.set("pos", " ".join(map(str, c_new)))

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
    if scene == "wall":
        eff_theta = float(np.clip(theta_deg + dr.theta_jitter_deg, 1.0, 89.0))
        _, _, center, ry = wall_frame(eff_theta)
        ET.SubElement(
            world,
            "geom",
            name="wall_0",
            type="box",
            pos=f"{center[0]:.9f} {center[1]:.9f} {center[2]:.9f}",
            size=f"{WALL_HALF_LEN:g} {WALL_HALF_WIDTH:g} {WALL_HALF_THICK:g}",
            euler=f"0 {ry:.9f} 0",
            rgba=".51 .61 .69 1",
            contype="1",
            conaffinity="2",
            friction="1 .005 .0001",
            solref=".008 1",
            solimp=".9 .95 .001",
            priority="0",
        )
    elif scene in OBSTACLE_SCENES:
        eff_theta = float(np.clip(theta_deg + (dr.theta_jitter_deg if scene == "wall_obstacle_approach" else 0.0), 1.0, 89.0))
        attach_obstacle(world, scene, wall_theta_deg=(eff_theta if scene == "wall_obstacle_approach" else None))
    else:
        r11_fields.attach(world, scene)

    text = ET.tostring(xml, encoding="unicode")
    return text, assets, sha256(text.encode("utf-8")).hexdigest(), dr


def build_multiscene_model(
    scene: str,
    dr: DRConfig | None = None,
    theta_deg: float | None = None,
) -> tuple[mj.MjModel, str, DRConfig]:
    """Build a verified R9/HW2 MuJoCo model for any of the 15 scenes with optional DR."""
    text, assets, xml_sha, dr = build_multiscene_xml(scene, dr=dr, theta_deg=theta_deg)
    model = mj.MjModel.from_xml_string(text, assets)
    assert model.nu == 16 and model.nq == 27
    assert abs(model.opt.timestep * 24.0 - 0.02) < 1e-10
    hv = HW["variables"]
    expected_nom = 6.7308 - 0.8 + float(hv["ground_mass_kg"]) + float(hv["payload_kg"])
    assert abs(model.body_mass.sum() - expected_nom) < 1e-6

    model.body_mass[:] *= float(dr.mass_scale)
    model.body_inertia[:] *= float(dr.inertia_scale)
    model.geom_friction[:, 0] *= float(dr.mu_scale)
    model.geom_friction[:, 1] *= float(dr.mu_torsion_scale)

    # Preserve per-geom friction overrides (e.g. speed_bumps=0.85, asym_bump=0.92, rocky_ramp=0.78)
    # Apply DR contact softness ONLY when DR differs from nominal defaults or explicitly non-nominal
    if dr.level != "nominal":
        env_mask = model.geom_bodyid == 0
        model.geom_solref[env_mask, 0] = float(dr.solref_timeconst)
        model.geom_solref[env_mask, 1] = float(dr.solref_dampratio)
        model.geom_solimp[env_mask, 0] = float(dr.solimp_dmin)
        model.geom_solimp[env_mask, 1] = float(dr.solimp_dmax)
        model.geom_solimp[env_mask, 2] = float(dr.solimp_width)

    mj.mj_setConst(model, mj.MjData(model))
    return model, xml_sha, dr


class MultiScenePlant:
    """1200 Hz free-base MuJoCo plant for wall, 8 R11 terrains, and 6 R35 obstacles."""

    def __init__(
        self,
        scene: str,
        dr: DRConfig,
        *,
        theta_deg: float | None = None,
        prop_mode: str = "wheel_only",
        orientation: str = "belly",
        eta_rev: float = 0.70,
        alpha_init_deg: tuple[float, float] = (90.0, 90.0),
        init_prop_rad_s: tuple[float, float, float, float] | float = 0.0,
        along_m: float = 2.0,
        ground_start: bool | None = None,
        ground_x0_m: float | None = None,
    ):
        if prop_mode not in PROP_MODES:
            raise ValueError(f"Invalid prop_mode {prop_mode!r}")
        if orientation not in ("belly", "back"):
            raise ValueError(f"Invalid orientation {orientation!r}")

        self.scene = scene
        self.dr = dr
        if theta_deg is None:
            theta_deg = float(OBSTACLE_SPECS[scene].get("theta_deg_default", 20.0)) if scene in OBSTACLE_SPECS else 20.0
        self.theta_deg_nom = float(theta_deg)
        has_wall = scene in ("wall", "wall_obstacle_approach")
        self.theta_deg = float(np.clip(theta_deg + (dr.theta_jitter_deg if has_wall else 0.0), 1.0, 89.0))
        self.prop_mode = prop_mode
        self.research_reversible = prop_mode == "rev_prop"
        self.orientation = orientation
        self.eta_rev = float(eta_rev) if self.research_reversible else 0.0

        self.alpha_init_deg = (
            float(np.clip(alpha_init_deg[0] + dr.init_alpha_jitter_deg, 25.0 if orientation == "belly" else 0.0, 90.0 if orientation == "belly" else 24.5)),
            float(np.clip(alpha_init_deg[1] + dr.init_alpha_jitter_deg, 25.0 if orientation == "belly" else 0.0, 90.0 if orientation == "belly" else 24.5)),
        )
        if np.ndim(init_prop_rad_s) == 0:
            w0 = np.full(4, float(init_prop_rad_s), dtype=float)
        else:
            w0 = np.asarray(init_prop_rad_s, dtype=float).copy()
        self.init_prop_rad_s = w0 * (1.0 + dr.init_prop_jitter_frac)
        self.along_m = float(along_m + (dr.init_along_jitter_m if scene == "wall" else 0.0))

        self.ground_start = (scene != "wall") if ground_start is None else bool(ground_start)
        default_x0 = float(SCENE_SPECS[scene]["ground_x0_m"])
        self.ground_x0_m = float((default_x0 if ground_x0_m is None else ground_x0_m) + (dr.init_along_jitter_m if self.ground_start else 0.0))

        self.model, self.xml_sha256, _ = build_multiscene_model(scene, dr, theta_deg=theta_deg)
        m = self.model
        self.data = mj.MjData(m)
        self.T, self.N, self.wall_center, self.wall_ry = wall_frame(self.theta_deg)
        wo = obstacle_wall_origin(scene)
        self.wall_origin = np.array(wo, dtype=float) if wo is not None else WALL_ORIGIN.copy()

        self.base = m.body("base").id
        self.floor_id = m.geom("floor").id
        self.wall_id = m.geom("wall_0").id if has_wall else -1
        self.wheel_geom_ids = [m.geom("wheel_geom_" + s).id for s in STATIONS]
        self.wheels = {gid: i for i, gid in enumerate(self.wheel_geom_ids)}
        self.props = np.array([m.body("prop_" + s).id for s in STATIONS])
        self.labels = [m.geom(i).name for i in range(m.ngeom)]
        self.robot = m.geom_bodyid != 0

        ids = np.array([[m.joint(name + "_" + s).id for s in STATIONS] for name in ("tilt", "swing", "wheel", "prop")])
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]

        self._motor_scale = float(dr.thrust_scale) * np.asarray(dr.motor_thrust_scale, dtype=float)
        self._wheel_scale = float(dr.wheel_torque_scale) * np.asarray(dr.wheel_mismatch, dtype=float)
        self._servo_lag_s = float(dr.servo_lag_s)
        self._tilt_filt = np.zeros(4, dtype=float)
        self._swing_filt = np.zeros(4, dtype=float)

        self.reset()

    def _wheel_gaps(self, normal: np.ndarray, origin: np.ndarray) -> np.ndarray:
        d, m = self.data, self.model
        ids = self.wheel_geom_ids
        axes = d.geom_xmat[ids, 2::3]
        a = axes @ normal
        ext = m.geom_size[ids, 0] * np.sqrt(np.maximum(0.0, 1.0 - a * a)) + m.geom_size[ids, 1] * np.abs(a)
        return (d.geom_xpos[ids] - origin) @ normal - ext

    def _orientation_quat(self, gamma_rad: float, yaw_rad: float = 0.0) -> np.ndarray:
        th = math.radians(self.theta_deg)
        q = _quat_from_ry(-th + gamma_rad) if self.orientation == "belly" else _quat_back(th, gamma_rad)
        if abs(yaw_rad) > 1e-12:
            h = 0.5 * yaw_rad
            qz = np.array([math.cos(h), self.N[0] * math.sin(h), self.N[1] * math.sin(h), self.N[2] * math.sin(h)])
            w1, x1, y1, z1 = qz
            w2, x2, y2, z2 = q
            q = np.array([
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ])
        return q

    def _solve_wall_pose(self, af: float, ar: float) -> tuple[float, float, np.ndarray]:
        m, d = self.model, self.data
        base_alpha = np.array([af, af, ar, ar], dtype=float)
        d.qpos[self.q[1]] = 0.0
        d.qvel[:] = 0.0

        def eval_gap(gamma: float, alpha_deg: np.ndarray) -> np.ndarray:
            d.qpos[self.q[0]] = -SIDE * np.deg2rad(alpha_deg)
            d.qpos[:3] = self.wall_origin + self.along_m * self.T + 0.35 * self.N
            d.qpos[3:7] = self._orientation_quat(gamma)
            mj.mj_forward(m, d)
            return self._wheel_gaps(self.N, self.wall_origin)

        g_lo, g_hi = -0.35, 0.35
        d_lo = float(np.mean(eval_gap(g_lo, base_alpha)[:2]) - np.mean(eval_gap(g_lo, base_alpha)[2:]))
        d_hi = float(np.mean(eval_gap(g_hi, base_alpha)[:2]) - np.mean(eval_gap(g_hi, base_alpha)[2:]))
        gamma = 0.0
        if d_lo * d_hi <= 0.0:
            for _ in range(32):
                gamma = 0.5 * (g_lo + g_hi)
                gaps = eval_gap(gamma, base_alpha)
                diff = float(np.mean(gaps[:2]) - np.mean(gaps[2:]))
                if abs(diff) < 1e-8:
                    break
                if diff * d_lo > 0.0:
                    g_lo, d_lo = gamma, diff
                else:
                    g_hi, d_hi = gamma, diff

        trim = base_alpha.copy()
        for _ in range(18):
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
        return 0.35 - float(np.max(gaps)) - 4.0e-5, gamma, trim

    def _solve_ground_pose(self, alpha_deg: float = 90.0) -> tuple[float, np.ndarray]:
        m, d = self.model, self.data
        up = np.array([0.0, 0.0, 1.0])
        org = np.zeros(3)
        d.qpos[:3] = [self.ground_x0_m, self.dr.init_y_jitter_m, 0.45]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.q[1]] = 0.0
        d.qvel[:] = 0.0
        trim = np.full(4, float(alpha_deg), dtype=float)
        for _ in range(15):
            d.qpos[self.q[0]] = -SIDE * np.deg2rad(trim)
            mj.mj_forward(m, d)
            gaps = self._wheel_gaps(up, org)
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
                dg[k] = (self._wheel_gaps(up, org)[k] - gaps[k]) / step_d
                if abs(dg[k]) < 1e-5:
                    dg[k] = 1e-5
            trim = np.clip(trim + 0.8 * np.clip(-err / dg, -0.5, 0.5), 5.0, 90.0)
        d.qpos[self.q[0]] = -SIDE * np.deg2rad(trim)
        mj.mj_forward(m, d)
        gaps = self._wheel_gaps(up, org)
        return 0.45 - float(np.max(gaps)) - 4.0e-5, trim

    def reset(self) -> None:
        m, d = self.model, self.data
        dr = self.dr
        self.power = {
            name: dict(
                soc=float(getattr(dr, name + "_soc")),
                V=12.8 + 4.0 * float(getattr(dr, name + "_soc")),
                A=0.0,
                W=0.0,
                Wh=0.0,
                Ah=0.0,
                peak_A=0.0,
                min_V=12.8 + 4.0 * float(getattr(dr, name + "_soc")),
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
        self.bus_collapse = False
        self.esc_overcurrent = False
        self.motor_overcurrent = False
        self.nonwheel_events = 0
        self.ground_events = 0
        self.first_nonwheel = None
        self.first_ground = None
        self.max_gust_N = 0.0
        self.last_gust_vec = np.zeros(3)
        self.max_abs_xfrc_base = 0.0
        self.max_abs_qfrc_applied = 0.0

        mj.mj_resetData(m, d)
        yaw_rad = math.radians(dr.init_yaw_jitter_deg)
        if self.ground_start:
            z_init, trim = self._solve_ground_pose(90.0)
            d.qpos[:3] = [self.ground_x0_m, dr.init_y_jitter_m, z_init]
            h = 0.5 * yaw_rad
            d.qpos[3:7] = [math.cos(h), 0.0, 0.0, math.sin(h)]
            self.init_gamma_deg = 0.0
            tilt_rad = -SIDE * np.deg2rad(trim)
            w0 = np.zeros(4)
            ctrl_w = np.zeros(4)
        else:
            af, ar = self.alpha_init_deg
            dist_N, gamma_rad, trim = self._solve_wall_pose(af, ar)
            self.init_gamma_deg = math.degrees(gamma_rad)
            d.qpos[:3] = self.wall_origin + self.along_m * self.T + dist_N * self.N + np.array([0.0, dr.init_y_jitter_m, 0.0])
            d.qpos[3:7] = self._orientation_quat(gamma_rad, yaw_rad=yaw_rad)
            tilt_rad = -SIDE * np.deg2rad(trim)
            if self.prop_mode == "wheel_only":
                w0 = np.zeros(4)
                ctrl_w = np.zeros(4)
            elif self.prop_mode == "pos_prop":
                w0 = np.clip(self.init_prop_rad_s, 0.0, PROP_MAX_RAD_S)
                f0 = KF * w0 * w0 * self._motor_scale
                f0[w0 < 1.0] = 0.0
                ctrl_w = np.clip(np.where(w0 >= 1.0, w0 + (f0 * KQ) / 0.009, 0.0), 0.0, PROP_MAX_RAD_S)
            else:
                w0 = np.clip(self.init_prop_rad_s, -PROP_MAX_RAD_S, PROP_MAX_RAD_S)
                f0 = KF * w0 * np.abs(w0) * np.where(w0 < 0.0, self.eta_rev, 1.0) * self._motor_scale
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

        self._tilt_filt = tilt_rad.copy()
        self._swing_filt = np.zeros(4, dtype=float)
        self.steps = 0
        self.t_s = 0.0
        self._sf_accum_w = np.zeros(3, dtype=float)
        self._sf_count = 0

        mj.mj_forward(m, d)
        self._aero()
        self._limits()
        mj.mj_forward(m, d)
        self._contacts(record_events=False)

        self.pos0 = d.qpos[:3].copy()
        self.s_T0 = float(np.dot(self.pos0 - self.wall_origin, self.T))
        self.com0 = d.subtree_com[self.base].copy()
        self._last_vel_w = d.qvel[:3].copy()

    def _aero(self) -> None:
        d = self.data
        qfrc_abs = float(np.max(np.abs(d.qfrc_applied)))
        self.max_abs_qfrc_applied = max(self.max_abs_qfrc_applied, qfrc_abs)
        assert qfrc_abs == 0.0, "forbidden qfrc_applied"
        if self.dr.gust_enabled:
            fg = self.dr.gust_force_at(self.t_s)
            d.xfrc_applied[self.base, :3] = fg
            d.xfrc_applied[self.base, 3:] = 0.0
            self.last_gust_vec = fg
            self.max_gust_N = max(self.max_gust_N, float(np.linalg.norm(fg)))
            self.max_abs_xfrc_base = max(self.max_abs_xfrc_base, float(np.max(np.abs(d.xfrc_applied[self.base]))))
        else:
            d.xfrc_applied[self.base, :] = 0.0
            xfrc_b = float(np.max(np.abs(d.xfrc_applied[self.base])))
            self.max_abs_xfrc_base = max(self.max_abs_xfrc_base, xfrc_b)
            assert xfrc_b == 0.0, "forbidden xfrc_applied on base"

        w = d.qvel[self.v[3]] * SPIN
        if self.prop_mode == "wheel_only":
            f = np.zeros(4)
        elif self.prop_mode == "pos_prop":
            f = KF * w * w * self._motor_scale
            f[w < 1.0] = 0.0
        else:
            f = KF * w * np.abs(w) * np.where(w < 0.0, self.eta_rev, 1.0) * self._motor_scale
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

        if self.prop_mode == "wheel_only" or f["soc"] <= 0.0:
            self.idle_A = np.zeros(4)
            cap = np.zeros(4)
        elif self.prop_mode == "pos_prop":
            self.idle_A = np.minimum(2.0, np.maximum(0.0, vel[3] * SPIN / 460.0))
            ocv = 12.8 + 4.0 * f["soc"]
            R = self.dr.flight_r_ohm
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
        else:
            self.idle_A = np.minimum(2.0, np.abs(vel[3]) / 460.0)
            ocv = 12.8 + 4.0 * f["soc"]
            R = self.dr.flight_r_ohm
            request = np.minimum(65.0, self.idle_A + np.abs(d.ctrl[3::4] - vel[3]) * 0.009 / KT)
            hi, lo = ocv, ocv * 0.5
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
        wheel_base = np.minimum(0.0392 * V / 7.4, 0.147 * np.maximum(0.0, V / 7.4 - w / 52.36)) * GEAR * 0.82
        wheel = wheel_base * self._wheel_scale
        v12 = min(12.0, 0.94 * g["V"]) / 12.0 if g["soc"] > 0.0 else 0.0
        t = np.minimum(6.0 * v12, 9.0 * np.maximum(0.0, v12 - np.abs(vel[0]) / 6.0)) * self.dr.servo_torque_scale
        s = np.minimum(1.569 * v12, 4.903 * np.maximum(0.0, v12 - np.abs(vel[1]) / 7.874)) * self.dr.servo_torque_scale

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
            self.peak_motor_A = max(self.peak_motor_A, max_m)
            if self.research_reversible and max_m > 65.0001:
                self.motor_overcurrent = True
            p = (KT * np.abs(self.drive_vel[3]) * self.motor_A + RM * self.motor_A**2) / 0.965
            p_flight = float(p.sum())

        a = np.abs(tau[:3])
        mech = np.maximum(0.0, tau[:3] * self.drive_vel[:3])
        ground = self.dr.hotel_W + float(mech.sum() / 0.70 + 2.0 * a[0].sum() + 3.0 * a[1].sum() + 4.0 * a[2].sum()) / 0.9
        for name, P, Ah in (("flight", p_flight, 10.0), ("ground", ground, 4.0)):
            bus = self.power[name]
            ocv = 12.8 + 4.0 * bus["soc"]
            R = getattr(self.dr, name + "_r_ohm")
            disc = ocv**2 - 4.0 * R * P
            if disc < 0.0:
                self.bus_collapse = True
                raise FloatingPointError(name + " bus collapse")
            V = 0.5 * (ocv + math.sqrt(disc))
            A = P / V if bus["soc"] > 0.0 else 0.0
            if name == "flight":
                self.esc_A = p / V if V > 0.0 else np.zeros(4)
                self.peak_esc_A = np.maximum(self.peak_esc_A, self.esc_A)
                if float(np.max(self.esc_A)) > 80.000001:
                    self.esc_overcurrent = True
            dq = A / 4320000.0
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

    def _contacts(self, record_events: bool = True) -> None:
        d, m = self.data, self.model
        self.load.fill(0.0)
        self.wall_load.fill(0.0)
        self.touch[:] = False
        f6 = np.empty(6)
        for j in range(d.ncon):
            c = d.contact[j]
            a, b = int(c.geom1), int(c.geom2)
            if not self.robot[a]:
                a, b = b, a
            mj.mj_contactForce(m, d, j, f6)
            is_wheel = a in self.wheels
            if is_wheel:
                wi = self.wheels[a]
                self.touch[wi] = True
                self.load[wi] += f6[0]
                if self.wall_id >= 0 and b == self.wall_id:
                    self.wall_load[wi] += f6[0]
            if b == self.floor_id and record_events:
                self.ground_events += 1
                if self.first_ground is None:
                    self.first_ground = dict(step=self.steps, t_s=self.t_s, geom=self.labels[a])
            if not is_wheel and record_events:
                self.nonwheel_events += 1
                if self.first_nonwheel is None:
                    self.first_nonwheel = dict(step=self.steps, t_s=self.t_s, geom_a=self.labels[a], geom_b=self.labels[b])

    def apply_command(self, tilt_deg, swing_deg, wheel_rad_s, prop_rad_s) -> None:
        d = self.data
        t_tgt = -SIDE * np.deg2rad(np.asarray(tilt_deg, dtype=float))
        s_tgt = np.deg2rad(np.asarray(swing_deg, dtype=float))
        if self._servo_lag_s > 1e-6:
            alpha = DT_SUB / (self._servo_lag_s + DT_SUB)
            self._tilt_filt += alpha * (t_tgt - self._tilt_filt)
            self._swing_filt += alpha * (s_tgt - self._swing_filt)
        else:
            self._tilt_filt = t_tgt
            self._swing_filt = s_tgt
        d.ctrl[::4] = self._tilt_filt
        d.ctrl[1::4] = self._swing_filt
        d.ctrl[2::4] = np.clip(SIDE * np.asarray(wheel_rad_s, dtype=float), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        if self.prop_mode == "wheel_only":
            d.ctrl[3::4] = 0.0
        elif self.prop_mode == "pos_prop":
            d.ctrl[3::4] = SPIN * np.clip(np.asarray(prop_rad_s, dtype=float), 0.0, PROP_MAX_RAD_S)
        else:
            d.ctrl[3::4] = SPIN * np.clip(np.asarray(prop_rad_s, dtype=float), -PROP_MAX_RAD_S, PROP_MAX_RAD_S)

    def step_substep(self) -> None:
        m, d = self.model, self.data
        v_prev = self._last_vel_w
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
        return head_err_deg, float(np.degrees(np.arccos(np.min(dots))))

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

    def truth_audit(self) -> dict[str, Any]:
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)
        roll, pitch, yaw = _euler_from_mat(R)
        pos = d.qpos[:3]
        vel = d.qvel[:3]
        com = d.subtree_com[self.base]
        head_err, roll_err = self.attitude_errors() if self.wall_id >= 0 else (0.0, 0.0)
        return dict(
            t_s=self.t_s,
            x=float(pos[0]),
            y=float(pos[1]),
            z=float(pos[2]),
            s_T=float(np.dot(pos - self.wall_origin, self.T)),
            s_com=float(np.dot(com - self.wall_origin, self.T)),
            z_com=float(com[2]),
            v_T=float(np.dot(vel, self.T)),
            v_N=float(np.dot(vel, self.N)),
            vx=float(vel[0]),
            roll_deg=math.degrees(roll),
            pitch_deg=math.degrees(pitch),
            yaw_deg=math.degrees(yaw),
            head_err_deg=head_err,
            roll_err_deg=roll_err,
            wall_loads=self.wall_load.tolist(),
            wheel_loads=self.load.tolist(),
            ground_contact=(self.ground_events > 0),
            nonwheel_contact=(self.nonwheel_events > 0),
            flight_V=float(self.power["flight"]["V"]),
            flight_A=float(self.power["flight"]["A"]),
            flight_Wh=float(self.power["flight"]["Wh"]),
            ground_V=float(self.power["ground"]["V"]),
            ground_A=float(self.power["ground"]["A"]),
            ground_Wh=float(self.power["ground"]["Wh"]),
            max_motor_A=float(np.max(self.motor_A)),
            max_esc_A=float(np.max(self.esc_A)),
            thrust_N=self.force.tolist(),
            gust_N=self.last_gust_vec.tolist(),
            max_abs_xfrc_base=float(self.max_abs_xfrc_base),
            max_abs_qfrc_applied=float(self.max_abs_qfrc_applied),
        )
