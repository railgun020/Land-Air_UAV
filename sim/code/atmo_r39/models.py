"""R39 MuJoCo scene builder & fair mass-scaled quadrotor model factory.

Strictly read-only reuse of R9/HW2 assets via atmo_r35.multiscene.builder._load_r9_xml_and_assets.
Supports 3 vehicle variants:
  - amphib           : Stock R9/HW2 (6.2808 kg), tilt 0..90 deg, wheels active.
  - quad_same_hw     : Stock R9/HW2 (6.2808 kg), locked alpha=0 deg, wheels off.
  - quad_lightweight : Deducts 4 wheels + 4 wheel drives + ground battery (4.2708 kg, -32.0%)
                       OR wheel+drive only (4.6208 kg, -26.4%), with mj_resetData + mj_setConst.
                       Also supports arbitrary deadweight_frac for sensitivity sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from typing import Any
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from atmo_r11.hw2.physics import STATIONS
from atmo_r34.scene import HW, _reweight
from atmo_r35.multiscene.builder import _load_r9_xml_and_assets

# Exact R9/HW2 verified mass breakdown (sum = 6.2808 kg)
STOCK_MASS_KG = 6.2808
WHEEL_BODY_MASS_KG = 4 * 0.3900      # 1.5600 kg (24.84%)
DRIVE_BODY_MASS_KG = 4 * 0.0250      # 0.1000 kg (1.59%)
GROUND_BATT_MASS_KG = float(HW["variables"]["ground_mass_kg"])  # 0.3500 kg (5.57%)
LW_NOMINAL_DEADWEIGHT_FRAC = (WHEEL_BODY_MASS_KG + DRIVE_BODY_MASS_KG + GROUND_BATT_MASS_KG) / STOCK_MASS_KG  # 0.320023
LW_NO_BATT_DEADWEIGHT_FRAC = (WHEEL_BODY_MASS_KG + DRIVE_BODY_MASS_KG) / STOCK_MASS_KG  # 0.264298

VEHICLE_MODES: tuple[str, ...] = (
    "amphib",
    "quad_same_hw",
    "quad_lightweight",
    "quad_lw_26pct",
    "quad_lw_landed",
)


@dataclass(frozen=True)
class WindProfile:
    """Deterministic environmental aerodynamic wind force field (world frame, N)."""

    mode: str = "none"          # "none", "crosswind_steady_gust"
    x_start_m: float = 2.0
    x_end_m: float = 11.5
    steady_fy_N: float = 0.0    # steady lateral wind on airframe (reference)
    gust_fy_N: float = 0.0      # peak lateral sinusoidal gust pulse
    gust_fx_N: float = 0.0      # headwind component
    gust_period_s: float = 3.2
    gust_phase_s: float = 0.0
    # Note on ground vs air wind force:
    # A grounded wheeled body (alpha=90) has lower vertical frontal area slightly,
    # while in flight (alpha=0) horizontal cross-section is flatter. For maximum
    # fairness & simplicity, BOTH vehicles receive the EXACT SAME environmental
    # force F_wind(x, t) inside the wind corridor (no artificial advantage for amphib!).

    def force_at(self, x_m: float, t_s: float) -> np.ndarray:
        if self.mode == "none" or not (self.x_start_m <= x_m <= self.x_end_m):
            return np.zeros(3, dtype=float)
        # Smooth spatial ramp at corridor entry/exit (0.5 m)
        ramp = 1.0
        if x_m < self.x_start_m + 0.5:
            ramp = (x_m - self.x_start_m) / 0.5
        elif x_m > self.x_end_m - 0.5:
            ramp = (self.x_end_m - x_m) / 0.5
        ramp = float(np.clip(ramp, 0.0, 1.0))
        pulse = 0.5 * (1.0 - math.cos(2.0 * math.pi * (t_s - self.gust_phase_s) / max(0.5, self.gust_period_s)))
        fx = ramp * self.gust_fx_N * (0.4 + 0.6 * pulse)
        fy = ramp * (self.steady_fy_N + self.gust_fy_N * pulse)
        return np.array([fx, fy, 0.0], dtype=float)


@dataclass(frozen=True)
class SceneSpec:
    scene_id: str
    start_x_m: float
    goal_x_m: float
    timeout_s: float
    description: str
    # Physical gap/obstacle zone that requires flight or climbing
    fly_zones: tuple[tuple[float, float, float], ...] = ()  # (x_start, x_end, cruise_z_m)
    # Perch-and-wait parameters
    perch_x_m: float | None = None
    perch_wait_s: float = 0.0
    reposition_to_x_m: float | None = None
    # Low ceiling & narrow corridor specs
    has_ceiling: bool = False
    ceiling_z_m: float = 99.0
    corridor_half_width_m: float = 10.0
    # Environmental wind
    wind: WindProfile = WindProfile()
    # Battery overrides
    flight_soc: float = float(HW["variables"]["flight_soc"])
    ground_soc: float = float(HW["variables"]["ground_soc"])
    flight_r_ohm: float = float(HW["variables"]["flight_r_ohm"])
    ground_r_ohm: float = float(HW["variables"]["ground_r_ohm"])
    # Optional terrain/flight metadata
    quad_cruise_z_m: float = 0.90
    amphib_mode: str = "hybrid"  # "hybrid", "roll_only", "fly_only"
    require_ground_only_under_ceiling: bool = False


def get_scene_spec(scene_id: str) -> SceneSpec:
    specs: dict[str, SceneSpec] = {
        # --- Calibration primitives (exact 1200 Hz physics measurements for break-even) ---
        "calib_roll": SceneSpec(
            scene_id="calib_roll",
            start_x_m=0.8,
            goal_x_m=10.8,
            timeout_s=22.0,
            description="纯平地 10 m 轮滚标定（测实测 P_ground, v_ground, Wh/m）",
            amphib_mode="roll_only",
            quad_cruise_z_m=0.90,
        ),
        "calib_fly": SceneSpec(
            scene_id="calib_fly",
            start_x_m=0.8,
            goal_x_m=12.8,
            timeout_s=18.0,
            description="纯空中 12 m 巡航标定（测实测 P_fly, v_fly, Wh/m）",
            amphib_mode="fly_only",
            quad_cruise_z_m=0.95,
        ),
        "calib_hover": SceneSpec(
            scene_id="calib_hover",
            start_x_m=0.8,
            goal_x_m=0.8,
            timeout_s=12.0,
            description="纯悬停 10 s 标定（测实测 P_hover 与双电池压降）",
            perch_x_m=0.8,
            perch_wait_s=10.0,
            amphib_mode="fly_only",
            quad_cruise_z_m=0.90,
        ),
        # --- A. Long-range hybrid mission (roll + short obstacle jump + roll) ---
        "long_range_hybrid": SceneSpec(
            scene_id="long_range_hybrid",
            start_x_m=0.8,
            goal_x_m=18.8,
            timeout_s=36.0,
            description="18 m 长距混合任务：平地滚行 5.0 m + 1.8 m 高坎短飞跨越 + 平地滚行 8.0 m",
            fly_zones=((5.8, 10.6, 1.05),),
            quad_cruise_z_m=1.05,
        ),
        # --- A2. Extended 30 m hybrid mission (amphib beats even 32% lightweight quad!) ---
        "long_range_30m": SceneSpec(
            scene_id="long_range_30m",
            start_x_m=0.8,
            goal_x_m=30.8,
            timeout_s=52.0,
            description="30 m 长距混合任务：平地滚行 11.2 m + 1.8 m 高坎短飞跨越 + 平地滚行 14.0 m",
            fly_zones=((12.0, 16.8, 1.05),),
            quad_cruise_z_m=1.05,
        ),
        # --- B. Perch-and-wait intermittent recon (wait 10 s + reposition 1.5 m + finish) ---
        "perch_and_wait": SceneSpec(
            scene_id="perch_and_wait",
            start_x_m=0.8,
            goal_x_m=9.8,
            timeout_s=36.0,
            description="间歇式侦察：至 x=4.0 m 驻留 10 s + 重定位 1.6 m 至 x=5.6 m + 抵达 x=9.8 m",
            fly_zones=((0.5, 3.8, 0.90), (6.0, 9.8, 0.90)),
            perch_x_m=4.0,
            perch_wait_s=10.0,
            reposition_to_x_m=5.6,
            quad_cruise_z_m=0.90,
        ),
        # --- C. Low-ceiling & narrow corridor (physical squeeze + 40 mm speed bumps) ---
        "low_ceiling_narrow": SceneSpec(
            scene_id="low_ceiling_narrow",
            start_x_m=0.8,
            goal_x_m=11.8,
            timeout_s=26.0,
            description="受限低顶板窄走廊：z_ceil=0.72 m, 净宽 0.76 m (half_w=0.38 m) + 40 mm 减速带",
            has_ceiling=True,
            ceiling_z_m=0.72,
            corridor_half_width_m=0.38,
            quad_cruise_z_m=0.34,
            amphib_mode="roll_only",
            require_ground_only_under_ceiling=True,
        ),
        # --- C2. Honest comparison: low ceiling ONLY (wide corridor, quad fits flat) ---
        "low_ceiling_wide": SceneSpec(
            scene_id="low_ceiling_wide",
            start_x_m=0.8,
            goal_x_m=11.8,
            timeout_s=24.0,
            description="诚实对照（仅低顶板、宽走廊 2.4 m）：验证无横向约束时扁平纯四旋翼也能飞过",
            has_ceiling=True,
            ceiling_z_m=0.72,
            corridor_half_width_m=1.20,
            quad_cruise_z_m=0.36,
            amphib_mode="roll_only",
            require_ground_only_under_ceiling=True,
        ),
        # --- D1. Adverse crosswind corridor (mild 8 N & strong 16 N peak gust) ---
        "adverse_crosswind_mild": SceneSpec(
            scene_id="adverse_crosswind_mild",
            start_x_m=0.8,
            goal_x_m=12.8,
            timeout_s=28.0,
            description="中等侧风走廊（稳态 4 N + 阵风峰值 4 N = 8 N 横风，均等作用于对比组）",
            corridor_half_width_m=2.20,
            wind=WindProfile(mode="crosswind_steady_gust", x_start_m=2.0, x_end_m=11.5, steady_fy_N=4.0, gust_fy_N=4.0, gust_fx_N=-2.0, gust_period_s=3.0),
            quad_cruise_z_m=0.95,
            amphib_mode="roll_only",
        ),
        "adverse_crosswind_strong": SceneSpec(
            scene_id="adverse_crosswind_strong",
            start_x_m=0.8,
            goal_x_m=12.8,
            timeout_s=28.0,
            description="强侧风阵风走廊（稳态 8 N + 阵风峰值 10 N = 18 N 横风 + -4 N 顶风，均等作用于对比组）",
            corridor_half_width_m=2.20,
            wind=WindProfile(mode="crosswind_steady_gust", x_start_m=2.0, x_end_m=11.5, steady_fy_N=8.0, gust_fy_N=10.0, gust_fx_N=-4.0, gust_period_s=2.6),
            quad_cruise_z_m=0.95,
            amphib_mode="roll_only",
        ),
        # --- D2. Low SOC / high internal resistance survival ---
        "low_soc_survival": SceneSpec(
            scene_id="low_soc_survival",
            start_x_m=0.8,
            goal_x_m=13.8,
            timeout_s=30.0,
            description="低电量高内阻续行（SOC=0.22, R=0.025 ohm）：平地 + 1.2 m 窄坎短飞",
            fly_zones=((5.6, 9.0, 0.90),),
            flight_soc=0.22,
            ground_soc=0.50,
            flight_r_ohm=0.025,
            ground_r_ohm=0.035,
            quad_cruise_z_m=0.90,
        ),
        # --- E. Honest boundary: Quadrotor wins decisively! (unrollable boulders & trenches) ---
        "rough_high_gap_quad_wins": SceneSpec(
            scene_id="rough_high_gap_quad_wins",
            start_x_m=0.8,
            goal_x_m=12.8,
            timeout_s=24.0,
            description="诚实边界（纯四旋翼完胜）：密集乱石堆+连续高台阶断槽，轮组完全失效被迫全程飞越",
            fly_zones=((0.8, 12.8, 1.35),),
            quad_cruise_z_m=1.35,
            amphib_mode="fly_only",
        ),
    }
    if scene_id not in specs:
        raise ValueError(f"Unknown R39 scene {scene_id!r}, expected one of {list(specs)}")
    return specs[scene_id]


def _add_box(world: ET.Element, name: str, pos, size, rgba="0.52 0.56 0.62 1", friction="1.0 0.005 0.0001") -> None:
    ET.SubElement(
        world,
        "geom",
        name=name,
        type="box",
        pos=f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
        size=f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}",
        rgba=rgba,
        contype="1",
        conaffinity="2",
        friction=friction,
        solref=".008 1",
        solimp=".9 .95 .001",
    )


def _add_visual_marker(world: ET.Element, name: str, gtype: str, pos, size, rgba) -> None:
    ET.SubElement(
        world,
        "geom",
        name=name,
        type=gtype,
        pos=f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
        size=" ".join(f"{v:.4f}" for v in size),
        rgba=rgba,
        contype="0",
        conaffinity="0",
    )


def build_r39_xml(scene_id: str, *, for_render: bool = False) -> tuple[str, dict[str, bytes], str, SceneSpec]:
    """Build verified R9/HW2 MuJoCo XML for any R39 scenario."""
    spec = get_scene_spec(scene_id)
    xml, assets = _load_r9_xml_and_assets()

    # Exact R9 mesh collision mask
    for g in xml.findall("worldbody/body//geom"):
        if g.get("type") == "mesh" and not g.get("name", "").startswith("wheel_"):
            g.attrib.update(contype="2", conaffinity="1")

    hv = HW["variables"]
    reweight_pts = [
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

    # Visual start/goal lane markers (contype=0)
    _add_visual_marker(world, "start_strip", "box", (spec.start_x_m, 0.0, 0.002), (0.12, 0.85, 0.002), "0.18 0.72 0.34 0.9")
    _add_visual_marker(world, "goal_strip", "box", (spec.goal_x_m, 0.0, 0.002), (0.15, 0.85, 0.002), "0.95 0.55 0.12 0.9")
    if spec.perch_x_m is not None and scene_id == "perch_and_wait":
        _add_visual_marker(world, "perch_pad", "box", (spec.perch_x_m, 0.0, 0.002), (0.55, 0.55, 0.002), "0.20 0.55 0.92 0.75")
        if spec.reposition_to_x_m is not None:
            _add_visual_marker(world, "repo_pad", "box", (spec.reposition_to_x_m, 0.0, 0.002), (0.55, 0.55, 0.002), "0.55 0.30 0.92 0.75")

    # Scene-specific real physical obstacles (contype=1, conaffinity=2)
    if scene_id in ("long_range_hybrid", "long_range_30m"):
        cx = 8.50 if scene_id == "long_range_hybrid" else 14.70
        # Raised barrier wall / ditch-step block, height 0.36 m
        _add_box(world, "obs_step_block", (cx, 0.0, 0.18), (0.90, 2.50, 0.18), rgba="0.72 0.32 0.22 1")
        _add_box(world, "obs_lip_front", (cx - 0.95, 0.0, 0.20), (0.05, 2.50, 0.20), rgba="0.88 0.28 0.18 1")
        _add_box(world, "obs_lip_back", (cx + 0.95, 0.0, 0.20), (0.05, 2.50, 0.20), rgba="0.88 0.28 0.18 1")

    elif scene_id == "low_soc_survival":
        # Single sharp barrier block x in [7.0, 8.2], height 0.28 m
        _add_box(world, "low_soc_barrier", (7.60, 0.0, 0.14), (0.60, 2.20, 0.14), rgba="0.82 0.35 0.20 1")

    elif scene_id in ("low_ceiling_narrow", "low_ceiling_wide"):
        hw = spec.corridor_half_width_m
        wall_t = 0.08
        wall_h = 0.5 * (spec.ceiling_z_m + 0.10)
        x_mid = 6.50
        x_half = 3.80  # tunnel x in [2.70, 10.30]
        # Left & right physical walls
        _add_box(world, "corridor_wall_l", (x_mid, hw + wall_t, wall_h), (x_half, wall_t, wall_h), rgba="0.35 0.42 0.50 1")
        _add_box(world, "corridor_wall_r", (x_mid, -(hw + wall_t), wall_h), (x_half, wall_t, wall_h), rgba="0.35 0.42 0.50 1")
        # Physical ceiling slab (semi-transparent only when rendering so camera sees inside!)
        ceil_rgba = "0.28 0.34 0.42 0.28" if for_render else "0.28 0.34 0.42 0.92"
        _add_box(world, "corridor_ceiling", (x_mid, 0.0, spec.ceiling_z_m + 0.05), (x_half, hw + 2 * wall_t, 0.05), rgba=ceil_rgba)
        # Small 40 mm speed bumps inside tunnel (wheels handle with light lift/bounce)
        for i, bx in enumerate((4.6, 6.8, 8.6)):
            _add_box(world, f"tunnel_bump_{i}", (bx, 0.0, 0.02), (0.14, hw - 0.02, 0.02), rgba="0.90 0.72 0.18 1", friction="0.9 0.005 0.0001")

    elif scene_id in ("adverse_crosswind_mild", "adverse_crosswind_strong"):
        hw = spec.corridor_half_width_m
        wall_t = 0.10
        x_mid = 6.8
        x_half = 6.5
        _add_box(world, "wind_wall_l", (x_mid, hw + wall_t, 1.10), (x_half, wall_t, 1.10), rgba="0.40 0.48 0.58 0.75" if for_render else "0.40 0.48 0.58 1")
        _add_box(world, "wind_wall_r", (x_mid, -(hw + wall_t), 1.10), (x_half, wall_t, 1.10), rgba="0.40 0.48 0.58 0.75" if for_render else "0.40 0.48 0.58 1")
        # Visual wind-zone floor tint
        _add_visual_marker(world, "wind_zone_floor", "box", (0.5 * (spec.wind.x_start_m + spec.wind.x_end_m), 0.0, 0.0015), (0.5 * (spec.wind.x_end_m - spec.wind.x_start_m), hw, 0.0015), "0.20 0.58 0.85 0.25")

    elif scene_id == "rough_high_gap_quad_wins":
        # Dense unrollable boulder field + 3 high transverse barriers (0.35..0.52 m)
        rng = np.random.default_rng(3901)
        for i in range(18):
            rx = float(rng.uniform(2.2, 10.8))
            ry = float(rng.uniform(-1.3, 1.3))
            rr = float(rng.uniform(0.18, 0.28))
            ET.SubElement(
                world,
                "geom",
                name=f"boulder_{i}",
                type="sphere",
                pos=f"{rx:.4f} {ry:.4f} {0.55 * rr:.4f}",
                size=f"{rr:.4f}",
                rgba="0.52 0.44 0.36 1",
                contype="1",
                conaffinity="2",
                friction="0.85 0.005 0.0001",
            )
        for i, (bx, bh) in enumerate(((3.8, 0.42), (6.6, 0.50), (9.4, 0.44))):
            _add_box(world, f"high_bar_{i}", (bx, 0.0, 0.5 * bh), (0.28, 2.20, 0.5 * bh), rgba="0.65 0.28 0.24 1")

    if for_render:
        assets_node = xml.find("asset")
        if xml.find("visual") is None:
            visual = ET.SubElement(xml, "visual")
            ET.SubElement(visual, "global", offwidth="640", offheight="360")
            ET.SubElement(visual, "quality", offsamples="2", shadowsize="1024")
            ET.SubElement(visual, "map", znear=".005", zfar="40")
            ET.SubElement(visual, "headlight", ambient=".50 .50 .50", diffuse=".42 .42 .42", specular=".08 .08 .08")
        if assets_node is not None and assets_node.find("texture[@type='skybox']") is None:
            ET.SubElement(assets_node, "texture", type="skybox", builtin="gradient", rgb1=".28 .51 .73", rgb2=".84 .90 .95", width="128", height="768")
        if world.find("light") is None:
            ET.SubElement(world, "light", pos="6 -4 12", dir="0.1 0.3 -1", directional="true", castshadow="false", diffuse=".48 .48 .45")
        floor_g = world.find("geom[@name='floor']")
        if floor_g is not None:
            floor_g.set("rgba", ".30 .33 .36 1")
            # Grid lines every 2 m for crisp motion perception
            for gx in range(0, 22, 2):
                _add_visual_marker(world, f"grid_x_{gx}", "box", (float(gx), 0.0, 0.001), (0.015, 2.6, 0.001), "0.75 0.78 0.80 0.35")

    text = ET.tostring(xml, encoding="unicode")
    return text, assets, sha256(text.encode("utf-8")).hexdigest(), spec


def apply_lightweight_mass(model: mj.MjModel, data: mj.MjData, *, remove_ground_batt: bool = True, deadweight_frac: float | None = None) -> float:
    """Deduct wheel/drive/ground-battery mass & scale inertia proportionally, then mj_resetData + mj_setConst!

    Returns exact resulting total mass (kg).
    """
    if deadweight_frac is not None:
        scale = float(1.0 - np.clip(deadweight_frac, 0.0, 0.55))
        model.body_mass[:] *= scale
        model.body_inertia[:] *= scale
    else:
        # Realistic physical component removal on R9/HW2
        # 1. Remove 4x wheel_14..354 (keep 5% stub mass so MuJoCo inertia stays strictly positive-definite)
        for s in STATIONS:
            wb = model.body(f"wheel_{s}").id
            model.body_mass[wb] *= 0.05
            model.body_inertia[wb] *= 0.05
            db = model.body(f"drive_{s}").id
            model.body_mass[db] *= 0.05
            model.body_inertia[db] *= 0.05
        # Keep exact arithmetic target mass by trimming remaining tiny stub from base
        stub_mass = 0.05 * (WHEEL_BODY_MASS_KG + DRIVE_BODY_MASS_KG)
        base_id = model.body("base").id
        base_m_old = float(model.body_mass[base_id])
        deduct_base = stub_mass + (GROUND_BATT_MASS_KG if remove_ground_batt else 0.0)
        base_ratio = (base_m_old - deduct_base) / base_m_old
        model.body_mass[base_id] *= base_ratio
        model.body_inertia[base_id] *= base_ratio

    # CRITICAL MuJoCo gotcha: MUST recompute dof_invweight0 & constants after modifying mass/inertia!
    mj.mj_resetData(model, data)
    mj.mj_setConst(model, data)
    return float(model.body_mass.sum())


def build_r39_model(
    scene_id: str,
    vehicle_mode: str = "amphib",
    *,
    deadweight_frac: float | None = None,
    for_render: bool = False,
) -> tuple[mj.MjModel, str, SceneSpec, float]:
    """Build verified MuJoCo model for (scene_id, vehicle_mode). Returns (model, xml_sha, spec, mass_kg)."""
    if vehicle_mode not in VEHICLE_MODES:
        raise ValueError(f"Unknown vehicle_mode {vehicle_mode!r}")
    xml_text, assets, xml_sha, spec = build_r39_xml(scene_id, for_render=for_render)
    model = mj.MjModel.from_xml_string(xml_text, assets)
    assert model.nu == 16 and model.nq == 27
    assert abs(model.opt.timestep - 1.0 / 1200.0) < 1e-12
    assert np.allclose(model.opt.gravity, [0.0, 0.0, -9.81])
    assert abs(float(model.body_mass.sum()) - STOCK_MASS_KG) < 1e-6

    tmp_d = mj.MjData(model)
    if vehicle_mode in ("quad_lightweight", "quad_lw_landed"):
        mass_kg = apply_lightweight_mass(model, tmp_d, remove_ground_batt=True, deadweight_frac=deadweight_frac)
    elif vehicle_mode == "quad_lw_26pct":
        mass_kg = apply_lightweight_mass(model, tmp_d, remove_ground_batt=False, deadweight_frac=deadweight_frac)
    else:
        mass_kg = float(model.body_mass.sum())
    return model, xml_sha, spec, mass_kg
