"""Dynamic obstacle avoidance benchmark scenes built read-only on R35/R9/HW2 assets.

Four distinct dynamic avoidance paradigms (inspired by DynaBARN / CrowdNav / ORCA):
  1. head_on             : High-speed oncoming mover(s) approaching down the corridor.
  2. crossing            : 2-3 lateral movers crossing the corridor at varied speeds/phases.
  3. corridor_weave      : Narrowed corridor bottleneck with counter-flowing & weaving movers.
  4. sudden_stop_or_turn : Lead/crossing mover suddenly decelerates to a stop or reverses/turns.

STRICT ISOLATION:
  - Dynamic obstacles are real MuJoCo mocap bodies with contype=1, conaffinity=2 so they
    collide physically with R9 wheels/body AND are ray-castable by mj_multiRay.
  - Corridor side walls are real static boxes with contype=1, conaffinity=2.
  - obstacle_poses_at(t_s) is strictly for physics mocap updates, post-hoc evaluation, and
    video replay — NEVER exposed to perception or planning modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import math
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np

from atmo_r35.multiscene.builder import _load_r9_xml_and_assets, _reweight
from atmo_r35.scene import CONFIG_SHA, DIGEST, HW, STATIONS

SCENE_IDS: tuple[str, ...] = (
    "head_on",
    "crossing",
    "corridor_weave",
    "sudden_stop_or_turn",
)
DIFFICULTIES: tuple[str, ...] = ("nominal", "hard")

ROBOT_RADIUS_M = 0.54  # True footprint bound at alpha=50 deg (half-len ~0.49 m, half-wid ~0.44 m)
OBS_HEIGHT_M = 1.20  # Taller than lidar mast (~0.72 m) for clean horizontal ray hits & occlusion
WALL_HEIGHT_M = 1.40
WALL_HALF_THICK_M = 0.08


@dataclass(frozen=True)
class DynObstacleDef:
    name: str
    radius_m: float
    height_m: float
    rgba: str
    # Function (t_s) -> (x, y) in world frame. Never passed to perception/planner.
    traj_fn: Callable[[float], tuple[float, float]]
    kind: str = "cylinder"  # "cylinder" (pedestrian/pillar AGV)


@dataclass(frozen=True)
class DynSceneSpec:
    scene_id: str
    seed: int
    difficulty: str
    start_x_m: float
    start_y_m: float
    goal_x_m: float
    goal_y_m: float
    goal_tol_m: float
    corridor_half_width_m: float
    corridor_x_min_m: float
    corridor_x_max_m: float
    timeout_s: float
    description: str
    obstacles: tuple[DynObstacleDef, ...] = field(default_factory=tuple)

    def obstacle_poses_at(self, t_s: float) -> list[tuple[float, float, float]]:
        """World-frame (x, y, z_center) for each dynamic obstacle (PHYSICS/EVAL/VIDEO ONLY)."""
        out = []
        for obs in self.obstacles:
            x, y = obs.traj_fn(float(t_s))
            out.append((float(x), float(y), 0.5 * obs.height_m))
        return out


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _ping_pong(val: float, lo: float, hi: float) -> float:
    span = hi - lo
    if span <= 1e-9:
        return lo
    p = (val - lo) % (2.0 * span)
    return (lo + p) if p <= span else (hi - (p - span))


def _make_head_on(seed: int, difficulty: str) -> DynSceneSpec:
    rng = np.random.default_rng(seed * 97 + (11 if difficulty == "nominal" else 29))
    hard = difficulty == "hard"
    hw = 1.80 if not hard else 1.60
    v1 = float(rng.uniform(0.62, 0.76) if not hard else rng.uniform(0.85, 1.05))
    y1 = float(rng.uniform(-0.18, 0.18))
    x1_0 = float(rng.uniform(7.2, 8.2))
    v2 = float(rng.uniform(0.48, 0.62) if not hard else rng.uniform(0.72, 0.90))
    y2_sign = -1.0 if y1 >= 0.0 else 1.0
    y2 = float(y2_sign * (0.68 if not hard else 0.58) + rng.uniform(-0.08, 0.08))
    x2_0 = float(rng.uniform(10.5, 11.6) if not hard else rng.uniform(9.4, 10.4))

    def traj1(t: float) -> tuple[float, float]:
        x = x1_0 - v1 * t
        return max(-1.5, x), y1

    def traj2(t: float) -> tuple[float, float]:
        x = x2_0 - v2 * t
        return max(-1.5, x), y2

    obs = [
        DynObstacleDef("dyn_obs_0", 0.24 if not hard else 0.26, OBS_HEIGHT_M, "0.90 0.24 0.20 1", traj1),
        DynObstacleDef("dyn_obs_1", 0.22 if not hard else 0.25, OBS_HEIGHT_M, "0.95 0.52 0.15 1", traj2),
    ]
    if hard:
        # Third fast staggered oncoming mover deeper down the corridor
        v3 = float(rng.uniform(0.68, 0.85))
        y3 = float(-y2_sign * 0.62)
        x3_0 = float(rng.uniform(12.2, 13.0))
        obs.append(
            DynObstacleDef(
                "dyn_obs_2",
                0.22,
                OBS_HEIGHT_M,
                "0.82 0.18 0.55 1",
                lambda t, _x0=x3_0, _v=v3, _y=y3: (max(-1.5, _x0 - _v * t), _y),
            )
        )
    return DynSceneSpec(
        scene_id="head_on",
        seed=seed,
        difficulty=difficulty,
        start_x_m=0.80,
        start_y_m=0.0,
        goal_x_m=9.20,
        goal_y_m=0.0,
        goal_tol_m=0.55,
        corridor_half_width_m=hw,
        corridor_x_min_m=-1.5,
        corridor_x_max_m=12.5,
        timeout_s=24.0,
        description="迎面相向高速穿行障碍（测试 TTC 响应与侧向主动避让）",
        obstacles=tuple(obs),
    )


def _make_crossing(seed: int, difficulty: str) -> DynSceneSpec:
    rng = np.random.default_rng(seed * 101 + (13 if difficulty == "nominal" else 37))
    hard = difficulty == "hard"
    hw = 2.00 if not hard else 1.85
    amp = hw - 0.30

    configs = [
        (3.6 + float(rng.uniform(-0.20, 0.20)), 0.52 if not hard else 0.72, 1.0, float(rng.uniform(-0.4, 0.1))),
        (5.9 + float(rng.uniform(-0.25, 0.25)), 0.64 if not hard else 0.85, -1.0, float(rng.uniform(-0.1, 0.4))),
    ]
    if hard:
        configs.append((7.7 + float(rng.uniform(-0.20, 0.20)), 0.78, 1.0, float(rng.uniform(-0.3, 0.3))))
    else:
        configs.append((7.8 + float(rng.uniform(-0.20, 0.20)), 0.48, 1.0, float(rng.uniform(-0.2, 0.3))))

    colors = ("0.90 0.24 0.20 1", "0.95 0.52 0.15 1", "0.80 0.20 0.60 1")
    obs = []
    for i, (xc, vy, sgn, y_off) in enumerate(configs):
        y0 = sgn * (0.95 if not hard else 1.15) + 0.15 * y_off
        y_start = _clamp(y0, -amp, amp)
        def _mk(xc_=xc, ys_=y_start, vy_=vy, sgn_=sgn, amp_=amp):
            def _traj(t: float) -> tuple[float, float]:
                # Oscillate smoothly across corridor (-amp .. +amp)
                y_raw = ys_ - sgn_ * vy_ * t
                y = _ping_pong(y_raw, -amp_, amp_)
                return xc_, y
            return _traj
        obs.append(
            DynObstacleDef(
                f"dyn_obs_{i}",
                0.22 if not hard else 0.24,
                OBS_HEIGHT_M,
                colors[i % len(colors)],
                _mk(),
            )
        )
    return DynSceneSpec(
        scene_id="crossing",
        seed=seed,
        difficulty=difficulty,
        start_x_m=0.80,
        start_y_m=0.0,
        goal_x_m=9.60,
        goal_y_m=0.0,
        goal_tol_m=0.55,
        corridor_half_width_m=hw,
        corridor_x_min_m=-1.5,
        corridor_x_max_m=12.5,
        timeout_s=26.0,
        description="多目标横向交叉穿行（测试速度估计、预测绕行与让行）",
        obstacles=tuple(obs),
    )


def _make_corridor_weave(seed: int, difficulty: str) -> DynSceneSpec:
    rng = np.random.default_rng(seed * 103 + (17 if difficulty == "nominal" else 41))
    hard = difficulty == "hard"
    hw = 1.65 if not hard else 1.48

    def _sin_mover(x0: float, vx: float, y_base: float, amp: float, omega: float, phase: float):
        def _traj(t: float) -> tuple[float, float]:
            x = max(-1.5, x0 - vx * t)
            y = _clamp(y_base + amp * math.sin(omega * t + phase), -(hw - 0.28), hw - 0.28)
            return x, y
        return _traj

    p0 = float(rng.uniform(-0.3, 0.3))
    obs = [
        DynObstacleDef(
            "dyn_obs_0",
            0.22,
            OBS_HEIGHT_M,
            "0.90 0.24 0.20 1",
            _sin_mover(6.2 + float(rng.uniform(-0.2, 0.2)), 0.38 if not hard else 0.50, 0.30, 0.52, 0.90 if not hard else 1.15, p0),
        ),
        DynObstacleDef(
            "dyn_obs_1",
            0.22,
            OBS_HEIGHT_M,
            "0.95 0.52 0.15 1",
            _sin_mover(9.2 + float(rng.uniform(-0.2, 0.2)), 0.42 if not hard else 0.56, -0.32, 0.50, 0.85 if not hard else 1.10, p0 + math.pi),
        ),
        DynObstacleDef(
            "dyn_obs_2",
            0.22,
            OBS_HEIGHT_M,
            "0.22 0.52 0.88 1",
            # Slow leader/blocker weaving gently ahead in the narrow corridor
            lambda t, _ph=p0: (
                min(10.8, 3.0 + (0.20 if not hard else 0.15) * t),
                _clamp(0.45 * math.sin(0.65 * t + _ph + 1.0), -(hw - 0.28), hw - 0.28),
            ),
        ),
    ]
    return DynSceneSpec(
        scene_id="corridor_weave",
        seed=seed,
        difficulty=difficulty,
        start_x_m=0.80,
        start_y_m=0.0,
        goal_x_m=9.40,
        goal_y_m=0.0,
        goal_tol_m=0.55,
        corridor_half_width_m=hw,
        corridor_x_min_m=-1.5,
        corridor_x_max_m=12.5,
        timeout_s=28.0,
        description="窄走廊双向交错动态瓶颈（测试狭窄时空缝隙穿行与非抖动平滑）",
        obstacles=tuple(obs),
    )


def _make_sudden_stop_or_turn(seed: int, difficulty: str) -> DynSceneSpec:
    rng = np.random.default_rng(seed * 107 + (19 if difficulty == "nominal" else 43))
    hard = difficulty == "hard"
    hw = 1.90 if not hard else 1.70

    # Lead vehicle drives ahead then slams on brakes and stops right in the lane (at t_stop)
    t_stop = float(rng.uniform(2.6, 3.2) if not hard else rng.uniform(2.2, 2.8))
    v_lead = float(0.65 if not hard else 0.72)
    x_lead0 = float(rng.uniform(2.8, 3.2))
    y_lead0 = float(rng.uniform(-0.08, 0.08))

    def lead_traj(t: float) -> tuple[float, float]:
        if t < t_stop:
            return x_lead0 + v_lead * t, y_lead0
        dt = t - t_stop
        dec = 1.8 if not hard else 2.5
        t_dec = v_lead / dec
        if dt < t_dec:
            x = x_lead0 + v_lead * t_stop + v_lead * dt - 0.5 * dec * dt * dt
            return x, y_lead0
        return x_lead0 + v_lead * t_stop + 0.5 * v_lead * t_dec, y_lead0

    # Second mover initially crosses laterally, then suddenly reverses/turns toward centerline at t_turn
    t_turn = float(rng.uniform(5.2, 6.2) if not hard else rng.uniform(4.4, 5.2))
    xc = float(rng.uniform(6.4, 7.0))
    v_lat = float(0.55 if not hard else 0.74)
    y_side = float(rng.choice([-1.0, 1.0]))

    def turn_traj(t: float) -> tuple[float, float]:
        if t < t_turn:
            # Moves slowly outward toward wall then suddenly darts across
            y = _clamp(y_side * 0.25 + y_side * 0.22 * t, -(hw - 0.28), hw - 0.28)
            return xc, y
        y_at = _clamp(y_side * 0.25 + y_side * 0.22 * t_turn, -(hw - 0.28), hw - 0.28)
        y = _ping_pong(y_at - y_side * v_lat * (t - t_turn), -(hw - 0.28), hw - 0.28)
        return xc, y

    obs = [
        DynObstacleDef("dyn_obs_0", 0.26, OBS_HEIGHT_M, "0.90 0.20 0.20 1", lead_traj),
        DynObstacleDef("dyn_obs_1", 0.23, OBS_HEIGHT_M, "0.96 0.58 0.12 1", turn_traj),
    ]
    if hard:
        # Third oncoming mover cuts in from far side
        def cut_in(t: float) -> tuple[float, float]:
            x = max(1.0, 10.6 - 0.62 * t)
            if t < 4.0:
                y = -y_side * 0.95
            else:
                y = _clamp(-y_side * 0.95 + y_side * 0.55 * (t - 4.0), -(hw - 0.28), hw - 0.28)
            return x, y
        obs.append(DynObstacleDef("dyn_obs_2", 0.22, OBS_HEIGHT_M, "0.78 0.16 0.62 1", cut_in))

    return DynSceneSpec(
        scene_id="sudden_stop_or_turn",
        seed=seed,
        difficulty=difficulty,
        start_x_m=0.80,
        start_y_m=0.0,
        goal_x_m=9.40,
        goal_y_m=0.0,
        goal_tol_m=0.55,
        corridor_half_width_m=hw,
        corridor_x_min_m=-1.5,
        corridor_x_max_m=12.5,
        timeout_s=28.0,
        description="领航目标急停与横向目标突然折返变向（测试在线重规划与安全制动/绕行）",
        obstacles=tuple(obs),
    )


def get_scene_spec(scene_id: str, seed: int = 3600, difficulty: str = "nominal") -> DynSceneSpec:
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unknown difficulty {difficulty!r}, expected {DIFFICULTIES}")
    if scene_id == "head_on":
        return _make_head_on(seed, difficulty)
    if scene_id == "crossing":
        return _make_crossing(seed, difficulty)
    if scene_id == "corridor_weave":
        return _make_corridor_weave(seed, difficulty)
    if scene_id == "sudden_stop_or_turn":
        return _make_sudden_stop_or_turn(seed, difficulty)
    raise ValueError(f"Unknown scene_id {scene_id!r}, expected {SCENE_IDS}")


def build_dyn_scene_xml(
    scene_id: str,
    seed: int = 3600,
    difficulty: str = "nominal",
    *,
    for_render: bool = False,
    offwidth: int = 960,
    offheight: int = 540,
    offsamples: int = 2,
) -> tuple[str, dict[str, bytes], str, DynSceneSpec]:
    """Build exact R9/HW2 MuJoCo XML + dynamic mocap obstacles + corridor walls.

    Single-source-of-truth: render_model MUST call this with for_render=True so geometry,
    colors, obstacles, and corridor walls are identical to physics.
    """
    spec = get_scene_spec(scene_id, seed=seed, difficulty=difficulty)
    xml, assets = _load_r9_xml_and_assets()

    # Exact R35 chassis collision mask & HW2 reweighting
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
    ground = world.find("geom[@name='floor']")
    if ground is not None:
        ground.set("rgba", "0.28 0.30 0.33 1")

    # Corridor side walls (real collision & lidar-visible, geom group 0)
    x_mid = 0.5 * (spec.corridor_x_min_m + spec.corridor_x_max_m)
    x_half = 0.5 * (spec.corridor_x_max_m - spec.corridor_x_min_m)
    hw = spec.corridor_half_width_m
    for idx, sgn in enumerate((-1.0, 1.0)):
        wy = sgn * (hw + WALL_HALF_THICK_M)
        ET.SubElement(
            world,
            "geom",
            name=f"corridor_wall_{idx}",
            type="box",
            pos=f"{x_mid:.4f} {wy:.4f} {0.5 * WALL_HEIGHT_M:.4f}",
            size=f"{x_half:.4f} {WALL_HALF_THICK_M:.4f} {0.5 * WALL_HEIGHT_M:.4f}",
            rgba="0.54 0.60 0.66 1",
            contype="1",
            conaffinity="2",
            friction="0.8 0.005 0.0001",
            solref=".008 1",
            solimp=".9 .95 .001",
        )

    # Visual-only start/goal markers and lane lines (contype=0, conaffinity=0)
    ET.SubElement(
        world,
        "geom",
        name="vis_start_pad",
        type="cylinder",
        pos=f"{spec.start_x_m:.3f} {spec.start_y_m:.3f} 0.002",
        size="0.45 0.002",
        rgba="0.22 0.68 0.90 0.55",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        world,
        "geom",
        name="vis_goal_pad",
        type="cylinder",
        pos=f"{spec.goal_x_m:.3f} {spec.goal_y_m:.3f} 0.002",
        size=f"{spec.goal_tol_m:.3f} 0.002",
        rgba="0.18 0.80 0.42 0.65",
        contype="0",
        conaffinity="0",
    )
    for xi in range(0, 12):
        ET.SubElement(
            world,
            "geom",
            name=f"vis_lane_{xi}",
            type="box",
            pos=f"{xi + 0.5:.2f} 0.0 0.0015",
            size="0.28 0.022 0.0015",
            rgba="0.92 0.76 0.24 0.75",
            contype="0",
            conaffinity="0",
        )

    # Dynamic mocap obstacles (real collision & lidar-visible)
    init_poses = spec.obstacle_poses_at(0.0)
    for obs, (ox, oy, oz) in zip(spec.obstacles, init_poses):
        body = ET.SubElement(
            world,
            "body",
            name=obs.name,
            mocap="true",
            pos=f"{ox:.5f} {oy:.5f} {oz:.5f}",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{obs.name}_geom",
            type="cylinder",
            size=f"{obs.radius_m:.4f} {0.5 * obs.height_m:.4f}",
            rgba=obs.rgba,
            contype="1",
            conaffinity="2",
            friction="0.8 0.005 0.0001",
            solref=".008 1",
            solimp=".9 .95 .001",
        )
        if for_render:
            # Visual-only top cap ring for clearer contrast in top/oblique videos
            ET.SubElement(
                body,
                "geom",
                name=f"{obs.name}_cap",
                type="cylinder",
                pos=f"0 0 {0.5 * obs.height_m + 0.015:.4f}",
                size=f"{obs.radius_m * 0.72:.4f} 0.015",
                rgba="0.98 0.96 0.90 0.92",
                contype="0",
                conaffinity="0",
            )

    if for_render:
        visual = ET.SubElement(xml, "visual")
        ET.SubElement(visual, "global", offwidth=str(int(offwidth)), offheight=str(int(offheight)))
        ET.SubElement(visual, "quality", offsamples=str(int(offsamples)), shadowsize="2048")
        ET.SubElement(visual, "map", znear="0.02", zfar="40")
        ET.SubElement(visual, "headlight", ambient="0.48 0.48 0.48", diffuse="0.42 0.42 0.40", specular="0.12 0.12 0.12")
        assets_el = xml.find("asset")
        if assets_el is not None:
            ET.SubElement(
                assets_el,
                "texture",
                type="skybox",
                builtin="gradient",
                rgb1="0.28 0.48 0.70",
                rgb2="0.82 0.88 0.94",
                width="128",
                height="512",
            )
        ET.SubElement(
            world,
            "light",
            pos="4.0 -2.0 10.0",
            dir="0.2 0.3 -1.0",
            directional="true",
            castshadow="true",
            diffuse="0.52 0.52 0.48",
        )

    text = ET.tostring(xml, encoding="unicode")
    xml_sha = sha256(text.encode("utf-8")).hexdigest()
    return text, assets, xml_sha, spec
