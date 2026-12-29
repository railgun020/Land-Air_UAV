"""R35 (Plan E) physics-isolated simulation video recorder.

Records BOTH required 2x2 simulation videos and merges them into one compact
`deliverables/r35_plan_e/videos/video_meta.json`:
  - `deliverables/r35_plan_e/videos/r35_wall_climb_2x2.mp4` (12.5 fps, 96 substeps/frame)
  - `deliverables/r35_plan_e/videos/r35_obstacle_2x2.mp4`   (10.0 fps, 120 substeps/frame)

Strict compliance with `deliverables/r35_plan_e/audit/audit_plan.md` & `verify_r35.py`:
  - Same-source `render_model`:
      * Wall climb: derived directly via `atmo_r35.scene.build_scene_xml(...)` with ONLY
        `contype="0" conaffinity="0"` 0.5 m / 1.0 m wall ticks added via `extra_visuals_fn`.
      * Obstacles : derived directly via `atmo_r35.multiscene.builder.build_multiscene_xml(...)`
        with ONLY `contype="0" conaffinity="0"` ground rulers / goal line / wall ticks and
        visual-only skybox/lighting added. Zero physical geometry added/moved/scaled.
  - Strict physics/render isolation: one-way copy of `qpos`/`qvel` -> `mj_forward(rm, rd)`
    -> `ren.render()`.
  - Deterministic zero-diff audit against `deliverables/r35_plan_e/runs/*/raw.csv.gz`
    (target max_abs_diff == 0.0, required < 1e-12), PLUS full 1200 Hz trajectory SHA-256
    verification for wall-climb panels (rendering ON vs pure physics OFF).
  - Exact frame-to-CSV parity (`frames[i]["panels"][p]` snapshots sampled on exact
    `raw_stride=4` rows of `raw.csv.gz`).
  - Temporary frames stored strictly in `/dev/shm/r35_vid_tmp/` and cleaned in `try/finally`.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import gc
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atmo_r11.hw2.physics import SIDE, SPIN
from atmo_r34.plant import DT_SUB, _euler_from_mat
from atmo_r35.avionics.jetson_node import JetsonOuterLoopNode
from atmo_r35.avionics.link import LinkScheduler, measure_call
from atmo_r35.avionics.sensors import OnboardSensorSuite
from atmo_r35.avionics.stm32_node import Stm32InnerLoopNode
from atmo_r35.climb_scan import _build_plant_and_ctrl
from atmo_r35.controllers import BroadsideWallController
from atmo_r35.dr.config import DRConfig, sample_dr_params
from atmo_r35.multiscene.builder import (
    MultiScenePlant,
    SCENE_SPECS,
    build_multiscene_xml,
)
from atmo_r35.obstacles import obstacle_wall_origin
from atmo_r35.plant import ClimbPlant, DT_CTRL, SUBSTEPS, run_climb, save_run_artifacts, thrust_to_prop_cmd
from atmo_r35.scene import (
    WALL_HALF_LEN,
    WALL_ORIGIN,
    build_scene_xml,
    wall_frame,
)

ROOT = Path(__file__).resolve().parents[1]
R35_DIR = ROOT / "deliverables/r35_plan_e"
RUNS_DIR = R35_DIR / "runs"
VIDEO_DIR = R35_DIR / "videos"
WALL_VIDEO_PATH = VIDEO_DIR / "r35_wall_climb_2x2.mp4"
OBSTACLE_VIDEO_PATH = VIDEO_DIR / "r35_obstacle_2x2.mp4"
META_PATH = VIDEO_DIR / "video_meta.json"
TMP_DIR = Path("/dev/shm/r35_vid_tmp")

PANEL_W = 384
PANEL_H = 216
GRID_W = PANEL_W * 2  # 768
GRID_H = PANEL_H * 2  # 432
OBS_SUBSTEPS_PER_FRAME = 120  # 10.0 fps exactly at 1200 Hz (multiple of raw_stride=4)
OBS_FPS_STR = "10/1"
OBS_FPS_FLOAT = 10.0
OBS_RAW_STRIDE = 4  # 300 Hz, matching obstacle_scan.py

WALL_SUBSTEPS_PER_FRAME = 96  # 12.5 fps exactly at 1200 Hz (4 control ticks, multiple of stride=4)
WALL_FPS_STR = "25/2"
WALL_FPS_FLOAT = 12.5
WALL_RAW_STRIDE = 4  # 300 Hz, matching plant.py save_run_artifacts
WALL_TARGET_DUR_S = 12.0
WALL_TOTAL_FRAMES = int(round(WALL_TARGET_DUR_S * WALL_FPS_FLOAT))  # 150 frames (k=0,96,...,14304)

FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_SANS_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

OBSTACLE_PANELS: list[dict[str, Any]] = [
    dict(
        id="mixed_nominal",
        case_id="mixed_nominal",
        run_dir="obs_mixed_nominal",
        scene="mixed",
        level="nominal",
        seed=3500,
        position="top_left",
        title="MIXED | Roll + 2 Boulders",
        subtitle="R34 fail fix | AIR_PREP hop",
        cam_dist=2.75,
        cam_azimuth=-96.0,
        cam_elevation=-15.0,
        cam_lead_x=0.35,
        cam_z_bias=0.14,
        cam_z_gain=0.62,
        cam_tau_s=0.30,
    ),
    dict(
        id="asym_bump_nominal",
        case_id="asym_bump_nominal",
        run_dir="obs_asym_bump_nominal",
        scene="asym_bump",
        level="nominal",
        seed=3500,
        position="top_right",
        title="ASYM_BUMP | L-R-L-R Wedges",
        subtitle="Ground morph alpha=62°",
        cam_dist=2.25,
        cam_azimuth=-104.0,
        cam_elevation=-18.0,
        cam_lead_x=0.30,
        cam_z_bias=0.10,
        cam_z_gain=0.45,
        cam_tau_s=0.30,
    ),
    dict(
        id="curb_80_nominal",
        case_id="curb_80_nominal",
        run_dir="obs_curb_80_nominal",
        scene="curb_80",
        level="nominal",
        seed=3500,
        position="bottom_left",
        title="CURB_80 | 80mm Vertical Curb",
        subtitle="STEP_HOP_ASSIST + hop",
        cam_dist=2.55,
        cam_azimuth=-96.0,
        cam_elevation=-15.0,
        cam_lead_x=0.35,
        cam_z_bias=0.12,
        cam_z_gain=0.58,
        cam_tau_s=0.30,
    ),
    dict(
        id="wall_obstacle_approach_nominal",
        case_id="wall_obstacle_approach_nominal",
        run_dir="obs_wall_obstacle_approach_nominal",
        scene="wall_obstacle_approach",
        level="nominal",
        seed=3500,
        position="bottom_right",
        title="WALL_APPROACH | Curb+Rocks+8°",
        subtitle="Chained realign -> wall_0",
        cam_dist=2.75,
        cam_azimuth=-98.0,
        cam_elevation=-15.0,
        cam_lead_x=0.40,
        cam_z_bias=0.14,
        cam_z_gain=0.60,
        cam_tau_s=0.30,
    ),
]


WALL_PANELS: list[dict[str, Any]] = [
    dict(
        id="rev_e100_12p00_rate5p8",
        run_dir="climb_rev_e100_12p00_rate5p8",
        position="top_left",
        title="REV_E100 | 12.0° (psi=0°)",
        subtitle="R34 max=10.1° | ds=+0.188m",
        badge="PASS",
        along_m=2.0,
        wall_half_len=16.0,
        cam_dist=2.00,
        cam_azimuth=-94.0,
        cam_elevation=-11.0,
        cam_lead_s=0.10,
    ),
    dict(
        id="rev_e100_19p00",
        run_dir="climb_rev_e100_19p00",
        position="top_right",
        title="REV_E100 | 19.0° (psi=0°)",
        subtitle="Breakthrough | +8.9° vs R34",
        badge="PASS",
        along_m=2.0,
        wall_half_len=16.0,
        cam_dist=2.00,
        cam_azimuth=-94.0,
        cam_elevation=-11.0,
        cam_lead_s=0.04,
    ),
    dict(
        id="broadside_stock_40",
        run_dir="climb_broadside_stock_40",
        position="bottom_left",
        title="BROADSIDE | 40.0° (psi=-90°)",
        subtitle="Stock 80A ESC | +31.4° vs R34",
        badge="PASS",
        along_m=4.0,
        wall_half_len=40.0,
        cam_dist=2.15,
        cam_azimuth=-95.0,
        cam_elevation=-9.0,
        cam_lead_s=0.04,
    ),
    dict(
        id="broadside_back_static_90",
        run_dir="climb_broadside_back_static_90",
        position="bottom_right",
        title="BACK HOLD | 90.0° (psi=-90°)",
        subtitle="Vertical wall | ds=-0.066m",
        badge="HOLD",
        along_m=4.0,
        wall_half_len=40.0,
        cam_dist=2.25,
        cam_azimuth=-52.0,
        cam_elevation=-8.0,
        cam_lead_s=0.0,
    ),
]


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "title": ImageFont.truetype(FONT_SANS_BOLD_PATH, 11),
        "badge": ImageFont.truetype(FONT_SANS_BOLD_PATH, 10),
        "sub": ImageFont.truetype(FONT_MONO_PATH, 8),
        "hud": ImageFont.truetype(FONT_MONO_PATH, 9),
        "hud_b": ImageFont.truetype(FONT_MONO_BOLD_PATH, 9),
        "ended": ImageFont.truetype(FONT_SANS_BOLD_PATH, 13),
    }


def _ensure_visual_settings(xml_root: ET.Element, width: int, height: int, offsamples: int = 4) -> None:
    """Apply purely visual offscreen settings, skybox, and bright lighting (zero physics change)."""
    vis = xml_root.find("visual")
    if vis is None:
        vis = ET.SubElement(xml_root, "visual")
    gl = vis.find("global")
    if gl is None:
        gl = ET.SubElement(vis, "global")
    gl.set("offwidth", str(width))
    gl.set("offheight", str(height))
    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    qual.set("offsamples", str(offsamples))
    qual.set("shadowsize", "1024")
    vmap = vis.find("map")
    if vmap is None:
        vmap = ET.SubElement(vis, "map")
    vmap.set("znear", "0.002")
    vmap.set("zfar", "30")
    head = vis.find("headlight")
    if head is None:
        head = ET.SubElement(vis, "headlight")
    head.set("ambient", "0.52 0.54 0.56")
    head.set("diffuse", "0.46 0.46 0.44")
    head.set("specular", "0.08 0.08 0.08")

    # Add skybox texture + directional sunlight if not already present (matches scene.py look)
    assets = xml_root.find("asset")
    if assets is not None and not any(t.get("type") == "skybox" for t in assets.findall("texture")):
        ET.SubElement(
            assets,
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1="0.30 0.54 0.78",
            rgb2="0.82 0.89 0.95",
            width="128",
            height="768",
        )
    world = xml_root.find("worldbody")
    if world is not None and world.find("light") is None:
        ET.SubElement(
            world,
            "light",
            pos="2 -2 10",
            dir="0.22 0.32 -1",
            directional="true",
            castshadow="false",
            diffuse="0.52 0.52 0.48",
        )
        ET.SubElement(
            world,
            "light",
            pos="6 3 8",
            dir="-0.25 -0.35 -0.9",
            directional="true",
            castshadow="false",
            diffuse="0.26 0.28 0.32",
        )


def _build_obstacle_render_model(
    scene: str,
    dr: DRConfig,
    theta_wall_deg: float,
) -> tuple[mj.MjModel, dict[str, Any]]:
    """Derive a physics-isolated, same-source render_model for an obstacle scene.

    Uses `build_multiscene_xml(scene, dr, theta_wall_deg)` directly and adds ONLY
    visual-only (`contype="0" conaffinity="0"`) 1.0 m ground rulers, goal line,
    lane lines, and (for wall_obstacle_approach) 0.5 m wall ticks.
    """
    xml_text, assets, xml_sha, _ = build_multiscene_xml(scene, dr=dr, theta_deg=theta_wall_deg)
    root = ET.fromstring(xml_text)
    _ensure_visual_settings(root, PANEL_W, PANEL_H, offsamples=4)

    spec = SCENE_SPECS[scene]
    x_goal = float(spec["x_goal_m"])
    x_start = float(spec["ground_x0_m"])
    max_x = max(12.0, x_goal + 2.0)

    world = root.find("worldbody")
    assert world is not None, "Missing worldbody"

    visual_geom_count = 0

    def _add_vis_box(name: str, pos: str, size: str, rgba: str, euler: str = "0 0 0") -> None:
        nonlocal visual_geom_count
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=pos,
            size=size,
            euler=euler,
            rgba=rgba,
            contype="0",
            conaffinity="0",
        )
        visual_geom_count += 1

    # Ground 1.0 m tick bars along z=0.002 m (start=amber, goal=bright green, meter=white)
    for xm in range(0, int(math.ceil(max_x)) + 1):
        is_start_near = abs(float(xm) - 1.0) < 1e-6
        rgba = "0.95 0.72 0.20 0.92" if is_start_near else "0.90 0.93 0.96 0.72"
        half_x = 0.022 if is_start_near else 0.015
        _add_vis_box(
            f"vis_gnd_tick_{xm}",
            f"{float(xm):.4f} 0.0 0.002",
            f"{half_x} 1.45 0.001",
            rgba,
        )
        # Small raised side marker posts at y=+-1.48 m so meter marks remain readable near slopes
        _add_vis_box(
            f"vis_side_post_l_{xm}",
            f"{float(xm):.4f} 1.48 0.08",
            "0.016 0.016 0.08",
            rgba,
        )
        _add_vis_box(
            f"vis_side_post_r_{xm}",
            f"{float(xm):.4f} -1.48 0.08",
            "0.016 0.016 0.08",
            rgba,
        )

    # Start line (amber) and exact goal line (green)
    _add_vis_box(
        "vis_start_line",
        f"{x_start:.4f} 0.0 0.003",
        "0.020 1.45 0.001",
        "0.98 0.72 0.16 0.95",
    )
    _add_vis_box(
        "vis_goal_line",
        f"{x_goal:.4f} 0.0 0.003",
        "0.032 1.55 0.002",
        "0.16 0.92 0.44 0.95",
    )
    # Tall goal gate pylons at x_goal_m (visual-only)
    for tag, y_pos in (("l", 1.50), ("r", -1.50)):
        _add_vis_box(
            f"vis_goal_post_{tag}",
            f"{x_goal:.4f} {y_pos:.3f} 0.55",
            "0.026 0.026 0.55",
            "0.16 0.92 0.44 0.92",
        )

    # Subtle lane lines at y=+-0.85 m
    x_mid = 0.5 * max_x
    for tag, y_lane in (("l", 0.85), ("r", -0.85)):
        _add_vis_box(
            f"vis_lane_{tag}",
            f"{x_mid:.4f} {y_lane:.3f} 0.002",
            f"{0.5 * max_x:.4f} 0.014 0.001",
            "0.78 0.84 0.90 0.65",
        )

    # For wall_obstacle_approach, add 0.5 m painted ticks along wall_0 top surface
    wo = obstacle_wall_origin(scene)
    if scene == "wall_obstacle_approach" and wo is not None:
        T, N, _, ry = wall_frame(theta_wall_deg, gravity_proxy=False)
        origin = np.array(wo, dtype=float)
        for idx_m in range(1, 10):  # 0.5 m .. 4.5 m up slope
            s_m = idx_m * 0.5
            is_major = (idx_m % 2 == 0)
            pos = origin + s_m * T + 0.003 * N
            rgba = "0.96 0.96 0.98 0.88" if is_major else "0.75 0.82 0.88 0.65"
            half_len = 0.018 if is_major else 0.010
            _add_vis_box(
                f"vis_wall_tick_{idx_m}",
                f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
                f"{half_len} 1.45 0.001",
                rgba,
                euler=f"0 {ry:.9f} 0",
            )

    # Also brighten ground floor slightly for visual-only readability (does NOT touch physics)
    floor_g = world.find("geom[@name='floor']")
    if floor_g is not None:
        floor_g.set("rgba", "0.33 0.36 0.40 1")

    rm = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    info = dict(
        source_xml_sha256=xml_sha,
        same_source_builder="atmo_r35.multiscene.builder.build_multiscene_xml",
        visual_only_geoms_added=visual_geom_count,
        offwidth=PANEL_W,
        offheight=PANEL_H,
        offsamples=4,
    )
    return rm, info


def _build_wall_render_model(
    theta_deg: float,
    wall_half_len: float,
    along_m: float,
) -> tuple[mj.MjModel, dict[str, Any]]:
    """Derive a physics-isolated, same-source render_model for a wall-climb panel.

    Uses `atmo_r35.scene.build_scene_xml(...)` directly and adds ONLY visual-only
    (`contype="0" conaffinity="0"`) 0.5 m / 1.0 m slope ticks and side posts along wall_0.
    """
    added_count = 0

    def _extra_visuals(world: ET.Element, th: float, gproxy: bool) -> None:
        nonlocal added_count
        T, N, _, ry = wall_frame(th, gravity_proxy=gproxy, wall_half_len=wall_half_len)
        origin = WALL_ORIGIN.copy()
        s_lo = max(0.5, math.floor((along_m - 1.5) * 2.0) / 2.0)
        s_hi = min(2.0 * wall_half_len - 0.5, math.ceil((along_m + 3.0) * 2.0) / 2.0)
        idx = int(round(s_lo * 2.0))
        end_idx = int(round(s_hi * 2.0))
        for k in range(idx, end_idx + 1):
            s_m = 0.5 * k
            is_start = abs(s_m - along_m) < 0.01
            is_major = (k % 2 == 0)
            pos = origin + s_m * T + 0.002 * N
            if is_start:
                rgba = "0.98 0.72 0.16 0.95"
                half_len = 0.020
            elif is_major:
                rgba = "0.96 0.97 0.99 0.90"
                half_len = 0.015
            else:
                rgba = "0.80 0.86 0.92 0.65"
                half_len = 0.009
            ET.SubElement(
                world,
                "geom",
                name=f"vis_wtick_{k}",
                type="box",
                pos=f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
                size=f"{half_len} 1.55 0.001",
                euler=f"0 {ry:.9f} 0",
                rgba=rgba,
                contype="0",
                conaffinity="0",
            )
            added_count += 1
            if is_major or is_start:
                # Far-side post only (y=+1.56) so near-side camera view is never obstructed
                pp = pos + np.array([0.0, 1.56, 0.0]) + 0.055 * N
                ET.SubElement(
                    world,
                    "geom",
                    name=f"vis_wpost_l_{k}",
                    type="box",
                    pos=f"{pp[0]:.6f} {pp[1]:.6f} {pp[2]:.6f}",
                    size="0.014 0.014 0.055",
                    euler=f"0 {ry:.9f} 0",
                    rgba=rgba,
                    contype="0",
                    conaffinity="0",
                )
                added_count += 1

    xml_text, assets = build_scene_xml(
        theta_deg=theta_deg,
        gravity_proxy=False,
        wall_half_len=wall_half_len,
        corner_radius_m=0.0,
        visual_offwidth=PANEL_W,
        visual_offheight=PANEL_H,
        visual_offsamples=4,
        extra_visuals_fn=_extra_visuals,
    )
    xml_sha = sha256(xml_text.encode("utf-8")).hexdigest()
    root = ET.fromstring(xml_text)
    _ensure_visual_settings(root, PANEL_W, PANEL_H, offsamples=4)
    rm = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    info = dict(
        source_xml_sha256=xml_sha,
        same_source_builder="atmo_r35.scene.build_scene_xml",
        visual_only_geoms_added=added_count,
        offwidth=PANEL_W,
        offheight=PANEL_H,
        offsamples=4,
    )
    return rm, info


def _build_wall_plant_and_ctrl(
    summary: dict[str, Any],
    panel: dict[str, Any] | None = None,
    record_history: bool = True,
):
    """Reconstruct exact ClimbPlant + controller from a saved runs/climb_*/summary.json."""
    from atmo_r35.controllers import FreeTiltRevPropController

    ctrl_cls = str(summary["controller_class"])
    spec = dict(summary["spec"])
    wall_hlen = float(panel["wall_half_len"]) if (panel and "wall_half_len" in panel) else float(summary.get("wall_half_len_m", 16.0))
    along_m = float(panel["along_m"]) if (panel and "along_m" in panel) else float(summary.get("along_m", 2.0))
    seed = int(summary.get("seed", 3500))
    dur_s = float(spec.get("duration_s", spec.get("dur", 12.0)))

    if ctrl_cls == "BroadsideWallController":
        plant = ClimbPlant(
            theta_deg=float(spec["theta_deg"]),
            prop_mode=str(spec["prop_mode"]),
            orientation=str(spec["orientation"]),
            eta_rev=float(spec["eta_rev"]),
            alpha_init_deg=tuple(spec["alpha_deg"]),
            swing_init_deg=tuple(spec["swing_deg"]),
            init_yaw_deg=float(spec["init_yaw_deg"]),
            soc_init=float(spec["soc_init"]),
            init_prop_rad_s=summary["init_prop_rad_s"],
            along_m=along_m,
            wall_half_len=wall_hlen,
            seed=seed,
            record_history=record_history,
            max_substeps=int(round(dur_s * 1200.0)) + 240,
            gravity_proxy=False,
            early_stop=False,
        )
        ctrl = BroadsideWallController(
            mode=str(spec["case_id"]).replace("climb_broadside_", ""),
            target_yaw_deg=float(spec["init_yaw_deg"]),
            alpha_deg=tuple(spec["alpha_deg"]),
            swing_deg=tuple(spec["swing_deg"]),
            forces_N=tuple(spec["forces_N"]),
            eta_rev=float(spec["eta_rev"]),
            use_high_side_guard=False,
            use_prop_yaw_trim=bool(spec["use_prop_yaw_trim"]),
            kp_yaw=float(spec["kp_yaw"]),
            kd_yaw=float(spec["kd_yaw"]),
        )
        return plant, ctrl, dur_s, wall_hlen, along_m

    if ctrl_cls == "FreeTiltRevPropController" and "kind" not in spec:
        eta = float(summary.get("eta_rev", 1.0))
        plant = ClimbPlant(
            theta_deg=float(spec["theta_deg"]),
            prop_mode="rev_prop",
            orientation="belly",
            eta_rev=eta,
            alpha_init_deg=(float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"])),
            init_yaw_deg=float(summary.get("init_yaw_deg", 0.0)),
            init_prop_rad_s=summary["init_prop_rad_s"],
            along_m=along_m,
            wall_half_len=wall_hlen,
            seed=seed,
            record_history=record_history,
            max_substeps=int(round(dur_s * 1200.0)) + 240,
            gravity_proxy=False,
            early_stop=False,
        )
        ctrl = FreeTiltRevPropController(
            mode=str(spec.get("mode", "belly_press")),
            alpha_f_deg=float(spec["alpha_f_deg"]),
            alpha_r_deg=float(spec["alpha_r_deg"]),
            f_f_N=float(spec["f_f_N"]),
            f_r_N=float(spec["f_r_N"]),
            eta_rev=eta,
            rate=float(spec["rate"]),
        )
        return plant, ctrl, dur_s, wall_hlen, along_m

    # Standard climb_scan spec (pos_prop / rev_prop)
    p, c = _build_plant_and_ctrl(spec, record_history=record_history)
    return p, c, dur_s, wall_hlen, along_m


def _traj_sha256(traj: dict[str, np.ndarray]) -> str:
    """Compute SHA-256 over full 1200 Hz key physical arrays for bit-exact isolation proof."""
    h = sha256()
    for key in ("t", "s_T", "s_com", "z_com", "wall_loads", "thrust_N", "tilt_deg", "flight_V", "max_esc_A"):
        arr = np.ascontiguousarray(traj[key], dtype=np.float64)
        h.update(key.encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _draw_wall_hud(
    rgb: np.ndarray,
    panel: dict[str, Any],
    snap: dict[str, Any],
    theta_deg: float,
    fonts: dict[str, ImageFont.FreeTypeFont],
    ended: bool,
) -> Image.Image:
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    in_4w = bool(snap["in_4w_pos"])
    is_fail = (panel["badge"] == "FAIL")
    is_hold = (panel["badge"] == "HOLD")

    # Top header bar
    draw.rectangle([0, 0, PANEL_W, 28], fill=(10, 15, 24, 212))
    if ended:
        badge_text = "ENDED"
        badge_bg = (180, 62, 42, 232) if is_fail else ((186, 126, 28, 232) if is_hold else (26, 134, 68, 232))
    elif is_fail:
        badge_text = "FAIL"
        badge_bg = (196, 52, 44, 240)
    elif is_hold:
        badge_text = "HOLD" if in_4w else "RUN"
        badge_bg = (186, 126, 28, 240) if in_4w else (38, 108, 178, 230)
    elif in_4w:
        badge_text = "4W+"
        badge_bg = (22, 146, 70, 240)
    else:
        badge_text = "RUN"
        badge_bg = (38, 108, 178, 230)

    draw.rounded_rectangle([PANEL_W - 50, 5, PANEL_W - 5, 23], radius=3, fill=badge_bg)
    draw.text((PANEL_W - 27.5, 14), badge_text, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="mm")
    draw.text((6, 2), panel["title"], font=fonts["title"], fill=(242, 246, 252, 255))
    draw.text((6, 16), f"{panel['subtitle']} | th={theta_deg:.1f}°", font=fonts["sub"], fill=(195, 210, 226, 255))

    if ended:
        tag = "ENDED / FAIL" if is_fail else ("ENDED / HOLD" if is_hold else "ENDED")
        tag_bg = (180, 56, 42, 228) if is_fail else ((186, 126, 28, 228) if is_hold else (26, 134, 68, 225))
        draw.rounded_rectangle([PANEL_W - 100, 33, PANEL_W - 6, 51], radius=3, fill=tag_bg)
        draw.text((PANEL_W - 53, 42), tag, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="mm")

    # Bottom 2-line HUD (compact, high-contrast)
    draw.rectangle([0, PANEL_H - 28, PANEL_W, PANEL_H], fill=(10, 15, 24, 220))
    wl = snap["wall_loads_N"]
    flag = "4W+" if in_4w else "---"
    flag_col = (102, 240, 148, 255) if in_4w else (255, 168, 120, 255)
    nw = int(snap["nw_con"])
    gc_i = int(snap["g_con"])
    line1 = (
        f"st={snap['step']:5d} t={snap['t_s']:5.2f}s "
        f"s={snap['s_T_m']:5.2f}m dz={snap['dz_com_m']:+6.3f}m "
        f"g={gc_i} nw={nw}"
    )
    line2 = (
        f"Fn=[{wl[0]:4.1f},{wl[1]:4.1f},{wl[2]:4.1f},{wl[3]:4.1f}] "
        f"E={snap['esc_A']:4.1f}A V={snap['flight_V']:4.1f}V [{flag}]"
    )
    draw.text((6, PANEL_H - 25), line1, font=fonts["hud"], fill=(242, 246, 252, 255))
    draw.text((6, PANEL_H - 13), line2, font=fonts["hud"], fill=(255, 118, 118, 255) if nw > 0 else flag_col)

    draw.rectangle([0, 0, PANEL_W - 1, PANEL_H - 1], outline=(70, 82, 98, 255), width=1)
    return Image.alpha_composite(img, overlay).convert("RGB")


def _compare_raw_csv_gz(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Strictly compare two raw.csv.gz files cell-by-cell and return max abs diff."""
    with gzip.open(path_a, "rt", encoding="utf-8") as fa, gzip.open(path_b, "rt", encoding="utf-8") as fb:
        ra = csv.reader(fa)
        rb = csv.reader(fb)
        ha = next(ra)
        hb = next(rb)
        if ha != hb:
            raise AssertionError(f"Header mismatch: {ha} vs {hb}")
        max_diff = 0.0
        max_col: str | None = None
        max_row = -1
        n_rows = 0
        for row_i, (la, lb) in enumerate(zip(ra, rb)):
            if len(la) != len(lb):
                raise AssertionError(f"Row {row_i} length mismatch: {len(la)} vs {len(lb)}")
            for ci, (va, vb) in enumerate(zip(la, lb)):
                if va == vb:
                    continue
                try:
                    d = abs(float(va) - float(vb))
                except ValueError as exc:
                    raise AssertionError(f"String mismatch at row={row_i} col={ha[ci]}: {va!r} vs {vb!r}") from exc
                if d > max_diff:
                    max_diff = d
                    max_col = ha[ci]
                    max_row = row_i
            n_rows += 1
        if next(ra, None) is not None or next(rb, None) is not None:
            raise AssertionError(f"Row count mismatch after {n_rows} rows")
    return dict(
        rows=n_rows,
        cols=len(ha),
        max_abs_diff=float(max_diff),
        max_diff_col=max_col,
        max_diff_row=max_row,
        exact_zero=(max_diff == 0.0),
        pass_lt_1e12=(max_diff < 1e-12),
    )


def _draw_obstacle_hud(
    rgb: np.ndarray,
    panel: dict[str, Any],
    snap: dict[str, Any],
    x_goal_m: float,
    fonts: dict[str, ImageFont.FreeTypeFont],
    ended: bool,
) -> Image.Image:
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top title strip
    draw.rectangle([0, 0, PANEL_W, 28], fill=(10, 15, 24, 212))
    goal_ok = bool(snap["goal_ok"])
    badge_text = "GOAL" if goal_ok else "RUN"
    badge_bg = (22, 146, 70, 240) if goal_ok else (38, 108, 178, 230)
    if ended and goal_ok:
        badge_text = "ENDED"
    draw.rounded_rectangle([PANEL_W - 50, 5, PANEL_W - 5, 23], radius=3, fill=badge_bg)
    draw.text((PANEL_W - 27.5, 14), badge_text, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="mm")

    draw.text((6, 2), panel["title"], font=fonts["title"], fill=(242, 246, 252, 255))
    sub_str = f"{panel['subtitle']} | {snap['phase']}"
    draw.text((6, 16), sub_str, font=fonts["sub"], fill=(195, 210, 226, 255))

    # Optional subtle ENDED/GOAL tag below top-right badge when holding final frame
    if ended:
        tag = "ENDED / GOAL" if goal_ok else "ENDED"
        tag_bg = (22, 146, 70, 225) if goal_ok else (180, 62, 42, 225)
        draw.rounded_rectangle([PANEL_W - 102, 33, PANEL_W - 6, 51], radius=3, fill=tag_bg)
        draw.text((PANEL_W - 54, 42), tag, font=fonts["badge"], fill=(255, 255, 255, 255), anchor="mm")

    # Progress bar along top of bottom 2-line HUD
    frac = max(0.0, min(1.0, float(snap["x"]) / max(0.1, x_goal_m)))
    bar_col = (74, 222, 128, 255) if goal_ok else (96, 165, 250, 255)
    draw.rectangle([0, PANEL_H - 30, PANEL_W, PANEL_H - 28], fill=(55, 65, 81, 235))
    draw.rectangle([0, PANEL_H - 30, int(PANEL_W * frac), PANEL_H - 28], fill=bar_col)

    # Bottom minimal 2-line HUD
    draw.rectangle([0, PANEL_H - 28, PANEL_W, PANEL_H], fill=(10, 15, 24, 218))
    goal_flag = "GOAL" if goal_ok else "----"
    nw_cnt = int(snap["nw_cnt"])
    nw_col = (255, 118, 118, 255) if nw_cnt > 0 else (210, 226, 242, 255)
    line1 = (
        f"step={snap['step']:5d} t={snap['t_s']:5.2f}s "
        f"x={snap['x']:5.2f}/{x_goal_m:4.1f}m "
        f"r={snap['roll_deg']:+5.1f}° p={snap['pitch_deg']:+5.1f}°"
    )
    line2 = (
        f"nw={nw_cnt:2d}  ESC={snap['esc_A']:4.1f}A  "
        f"V={snap['flight_V']:5.2f}V  a={snap['alpha_avg_deg']:4.1f}°  [{goal_flag}]"
    )
    draw.text((6, PANEL_H - 25), line1, font=fonts["hud"], fill=(242, 246, 252, 255))
    draw.text((6, PANEL_H - 13), line2, font=fonts["hud"], fill=nw_col)

    # Thin border separating 2x2 tiles
    draw.rectangle([0, 0, PANEL_W - 1, PANEL_H - 1], outline=(70, 82, 98, 255), width=1)
    return Image.alpha_composite(img, overlay).convert("RGB")


def _encode_mp4_adaptive(
    frames_dir: Path,
    out_mp4: Path,
    *,
    fps_str: str,
    preset: str = "slow",
    init_crf: int = 26,
    target_min_mib: float = 1.2,
    target_max_mib: float = 2.2,
    max_attempts: int = 4,
) -> tuple[int, int]:
    """Encode PNG sequence to H.264/yuv420p MP4 with adaptive CRF targeting size window."""
    used_crf = int(init_crf)
    video_bytes = 0
    for attempt in range(max_attempts):
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-framerate", fps_str,
            "-i", str(frames_dir / "frame_%04d.png"),
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(used_crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-threads", "2",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
        video_bytes = int(out_mp4.stat().st_size)
        mib = video_bytes / (1024.0 * 1024.0)
        print(
            f"[encode] attempt={attempt+1} crf={used_crf} size={video_bytes} B ({mib:.3f} MiB)",
            flush=True,
        )
        if mib > target_max_mib and used_crf < 34:
            used_crf = min(34, used_crf + 3)
        elif mib < target_min_mib and used_crf > 18:
            used_crf = max(18, used_crf - 3)
        else:
            break
    return video_bytes, used_crf


def _update_video_meta(section_key: str, section_obj: dict[str, Any], tmp_dir_cleaned: bool) -> dict[str, Any]:
    """Merge a video section (`obstacle` or `wall_climb`) into unified compact video_meta.json."""
    existing: dict[str, Any] = {}
    if META_PATH.exists():
        try:
            existing = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    videos = existing.get("videos") if isinstance(existing.get("videos"), dict) else {}
    videos[section_key] = section_obj

    total_bytes = sum(int(v.get("video_bytes", 0)) for v in videos.values() if isinstance(v, dict))
    all_zd = all(
        all(
            bool(pzd.get("pass_lt_1e12", False))
            for pzd in (v.get("recording_on_vs_off_zero_diff") or {}).values()
            if isinstance(pzd, dict)
        )
        for v in videos.values()
        if isinstance(v, dict)
    )

    meta_obj = dict(
        schema_version="r35-video-meta-v1",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tmp_dir_cleaned=bool(tmp_dir_cleaned),
        total_video_bytes=int(total_bytes),
        total_video_mib=round(total_bytes / (1024.0 * 1024.0), 4),
        all_zero_diff_pass=bool(all_zd),
        videos=videos,
    )
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(
        json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return meta_obj


def _simulate_and_capture_obstacle_panel(
    panel: dict[str, Any],
    on_runs_dir: Path,
    *,
    capture_frames: bool = True,
    preview_t_s: float | None = None,
) -> dict[str, Any]:
    """Run one exact 1200 Hz obstacle_scan episode with isolated rendering."""
    scene = str(panel["scene"])
    level = str(panel["level"])
    seed = int(panel["seed"])
    case_id = str(panel["case_id"])
    spec = SCENE_SPECS[scene]
    dur_s = float(spec["timeout_s"])
    x_goal = float(spec["x_goal_m"])
    theta_wall = float(spec.get("theta_deg_default") or 8.0)

    dr = sample_dr_params(level, seed=seed, scene=scene, jetson_hz=50, stm32_hz=300)
    plant = MultiScenePlant(
        scene,
        dr,
        theta_deg=theta_wall,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=0.0,
        alpha_init_deg=(90.0, 90.0),
        init_prop_rad_s=0.0,
        ground_start=True,
    )
    sensors = OnboardSensorSuite(dr)
    sensors.reset(plant.pos0)
    link = LinkScheduler(dr)
    jetson = JetsonOuterLoopNode(
        scene=scene,
        jetson_hz=50,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=0.0,
        theta_wall_deg=theta_wall,
        ground_start=True,
        enable_terrain_air_fallback=True,
        force_terrain_strategy=None,
        plan_override=None,
    )
    init_pkt = jetson.make_init_packet()
    link.reset(init_cmd=init_pkt)
    stm32 = Stm32InnerLoopNode(
        stm32_hz=300,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=0.0,
        theta_wall_deg=theta_wall,
    )
    stm32.reset(init_alpha_deg=(90.0, 90.0), init_force_N=None)

    # Strictly isolated same-source render model & data
    rm, rm_info = _build_obstacle_render_model(scene, dr, theta_wall)
    rd = mj.MjData(rm)
    ren = mj.Renderer(rm, height=PANEL_H, width=PANEL_W)

    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.distance = float(panel["cam_dist"])
    cam.azimuth = float(panel["cam_azimuth"])
    cam.elevation = float(panel["cam_elevation"])

    # Smooth low-frequency lateral/vertical follow state (no jitter)
    cam_x = float(plant.data.qpos[0]) + float(panel["cam_lead_x"])
    cam_z = max(0.28, float(plant.data.qpos[2]) * float(panel["cam_z_gain"]) + float(panel["cam_z_bias"]))
    cam_alpha = 1.0 - math.exp(-(OBS_SUBSTEPS_PER_FRAME * DT_SUB) / float(panel["cam_tau_s"]))

    def _render_current(px: float, pz: float, snap_cam: bool = False) -> np.ndarray:
        nonlocal cam_x, cam_z
        tgt_x = px + float(panel["cam_lead_x"])
        tgt_z = max(0.28, pz * float(panel["cam_z_gain"]) + float(panel["cam_z_bias"]))
        if snap_cam:
            cam_x, cam_z = tgt_x, tgt_z
        else:
            cam_x += cam_alpha * (tgt_x - cam_x)
            cam_z += cam_alpha * (tgt_z - cam_z)
        cam.lookat[:] = [cam_x, 0.0, cam_z]
        rd.qpos[:] = plant.data.qpos
        rd.qvel[:] = plant.data.qvel
        mj.mj_forward(rm, rd)
        ren.update_scene(rd, camera=cam)
        return ren.render().copy()

    n_sub_max = int(round(dur_s * 1200.0))
    k_stm = link.substeps_per_stm32
    k_jet = link.substeps_per_jetson
    cur_cmd_tilt = [90.0, 90.0, 90.0, 90.0]
    cur_cmd_swing = [0.0, 0.0, 0.0, 0.0]
    cur_cmd_wheel = [0.0, 0.0, 0.0, 0.0]
    cur_cmd_prop = (SPIN * plant.data.ctrl[3::4]).tolist()

    goal_ok = False
    t_goal_s: float | None = None
    prev_nw_events = 0
    last_phase = init_pkt.phase
    last_wd = 0
    raw_rows: list[list[Any]] = []
    frames_rgb: list[np.ndarray] = []
    frames_snap: list[dict[str, Any]] = []
    preview_step = int(round(preview_t_s * 1200.0)) if preview_t_s is not None else -1

    try:
        for step in range(n_sub_max):
            plant.apply_command(cur_cmd_tilt, cur_cmd_swing, cur_cmd_wheel, cur_cmd_prop)
            plant.step_substep()

            d = plant.data
            px = float(d.qpos[0])
            py = float(d.qpos[1])
            pz = float(d.qpos[2])
            vx = float(d.qvel[0])
            vy = float(d.qvel[1])
            vz = float(d.qvel[2])
            R = d.xmat[plant.base].reshape(3, 3)
            roll_r, pitch_r, yaw_r = _euler_from_mat(R)
            r_deg = math.degrees(roll_r)
            p_deg = math.degrees(pitch_r)
            y_deg = math.degrees(yaw_r)
            mA = float(np.max(plant.motor_A))
            eA = float(np.max(plant.esc_A))
            fV = float(plant.power["flight"]["V"])
            gV = float(plant.power["ground"]["V"])
            t_now = plant.t_s
            f_sum = float(np.sum(plant.force))

            nw_this_step = 1 if plant.nonwheel_events > prev_nw_events else 0
            prev_nw_events = plant.nonwheel_events
            if not goal_ok and px >= x_goal:
                goal_ok = True
                t_goal_s = t_now

            alpha_avg = 0.0
            is_raw = (step % OBS_RAW_STRIDE == 0)
            if is_raw:
                alpha_avg = float(np.mean(-SIDE * np.rad2deg(d.qpos[plant.q[0]])))
                raw_rows.append(
                    [
                        f"{t_now:.5f}",
                        last_phase,
                        int(last_wd),
                        f"{px:.4f}",
                        f"{py:.4f}",
                        f"{pz:.4f}",
                        f"{vx:.4f}",
                        f"{vy:.4f}",
                        f"{vz:.4f}",
                        f"{r_deg:.2f}",
                        f"{p_deg:.2f}",
                        f"{y_deg:.2f}",
                        f"{alpha_avg:.2f}",
                        f"{fV:.3f}",
                        f"{gV:.3f}",
                        f"{mA:.2f}",
                        f"{eA:.2f}",
                        f"{f_sum:.2f}",
                        nw_this_step,
                    ]
                )

            if capture_frames and (step % OBS_SUBSTEPS_PER_FRAME == 0):
                rgb = _render_current(px, pz, snap_cam=(step == 0))
                frames_rgb.append(rgb)
                frames_snap.append(
                    dict(
                        step=int(step),
                        t_s=round(float(f"{t_now:.5f}"), 5),
                        x=round(float(f"{px:.4f}"), 4),
                        y=round(float(f"{py:.4f}"), 4),
                        z=round(float(f"{pz:.4f}"), 4),
                        roll_deg=round(r_deg, 2),
                        pitch_deg=round(p_deg, 2),
                        alpha_avg_deg=round(alpha_avg, 2),
                        nw_cnt=int(plant.nonwheel_events),
                        esc_A=round(eA, 2),
                        flight_V=round(fV, 3),
                        goal_ok=bool(goal_ok),
                        phase=str(last_phase),
                    )
                )
            elif (not capture_frames) and step == preview_step:
                rgb = _render_current(px, pz, snap_cam=True)
                if not is_raw:
                    alpha_avg = float(np.mean(-SIDE * np.rad2deg(d.qpos[plant.q[0]])))
                frames_rgb.append(rgb)
                frames_snap.append(
                    dict(
                        step=int(step),
                        t_s=round(float(f"{t_now:.5f}"), 5),
                        x=round(float(f"{px:.4f}"), 4),
                        y=round(float(f"{py:.4f}"), 4),
                        z=round(float(f"{pz:.4f}"), 4),
                        roll_deg=round(r_deg, 2),
                        pitch_deg=round(p_deg, 2),
                        alpha_avg_deg=round(alpha_avg, 2),
                        nw_cnt=int(plant.nonwheel_events),
                        esc_A=round(eA, 2),
                        flight_V=round(fV, 3),
                        goal_ok=bool(goal_ok),
                        phase=str(last_phase),
                    )
                )
                break

            # --- STM32 inner loop ---
            if (step + 1) % k_stm == 0:
                s_in = plant.sensor_inputs()
                frame = sensors.sample(**s_in)
                j_pkt, wd, age_s = link.poll_stm32(frame.t_s)
                last_wd = int(wd)
                if j_pkt is not None:
                    last_phase = j_pkt.phase
                (act, telem), dt_ns = measure_call(stm32.step, frame, j_pkt, wd, age_s)
                link.record_stm32_ns(dt_ns)
                link.send_s2j(telem)

                cur_cmd_tilt = act.tilt_deg
                cur_cmd_swing = act.swing_deg
                cur_cmd_wheel = act.wheel_rad_s
                cur_cmd_prop = act.prop_rad_s

                if (
                    goal_ok
                    and px >= x_goal + 0.20
                    and abs(p_deg) < 15.0
                    and abs(r_deg) < 15.0
                    and jetson._air_state in ("GROUND", "SLOPE", "STEP_HOP", "ASYM_MORPH", "DONE", "WALL_CLIMB")
                ):
                    break

            # --- Jetson outer loop ---
            if (step + 1) % k_jet == 0:
                s_pkt, _ = link.poll_jetson(plant.t_s)
                j_out, dt_ns = measure_call(jetson.step, plant.t_s, s_pkt)
                link.record_jetson_ns(dt_ns)
                link.send_j2s(j_out)
    finally:
        ren.close()

    zero_diff: dict[str, Any] | None = None
    if capture_frames:
        on_csv = on_runs_dir / f"obs_{case_id}" / "raw.csv.gz"
        on_csv.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(on_csv, "wt", encoding="utf-8", newline="") as gz:
            wr = csv.writer(gz)
            wr.writerow(
                [
                    "t_s", "phase", "wd", "x", "y", "z", "vx", "vy", "vz",
                    "roll_deg", "pitch_deg", "yaw_deg", "alpha_avg_deg",
                    "flight_V", "ground_V", "max_motor_A", "max_esc_A",
                    "thrust_sum_N", "nw_con",
                ]
            )
            wr.writerows(raw_rows)
        baseline_csv = RUNS_DIR / f"obs_{case_id}" / "raw.csv.gz"
        cmp_res = _compare_raw_csv_gz(on_csv, baseline_csv)
        zero_diff = dict(
            baseline_raw_csv_gz=str(baseline_csv.relative_to(ROOT)),
            on_raw_csv_bytes=int(on_csv.stat().st_size),
            **cmp_res,
        )

    baseline_summary_path = RUNS_DIR / f"obs_{case_id}" / "summary.json"
    bs = json.loads(baseline_summary_path.read_text(encoding="utf-8")) if baseline_summary_path.exists() else {}

    out = dict(
        panel=panel,
        x_goal_m=x_goal,
        render_model_info=rm_info,
        frames_rgb=frames_rgb,
        frames_snap=frames_snap,
        zero_diff=zero_diff,
        goal_ok=goal_ok,
        t_goal_s=(None if t_goal_s is None else round(t_goal_s, 4)),
        eval_summary=dict(
            x_goal_m=bs.get("x_goal_m", x_goal),
            goal_ok=bs.get("goal_ok", goal_ok),
            t_goal_s=bs.get("t_goal_s"),
            t_end_s=bs.get("t_end_s"),
            max_roll_deg=bs.get("max_roll_deg"),
            max_pitch_deg=bs.get("max_pitch_deg"),
            no_flip=bs.get("no_flip"),
            nonwheel_events=bs.get("nonwheel_events"),
            peak_motor_A=bs.get("peak_motor_A"),
            peak_esc_A=bs.get("peak_esc_A"),
            min_flight_V=bs.get("min_flight_V"),
            min_ground_V=bs.get("min_ground_V"),
            strict_pass=bs.get("strict_pass"),
            oracle=bool(bs.get("oracle", False)),
            mode_history=bs.get("mode_history"),
        ),
    )
    del plant, sensors, link, jetson, stm32, rm, rd, raw_rows
    gc.collect()
    return out


def _run_wall_panel_isolated(
    panel: dict[str, Any],
    on_runs_dir: Path,
    *,
    capture_frames: bool = True,
    preview_t_s: float | None = None,
) -> dict[str, Any]:
    """Run exact 1200 Hz wall-climb episode, capturing EXACT substep k%96==0 states."""
    run_dir_name = str(panel["run_dir"])
    baseline_dir = RUNS_DIR / run_dir_name
    summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    theta_deg = float(summary["theta_deg"])

    plant, ctrl, dur_s, wall_hlen, along_m = _build_wall_plant_and_ctrl(summary, panel=panel, record_history=True)
    rm, rm_info = _build_wall_render_model(theta_deg=theta_deg, wall_half_len=wall_hlen, along_m=along_m)
    rd = mj.MjData(rm)
    ren = mj.Renderer(rm, height=PANEL_H, width=PANEL_W)

    T, N, _, _ = wall_frame(theta_deg, gravity_proxy=False, wall_half_len=wall_hlen)
    look_pt = WALL_ORIGIN + (along_m + float(panel["cam_lead_s"])) * T + 0.14 * N
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look_pt
    cam.distance = float(panel["cam_dist"])
    cam.azimuth = float(panel["cam_azimuth"])
    cam.elevation = float(panel["cam_elevation"])

    def _render_state(qpos_arr: np.ndarray, qvel_arr: np.ndarray) -> np.ndarray:
        rd.qpos[:] = qpos_arr
        rd.qvel[:] = qvel_arr
        mj.mj_forward(rm, rd)
        ren.update_scene(rd, camera=cam)
        return ren.render().copy()

    # Exact substep-level stepping hook: mirror ClimbPlant.step_direct without touching physics math!
    n_ticks = int(round(dur_s / DT_CTRL))
    preview_k = int(round(preview_t_s * 1200.0)) if preview_t_s is not None else -1
    frames_rgb: list[np.ndarray] = []
    frames_snap: list[dict[str, Any]] = []
    captured_k: list[int] = []

    m, d = plant.model, plant.data
    try:
        for tick in range(n_ticks):
            cmd = ctrl.command(plant)
            plant.touch[:] = False
            for _ in range(SUBSTEPS):
                plant._control(cmd)
                plant._aero()
                plant._limits()
                mj.mj_step(m, d)
                plant._ledger()
                plant.steps += 1

                fn_wall, ft_wall, has_ground, has_nonwheel = plant._contacts(record_events=True)
                pos = d.qpos[:3]
                vel = d.qvel[:3]
                com = d.subtree_com[plant.base]
                head_err, roll_err = plant.attitude_errors()
                s_delta = plant.signed_delta_deg()
                t_s = plant.steps * DT_SUB
                s_T = float(np.dot(pos - plant.wall_origin, plant.T))
                s_com = float(np.dot(com - plant.wall_origin, plant.T))
                z_com_phys = float(com[2])
                max_m_A = float(np.max(plant.motor_A))
                max_e_A = float(np.max(plant.esc_A))
                f_V = float(plant.power["flight"]["V"])
                g_V = float(plant.power["ground"]["V"])
                tilt_now = -SIDE * np.rad2deg(d.qpos[plant.q[0]])

                if plant.record_history and plant._idx < plant.max_substeps:
                    k = plant._idx
                    b = plant._buf
                    b["t"][k] = t_s
                    b["pos"][k] = pos
                    b["s_T"][k] = s_T
                    b["s_com"][k] = s_com
                    b["z_base"][k] = float(pos[2])
                    b["z_com"][k] = z_com_phys
                    b["y_base"][k] = float(pos[1])
                    b["v_T"][k] = float(np.dot(vel, plant.T))
                    b["v_N"][k] = float(np.dot(vel, plant.N))
                    b["head_err_deg"][k] = head_err
                    b["max_roll_err_deg"][k] = roll_err
                    b["signed_delta_deg"][k] = s_delta
                    b["wheel_loads"][k] = plant.load
                    b["wall_loads"][k] = plant.wall_load
                    b["ground_contact"][k] = has_ground
                    b["nonwheel_contact"][k] = has_nonwheel
                    b["fn_wall_N"][k] = fn_wall
                    b["ft_wall_N"][k] = ft_wall
                    b["thrust_N"][k] = plant.force
                    b["prop_rad_s"][k] = SPIN * d.qvel[plant.v[3]]
                    b["tilt_deg"][k] = tilt_now
                    b["tilt_tau_Nm"][k] = -SIDE * d.actuator_force[::4]
                    b["swing_deg"][k] = np.rad2deg(d.qpos[plant.q[1]])
                    b["wheel_rad_s"][k] = SIDE * d.qvel[plant.v[2]]
                    b["wheel_tau_Nm"][k] = SIDE * d.actuator_force[2::4]
                    b["flight_V"][k] = f_V
                    b["flight_A"][k] = float(plant.power["flight"]["A"])
                    b["flight_Wh"][k] = float(plant.power["flight"]["Wh"])
                    b["ground_V"][k] = g_V
                    b["ground_A"][k] = float(plant.power["ground"]["A"])
                    b["ground_Wh"][k] = float(plant.power["ground"]["Wh"])
                    b["max_motor_A"][k] = max_m_A
                    b["max_esc_A"][k] = max_e_A
                    plant._idx = k + 1

                    # Capture EXACT buffer indices k % 96 == 0 (strict subset of stride=4 CSV rows!)
                    if capture_frames and (k % WALL_SUBSTEPS_PER_FRAME == 0):
                        frames_rgb.append(_render_state(d.qpos, d.qvel))
                        captured_k.append(k)
                        z0 = float(b["z_com"][0])
                        wl = [round(float(f"{x:.4f}"), 4) for x in plant.wall_load]
                        frames_snap.append(
                            dict(
                                step=int(plant.steps),
                                t_s=round(float(f"{t_s:.5f}"), 5),
                                s_T_m=round(float(f"{s_T:.5f}"), 5),
                                dz_com_m=round(float(z_com_phys - z0), 5),
                                wall_loads_N=wl,
                                g_con=1 if has_ground else 0,
                                nw_con=1 if has_nonwheel else 0,
                                esc_A=round(float(f"{max_e_A:.4f}"), 2),
                                flight_V=round(float(f"{f_V:.4f}"), 3),
                                in_4w_pos=bool(np.all(plant.wall_load > 0.5)),
                            )
                        )
                    elif (not capture_frames) and k == preview_k:
                        frames_rgb.append(_render_state(d.qpos, d.qvel))
                        captured_k.append(k)
                        z0 = float(b["z_com"][0])
                        wl = [round(float(f"{x:.4f}"), 4) for x in plant.wall_load]
                        frames_snap.append(
                            dict(
                                step=int(plant.steps),
                                t_s=round(float(f"{t_s:.5f}"), 5),
                                s_T_m=round(float(f"{s_T:.5f}"), 5),
                                dz_com_m=round(float(z_com_phys - z0), 5),
                                wall_loads_N=wl,
                                g_con=1 if has_ground else 0,
                                nw_con=1 if has_nonwheel else 0,
                                esc_A=round(float(f"{max_e_A:.4f}"), 2),
                                flight_V=round(float(f"{f_V:.4f}"), 3),
                                in_4w_pos=bool(np.all(plant.wall_load > 0.5)),
                            )
                        )
                        break

                lmin = float(np.min(plant.load))
                if lmin < plant.min_wheel_N:
                    plant.min_wheel_N = lmin

            if (not capture_frames) and frames_rgb:
                break
            mj.mj_forward(m, d)
            plant.i += 1
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise FloatingPointError("unstable plant")
            plant._sense()
    finally:
        ren.close()

    zero_diff: dict[str, Any] | None = None
    if capture_frames:
        on_traj = plant.trajectory()
        on_sha = _traj_sha256(on_traj)
        on_run_dir = on_runs_dir / run_dir_name
        save_run_artifacts(on_run_dir, on_traj, dict(case_id=run_dir_name), stride=WALL_RAW_STRIDE)
        cmp_res = _compare_raw_csv_gz(on_run_dir / "raw.csv.gz", baseline_dir / "raw.csv.gz")

        # Pure physics OFF replay for full 1200 Hz SHA-256 bit-exact isolation check
        off_plant, off_ctrl, off_dur, _, _ = _build_wall_plant_and_ctrl(summary, panel=panel, record_history=True)
        off_traj, _, _ = run_climb(off_plant, off_ctrl, off_dur)
        assert off_traj is not None
        off_sha = _traj_sha256(off_traj)
        sha_match = (on_sha == off_sha)

        zero_diff = dict(
            baseline_raw_csv_gz=str((baseline_dir / "raw.csv.gz").relative_to(ROOT)),
            on_raw_csv_bytes=int((on_run_dir / "raw.csv.gz").stat().st_size),
            full_1200hz_on_sha256=on_sha,
            full_1200hz_off_sha256=off_sha,
            full_1200hz_sha256_match=bool(sha_match),
            **cmp_res,
        )
        del off_plant, off_ctrl, off_traj, on_traj

    eval_summary = dict(
        theta_deg=theta_deg,
        init_yaw_deg=float(summary.get("init_yaw_deg", 0.0)),
        prop_mode=summary.get("prop_mode"),
        orientation=summary.get("orientation"),
        controller_class=summary.get("controller_class"),
        wall_load_source=summary.get("wall_load_source"),
        eval_duration_s=summary.get("eval_duration_s"),
        longest_4w_wall_s_gt0p5=summary["four_wheel_wall"]["gt0p5"]["longest_4w_wall_s"],
        longest_4w_up_s_gt0p5=summary["four_wheel_wall"]["gt0p5"].get("longest_4w_up_s"),
        ds_base_m=summary.get("ds_base_m"),
        dz_com_m=summary.get("dz_com_m"),
        pct_no_ground_contact=summary.get("pct_no_ground_contact"),
        pct_no_nonwheel_contact=summary.get("pct_no_nonwheel_contact"),
        nonwheel_events=summary.get("nonwheel_events"),
        peak_esc_A=summary.get("peak_esc_A"),
        min_flight_V=summary.get("min_flight_V"),
        oracle=bool(summary.get("oracle", True)),
        oracle_signals=summary.get("oracle_signals", []),
    )

    out = dict(
        panel=panel,
        theta_deg=theta_deg,
        render_model_info=rm_info,
        frames_rgb=frames_rgb,
        frames_snap=frames_snap,
        zero_diff=zero_diff,
        eval_summary=eval_summary,
    )
    del plant, ctrl, rm, rd
    gc.collect()
    return out


def run_preview_wall(preview_out: Path, t_s: float = 3.0) -> None:
    """Render a single 2x2 wall-climb preview PNG at t_s for camera/lighting/HUD check."""
    fonts = _load_fonts()
    try:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        tiles: list[Image.Image] = []
        for panel in WALL_PANELS:
            res = _run_wall_panel_isolated(
                panel,
                TMP_DIR / "on_runs_wall",
                capture_frames=False,
                preview_t_s=t_s,
            )
            tile = _draw_wall_hud(
                res["frames_rgb"][0],
                panel,
                res["frames_snap"][0],
                res["theta_deg"],
                fonts,
                ended=False,
            )
            tiles.append(tile)
        canvas = Image.new("RGB", (GRID_W, GRID_H))
        canvas.paste(tiles[0], (0, 0))
        canvas.paste(tiles[1], (PANEL_W, 0))
        canvas.paste(tiles[2], (0, PANEL_H))
        canvas.paste(tiles[3], (PANEL_W, PANEL_H))
        preview_out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(preview_out)
        print(f"[preview-wall] saved {preview_out} ({preview_out.stat().st_size} B)", flush=True)
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)


def run_record_wall(
    crf: int = 24,
    preset: str = "slow",
    target_min_mib: float = 0.6,
    target_max_mib: float = 1.5,
) -> None:
    """Record r35_wall_climb_2x2.mp4 with zero-diff + full 1200 Hz SHA-256 verification."""
    t0 = time.perf_counter()
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    fonts = _load_fonts()

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    try:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        on_runs_dir = TMP_DIR / "on_runs_wall"
        frames_dir = TMP_DIR / "frames_wall"
        on_runs_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)

        panel_results: list[dict[str, Any]] = []
        zero_diff_report: dict[str, dict[str, Any]] = {}

        for pi, panel in enumerate(WALL_PANELS):
            tp = time.perf_counter()
            res = _run_wall_panel_isolated(panel, on_runs_dir, capture_frames=True)
            zd = res["zero_diff"]
            assert zd is not None
            zero_diff_report[panel["id"]] = zd
            panel_results.append(res)
            print(
                f"[wall panel {pi}] {panel['id']:22s} th={res['theta_deg']:4.1f}° "
                f"frames={len(res['frames_rgb']):3d} max_diff={zd['max_abs_diff']:.3e} "
                f"csv_zero={zd['exact_zero']} sha_match={zd['full_1200hz_sha256_match']} "
                f"({time.perf_counter()-tp:.1f}s)",
                flush=True,
            )
            if not zd["pass_lt_1e12"]:
                raise AssertionError(f"Zero-diff CSV check failed for {panel['id']}: {zd}")
            if not zd["full_1200hz_sha256_match"]:
                raise AssertionError(f"Full 1200 Hz SHA-256 mismatch for {panel['id']}")

        n_frames = max(len(r["frames_rgb"]) for r in panel_results)
        meta_frames: list[dict[str, Any]] = []

        for fi in range(n_frames):
            step_num = fi * WALL_SUBSTEPS_PER_FRAME + 1
            t_s = round(step_num * DT_SUB, 5)
            canvas = Image.new("RGB", (GRID_W, GRID_H))
            frame_panels_list: list[dict[str, Any]] = []

            for pi, res in enumerate(panel_results):
                panel = res["panel"]
                p_len = len(res["frames_rgb"])
                ended = fi >= p_len
                src_i = fi if not ended else (p_len - 1)
                snap = dict(res["frames_snap"][src_i])
                tile = _draw_wall_hud(
                    res["frames_rgb"][src_i],
                    panel,
                    snap,
                    res["theta_deg"],
                    fonts,
                    ended=ended,
                )
                ox = (pi % 2) * PANEL_W
                oy = (pi // 2) * PANEL_H
                canvas.paste(tile, (ox, oy))
                snap["id"] = panel["id"]
                snap["ended"] = bool(ended)
                frame_panels_list.append(snap)

            canvas.save(frames_dir / f"frame_{fi:04d}.png")
            meta_frames.append(
                dict(
                    frame_index=fi,
                    step=step_num,
                    t_s=t_s,
                    panels=frame_panels_list,
                )
            )

        for res in panel_results:
            res["frames_rgb"].clear()

        video_bytes, used_crf = _encode_mp4_adaptive(
            frames_dir,
            WALL_VIDEO_PATH,
            fps_str=WALL_FPS_STR,
            preset=preset,
            init_crf=crf,
            target_min_mib=target_min_mib,
            target_max_mib=target_max_mib,
            max_attempts=4,
        )
        video_sha = _sha256_file(WALL_VIDEO_PATH)

        panel_specs = [
            dict(
                id=res["panel"]["id"],
                position=res["panel"]["position"],
                title=res["panel"]["title"],
                run_dir=res["panel"]["run_dir"],
                theta_deg=res["theta_deg"],
                oracle=res["eval_summary"]["oracle"],
                oracle_signals=res["eval_summary"]["oracle_signals"],
                camera=dict(
                    type="free_fixed_world",
                    distance_m=res["panel"]["cam_dist"],
                    azimuth_deg=res["panel"]["cam_azimuth"],
                    elevation_deg=res["panel"]["cam_elevation"],
                    lead_s_m=res["panel"]["cam_lead_s"],
                ),
                render_model=res["render_model_info"],
                eval=res["eval_summary"],
                recording_on_vs_off_zero_diff=zero_diff_report[res["panel"]["id"]],
            )
            for res in panel_results
        ]

        wall_section = dict(
            video_path=str(WALL_VIDEO_PATH.relative_to(ROOT)),
            video_sha256=video_sha,
            video_bytes=video_bytes,
            video_mib=round(video_bytes / (1024.0 * 1024.0), 4),
            resolution=f"{GRID_W}x{GRID_H}",
            panel_resolution=f"{PANEL_W}x{PANEL_H}",
            layout="2x2",
            fps=WALL_FPS_FLOAT,
            fps_rational=WALL_FPS_STR,
            substeps_per_frame=WALL_SUBSTEPS_PER_FRAME,
            physics_hz=1200,
            total_frames=n_frames,
            duration_s=round(n_frames / WALL_FPS_FLOAT, 4),
            codec="h264 (libx264, yuv420p)",
            crf=used_crf,
            preset=preset,
            wall_elapsed_s=round(time.perf_counter() - t0, 2),
            panel_specs=panel_specs,
            recording_on_vs_off_zero_diff=zero_diff_report,
            frames=meta_frames,
        )
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    tmp_cleaned = not TMP_DIR.exists()
    meta_obj = _update_video_meta("wall_climb", wall_section, tmp_dir_cleaned=tmp_cleaned)
    print(
        f"[done wall_climb] path={WALL_VIDEO_PATH} bytes={wall_section['video_bytes']} "
        f"({wall_section['video_mib']:.3f} MiB) duration={wall_section['duration_s']}s "
        f"frames={wall_section['total_frames']} crf={wall_section['crf']} "
        f"all_zero_diff={meta_obj['all_zero_diff_pass']} tmp_cleaned={tmp_cleaned} "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def run_preview_obstacle(preview_out: Path, t_s: float = 8.0) -> None:
    """Render a single 2x2 preview PNG at t_s for visual camera/HUD sanity check."""
    fonts = _load_fonts()
    try:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        tiles: list[Image.Image] = []
        for panel in OBSTACLE_PANELS:
            res = _simulate_and_capture_obstacle_panel(
                panel,
                TMP_DIR / "on_runs",
                capture_frames=False,
                preview_t_s=t_s,
            )
            tile = _draw_obstacle_hud(
                res["frames_rgb"][0],
                panel,
                res["frames_snap"][0],
                res["x_goal_m"],
                fonts,
                ended=False,
            )
            tiles.append(tile)
        canvas = Image.new("RGB", (GRID_W, GRID_H))
        canvas.paste(tiles[0], (0, 0))
        canvas.paste(tiles[1], (PANEL_W, 0))
        canvas.paste(tiles[2], (0, PANEL_H))
        canvas.paste(tiles[3], (PANEL_W, PANEL_H))
        preview_out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(preview_out)
        print(f"[preview-obstacle] saved {preview_out} ({preview_out.stat().st_size} B)", flush=True)
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)


def run_record_obstacle(
    crf: int = 26,
    preset: str = "slow",
    target_min_mib: float = 1.2,
    target_max_mib: float = 2.2,
) -> None:
    """Record r35_obstacle_2x2.mp4 with zero-diff check and merge into video_meta.json."""
    t0 = time.perf_counter()
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    fonts = _load_fonts()

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    try:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        on_runs_dir = TMP_DIR / "on_runs"
        frames_dir = TMP_DIR / "frames"
        on_runs_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)

        panel_results: list[dict[str, Any]] = []
        zero_diff_report: dict[str, dict[str, Any]] = {}

        for pi, panel in enumerate(OBSTACLE_PANELS):
            tp = time.perf_counter()
            res = _simulate_and_capture_obstacle_panel(panel, on_runs_dir, capture_frames=True)
            zd = res["zero_diff"]
            assert zd is not None
            zero_diff_report[panel["id"]] = zd
            panel_results.append(res)
            print(
                f"[obs panel {pi}] {panel['id']:32s} frames={len(res['frames_rgb']):3d} "
                f"goal={str(res['goal_ok']):5s} nw={res['eval_summary']['nonwheel_events']} "
                f"max_diff={zd['max_abs_diff']:.3e} zero={zd['exact_zero']} ({time.perf_counter()-tp:.1f}s)",
                flush=True,
            )
            if not zd["pass_lt_1e12"]:
                raise AssertionError(f"Zero-diff check failed for {panel['id']}: {zd}")

        n_frames = max(len(r["frames_rgb"]) for r in panel_results)
        meta_frames: list[dict[str, Any]] = []

        for fi in range(n_frames):
            step_num = fi * OBS_SUBSTEPS_PER_FRAME
            t_s = round(step_num * DT_SUB, 5)
            canvas = Image.new("RGB", (GRID_W, GRID_H))
            frame_panels_list: list[dict[str, Any]] = []

            for pi, res in enumerate(panel_results):
                panel = res["panel"]
                p_len = len(res["frames_rgb"])
                ended = fi >= p_len
                src_i = fi if not ended else (p_len - 1)
                snap = dict(res["frames_snap"][src_i])
                tile = _draw_obstacle_hud(
                    res["frames_rgb"][src_i],
                    panel,
                    snap,
                    res["x_goal_m"],
                    fonts,
                    ended=ended,
                )
                ox = (pi % 2) * PANEL_W
                oy = (pi // 2) * PANEL_H
                canvas.paste(tile, (ox, oy))
                snap["id"] = panel["id"]
                snap["ended"] = bool(ended)
                frame_panels_list.append(snap)

            canvas.save(frames_dir / f"frame_{fi:04d}.png")
            meta_frames.append(
                dict(
                    frame_index=fi,
                    step=step_num,
                    t_s=t_s,
                    panels=frame_panels_list,
                )
            )

        # Release raw RGB buffers before ffmpeg encoding
        for res in panel_results:
            res["frames_rgb"].clear()

        video_bytes, used_crf = _encode_mp4_adaptive(
            frames_dir,
            OBSTACLE_VIDEO_PATH,
            fps_str=OBS_FPS_STR,
            preset=preset,
            init_crf=crf,
            target_min_mib=target_min_mib,
            target_max_mib=target_max_mib,
            max_attempts=4,
        )
        video_sha = _sha256_file(OBSTACLE_VIDEO_PATH)

        panel_specs = [
            dict(
                id=res["panel"]["id"],
                position=res["panel"]["position"],
                title=res["panel"]["title"],
                scene=res["panel"]["scene"],
                case_id=res["panel"]["case_id"],
                run_dir=res["panel"]["run_dir"],
                level=res["panel"]["level"],
                seed=res["panel"]["seed"],
                x_goal_m=res["x_goal_m"],
                oracle=False,
                camera=dict(
                    type="free_smooth_follow",
                    distance_m=res["panel"]["cam_dist"],
                    azimuth_deg=res["panel"]["cam_azimuth"],
                    elevation_deg=res["panel"]["cam_elevation"],
                    lead_x_m=res["panel"]["cam_lead_x"],
                    z_bias_m=res["panel"]["cam_z_bias"],
                    z_gain=res["panel"]["cam_z_gain"],
                    tau_s=res["panel"]["cam_tau_s"],
                ),
                render_model=res["render_model_info"],
                eval=res["eval_summary"],
                recording_on_vs_off_zero_diff=zero_diff_report[res["panel"]["id"]],
            )
            for res in panel_results
        ]

        obstacle_section = dict(
            video_path=str(OBSTACLE_VIDEO_PATH.relative_to(ROOT)),
            video_sha256=video_sha,
            video_bytes=video_bytes,
            video_mib=round(video_bytes / (1024.0 * 1024.0), 4),
            resolution=f"{GRID_W}x{GRID_H}",
            panel_resolution=f"{PANEL_W}x{PANEL_H}",
            layout="2x2",
            fps=OBS_FPS_FLOAT,
            fps_rational=OBS_FPS_STR,
            substeps_per_frame=OBS_SUBSTEPS_PER_FRAME,
            physics_hz=1200,
            total_frames=n_frames,
            duration_s=round(n_frames / OBS_FPS_FLOAT, 4),
            codec="h264 (libx264, yuv420p)",
            crf=used_crf,
            preset=preset,
            wall_elapsed_s=round(time.perf_counter() - t0, 2),
            panel_specs=panel_specs,
            recording_on_vs_off_zero_diff=zero_diff_report,
            frames=meta_frames,
        )
    finally:
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    tmp_cleaned = not TMP_DIR.exists()
    meta_obj = _update_video_meta("obstacle", obstacle_section, tmp_dir_cleaned=tmp_cleaned)
    print(
        f"[done obstacle] path={OBSTACLE_VIDEO_PATH} bytes={obstacle_section['video_bytes']} "
        f"({obstacle_section['video_mib']:.3f} MiB) duration={obstacle_section['duration_s']}s "
        f"frames={obstacle_section['total_frames']} crf={obstacle_section['crf']} "
        f"all_zero_diff={meta_obj['all_zero_diff_pass']} tmp_cleaned={tmp_cleaned} "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="R35 Plan E physics-isolated 2x2 video recorder")
    ap.add_argument(
        "--mode",
        choices=["preview-obstacle", "preview-wall", "obstacle", "wall", "all"],
        default="all",
    )
    ap.add_argument("--crf", type=int, default=26)
    ap.add_argument("--wall-crf", type=int, default=24)
    ap.add_argument("--preset", type=str, default="slow")
    ap.add_argument("--target-min-mib", type=float, default=1.0)
    ap.add_argument("--target-max-mib", type=float, default=2.2)
    ap.add_argument("--wall-min-mib", type=float, default=0.5)
    ap.add_argument("--wall-max-mib", type=float, default=1.5)
    ap.add_argument("--preview-t", type=float, default=8.0)
    ap.add_argument(
        "--preview-out",
        type=Path,
        default=Path("/tmp/r35_obs_preview.png"),
    )
    args = ap.parse_args()
    if args.mode == "preview-obstacle":
        run_preview_obstacle(args.preview_out, t_s=args.preview_t)
    elif args.mode == "preview-wall":
        run_preview_wall(args.preview_out, t_s=args.preview_t)
    elif args.mode == "obstacle":
        run_record_obstacle(
            crf=args.crf,
            preset=args.preset,
            target_min_mib=args.target_min_mib,
            target_max_mib=args.target_max_mib,
        )
    elif args.mode == "wall":
        run_record_wall(
            crf=args.wall_crf,
            preset=args.preset,
            target_min_mib=args.wall_min_mib,
            target_max_mib=args.wall_max_mib,
        )
    elif args.mode == "all":
        run_record_wall(
            crf=args.wall_crf,
            preset=args.preset,
            target_min_mib=args.wall_min_mib,
            target_max_mib=args.wall_max_mib,
        )
        run_record_obstacle(
            crf=args.crf,
            preset=args.preset,
            target_min_mib=args.target_min_mib,
            target_max_mib=args.target_max_mib,
        )


if __name__ == "__main__":
    main()
