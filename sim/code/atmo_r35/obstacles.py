"""R35 (Plan E) composite real-world obstacle loader & reusable XML attachment layer.

Loads the 6 new composite obstacle terrain specifications from:
  deliverables/r35_plan_e/obstacles/specs.json

Provides:
  - OBSTACLE_SPECS: exact geom & metadata dict for the 6 new obstacles
  - OBSTACLE_SCENES: tuple of the 6 new obstacle scene names
  - EXISTING_GROUND_SCENES: tuple of the 8 existing R11/R34 ground terrain names
  - ALL_GROUND_SCENES: tuple of all 14 obstacle/terrain benchmark scenes
  - attach_obstacle(world, scene, wall_theta_deg=None): attach XML geoms onto worldbody
  - get_scene_spec(scene, wall_theta_deg=None): metadata for runner/eval/video

Note: Strictly read-only with respect to atmo_r11/, atmo_r34/, and specs.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element, SubElement

ROOT = Path(__file__).resolve().parents[1]
SPECS_PATH = ROOT / "deliverables/r35_plan_e/obstacles/specs.json"

_RAW_SPECS: dict[str, Any] = json.loads(SPECS_PATH.read_text(encoding="utf-8"))
OBSTACLE_SPECS: dict[str, dict[str, Any]] = _RAW_SPECS["new_obstacles"]
EXISTING_TERRAIN_SUMMARY: dict[str, dict[str, Any]] = _RAW_SPECS["existing_r11_terrains_summary"]

EXISTING_GROUND_SCENES: tuple[str, ...] = (
    "ramp",
    "hill",
    "roll",
    "ditch",
    "stairs_20",
    "stairs_40",
    "rocks",
    "mixed",
)

OBSTACLE_SCENES: tuple[str, ...] = (
    "curb_80",
    "speed_bumps",
    "ditch_ramp",
    "asym_bump",
    "rocky_ramp",
    "wall_obstacle_approach",
)

ALL_GROUND_SCENES: tuple[str, ...] = EXISTING_GROUND_SCENES + OBSTACLE_SCENES

# Verify specs.json keys match expected tuple
_missing = set(OBSTACLE_SCENES) - set(OBSTACLE_SPECS.keys())
if _missing:
    raise RuntimeError(f"specs.json missing expected obstacle scenes: {sorted(_missing)}")


def _wall_box_attrs(origin_x: float, theta_deg: float, half_len: float = 12.0, half_w: float = 3.0, half_t: float = 0.05) -> tuple[str, str, str]:
    """Compute MuJoCo box (pos, size, euler) for an inclined wall starting at (origin_x, 0, 0)."""
    th = math.radians(float(theta_deg))
    # Wall top surface passes through (origin_x, 0, 0) along T = (cos th, 0, sin th), normal N = (-sin th, 0, cos th)
    cx = origin_x + half_len * math.cos(th) + half_t * math.sin(th)
    cz = half_len * math.sin(th) - half_t * math.cos(th)
    return (
        f"{cx:.6f} 0.0 {cz:.6f}",
        f"{half_len:g} {half_w:g} {half_t:g}",
        f"0.0 {-th:.6f} 0.0",
    )


def attach_obstacle(world: Element, scene: str, *, wall_theta_deg: float | None = None) -> None:
    """Attach one of the 6 R35 composite obstacle terrains onto a MuJoCo worldbody XML element.

    All geoms preserve exact SI dimensions, friction, solref, solimp, contype, conaffinity,
    priority, and rgba from deliverables/r35_plan_e/obstacles/specs.json.
    """
    if scene not in OBSTACLE_SPECS:
        raise ValueError(f"Unknown obstacle scene {scene!r}, expected one of {OBSTACLE_SCENES}")
    spec = OBSTACLE_SPECS[scene]
    for gm in spec["geoms"]:
        name = str(gm["name"])
        gtype = str(gm["type"])
        pos = " ".join(f"{float(v):.6f}" if abs(float(v)) >= 1e-9 else "0.0" for v in gm["pos"])
        size = " ".join(f"{float(v):g}" for v in gm["size"])
        euler = " ".join(f"{float(v):.6f}" if abs(float(v)) >= 1e-9 else "0.0" for v in gm["euler"])
        if scene == "wall_obstacle_approach" and name == "wall_0" and wall_theta_deg is not None:
            origin_x = float(spec.get("wall_origin_m", [5.5, 0.0, 0.0])[0])
            half_len = float(gm["size"][0])
            half_w = float(gm["size"][1])
            half_t = float(gm["size"][2])
            pos, size, euler = _wall_box_attrs(origin_x, float(wall_theta_deg), half_len, half_w, half_t)
        SubElement(
            world,
            "geom",
            name=name,
            type=gtype,
            pos=pos,
            size=size,
            euler=euler,
            friction=str(gm["friction"]),
            solref=str(gm["solref"]),
            solimp=str(gm["solimp"]),
            contype=str(gm["contype"]),
            conaffinity=str(gm["conaffinity"]),
            priority=str(gm["priority"]),
            rgba=str(gm["rgba"]),
        )


def obstacle_wall_origin(scene: str) -> tuple[float, float, float] | None:
    """Return wall origin (x, y, z) if scene includes an inclined wall_0."""
    spec = OBSTACLE_SPECS.get(scene)
    if spec is None or "wall_origin_m" not in spec:
        return None
    vals = spec["wall_origin_m"]
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def get_obstacle_spec(scene: str) -> dict[str, Any]:
    """Return metadata dict for any of the 6 new obstacle scenes."""
    if scene not in OBSTACLE_SPECS:
        raise ValueError(f"Unknown obstacle scene {scene!r}")
    s = OBSTACLE_SPECS[scene]
    return dict(
        source=f"deliverables/r35_plan_e/obstacles/specs.json new_obstacles['{scene}']",
        x_goal_m=float(s["x_goal_m"]),
        timeout_s=float(s["timeout_s"]),
        ground_x0_m=float(s["ground_x0_m"]),
        max_slope_deg=float(s["max_slope_deg"]) if s.get("max_slope_deg") is not None else None,
        x_span_m=list(s.get("x_span_m", [])),
        theta_deg_default=float(s["theta_deg_default"]) if "theta_deg_default" in s else None,
        wall_origin_m=list(s["wall_origin_m"]) if "wall_origin_m" in s else None,
        note=str(s.get("description", "")),
    )


def build_obstacle_xml(
    scene: str,
    *,
    dr: Any = None,
    theta_deg: float | None = None,
) -> tuple[str, dict[str, bytes], str, Any]:
    """Convenience reusable XML builder for same-source physics & render_model generation."""
    from atmo_r35.multiscene.builder import build_multiscene_xml

    eff_theta = float(theta_deg) if theta_deg is not None else float(
        OBSTACLE_SPECS[scene].get("theta_deg_default", 20.0) if scene in OBSTACLE_SPECS else 20.0
    )
    return build_multiscene_xml(scene, dr=dr, theta_deg=eff_theta)
