"""R36 Track A: Pure dynamic obstacle avoidance benchmark (zero-oracle, 1200 Hz MuJoCo)."""

from atmo_r36.dyn_avoid.scenes import (
    DIFFICULTIES,
    SCENE_IDS,
    DynSceneSpec,
    build_dyn_scene_xml,
    get_scene_spec,
)
from atmo_r36.dyn_avoid.plant import DynAvoidPlant
from atmo_r36.dyn_avoid.perception import (
    LidarTrackerPerception,
    PerceptionPacket,
    TrackedObstacle,
    assert_no_truth_leak,
)
from atmo_r36.dyn_avoid.planners import ALGORITHMS, GROUND_ALGORITHMS, make_planner

__all__ = [
    "ALGORITHMS",
    "DIFFICULTIES",
    "GROUND_ALGORITHMS",
    "SCENE_IDS",
    "DynAvoidPlant",
    "DynSceneSpec",
    "LidarTrackerPerception",
    "PerceptionPacket",
    "TrackedObstacle",
    "assert_no_truth_leak",
    "build_dyn_scene_xml",
    "get_scene_spec",
    "make_planner",
]
