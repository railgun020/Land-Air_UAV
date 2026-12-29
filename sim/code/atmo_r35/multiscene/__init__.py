"""Unified 15-scene (wall + 8 R11 terrains + 6 R35 obstacles) 1200 Hz MuJoCo builder."""

from .builder import (
    ALL_GROUND_SCENES,
    EXISTING_GROUND_SCENES,
    MultiScenePlant,
    OBSTACLE_SCENES,
    SCENES,
    SCENE_SPECS,
    build_multiscene_model,
    build_multiscene_xml,
)

__all__ = [
    "ALL_GROUND_SCENES",
    "EXISTING_GROUND_SCENES",
    "MultiScenePlant",
    "OBSTACLE_SCENES",
    "SCENES",
    "SCENE_SPECS",
    "build_multiscene_model",
    "build_multiscene_xml",
]
