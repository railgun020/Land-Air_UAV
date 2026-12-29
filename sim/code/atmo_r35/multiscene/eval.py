"""Objective physical evaluation for R35 (Plan E) 14 obstacle/terrain scenes.

Follows deliverables/r35_plan_e/audit/audit_plan.md §2.2 & §5.1 (D1 schema):
  - Core metrics computed strictly from full 1200 Hz simulation buffers.
  - Honest recording of failures (no omitted scenes, no artificial masking).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atmo_r35.multiscene.builder import SCENE_SPECS


def evaluate_terrain_1200hz(
    scene: str,
    full_stats: dict[str, Any],
    meta: dict[str, Any],
    *,
    max_flip_deg: float = 45.0,
    max_abs_y_m: float = 2.0,
) -> dict[str, Any]:
    """Build Plan E obstacle evaluation dict strictly from full-rate 1200 Hz accumulators."""
    spec = SCENE_SPECS[scene]
    x_goal = float(spec["x_goal_m"])

    n_sub = int(full_stats["n_substeps"])
    finite_ok = bool(full_stats["finite_ok"] and n_sub > 0)
    goal_ok = bool(full_stats["goal_ok"])
    t_goal_s = None if full_stats["t_goal_s"] is None else float(full_stats["t_goal_s"])

    x_end_m = float(full_stats["x_end_m"])
    x_max_m = float(full_stats["x_max_m"])
    x_start_m = float(full_stats["x_start_m"])
    dx_m = x_end_m - x_start_m
    z_max_m = float(full_stats["z_max_m"])

    max_roll_deg = float(full_stats["max_roll_deg"])
    max_pitch_deg = float(full_stats["max_pitch_deg"])
    max_yaw_deg = float(full_stats["max_yaw_deg"])
    max_att_deg = max(max_roll_deg, max_pitch_deg)
    max_y_m = float(full_stats["max_abs_y_m"])
    no_flip = bool(max_roll_deg <= max_flip_deg and max_pitch_deg <= max_flip_deg)
    in_corridor = bool(max_y_m <= max_abs_y_m)

    nonwheel_events = int(meta.get("nonwheel_events", 0))
    nonwheel_substeps = int(full_stats.get("nonwheel_substeps", 0))
    nonwheel_ratio = float(nonwheel_substeps) / max(1, n_sub)
    nonwheel_ok = nonwheel_events == 0

    peak_motor_A = float(full_stats["peak_motor_A"])
    peak_esc_A = float(full_stats["peak_esc_A"])
    min_flight_V = float(full_stats["min_flight_V"])
    min_ground_V = float(full_stats["min_ground_V"])
    flight_Wh = float(full_stats["flight_Wh"])
    ground_Wh = float(full_stats["ground_Wh"])

    bus_collapse = bool(meta.get("bus_collapse", False))
    esc_overcurrent = bool(meta.get("esc_overcurrent", False))
    motor_overcurrent = bool(meta.get("motor_overcurrent", False))
    elec_ok = (
        finite_ok
        and not bus_collapse
        and not esc_overcurrent
        and not motor_overcurrent
        and peak_esc_A <= 80.0001
    )

    stalled = bool(full_stats.get("stalled", False))

    strict_pass = bool(finite_ok and goal_ok and no_flip and in_corridor and nonwheel_ok and elec_ok)
    traversal_pass = bool(finite_ok and goal_ok and no_flip and in_corridor and elec_ok)

    if strict_pass:
        fail_reason = "PASS"
    elif not finite_ok:
        fail_reason = "numerical_failure"
    elif not elec_ok:
        fail_reason = "electrical_violation"
    elif not no_flip:
        fail_reason = "flip_over"
    elif not in_corridor:
        fail_reason = "lateral_departure"
    elif not goal_ok and stalled:
        fail_reason = "stalled"
    elif not goal_ok:
        fail_reason = "timeout"
    elif not nonwheel_ok:
        fail_reason = "nonwheel_contact"
    else:
        fail_reason = "unknown"

    return dict(
        strict_pass=strict_pass,
        traversal_pass=traversal_pass,
        fail_reason=fail_reason,
        x_goal_m=x_goal,
        x_start_m=x_start_m,
        x_end_m=x_end_m,
        x_max_m=x_max_m,
        z_max_m=z_max_m,
        dx_m=dx_m,
        t_goal_s=t_goal_s,
        t_end_s=float(full_stats["t_end_s"]),
        max_roll_deg=max_roll_deg,
        max_pitch_deg=max_pitch_deg,
        max_yaw_deg=max_yaw_deg,
        max_att_deg=max_att_deg,
        max_abs_y_m=max_y_m,
        nonwheel_events=nonwheel_events,
        nonwheel_substeps=nonwheel_substeps,
        nonwheel_contact_ratio=nonwheel_ratio,
        first_nonwheel=meta.get("first_nonwheel"),
        stalled=stalled,
        peak_motor_A=peak_motor_A,
        peak_esc_A=peak_esc_A,
        min_flight_V=min_flight_V,
        min_ground_V=min_ground_V,
        flight_Wh=flight_Wh,
        ground_Wh=ground_Wh,
        bus_collapse=bus_collapse,
        esc_overcurrent=esc_overcurrent,
        motor_overcurrent=motor_overcurrent,
        goal_ok=goal_ok,
        no_flip=no_flip,
        in_corridor=in_corridor,
        nonwheel_ok=nonwheel_ok,
        elec_ok=elec_ok,
    )
