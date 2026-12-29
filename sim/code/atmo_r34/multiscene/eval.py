"""Objective physical pass/fail evaluation for wall and 8 multiscene terrains.

Wall uses the strict 10 s straight-climb window [2.0, 12.0] s consistent with atmo_r34/metrics.py.
Ground/obstacle terrains require:
  - reaching x >= x_goal_m within timeout_s
  - no flip (|roll| <= 45 deg and |pitch| <= 45 deg) [H]
  - no fatal non-wheel collision / stall (allowing minor wheel scrub; reporting nonwheel_events)
  - clean dual-4S electrical operation (no bus collapse, ESC <= 80 A, rev motor <= 65 A)
  - finite numerical state
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atmo_r34.multiscene.builder import SCENE_SPECS


def evaluate_wall_strict(
    records: dict[str, np.ndarray],
    meta: dict[str, Any],
    *,
    win_start_s: float = 2.0,
    win_end_s: float = 12.0,
    min_load_N: float = 0.2,
    max_head_err_deg: float = 5.0,
    max_roll_err_deg: float = 5.0,
    min_climb_m: float = 0.5,
    min_seg_speed: float = 0.05,
    late_mid_ratio: float = 0.5,
    max_rollback_m: float = 0.02,
    sample_hz: float = 300.0,
) -> dict[str, Any]:
    """Strict 10 s straight-climb evaluation over audit log (sampled at STM32 rate)."""
    t = records["t_s"]
    mask = (t > win_start_s + 1e-9) & (t <= win_end_s + 1e-9)
    n_win = int(np.sum(mask))
    expected_n = int(round((win_end_s - win_start_s) * sample_hz))
    if n_win < max(10, expected_n - 2):
        return dict(
            strict_pass=False,
            fail_reason="incomplete_window",
            n_window=n_win,
            expected_n=expected_n,
        )

    tw = t[mask]
    s_base = records["s_T"][mask]
    s_com = records["s_com"][mask]
    z_com = records["z_com"][mask]
    v_T = records["v_T"][mask]
    head = records["head_err_deg"][mask]
    roll = records["roll_err_deg"][mask]
    loads = records["wall_loads"][mask]
    g_con = records["ground_contact"][mask]
    nw_con = records["nonwheel_contact"][mask]
    m_A = records["max_motor_A"][mask]
    e_A = records["max_esc_A"][mask]
    f_V = records["flight_V"][mask]
    g_V = records["ground_V"][mask]

    min_wheel_N = float(np.min(loads))
    load_ok = bool(np.all(loads >= min_load_N))
    first_unload_t = float(tw[int(np.argmax(np.any(loads < min_load_N, axis=1)))]) if not load_ok else None
    first_unload_w = int(np.argmin(loads[int(np.argmax(np.any(loads < min_load_N, axis=1)))])) if not load_ok else None

    ground_ok = bool(not np.any(g_con))
    nonwheel_ok = bool(not np.any(nw_con))
    first_ground_t = float(tw[int(np.argmax(g_con))]) if not ground_ok else None
    first_nonwheel_t = float(tw[int(np.argmax(nw_con))]) if not nonwheel_ok else None

    peak_head = float(np.max(head))
    peak_roll = float(np.max(roll))
    head_ok = peak_head <= max_head_err_deg
    roll_ok = peak_roll <= max_roll_err_deg
    first_head_t = float(tw[int(np.argmax(head > max_head_err_deg))]) if not head_ok else None
    first_roll_t = float(tw[int(np.argmax(roll > max_roll_err_deg))]) if not roll_ok else None

    ds_base = float(s_base[-1] - s_base[0])
    ds_com = float(s_com[-1] - s_com[0])
    dz_com = float(z_com[-1] - z_com[0])

    dur = win_end_s - win_start_s
    t1 = win_start_s + dur / 3.0
    t2 = win_start_s + 2.0 * dur / 3.0

    def seg_v(m_seg: np.ndarray) -> float:
        idx = np.flatnonzero(m_seg)
        if len(idx) < 2:
            return 0.0
        return float((s_base[idx[-1]] - s_base[idx[0]]) / (tw[idx[-1]] - tw[idx[0]]))

    v_early = seg_v(tw <= t1 + 1e-9)
    v_mid = seg_v((tw > t1 + 1e-9) & (tw <= t2 + 1e-9))
    v_late = seg_v(tw > t2 + 1e-9)

    running_max = np.maximum.accumulate(s_base)
    rollback = running_max - s_base
    max_rollback = float(np.max(rollback))
    rollback_ok = max_rollback < max_rollback_m
    first_rb_t = float(tw[int(np.argmax(rollback >= max_rollback_m))]) if not rollback_ok else None

    progress_ok = (
        ds_base >= min_climb_m
        and ds_com >= min_climb_m
        and dz_com > 0.0
        and min(v_early, v_mid, v_late) >= min_seg_speed
        and v_late >= late_mid_ratio * v_mid
        and rollback_ok
    )

    peak_motor_A = float(np.max(m_A))
    peak_esc_A = float(np.max(e_A))
    min_flight_V = float(np.min(f_V))
    min_ground_V = float(np.min(g_V))
    finite_ok = bool(np.all(np.isfinite(s_base)) and np.all(np.isfinite(v_T)) and np.all(np.isfinite(loads)))
    elec_ok = (
        finite_ok
        and not meta.get("bus_collapse", False)
        and not meta.get("esc_overcurrent", False)
        and not meta.get("motor_overcurrent", False)
        and peak_esc_A <= 80.0001
        and (not meta.get("research_reversible", False) or peak_motor_A <= 65.0001)
    )

    strict_pass = load_ok and ground_ok and nonwheel_ok and head_ok and roll_ok and progress_ok and elec_ok
    relaxed_climb_ok = load_ok and ground_ok and nonwheel_ok and progress_ok and elec_ok

    violations: list[tuple[float, str]] = []
    if first_unload_t is not None:
        violations.append((first_unload_t, f"wheel_unload_w{first_unload_w}"))
    if first_ground_t is not None:
        violations.append((first_ground_t, "ground_contact"))
    if first_nonwheel_t is not None:
        violations.append((first_nonwheel_t, "nonwheel_contact"))
    if first_head_t is not None:
        violations.append((first_head_t, "head_err>5deg"))
    if first_roll_t is not None:
        violations.append((first_roll_t, "roll_err>5deg"))
    if first_rb_t is not None:
        violations.append((first_rb_t, "rollback>=0.02m"))
    if not elec_ok:
        violations.append((win_start_s, "electrical_violation"))
    if not progress_ok and first_rb_t is None:
        if ds_base < min_climb_m or ds_com < min_climb_m:
            violations.append((win_end_s, "insufficient_climb"))
        elif min(v_early, v_mid, v_late) < min_seg_speed:
            violations.append((win_end_s, "low_speed"))
        else:
            violations.append((win_end_s, "decelerating"))
    violations.sort(key=lambda x: x[0])

    return dict(
        strict_pass=strict_pass,
        relaxed_climb_ok=relaxed_climb_ok,
        fail_reason=violations[0][1] if violations else "PASS",
        all_reasons=[v[1] for v in violations],
        first_violation_t_s=violations[0][0] if violations else None,
        ds_base_m=ds_base,
        ds_com_m=ds_com,
        dz_com_m=dz_com,
        v_early_mps=v_early,
        v_mid_mps=v_mid,
        v_late_mps=v_late,
        max_rollback_m=max_rollback,
        min_wheel_N=min_wheel_N,
        peak_head_err_deg=peak_head,
        peak_roll_err_deg=peak_roll,
        peak_motor_A=peak_motor_A,
        peak_esc_A=peak_esc_A,
        min_flight_V=min_flight_V,
        min_ground_V=min_ground_V,
        flight_Wh=float(records["flight_Wh"][mask][-1]),
        ground_Wh=float(records["ground_Wh"][mask][-1]),
        load_ok=load_ok,
        ground_ok=ground_ok,
        nonwheel_ok=nonwheel_ok,
        head_ok=head_ok,
        roll_ok=roll_ok,
        progress_ok=progress_ok,
        elec_ok=elec_ok,
    )


def evaluate_terrain_traversal(
    scene: str,
    records: dict[str, np.ndarray],
    meta: dict[str, Any],
    *,
    max_flip_deg: float = 45.0,  # [H]
    max_abs_y_m: float = 2.0,  # [H]
    allow_brief_chassis_scrape: bool = False,
) -> dict[str, Any]:
    """Objective traversal pass/fail evaluation for ramp/hill/roll/ditch/stairs/rocks/mixed."""
    spec = SCENE_SPECS[scene]
    x_goal = float(spec["x_goal_m"])
    t = records["t_s"]
    x = records["x"]
    y = records["y"]
    roll = np.abs(records["roll_deg"])
    pitch = np.abs(records["pitch_deg"])
    yaw = np.abs(records["yaw_deg"])
    nw = records["nonwheel_contact"]
    f_V = records["flight_V"]
    g_V = records["ground_V"]
    m_A = records["max_motor_A"]
    e_A = records["max_esc_A"]

    finite_ok = bool(np.all(np.isfinite(x)) and np.all(np.isfinite(roll)) and np.all(np.isfinite(pitch)))
    reached = x >= x_goal
    goal_ok = bool(np.any(reached))
    t_goal_s = float(t[int(np.argmax(reached))]) if goal_ok else None

    max_roll_deg = float(np.max(roll)) if len(roll) else 0.0
    max_pitch_deg = float(np.max(pitch)) if len(pitch) else 0.0
    max_yaw_deg = float(np.max(yaw)) if len(yaw) else 0.0
    max_att_deg = max(max_roll_deg, max_pitch_deg)
    max_y_m = float(np.max(np.abs(y))) if len(y) else 0.0
    no_flip = bool(max_roll_deg <= max_flip_deg and max_pitch_deg <= max_flip_deg)
    in_corridor = bool(max_y_m <= max_abs_y_m)

    nonwheel_events = int(meta.get("nonwheel_events", 0))
    # Strict: zero non-wheel contact; lenient diagnostic flag recorded separately
    nonwheel_ok = (nonwheel_events == 0) if not allow_brief_chassis_scrape else True

    peak_motor_A = float(np.max(m_A)) if len(m_A) else 0.0
    peak_esc_A = float(np.max(e_A)) if len(e_A) else 0.0
    min_flight_V = float(np.min(f_V)) if len(f_V) else 0.0
    min_ground_V = float(np.min(g_V)) if len(g_V) else 0.0
    elec_ok = (
        finite_ok
        and not meta.get("bus_collapse", False)
        and not meta.get("esc_overcurrent", False)
        and not meta.get("motor_overcurrent", False)
        and peak_esc_A <= 80.0001
        and (not meta.get("research_reversible", False) or peak_motor_A <= 65.0001)
    )

    # Check fatal stall: displacement over last 3 s < 0.05 m without reaching goal
    stalled = False
    if not goal_ok and len(t) > 10 and (t[-1] - t[0]) > 3.0:
        idx_3s = int(np.searchsorted(t, t[-1] - 3.0))
        if float(x[-1] - x[idx_3s]) < 0.05:
            stalled = True

    strict_pass = bool(finite_ok and goal_ok and no_flip and in_corridor and nonwheel_ok and elec_ok)
    # Also compute traversal_pass (goal reached, no flip, in corridor, electrical ok) for rock/stair diagnostics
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
        x_end_m=float(x[-1]) if len(x) else 0.0,
        x_max_m=float(np.max(x)) if len(x) else 0.0,
        dx_m=float(x[-1] - x[0]) if len(x) else 0.0,
        t_goal_s=t_goal_s,
        max_roll_deg=max_roll_deg,
        max_pitch_deg=max_pitch_deg,
        max_yaw_deg=max_yaw_deg,
        max_att_deg=max_att_deg,
        max_abs_y_m=max_y_m,
        nonwheel_events=nonwheel_events,
        first_nonwheel=meta.get("first_nonwheel"),
        stalled=stalled,
        peak_motor_A=peak_motor_A,
        peak_esc_A=peak_esc_A,
        min_flight_V=min_flight_V,
        min_ground_V=min_ground_V,
        flight_Wh=float(records["flight_Wh"][-1]) if len(records["flight_Wh"]) else 0.0,
        ground_Wh=float(records["ground_Wh"][-1]) if len(records["ground_Wh"]) else 0.0,
        goal_ok=goal_ok,
        no_flip=no_flip,
        in_corridor=in_corridor,
        nonwheel_ok=nonwheel_ok,
        elec_ok=elec_ok,
    )


def summarize_quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return dict(p10=0.0, p50=0.0, p90=0.0, min=0.0, max=0.0)
    arr = np.asarray(values, dtype=float)
    return dict(
        p10=float(np.percentile(arr, 10)),
        p50=float(np.percentile(arr, 50)),
        p90=float(np.percentile(arr, 90)),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
    )
