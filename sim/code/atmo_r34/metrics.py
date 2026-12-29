"""R34 strict 10 s straight-climb evaluation metrics and failure diagnostics."""

from __future__ import annotations

import numpy as np


def evaluate_climb(
    traj: dict[str, np.ndarray],
    meta: dict,
    win_start_s: float = 2.0,
    win_end_s: float = 12.0,
    min_load_N: float = 0.2,
    max_head_err_deg: float = 5.0,
    max_roll_err_deg: float = 5.0,
    min_climb_m: float = 0.5,
    min_seg_speed: float = 0.05,
    late_mid_ratio: float = 0.5,
    max_rollback_m: float = 0.02,
) -> dict:
    """Evaluate strict 10 s straight-climb criteria and produce failure diagnosis."""
    t = traj["t"]
    mask = (t > win_start_s + 1e-9) & (t <= win_end_s + 1e-9)
    n_win = int(np.sum(mask))
    expected_n = int(round((win_end_s - win_start_s) * 1200.0))

    if n_win < expected_n - 1:
        return dict(
            strict_pass=False,
            fail_reason="incomplete_window",
            n_window_substeps=n_win,
            expected_substeps=expected_n,
            meta_summary=meta,
        )

    tw = t[mask]
    s_base = traj["s_T"][mask]
    s_com = traj["s_com"][mask]
    z_com = traj["z_com"][mask]
    v_T = traj["v_T"][mask]
    head = traj["head_err_deg"][mask]
    roll = traj["max_roll_err_deg"][mask]
    loads = traj["wall_loads"][mask]  # strictly wall_0 loads for all 4 wheels
    g_con = traj["ground_contact"][mask]
    nw_con = traj["nonwheel_contact"][mask]
    thrust = traj["thrust_N"][mask]
    w_loads_any = traj["wheel_loads"][mask]
    y_base = traj["y_base"][mask]
    fn_wall = traj["fn_wall_N"][mask]
    ft_wall = traj["ft_wall_N"][mask]
    m_A = traj["max_motor_A"][mask]
    e_A = traj["max_esc_A"][mask]
    f_V = traj["flight_V"][mask]
    g_V = traj["ground_V"][mask]
    w_rad = traj["wheel_rad_s"][mask]
    w_tau = traj["wheel_tau_Nm"][mask]

    # 1. Wheel load criterion
    min_wheel_N = float(np.min(loads))
    min_per_wheel_N = [float(x) for x in np.min(loads, axis=0)]
    load_ok_arr = np.all(loads >= min_load_N, axis=1)
    load_ok = bool(np.all(load_ok_arr))
    first_unload_idx = int(np.argmax(~load_ok_arr)) if not load_ok else None
    first_unload_t = float(tw[first_unload_idx]) if first_unload_idx is not None else None
    first_unload_wheel = int(np.argmin(loads[first_unload_idx])) if first_unload_idx is not None else None

    # 2. Contact cleanliness
    ground_ok = bool(not np.any(g_con))
    nonwheel_ok = bool(not np.any(nw_con))
    first_ground_t = float(tw[int(np.argmax(g_con))]) if not ground_ok else None
    first_nonwheel_t = float(tw[int(np.argmax(nw_con))]) if not nonwheel_ok else None

    # 3. Attitude errors
    peak_head_deg = float(np.max(head))
    peak_roll_deg = float(np.max(roll))
    head_ok = peak_head_deg <= max_head_err_deg
    roll_ok = peak_roll_deg <= max_roll_err_deg
    first_head_t = float(tw[int(np.argmax(head > max_head_err_deg))]) if not head_ok else None
    first_roll_t = float(tw[int(np.argmax(roll > max_roll_err_deg))]) if not roll_ok else None

    # 4. Sustained climb (exclude inertial coasting)
    ds_base = float(s_base[-1] - s_base[0])
    ds_com = float(s_com[-1] - s_com[0])
    dz_com = float(z_com[-1] - z_com[0])

    dur = win_end_s - win_start_s
    t1 = win_start_s + dur / 3.0
    t2 = win_start_s + 2.0 * dur / 3.0
    m_early = tw <= t1 + 1e-9
    m_mid = (tw > t1 + 1e-9) & (tw <= t2 + 1e-9)
    m_late = tw > t2 + 1e-9

    def seg_avg_v(m_seg: np.ndarray) -> float:
        idx = np.flatnonzero(m_seg)
        if len(idx) < 2:
            return 0.0
        return float((s_base[idx[-1]] - s_base[idx[0]]) / (tw[idx[-1]] - tw[idx[0]]))

    v_early = seg_avg_v(m_early)
    v_mid = seg_avg_v(m_mid)
    v_late = seg_avg_v(m_late)

    # Max instantaneous along-slope rollback: max(running_max(s_base) - s_base)
    running_max = np.maximum.accumulate(s_base)
    rollback_arr = running_max - s_base
    max_rollback = float(np.max(rollback_arr))
    rollback_ok = max_rollback < max_rollback_m
    first_rollback_t = float(tw[int(np.argmax(rollback_arr >= max_rollback_m))]) if not rollback_ok else None

    progress_ok = (
        ds_base >= min_climb_m
        and ds_com >= min_climb_m
        and dz_com > 0.0
        and v_early >= min_seg_speed
        and v_mid >= min_seg_speed
        and v_late >= min_seg_speed
        and v_late >= late_mid_ratio * v_mid
        and rollback_ok
    )

    # 5. Electrical & numerical cleanliness
    peak_motor_A = float(np.max(m_A))
    peak_esc_A = float(np.max(e_A))
    min_flight_V = float(np.min(f_V))
    min_ground_V = float(np.min(g_V))
    finite_ok = bool(
        np.all(np.isfinite(s_base))
        and np.all(np.isfinite(v_T))
        and np.all(np.isfinite(loads))
        and np.all(np.isfinite(f_V))
        and np.all(np.isfinite(g_V))
    )
    elec_ok = (
        finite_ok
        and not meta.get("bus_collapse", False)
        and not meta.get("esc_overcurrent", False)
        and not meta.get("motor_overcurrent", False)
        and peak_esc_A <= 80.0001
        and (not meta.get("research_reversible", False) or peak_motor_A <= 65.0001)
    )

    strict_pass = load_ok and ground_ok and nonwheel_ok and head_ok and roll_ok and progress_ok and elec_ok

    # First violation time & reason
    violations: list[tuple[float, str]] = []
    if first_unload_t is not None:
        violations.append((first_unload_t, f"wheel_unload_w{first_unload_wheel}(min={min_wheel_N:.3f}N)"))
    if first_ground_t is not None:
        violations.append((first_ground_t, "ground_contact"))
    if first_nonwheel_t is not None:
        violations.append((first_nonwheel_t, "nonwheel_contact"))
    if first_head_t is not None:
        violations.append((first_head_t, f"head_err>{max_head_err_deg}deg(peak={peak_head_deg:.2f})"))
    if first_roll_t is not None:
        violations.append((first_roll_t, f"roll_err>{max_roll_err_deg}deg(peak={peak_roll_deg:.2f})"))
    if first_rollback_t is not None:
        violations.append((first_rollback_t, f"rollback>={max_rollback_m}m(max={max_rollback:.3f})"))
    if not elec_ok:
        violations.append((win_start_s, "electrical_violation"))
    if not progress_ok and first_rollback_t is None:
        if ds_base < min_climb_m or ds_com < min_climb_m:
            violations.append((win_end_s, f"insufficient_climb(ds_base={ds_base:.3f},ds_com={ds_com:.3f})"))
        elif min(v_early, v_mid, v_late) < min_seg_speed:
            violations.append((win_end_s, f"low_speed(v={v_early:.3f}/{v_mid:.3f}/{v_late:.3f})"))
        elif v_late < late_mid_ratio * v_mid:
            violations.append((win_end_s, f"decelerating(v_mid={v_mid:.3f},v_late={v_late:.3f})"))

    violations.sort(key=lambda x: x[0])
    first_violation_t = violations[0][0] if violations else None
    fail_reason = violations[0][1] if violations else "PASS"
    all_reasons = [v[1] for v in violations]

    # Relaxed diagnostic: check if clean four-wheel climb happened with only attitude > 5 deg
    relaxed_climb_ok = load_ok and ground_ok and nonwheel_ok and progress_ok and elec_ok

    # Force & power diagnostics (window mean)
    mean_fn_wall = float(np.mean(fn_wall))
    mean_ft_wall = float(np.mean(ft_wall))
    mean_thrust_per = [float(x) for x in np.mean(thrust, axis=0)]
    mean_thrust_sum = float(np.sum(mean_thrust_per))
    mean_wheel_rad_s = [float(x) for x in np.mean(w_rad, axis=0)]
    mean_wheel_tau = [float(x) for x in np.mean(w_tau, axis=0)]
    peak_lateral_m = float(np.max(np.abs(y_base - y_base[0])))
    wheel_slip_speed_est = float(np.mean(np.abs(np.mean(w_rad, axis=1) * 0.159 - v_T)))
    min_any_wheel_N = float(np.min(w_loads_any))

    return dict(
        strict_pass=strict_pass,
        relaxed_climb_ok=relaxed_climb_ok,
        fail_reason=fail_reason,
        all_reasons=all_reasons,
        first_violation_t_s=first_violation_t,
        win_start_s=win_start_s,
        win_end_s=win_end_s,
        n_window_substeps=n_win,
        ds_base_m=ds_base,
        ds_com_m=ds_com,
        dz_com_m=dz_com,
        v_early_mps=v_early,
        v_mid_mps=v_mid,
        v_late_mps=v_late,
        max_rollback_m=max_rollback,
        min_wheel_N=min_wheel_N,
        min_any_wheel_N=min_any_wheel_N,
        min_per_wheel_N=min_per_wheel_N,
        peak_head_err_deg=peak_head_deg,
        peak_roll_err_deg=peak_roll_deg,
        peak_lateral_m=peak_lateral_m,
        ground_ok=ground_ok,
        nonwheel_ok=nonwheel_ok,
        load_ok=load_ok,
        head_ok=head_ok,
        roll_ok=roll_ok,
        progress_ok=progress_ok,
        elec_ok=elec_ok,
        peak_motor_A=peak_motor_A,
        peak_esc_A=peak_esc_A,
        peak_motor_le_65A=(peak_motor_A <= 65.0001),
        min_flight_V=min_flight_V,
        min_ground_V=min_ground_V,
        mean_fn_wall_N=mean_fn_wall,
        mean_ft_wall_N=mean_ft_wall,
        mean_thrust_per_N=mean_thrust_per,
        mean_thrust_sum_N=mean_thrust_sum,
        mean_wheel_rad_s=mean_wheel_rad_s,
        mean_wheel_tau_Nm=mean_wheel_tau,
        mean_wheel_slip_est_mps=wheel_slip_speed_est,
        flight_Wh_end=float(traj["flight_Wh"][mask][-1]),
        ground_Wh_end=float(traj["ground_Wh"][mask][-1]),
    )
