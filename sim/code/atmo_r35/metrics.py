"""R35 Plan E pure-observer metrics (no blocking strict_pass gate).

Computes all core 1200 Hz metrics required by audit_plan.md (2.2, 5.1 D1) and
control/design.md (4.1, 4.2), placing historical R34 strict 10 s thresholds strictly
inside `observed_only`.
"""

from __future__ import annotations

import numpy as np

THRESHOLDS = (
    ("gt0p0", 0.0),
    ("gt0p1", 0.1),
    ("gt0p2", 0.2),
    ("gt0p5", 0.5),
)


def _longest_run(mask: np.ndarray) -> tuple[int, int, int]:
    """Return (length, start_idx, end_idx_inclusive) of longest True run."""
    n = int(mask.shape[0])
    if n == 0 or not bool(np.any(mask)):
        return 0, -1, -1
    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask.astype(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    lengths = ends - starts + 1
    best = int(np.argmax(lengths))
    return int(lengths[best]), int(starts[best]), int(ends[best])


def _threshold_stats(
    t: np.ndarray,
    s_T: np.ndarray,
    s_com: np.ndarray,
    z_com: np.ndarray,
    v_T: np.ndarray,
    wall_loads: np.ndarray,
    thresh_N: float,
    physics_hz: float = 1200.0,
) -> dict:
    n = int(t.shape[0])
    if n == 0:
        return dict(
            threshold_N=float(thresh_N),
            total_4w_wall_steps=0,
            total_4w_wall_s=0.0,
            pct_4w_wall=0.0,
            longest_4w_wall_steps=0,
            longest_4w_wall_s=0.0,
            longest_4w_wall_window=None,
            total_4w_up_steps=0,
            total_4w_up_s=0.0,
            pct_4w_up=0.0,
            longest_4w_up_steps=0,
            longest_4w_up_s=0.0,
            longest_4w_up_window=None,
        )
    all_wall = np.all(wall_loads > float(thresh_N), axis=1)
    all_up = all_wall & (v_T > 0.0)

    tot_w = int(np.sum(all_wall))
    len_w, sw, ew = _longest_run(all_wall)
    tot_u = int(np.sum(all_up))
    len_u, su, eu = _longest_run(all_up)

    def win_dict(length: int, s_idx: int, e_idx: int) -> dict | None:
        if length <= 0 or s_idx < 0:
            return None
        return dict(
            start_idx=s_idx,
            end_idx=e_idx,
            t_start_s=float(t[s_idx]),
            t_end_s=float(t[e_idx]),
            duration_s=float(length / physics_hz),
            steps=int(length),
            ds_base_m=float(s_T[e_idx] - s_T[s_idx]),
            ds_com_m=float(s_com[e_idx] - s_com[s_idx]),
            dz_com_m=float(z_com[e_idx] - z_com[s_idx]),
            v_T_start_mps=float(v_T[s_idx]),
            v_T_end_mps=float(v_T[e_idx]),
            mean_v_T_mps=float(np.mean(v_T[s_idx : e_idx + 1])),
        )

    return dict(
        threshold_N=float(thresh_N),
        total_4w_wall_steps=tot_w,
        total_4w_wall_s=float(tot_w / physics_hz),
        pct_4w_wall=float(100.0 * tot_w / n),
        longest_4w_wall_steps=len_w,
        longest_4w_wall_s=float(len_w / physics_hz),
        longest_4w_wall_window=win_dict(len_w, sw, ew),
        total_4w_up_steps=tot_u,
        total_4w_up_s=float(tot_u / physics_hz),
        pct_4w_up=float(100.0 * tot_u / n),
        longest_4w_up_steps=len_u,
        longest_4w_up_s=float(len_u / physics_hz),
        longest_4w_up_window=win_dict(len_u, su, eu),
    )


def summarize_plan_e(
    traj: dict[str, np.ndarray],
    meta: dict,
    eval_start_s: float = 0.0,
    eval_end_s: float | None = None,
    physics_hz: float = 1200.0,
    strict_win_start_s: float = 2.0,
    strict_win_end_s: float = 12.0,
) -> dict:
    """Compute Plan E core & observe-only metrics from full 1200 Hz arrays."""
    t_all = traj["t"]
    if t_all.size == 0:
        raise ValueError("empty trajectory")

    if eval_end_s is None:
        mask = t_all >= float(eval_start_s) - 1e-12
    else:
        mask = (t_all >= float(eval_start_s) - 1e-12) & (t_all <= float(eval_end_s) + 1e-9)

    t = t_all[mask]
    n = int(t.shape[0])
    if n == 0:
        raise ValueError("empty evaluation window")

    s_T = traj["s_T"][mask]
    s_com = traj["s_com"][mask]
    z_com = traj["z_com"][mask]
    y_base = traj["y_base"][mask]
    v_T = traj["v_T"][mask]
    v_N = traj["v_N"][mask]
    head = traj["head_err_deg"][mask]
    roll = traj["max_roll_err_deg"][mask]
    delta = traj["signed_delta_deg"][mask] if "signed_delta_deg" in traj else np.zeros(n)
    loads = traj["wall_loads"][mask]  # strictly wall_0 normal loads
    w_loads_any = traj["wheel_loads"][mask]
    g_con = traj["ground_contact"][mask]
    nw_con = traj["nonwheel_contact"][mask]
    fn_wall = traj["fn_wall_N"][mask]
    ft_wall = traj["ft_wall_N"][mask]
    thrust = traj["thrust_N"][mask]
    tilt = traj["tilt_deg"][mask]
    w_rad = traj["wheel_rad_s"][mask]
    w_tau = traj["wheel_tau_Nm"][mask]
    tilt_tau = traj["tilt_tau_Nm"][mask] if "tilt_tau_Nm" in traj else np.zeros((n, 4))
    swing = traj["swing_deg"][mask] if "swing_deg" in traj else np.zeros((n, 4))
    m_A = traj["max_motor_A"][mask]
    e_A = traj["max_esc_A"][mask]
    f_V = traj["flight_V"][mask]
    g_V = traj["ground_V"][mask]
    f_Wh = traj["flight_Wh"][mask]
    g_Wh = traj["ground_Wh"][mask]

    # Reference initial values (t=0 of eval window)
    s0 = float(s_T[0])
    sc0 = float(s_com[0])
    zc0 = float(z_com[0])
    ds_base_m = float(s_T[-1] - s0)
    ds_com_m = float(s_com[-1] - sc0)
    dz_com_m = float(z_com[-1] - zc0)

    # 4-tier wall_0 positive-load metrics
    four_wheel_wall_metrics = {}
    for key, thr in THRESHOLDS:
        four_wheel_wall_metrics[key] = _threshold_stats(
            t, s_T, s_com, z_com, v_T, loads, thr, physics_hz=physics_hz
        )

    # Convenience top-level keys from gt0p0 & gt0p2
    w0 = four_wheel_wall_metrics["gt0p0"]
    w02 = four_wheel_wall_metrics["gt0p2"]
    u0_win = w0["longest_4w_up_window"]

    # Max climb heights (whole eval window AND no-ground + 4w > 0 N subset)
    ds_rel = s_T - s0
    dz_rel = z_com - zc0
    i_ms = int(np.argmax(ds_rel))
    i_mz = int(np.argmax(dz_rel))
    clean_4w_mask = (~g_con) & np.all(loads > 0.0, axis=1)
    if bool(np.any(clean_4w_mask)):
        max_s_T_4w_ng = float(np.max(ds_rel[clean_4w_mask]))
        max_z_com_4w_ng = float(np.max(dz_rel[clean_4w_mask]))
    else:
        max_s_T_4w_ng = 0.0
        max_z_com_4w_ng = 0.0

    max_climb_height = dict(
        max_s_T_delta_m=float(ds_rel[i_ms]),
        max_s_T_t_s=float(t[i_ms]),
        max_z_com_delta_m=float(dz_rel[i_mz]),
        max_z_com_t_s=float(t[i_mz]),
        max_s_T_4w_noground_m=max_s_T_4w_ng,
        max_z_com_4w_noground_m=max_z_com_4w_ng,
        max_s_T_abs_m=float(np.max(s_T)),
        max_z_com_abs_m=float(np.max(z_com)),
    )

    # Contact cleanliness
    n_g = int(np.sum(g_con))
    n_nw = int(np.sum(nw_con))
    pct_no_ground = float(100.0 * (n - n_g) / n)
    pct_no_nonwheel = float(100.0 * (n - n_nw) / n)
    any_wall_touch = np.any(loads > 0.0, axis=1)
    floor_wall_overlap_s = float(np.sum(g_con & any_wall_touch) / physics_hz)

    # Wheel load distribution
    min_wheel_N = float(np.min(loads))
    min_per_wheel_N = [float(x) for x in np.min(loads, axis=0)]
    mean_per_wheel_N = [float(x) for x in np.mean(loads, axis=0)]
    pct_lt_0p2N = [float(100.0 * np.mean(loads[:, k] < 0.2)) for k in range(4)]
    pct_gt_0N = [float(100.0 * np.mean(loads[:, k] > 0.0)) for k in range(4)]
    below_0p2 = np.any(loads < 0.2, axis=1)
    unload_events = int(np.sum(np.diff(np.concatenate(([0], below_0p2.astype(np.int8)))) == 1))

    # Attitude & lateral trajectory
    peak_head_deg = float(np.max(head))
    mean_head_deg = float(np.mean(head))
    peak_roll_deg = float(np.max(roll))
    signed_delta_min = float(np.min(delta))
    signed_delta_max = float(np.max(delta))
    peak_lateral_m = float(np.max(np.abs(y_base - y_base[0])))
    yaw_drift_deg = float(meta.get("yaw_drift_deg", 0.0))

    # Segmented velocities & rollback (observe-only!)
    t_s0 = float(t[0])
    t_s1 = float(t[-1])
    dur = max(1e-9, t_s1 - t_s0)
    ta = t_s0 + dur / 3.0
    tb = t_s0 + 2.0 * dur / 3.0

    def seg_v(m_seg: np.ndarray) -> float:
        idx = np.flatnonzero(m_seg)
        if len(idx) < 2:
            return 0.0
        return float((s_T[idx[-1]] - s_T[idx[0]]) / max(1e-9, t[idx[-1]] - t[idx[0]]))

    v_early = seg_v(t <= ta + 1e-9)
    v_mid = seg_v((t > ta + 1e-9) & (t <= tb + 1e-9))
    v_late = seg_v(t > tb + 1e-9)
    late_mid_ratio = float(v_late / v_mid) if abs(v_mid) > 1e-9 else 0.0
    running_max = np.maximum.accumulate(s_T)
    rb_arr = running_max - s_T
    max_rollback_m = float(np.max(rb_arr))
    rb_flag = rb_arr >= 0.02
    rollback_events = int(np.sum(np.diff(np.concatenate(([0], rb_flag.astype(np.int8)))) == 1))

    # Friction & scrubbing diagnostics
    mean_fn_wall = float(np.mean(fn_wall))
    mean_ft_wall = float(np.mean(ft_wall))
    mean_wheel_rad_s = [float(x) for x in np.mean(w_rad, axis=0)]
    mean_wheel_tau_Nm = [float(x) for x in np.mean(w_tau, axis=0)]
    # Wheel surface speed vs body tangential speed
    w_sign_orient = 1.0 if meta.get("orientation", "belly") == "belly" else -1.0
    mean_wheel_slip_est_mps = float(np.mean(np.abs(w_sign_orient * np.mean(w_rad, axis=1) * 0.159 - v_T)))

    # Actuators & aerodynamics
    mean_thrust_per_N = [float(x) for x in np.mean(thrust, axis=0)]
    peak_thrust_per_N = [float(x) for x in np.max(np.abs(thrust), axis=0)]
    mean_tilt_deg = [float(x) for x in np.mean(tilt, axis=0)]
    tilt_tau_sat_pct = [float(100.0 * np.mean(np.abs(tilt_tau[:, k]) >= 5.95)) for k in range(4)]
    swing_deg_peak = float(np.max(np.abs(swing)))

    # Electrical & numerical
    peak_motor_A = float(np.max(m_A))
    peak_esc_A = float(np.max(e_A))
    min_flight_V = float(np.min(f_V))
    min_ground_V = float(np.min(g_V))
    finite_arrays = [
        t, s_T, s_com, z_com, y_base, v_T, v_N, head, roll, delta,
        loads, w_loads_any, fn_wall, ft_wall, thrust, tilt, w_rad, w_tau,
        m_A, e_A, f_V, g_V, f_Wh, g_Wh,
    ]
    nan_or_inf = bool(any(not np.all(np.isfinite(arr)) for arr in finite_arrays))

    # Historical strict 10 s check (STRICTLY observe-only!)
    sm = (t_all > strict_win_start_s + 1e-9) & (t_all <= strict_win_end_s + 1e-9)
    expected_strict_n = int(round((strict_win_end_s - strict_win_start_s) * physics_hz))
    if int(np.sum(sm)) >= expected_strict_n - 1:
        st = t_all[sm]
        ss = traj["s_T"][sm]
        ssc = traj["s_com"][sm]
        szc = traj["z_com"][sm]
        sl = traj["wall_loads"][sm]
        sh = traj["head_err_deg"][sm]
        sr = traj["max_roll_err_deg"][sm]
        sg = traj["ground_contact"][sm]
        snw = traj["nonwheel_contact"][sm]
        sd = strict_win_end_s - strict_win_start_s
        s_t1 = strict_win_start_s + sd / 3.0
        s_t2 = strict_win_start_s + 2.0 * sd / 3.0

        def _sv(mm: np.ndarray) -> float:
            ii = np.flatnonzero(mm)
            return float((ss[ii[-1]] - ss[ii[0]]) / max(1e-9, st[ii[-1]] - st[ii[0]])) if len(ii) >= 2 else 0.0

        ve_s = _sv(st <= s_t1 + 1e-9)
        vm_s = _sv((st > s_t1 + 1e-9) & (st <= s_t2 + 1e-9))
        vl_s = _sv(st > s_t2 + 1e-9)
        s_rb = float(np.max(np.maximum.accumulate(ss) - ss))
        s_ds_b = float(ss[-1] - ss[0])
        s_ds_c = float(ssc[-1] - ssc[0])
        s_dz_c = float(szc[-1] - szc[0])
        strict_10s_pass = bool(
            float(np.min(sl)) >= 0.2
            and not bool(np.any(sg))
            and not bool(np.any(snw))
            and float(np.max(sh)) <= 5.0
            and float(np.max(sr)) <= 5.0
            and s_ds_b >= 0.5
            and s_ds_c >= 0.5
            and s_dz_c > 0.0
            and ve_s >= 0.05
            and vm_s >= 0.05
            and vl_s >= 0.05
            and vl_s >= 0.5 * vm_s
            and s_rb < 0.02
            and not meta.get("bus_collapse", False)
            and float(np.max(traj["max_esc_A"][sm])) <= 80.0001
            and (not meta.get("research_reversible", False) or float(np.max(traj["max_motor_A"][sm])) <= 65.0001)
        )
    else:
        strict_10s_pass = False

    # Build audit_plan.md D1 schema + design.md Section 4 schema
    return dict(
        # Eval scope
        eval_start_s=float(t[0]),
        eval_end_s=float(t[-1]),
        eval_duration_s=float(t[-1] - t[0]),
        eval_substeps=n,
        # Core 4-tier metrics (wall_0 only)
        four_wheel_wall=four_wheel_wall_metrics,
        # Convenient flat aliases for gt0p0 / gt0p2
        longest_4w_wall_s=w0["longest_4w_wall_s"],
        longest_4w_wall_steps=w0["longest_4w_wall_steps"],
        total_4w_wall_s=w0["total_4w_wall_s"],
        total_4w_wall_steps=w0["total_4w_wall_steps"],
        pct_4w_wall=w0["pct_4w_wall"],
        longest_4w_up_s=w0["longest_4w_up_s"],
        longest_4w_up_steps=w0["longest_4w_up_steps"],
        total_4w_up_s=w0["total_4w_up_s"],
        total_4w_up_steps=w0["total_4w_up_steps"],
        pct_4w_up=w0["pct_4w_up"],
        ds_longest_4w_up_m=float(u0_win["ds_base_m"]) if u0_win else 0.0,
        dz_longest_4w_up_m=float(u0_win["dz_com_m"]) if u0_win else 0.0,
        longest_4w_up_s_gt0p2=w02["longest_4w_up_s"],
        longest_4w_wall_s_gt0p2=w02["longest_4w_wall_s"],
        # Whole-window displacement & peak
        ds_base_m=ds_base_m,
        ds_com_m=ds_com_m,
        dz_com_m=dz_com_m,
        max_climb_height=max_climb_height,
        max_s_T_m=float(np.max(s_T)),
        max_z_com_m=float(np.max(z_com)),
        peak_v_T_mps=float(np.max(v_T)),
        mean_v_T_mps=float(np.mean(v_T)),
        # Contact cleanliness
        pct_no_ground_contact=pct_no_ground,
        pct_no_nonwheel_contact=pct_no_nonwheel,
        ground_events=int(meta.get("ground_events", 0)),
        nonwheel_events=int(meta.get("nonwheel_events", 0)),
        first_ground=meta.get("first_ground"),
        first_nonwheel=meta.get("first_nonwheel"),
        floor_wall_overlap_s=floor_wall_overlap_s,
        # Load distribution
        min_wheel_N=min_wheel_N,
        min_per_wheel_N=min_per_wheel_N,
        mean_per_wheel_N=mean_per_wheel_N,
        pct_lt_0p2N=pct_lt_0p2N,
        pct_gt_0N=pct_gt_0N,
        unload_events=unload_events,
        # Attitude & trajectory
        peak_head_err_deg=peak_head_deg,
        mean_head_err_deg=mean_head_deg,
        peak_roll_err_deg=peak_roll_deg,
        signed_delta_deg_min=signed_delta_min,
        signed_delta_deg_max=signed_delta_max,
        peak_lateral_m=peak_lateral_m,
        yaw_drift_deg=yaw_drift_deg,
        # Speeds & rollback
        v_early_mps=v_early,
        v_mid_mps=v_mid,
        v_late_mps=v_late,
        late_mid_ratio=late_mid_ratio,
        max_rollback_m=max_rollback_m,
        rollback_events=rollback_events,
        # Friction / scrubbing diagnostics
        mean_fn_wall_N=mean_fn_wall,
        mean_ft_wall_N=mean_ft_wall,
        mean_wheel_rad_s=mean_wheel_rad_s,
        mean_wheel_tau_Nm=mean_wheel_tau_Nm,
        mean_wheel_slip_est_mps=mean_wheel_slip_est_mps,
        # Aero & actuators
        mean_thrust_per_N=mean_thrust_per_N,
        mean_thrust_sum_N=float(np.sum(mean_thrust_per_N)),
        peak_thrust_per_N=peak_thrust_per_N,
        mean_tilt_deg=mean_tilt_deg,
        tilt_tau_sat_pct=tilt_tau_sat_pct,
        swing_deg_peak=swing_deg_peak,
        # Electrical & numerical
        peak_motor_A=peak_motor_A,
        peak_esc_A=peak_esc_A,
        min_flight_V=min_flight_V,
        min_ground_V=min_ground_V,
        flight_Wh=float(f_Wh[-1]),
        ground_Wh=float(g_Wh[-1]),
        bus_collapse=bool(meta.get("bus_collapse", False)),
        esc_overcurrent=bool(meta.get("esc_overcurrent", False)),
        motor_overcurrent=bool(meta.get("motor_overcurrent", False)),
        nan_or_inf=nan_or_inf,
        # Strictly observe-only historical comparisons (never blocking)
        observed_only=dict(
            strict_10s_pass=strict_10s_pass,
            peak_head_err_deg=peak_head_deg,
            peak_roll_err_deg=peak_roll_deg,
            head_err_excess_vs_5deg=float(peak_head_deg - 5.0),
            roll_err_excess_vs_5deg=float(peak_roll_deg - 5.0),
            max_rollback_m=max_rollback_m,
            v_early_mps=v_early,
            v_mid_mps=v_mid,
            v_late_mps=v_late,
            late_mid_ratio=late_mid_ratio,
            motor_gt_65A_warning=bool(peak_motor_A > 65.0),
            esc_conservative_warning=bool(peak_esc_A > 80.0),
        ),
    )
