"""Fast smoke test for continuous ground -> yaw(-90) -> fillet transition -> 10 s climb (stock 30 & 40 deg)."""

from __future__ import annotations

import math
import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from atmo_r35.plant import ClimbPlant, DT_CTRL, run_climb
from atmo_r37.controller import StockBroadsideTransitionController


def probe_case(name: str, theta_deg: float, corner_radius_m: float, dur_s: float = 20.0, **ctrl_kw):
    t0 = time.perf_counter()
    plant = ClimbPlant(
        theta_deg=theta_deg,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=1.0,
        alpha_init_deg=(90.0, 90.0, 90.0, 90.0),
        swing_init_deg=(0.0, 0.0, 0.0, 0.0),
        init_yaw_deg=0.0,
        ground_start=True,
        ground_x0_m=1.60,
        corner_radius_m=corner_radius_m,
        wall_half_len=14.0,
        gravity_proxy=False,
        record_history=True,
        max_substeps=int(round(dur_s * 1200)) + 100,
        early_stop=False,
    )
    ctrl = StockBroadsideTransitionController(
        theta_deg=theta_deg,
        corner_radius_m=corner_radius_m,
        **ctrl_kw,
    )
    traj, meta, phase_trace = run_climb(plant, ctrl, dur_s)
    dt = time.perf_counter() - t0
    obs = plant.observer.finalize()
    tiers = obs["four_wheel_wall"]
    # Also compute exact 4w_up_noground_nonwheel run on raw traj!
    t = traj["t"]
    wloads = traj["wall_loads"]
    wmin = wloads.min(axis=1)
    vt = traj["v_T"]
    gc = traj["ground_contact"]
    nw = traj["nonwheel_contact"]
    ok_strict = (wmin > 0.0) & (vt > 0.0) & (~gc) & (~nw)
    ok_02 = (wmin > 0.2) & (vt > 0.0) & (~gc) & (~nw)
    def longest_span(mask):
        best = cur = 0
        b0 = b1 = c0 = 0
        for i, m in enumerate(mask):
            if m:
                if cur == 0:
                    c0 = i
                cur += 1
                if cur > best:
                    best = cur
                    b0, b1 = c0, i
            else:
                cur = 0
        return best / 1200.0, (float(t[b0]), float(t[b1])) if best else (0.0, 0.0)

    ls, sp = longest_span(ok_strict)
    ls02, _ = longest_span(ok_02)
    i0 = int(round(sp[0] * 1200)) if ls > 0 else 0
    i1 = min(len(t) - 1, int(round(sp[1] * 1200))) if ls > 0 else 0
    ds_win = float(traj["s_com"][i1] - traj["s_com"][i0]) if ls > 0 else 0.0
    dz_win = float(traj["z_com"][i1] - traj["z_com"][i0]) if ls > 0 else 0.0
    vt_win = vt[i0:i1+1] if ls > 0 else np.array([0.0])

    # Check nonwheel contacts during each phase
    nw_t = t[nw]
    nw_info = f"nw_steps={int(nw.sum())} (first={nw_t[0]:.3f}s)" if nw.any() else "nw=0"
    print(f"\n=== [{name}] theta={theta_deg} R={corner_radius_m} | {dt:.2f}s ({obs['n_substeps']/dt:.0f} step/s) ===")
    print(f"  phases: {phase_trace}")
    print(f"  STRICT 4w_up_ng_nw: {ls:.3f}s [{sp[0]:.2f}..{sp[1]:.2f}s] (>0.2N: {ls02:.3f}s)")
    print(f"  win ds_com={ds_win:+.4f}m dz_com={dz_win:+.4f}m v_T=[{vt_win.min():.4f}, med={np.median(vt_win):.4f}, max={vt_win.max():.4f}] m/s")
    print(f"  end: pos={np.round(traj['pos'][-1], 3).tolist()} s_T={traj['s_T'][-1]:.3f} z_com={traj['z_com'][-1]:.3f} | {nw_info}")
    print(f"  esc={obs['peak_esc_A']:.1f}A min_V={obs['min_flight_V']:.2f}V max_abs_xfrc={plant.max_abs_xfrc_base} err={meta.get('error')}")
    if ls > 0:
        print(f"  win meanL={np.round(wloads[i0:i1+1].mean(axis=0), 2).tolist()} minL={np.round(wloads[i0:i1+1].min(axis=0), 2).tolist()}")
    else:
        print(f"  overall max s_T={traj['s_T'].max():.3f}, max z_com={traj['z_com'].max():.3f}, wall_any={int((wmin>0).sum())} steps")
    # Print short timeline snapshots
    marks = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 8.0, 12.0, 18.0]
    for tm in marks:
        idx = min(len(t) - 1, int(round(tm * 1200)))
        if idx >= len(t) or t[idx] > dur_s:
            continue
        print(
            f"    t={t[idx]:5.2f}s pos={np.round(traj['pos'][idx],2).tolist()} "
            f"s_T={traj['s_T'][idx]:+5.2f} v_T={vt[idx]:+5.3f} "
            f"L={np.round(wloads[idx],1).tolist()} g={int(gc[idx])} nw={int(nw[idx])} "
            f"F={np.round(traj['thrust_N'][idx],1).tolist()}"
        )


def main():
    probe_case(
        "stock_30_cont",
        theta_deg=30.0,
        corner_radius_m=1.0,
        dur_s=22.0,
        drive_stop_x=3.05,
        turn_lift_per_prop_N=17.5,
        turn_diff_max_N=12.0,
        turn_yaw_kp=25.0,
        turn_yaw_kd=6.0,
        turn_done_err_deg=5.0,
        turn_done_wz_rad_s=0.5,
        turn_max_s=4.5,
        trans_f_hi_N=26.0,
        trans_f_lo_N=18.0,
        trans_alpha_hi_deg=85.0,
        trans_alpha_lo_deg=32.0,
        trans_max_vT_mps=0.55,
        trans_max_s=6.0,
        climb_f_hi_N=28.0,
        climb_alpha_hi_deg=88.0,
        climb_alpha_lo_deg=90.0,
    )
    probe_case(
        "stock_40_cont",
        theta_deg=40.0,
        corner_radius_m=1.2,
        dur_s=22.0,
        drive_stop_x=2.95,
        turn_lift_per_prop_N=17.5,
        turn_diff_max_N=12.0,
        turn_yaw_kp=25.0,
        turn_yaw_kd=6.0,
        turn_done_err_deg=5.0,
        turn_done_wz_rad_s=0.5,
        turn_max_s=4.5,
        trans_f_hi_N=27.0,
        trans_f_lo_N=19.0,
        trans_alpha_hi_deg=85.0,
        trans_alpha_lo_deg=32.0,
        trans_max_vT_mps=0.55,
        trans_max_s=6.0,
        climb_f_hi_N=30.0,
        climb_alpha_hi_deg=90.0,
        climb_alpha_lo_deg=90.0,
        climb_swing_deg=(5.0, 0.0, 0.0, -5.0),
    )


if __name__ == "__main__":
    main()
