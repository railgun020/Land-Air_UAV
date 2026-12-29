"""Fast smoke test for StockBroadsideTransitionV2 (roll-stabilized continuous fillet climb)."""

from __future__ import annotations

import math
import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from atmo_r35.plant import ClimbPlant, run_climb
from atmo_r37.controller_v2 import StockBroadsideTransitionV2


def run_v2(name: str, theta_deg: float, corner_radius_m: float, dur_s: float = 20.0, **kw):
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
    ctrl = StockBroadsideTransitionV2(theta_deg=theta_deg, corner_radius_m=corner_radius_m, **kw)
    traj, meta, phase_trace = run_climb(plant, ctrl, dur_s)
    dt = time.perf_counter() - t0
    obs = plant.observer.finalize()
    t = traj["t"]
    wloads = traj["wall_loads"]
    wmin = wloads.min(axis=1)
    vt = traj["v_T"]
    gc = traj["ground_contact"]
    nw = traj["nonwheel_contact"]

    def longest(mask):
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
        return best / 1200.0, (float(t[b0]), float(t[b1])) if best else (0.0, 0.0), b0, b1

    ls, sp, i0, i1 = longest((wmin > 0.0) & (vt > 0.0) & (~gc) & (~nw))
    ls02, _, _, _ = longest((wmin > 0.2) & (vt > 0.0) & (~gc) & (~nw))
    ds_win = float(traj["s_com"][i1] - traj["s_com"][i0]) if ls > 0 else 0.0
    dz_win = float(traj["z_com"][i1] - traj["z_com"][i0]) if ls > 0 else 0.0
    print(f"\n=== [{name}] theta={theta_deg} R={corner_radius_m} | {dt:.2f}s ({obs['n_substeps']/dt:.0f} step/s) ===")
    print(f"  phases: {phase_trace}")
    print(f"  STRICT 4w_up_ng_nw: {ls:.3f}s [{sp[0]:.2f}..{sp[1]:.2f}s] (>0.2N: {ls02:.3f}s)")
    print(f"  win ds_com={ds_win:+.4f}m dz_com={dz_win:+.4f}m max_s_T={traj['s_T'].max():.3f} end_pos={np.round(traj['pos'][-1],2).tolist()}")
    print(f"  nw_steps={int(nw.sum())} first_nw={meta.get('first_nonwheel')} esc={obs['peak_esc_A']:.1f}A min_V={obs['min_flight_V']:.2f}V xfrc={plant.max_abs_xfrc_base}")
    if ls > 0:
        print(f"  win meanL={np.round(wloads[i0:i1+1].mean(axis=0),2).tolist()} minL={np.round(wloads[i0:i1+1].min(axis=0),2).tolist()} vT_med={np.median(vt[i0:i1+1]):.4f}")
    for tm in (1.0, 2.5, 3.5, 4.5, 5.5, 7.0, 9.0, 12.0, 16.0, 19.5):
        idx = min(len(t) - 1, int(round(tm * 1200)))
        if t[idx] > dur_s:
            continue
        print(f"    t={t[idx]:5.2f} pos={np.round(traj['pos'][idx],2).tolist()} s_T={traj['s_T'][idx]:+5.2f} v_T={vt[idx]:+5.3f} L={np.round(wloads[idx],1).tolist()} g={int(gc[idx])} nw={int(nw[idx])} F={np.round(traj['thrust_N'][idx],1).tolist()}")


def main():
    for th, R, f_climb, a_hi, sw, s_off in [
        (30.0, 1.0, 28.0, 88.0, (0.0, 0.0, 0.0, 0.0), 0.65),
        (40.0, 1.2, 30.0, 90.0, (5.0, 0.0, 0.0, -5.0), 0.70),
    ]:
        run_v2(
            f"stock_{int(th)}_glide_v3",
            theta_deg=th, corner_radius_m=R, dur_s=22.0,
            mode="gentle_glide",
            drive_stop_x=2.95,
            trans_f_hi_N=28.0, trans_f_lo_N=17.0,
            trans_alpha_hi_deg=78.0, trans_alpha_lo_deg=28.0,
            trans_v_target_mps=0.95,
            trans_roll_kp=35.0, trans_roll_kd=12.0,
            trans_s_done_offset_m=s_off,
            trans_max_s=6.0, trans_blend_s=0.9,
            climb_f_hi_N=f_climb, climb_alpha_hi_deg=a_hi, climb_alpha_lo_deg=90.0,
            climb_swing_deg=sw,
        )


if __name__ == "__main__":
    main()
