"""Sweep transition strategies (slide vs controlled lift-glide) for stock 30 & 40 deg."""

from __future__ import annotations

import os
from atmo_r37.smoke_transition import probe_case

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


def main():
    common_turn = dict(
        turn_lift_per_prop_N=17.5,
        turn_diff_max_N=12.0,
        turn_yaw_kp=25.0,
        turn_yaw_kd=6.0,
        turn_done_err_deg=5.0,
        turn_done_wz_rad_s=0.5,
        turn_max_s=3.5,
    )
    # 30 deg slide & glide
    probe_case(
        "30_slide_a26",
        theta_deg=30.0, corner_radius_m=1.0, dur_s=22.0,
        drive_stop_x=3.05, **common_turn,
        trans_f_hi_N=31.0, trans_f_lo_N=16.0,
        trans_alpha_hi_deg=80.0, trans_alpha_lo_deg=26.0,
        trans_max_vT_mps=0.80, trans_max_s=5.0, trans_blend_s=0.8,
        climb_f_hi_N=28.0, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0,
    )
    probe_case(
        "30_glide_a26",
        theta_deg=30.0, corner_radius_m=1.0, dur_s=22.0,
        drive_stop_x=3.05, **common_turn,
        trans_f_hi_N=30.0, trans_f_lo_N=24.0,
        trans_alpha_hi_deg=68.0, trans_alpha_lo_deg=26.0,
        trans_max_vT_mps=1.00, trans_max_s=5.0, trans_blend_s=0.8,
        climb_f_hi_N=28.0, climb_alpha_hi_deg=88.0, climb_alpha_lo_deg=90.0,
    )
    # 40 deg slide & glide
    probe_case(
        "40_slide_a26",
        theta_deg=40.0, corner_radius_m=1.2, dur_s=22.0,
        drive_stop_x=2.95, **common_turn,
        trans_f_hi_N=31.0, trans_f_lo_N=16.0,
        trans_alpha_hi_deg=80.0, trans_alpha_lo_deg=26.0,
        trans_max_vT_mps=0.80, trans_max_s=5.0, trans_blend_s=0.8,
        climb_f_hi_N=30.0, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(5.0, 0.0, 0.0, -5.0),
    )
    probe_case(
        "40_glide_a26",
        theta_deg=40.0, corner_radius_m=1.2, dur_s=22.0,
        drive_stop_x=2.95, **common_turn,
        trans_f_hi_N=30.0, trans_f_lo_N=24.0,
        trans_alpha_hi_deg=68.0, trans_alpha_lo_deg=26.0,
        trans_max_vT_mps=1.00, trans_max_s=5.0, trans_blend_s=0.8,
        climb_f_hi_N=30.0, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0,
        climb_swing_deg=(5.0, 0.0, 0.0, -5.0),
    )


if __name__ == "__main__":
    main()
