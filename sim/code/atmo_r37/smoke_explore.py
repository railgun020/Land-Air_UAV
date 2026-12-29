"""Fast smoke test & throughput probe for stock broadside 30..40 deg climb."""

from __future__ import annotations

import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from atmo_r11.hw2.physics import KF
from atmo_r35.controllers import BroadsideWallController
from atmo_r35.plant import ClimbPlant, PHYSICS_HZ, run_climb


def _f_to_w0(F: list[float]) -> np.ndarray:
    f = np.asarray(F, dtype=float)
    return np.sqrt(np.maximum(0.0, f) / KF)


def test_wall_case(theta_deg: float, alpha_deg: list[float], swing_deg: list[float], f_hi: float, dur_s: float = 12.0, label: str = ""):
    t0 = time.perf_counter()
    forces = [f_hi, 0.0, 0.0, f_hi]
    plant = ClimbPlant(
        theta_deg=theta_deg,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=1.0,
        alpha_init_deg=tuple(alpha_deg),
        swing_init_deg=tuple(swing_deg),
        init_yaw_deg=-90.0,
        init_prop_rad_s=_f_to_w0(forces),
        gravity_proxy=False,
        wall_half_len=14.0,
        record_history=False,
        early_stop=False,
    )
    ctrl = BroadsideWallController(
        mode="stock",
        target_yaw_deg=-90.0,
        alpha_deg=tuple(alpha_deg),
        swing_deg=tuple(swing_deg),
        forces_N=tuple(forces),
        eta_rev=1.0,
        wheel_base_rad_s=0.0,
        use_prop_yaw_trim=True,
        kp_yaw=1.2,
        kd_yaw=0.4,
    )
    _, meta, _ = run_climb(plant, ctrl, dur_s)
    dt = time.perf_counter() - t0
    obs = plant.observer.finalize()
    tiers = obs["four_wheel_wall"]
    steps = obs["n_substeps"]
    print(
        f"[{label or f'{theta_deg}deg'}] F={f_hi:.1f} a={alpha_deg} sw={swing_deg} | "
        f"4w_up(0/0.1/0.2)={tiers['gt0p0']['longest_4w_up_s']:.3f}/{tiers['gt0p1']['longest_4w_up_s']:.3f}/{tiers['gt0p2']['longest_4w_up_s']:.3f}s "
        f"ds={obs['ds_com_m']:+.4f}m dz={obs['dz_com_m']:+.4f}m "
        f"meanL={np.round(obs['mean_per_wheel_N'], 2).tolist()} "
        f"nw={obs['pct_no_nonwheel_contact']:.1f}% g={obs['pct_no_ground_contact']:.1f}% "
        f"esc={obs['peak_esc_A']:.1f}A V={obs['min_flight_V']:.2f}V | "
        f"{dt:.2f}s ({steps/dt:.0f} step/s)"
    )
    return obs


def main():
    print("=== Smoke throughput + stock broadside 30/35/40 deg exploration ===")
    # 1. Verify 30 deg 12 s (baseline from R35)
    test_wall_case(30.0, [88.0, 50.0, 50.0, 88.0], [0.0]*4, 28.0, 12.0, "30_r35")
    # 2. Explore 35 deg
    test_wall_case(35.0, [90.0, 50.0, 50.0, 90.0], [0.0]*4, 29.0, 12.0, "35_F29")
    test_wall_case(35.0, [90.0, 90.0, 90.0, 90.0], [0.0]*4, 29.0, 12.0, "35_a90_F29")
    # 3. Explore 40 deg (test alpha_low, force, swing!)
    for f_hi in (28.0, 29.5, 30.5, 31.5, 32.5):
        test_wall_case(40.0, [90.0, 45.0, 45.0, 90.0], [0.0]*4, f_hi, 12.0, f"40_a45_F{f_hi}")
    for a_lo in (30.0, 60.0, 80.0, 90.0):
        test_wall_case(40.0, [90.0, a_lo, a_lo, 90.0], [0.0]*4, 30.0, 12.0, f"40_a{int(a_lo)}_F30")
    for sw in ([-5.0, 0.0, 0.0, 5.0], [5.0, 0.0, 0.0, -5.0], [-5.0, -5.0, 5.0, 5.0]):
        test_wall_case(40.0, [90.0, 90.0, 90.0, 90.0], sw, 30.0, 12.0, f"40_sw{int(sw[0])}_{int(sw[1])}")


if __name__ == "__main__":
    main()
