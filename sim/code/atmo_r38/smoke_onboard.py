"""Smoke check for R38 strictly truth-free (oracle=false) controller on 30/35/40 deg."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from atmo_r35.plant import ClimbPlant, PHYSICS_HZ
from atmo_r38.controller import OnboardBroadsideController, run_onboard_episode
from atmo_r38.estimator import OnboardEstimator
from atmo_r38.sensors import ClimbSensorBridge, apply_extra_dr_to_plant, dr_to_plant_params, make_r38_dr


def _longest_mask(mask: np.ndarray) -> float:
    best = cur = 0
    for m in mask:
        if m:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best / PHYSICS_HZ)


def run_case(label: str, theta: float, corner_r: float, f_hi: float, a_hi: float, a_lo: float, sw, level: str, seed: int, dur_s: float = 24.0):
    t0 = time.perf_counter()
    dr = make_r38_dr(level=level, seed=seed, theta_deg=theta)
    params = dr_to_plant_params(dr)
    plant = ClimbPlant(
        theta_deg=theta,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=1.0,
        alpha_init_deg=(90.0, 90.0, 90.0, 90.0),
        swing_init_deg=(0.0, 0.0, 0.0, 0.0),
        init_yaw_deg=0.0,
        soc_init=float(dr.flight_soc),
        ground_start=True,
        ground_x0_m=1.60,
        corner_radius_m=corner_r,
        wall_half_len=14.0,
        gravity_proxy=False,
        params=params,
        record_history=True,
        max_substeps=int(round(dur_s * PHYSICS_HZ)) + 100,
        early_stop=False,
    )
    apply_extra_dr_to_plant(plant, dr)
    bridge = ClimbSensorBridge(dr)
    est = OnboardEstimator(theta_deg=theta, mass_nom_kg=6.2808, init_pos_m=(1.60, 0.0, float(plant.pos0[2])))
    ctrl = OnboardBroadsideController(
        theta_deg=theta,
        corner_radius_m=corner_r,
        climb_f_hi_N=f_hi,
        climb_alpha_hi_deg=a_hi,
        climb_alpha_lo_deg=a_lo,
        climb_swing_deg=sw,
        mass_nom_kg=6.2808,
    )
    traj, meta, trace = run_onboard_episode(plant, bridge, est, ctrl, dur_s)
    elapsed = time.perf_counter() - t0
    wmin = traj["wall_loads"].min(axis=1)
    vt = traj["v_T"]
    gc = traj["ground_contact"]
    nw = traj["nonwheel_contact"]
    strict_s = _longest_mask((wmin > 0.0) & (vt > 0.0) & (~gc) & (~nw))
    sps = len(traj["t"]) / max(1e-6, elapsed)
    print(
        f"[{label:22s}] th={theta:4.1f} lvl={level:7s} s={seed} | "
        f"strict={strict_s:6.3f}s nw={int(nw.sum()):5d} "
        f"esc={meta['peak_esc_A']:5.1f}A V={meta['min_flight_V']:5.2f}V "
        f"oracle={meta['oracle']} frames={meta['sensor_frames']} dropW={meta['dropped_wheel_pulses']} "
        f"err={meta['error']} | {elapsed:.2f}s ({sps:.0f} step/s)"
    )
    print("   phases:", [(p["t_s"], p["phase"]) for p in trace])


def main():
    specs = [
        ("30_nom", 30.0, 1.0, 28.5, 88.0, 90.0, (0, 0, 0, 0), "nominal", 38001, 24.0),
        ("35_nom", 35.0, 1.1, 29.5, 90.0, 90.0, (0, 0, 0, 0), "nominal", 38002, 24.0),
        ("40_nom", 40.0, 1.2, 30.0, 90.0, 90.0, (5, 0, 0, -5), "nominal", 38003, 25.0),
        ("30_mild", 30.0, 1.0, 28.5, 88.0, 90.0, (0, 0, 0, 0), "mild", 38011, 24.0),
        ("30_harsh", 30.0, 1.0, 28.5, 88.0, 90.0, (0, 0, 0, 0), "harsh", 38021, 24.0),
        ("40_harsh", 40.0, 1.2, 30.0, 90.0, 90.0, (5, 0, 0, -5), "harsh", 38022, 25.0),
    ]
    for s in specs:
        run_case(*s)


if __name__ == "__main__":
    main()
