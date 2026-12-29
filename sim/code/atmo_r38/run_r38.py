"""R38 official 1200 Hz evaluation suite: oracle=false base vs oracle=false + residual PPO.

Strictly enforces:
  - Disjoint held-out TEST_SEEDS = (38900, 38901, 38902) (never seen in train or val!)
  - Native 1200 Hz MuJoCo free-base dynamics, gravity=[0,0,-9.81], stock pos_prop,
    ground_start=True, max_abs_xfrc_base==0.0, max_abs_qfrc_applied==0.0.
  - Strictly truth-free onboard operation (`oracle=False`, `oracle_signals=[]`).
  - Zero model caching during evaluation (fresh ClimbPlant per episode).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from atmo_r35.metrics import summarize_plan_e
from atmo_r35.plant import ClimbPlant, PHYSICS_HZ, save_run_artifacts
from atmo_r38.controller import OnboardBroadsideController, run_onboard_episode
from atmo_r38.estimator import OnboardEstimator
from atmo_r38.rl_env import TEST_SEEDS, THETA_PRESETS, build_obs_from_est
from atmo_r38.sensors import (
    ClimbSensorBridge,
    apply_extra_dr_to_plant,
    dr_to_plant_params,
    make_r38_dr,
)

OUT_DIR = ROOT / "deliverables/r38"
RUNS_DIR = OUT_DIR / "runs"
SUMMARY_JSON = OUT_DIR / "physics/r38_summary.json"


def _preset_for(theta: float) -> dict:
    if theta in THETA_PRESETS:
        return THETA_PRESETS[theta]
    return dict(corner_radius_m=1.2, climb_f_hi_N=30.5, climb_alpha_hi_deg=90.0, climb_alpha_lo_deg=90.0, climb_swing_deg=(5.0, 0.0, 0.0, -5.0), dur_s=26.0)


def build_cases() -> list[dict]:
    cases: list[dict] = []
    # 1. Primary nominal (30/35/40 deg, test seed 38900)
    for th in (30.0, 35.0, 40.0):
        pr = _preset_for(th)
        cases.append(dict(
            case_id=f"nom_{int(th)}_s{TEST_SEEDS[0]}", group="primary_nominal",
            theta_deg=th, level="nominal", seed=TEST_SEEDS[0], dur_s=float(pr["dur_s"]),
            overrides={},
        ))
    # 2. Boundary 41.5 deg nominal
    cases.append(dict(
        case_id=f"nom_41p5_s{TEST_SEEDS[0]}", group="boundary",
        theta_deg=41.5, level="nominal", seed=TEST_SEEDS[0], dur_s=26.0, overrides={},
    ))
    # 3. Mild disturbance (30/35/40 deg, test seed 38900)
    for th in (30.0, 35.0, 40.0):
        pr = _preset_for(th)
        cases.append(dict(
            case_id=f"mild_{int(th)}_s{TEST_SEEDS[0]}", group="mild",
            theta_deg=th, level="mild", seed=TEST_SEEDS[0], dur_s=float(pr["dur_s"]),
            overrides={},
        ))
    # 4. Held-out harsh disturbance matrix (30/35/40 deg x 3 unseen TEST_SEEDS = 9 cases)
    for th in (30.0, 35.0, 40.0):
        pr = _preset_for(th)
        for sd in TEST_SEEDS:
            cases.append(dict(
                case_id=f"harsh_{int(th)}_s{sd}", group="harsh",
                theta_deg=th, level="harsh", seed=int(sd), dur_s=float(pr["dur_s"]),
                overrides={},
            ))
    # 5. Targeted physics perturbations aligned with R37 (nominal sensors + explicit plant offset)
    for tag, ov in [
        ("soc085", {"soc_override": 0.85}),
        ("fric085", {"friction_scale_override": 0.85}),
        ("mass105", {"mass_scale_override": 1.05}),
    ]:
        cases.append(dict(
            case_id=f"pert_30_{tag}_s{TEST_SEEDS[0]}", group="perturbation",
            theta_deg=30.0, level="nominal", seed=TEST_SEEDS[0], dur_s=24.0, overrides=ov,
        ))
    return cases


def _longest_mask(mask: np.ndarray, t: np.ndarray) -> tuple[float, tuple[float, float], int, int]:
    best = cur = 0
    b0 = b1 = c0 = 0
    for i, m in enumerate(mask):
        if m:
            if cur == 0:
                c0 = i
            cur += 1
            if cur > best:
                best, b0, b1 = cur, c0, i
        else:
            cur = 0
    if best == 0:
        return 0.0, (0.0, 0.0), 0, 0
    return float(best / PHYSICS_HZ), (float(t[b0]), float(t[b1])), int(b0), int(b1)


def _eval_one_worker(args: tuple[dict, str, str | None]) -> dict:
    spec, method, model_path = args
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = "1"
    import torch
    torch.set_num_threads(1)

    policy = None
    if method == "oracle_false_ppo":
        from stable_baselines3 import PPO
        policy = PPO.load(model_path, device="cpu")

    t0 = time.perf_counter()
    th = float(spec["theta_deg"])
    dur_s = float(spec["dur_s"])
    pr = _preset_for(th)
    ov = dict(spec.get("overrides") or {})
    dr = make_r38_dr(
        level=spec["level"],
        seed=int(spec["seed"]),
        theta_deg=th,
        soc_override=ov.get("soc_override"),
        mass_scale_override=ov.get("mass_scale_override"),
        friction_scale_override=ov.get("friction_scale_override"),
    )
    plant = ClimbPlant(
        theta_deg=th,
        prop_mode="pos_prop",
        orientation="belly",
        eta_rev=1.0,
        alpha_init_deg=(90.0, 90.0, 90.0, 90.0),
        swing_init_deg=(0.0, 0.0, 0.0, 0.0),
        init_yaw_deg=0.0,
        soc_init=float(dr.flight_soc),
        ground_start=True,
        ground_x0_m=1.60,
        corner_radius_m=float(pr["corner_radius_m"]),
        wall_half_len=14.0,
        gravity_proxy=False,
        params=dr_to_plant_params(dr),
        record_history=True,
        max_substeps=int(round(dur_s * PHYSICS_HZ)) + 100,
        early_stop=False,
    )
    apply_extra_dr_to_plant(plant, dr)
    bridge = ClimbSensorBridge(dr)
    est = OnboardEstimator(theta_deg=th, mass_nom_kg=6.2808, init_pos_m=(1.60, 0.0, float(plant.pos0[2])))
    ctrl = OnboardBroadsideController(
        theta_deg=th,
        corner_radius_m=float(pr["corner_radius_m"]),
        climb_f_hi_N=float(pr["climb_f_hi_N"]),
        climb_alpha_hi_deg=float(pr["climb_alpha_hi_deg"]),
        climb_alpha_lo_deg=float(pr["climb_alpha_lo_deg"]),
        climb_swing_deg=pr["climb_swing_deg"],
        mass_nom_kg=6.2808,
    )

    # Gate RL residual to attach/climb phases (matches training env)
    def _obs_fn(e_state, c_obj, prev_a):
        return build_obs_from_est(e_state, c_obj, prev_a)

    traj, meta, trace = run_onboard_episode(
        plant, bridge, est, ctrl, dur_s,
        policy=policy,
        obs_builder=_obs_fn if policy is not None else None,
        decision_every_ticks=5,
    )
    elapsed_s = time.perf_counter() - t0
    obs = plant.observer.finalize()
    plan_e = summarize_plan_e(traj, meta, eval_start_s=0.0, eval_end_s=dur_s)

    t = traj["t"]
    wl = traj["wall_loads"]
    wmin = wl.min(axis=1)
    vt = traj["v_T"]
    gc = traj["ground_contact"]
    nw = traj["nonwheel_contact"]

    strict_s, strict_span, i0, i1 = _longest_mask((wmin > 0.0) & (vt > 0.0) & (~gc) & (~nw), t)
    strict_02_s, _, _, _ = _longest_mask((wmin > 0.2) & (vt > 0.0) & (~gc) & (~nw), t)
    strict_10_s, _, _, _ = _longest_mask((wmin > 1.0) & (vt > 0.0) & (~gc) & (~nw), t)
    wall_only_s, _, _, _ = _longest_mask((wmin > 0.0) & (~gc) & (~nw), t)

    win_ds = float(traj["s_com"][i1] - traj["s_com"][i0]) if strict_s > 0 else 0.0
    win_dz = float(traj["z_com"][i1] - traj["z_com"][i0]) if strict_s > 0 else 0.0
    win_min_L = [float(x) for x in wl[i0:i1 + 1].min(axis=0)] if strict_s > 0 else [0.0] * 4
    win_mean_L = [float(x) for x in wl[i0:i1 + 1].mean(axis=0)] if strict_s > 0 else [0.0] * 4
    pass_10s = bool(strict_s >= 10.0 and win_ds > 0.0 and win_dz > 0.0 and int(nw.sum()) == 0)
    pass_10s_climb = bool(strict_s >= 10.0 and win_ds > 0.0 and win_dz > 0.0)

    # Offline estimator accuracy snapshot (strictly post-episode audit, never used by controller)
    est_err_end_m = float(np.linalg.norm(est.state.pos_est - plant.data.qpos[:3])) if est.state else 0.0

    summary = dict(plan_e)
    summary.update(
        case_id=spec["case_id"],
        method=method,
        group=spec["group"],
        theta_deg=th,
        level=spec["level"],
        seed=int(spec["seed"]),
        corner_radius_m=float(pr["corner_radius_m"]),
        overrides=ov,
        dr_mass_scale=float(dr.mass_scale),
        dr_thrust_scale=float(dr.thrust_scale),
        dr_mu_scale=float(dr.mu_scale),
        dr_flight_soc=float(dr.flight_soc),
        dr_flight_r_ohm=float(dr.flight_r_ohm),
        physics_hz=meta["physics_hz"],
        gravity_proxy=meta["gravity_proxy"],
        gravity_vec=meta["gravity_vec"],
        prop_mode=meta["prop_mode"],
        research_reversible=meta["research_reversible"],
        ground_start=meta["ground_start"],
        max_abs_xfrc_base=meta["max_abs_xfrc_base"],
        max_abs_qfrc_applied=meta["max_abs_qfrc_applied"],
        wall_load_source=meta["wall_load_source"],
        oracle=meta["oracle"],
        oracle_signals=meta["oracle_signals"],
        sensor_frames=meta["sensor_frames"],
        odom_updates=meta["odom_updates"],
        dropped_wheel_pulses=meta["dropped_wheel_pulses"],
        rl_policy_used=meta["rl_policy_used"],
        rl_latency_ms_p50=meta["rl_latency_ms_p50"],
        rl_mean_abs_action=meta["rl_mean_abs_action"],
        est_pos_err_end_m=round(est_err_end_m, 4),
        controller_phase_trace=trace,
        error=meta.get("error"),
        pass_10s_strict=pass_10s,
        pass_10s_climb=pass_10s_climb,
        strict_4w_up_ng_nw_s=strict_s,
        strict_4w_up_ng_nw_gt0p2_s=strict_02_s,
        strict_4w_up_ng_nw_gt1p0_s=strict_10_s,
        strict_4w_wall_ng_nw_s=wall_only_s,
        strict_span_s=[strict_span[0], strict_span[1]],
        win_ds_com_m=win_ds,
        win_dz_com_m=win_dz,
        win_min_per_wheel_N=win_min_L,
        win_mean_per_wheel_N=win_mean_L,
        total_nw_steps=int(nw.sum()),
        first_nonwheel=meta.get("first_nonwheel"),
        peak_esc_A=float(obs["peak_esc_A"]),
        min_flight_V=float(obs["min_flight_V"]),
        elapsed_s=round(elapsed_s, 3),
        steps_per_sec=round(float(obs["n_substeps"] / max(1e-6, elapsed_s)), 1),
    )
    art = save_run_artifacts(RUNS_DIR / method / spec["case_id"], traj, summary, stride=4)
    summary["raw_csv_rows"] = art["raw_csv_rows"]
    summary["raw_csv_bytes"] = art["raw_csv_bytes"]
    import gc
    del traj, plant, bridge, est, ctrl, policy
    gc.collect()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=str(OUT_DIR / "rl/models/ppo_r38_v1/best_model.zip"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    model_path = args.model
    assert Path(model_path).exists(), f"Missing model: {model_path}"
    cases = build_cases()
    jobs = [(c, "oracle_false_base", None) for c in cases] + [(c, "oracle_false_ppo", model_path) for c in cases]
    print(f"Running {len(jobs)} authoritative 1200 Hz episodes with {args.workers} workers (model={model_path})...")
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_one_worker, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(
                f"[{r['method']:17s}] {r['case_id']:24s} | strict={r['strict_4w_up_ng_nw_s']:6.3f}s "
                f"nw={r['total_nw_steps']:4d} ds={r['win_ds_com_m']:+.4f}m minL={min(r['win_min_per_wheel_N']):.2f}N "
                f"V={r['min_flight_V']:.2f}V errE={r['est_pos_err_end_m']:.3f}m "
                f"PASS={r['pass_10s_strict']} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )
    results.sort(key=lambda x: (x["method"], x["group"], x["case_id"]))
    total_s = time.perf_counter() - t0

    # Group comparison summary
    def _agg(method: str, group: str | None = None) -> dict:
        rows = [r for r in results if r["method"] == method and (group is None or r["group"] == group)]
        if not rows:
            return {}
        return dict(
            n=len(rows),
            pass_10s_strict=sum(1 for r in rows if r["pass_10s_strict"]),
            pass_10s_climb=sum(1 for r in rows if r["pass_10s_climb"]),
            mean_strict_s=round(float(np.mean([r["strict_4w_up_ng_nw_s"] for r in rows])), 3),
            mean_gt10_s=round(float(np.mean([r["strict_4w_up_ng_nw_gt1p0_s"] for r in rows])), 3),
            mean_nw_steps=round(float(np.mean([r["total_nw_steps"] for r in rows])), 1),
            zero_nw_count=sum(1 for r in rows if r["total_nw_steps"] == 0),
            mean_min_V=round(float(np.mean([r["min_flight_V"] for r in rows])), 2),
            max_esc_A=round(float(np.max([r["peak_esc_A"] for r in rows])), 2),
            mean_est_pos_err_end_m=round(float(np.mean([r["est_pos_err_end_m"] for r in rows])), 4),
            rl_latency_ms_p50=round(float(np.median([r["rl_latency_ms_p50"] for r in rows if r["rl_latency_ms_p50"] > 0])), 3) if any(r["rl_latency_ms_p50"] > 0 for r in rows) else 0.0,
        )

    groups = ("primary_nominal", "boundary", "mild", "harsh", "perturbation")
    out = dict(
        schema_version="r38_oracle_false_residual_rl_v1",
        generated_by="atmo_r38/run_r38.py",
        model_path=model_path,
        test_seeds=list(TEST_SEEDS),
        total_episodes=len(results),
        total_elapsed_s=round(total_s, 2),
        all_oracle_false=all(r["oracle"] is False and r["oracle_signals"] == [] for r in results),
        all_1200hz_real_gravity=all(r["physics_hz"] == 1200.0 and not r["gravity_proxy"] and r["gravity_vec"] == [0.0, 0.0, -9.81] for r in results),
        all_stock_pos_prop=all(r["prop_mode"] == "pos_prop" and not r["research_reversible"] for r in results),
        all_zero_xfrc=all(r["max_abs_xfrc_base"] == 0.0 and r["max_abs_qfrc_applied"] == 0.0 for r in results),
        comparison={
            m: {
                "overall": _agg(m, None),
                **{g: _agg(m, g) for g in groups},
            }
            for m in ("oracle_false_base", "oracle_false_ppo")
        },
        episodes=[
            {k: r[k] for k in (
                "case_id", "method", "group", "theta_deg", "level", "seed", "overrides",
                "dr_mass_scale", "dr_thrust_scale", "dr_mu_scale", "dr_flight_soc", "dr_flight_r_ohm",
                "pass_10s_strict", "pass_10s_climb",
                "strict_4w_up_ng_nw_s", "strict_4w_up_ng_nw_gt0p2_s", "strict_4w_up_ng_nw_gt1p0_s",
                "win_ds_com_m", "win_dz_com_m", "win_min_per_wheel_N", "win_mean_per_wheel_N",
                "total_nw_steps", "first_nonwheel", "peak_esc_A", "min_flight_V",
                "est_pos_err_end_m", "sensor_frames", "dropped_wheel_pulses",
                "rl_latency_ms_p50", "rl_mean_abs_action", "oracle", "oracle_signals",
                "raw_csv_rows", "raw_csv_bytes", "elapsed_s", "steps_per_sec",
            )}
            for r in results
        ],
    )
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved {SUMMARY_JSON} in {total_s:.1f}s")
    for m in ("oracle_false_base", "oracle_false_ppo"):
        print(f"  {m:17s}:", json.dumps(out["comparison"][m]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
