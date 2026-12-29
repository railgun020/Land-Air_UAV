"""R34 ultra-fast simulation benchmark, gravity-proxy equivalence proof,
analytical-reduced 2D optimization, 0.1-deg monotonic bisection, and real-wall confirm.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import minimize

from .controllers import (
    BackPropController,
    PosPropController,
    RevPropController,
    TransitionController,
    WheelOnlyController,
)
from .metrics import evaluate_climb
from .plant import ClimbPlant, DT_SUB
from .scene import clear_model_cache
from .scan import OUT, ROOT, save_compact_run
from atmo_r11.hw2.physics import KF


def read_sys_health() -> dict:
    mem_avail_gib = 0.0
    swap_used_gib = 0.0
    swap_total_gib = 0.0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_avail_gib = float(line.split()[1]) / (1024.0 * 1024.0)
            elif line.startswith("SwapTotal:"):
                swap_total_gib = float(line.split()[1]) / (1024.0 * 1024.0)
            elif line.startswith("SwapFree:"):
                swap_used_gib = swap_total_gib - float(line.split()[1]) / (1024.0 * 1024.0)
    l1, l5, l15 = os.getloadavg()
    disk_free_gib = shutil.disk_usage(ROOT).free / (1024.0**3)
    return dict(
        mem_avail_gib=round(mem_avail_gib, 2),
        swap_used_gib=round(swap_used_gib, 2),
        load_1m=round(l1, 2),
        load_5m=round(l5, 2),
        disk_free_gib=round(disk_free_gib, 2),
    )


def wait_for_mem(min_gib: float = 9.5) -> None:
    for _ in range(20):
        h = read_sys_health()
        if h["mem_avail_gib"] >= min_gib:
            return
        time.sleep(1.5)
    raise RuntimeError(f"MemAvailable stayed below {min_gib} GiB")


def run_sim(
    spec: dict,
    *,
    gravity_proxy: bool = False,
    early_stop: bool = False,
    record_history: bool = False,
    use_model_cache: bool = True,
) -> tuple[dict, float, dict | None, dict]:
    kind = spec["kind"]
    th = float(spec["theta_deg"])
    dur_s = float(spec.get("dur_s", 12.0))
    n_ticks = int(round(dur_s / 0.02))
    max_sub = n_ticks * 24 + 48
    seed = int(spec.get("seed", 3400))

    t0 = time.perf_counter()
    if kind == "wheel_only":
        p = ClimbPlant(
            th, "wheel_only", spec.get("orientation", "belly"),
            alpha_init_deg=(90.0, 90.0), seed=seed, max_substeps=max_sub,
            gravity_proxy=gravity_proxy, early_stop=early_stop,
            record_history=record_history, use_model_cache=use_model_cache,
        )
        c = WheelOnlyController(rate=float(spec.get("rate", 5.5)), alpha_deg=90.0)
    elif kind == "pos_prop":
        af, ar, tfn = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"]), float(spec["target_fn_N"])
        cf, cr = math.cos(math.radians(af)), math.cos(math.radians(ar))
        w0 = [min(1300.0, math.sqrt(max(0.0, tfn * 0.25) / max(0.15, cf) / KF))] * 2 + [
            min(1300.0, math.sqrt(max(0.0, tfn * 0.25) / max(0.15, cr) / KF))
        ] * 2
        p = ClimbPlant(
            th, "pos_prop", "belly", alpha_init_deg=(af, ar), init_prop_rad_s=w0,
            seed=seed, max_substeps=max_sub, gravity_proxy=gravity_proxy,
            early_stop=early_stop, record_history=record_history, use_model_cache=use_model_cache,
        )
        c = PosPropController(
            alpha_f_deg=af, alpha_r_deg=ar, target_fn_N=tfn,
            bias_fn_f_N=float(spec.get("bias_fn_f_N", 0.0)),
            rate=float(spec.get("rate", 4.0)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 0.0)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.0)),
            ki_pitch_load=float(spec.get("ki_pitch_load", 0.0)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.0)),
            ki_roll_load=float(spec.get("ki_roll_load", 0.0)),
            kp_guard=float(spec.get("kp_guard", 0.0)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 1.0)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.85)),
            max_per_rotor_N=float(spec.get("max_per_rotor_N", 48.0)),
        )
    elif kind == "rev_prop":
        af, ar = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"])
        ff, fr, eta = float(spec["f_f_N"]), float(spec["f_r_N"]), float(spec["eta_rev"])
        w_lim = 1260.0
        wf = max(-w_lim, -math.sqrt(abs(ff) / (KF * eta)))
        wr = max(-w_lim, -math.sqrt(abs(fr) / (KF * eta)))
        p = ClimbPlant(
            th, "rev_prop", "belly", eta_rev=eta, alpha_init_deg=(af, ar),
            init_prop_rad_s=[wf, wf, wr, wr], seed=seed, max_substeps=max_sub,
            gravity_proxy=gravity_proxy, early_stop=early_stop,
            record_history=record_history, use_model_cache=use_model_cache,
        )
        c = RevPropController(
            alpha_f_deg=af, alpha_r_deg=ar, f_f_N=ff, f_r_N=fr, eta_rev=eta,
            rate=float(spec.get("rate", 5.8)),
            min_wheel_guard_N=float(spec.get("min_wheel_guard_N", 1.5)),
            kp_pitch_load=float(spec.get("kp_pitch_load", 0.10)),
            kp_roll_load=float(spec.get("kp_roll_load", 0.06)),
            head_cap_deg=float(spec.get("head_cap_deg", 4.85)),
            kp_head_tilt=float(spec.get("kp_head_tilt", 4.0)),
        )
    elif kind == "back_prop":
        af, ar, fp = float(spec["alpha_f_deg"]), float(spec["alpha_r_deg"]), float(spec["per_prop_N"])
        w0 = math.sqrt(fp / KF)
        p = ClimbPlant(
            th, "pos_prop", "back", alpha_init_deg=(af, ar), init_prop_rad_s=w0,
            seed=seed, max_substeps=max_sub, gravity_proxy=gravity_proxy,
            early_stop=early_stop, record_history=record_history, use_model_cache=use_model_cache,
        )
        c = BackPropController(alpha_f_deg=af, alpha_r_deg=ar, per_prop_N=fp, rate=float(spec.get("rate", 5.5)))
    else:
        raise ValueError(kind)

    for _ in range(n_ticks):
        p.step_direct(c.command(p))
        if p.aborted:
            break
    elapsed = time.perf_counter() - t0
    meta = p.meta()
    if record_history:
        traj = p.trajectory()
        ev = evaluate_climb(traj, meta, win_start_s=2.0, win_end_s=12.0)
        ev["early_stopped"] = p.aborted
        ev["early_stop_t_s"] = p.online.early_stop_t
    else:
        traj = None
        ev = p.online_result()
    return ev, elapsed, traj, meta


def benchmark_before_vs_after() -> dict:
    """Measure identical 4-case suite under old slow path vs new fast path + proxy equivalence."""
    wait_for_mem()
    bench_specs = [
        ("wheel_pass_6p25", dict(kind="wheel_only", theta_deg=6.25, rate=5.5)),
        ("wheel_fail_7p00", dict(kind="wheel_only", theta_deg=7.00, rate=5.5)),
        ("pos_pass_8p50", dict(kind="pos_prop", theta_deg=8.50, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=30.0)),
        ("pos_fail_9p50", dict(kind="pos_prop", theta_deg=9.50, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=33.0)),
    ]

    # BEFORE (no cache, real inclined wall, record_history=True, early_stop=False)
    h0 = read_sys_health()
    clear_model_cache()
    t_b0 = time.perf_counter()
    before_rows = []
    for name, sp in bench_specs:
        ev, dt, _, _ = run_sim(sp, gravity_proxy=False, early_stop=False, record_history=True, use_model_cache=False)
        before_rows.append(dict(name=name, elapsed_s=round(dt, 3), strict_pass=ev["strict_pass"], ds_base_m=round(ev["ds_base_m"], 4), min_wheel_N=round(ev["min_wheel_N"], 4)))
    before_total = time.perf_counter() - t_b0
    h1 = read_sys_health()

    # AFTER (cached model + cached Newton pose + gravity proxy + online scalar stats + early stop)
    clear_model_cache()
    t_a0 = time.perf_counter()
    after_rows = []
    n_es = 0
    for name, sp in bench_specs:
        ev, dt, _, _ = run_sim(sp, gravity_proxy=True, early_stop=True, record_history=False, use_model_cache=True)
        if ev.get("early_stopped"):
            n_es += 1
        after_rows.append(dict(
            name=name, elapsed_s=round(dt, 3), strict_pass=ev["strict_pass"],
            early_stopped=ev.get("early_stopped", False),
            early_stop_t_s=round(ev["early_stop_t_s"], 3) if ev.get("early_stop_t_s") is not None else None,
            ds_base_m=round(ev.get("ds_base_m", 0.0), 4),
            min_wheel_N=round(ev.get("min_wheel_N", 0.0), 4),
        ))
    after_total = time.perf_counter() - t_a0
    h2 = read_sys_health()

    # Equivalence proof: run the two passing cases with gravity_proxy=True (no early stop) vs real wall
    eq_rows = []
    for name, sp in [
        ("eq_wheel_6p25", dict(kind="wheel_only", theta_deg=6.25, rate=5.5)),
        ("eq_pos_8p50", dict(kind="pos_prop", theta_deg=8.50, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=30.0)),
        ("eq_rev_e70_9p00", dict(kind="rev_prop", theta_deg=9.00, eta_rev=0.70, alpha_f_deg=65.5, alpha_r_deg=55.0, f_f_N=-35.0, f_r_N=-35.0)),
    ]:
        ev_r, _, _, _ = run_sim(sp, gravity_proxy=False, early_stop=False, record_history=False, use_model_cache=True)
        ev_p, _, _, _ = run_sim(sp, gravity_proxy=True, early_stop=False, record_history=False, use_model_cache=True)
        eq_rows.append(dict(
            name=name,
            pass_match=(ev_r["strict_pass"] == ev_p["strict_pass"]),
            ds_real_m=round(ev_r["ds_base_m"], 6),
            ds_proxy_m=round(ev_p["ds_base_m"], 6),
            ds_abs_diff_m=round(abs(ev_r["ds_base_m"] - ev_p["ds_base_m"]), 6),
            minL_abs_diff_N=round(abs(ev_r["min_wheel_N"] - ev_p["min_wheel_N"]), 6),
        ))

    bench = dict(
        env_blas_threads=1,
        before_mode="no_cache + real_inclined_wall + record_history=True + early_stop=False",
        after_mode="cached_model + cached_newton_pose + gravity_proxy + zero_alloc_online_stats + early_stop=True",
        before_total_s=round(before_total, 3),
        after_total_s=round(after_total, 3),
        speedup_total=round(before_total / max(1e-6, after_total), 2),
        early_stop_ratio=round(n_es / len(bench_specs), 2),
        before_mean_s_per_run=round(before_total / len(bench_specs), 3),
        after_mean_s_per_run=round(after_total / len(bench_specs), 3),
        before_runs=before_rows,
        after_runs=after_rows,
        proxy_vs_real_equivalence=eq_rows,
        health_start=h0,
        health_after_before=h1,
        health_after_after=h2,
    )
    print(f"[bench] BEFORE={before_total:.2f}s AFTER={after_total:.2f}s speedup={bench['speedup_total']}x early_stop={n_es}/{len(bench_specs)} mem={h2['mem_avail_gib']}GiB load={h2['load_1m']}", flush=True)
    for e in eq_rows:
        print(f"  [eq] {e['name']:18s} match={e['pass_match']} |dds|={e['ds_abs_diff_m']:.6f}m |dminL|={e['minL_abs_diff_N']:.6f}N", flush=True)
    return bench


def _eval_bisect_bracket(name: str, make_spec, lo: float, hi: float, tol: float = 0.1) -> tuple[float, float, list[dict]]:
    """Fast monotonic bisection using gravity proxy + early stop."""
    history = []
    # Verify lo passes
    sp_lo = make_spec(lo)
    ev_lo, dt_lo, _, _ = run_sim(sp_lo, gravity_proxy=True, early_stop=True, record_history=False)
    history.append(dict(theta=lo, pass_=ev_lo["strict_pass"], ds=round(ev_lo.get("ds_base_m", 0.0), 3), minL=round(ev_lo.get("min_wheel_N", 0.0), 2), dt_s=round(dt_lo, 2), es=ev_lo.get("early_stopped", False), reason=ev_lo["fail_reason"]))
    if not ev_lo["strict_pass"]:
        print(f"  [bisect:{name}] WARNING lo={lo} failed: {ev_lo['fail_reason']}", flush=True)

    sp_hi = make_spec(hi)
    ev_hi, dt_hi, _, _ = run_sim(sp_hi, gravity_proxy=True, early_stop=True, record_history=False)
    history.append(dict(theta=hi, pass_=ev_hi["strict_pass"], ds=round(ev_hi.get("ds_base_m", 0.0), 3), minL=round(ev_hi.get("min_wheel_N", 0.0), 2), dt_s=round(dt_hi, 2), es=ev_hi.get("early_stopped", False), reason=ev_hi["fail_reason"]))

    while (hi - lo) > tol + 1e-6:
        mid = round(0.5 * (lo + hi), 2)
        if mid == lo or mid == hi:
            break
        ev, dt, _, _ = run_sim(make_spec(mid), gravity_proxy=True, early_stop=True, record_history=False)
        history.append(dict(theta=mid, pass_=ev["strict_pass"], ds=round(ev.get("ds_base_m", 0.0), 3), minL=round(ev.get("min_wheel_N", 0.0), 2), dt_s=round(dt, 2), es=ev.get("early_stopped", False), reason=ev["fail_reason"]))
        if ev["strict_pass"]:
            lo = mid
        else:
            hi = mid
    print(f"  [bisect:{name}] locked PASS={lo:.2f} deg / FAIL={hi:.2f} deg in {len(history)} evals ({sum(r['dt_s'] for r in history):.1f}s)", flush=True)
    return lo, hi, history


def _alpha_pair_for_gamma(ar_deg: float, gamma_deg: float = 4.75, mode: str = "pos") -> tuple[float, float]:
    """Quick analytical approximation from R9 geometry: delta ~ 0.48*(ar-af) for belly 45..75 deg."""
    # From exact MuJoCo table: (46,56)->4.92, (50,60.5)->4.83, (55,66.5)->4.78, (60,73.5)->4.90, (65,81)->4.85
    # Local span grows with cos^-1-like slope:
    if mode == "pos":
        af = ar_deg
        span = 10.0 + 0.25 * max(0.0, af - 46.0)
        ar = min(89.0, af + span * (gamma_deg / 4.85))
        return round(af, 2), round(ar, 2)
    else:
        ar = ar_deg
        span = 10.0 + 0.25 * max(0.0, ar - 46.0)
        af = min(89.0, ar + span * (gamma_deg / 4.85))
        return round(af, 2), round(ar, 2)


def run_0p1_refine_and_confirm() -> dict:
    """Run analytical 2D Powell check + 0.1-deg monotonic bisection + real-wall deterministic confirm."""
    # 1. Check theory_design.md sec 2.3 recommended pos_prop points in real MuJoCo (fast proxy)
    theory_checks = []
    for label, th, af, ar, tfn, bf in [
        ("theory_n5_55p7_68", 9.0, 55.7, 68.0, 40.8, -1.5),
        ("theory_n3_52p1_63p5", 10.0, 52.1, 63.5, 48.6, -2.0),
        ("pos_60_73p5_Fn30", 8.5, 60.0, 73.5, 30.0, 0.0),
        ("pos_60_73p5_Fn31", 8.6, 60.0, 73.5, 31.0, 0.0),
        ("pos_58_70p5_Fn30", 8.5, 58.0, 70.5, 30.0, 0.0),
    ]:
        sp = dict(kind="pos_prop", theta_deg=th, alpha_f_deg=af, alpha_r_deg=ar, target_fn_N=tfn, bias_fn_f_N=bf)
        ev, dt, _, _ = run_sim(sp, gravity_proxy=True, early_stop=True, record_history=False)
        theory_checks.append(dict(label=label, spec=sp, strict_pass=ev["strict_pass"], ds=round(ev.get("ds_base_m", 0.0), 3), minL=round(ev.get("min_wheel_N", 0.0), 2), dt_s=round(dt, 2), reason=ev["fail_reason"]))
        print(f"  [theory] {label:22s} pass={str(ev['strict_pass']):5s} ds={ev.get('ds_base_m',0):+.3f} minL={ev.get('min_wheel_N',0):.2f} {ev['fail_reason']}", flush=True)

    # 2. Fast 2D bounded Powell check for pos_prop around (af=60, Fn=30) at theta=8.6 deg
    def pos_obj(x):
        af, fn = float(x[0]), float(x[1])
        af = max(54.0, min(62.0, af))
        fn = max(27.0, min(32.0, fn))
        af_p, ar_p = _alpha_pair_for_gamma(af, 4.82, "pos")
        sp = dict(kind="pos_prop", theta_deg=8.6, alpha_f_deg=af_p, alpha_r_deg=ar_p, target_fn_N=fn)
        ev, _, _, _ = run_sim(sp, gravity_proxy=True, early_stop=True, record_history=False)
        if ev["strict_pass"]:
            return -(10.0 + ev["ds_base_m"])
        if ev.get("early_stopped"):
            return 5.0 - ev.get("ds_base_m", -1.0)
        return 1.0 - ev.get("ds_base_m", -1.0)

    opt_pos = minimize(pos_obj, x0=[60.0, 30.0], method="Powell", options=dict(maxfev=10, xtol=0.5, ftol=0.05))
    best_af = float(np.clip(opt_pos.x[0], 54.0, 62.0))
    best_fn = float(np.clip(opt_pos.x[1], 27.0, 32.0))
    b_af, b_ar = _alpha_pair_for_gamma(best_af, 4.82, "pos")
    print(f"  [powell:pos] best=(af={b_af}, ar={b_ar}, Fn={best_fn:.1f}) fval={opt_pos.fun:.3f} nfev={opt_pos.nfev}", flush=True)

    # 3. 0.1-deg monotonic bisection across all 4 modes (zero-recompile gravity proxy + early stop)
    bisections = {}
    w_lo, w_hi, w_hist = _eval_bisect_bracket("wheel_only", lambda th: dict(kind="wheel_only", theta_deg=th, rate=5.5), 6.2, 6.6, tol=0.1)
    bisections["wheel_only"] = dict(pass_deg=w_lo, fail_deg=w_hi, evals=len(w_hist), history=w_hist)

    p_lo, p_hi, p_hist = _eval_bisect_bracket(
        "pos_prop",
        lambda th: dict(kind="pos_prop", theta_deg=th, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=30.0, rate=4.0, head_cap_deg=4.85),
        8.4, 8.8, tol=0.1,
    )
    bisections["pos_prop"] = dict(pass_deg=p_lo, fail_deg=p_hi, evals=len(p_hist), history=p_hist)

    r70_lo, r70_hi, r70_hist = _eval_bisect_bracket(
        "rev_prop_e70",
        lambda th: dict(kind="rev_prop", theta_deg=th, eta_rev=0.70, alpha_f_deg=65.5, alpha_r_deg=55.0, f_f_N=-35.0, f_r_N=-35.0, rate=5.8, head_cap_deg=4.85),
        8.9, 9.3, tol=0.1,
    )
    bisections["rev_prop_e70"] = dict(pass_deg=r70_lo, fail_deg=r70_hi, evals=len(r70_hist), history=r70_hist)

    r100_lo, r100_hi, r100_hist = _eval_bisect_bracket(
        "rev_prop_e100",
        lambda th: dict(kind="rev_prop", theta_deg=th, eta_rev=1.00, alpha_f_deg=61.5, alpha_r_deg=52.0, f_f_N=-45.0, f_r_N=-45.0, rate=5.8, head_cap_deg=4.92),
        9.9, 10.3, tol=0.1,
    )
    bisections["rev_prop_e100"] = dict(pass_deg=r100_lo, fail_deg=r100_hi, evals=len(r100_hist), history=r100_hist)

    # 4. Real-wall deterministic single-process confirm of locked 0.1-deg pass angles
    confirms = {}
    for label, sp in [
        ("wheel_only_0p1_pass", dict(kind="wheel_only", theta_deg=w_lo, rate=5.5)),
        ("pos_prop_0p1_pass", dict(kind="pos_prop", theta_deg=p_lo, alpha_f_deg=60.0, alpha_r_deg=73.5, target_fn_N=30.0, rate=4.0, head_cap_deg=4.85)),
        ("rev_prop_e70_0p1_pass", dict(kind="rev_prop", theta_deg=r70_lo, eta_rev=0.70, alpha_f_deg=65.5, alpha_r_deg=55.0, f_f_N=-35.0, f_r_N=-35.0, rate=5.8, head_cap_deg=4.85)),
        ("rev_prop_e100_0p1_pass", dict(kind="rev_prop", theta_deg=r100_lo, eta_rev=1.00, alpha_f_deg=61.5, alpha_r_deg=52.0, f_f_N=-45.0, f_r_N=-45.0, rate=5.8, head_cap_deg=4.92)),
    ]:
        ev, dt, _, _ = run_sim(sp, gravity_proxy=False, early_stop=False, record_history=False, use_model_cache=True)
        confirms[label] = dict(spec=sp, strict_pass=ev["strict_pass"], ds_base_m=round(ev["ds_base_m"], 4), min_wheel_N=round(ev["min_wheel_N"], 3), peak_head_deg=round(ev["peak_head_err_deg"], 3), peak_roll_deg=round(ev["peak_roll_err_deg"], 3), peak_motor_A=round(ev["peak_motor_A"], 2), min_flight_V=round(ev["min_flight_V"], 3), elapsed_s=round(dt, 2), reason=ev["fail_reason"])
        print(f"  [confirm-real] {label:24s} th={sp['theta_deg']:.2f} pass={ev['strict_pass']} ds={ev['ds_base_m']:+.3f} minL={ev['min_wheel_N']:.2f} h={ev['peak_head_err_deg']:.2f} r={ev['peak_roll_err_deg']:.2f} ({dt:.2f}s)", flush=True)

    return dict(
        theory_checks=theory_checks,
        powell_pos_opt=dict(best_af=b_af, best_ar=b_ar, best_fn=round(best_fn, 2), fval=round(float(opt_pos.fun), 4), nfev=int(opt_pos.nfev)),
        bisections_0p1deg=bisections,
        real_wall_confirms=confirms,
    )


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    bench = benchmark_before_vs_after()
    refine = run_0p1_refine_and_confirm()
    total_s = time.perf_counter() - t0
    health_end = read_sys_health()
    report = dict(
        benchmark=bench,
        refinement_0p1deg=refine,
        total_elapsed_s=round(total_s, 2),
        health_end=health_end,
    )
    out_path = OUT / "perf_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] saved {out_path} ({out_path.stat().st_size/1024:.1f} KiB) elapsed={total_s:.1f}s mem={health_end['mem_avail_gib']}GiB load={health_end['load_1m']}", flush=True)


if __name__ == "__main__":
    main()
