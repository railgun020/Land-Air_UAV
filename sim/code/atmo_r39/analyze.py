"""R39 data analysis & publication-grade plotting (reads ONLY measured R39 outputs).

Inputs (read-only):
  deliverables/r39/physics/r39_raw_results.json   (56 native MuJoCo 1200 Hz runs)
  deliverables/r39/physics/r39_hdof_results.json  (6 high-DoF / proxy / quad runs)
  deliverables/r39/physics/traces/*.csv.gz        (50 Hz recorded traces, optional segment audit)

Outputs (all inside deliverables/r39/physics/):
  r39_summary.json, r39_summary.csv, break_even_analysis.json,
  fig1_energy_comparison.png, fig2_wh_per_m_and_time.png,
  fig3_breakeven_deadweight.png, fig4_adverse_wind_and_soc.png,
  fig5_hdof_ablation_and_mass.png
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path("/home/zy/data/zy-data/学校/课设")
OUT = ROOT / "deliverables/r39/physics"
TRACES = OUT / "traces"

# Use pure-English labels and DejaVu Sans so no CJK tofu boxes can ever appear.
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
        "savefig.facecolor": "white",
    }
)

C_AMPHIB = "#1b8a5a"      # green
C_QUAD_LW = "#e68619"     # orange
C_QUAD_HW = "#3d6fb4"     # blue
C_PROXY = "#c94c4c"       # red
C_LANDED = "#8e6cc8"      # purple
C_GRAY = "#5b6470"

MAIN_SCENARIOS = [
    ("long_range_hybrid", "Long-range\nhybrid (18 m)"),
    ("long_range_30m", "Long-range\nhybrid (30 m)"),
    ("perch_and_wait", "Perch &\nwait (10 s)"),
    ("low_ceiling_narrow", "Low ceiling\nnarrow (0.76 m)"),
    ("low_ceiling_wide", "Low ceiling\nwide (2.4 m)"),
    ("adverse_crosswind_mild", "Crosswind\nmild (8 N)"),
    ("adverse_crosswind_strong", "Crosswind\nstrong (18 N)"),
    ("rough_high_gap_quad_wins", "Rough high gap\n(quad boundary)"),
]

# Exact nominal goal distances and obstacle fly-zone lengths from atmo_r39/models.py SceneSpec.
SCENE_GEOMETRY = {
    "calib_roll": (0.8, 10.8, ()),
    "calib_fly": (0.8, 12.8, ()),
    "calib_hover": (0.8, 0.8, ()),
    "long_range_hybrid": (0.8, 18.8, ((5.8, 10.6),)),
    "long_range_30m": (0.8, 30.8, ((12.0, 16.8),)),
    "perch_and_wait": (0.8, 9.8, ((0.5, 3.8), (6.0, 9.8))),
    "low_ceiling_narrow": (0.8, 11.8, ()),
    "low_ceiling_wide": (0.8, 11.8, ()),
    "adverse_crosswind_mild": (0.8, 12.8, ()),
    "adverse_crosswind_strong": (0.8, 12.8, ()),
    "low_soc_survival": (0.8, 13.8, ((5.6, 9.0),)),
    "rough_high_gap_quad_wins": (0.8, 12.8, ((0.8, 12.8),)),
}

# Verified exact MuJoCo body_mass sums from build_r39_model('calib_roll', 'amphib')
# (22 bodies, total = 6.2808 kg exactly). Keys match requested labels.
R9_MASS_BREAKDOWN_KG = {
    "base": 1.6500,
    "4x swing": 2.1000,
    "4x wheel": 1.5600,
    "4x tilt": 0.7600,
    "4x prop": 0.1108,
    "4x drive": 0.1000,
}
assert abs(sum(R9_MASS_BREAKDOWN_KG.values()) - 6.2808) < 1e-9


def load_json(name: str):
    with open(OUT / name, "r", encoding="utf-8") as f:
        return json.load(f)


def trace_segments(tag: str) -> list[dict]:
    """Contiguous mode segments from recorded trace (50 Hz sampling, cumulative Wh)."""
    p = TRACES / f"{tag}.csv.gz"
    if not p.exists():
        return []
    with gzip.open(p, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    segs = []
    cur = None
    prev = None
    for r in rows:
        m = r.get("mode", "MODE")
        t = float(r["t_s"])
        x = float(r["x"])
        e = float(r.get("flight_Wh", 0.0) or 0.0) + float(r.get("ground_Wh", 0.0) or 0.0)
        if cur is None or m != cur["mode"]:
            if cur is not None:
                segs.append(cur)
            cur = {
                "mode": m,
                "t0": prev["t"] if prev else 0.0,
                "x0": prev["x"] if prev else x,
                "e0": prev["e"] if prev else 0.0,
                "t1": t,
                "x1": x,
                "e1": e,
            }
        else:
            cur["t1"] = t
            cur["x1"] = x
            cur["e1"] = e
        prev = {"t": t, "x": x, "e": e}
    if cur is not None:
        segs.append(cur)
    for s in segs:
        s["dt_s"] = max(1e-9, s["t1"] - s["t0"])
        s["dx_m"] = s["x1"] - s["x0"]
        s["dE_Wh"] = s["e1"] - s["e0"]
        s["P_avg_W"] = s["dE_Wh"] * 3600.0 / s["dt_s"]
    return segs


def outcome_of(r: dict, is_hdof: bool = False) -> tuple[str, str]:
    """Classify PASS / FAIL / BLOCKED / COLLAPSE / FLIP with factual reason string."""
    tilt = r.get("max_tilt_deg")
    tilt_txt = f"{tilt:.1f}°" if isinstance(tilt, (int, float)) else "n/a"
    final_x = r.get("final_x_m")
    x_txt = f"x={final_x:.2f} m" if isinstance(final_x, (int, float)) else ""

    if r.get("exception"):
        return "ERROR", f"ERROR ({r['exception']})"
    if r.get("success") and r.get("goal_reached", True):
        extra = []
        if r.get("n_transitions"):
            extra.append(f"{r['n_transitions']} switches")
        if r.get("vehicle_mode") == "quad_lw_landed" or r.get("variant") == "quad_lw_landed":
            extra.append("landed-wait")
        suffix = f" ({', '.join(extra)})" if extra else ""
        return "PASS", f"PASS{suffix}; {x_txt}, {r.get('total_Wh', 0):.4f} Wh, {r.get('sim_time_s', 0):.2f} s"

    if r.get("flipped") or (isinstance(tilt, (int, float)) and tilt > 60.0 and r.get("sim_time_s", 99) < 10.0):
        return "FLIP", f"FLIP (max tilt {tilt_txt}); stopped t={r.get('sim_time_s', 0):.2f} s, {x_txt}"
    if r.get("bus_collapse"):
        t_col = r.get("bus_collapse_t")
        t_col_txt = f"{t_col:.3f} s" if isinstance(t_col, (int, float)) else f"{r.get('sim_time_s', 0):.2f} s"
        min_v = min(
            v for v in (r.get("min_flight_V"), r.get("min_ground_V")) if isinstance(v, (int, float))
        )
        return (
            "BUS_COLLAPSE",
            f"BUS COLLAPSE @ {t_col_txt} (min V={min_v:.2f} V, peak I={r.get('peak_flight_A', 0):.0f} A); "
            f"halted at {x_txt} (dist={r.get('dist_m', 0):.2f} m)",
        )
    if (r.get("wall_hit_steps") or 0) > 100 or (r.get("ceiling_hit_steps") or 0) > 100:
        parts = []
        if r.get("wall_hit_steps"):
            parts.append(f"wall hits {r['wall_hit_steps']}")
        if r.get("ceiling_hit_steps"):
            parts.append(f"ceiling hits {r['ceiling_hit_steps']}")
        hit = r.get("first_fatal_hit") or r.get("first_nonwheel") or "geometry contact"
        return (
            "BLOCKED",
            f"BLOCKED / {'; '.join(parts)} (first contact: {hit}); stuck at {x_txt}, "
            f"ran full {r.get('sim_time_s', 0):.1f} s timeout",
        )
    if (r.get("wall_hit_steps") or 0) > 0 and not r.get("goal_reached"):
        return (
            "BLOCKED",
            f"TIMEOUT / corridor wall contact ({r['wall_hit_steps']} steps); reached {x_txt} vs goal in {r.get('sim_time_s', 0):.0f} s",
        )
    return (
        "TIMEOUT",
        f"TIMEOUT (goal not reached after {r.get('sim_time_s', 0):.1f} s, {x_txt}, tilt max {tilt_txt})",
    )


def mean_forward_speed(r: dict, is_hdof: bool = False) -> float | None:
    if not is_hdof and isinstance(r.get("dist_m"), (int, float)):
        return r["dist_m"] / max(1e-9, r["sim_time_s"])
    # For HDOF use measured start/end x from trace if available.
    segs = trace_segments(r["tag"])
    if segs:
        x0 = segs[0]["x0"]
        x1 = segs[-1]["x1"]
        return (x1 - x0) / max(1e-9, r["sim_time_s"])
    return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_list = load_json("r39_raw_results.json")["results"]
    hdof_list = load_json("r39_hdof_results.json")["results"]
    assert len(raw_list) == 56, f"Expected 56 raw runs, got {len(raw_list)}"
    assert len(hdof_list) == 6, f"Expected 6 hdof runs, got {len(hdof_list)}"

    raw_by_tag = {r["tag"]: r for r in raw_list}
    all_records = []
    raw_enriched = []
    for r in raw_list:
        cat, summ = outcome_of(r, False)
        rr = dict(r)
        rr.update(
            source_dataset="r39_raw_results",
            scenario_key=r["tag"].split("__")[0],
            platform=r["vehicle_mode"],
            outcome_category=cat,
            status_summary=summ,
            avg_forward_speed_mps=round(mean_forward_speed(r, False), 5),
        )
        raw_enriched.append(rr)
        all_records.append(rr)
    for r in hdof_list:
        cat, summ = outcome_of(r, True)
        rr = dict(r)
        rr.update(
            source_dataset="r39_hdof_results",
            scenario_key=r["tag"].split("__")[0],
            platform=r["variant"],
            vehicle_mode=r["variant"],
            outcome_category=cat,
            status_summary=summ,
            avg_forward_speed_mps=(None if mean_forward_speed(r, True) is None else round(mean_forward_speed(r, True), 5)),
        )
        all_records.append(rr)

    # Scenario groups (by tag prefix so low_soc_s30..s65 are separate scenarios).
    scenario_order = []
    groups_tmp: dict[str, list[dict]] = {}
    for rr in all_records:
        sk = rr["scenario_key"]
        if sk not in groups_tmp:
            scenario_order.append(sk)
            groups_tmp[sk] = []
        groups_tmp[sk].append(rr)

    scenario_groups = {}
    ratios_by_scenario = {}
    for sk in scenario_order:
        members = groups_tmp[sk]
        by_var = {m["tag"].split("__", 1)[1]: m for m in members}
        am = by_var.get("amphib")
        qhw = by_var.get("quad_same_hw")
        qlw = by_var.get("quad_lightweight")

        def safe_ratio(a, b):
            if a is None or b is None or not b:
                return None
            return round(a / b, 5)

        r_same = safe_ratio(am["total_Wh"], qhw["total_Wh"]) if am and qhw else None
        r_lw = safe_ratio(am["total_Wh"], qlw["total_Wh"]) if am and qlw else None
        sp_ratio = (
            safe_ratio(am["avg_forward_speed_mps"], qlw["avg_forward_speed_mps"])
            if am and qlw and am.get("avg_forward_speed_mps") and qlw.get("avg_forward_speed_mps")
            else None
        )
        t_ratio = safe_ratio(am["sim_time_s"], qlw["sim_time_s"]) if am and qlw else None
        ratios_by_scenario[sk] = {
            "amphib_vs_quad_same_hw_energy_ratio": r_same,
            "amphib_vs_quad_lw_energy_ratio": r_lw,
            "speed_ratio_vs_quad_lw": sp_ratio,
            "mission_time_ratio_amphib_over_quad_lw": t_ratio,
        }
        outcomes = {m["platform"] + (f"({m['tag'].split('__')[1]})" if m["tag"].split("__")[1] not in m["platform"] and m["platform"] not in m["tag"] else ""): m["status_summary"] for m in members}
        # Cleaner key: exact tag suffix
        outcomes = {m["tag"].split("__", 1)[1]: m["status_summary"] for m in members}
        scenario_groups[sk] = {
            "scene_ids": sorted({m.get("scene_id") for m in members}),
            "n_runs": len(members),
            "platforms": {m["tag"].split("__", 1)[1]: m["platform"] for m in members},
            "metrics": {
                m["tag"].split("__", 1)[1]: {
                    "total_Wh": m.get("total_Wh"),
                    "wh_per_m": m.get("wh_per_m"),
                    "sim_time_s": m.get("sim_time_s"),
                    "goal_time_s": m.get("goal_time_s"),
                    "dist_m": m.get("dist_m"),
                    "final_x_m": m.get("final_x_m"),
                    "avg_forward_speed_mps": m.get("avg_forward_speed_mps"),
                    "success": m.get("success"),
                    "outcome_category": m.get("outcome_category"),
                }
                for m in members
            },
            "amphib_vs_quad_same_hw_energy_ratio": r_same,
            "amphib_vs_quad_lw_energy_ratio": r_lw,
            "speed_ratio_vs_quad_lw": sp_ratio,
            "mission_time_ratio_amphib_over_quad_lw": t_ratio,
            "outcome_summary_by_variant": outcomes,
        }

    # Write full summary JSON (preserve every field of all 62 measured records).
    summary_json = {
        "metadata": {
            "physics_hz": 1200,
            "n_raw_records": len(raw_list),
            "n_hdof_records": len(hdof_list),
            "n_total_records": len(all_records),
            "energy_ratio_definition": "total_Wh(amphib) / total_Wh(exact variant quad_lightweight = -32% 4.2708 kg baseline, NOT quad_lw_*pct sweep runs), computed from measured JSON totals regardless of success (check outcome_summary when reference fails!)",
            "speed_ratio_vs_quad_lw_definition": "(amphib forward distance / sim_time_s) / (quad_lightweight forward distance / sim_time_s); for HDOF forward distance = final_x - start_x from trace",
            "grouping_note": "scenario_key = tag before '__', separating low_soc_s30/s40/s50/s65 from low_soc_survival (SOC=0.22)",
        },
        "records": all_records,
        "scenario_groups": scenario_groups,
    }
    with open(OUT / "r39_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    # Write summary CSV (62 rows, all key scalar fields + scenario ratios + status summary).
    csv_cols = [
        "source_dataset", "scenario_key", "tag", "scene_id", "platform", "vehicle_mode", "variant",
        "deadweight_frac", "mass_kg", "seed", "physics_hz", "success", "goal_reached", "outcome_category",
        "goal_time_s", "sim_time_s", "avg_forward_speed_mps", "final_x_m", "dist_m", "path_len_m",
        "flight_Wh", "ground_Wh", "total_Wh", "servo_Wh", "wheel_Wh", "hotel_Wh", "wh_per_m", "avg_total_W",
        "max_tilt_deg", "max_abs_y_m", "min_flight_V", "min_ground_V", "peak_flight_A", "peak_esc_A",
        "bus_collapse", "bus_collapse_t", "flipped", "n_transitions", "wall_hit_steps", "ceiling_hit_steps",
        "obstacle_hit_steps", "nonwheel_contact_steps", "first_fatal_hit", "first_nonwheel",
        "amphib_vs_quad_same_hw_energy_ratio", "amphib_vs_quad_lw_energy_ratio", "speed_ratio_vs_quad_lw",
        "status_summary",
    ]
    with open(OUT / "r39_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for rr in all_records:
            row = dict(rr)
            row.update(ratios_by_scenario[rr["scenario_key"]])
            row["variant"] = rr.get("variant") or rr["tag"].split("__", 1)[1]
            eb = rr.get("energy_breakdown") or {}
            for k_src, k_dst in [("servo_Wh", "servo_Wh"), ("wheel_Wh", "wheel_Wh"), ("hotel_Wh", "hotel_Wh")]:
                if row.get(k_dst) is None and k_src in eb:
                    row[k_dst] = eb[k_src]
            w.writerow(row)

    # ---------------- Break-even analysis ----------------
    def e_tot_per_m(tag: str) -> float:
        r = raw_by_tag[tag]
        return r["total_Wh"] / r["dist_m"]

    cal_roll = raw_by_tag["calib_roll__amphib"]
    cal_fly_am = raw_by_tag["calib_fly__amphib"]
    cal_fly_shw = raw_by_tag["calib_fly__quad_same_hw"]
    cal_fly_lw = raw_by_tag["calib_fly__quad_lightweight"]

    e_ground = e_tot_per_m("calib_roll__amphib")
    P_ground = cal_roll["avg_total_W"]
    v_ground = cal_roll["dist_m"] / cal_roll["sim_time_s"]
    e_fly_am = e_tot_per_m("calib_fly__amphib")
    e_fly_shw = e_tot_per_m("calib_fly__quad_same_hw")
    e_fly_lw = e_tot_per_m("calib_fly__quad_lightweight")
    e_fly_lw_10 = e_tot_per_m("calib_fly__quad_lw_10pct")
    e_fly_lw_15 = e_tot_per_m("calib_fly__quad_lw_15pct")
    e_fly_lw_20 = e_tot_per_m("calib_fly__quad_lw_20pct")
    e_fly_lw_25 = e_tot_per_m("calib_fly__quad_lw_25pct")
    e_fly_lw_26 = e_tot_per_m("calib_fly__quad_lw_26pct")

    P_hover_am = raw_by_tag["calib_hover__amphib"]["avg_total_W"]
    P_hover_shw = raw_by_tag["calib_hover__quad_same_hw"]["avg_total_W"]
    P_hover_lw = raw_by_tag["calib_hover__quad_lightweight"]["avg_total_W"]

    # Transition extra energy E_trans (one takeoff+landing cycle = 2 mode switches: TO_AIR + TO_GROUND).
    # Estimator 1 (summary JSON totals + nominal scene geometry):
    #   E_trans_i = E_total_i - [ e_ground * (D_nom_i - L_fly_zone_i) + e_fly_am * L_fly_zone_i ]
    # Estimator 2 (trace-measured cruise-FLY dx; ground = measured forward dist_m - fly_dx):
    #   E_trans2_i = E_total_i - [ e_ground * (dist_m_i - dx_FLY_i) + e_fly_am * dx_FLY_i ]
    et1_list, et2_list, trans_details = [], [], {}
    for sc_key in ("long_range_hybrid", "long_range_30m"):
        tag = f"{sc_key}__amphib"
        r = raw_by_tag[tag]
        x_start, x_goal, zones = SCENE_GEOMETRY[sc_key]
        D_nom = x_goal - x_start
        L_fly_zone = sum(b - a for a, b in zones)
        E_ideal_nom = e_ground * (D_nom - L_fly_zone) + e_fly_am * L_fly_zone
        et1 = r["total_Wh"] - E_ideal_nom
        segs = trace_segments(tag)
        dx_fly_trace = sum(s["dx_m"] for s in segs if s["mode"] == "FLY")
        E_ideal_trace = e_ground * (r["dist_m"] - dx_fly_trace) + e_fly_am * dx_fly_trace
        et2 = r["total_Wh"] - E_ideal_trace
        et1_list.append(et1)
        et2_list.append(et2)
        trans_details[sc_key] = {
            "measured_total_Wh": r["total_Wh"],
            "nominal_mission_distance_D_m": D_nom,
            "measured_forward_dist_m": r["dist_m"],
            "nominal_fly_zone_length_m": L_fly_zone,
            "trace_cruise_FLY_dx_m": round(dx_fly_trace, 4),
            "pure_segment_energy_model_Wh": round(E_ideal_nom, 5),
            "E_trans_est1_nominal_geometry_Wh": round(et1, 5),
            "E_trans_est2_trace_fly_dx_Wh": round(et2, 5),
        }

    E_trans = float(statistics.mean(et1_list))
    E_trans_err_halfspread = float(abs(et1_list[0] - et1_list[1]) / 2.0)
    E_trans_rel_spread = float(statistics.stdev(et1_list) / statistics.mean(et1_list))

    deadweight_tiers = [
        ("32%", 0.32, "quad_lightweight", e_fly_lw, cal_fly_lw["mass_kg"]),
        ("25%", 0.25, "quad_lw_25pct", e_fly_lw_25, raw_by_tag["calib_fly__quad_lw_25pct"]["mass_kg"]),
        ("20%", 0.20, "quad_lw_20pct", e_fly_lw_20, raw_by_tag["calib_fly__quad_lw_20pct"]["mass_kg"]),
        ("15%", 0.15, "quad_lw_15pct", e_fly_lw_15, raw_by_tag["calib_fly__quad_lw_15pct"]["mass_kg"]),
        ("26.4%", 0.264298, "quad_lw_26pct", e_fly_lw_26, raw_by_tag["calib_fly__quad_lw_26pct"]["mass_kg"]),
        ("10%", 0.10, "quad_lw_10pct", e_fly_lw_10, raw_by_tag["calib_fly__quad_lw_10pct"]["mass_kg"]),
    ]
    Ds = [15, 20, 25, 30, 50, 100]
    tiers_out = {}
    for label, frac_nom, vm, ef_q, mass_q in deadweight_tiers:
        r_be_asymp = (e_fly_am - ef_q) / (e_fly_am - e_ground)
        by_d = {}
        for D in Ds:
            d_g_be = ((e_fly_am - ef_q) * D + E_trans) / (e_fly_am - e_ground)
            by_d[str(D)] = {
                "D_m": D,
                "d_ground_be_m": round(d_g_be, 4),
                "r_be_D": round(d_g_be / D, 5),
                "r_be_D_pct": round(100.0 * d_g_be / D, 2),
            }
        tiers_out[label] = {
            "nominal_deadweight_frac": frac_nom,
            "actual_mass_kg": mass_q,
            "actual_deadweight_frac_vs_stock": round((6.2808 - mass_q) / 6.2808, 6),
            "quad_vehicle_mode_in_calib_fly": vm,
            "e_fly_quad_Wh_m": round(ef_q, 6),
            "r_be_asymp": round(r_be_asymp, 5),
            "r_be_asymp_pct": round(100.0 * r_be_asymp, 2),
            "r_be_with_E_trans_by_D": by_d,
        }

    # Cross-validation with measured 18 m and 30 m hybrid missions.
    cross_val = {}
    for sc_key, short in [("long_range_hybrid", "18m"), ("long_range_30m", "30m")]:
        ra = raw_by_tag[f"{sc_key}__amphib"]
        rq = raw_by_tag[f"{sc_key}__quad_lightweight"]
        segs = trace_segments(f"{sc_key}__amphib")
        dx_fly = sum(s["dx_m"] for s in segs if s["mode"] == "FLY")
        dx_roll_pure = sum(s["dx_m"] for s in segs if s["mode"] == "ROLL")
        d_fwd = ra["dist_m"]
        r_g_nonfly = (d_fwd - dx_fly) / d_fwd
        wh_m_am = ra["total_Wh"] / d_fwd
        wh_m_q = rq["total_Wh"] / rq["dist_m"]
        wh_m_model_D = r_g_nonfly * e_ground + (1.0 - r_g_nonfly) * e_fly_am + E_trans / d_fwd
        r_be_at_D = ((e_fly_am - e_fly_lw) * d_fwd + E_trans) / ((e_fly_am - e_ground) * d_fwd)
        cross_val[short] = {
            "scenario": sc_key,
            "measured_amphib_total_Wh": ra["total_Wh"],
            "measured_quad_lw_total_Wh": rq["total_Wh"],
            "amphib_over_quad_lw_ratio": round(ra["total_Wh"] / rq["total_Wh"], 5),
            "amphib_savings_pct_vs_quad_lw": round(100.0 * (1.0 - ra["total_Wh"] / rq["total_Wh"]), 2),
            "verdict_vs_quad_lw": (
                "BELOW break-even (amphib consumes MORE energy than quad_lw by "
                f"{100.0 * (ra['total_Wh'] / rq['total_Wh'] - 1.0):.2f}% — right at critical boundary)"
                if ra["total_Wh"] > rq["total_Wh"]
                else f"ABOVE break-even (amphib saves {100.0 * (1.0 - ra['total_Wh'] / rq['total_Wh']):.2f}% vs quad_lw)"
            ),
            "amphib_measured_wh_per_m": round(wh_m_am, 5),
            "quad_lw_measured_wh_per_m": round(wh_m_q, 5),
            "quad_lw_calib_fly_wh_per_m": round(e_fly_lw, 5),
            "trace_cruise_FLY_dx_m": round(dx_fly, 3),
            "trace_pure_ROLL_dx_m": round(dx_roll_pure, 3),
            "non_cruise_forward_share_r_g": round(r_g_nonfly, 4),
            "model_predicted_amphib_wh_per_m_at_measured_r_g": round(wh_m_model_D, 5),
            "model_residual_pct_vs_measured_amphib": round(100.0 * (wh_m_am / wh_m_model_D - 1.0), 2),
            "analytical_r_be_D_at_mission_dist_vs_calib_quad": round(r_be_at_D, 4),
        }
    # Fixed-obstacle (L_fly = 4.8 m) critical mission distance D* vs mission-calibrated quad Wh/m.
    L_fly_nom = 4.8
    q_lw_mission_wh_m_18 = raw_by_tag["long_range_hybrid__quad_lightweight"]["total_Wh"] / raw_by_tag["long_range_hybrid__quad_lightweight"]["dist_m"]
    D_star_fixed_obs = (E_trans + (e_fly_am - e_ground) * L_fly_nom) / (q_lw_mission_wh_m_18 - e_ground)

    # T_wait break-even for perch-and-wait (compare hover quad_lw AND fair landed-off quad_lw_landed).
    def seg_dE(tag: str, mode_name: str) -> tuple[float, float]:
        segs = [s for s in trace_segments(tag) if s["mode"] == mode_name]
        dE = sum(s["dE_Wh"] for s in segs)
        dt = sum(s["dt_s"] for s in segs)
        return dE, (dE * 3600.0 / dt if dt > 0 else 0.0)

    Ew_am, Pw_am = seg_dE("perch_and_wait__amphib", "PERCH_WAIT_OFF")
    Ew_qh, Pw_qh_trace = seg_dE("perch_and_wait__quad_lightweight", "HOVER_WAIT")
    Ew_ql, Pw_ql = seg_dE("perch_and_wait__quad_lw_landed", "LANDED_OFF")
    E_pw_am_tot = raw_by_tag["perch_and_wait__amphib"]["total_Wh"]
    E_pw_qh_tot = raw_by_tag["perch_and_wait__quad_lightweight"]["total_Wh"]
    E_pw_ql_tot = raw_by_tag["perch_and_wait__quad_lw_landed"]["total_Wh"]
    E_am_nonwait = E_pw_am_tot - Ew_am
    E_qh_nonwait = E_pw_qh_tot - Ew_qh
    E_ql_nonwait = E_pw_ql_tot - Ew_ql

    # Use calib_hover measured P_hover_quad_lw_W for hover wait power (cross-check trace 693.52 W).
    # T_wait(t) = (E_quad_0 - E_am_0) * 3600 / (P_quad_wait - P_am_wait) when slope of quad > slope of am.
    t_alg_hover = (E_qh_nonwait - E_am_nonwait) * 3600.0 / (P_hover_lw - Pw_am)
    # Algebraic T_wait where total energies are equal: E_am_0 + P_am*t/3600 = E_q_0 + P_q*t/3600
    # -> t = (E_am_0 - E_q_0)*3600 / (P_q - P_am). Positive root computed explicitly below:
    t_eq_hover_signed = (E_am_nonwait - E_qh_nonwait) * 3600.0 / (P_hover_lw - Pw_am)
    t_eq_landed_signed = (E_am_nonwait - E_ql_nonwait) * 3600.0 / (Pw_ql - Pw_am)

    hotel_W = raw_by_tag["calib_hover__quad_lightweight"]["energy_breakdown"]["hotel_Wh"] * 3600.0 / raw_by_tag["calib_hover__quad_lightweight"]["sim_time_s"]

    break_even = {
        "units_note": "All specific energies are TOTAL Wh (prop + wheel + servo + hotel) divided by measured forward dist_m from 1200 Hz MuJoCo runs; powers are avg_total_W (total electrical draw) unless noted.",
        "ground_calib": {
            "e_ground_Wh_m": round(e_ground, 6),
            "P_ground_W": P_ground,
            "v_ground_mps": round(v_ground, 5),
            "calib_roll_total_Wh": cal_roll["total_Wh"],
            "calib_roll_dist_m": cal_roll["dist_m"],
            "energy_breakdown_Wh": cal_roll["energy_breakdown"],
        },
        "flight_calib": {
            "e_fly_amphib_Wh_m": round(e_fly_am, 6),
            "e_fly_amphib_prop_only_Wh_m": round(cal_fly_am["flight_Wh"] / cal_fly_am["dist_m"], 6),
            "e_fly_quad_same_hw_Wh_m": round(e_fly_shw, 6),
            "e_fly_quad_lw_Wh_m": round(e_fly_lw, 6),
            "e_fly_quad_lw_10pct_Wh_m": round(e_fly_lw_10, 6),
            "e_fly_quad_lw_15pct_Wh_m": round(e_fly_lw_15, 6),
            "e_fly_quad_lw_20pct_Wh_m": round(e_fly_lw_20, 6),
            "e_fly_quad_lw_25pct_Wh_m": round(e_fly_lw_25, 6),
            "e_fly_quad_lw_26pct_Wh_m": round(e_fly_lw_26, 6),
            "e_fly_quad_lw_26_4pct_Wh_m": round(e_fly_lw_26, 6),
            "note_26pct": "tag calib_fly__quad_lw_26pct removes 4 wheels + 4 drives only (keeps ground battery): mass 4.6208 kg = 26.43% reduction; quad_lightweight removes ground battery too: 4.2708 kg = 32.00% reduction.",
        },
        "hover_calib": {
            "P_hover_amphib_W": P_hover_am,
            "P_hover_quad_same_hw_W": P_hover_shw,
            "P_hover_quad_lw_W": P_hover_lw,
            "P_hover_amphib_prop_only_W": raw_by_tag["calib_hover__amphib"]["avg_flight_W"],
            "P_hover_quad_lw_prop_only_W": raw_by_tag["calib_hover__quad_lightweight"]["avg_flight_W"],
        },
        "transition_energy": {
            "E_trans_Wh": round(E_trans, 5),
            "E_trans_per_switch_Wh": round(E_trans / 2.0, 5),
            "definition": "Additional electrical energy of ONE full takeoff+landing transition cycle (2 mode switches: ground->air TO_AIR and air->ground TO_GROUND) above pure ground rolling plus pure cruise flight.",
            "formula_estimator_1": "E_trans_i = E_total_amphib_i - [ e_ground_Wh_m * (D_nom_i - L_fly_zone_i) + e_fly_amphib_Wh_m * L_fly_zone_i ]",
            "formula_estimator_2_trace_check": "E_trans2_i = E_total_amphib_i - [ e_ground_Wh_m * (dist_m_i - dx_FLY_trace_i) + e_fly_amphib_Wh_m * dx_FLY_trace_i ]",
            "E_trans_est1_mean_Wh": round(statistics.mean(et1_list), 5),
            "E_trans_est1_half_spread_Wh": round(E_trans_err_halfspread, 5),
            "E_trans_est1_rel_std": round(E_trans_rel_spread, 5),
            "E_trans_est2_values_Wh": [round(x, 5) for x in et2_list],
            "E_trans_est2_mean_Wh": round(statistics.mean(et2_list), 5),
            "error_budget_note": f"The two nominal-geometry estimates (18 m and 30 m missions) agree within ±{E_trans_err_halfspread:.4f} Wh (±{100*E_trans_err_halfspread/E_trans:.2f}% half-spread, rel std {100*E_trans_rel_spread:.2f}%). Using trace-measured FLY dx gives mean {statistics.mean(et2_list):.4f} Wh (~{100*(statistics.mean(et2_list)/E_trans-1):.1f}% higher) because part of TO_GROUND forward motion is non-cruise. Model omits extra quad takeoff/landing penalty (conservative against amphib).",
            "per_mission_details": trans_details,
        },
        "break_even_formula": {
            "r_be_asymp_formula": "r_be_asymp = (e_fly_amphib - e_fly_quad) / (e_fly_amphib - e_ground)",
            "r_be_D_formula": "r_be(D) = r_be_asymp + E_trans_Wh / ((e_fly_amphib - e_ground) * D) = [(e_fly_amphib - e_fly_quad)*D + E_trans_Wh] / [(e_fly_amphib - e_ground)*D]",
            "d_ground_be_formula": "d_ground_be(D) = D * r_be(D) = [(e_fly_amphib - e_fly_quad)*D + E_trans_Wh] / (e_fly_amphib - e_ground)",
        },
        "by_deadweight": tiers_out,
        "cross_validation_18m_30m": {
            "measured": cross_val,
            "fixed_obstacle_critical_distance_D_star_m": round(D_star_fixed_obs, 3),
            "fixed_obstacle_note": f"For a fixed 4.8 m obstacle fly span and ground rolling elsewhere, model E_amphib(D)=E_trans+e_g*(D-4.8)+e_fly_am*4.8 crosses quad_lw mission-calibrated cruise intensity ({q_lw_mission_wh_m_18:.5f} Wh/m) at D* = {D_star_fixed_obs:.2f} m — consistent with 18 m sitting just on the losing side and 30 m well past it. Model vs measured amphib Wh/m residuals are only {cross_val['18m']['model_residual_pct_vs_measured_amphib']:+.1f}% (18 m) and {cross_val['30m']['model_residual_pct_vs_measured_amphib']:+.1f}% (30 m), coming from non-steady climb/lift transients in FLY.",
        },
        "wait_time_T_wait_break_even": {
            "P_hover_quad_lw_W": P_hover_lw,
            "P_hover_quad_lw_trace_mean_W": round(Pw_qh_trace, 2),
            "P_wait_amphib_motors_off_measured_W": round(Pw_am, 2),
            "P_landed_quad_lw_off_measured_W": round(Pw_ql, 2),
            "hotel_only_reference_W": round(hotel_W, 2),
            "perch_and_wait_measured_total_Wh": {
                "amphib": E_pw_am_tot,
                "quad_lightweight_hover": E_pw_qh_tot,
                "quad_lw_landed": E_pw_ql_tot,
            },
            "non_wait_baseline_energy_Wh": {
                "amphib_E0": round(E_am_nonwait, 5),
                "quad_hover_E0": round(E_qh_nonwait, 5),
                "quad_landed_E0": round(E_ql_nonwait, 5),
            },
            "vs_hovering_quad_lw": {
                "amphib_lead_at_T_wait_0_Wh": round(E_qh_nonwait - E_am_nonwait, 5),
                "amphib_additional_savings_Wh_per_s": round((P_hover_lw - Pw_am) / 3600.0, 5),
                "algebraic_signed_crossover_s": round(t_eq_hover_signed, 2),
                "physical_T_wait_break_even_s": max(0.0, round(t_eq_hover_signed, 2)),
                "conclusion": "Amphib already leads at T_wait=0 (pure ground rolling vs full flight for transit) and widens its lead by ~0.189 Wh for every extra second of waiting.",
            },
            "vs_landed_off_quad_lw_landed": {
                "amphib_lead_at_T_wait_0_Wh": round(E_ql_nonwait - E_am_nonwait, 5),
                "algebraic_signed_crossover_s": round(t_eq_landed_signed, 2),
                "physical_T_wait_break_even_s": round(max(0.0, t_eq_landed_signed), 2),
                "physical_T_wait_break_even_min": round(max(0.0, t_eq_landed_signed) / 60.0, 2),
                "conclusion": (
                    f"Against a fair landed, motors-off quad_lw_landed (measured wait draw {Pw_ql:.2f} W vs amphib landed motors-off draw {Pw_am:.2f} W), "
                    f"amphib's ~{E_ql_nonwait - E_am_nonwait:.2f} Wh transit advantage is slowly eroded after T_wait ≈ {max(0.0, t_eq_landed_signed):.0f} s (~{max(0.0, t_eq_landed_signed)/60:.1f} min) IF amphib leaves servos/hotel at {Pw_am:.1f} W. "
                    f"If amphib drops non-essential servo standby to hotel-only (~{hotel_W:.1f} W < {Pw_ql:.1f} W), amphib never loses to landed quad_lw at any T_wait."
                ),
            },
        },
    }

    # Also expose flat top-level convenience keys requested in the task.
    break_even["e_ground_Wh_m"] = break_even["ground_calib"]["e_ground_Wh_m"]
    break_even["P_ground_W"] = break_even["P_ground_W"] if "P_ground_W" in break_even else P_ground
    break_even["v_ground_mps"] = break_even["ground_calib"]["v_ground_mps"]
    break_even["e_fly_amphib_Wh_m"] = break_even["flight_calib"]["e_fly_amphib_Wh_m"]
    break_even["e_fly_quad_same_hw_Wh_m"] = break_even["flight_calib"]["e_fly_quad_same_hw_Wh_m"]
    break_even["e_fly_quad_lw_Wh_m"] = break_even["flight_calib"]["e_fly_quad_lw_Wh_m"]
    for pct in (10, 15, 20, 25, 26):
        break_even[f"e_fly_quad_lw_{pct}pct_Wh_m"] = break_even["flight_calib"][f"e_fly_quad_lw_{pct}pct_Wh_m"]
    break_even["P_hover_amphib_W"] = P_hover_am
    break_even["P_hover_quad_same_hw_W"] = P_hover_shw
    break_even["P_hover_quad_lw_W"] = P_hover_lw
    break_even["E_trans_Wh"] = round(E_trans, 5)
    break_even["r_be_asymp_summary"] = {k: v["r_be_asymp"] for k, v in tiers_out.items()}

    with open(OUT / "break_even_analysis.json", "w", encoding="utf-8") as f:
        json.dump(break_even, f, ensure_ascii=False, indent=2)

    # ==================== FIG 1: Total energy comparison ====================
    fig, ax = plt.subplots(figsize=(15, 8.2), dpi=180)
    x = np.arange(len(MAIN_SCENARIOS))
    width = 0.26
    series = [
        ("amphib", "Amphib (R9 wheeled, 6.28 kg)", C_AMPHIB, "amphib"),
        ("quad_same_hw", "Quad same-HW (alpha=0, 6.28 kg)", C_QUAD_HW, "quad_same_hw"),
        ("quad_lightweight", "Quad lightweight (4.27 kg, -32%)", C_QUAD_LW, "quad_lightweight"),
    ]
    for idx, (vm, label, col, _) in enumerate(series):
        vals, colors, hatches = [], [], []
        for sk, _ in MAIN_SCENARIOS:
            r = raw_by_tag.get(f"{sk}__{vm}")
            vals.append(r["total_Wh"] if r else 0.0)
        bars = ax.bar(x + (idx - 1) * width, vals, width=width * 0.92, label=label, color=col, edgecolor="white", linewidth=0.8, zorder=3)
        for bar, (sk, _) in zip(bars, MAIN_SCENARIOS):
            r = raw_by_tag[f"{sk}__{vm}"]
            h = bar.get_height()
            if not r["success"]:
                bar.set_hatch("///")
                bar.set_edgecolor("#7a1f1f")
                txt_col = "#a01818"
                tag_y = h * 1.28
                ax.text(bar.get_x() + bar.get_width() / 2, h * 1.05, "FAIL", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=txt_col)
            else:
                txt_col = "#1a2b22"
            fmt = f"{h:.3f}" if h < 0.2 else f"{h:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.06 if r["success"] else h * 1.62, fmt,
                    ha="center", va="bottom", fontsize=8, fontweight="bold" if r["success"] else "normal", color=txt_col)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 65.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in MAIN_SCENARIOS], fontsize=9.5)
    ax.set_ylabel("Total electrical energy (Wh, log scale)")
    ax.set_title("R39 Total Mission Energy: Amphibious Rolling/Hopping vs Quadrotors (1200 Hz MuJoCo, n=1 seed=39000)", pad=14)
    ax.legend(loc="upper left", framealpha=0.95, fontsize=9.5, ncol=1)

    # Boundary / blocked callouts
    i_narrow = [s for s, _ in MAIN_SCENARIOS].index("low_ceiling_narrow")
    ax.annotate(
        "Narrow corridor BLOCK:\nquads stuck at x=2.51 m\n(28.5k wall-hit steps)\namphib rolls clean (0.057 Wh)",
        xy=(i_narrow - width, 0.07), xytext=(i_narrow - 0.30, 21.0),
        fontsize=8.5, color="#7a1f1f", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fff3f0", ec="#d98b80", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#a01818", lw=1.3, connectionstyle="arc3,rad=0.12"),
    )
    i_rough = [s for s, _ in MAIN_SCENARIOS].index("rough_high_gap_quad_wins")
    ax.text(
        i_rough, 8.8,
        "Pure quad boundary:\nquad_lw 1.29 Wh vs amphib 2.31 Wh\n(quad_lw = 0.56x amphib -> quad wins)",
        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#8a4d05",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fff8e8", ec="#e3b45f", alpha=0.95),
    )
    # Crosswind note
    i_cw = [s for s, _ in MAIN_SCENARIOS].index("adverse_crosswind_strong")
    cw_ratio_strong = raw_by_tag[f"{MAIN_SCENARIOS[i_cw][0]}__quad_lightweight"]["total_Wh"] / raw_by_tag[f"{MAIN_SCENARIOS[i_cw][0]}__amphib"]["total_Wh"]
    ax.annotate(
        f"18 N gusts: amphib 0.078 Wh\n({cw_ratio_strong:.1f}x less than quad_lw)",
        xy=(i_cw, 0.078), xytext=(i_cw - 0.55, 8.5),
        ha="center", va="bottom", fontsize=8.2, color=C_AMPHIB, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdf4", ec="#86efac", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_AMPHIB, lw=1.2, connectionstyle="arc3,rad=0.2"),
    )
    # Legend for FAIL hatch
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#dddddd", edgecolor="#7a1f1f", hatch="///", label="FAIL / BLOCKED (hatched)"))
    ax.legend(handles=handles, loc="upper left", framealpha=0.95, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_energy_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIG 2: Wh/m (log) & mission time ====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.6), dpi=180)
    for ax, metric, title, ylabel, is_log in [
        (ax1, "wh_per_m", "Specific Energy Consumption (Wh / forward meter)", "Wh/m (log scale; total Wh / dist_m)", True),
        (ax2, "time", "Mission Elapsed Time (goal time or termination time)", "Time (s)", False),
    ]:
        for idx, (vm, label, col, _) in enumerate(series):
            vals = []
            for sk, _ in MAIN_SCENARIOS:
                r = raw_by_tag[f"{sk}__{vm}"]
                if metric == "wh_per_m":
                    v = r["wh_per_m"] if r["wh_per_m"] is not None else r["total_Wh"] / max(1e-6, r["dist_m"])
                else:
                    v = r["goal_time_s"] if r["success"] and r["goal_time_s"] is not None else r["sim_time_s"]
                vals.append(v)
            bars = ax.bar(x + (idx - 1) * width, vals, width=width * 0.92, label=label, color=col, edgecolor="white", linewidth=0.8, zorder=3)
            for bar, (sk, _) in zip(bars, MAIN_SCENARIOS):
                r = raw_by_tag[f"{sk}__{vm}"]
                h = bar.get_height()
                if not r["success"]:
                    bar.set_hatch("///")
                    bar.set_edgecolor("#7a1f1f")
                    lbl = f"{h:.2f} FAIL" if metric == "time" else f"{h:.3f} FAIL"
                    ax.text(bar.get_x() + bar.get_width() / 2, h * (1.06 if is_log else 1.02), lbl,
                            ha="center", va="bottom", fontsize=8.0, color="#a01818", fontweight="bold", rotation=90)
                else:
                    fmt = f"{h:.4f}" if h < 0.01 else (f"{h:.3f}" if h < 0.2 else f"{h:.2f}")
                    if metric == "time":
                        fmt = f"{h:.1f}"
                    ax.text(bar.get_x() + bar.get_width() / 2, h * (1.06 if is_log else 1.02), fmt,
                            ha="center", va="bottom", fontsize=8.0, color="#1e2a24", rotation=90)
        if is_log:
            ax.set_yscale("log")
            ax.set_ylim(0.002, 180.0)
        else:
            ax.set_ylim(0, 46.0)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in MAIN_SCENARIOS], fontsize=8.8, rotation=15, ha="right")
        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both" if is_log else "major", alpha=0.25, axis="y")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    ax2.text(
        0.99, 0.96,
        "Solid bars: goal reached (goal_time_s)\nHatched red: FAIL (sim_time_s at stop/timeout)\nQuads in narrow corridor burn 26 s\nwithout advancing past x = 2.51 m",
        transform=ax2.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#cccccc", alpha=0.96),
    )
    fig.suptitle("R39 Energy Intensity and Speed Trade-off Across Scenarios", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_wh_per_m_and_time.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIG 3: Break-even vs deadweight ====================
    fig, ax = plt.subplots(figsize=(14.5, 8.6), dpi=180)
    rg = np.linspace(0.0, 1.0, 501)
    wh_pure = e_ground * rg + e_fly_am * (1.0 - rg)
    D_plot = 30.0
    wh_trans30 = wh_pure + E_trans / D_plot
    ax.plot(rg * 100, wh_pure * 1000, color="#4a5568", linestyle="--", linewidth=2.2,
            label=f"Amphib pure linear (no transition): r_g*e_g + (1-r_g)*e_fly_am", zorder=4)
    ax.plot(rg * 100, wh_trans30 * 1000, color="#1f4e79", linestyle="-", linewidth=2.6,
            label=f"Amphib model incl. E_trans at D = {D_plot:.0f} m (+{E_trans/D_plot*1000:.1f} Wh/km)", zorder=5)

    tier_colors = {"32%": "#d62728", "25%": "#ff7f0e", "20%": "#2ca02c", "15%": "#9467bd", "10%": "#17becf"}
    r_be_rows = []
    for label in ("32%", "25%", "20%", "15%", "10%"):
        td = tiers_out[label]
        col = tier_colors[label]
        eq = td["e_fly_quad_Wh_m"]
        r_inf = td["r_be_asymp"]
        r_30 = td["r_be_with_E_trans_by_D"]["30"]["r_be_D"]
        ax.axhline(eq * 1000, color=col, linestyle=":", linewidth=1.8, alpha=0.9, zorder=2)
        # Intersection on pure asymptotic curve
        ax.scatter([r_inf * 100], [eq * 1000], color=col, s=48, zorder=7, edgecolor="black", linewidth=0.6)
        # Intersection on D=30m transition curve
        ax.scatter([r_30 * 100], [eq * 1000], color=col, marker="s", s=42, zorder=8, facecolor="white", edgecolor=col, linewidth=1.8)
        r_be_rows.append(f"{label:>6s} | {r_inf*100:8.1f}% | {r_30*100:8.1f}% | {td['r_be_with_E_trans_by_D']['15']['r_be_D']*100:8.1f}%")

    # Measured 18m and 30m verification scatter points.
    cv18 = cross_val["18m"]
    cv30 = cross_val["30m"]
    r18 = cv18["non_cruise_forward_share_r_g"] * 100
    r30 = cv30["non_cruise_forward_share_r_g"] * 100
    ax.scatter([r18], [cv18["amphib_measured_wh_per_m"] * 1000], marker="*", s=260, color="#c81e1e", edgecolor="black", linewidth=0.8, zorder=12, label="Measured 18 m amphib (1.909 Wh)")
    ax.scatter([r18], [cv18["quad_lw_measured_wh_per_m"] * 1000], marker="D", s=70, color="#e68619", edgecolor="black", linewidth=0.8, zorder=11, label="Measured 18 m quad_lw (1.870 Wh)")
    ax.scatter([r30], [cv30["amphib_measured_wh_per_m"] * 1000], marker="*", s=280, color="#c81e1e", edgecolor="black", linewidth=0.8, zorder=12, label="Measured 30 m amphib (1.954 Wh)")
    ax.scatter([r30], [cv30["quad_lw_measured_wh_per_m"] * 1000], marker="D", s=75, color="#e68619", edgecolor="black", linewidth=0.8, zorder=11, label="Measured 30 m quad_lw (3.021 Wh)")

    ax.annotate(
        f"18 m measured:\namphib {cv18['amphib_measured_wh_per_m']*1000:.1f} vs quad_lw {cv18['quad_lw_measured_wh_per_m']*1000:.1f} Wh/km\nratio = 1.021 (+2.1%, JUST above break-even!)",
        xy=(r18 - 0.6, cv18["amphib_measured_wh_per_m"] * 1000 - 1.5), xytext=(14, 36),
        fontsize=9.5, fontweight="bold", color="#9b1c1c",
        bbox=dict(boxstyle="round,pad=0.45", fc="#fff5f5", ec="#e08080"),
        arrowprops=dict(arrowstyle="->", color="#9b1c1c", lw=1.5, connectionstyle="arc3,rad=-0.15"),
    )
    ax.annotate(
        f"30 m measured:\namphib {cv30['amphib_measured_wh_per_m']*1000:.1f} vs quad_lw {cv30['quad_lw_measured_wh_per_m']*1000:.1f} Wh/km\namphib saves 35.3% (well past break-even!)",
        xy=(r30 + 0.3, cv30["amphib_measured_wh_per_m"] * 1000 - 1.5), xytext=(60, 22),
        fontsize=9.5, fontweight="bold", color="#14532d",
        bbox=dict(boxstyle="round,pad=0.45", fc="#f0fdf4", ec="#86efac"),
        arrowprops=dict(arrowstyle="->", color="#14532d", lw=1.5, connectionstyle="arc3,rad=0.15"),
    )

    # Clean summary table box on the right-top open space (high Wh/km, low r_g area is free above curves).
    tbl_text = (
        "Break-even ground share r_be\n"
        f"{'Deadwt':>6s} | {'asymp':>9s} | {'r_be(30m)':>9s} | {'r_be(15m)':>9s}\n"
        + "\n".join(r_be_rows)
    )
    ax.text(
        0.985, 0.975, tbl_text, transform=ax.transAxes, ha="right", va="top", fontsize=9.2, family="monospace",
        bbox=dict(boxstyle="round,pad=0.55", fc="white", ec="#9aa5b1", alpha=0.97),
    )
    fig.text(
        0.5, 0.005,
        f"Unit intensities (total Wh/m from calib runs): e_ground={e_ground*1000:.2f} Wh/km, e_fly_amphib={e_fly_am*1000:.2f} Wh/km, E_trans={E_trans:.3f} Wh (1 takeoff+landing, 2 switches).\n"
        "r_g = non-cruise forward-distance share = (dist_m - dx_cruise_FLY) / dist_m from 50 Hz flight traces. Circles = asymptotic r_be, open squares = r_be at D=30 m.",
        ha="center", va="bottom", fontsize=9.0, color="#334155",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1"),
    )

    ax.set_xlim(-1.5, 101.5)
    ax.set_ylim(0, 295)
    ax.set_xlabel("Ground / non-cruise forward-distance share r_ground (%)", fontsize=11)
    ax.set_ylabel("Specific energy (Wh per km, i.e. Wh/m * 1000)", fontsize=11)
    ax.set_title("Break-Even Ground Share vs Quad Deadweight (10% to 32%): Model, Transition Penalty & Measured 18 m / 30 m Checks", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.115), ncol=2, fontsize=9.0, framealpha=0.96)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.925, bottom=0.27)
    fig.savefig(OUT / "fig3_breakeven_deadweight.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIG 4: Crosswind & Low SOC ====================
    fig = plt.figure(figsize=(15.5, 11.0), dpi=180)
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24)

    # (0,0) Crosswind energy (mild + strong grouped)
    ax_wE = fig.add_subplot(gs[0, 0])
    cw_scenes = [("adverse_crosswind_mild", "Mild (4+4 N gust)"), ("adverse_crosswind_strong", "Strong (8+10 N gust)")]
    xx = np.arange(3)
    vms = [("amphib", C_AMPHIB, "Amphib (rolls)"), ("quad_same_hw", C_QUAD_HW, "Quad same-HW"), ("quad_lightweight", C_QUAD_LW, "Quad lightweight")]
    for j, (sc, sc_lbl) in enumerate(cw_scenes):
        vals = [raw_by_tag[f"{sc}__{vm}"]["total_Wh"] for vm, _, _ in vms]
        bars = ax_wE.bar(xx + (j - 0.5) * 0.36, vals, width=0.33, label=sc_lbl,
                         color=[c for _, c, _ in vms], alpha=0.55 if j == 0 else 1.0,
                         edgecolor="black", linewidth=0.6, hatch="" if j == 1 else "//", zorder=3)
        for b, v in zip(bars, vals):
            ax_wE.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_wE.set_xticks(xx)
    ax_wE.set_xticklabels([lbl for _, _, lbl in vms], fontsize=9.5)
    ax_wE.set_ylabel("Total energy (Wh)")
    ax_wE.set_ylim(0, 3.35)
    ax_wE.set_title("Crosswind Energy Use\n(hatched = mild 8 N, solid = strong 18 N)", fontsize=11.5)
    ax_wE.legend(handles=[Patch(facecolor="#888888", hatch="//", label="Mild crosswind (peak 8 N)"), Patch(facecolor="#888888", label="Strong crosswind (peak 18 N)")], loc="upper left", fontsize=8.5)

    # (0,1) Crosswind max_abs_y_m
    ax_wY = fig.add_subplot(gs[0, 1])
    for j, (sc, sc_lbl) in enumerate(cw_scenes):
        vals = [raw_by_tag[f"{sc}__{vm}"]["max_abs_y_m"] for vm, _, _ in vms]
        bars = ax_wY.bar(xx + (j - 0.5) * 0.36, vals, width=0.33,
                         color=[c for _, c, _ in vms], alpha=0.55 if j == 0 else 1.0,
                         edgecolor="black", linewidth=0.6, hatch="" if j == 1 else "//", zorder=3)
        for b, v in zip(bars, vals):
            ax_wY.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_wY.set_xticks(xx)
    ax_wY.set_xticklabels([lbl for _, _, lbl in vms], fontsize=9.5)
    ax_wY.set_ylabel("Max absolute lateral deviation |y| (m)")
    ax_wY.set_ylim(0, 1.85)
    ax_wY.set_title("Crosswind Max Lateral Drift |y|\namphib holds track (0.017 m vs 1.208 m)", fontsize=11.5)
    ax_wY.text(
        0.97, 0.97,
        "Strong wind max |y|:\nAmphib: 0.017 m\nQuad same-HW: 0.790 m\nQuad light: 1.208 m (71x amphib!)",
        transform=ax_wY.transAxes, ha="right", va="top", fontsize=9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fffbeb", ec="#fcd34d"),
    )

    # Low SOC data: SOC 0.22 has R=0.025 ohm (scene default); SOC 0.30..0.65 runs at R=0.024 ohm.
    soc_cases = [
        ("low_soc_survival", "0.22\n(R=0.025 Ω)"),
        ("low_soc_s30", "0.30\n(R=0.024 Ω)"),
        ("low_soc_s40", "0.40\n(R=0.024 Ω)"),
        ("low_soc_s50", "0.50\n(R=0.024 Ω)"),
        ("low_soc_s65", "0.65\n(R=0.024 Ω)"),
    ]
    xs = np.arange(len(soc_cases))
    wbar = 0.25

    # (1,0) Distance covered + pass/fail labels
    ax_d = fig.add_subplot(gs[1, 0])
    for i, (vm, col, lbl) in enumerate(vms):
        vals = [raw_by_tag[f"{sc}__{vm}"]["dist_m"] for sc, _ in soc_cases]
        bars = ax_d.bar(xs + (i - 1) * wbar, vals, width=wbar * 0.92, color=col, label=lbl, edgecolor="white", zorder=3)
        for b, (sc, _) in zip(bars, soc_cases):
            r = raw_by_tag[f"{sc}__{vm}"]
            h = b.get_height()
            txt = f"{h:.2f} m PASS" if r["success"] else (f"{h:.2f} m FAIL" if h > 0.1 else "0.00 m FAIL (0.08s)")
            col_t = C_AMPHIB if r["success"] else "#b91c1c"
            ax_d.text(b.get_x() + b.get_width() / 2, max(0.2, h + 0.3), txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col_t, rotation=90)
    ax_d.axhline(13.0, color="#334155", linestyle="--", linewidth=1.2, label="Nominal goal progress (~13 m)")
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels([lbl for _, lbl in soc_cases], fontsize=8.8)
    ax_d.set_ylabel("Forward progress dist_m (m)")
    ax_d.set_ylim(0, 19.5)
    ax_d.set_title("Low SOC Forward Distance Before Stop / Goal\n(vertical labels = distance and PASS/FAIL)", fontsize=11.5)
    ax_d.legend(loc="upper left", fontsize=8.2, framealpha=0.95)

    # (1,1) Minimum voltage & bus collapse time
    ax_v = fig.add_subplot(gs[1, 1])
    for i, (vm, col, lbl) in enumerate(vms):
        vals = [raw_by_tag[f"{sc}__{vm}"]["min_flight_V"] for sc, _ in soc_cases]
        bars = ax_v.bar(xs + (i - 1) * wbar, vals, width=wbar * 0.92, color=col, label=lbl, edgecolor="white", zorder=3)
        for b, (sc, _) in zip(bars, soc_cases):
            r = raw_by_tag[f"{sc}__{vm}"]
            h = b.get_height()
            if r["bus_collapse"]:
                tc = r.get("bus_collapse_t")
                lbl_b = f"{h:.2f}V col@{tc:.2f}s"
            else:
                lbl_b = f"{h:.2f}V ok"
            ax_v.text(b.get_x() + b.get_width() / 2, h + 0.2, lbl_b, ha="center", va="bottom", fontsize=7.8, rotation=90,
                      fontweight="bold", color="#b91c1c" if r["bus_collapse"] else "#1f2937")
    ax_v.set_xticks(xs)
    ax_v.set_xticklabels([lbl for _, lbl in soc_cases], fontsize=8.8)
    ax_v.set_ylabel("Min flight-bus voltage (V, 1200 Hz min)")
    ax_v.set_ylim(0, 16.5)
    ax_v.set_title("Low SOC Min Flight Voltage & Bus Collapse\n(ground battery bus stays above 14.5 V)", fontsize=11.5)
    ax_v.text(
        0.5, 0.98,
        "Quad takeoff surge (~266-290 A peak) into R=0.024 Ω droops bus below 8 V in 0.07-0.08 s.\nAmphib rolls on healthy ground bus to x≈6.0 m, collapsing only when it attempts jump-takeoff.",
        transform=ax_v.transAxes, ha="center", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", fc="white", ec="#d1d5db", alpha=0.95),
    )

    fig.suptitle("Adverse Environments: Crosswind Resistance and Low-SOC / High-Resistance Survival", fontsize=14.5, fontweight="bold")
    gs.tight_layout(fig, rect=[0, 0, 1, 0.965])
    fig.savefig(OUT / "fig4_adverse_wind_and_soc.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ==================== FIG 5: HDOF ablation & mass/energy breakdown ====================
    hd_by_tag = {r["tag"]: r for r in hdof_list}
    fig = plt.figure(figsize=(16, 10.5), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.22], hspace=0.36, wspace=0.26)

    # Top-left: R9 mass breakdown
    ax_m = fig.add_subplot(gs[0, 0])
    m_items = sorted(R9_MASS_BREAKDOWN_KG.items(), key=lambda kv: kv[1])
    m_names = [k for k, _ in m_items]
    m_vals = [v for _, v in m_items]
    m_cols = ["#64748b", "#3b82f6", "#0ea5e9", "#1b8a5a", "#8b5cf6", "#f59e0b"]
    bars = ax_m.barh(np.arange(len(m_names)), m_vals, color=m_cols, edgecolor="white", height=0.68, zorder=3)
    for b, v in zip(bars, m_vals):
        ax_m.text(v + 0.03, b.get_y() + b.get_height() / 2, f"{v:.3f} kg ({100*v/6.2808:.1f}%)", va="center", fontsize=9.2, fontweight="bold")
    ax_m.set_yticks(np.arange(len(m_names)))
    ax_m.set_yticklabels(m_names, fontsize=10)
    ax_m.set_xlim(0, 2.85)
    ax_m.set_xlabel("Mass (kg), sum = 6.2808 kg")
    ax_m.set_title("R9 Airframe Mass Breakdown (MuJoCo body_mass)")

    # Bottom-left: calib_roll energy breakdown
    ax_e = fig.add_subplot(gs[1, 0])
    eb = cal_roll["energy_breakdown"]
    e_keys = ["wheel", "servo", "hotel"]
    e_vals = [eb[f"{k}_Wh"] for k in e_keys]
    e_tot = sum(e_vals)
    e_cols = ["#1b8a5a", "#e68619", "#64748b"]
    bars = ax_e.bar(np.arange(3), e_vals, color=e_cols, width=0.58, edgecolor="white", zorder=3)
    for b, k, v in zip(bars, e_keys, e_vals):
        ax_e.text(b.get_x() + b.get_width() / 2, v + 0.0005, f"{v:.5f} Wh\n({100*v/e_tot:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax_e.set_xticks(np.arange(3))
    ax_e.set_xticklabels(["wheel\n(traction)", "servo\n(tilt/joint holding)", "hotel\n(avionics)"])
    ax_e.set_ylim(0, max(e_vals) * 1.38)
    ax_e.set_ylabel("Energy (Wh) over 9.782 m flat roll")
    ax_e.set_title(f"Flat-Road calib_roll Energy Split (total = {e_tot:.5f} Wh, {e_ground*1000:.2f} Wh/km)")

    # Right two panels: HDOF scenarios three-way comparison
    plat_specs = [
        ("r9_hdof_active", "R9 active HDOF", C_AMPHIB),
        ("coupled_lowdof_proxy", "Coupled low-DoF proxy", C_PROXY),
        ("quad_lightweight", "Quad lightweight", C_QUAD_LW),
    ]
    for row, (scene_h, title_h) in enumerate([
        ("hdof_asym_bump_wind", "Asymmetric Bump + 13 N Wind"),
        ("hdof_narrow_s_corridor", "Narrow S-Corridor"),
    ]):
        ax_h = fig.add_subplot(gs[row, 1])
        vals = [hd_by_tag[f"{scene_h}__{v}"]["total_Wh"] for v, _, _ in plat_specs]
        bars = ax_h.bar(np.arange(3), vals, color=[c for _, _, c in plat_specs], width=0.56, edgecolor="white", zorder=3)
        ymax = max(vals) * 1.58
        ax_h.set_ylim(0, ymax)
        ax_h.set_xticks(np.arange(3))
        ax_h.set_xticklabels([lbl for _, lbl, _ in plat_specs], fontsize=9.8, fontweight="bold")
        ax_h.set_ylabel("Total energy (Wh)")
        ax_h.set_title(f"{scene_h}: {title_h}", pad=10)

        for b, (v, _, _), val in zip(bars, plat_specs, vals):
            r = hd_by_tag[f"{scene_h}__{v}"]
            if row == 0:
                if v == "r9_hdof_active":
                    head = "PASS\ntilt=9.3°"
                    sub = f"{val:.4f} Wh"
                    c_t = C_AMPHIB
                elif v == "coupled_lowdof_proxy":
                    head = "FLIP\ntilt=65.8°"
                    sub = f"{val:.4f} Wh*\n(stopped 4.2s,\nx=3.39m)"
                    c_t = "#b91c1c"
                else:
                    ratio_q = val / hd_by_tag[f"{scene_h}__r9_hdof_active"]["total_Wh"]
                    head = f"PASS\nquad {ratio_q:.2f}x Wh"
                    sub = f"{val:.3f} Wh"
                    c_t = "#9a5b06"
                ax_h.text(b.get_x() + b.get_width() / 2, val + ymax * 0.02, f"{head}\n{sub}",
                          ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=c_t)
            else:
                wx = r["wall_hit_steps"] / 1000.0
                q_ratio = val / hd_by_tag[f"{scene_h}__r9_hdof_active"]["total_Wh"]
                if v == "r9_hdof_active":
                    head = "NOT REACHED\n(wall contact)"
                    sub = f"{val:.4f} Wh\nx=6.37 m, tilt=0.3°"
                elif v == "coupled_lowdof_proxy":
                    head = f"NOT REACHED\n(wall {wx:.1f}k steps)"
                    sub = f"{val:.4f} Wh\nx=6.27 m, 1.20x R9 Wh"
                else:
                    head = f"NOT REACHED\n(wall {wx:.1f}k steps)"
                    sub = f"{val:.3f} Wh\nx=1.99 m, {q_ratio:.1f}x R9 Wh"
                ax_h.text(b.get_x() + b.get_width() / 2, val + ymax * 0.02, f"{head}\n{sub}",
                          ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#7c2d12" if v != "r9_hdof_active" else C_AMPHIB)
        if row == 0:
            r9_r = hd_by_tag[f"{scene_h}__r9_hdof_active"]
            px_r = hd_by_tag[f"{scene_h}__coupled_lowdof_proxy"]
            r9_whm = r9_r["total_Wh"] / max(1e-6, r9_r["final_x_m"] - 0.8)
            px_whm = px_r["total_Wh"] / max(1e-6, px_r["final_x_m"] - 0.8)
            ax_h.text(
                0.02, 0.95,
                f"*Proxy burns less Wh ONLY because it flipped at t=4.22 s\nand stopped moving. Wh per forward meter: R9 {r9_whm*1000:.2f} vs\nproxy {px_whm*1000:.2f} Wh/km (R9 {px_whm/r9_whm:.2f}x lower, and R9 passes).",
                transform=ax_h.transAxes, ha="left", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", fc="#fff7ed", ec="#fdba74"),
            )

    fig.suptitle("R9 High-DoF Mechanism Value: Mass Cost, Rolling Energy Split & HDOF Ablation", fontsize=14.5, fontweight="bold")
    gs.tight_layout(fig, rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "fig5_hdof_ablation_and_mass.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Console summary for verification.
    print("Wrote summary JSON/CSV (records:", len(all_records), "), break-even JSON, and 5 PNGs.")
    print("E_trans_Wh =", round(E_trans, 5), "+/-", round(E_trans_err_halfspread, 5), "Wh")
    for label in ("32%", "25%", "20%", "15%", "26.4%", "10%"):
        print(f"  deadweight {label:>5s}: r_be_asymp = {tiers_out[label]['r_be_asymp']*100:.2f}%  "
              f"r_be(30m) = {tiers_out[label]['r_be_with_E_trans_by_D']['30']['r_be_D']*100:.2f}%")


if __name__ == "__main__":
    main()
