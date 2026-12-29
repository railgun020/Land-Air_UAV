#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sweep_ctrl.py - independent test bench and strict baseline for the ATMO
four-arm split-mode coordinated slope climb (MuJoCo 3.16).

For every slope in --slopes it runs the controller that is checked into
mujoco_sim/demo_split.py (demo_split.run, so the control law is exactly the one
in that file) and, immediately after each run, reads
mujoco_sim/out/demo_split.npz (summary + the 20 ms time series).  That npz is
overwritten by every run, so it is copied to out/ctrl_baseline_runs/ right away
and all metrics are computed from the saved copy.

Metrics (climb segment, phase == "climb")
    dx             climbed distance [m]
    grounded_frac  fraction of samples with 3 or 4 wheels loaded (n_load >= 3)
    n_wheels_min   minimum number of loaded wheels (load > 1 N)
    tau_ss         mean |wheel torque| in the steady window [N.m]
    load_front     mean front-pair normal force over the climb [N]
    load_rear      mean rear-pair normal force over the climb [N]
    Nre_ss         mean rear-pair normal force in the steady window [N]
    Nre_min        min  rear-pair normal force in the steady window [N]
    ax_min/ax_max  min/max front-vs-rear thrust-axis angle [deg]
    pit_min/max    min/max body pitch [deg]
    vx_ss          mean along-slope speed in the steady window [m/s]

Metrics (morph + trim segment, phase in {"morph", "trim"})
    vx_min         minimum vx [m/s]
    nw_min         minimum number of loaded wheels
    tau_max        maximum |wheel torque| [N.m]

steady window = the last 1.5 s of the climb phase, i.e. after the thrust ramp,
identical to the definition used inside demo_split.run.

Verdict columns (per slope, each PASS/FAIL)
    N  : 5.0 <= Nre_ss <= 15.0 [N]
    G  : grounded_frac >= 0.9
    T  : tau_ss < 0.2 [N.m]
    D  : dx > 1.5 [m]
    A  : 80 <= ax_min and ax_max <= 100 [deg]
    verdict: PASS only if all five pass.

Determinism: the 25 deg slope is run twice (--repeat, on by default) and every
summary string plus a sha256 over the raw bytes of every time-series array are
compared bit for bit.

This file does not modify demo_split.py, build_split.py or any model file.

Usage
    ~/项目/机器人/atmo_simv/bin/python sweep_ctrl.py
    ~/项目/机器人/atmo_simv/bin/python sweep_ctrl.py --slopes 15 20 25 --no-repeat
    ~/项目/机器人/atmo_simv/bin/python sweep_ctrl.py --analyze out/demo_split.npz

Files written
    out/ctrl_baseline.txt          the report (also printed to stdout)
    out/ctrl_baseline.json         the same numbers as JSON
    out/ctrl_baseline_runs/*.npz   one untouched copy of demo_split.npz per run
    out/ctrl_baseline_runs/manifest.json
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
RUNS = os.path.join(OUT, "ctrl_baseline_runs")
REPORT = os.path.join(OUT, "ctrl_baseline.txt")
JSONOUT = os.path.join(OUT, "ctrl_baseline.json")
sys.path.insert(0, HERE)

DEFAULT_SLOPES = [15.0, 20.0, 25.0, 30.0, 35.0]
SS_WIN = 1.5            # steady-state window at the end of the climb [s]
LOADED_N = 1.0          # a wheel counts as loaded above 1 N (demo_split: load > 1.0)
GROUNDED_WHEELS = 3     # demo_split grounded_frac: n_load >= 3
DEFAULT_T_END = 24.0
MAX_RUNS = 10           # hard budget of real demo runs per invocation

# verdict thresholds (task specification)
V_N_LO, V_N_HI = 5.0, 15.0
V_GROUNDED = 0.9
V_TAU = 0.2
V_DX = 1.5
V_AX_LO, V_AX_HI = 80.0, 100.0

WATCH_FILES = ["demo_split.py", "build_split.py"]


# --------------------------------------------------------------------- helpers
def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def file_sig(fn):
    """sha256 + mtime + size of a file inside mujoco_sim/ (or an absolute path)."""
    p = fn if os.path.isabs(fn) else os.path.join(HERE, fn)
    label = os.path.relpath(p, HERE) if p.startswith(HERE) else p
    if not os.path.exists(p):
        return {"path": label, "exists": False}
    st = os.stat(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": label, "exists": True, "bytes": st.st_size,
            "mtime": datetime.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="seconds"),
            "mtime_epoch": round(st.st_mtime, 6), "sha256": h.hexdigest()}


def git_info():
    d = HERE
    for _ in range(8):
        if os.path.exists(os.path.join(d, ".git")):
            import subprocess
            try:
                rev = subprocess.check_output(["git", "-C", d, "rev-parse", "HEAD"],
                                              stderr=subprocess.DEVNULL).decode().strip()
                st = subprocess.check_output(["git", "-C", d, "status", "--porcelain"],
                                             stderr=subprocess.DEVNULL).decode().strip()
                return {"repo": d, "commit": rev, "dirty": bool(st)}
            except Exception as exc:                       # pragma: no cover
                return {"repo": d, "commit": None, "note": "git lookup failed: %s" % exc}
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return {"repo": None, "commit": None,
            "note": "no .git directory in mujoco_sim or any parent: commit not available"}


def slope_xml(deg):
    """The model file demo_split.SplitSim picks for a slope."""
    return "atmo_split_slope.xml" if abs(deg - 25.0) < 1e-9 else "atmo_split_slope%d.xml" % int(round(deg))


def _num(v, fmt="%.3f"):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(f):
        return "nan"
    return fmt % f


def _int(v):
    try:
        return "%d" % int(v)
    except (TypeError, ValueError):
        return "nan"


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def summary_pairs(arr):
    """demo_split stores its summary as a (n, 2) array of strings."""
    out = []
    if arr is None:
        return out
    for row in np.asarray(arr):
        if len(row) < 2:
            continue
        out.append((str(row[0]), str(row[1])))
    return out


def summary_num(pairs):
    out = {}
    for k, v in pairs:
        try:
            out[k] = float(v)
        except ValueError:
            continue
    return out


def arrays_digest(d):
    """sha256 over dtype, shape and raw bytes of every time-series array."""
    out = {}
    for k in sorted(d):
        if k == "summary":
            continue
        a = np.ascontiguousarray(np.asarray(d[k]))
        h = hashlib.sha256()
        h.update(str(a.dtype).encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
        out[k] = h.hexdigest()
    return out


# --------------------------------------------------------------------- metrics
def metrics(d):
    ph = np.asarray(d["phase"]).astype(str)
    t = np.asarray(d["t"], float)
    x = np.asarray(d["x"], float)
    load = np.asarray(d["load"], float)
    n_load = np.asarray(d["n_load"]).astype(int)
    tau = np.asarray(d["tau"], float)
    vx = np.asarray(d["vx"], float)
    pitch = np.asarray(d["pitch"], float)
    ang = np.asarray(d["ang_fr"], float)
    nf = load[:, 0:2].sum(1)
    nr = load[:, 2:4].sum(1)

    m = {"n_samples": int(len(ph)), "t_last": float(t[-1]),
         "aborted": bool(np.any(ph == "ABORT"))}
    nan = float("nan")
    for k in ("dx", "grounded_frac", "n_wheels_min", "tau_ss", "load_front", "load_rear",
              "Nre_ss", "Nre_min", "Nre_max", "ax_min", "ax_max", "ax_mean",
              "pitch_min", "pitch_max", "vx_ss", "vx_ss_min", "vx_ss_max",
              "t_climb0", "t_climb1", "x_climb0", "x_climb1", "n_climb",
              "t_ss0", "t_ss1", "n_ss"):
        m[k] = nan

    climb = ph == "climb"
    morph = (ph == "morph") | (ph == "trim")
    if climb.any():
        idx = np.where(climb)[0]
        i0, i1 = int(idx[0]), int(idx[-1])
        t_climb_last = t[i1]
        ss = climb & (t > (t_climb_last - SS_WIN))          # same as demo_split.run
        if not ss.any():
            ss = np.zeros_like(climb)
            ss[i1] = True
        m["dx"] = float(x[i1] - x[i0])
        m["grounded_frac"] = float(np.mean(n_load[climb] >= GROUNDED_WHEELS))
        m["n_wheels_min"] = int(np.min(n_load[climb]))
        m["tau_ss"] = float(np.mean(np.abs(tau[ss])))
        m["load_front"] = float(np.mean(nf[climb]))
        m["load_rear"] = float(np.mean(nr[climb]))
        m["Nre_ss"] = float(np.mean(nr[ss]))
        m["Nre_min"] = float(np.min(nr[ss]))
        m["Nre_max"] = float(np.max(nr[ss]))
        m["ax_min"] = float(np.min(ang[climb]))
        m["ax_max"] = float(np.max(ang[climb]))
        m["ax_mean"] = float(np.mean(ang[climb]))
        m["pitch_min"] = float(np.min(pitch[climb]))
        m["pitch_max"] = float(np.max(pitch[climb]))
        m["vx_ss"] = float(np.mean(vx[ss]))
        m["vx_ss_min"] = float(np.min(vx[ss]))
        m["vx_ss_max"] = float(np.max(vx[ss]))
        m["t_climb0"] = float(t[i0])
        m["t_climb1"] = t_climb_last
        m["x_climb0"] = float(x[i0])
        m["x_climb1"] = float(x[i1])
        m["n_climb"] = int(np.sum(climb))
        m["t_ss0"] = float(t[ss][0])
        m["t_ss1"] = float(t[ss][-1])
        m["n_ss"] = int(np.sum(ss))

    m["mt_n"] = int(np.sum(morph))
    for k in ("mt_vx_min", "mt_nw_min", "mt_tau_max"):
        m[k] = nan
    if morph.any():
        m["mt_vx_min"] = float(np.min(vx[morph]))
        m["mt_nw_min"] = int(np.min(n_load[morph]))
        m["mt_tau_max"] = float(np.max(np.abs(tau[morph])))
    return m


def verdicts(m):
    v = {}
    v["N"] = bool(np.isfinite(m["Nre_ss"]) and V_N_LO <= m["Nre_ss"] <= V_N_HI)
    v["G"] = bool(np.isfinite(m["grounded_frac"]) and m["grounded_frac"] >= V_GROUNDED)
    v["T"] = bool(np.isfinite(m["tau_ss"]) and abs(m["tau_ss"]) < V_TAU)
    v["D"] = bool(np.isfinite(m["dx"]) and m["dx"] > V_DX)
    v["A"] = bool(np.isfinite(m["ax_min"]) and np.isfinite(m["ax_max"])
                  and m["ax_min"] >= V_AX_LO and m["ax_max"] <= V_AX_HI)
    v["verdict"] = all(v[k] for k in ("N", "G", "T", "D", "A"))
    return v


def consistency(m, summ):
    """Compare recomputed metrics with the numbers demo_split itself stored."""
    pairs = [("dx", "climb_dx"), ("grounded_frac", "grounded_frac"),
             ("tau_ss", "tau_ss"), ("load_front", "load_front"),
             ("load_rear", "load_rear"), ("ax_min", "axis_ang_min"),
             ("ax_max", "axis_ang_max"), ("pitch_min", "pitch_min"),
             ("pitch_max", "pitch_max"), ("vx_ss", "vx_ss")]
    diffs = {}
    for mine, theirs in pairs:
        if theirs in summ and np.isfinite(m.get(mine, np.nan)):
            diffs[mine] = abs(float(m[mine]) - float(summ[theirs]))
    if "n_wheels_min" in summ:
        diffs["n_wheels_min"] = abs(float(m["n_wheels_min"]) - float(summ["n_wheels_min"]))
    worst = max(diffs.values()) if diffs else float("nan")
    return diffs, worst


# ------------------------------------------------------------------------ runs
def summarize_run(rec, npz_path, slope, tag, note):
    """Read one demo_split.npz, copy it aside, compute metrics + verdicts."""
    os.makedirs(RUNS, exist_ok=True)
    dst = os.path.join(RUNS, "run_%s_slope%02d.npz" % (tag, int(round(slope))))
    shutil.copy2(npz_path, dst)
    d = read_npz(dst)
    pairs = summary_pairs(d.get("summary"))
    summ = summary_num(pairs)
    m = metrics(d)
    v = verdicts(m)
    diffs, worst = consistency(m, summ)
    rec.update({
        "slope": float(slope),
        "npz_copy": os.path.relpath(dst, HERE),
        "npz_file_sha256": file_sig(dst)["sha256"],
        "npz_arrays_sha256": arrays_digest(d),
        "summary_str": dict(pairs),
        "n_summary_fields": len(pairs),
        "summary_num": summ,
        "metrics": {k: (None if isinstance(val, float) and not np.isfinite(val) else val)
                    for k, val in m.items()},
        "verdict": v,
        "consistency": {"abs_diff": diffs, "worst": worst},
        "notes": [n for n in [note] if n],
    })
    return rec


def run_one(demo, slope, tag, t_end, max_runs_used):
    npz = os.path.join(OUT, "demo_split.npz")
    t_wall0 = time.time()
    t_start = now_iso()
    d, summ, _snaps, _frames = demo.run(float(slope), verbose=False, t_end=float(t_end), ge=True)
    wall = time.time() - t_wall0
    notes = []
    # read the npz that this very run wrote; guard against a stale / clobbered file
    got = None
    for attempt in range(6):
        if os.path.exists(npz) and os.path.getmtime(npz) >= t_wall0 - 1.0:
            cand = read_npz(npz)
            ok = (len(cand["t"]) == len(d["t"]) and np.array_equal(cand["t"], d["t"])
                  and np.array_equal(cand["x"], d["x"]))
            if ok:
                got = cand
                break
        time.sleep(0.05)
    if got is None:
        notes.append("npz was stale or clobbered by another process; fell back to in-memory arrays")
    rec = {"run_tag": tag, "t_start": t_start, "t_end": now_iso(), "wall_s": round(wall, 1),
           "t_end_sim": float(t_end)}
    if got is None:
        rec["npz_copy"] = None
        m = metrics(d)
        rec["metrics"] = {k: (None if isinstance(val, float) and not np.isfinite(val) else val)
                          for k, val in m.items()}
        rec["verdict"] = verdicts(m)
        rec["summary_str"] = {}
        rec["summary_num"] = {k: float(val) for k, val in summ.items()
                              if isinstance(val, (int, float))}
        rec["notes"] = notes
    else:
        summarize_run(rec, npz, slope, tag, None)
        rec["notes"] = notes
    return rec


# ---------------------------------------------------------------------- report
def table(headers, units, rows):
    """Plain-text fixed width table. rows = list of list of str."""
    ncol = len(headers)
    w = []
    for j in range(ncol):
        cand = [len(headers[j]), len(units[j])] + [len(r[j]) for r in rows]
        w.append(max(cand))
    sep = "+".join("-" * (x + 2) for x in w)
    line_h = "|".join(" " + headers[j].rjust(w[j]) + " " for j in range(ncol))
    line_u = "|".join(" " + units[j].rjust(w[j]) + " " for j in range(ncol))
    out = [sep, line_h, line_u, sep]
    for r in rows:
        out.append("|".join(" " + r[j].rjust(w[j]) + " " for j in range(ncol)))
    out.append(sep)
    return out


def verdict_text(v):
    return "PASS" if v["verdict"] else "FAIL"


def build_report(records, det, meta):
    L = []
    A = L.append
    A("=" * 150)
    A("ATMO four-arm split-mode slope climb - STRICT CONTROLLER BASELINE (independent test bench)")
    A("=" * 150)
    A("generated      : " + meta["timestamp"])
    A("script         : mujoco_sim/sweep_ctrl.py (%d bytes, sha256 %s)"
      % (meta["self"]["bytes"], meta["self"]["sha256"][:16]))
    A("host / python  : %s / %s" % (meta["host"], meta["python"]))
    A("mujoco / numpy : %s / %s" % (meta["mujoco"], meta["numpy"]))
    gi = meta["git"]
    if gi.get("commit"):
        A("git commit     : %s%s (repo %s)" % (gi["commit"], " DIRTY" if gi.get("dirty") else "", gi["repo"]))
    else:
        A("git commit     : n/a - " + str(gi.get("note")))
    A("slope list     : " + ", ".join("%.0f deg" % s for s in meta["slopes"]))
    A("sim settings   : demo_split.run(slope, verbose=False, t_end=%.1f, ge=True), control 50 Hz, physics 1 kHz"
      % meta["t_end"])
    A("runs executed  : %d real demo run(s) in this invocation (budget %d)"
      % (meta["n_sim"], meta["max_runs"]))
    A("")
    A("input provenance (sha256 / mtime):")
    for s in meta["files"]:
        if not s.get("exists"):
            A("  %-28s MISSING" % s["path"])
            continue
        A("  %-28s %5d B  %s  %s" % (s["path"], s["bytes"], s["sha256"][:32], s["mtime"]))
    if meta.get("changed"):
        A("")
        A("!! WARNING: a watched source file changed during this sweep; baseline may be inhomogeneous.")
    if meta.get("reused"):
        A("")
        A("note: %d run(s) were reused from a previous manifest (--resume) and not re-simulated."
          % meta["reused"])
    A("")
    A("Definitions")
    A("  climb segment      : samples with phase == climb (drive -> approach -> morph -> trim -> climb -> hold)")
    A("  steady window      : the last %.1f s of the climb, after the rear/front thrust ramp" % SS_WIN)
    A("  loaded wheel       : normal force > %.0f N; grounded sample = %d or 4 wheels loaded"
      % (LOADED_N, GROUNDED_WHEELS))
    A("  Nre_ss / Nre_min   : rear-pair (RL+RR) normal force, mean / min over the steady window")
    A("  ax_min / ax_max    : front-pair vs rear-pair thrust-axis angle over the climb [deg]")
    A("  morph+trim         : phase in {morph, trim}, i.e. the fold and the pitch auto-trim")
    A("  verdict            : N: 5<=Nre_ss<=15 N | G: grounded_frac>=0.9 | T: tau_ss<0.2 N.m |")
    A("                       D: dx>1.5 m | A: 80<=ax_min and ax_max<=100 deg")
    A("")

    # ---- table 1: climb segment
    A("(a) CLIMB SEGMENT (phase == climb)")
    hdr = ["slope", "dx", "grounded", "nw_min", "tau_ss", "Lfront", "Lrear",
           "Nre_ss", "Nre_min", "ax_min", "ax_max", "pit_min", "pit_max", "vx_ss"]
    unt = ["[deg]", "[m]", "[-]", "of 4", "[N.m]", "[N]", "[N]",
           "[N]", "[N]", "[deg]", "[deg]", "[deg]", "[deg]", "[m/s]"]
    rows = []
    for r in records:
        m = r["metrics"]
        rows.append([
            _num(r["slope"], "%.0f"), _num(m["dx"], "%.3f"), _num(m["grounded_frac"], "%.3f"),
            _int(m["n_wheels_min"]), _num(m["tau_ss"], "%.3f"),
            _num(m["load_front"], "%.2f"), _num(m["load_rear"], "%.2f"),
            _num(m["Nre_ss"], "%.2f"), _num(m["Nre_min"], "%.2f"),
            _num(m["ax_min"], "%.2f"), _num(m["ax_max"], "%.2f"),
            _num(m["pitch_min"], "%.2f"), _num(m["pitch_max"], "%.2f"),
            _num(m["vx_ss"], "%.3f")])
    L.extend(table(hdr, unt, rows))
    A("")

    # ---- table 2: morph + trim and verdicts
    A("(b) MORPH + TRIM SEGMENT and (c) VERDICT PER SLOPE")
    hdr2 = ["slope", "vx_min", "nw_min", "|tau|max",
            "N 5-15", "gnd>=0.9", "tau<0.2", "dx>1.5", "80<=ax<=100", "verdict"]
    unt2 = ["[deg]", "[m/s]", "of 4", "[N.m]", "[N]", "[-]", "[N.m]", "[m]", "[deg]", ""]
    rows2 = []
    for r in records:
        m, v = r["metrics"], r["verdict"]
        rows2.append([
            _num(r["slope"], "%.0f"), _num(m["mt_vx_min"], "%.3f"), _int(m["mt_nw_min"]),
            _num(m["mt_tau_max"], "%.3f"),
            "PASS" if v["N"] else "FAIL", "PASS" if v["G"] else "FAIL",
            "PASS" if v["T"] else "FAIL", "PASS" if v["D"] else "FAIL",
            "PASS" if v["A"] else "FAIL", verdict_text(v)])
    L.extend(table(hdr2, unt2, rows2))
    A("")

    # ---- table 3: windows and consistency
    A("(d) PHASE WINDOWS, DATA INTEGRITY")
    hdr3 = ["slope", "xml", "climb t0", "climb t1", "x0", "x1", "ss t0", "ss t1", "n_ss",
            "n_samp", "abort", "npz vs summary", "wall"]
    unt3 = ["[deg]", "", "[s]", "[s]", "[m]", "[m]", "[s]", "[s]", "", "", "", "max |diff|", "[s]"]
    rows3 = []
    for r in records:
        m = r["metrics"]
        rows3.append([
            _num(r["slope"], "%.0f"), r.get("xml", slope_xml(r["slope"])),
            _num(m["t_climb0"], "%.2f"), _num(m["t_climb1"], "%.2f"),
            _num(m["x_climb0"], "%.2f"), _num(m["x_climb1"], "%.2f"),
            _num(m["t_ss0"], "%.2f"), _num(m["t_ss1"], "%.2f"), _int(m["n_ss"]),
            _int(m["n_samples"]), "YES" if m["aborted"] else "no",
            _num(r.get("consistency", {}).get("worst", float("nan")), "%.5f"),
            _num(r.get("wall_s", float("nan")), "%.1f")])
    L.extend(table(hdr3, unt3, rows3))
    A("")

    # ---- determinism
    A("(e) DETERMINISM CHECK (25 deg run twice)")
    if det is None:
        A("  not run (--no-repeat or single-slope invocation).")
    else:
        a, b = det["a"], det["b"]
        A("  run A          : %s (started %s)" % (a["run_tag"], a["t_start"]))
        A("  run B          : %s (started %s)" % (b["run_tag"], b["t_start"]))
        A("  summary fields : %d/%d identical as stored strings"
          % (det["n_same_summary"], det["n_summary"]))
        A("  time series    : %d/%d arrays bit-identical (sha256 over dtype+shape+bytes)"
          % (det["n_same_arrays"], det["n_arrays"]))
        if det.get("diff_arrays"):
            A("  first differing arrays: " + ", ".join(det["diff_arrays"][:8]))
        if det.get("max_metric_delta") is not None:
            A("  max |delta| over all scalar metrics: %.3e" % det["max_metric_delta"])
        A("  result         : " + ("BIT-IDENTICAL (deterministic)" if det["identical"]
                                   else "NOT bit-identical (non-deterministic)"))
    A("")

    # ---- conclusions
    A("(f) CONCLUSIONS")
    npass = sum(1 for r in records if r["verdict"]["verdict"])
    A("  slopes passing all five criteria: %d/%d" % (npass, len(records)))
    for r in records:
        m, v = r["metrics"], r["verdict"]
        bad = [k for k in ("N", "G", "T", "D", "A") if not v[k]]
        if bad:
            A("  %2.0f deg FAIL on %s" % (r["slope"], ", ".join(bad)))
        else:
            A("  %2.0f deg PASS (Nre_ss %.2f N, grounded %.3f, tau_ss %.3f N.m, dx %.2f m, axis %.2f..%.2f deg)"
              % (r["slope"], m["Nre_ss"], m["grounded_frac"], m["tau_ss"], m["dx"],
                 m["ax_min"], m["ax_max"]))
    finite = [r for r in records if np.isfinite(r["metrics"]["Nre_ss"])]
    if finite:
        lo = min(finite, key=lambda r: r["metrics"]["Nre_ss"])
        hi = max(finite, key=lambda r: r["metrics"]["Nre_ss"])
        A("  rear-pair steady load: min %.2f N at %.0f deg, max %.2f N at %.0f deg (target %.0f N)"
          % (lo["metrics"]["Nre_ss"], lo["slope"], hi["metrics"]["Nre_ss"], hi["slope"], 8.0))
        A("  rear-pair load drop over the climb is bounded below by Nre_min = %.2f N at %.0f deg"
          % (min(finite, key=lambda r: r["metrics"]["Nre_min"])["metrics"]["Nre_min"],
             min(finite, key=lambda r: r["metrics"]["Nre_min"])["slope"]))
        dips = [r for r in records if np.isfinite(r["metrics"]["mt_vx_min"])]
        if dips:
            w = min(dips, key=lambda r: r["metrics"]["mt_vx_min"])
            A("  deepest morph/trim speed dip: vx_min %.3f m/s at %.0f deg (floor contact loss below)"
              % (w["metrics"]["mt_vx_min"], w["slope"]))
        tw = [r for r in records if np.isfinite(r["metrics"]["mt_tau_max"])]
        if tw:
            w = max(tw, key=lambda r: r["metrics"]["mt_tau_max"])
            A("  largest morph/trim wheel torque: |tau| %.3f N.m at %.0f deg (limit 1.0 N.m)"
              % (w["metrics"]["mt_tau_max"], w["slope"]))
    if det is not None and det["identical"]:
        A("  determinism: repeated 25 deg run reproduces every summary field and every time series")
        A("               array bit for bit, so the numbers above are a reproducible baseline.")
    A("")
    A("npz copies (one per run, untouched): " + os.path.relpath(RUNS, HERE) + "/")
    for r in records:
        if r.get("npz_copy"):
            A("  " + r["npz_copy"])
    A("=" * 150)
    return "\n".join(L)


def make_meta(slopes, t_end, n_sim, files, changed, reused):
    import mujoco
    return {"timestamp": now_iso(), "host": socket.gethostname(),
            "python": platform.python_version(), "mujoco": mujoco.__version__,
            "numpy": np.__version__, "git": git_info(), "self": file_sig(__file__),
            "files": files, "slopes": slopes, "t_end": t_end, "n_sim": n_sim,
            "max_runs": MAX_RUNS, "changed": changed, "reused": reused}


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="strict baseline for the split-mode slope-climb controller")
    ap.add_argument("--slopes", type=float, nargs="+", default=list(DEFAULT_SLOPES),
                    help="slope angles in degrees (default 15 20 25 30 35)")
    ap.add_argument("--t-end", type=float, default=DEFAULT_T_END, help="simulation horizon per run [s]")
    ap.add_argument("--repeat", type=float, default=25.0,
                    help="slope to run twice for the determinism check (default 25)")
    ap.add_argument("--no-repeat", action="store_true", help="skip the determinism repeat run")
    ap.add_argument("--repeat-n", type=int, default=2, help="how many times the repeat slope is run")
    ap.add_argument("--out", default=REPORT, help="report path (default out/ctrl_baseline.txt)")
    ap.add_argument("--json", default=JSONOUT, help="JSON path (default out/ctrl_baseline.json)")
    ap.add_argument("--max-runs", type=int, default=MAX_RUNS, help="hard demo-run budget")
    ap.add_argument("--resume", action="store_true",
                    help="reuse runs from out/ctrl_baseline_runs/manifest.json when the signature matches")
    ap.add_argument("--analyze", nargs="+", metavar="NPZ",
                    help="do not simulate: analyze existing demo_split.npz files and print the tables")
    ap.add_argument("--tag", default=None, help="label for the run file names")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    # ---- analyze-only mode (no simulation, no report file)
    if args.analyze:
        recs = []
        for i, p in enumerate(args.analyze):
            p = p if os.path.isabs(p) else os.path.join(HERE, p)
            d = read_npz(p)
            summ = summary_num(summary_pairs(d.get("summary")))
            slope = float(summ.get("slope_deg", float("nan")))
            m = metrics(d)
            rec = {"slope": slope, "metrics": m, "verdict": verdicts(m),
                   "consistency": dict(zip(("abs_diff", "worst"), consistency(m, summ))),
                   "summary_str": {}, "wall_s": float("nan"), "npz_copy": p}
            rec["consistency"] = {"abs_diff": rec["consistency"]["abs_diff"],
                                  "worst": rec["consistency"]["worst"]}
            recs.append(rec)
        meta = make_meta([r["slope"] for r in recs], args.t_end, 0,
                         [file_sig(f) for f in WATCH_FILES], False, 0)
        print(build_report(recs, None, meta))
        return 0

    # ---- provenance before importing the controller
    sig_before = {f: file_sig(f) for f in WATCH_FILES}
    import demo_split

    tag = args.tag or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(RUNS, exist_ok=True)
    manifest_path = os.path.join(RUNS, "manifest.json")

    reused_records = {}
    if args.resume and os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r") as f:
                old = json.load(f)
            if (old.get("signature") == {k: v.get("sha256") for k, v in sig_before.items()}
                    and abs(float(old.get("t_end", -1)) - args.t_end) < 1e-9):
                for r in old.get("runs", []):
                    reused_records[(float(r["slope"]), r["run_tag"])] = r
                print("resume: %d cached run(s) available" % len(reused_records))
        except Exception as exc:
            print("resume: ignored manifest (%s)" % exc)

    records = []
    n_sim = 0
    for k, slope in enumerate(args.slopes):
        t_run_tag = "%s_s%02d" % (tag, int(round(slope)))
        rec = reused_records.get((float(slope), t_run_tag))
        if rec is not None and rec.get("npz_copy") and os.path.exists(os.path.join(HERE, rec["npz_copy"])):
            print("[reuse] %2.0f deg  (%s)" % (slope, rec["npz_copy"]))
            rec["xml"] = slope_xml(slope)
            records.append(rec)
            continue
        if n_sim >= args.max_runs:
            raise SystemExit("run budget of %d reached; aborting" % args.max_runs)
        print("[run %d] %2.0f deg ..." % (n_sim + 1, slope), flush=True)
        rec = run_one(demo_split, slope, t_run_tag, args.t_end, n_sim)
        rec["xml"] = slope_xml(slope)
        n_sim += 1
        print("        wall %.1f s  dx %.3f  Nre_ss %.2f  tau_ss %.3f  verdict %s"
              % (rec["wall_s"], rec["metrics"]["dx"], rec["metrics"]["Nre_ss"],
                 rec["metrics"]["tau_ss"], "PASS" if rec["verdict"]["verdict"] else "FAIL"), flush=True)
        records.append(rec)
        with open(manifest_path, "w") as f:
            json.dump({"signature": {kk: vv.get("sha256") for kk, vv in sig_before.items()},
                       "t_end": args.t_end, "tag": tag, "runs": records}, f, indent=1, default=str)

    # ---- determinism: repeat the 25 deg slope
    det = None
    base = [r for r in records if abs(r["slope"] - args.repeat) < 1e-9]
    if not args.no_repeat and base:
        reps = []
        for j in range(1, max(1, args.repeat_n)):
            if n_sim >= args.max_runs:
                print("run budget reached, determinism repeat skipped")
                break
            t_run_tag = "%s_r%02d" % (tag, j + 1)
            print("[repeat %d] %2.0f deg (determinism) ..." % (j + 1, args.repeat), flush=True)
            rec = run_one(demo_split, args.repeat, t_run_tag, args.t_end, n_sim)
            rec["xml"] = slope_xml(args.repeat)
            n_sim += 1
            print("        wall %.1f s  dx %.3f  Nre_ss %.2f"
                  % (rec["wall_s"], rec["metrics"]["dx"], rec["metrics"]["Nre_ss"]), flush=True)
            reps.append(rec)
            records.append(rec)
            with open(manifest_path, "w") as f:
                json.dump({"signature": {kk: vv.get("sha256") for kk, vv in sig_before.items()},
                           "t_end": args.t_end, "tag": tag, "runs": records}, f, indent=1, default=str)
        if reps:
            a, b = base[0], reps[0]
            fields = sorted(set(a["summary_str"]) | set(b["summary_str"]))
            same_sum = [f for f in fields if a["summary_str"].get(f) == b["summary_str"].get(f)]
            keys = sorted(set(a["npz_arrays_sha256"]) | set(b["npz_arrays_sha256"]))
            same_arr = [k for k in keys if a["npz_arrays_sha256"].get(k) == b["npz_arrays_sha256"].get(k)]
            diff_arr = [k for k in keys if k not in same_arr]
            md = 0.0
            for kk, vv in a["metrics"].items():
                if isinstance(vv, bool) or vv is None:
                    continue
                wv = b["metrics"].get(kk)
                if isinstance(vv, (int, float)) and isinstance(wv, (int, float)):
                    md = max(md, abs(float(vv) - float(wv)))
            det = {"a": a, "b": b, "n_summary": len(fields), "n_same_summary": len(same_sum),
                   "n_arrays": len(keys), "n_same_arrays": len(same_arr),
                   "diff_arrays": diff_arr, "max_metric_delta": md,
                   "identical": (len(same_sum) == len(fields) and not diff_arr)}
            print("determinism: summary %d/%d identical, arrays %d/%d identical -> %s"
                  % (len(same_sum), len(fields), len(same_arr), len(keys),
                     "BIT-IDENTICAL" if det["identical"] else "DIFFERENT"), flush=True)

    sig_after = {f: file_sig(f) for f in WATCH_FILES}
    changed = any(sig_before[f].get("sha256") != sig_after[f].get("sha256") for f in WATCH_FILES)

    files = [sig_before[f] for f in WATCH_FILES]
    for s in sorted(set(slope_xml(r["slope"]) for r in records)):
        files.append(file_sig(s))
    meta = make_meta(args.slopes, args.t_end, n_sim, files, changed,
                     sum(1 for r in records if r.get("notes") and "in-memory" in " ".join(r["notes"])))
    text = build_report(records, det, meta)

    with open(args.out, "w") as f:
        f.write(text + "\n")
    payload = {"meta": {k: v for k, v in meta.items() if k not in ("files",)},
               "files": files,
               "runs": [{k: v for k, v in r.items() if k not in ("npz_arrays_sha256", "summary_str")}
                        for r in records],
               "determinism": None if det is None else {
                   "a": det["a"]["run_tag"], "b": det["b"]["run_tag"],
                   "n_summary": det["n_summary"], "n_same_summary": det["n_same_summary"],
                   "n_arrays": det["n_arrays"], "n_same_arrays": det["n_same_arrays"],
                   "diff_arrays": det["diff_arrays"], "max_metric_delta": det["max_metric_delta"],
                   "identical": det["identical"]}}
    with open(args.json, "w") as f:
        json.dump(payload, f, indent=1, default=str)
    print(text)
    print("")
    print("wrote %s" % args.out)
    print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
