"""Plain-text scan of the split-mode slope climb (25 and 35 deg).

Runs demo_split.run() with optional module-constant overrides and prints, per
slope: pitch_min/max/std, grounded fraction, N_rear mean/max, N_front, tau_ss,
dx, thrust-axis angle, uR/uF.  Two windows are reported:

    climb     all rows of the climb phase (includes the thrust ramp while the
              rear pair is still on the ramp)
    airborne  rows after the rear pair has left the ramp (the regime the
              acceptance numbers are about)

ASCII only, no plots.  Nothing here changes demo_split.py defaults.

Usage:
  ~/项目/机器人/atmo_simv/bin/python scan_pitch.py                     # 25 and 35 deg, defaults
  ~/项目/机器人/atmo_simv/bin/python scan_pitch.py --set KP_ATT=0.6 KD_ATT=0.22
  ~/项目/机器人/atmo_simv/bin/python scan_pitch.py --sweep kp,kd,ki=0.55:0.8:0.1 ...
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import demo_split as D

OUT = os.path.join(HERE, "out")


def apply_overrides(params):
    old = {}
    for k, v in params.items():
        if not hasattr(D, k):
            raise SystemExit("no such constant in demo_split: %s" % k)
        old[k] = getattr(D, k)
        setattr(D, k, float(v))
    return old


def window(d, summary, airborne):
    cl = d["phase"] == "climb"
    if airborne:
        arr = d["t_off"][cl]
        arr = arr[arr >= 0.0]
        if arr.size == 0 or summary["t_climb"] is None:
            return np.zeros_like(cl)
        toff = float(arr[0])
        return cl & (d["t"] >= summary["t_climb"] + toff + 0.2)
    return cl


def stats(d, summary, airborne):
    m = window(d, summary, airborne)
    if not m.any():
        return None
    s = {}
    p = d["pitch"][m]
    tref = float(d["th_ref"][d["phase"] == "climb"][0])
    s["n"] = int(np.sum(m))
    s["pitch_min"] = float(np.min(p))
    s["pitch_max"] = float(np.max(p))
    s["pitch_std"] = float(np.std(p))
    s["pitch_dev"] = float(np.max(np.abs(p - tref)))
    s["th_ref"] = tref
    s["grounded"] = float(np.mean(d["n_load"][m] >= 3))
    s["n_rear_mean"] = float(np.mean(d["n_r"][m]))
    s["n_rear_max"] = float(np.max(d["n_r"][m]))
    s["n_front_mean"] = float(np.mean(d["n_f"][m]))
    s["tau_ss"] = float(np.mean(np.abs(d["tau"][m])))
    s["dx"] = float(d["x"][m][-1] - d["x"][m][0])
    s["axis"] = float(np.mean(d["ang_fr"][m]))
    s["uR"] = float(np.mean(d["u_r"][m]))
    s["uF"] = float(np.mean(d["u_f"][m]))
    s["vx"] = float(np.mean(d["vx"][m]))
    s["roll_max"] = float(np.max(np.abs(d["roll"][m])))
    s["pitch_dip"] = float(np.min(p))
    return s


FMT = ("  %-9s pitch %6.2f .. %6.2f  std %5.2f  |dev|max %5.2f (ref %6.2f)"
       "  grounded %5.3f  Nrear %5.2f/%5.2f  Nfront %6.2f  tau %5.3f"
       "  dx %5.2f  axis %6.2f  uR %5.3f  uF %5.3f  vx %5.2f  roll %4.2f")


def show(slope, summary, d, tag=""):
    print("slope %2.0f deg  dx_total %5.2f  grounded_total %5.3f  aborted %s %s"
          % (slope, summary["climb_dx"], summary["grounded_frac"] or 0.0,
             summary["aborted"], tag))
    for air, name in ((False, "climb"), (True, "airborne")):
        s = stats(d, summary, air)
        if s is None:
            print("  %-9s (no rows)" % name)
            continue
        print(FMT % (name, s["pitch_min"], s["pitch_max"], s["pitch_std"], s["pitch_dev"],
                     s["th_ref"], s["grounded"], s["n_rear_mean"], s["n_rear_max"],
                     s["n_front_mean"], s["tau_ss"], s["dx"], s["axis"], s["uR"], s["uF"],
                     s["vx"], s["roll_max"]))
    return d, summary


def run_one(slope, params, verbose=False, save=None):
    old = apply_overrides(params)
    try:
        d, summary, snaps, frames = D.run(slope, verbose=verbose, t_end=24.0)
    finally:
        for k, v in old.items():
            setattr(D, k, v)
    if save:
        np.savez(save, **d)
    return d, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slopes", type=float, nargs="*", default=[25.0, 35.0])
    ap.add_argument("--set", nargs="*", default=[],
                    help="constant=value overrides, e.g. KP_ATT=0.6")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", default="", help="prefix for per-slope npz dumps")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    params = {}
    for kv in args.set:
        k, v = kv.split("=")
        params[k.strip()] = float(v)

    print("overrides:", params if params else "(none)  [demo_split.py defaults]")
    for sl in args.slopes:
        save = ("%s_%d.npz" % (args.save, round(sl))) if args.save else None
        d, summary = run_one(sl, params, args.verbose, save)
        show(sl, summary, d, args.tag)
        print("")


if __name__ == "__main__":
    main()
