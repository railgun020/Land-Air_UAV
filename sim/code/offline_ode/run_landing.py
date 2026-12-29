"""Closed-loop simulation of the ATMO dynamic wheel landing (paper Fig. 5/6).

Maneuver: velocity-commanded descent, mid-air morphing below 1.2 m,
alpha-scheduled cost blending (Q1 -> Q2), ground-effect-assisted touchdown on the
wheels at ~70 deg, then driving.

  python3 run_landing.py --ge both --verbose
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import atmo_model as A
from plant import Plant
import nmpc2
NMPC2 = nmpc2.NMPC
from mission import Mission

P = A.params_
DT_CTRL, DT_PLANT = 0.05, 0.005
U_HOVER = P["m"] * P["g"] / (4 * P["kT"])
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def run(ge_on=True, t_end=14.0, verbose=False, tag="ge"):
    x0 = np.zeros(12)
    x0[2] = -3.0                                   # start 3 m above ground (NED)
    plant = Plant(x0=x0, phi0=0.0, ge_on=ge_on)
    mpc = NMPC2(max_iter=60)
    miss = Mission(t_climb=1.0, t_hover=1.5, v_down=0.45, v_fwd=0.4)
    u_prev = np.full(4, U_HOVER)
    t, rows, impact, t_land = 0.0, [], None, None

    while t < t_end:
        md = miss.update(plant.x, plant.phi, t, u_prev)
        if md["grounded"] and t_land is None:
            t_land, impact = t, float(plant.x[8])
        if md["mission_done"]:
            plant.mode = "drive"

        if plant.mode == "drive":
            u, ct, st = np.zeros(4), 0.0, 0
            plant.phi = min(plant.phi + md["tilt_vel"] * P["v_max_absolute"] * DT_CTRL,
                            P["max_tilt_on_land"])
            plant.ge_now = 1.0
            plant.drive_step(DT_CTRL, v_cmd=0.8)
        else:
            u, ct, st = mpc.solve(plant.x, plant.phi, md["x_ref"], md["u_ref"], md["alpha"])
            u_prev = u
            for _ in range(int(round(DT_CTRL / DT_PLANT))):
                plant.step(u, md["tilt_vel"], DT_PLANT)

        rows.append(dict(t=t, x=plant.x.copy(), phi=plant.phi, alpha=md["alpha"],
                         h=md["h"], ge=plant.ge_now, u=np.array(u, float), ct=ct, st=st,
                         near=float(md["near_ground"]), grounded=float(md["grounded"]),
                         transition=float(md["in_transition"]),
                         done=float(md["mission_done"])))
        if verbose and len(rows) % 20 == 0:
            print(f"t={t:5.2f}s alt={-plant.x[2]:5.2f}m phi={np.rad2deg(plant.phi):5.1f}deg "
                  f"vz={plant.x[8]:5.2f}m/s alpha={md['alpha']:.2f} u={np.mean(u):.2f} "
                  f"GE={plant.ge_now:.2f} ct={ct*1e3:5.1f}ms", flush=True)
        if plant.x[2] > 0.4 or abs(plant.x[5]) > 1.2:
            print(f"[{tag}] diverged at t={t:.2f}s", flush=True)
            break
        t += DT_CTRL

    X = np.array([r["x"] for r in rows])
    data = dict(t=np.array([r["t"] for r in rows]), x=X[:, 0], y=X[:, 1], alt=-X[:, 2],
                vx=X[:, 6], vy=X[:, 7], vz=X[:, 8], roll=X[:, 5], pitch=X[:, 4], yaw=X[:, 3],
                phi=np.array([r["phi"] for r in rows]), alpha=np.array([r["alpha"] for r in rows]),
                h=np.array([r["h"] for r in rows]), ge=np.array([r["ge"] for r in rows]),
                u=np.array([r["u"] for r in rows]), ct=np.array([r["ct"] for r in rows]),
                st=np.array([r["st"] for r in rows]), near=np.array([r["near"] for r in rows]),
                grounded=np.array([r["grounded"] for r in rows]),
                transition=np.array([r["transition"] for r in rows]),
                done=np.array([r["done"] for r in rows]))
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"landing_{tag}.npz"), **data)
    summ = dict(tag=tag, ge_on=float(ge_on),
                t_land=float("nan") if t_land is None else float(t_land),
                impact_vz=float("nan") if impact is None else float(impact),
                max_tilt_deg=float(np.rad2deg(data["phi"]).max()),
                mean_ct_ms=float(np.nanmean(data["ct"]) * 1e3),
                failed_frac=float(np.mean(data["st"] > 0)),
                final_x=float(data["x"][-1]), final_alt=float(data["alt"][-1]))
    with open(os.path.join(OUT, f"summary_{tag}.txt"), "w") as fh:
        for k, v in summ.items():
            fh.write(f"{k}: {v}\n")
    return data, summ


def plot_run(data, title, path):
    t = data["t"]
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.5))
    a = ax[0, 0]
    sc = a.scatter(data["x"], data["alt"], c=np.rad2deg(data["phi"]), s=7, cmap="viridis")
    a.plot(data["x"], data["alt"], "-", color="0.75", lw=1)
    a.axhline(0.0, color="k", lw=1.2)
    a.set_xlabel("x [m]"); a.set_ylabel("altitude [m]")
    a.set_title("landing path (colour = tilt angle)")
    plt.colorbar(sc, ax=a, label="phi [deg]")
    a = ax[0, 1]
    a.plot(t, np.rad2deg(data["phi"]), label="tilt phi")
    a.plot(t, np.rad2deg(np.arccos(np.clip(data["alpha"], -1, 1))), ":", label="acos(alpha)")
    a.axhline(50, color="r", ls="--", lw=1, label="50 deg flight limit")
    a.set_xlabel("t [s]"); a.set_ylabel("[deg]"); a.legend(fontsize=7)
    a.set_title("morphing and near-ground cost blending")
    a = ax[1, 0]
    a.plot(t, data["vz"], label="vz (down +)")
    a.plot(t, data["vx"], label="vx")
    a.plot(t, data["ge"], label="thrust ratio (GE)")
    a.set_xlabel("t [s]"); a.legend(fontsize=7)
    a.set_title("velocities and ground effect")
    a = ax[1, 1]
    for i in range(4):
        a.plot(t, data["u"][:, i], label=f"u{i+1}")
    a.set_ylim(-0.02, 1.05); a.set_xlabel("t [s]"); a.set_ylabel("normalized thrust")
    a.legend(fontsize=7); a.set_title("thruster commands")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_compare(d1, d2, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for d, lab in ((d1, "ground effect ON"), (d2, "ground effect OFF")):
        ax[0].plot(d["x"], d["alt"], lw=2, label=lab)
        ax[1].plot(d["t"], d["vz"], lw=2, label=lab)
    ax[0].axhline(0, color="k", lw=1); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("altitude [m]")
    ax[0].set_title("landing path"); ax[0].legend(fontsize=8)
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("descent rate [m/s]")
    ax[1].set_title("vertical velocity"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ge", default="on", choices=["on", "off", "both"])
    ap.add_argument("--t-end", type=float, default=14.0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    res = {}
    if args.ge in ("on", "both"):
        d, s = run(True, args.t_end, args.verbose, "ge")
        res["on"] = (d, s)
        print("GE-ON  :", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
        plot_run(d, "ATMO dynamic wheel landing - ground effect ON",
                 os.path.join(OUT, "landing_ge.png"))
    if args.ge in ("off", "both"):
        d, s = run(False, args.t_end, args.verbose, "noge")
        res["off"] = (d, s)
        print("GE-OFF :", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
        plot_run(d, "ATMO dynamic wheel landing - ground effect OFF",
                 os.path.join(OUT, "landing_noge.png"))
    if args.ge == "both":
        plot_compare(res["on"][0], res["off"][0], os.path.join(OUT, "compare_ge.png"))
        print("saved:", os.path.join(OUT, "compare_ge.png"), flush=True)
