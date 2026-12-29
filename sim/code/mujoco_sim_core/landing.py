"""ATMO dynamic wheel landing in MuJoCo - official geometry + paper NMPC + ground effect.

Plant  : MuJoCo MJCF built from the official m4.sdf layout (4 tilting arms, 4 rotors,
         4 wheels with real contact/friction), arms held by stiff position actuators
         (the real mechanism is self-locking).
Control: the paper's NMPC (sim/nmpc2.py), alpha-scheduled Q1/Q2, tilt kinematics,
         state machine from sim/mission.py, ground effect from sim/ge.py applied
         as a thrust multiplier of each rotor (world-frame force, rotor axis).

Usage: ~/项目/机器人/atmo_simv/bin/python landing.py --ge on|off|both [--verbose] [--t-end 14]
"""
import os, sys, argparse
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import atmo_model as A
import mission as MS
import ge
from nmpc2 import NMPC
from mission import Mission
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = A.params_
KT, M_, G_ = P["kT"], P["m"], P["g"]
UH = M_ * G_ / (4 * KT)
K_CAL = 1.42   # effective-thrust calibration: MJCF geometry vs the paper-identified kT
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

MODEL = mujoco.MjModel.from_xml_path(os.path.join(HERE, "atmo.xml"))
D = mujoco.MjData(MODEL)
B = lambda n: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, n)
JN = lambda n: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, n)
ROT = [B("rotor%d" % i) for i in range(4)]
JL, JR = JN("armL"), JN("armR")

# resting base height vs tilt (measured from the MJCF geometry, metres above ground)
ZREST = np.array([[0.00, -0.0039], [0.30, 0.0266], [0.60, 0.0528],
                  [0.90, 0.0790], [1.20, 0.1050], [1.50, 0.1310]])

ZREST = np.array([[0.000,-0.0039],[0.200,0.0245],[0.400,0.0483],[0.600,0.0665],[0.800,0.0782],[1.000,0.0830],[1.200,0.0807],[1.400,0.0709],[1.480,0.0658]])
def z_rest(phi):
    return float(np.interp(phi, ZREST[:,0], ZREST[:,1]))


def clearance(z_ned, phi):
    return abs(z_ned) - z_rest(phi)

# the paper's state machine must use the MuJoCo-calibrated clearance
MS.wheel_height = lambda z, phi: float(abs(float(np.ravel([z])[0])) - z_rest(float(phi)))

def reset(alt=2.0, phi=0.0):
    mujoco.mj_resetData(MODEL, D)
    D.qpos[2] = alt
    D.qpos[7], D.qpos[8] = phi, -phi
    D.ctrl[0], D.ctrl[1] = phi, -phi
    mujoco.mj_forward(MODEL, D)

def state_ned():
    p = D.qpos[0:3].copy(); q = D.qpos[3:7].copy()
    v = D.qvel[0:3].copy(); w = D.qvel[3:6].copy()
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    x = np.zeros(12)
    x[0], x[1], x[2] = p[0], -p[1], -p[2]
    x[3], x[4], x[5] = -yaw, -pitch, roll
    x[6], x[7], x[8] = v[0], -v[1], -v[2]
    x[9], x[10], x[11] = w[0], -w[1], -w[2]
    return x

def apply_thrust(u, gain):
    for i, bid in enumerate(ROT):
        R = D.xmat[bid].reshape(3, 3)
        D.xfrc_applied[bid, 0:3] = R[:, 2] * (KT * u[i] * gain)

def set_tilt(phi):
    D.ctrl[0] = -phi
    D.ctrl[1] = phi

def run(ge_on=True, t_end=14.0, verbose=False, tag=None, save_qpos=False):
    tag = tag or ("mujoco_ge" if ge_on else "mujoco_noge")
    reset(alt=2.0, phi=0.0)
    qpos_log = [] if save_qpos else None
    mpc = NMPC(max_iter=60)
    miss = Mission(t_climb=0.0, t_hover=1.0, v_down=0.45, v_fwd=0.35)
    DT_CTRL, DT_PHYS = 0.05, 0.001
    NSUB = int(round(DT_CTRL / DT_PHYS))
    phi = 0.0
    u_prev = np.full(4, UH)
    u = np.full(4, UH)
    t = 0.0
    rows = []
    t_land, impact = None, None
    while t < t_end:
        x = state_ned()
        md = miss.update(x, phi, t, u_prev)
        h = clearance(x[2], phi)
        gain = float(ge.gain(phi, max(h, 0.0))) if ge_on else 1.0
        landed = md["mission_done"]
        if landed and t_land is None:
            t_land, impact = t, float(x[8])
        if not landed:
            phi = float(np.clip(phi + md["tilt_vel"] * P["v_max_absolute"] * DT_CTRL,
                                0.0, P["max_tilt_on_land"]))
            u, ct, st = mpc.solve(x, phi, md["x_ref"], md["u_ref"], md["alpha"])
            u_prev = u
            for _ in range(NSUB):
                set_tilt(phi)
                apply_thrust(u, gain)
                mujoco.mj_step(MODEL, D)
        else:
            u, ct, st = np.zeros(4), 0.0, 0.0
            phi = float(min(phi + P["v_max_absolute"] * DT_CTRL, P["max_tilt_on_land"]))
            D.qvel[:] = 0.0
            D.qpos[2] = z_rest(phi)
            D.qpos[0] += 0.45 * DT_CTRL
            set_tilt(phi)
            mujoco.mj_forward(MODEL, D)
        rows.append(dict(t=t, x=D.qpos[0], y=D.qpos[1], alt=D.qpos[2], z=-D.qpos[2],
                         vx=D.qvel[0], vy=-D.qvel[1], vz=-D.qvel[2], phi=phi,
                         alpha=md["alpha"], ge=gain, h=h, u=np.array(u, float),
                         ct=ct, st=st, near=float(md["near_ground"]),
                         grounded=float(md["grounded"]), done=float(md["mission_done"])))
        if save_qpos:
            qpos_log.append(np.array(D.qpos, float))
        if verbose and len(rows) % 5 == 0:
            print("t=%5.2f alt=%5.2f h=%6.3f vz=%6.2f phi=%5.1f alpha=%4.2f u=%.2f GE=%.2f ct=%5.1fms st=%d"
                  % (t, D.qpos[2], h, -D.qvel[2], np.rad2deg(phi), md["alpha"], np.mean(u), gain, ct * 1e3, int(st)),
                  flush=True)
        if (not np.isfinite(D.qpos).all()) or D.qpos[2] > 8.0:
            print("!! diverged at t=%.2f" % t, flush=True)
            break
        t += DT_CTRL

    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    data = dict(t=d["t"], x=d["x"], y=d["y"], alt=d["alt"], z=d["z"], vx=d["vx"],
                vy=d["vy"], vz=d["vz"], phi=d["phi"], alpha=d["alpha"], ge=d["ge"],
                h=d["h"], u=d["u"], ct=d["ct"], st=d["st"], near=d["near"],
                grounded=d["grounded"], done=d["done"])
    if save_qpos:
        data["qpos"] = np.asarray(qpos_log, float)
        print("[landing] recorded qpos", data["qpos"].shape, flush=True)
    np.savez(os.path.join(OUT, "landing_%s.npz" % tag), **data)
    summary = dict(tag=tag, ge_on=ge_on, t_land=t_land, impact_vz=impact,
                   max_tilt_deg=float(np.rad2deg(data["phi"]).max()),
                   mean_ct_ms=float(np.nanmean(data["ct"]) * 1e3),
                   failed_frac=float(np.mean(data["st"] > 0)),
                   final_x=float(data["x"][-1]), final_alt=float(data["alt"][-1]))
    return data, summary

def plot(data, summary, path, title):
    t = data["t"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    a = ax[0, 0]
    sc = a.scatter(data["x"], data["alt"], c=np.rad2deg(data["phi"]), s=8, cmap="viridis")
    a.plot(data["x"], data["alt"], "-", color="0.7", lw=1)
    a.axhline(0, color="k", lw=1.2)
    a.set_xlabel("x [m]"); a.set_ylabel("altitude [m]"); a.set_title("landing path (colour = tilt)")
    plt.colorbar(sc, ax=a, label="phi [deg]")
    a = ax[0, 1]
    a.plot(t, np.rad2deg(data["phi"]), label="tilt phi")
    a.plot(t, np.rad2deg(np.arccos(np.clip(data["alpha"], -1, 1))), label="acos(alpha)")
    a.axhline(50, color="r", ls=":", label="50 deg flight limit")
    a.set_xlabel("t [s]"); a.set_ylabel("[deg]"); a.legend(fontsize=7)
    a.set_title("morphing & cost blending")
    a = ax[1, 0]
    a.plot(t, data["vz"], label="vz (down +)")
    a.plot(t, data["ge"], label="ground-effect ratio")
    a.set_xlabel("t [s]"); a.legend(fontsize=7); a.set_title("vertical speed & ground effect")
    a = ax[1, 1]
    for i in range(4):
        a.plot(t, data["u"][:, i], lw=1.1, label="u%d" % (i + 1))
    a.set_ylim(-0.02, 1.05); a.set_xlabel("t [s]"); a.set_ylabel("normalized thrust")
    a.legend(fontsize=7); a.set_title("thruster commands")
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=140)
    print("wrote", path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ge", default="on", choices=["on", "off", "both"])
    ap.add_argument("--t-end", type=float, default=14.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--save-qpos", action="store_true",
                    help="also store per-control-step qpos in the npz (default off)")
    args = ap.parse_args()
    save_qpos = args.save_qpos or os.environ.get("ATMO_RECORD_QPOS", "0").lower() in ("1", "true", "yes", "on")
    if args.ge in ("on", "both"):
        d, s = run(True, args.t_end, args.verbose, save_qpos=save_qpos)
        print("GE-ON  summary:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
        plot(d, s, os.path.join(OUT, "landing_ge.png"), "MuJoCo + paper MPC - ground effect ON")
    if args.ge in ("off", "both"):
        d2, s2 = run(False, args.t_end, args.verbose, save_qpos=save_qpos)
        print("GE-OFF summary:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s2.items()})
        plot(d2, s2, os.path.join(OUT, "landing_noge.png"), "MuJoCo + paper MPC - ground effect OFF")
