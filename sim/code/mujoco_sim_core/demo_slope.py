"""Demo 3 (paper Fig. 6d, Supplementary Video 5): dynamic wheel landing on a 25 deg slope,
then continue driving up the slope.

Run:  ~/项目/机器人/atmo_simv/bin/python demo_slope.py --verbose
"""
import os, sys, argparse
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import atmo_model as A
import mission as MS
from nmpc2 import NMPC
from mission import Mission
import ge

P = A.params_
KT, M_, G_ = P["kT"], P["m"], P["g"]
UH = M_ * G_ / (4 * KT)
DT, SUB = 0.05, 20
SLOPE = float(np.tan(np.deg2rad(25.0)))
X0, X1, Z0 = 1.697, 5.503, 0.952      # ramp x-range and surface intercept (measured from the MJCF)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

MODEL = mujoco.MjModel.from_xml_path(os.path.join(HERE, "atmo_slope.xml"))
D = mujoco.MjData(MODEL)
ROT = [mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "rotor%d" % i) for i in range(4)]
ZREST = np.array([[0.000, -0.0039], [0.200, 0.0245], [0.400, 0.0483], [0.600, 0.0665],
                  [0.800, 0.0782], [1.000, 0.0830], [1.200, 0.0807], [1.400, 0.0709],
                  [1.480, 0.0658]])

def z_rest(phi):
    return float(np.interp(phi, ZREST[:, 0], ZREST[:, 1]))

def ground_z(x):
    if x < X0 or x > X1:
        return 0.0
    return float(Z0 + SLOPE * (x - 3.579))

XH = {"x": -1.2}
def clearance(x_ned):
    return float(abs(x_ned[2]) - ground_z(XH["x"]) - z_rest(PHI[0]))

MS.wheel_height = lambda z, phi: float(abs(float(np.ravel([z])[0])) - ground_z(XH["x"]) - z_rest(float(np.ravel([phi])[0])))
PHI = [0.0]

def reset(x=-2.0, z=2.0, phi=0.0):
    mujoco.mj_resetData(MODEL, D)
    D.qpos[0] = x
    D.qpos[2] = z
    D.ctrl[0] = -phi
    D.ctrl[1] = phi
    mujoco.mj_forward(MODEL, D)

def settilt(phi):
    D.ctrl[0] = -phi
    D.ctrl[1] = phi

def state_ned():
    p = D.qpos[0:3].copy()
    q = D.qpos[3:7].copy()
    v = D.qvel[0:3].copy()
    w = D.qvel[3:6].copy()
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    x = np.zeros(12)
    x[0], x[1], x[2] = p[0], -p[1], -p[2]
    x[3], x[4], x[5] = -yaw, -pitch, roll
    x[6], x[7], x[8] = v[0], -v[1], -v[2]
    x[9], x[10], x[11] = w[0], -w[1], -w[2]
    return x

def apply(u, gain):
    for i, b in enumerate(ROT):
        R = D.xmat[b].reshape(3, 3)
        D.xfrc_applied[b, 0:3] = R[:, 2] * (KT * u[i] * gain)

def wheels(w):
    for i in range(4):
        D.ctrl[2 + i] = w

def step(u, phi, gain, w=0.0):
    settilt(phi)
    apply(u, gain)
    wheels(w)
    for _ in range(SUB):
        mujoco.mj_step(MODEL, D)

def run(verbose=False, t_end=30.0, save_qpos=False):
    reset()
    qpos_log = [] if save_qpos else None
    mpc = NMPC(max_iter=80)
    miss = Mission(t_climb=0.0, t_hover=0.6, v_down=0.45, v_fwd=3.5)
    rows, t, phi = [], 0.0, 0.0
    u = np.zeros(4)
    u_prev = np.zeros(4)
    phase, t_phase, t_land = "approach", 0.0, None
    while t < t_end:
        xn = state_ned()
        XH["x"] = float(D.qpos[0])
        PHI[0] = phi
        if phase == "approach":
            x_ref = np.zeros(12)
            x_ref[0] = xn[0] + 3.5 * DT
            x_ref[2] = xn[2] + 0.45 * DT
            x_ref[6], x_ref[8] = 0.55, 0.45
            alpha = 1.0
            u, ct, st = mpc.solve(xn, phi, x_ref, np.full(4, UH), alpha)
            u_prev = u
            step(u, phi, 1.0, 0.0)
            if float(D.qpos[2]) - ground_z(XH["x"]) < 1.15:
                phase, t_phase = "land", 0.0
                mpc.last = None
        elif phase == "land":
            md = miss.update(xn, phi, t_phase, u_prev)
            gain = ge.gain(phi, max(clearance(xn), 0.0))
            u, ct, st = mpc.solve(xn, phi, md["x_ref"], md["u_ref"], md["alpha"])
            u_prev = u
            phi = float(np.clip(phi + md["tilt_vel"] * P["v_max_absolute"] * DT, 0.0, P["max_tilt_on_land"]))
            step(u, phi, gain, 8.0 if md["near_ground"] else 0.0)
            if md["mission_done"]:
                phase, t_phase, t_land = "drive", 0.0, t
                mpc.last = None
        else:
            u = np.zeros(4)
            phi = min(P["max_tilt_on_land"], phi + P["v_max_absolute"] * DT)
            step(u, phi, 1.0, 9.0)
            if t_phase > 2.5:
                break
        rows.append(dict(t=t, phase=phase, x=float(D.qpos[0]), alt=float(D.qpos[2]),
                         gz=ground_z(XH["x"]), phi=phi, vz=-float(D.qvel[2]),
                         u=float(np.mean(u)), ct=ct, h=clearance(xn)))
        if save_qpos:
            qpos_log.append(np.array(D.qpos, float))
        if verbose and len(rows) % 10 == 0:
            print("t=%5.2f %-8s x=%5.2f alt=%5.2f gz=%5.2f phi=%5.1f u=%.2f"
                  % (t, phase, D.qpos[0], D.qpos[2], ground_z(XH["x"]), np.rad2deg(phi), np.mean(u)), flush=True)
        t += DT
        t_phase += DT
    d = {k: np.array([r[k] for r in rows if not isinstance(r[k], str)]) for k in rows[0] if k != "phase"}
    d["phase"] = np.array([r["phase"] for r in rows])
    if save_qpos:
        d["qpos"] = np.asarray(qpos_log, float)
        print("[demo_slope] recorded qpos", d["qpos"].shape, flush=True)
    np.savez(os.path.join(OUT, "demo_slope.npz"), **d)
    plot(d)
    return d, t_land

def plot(d):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].plot(d["x"], d["alt"], lw=1.4, label="vehicle")
    ax[0].plot(d["x"], d["gz"], "k--", lw=1, label="ground (25 deg slope)")
    ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("altitude [m]")
    ax[0].set_title("landing on a 25 deg slope"); ax[0].legend(fontsize=8)
    ax[1].plot(d["t"], np.rad2deg(d["phi"]), label="tilt phi")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("[deg]"); ax[1].legend(fontsize=8)
    ax[1].set_title("morphing")
    ax[2].plot(d["t"], d["vz"], label="vz (down +)")
    ax[2].set_xlabel("t [s]"); ax[2].set_ylabel("[m/s]"); ax[2].legend(fontsize=8)
    ax[2].set_title("vertical speed")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "demo_slope.png"), dpi=140)
    print("wrote", os.path.join(OUT, "demo_slope.png"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--save-qpos", action="store_true",
                    help="also store per-control-step qpos in the npz (default off)")
    args = ap.parse_args()
    save_qpos = args.save_qpos or os.environ.get("ATMO_RECORD_QPOS", "0").lower() in ("1", "true", "yes", "on")
    d, tl = run(args.verbose, save_qpos=save_qpos)
    print("slope demo: t_land =", None if tl is None else round(tl, 2),
          " final_x =", round(float(d["x"][-1]), 2),
          " final_alt =", round(float(d["alt"][-1]), 3),
          " max_tilt =", round(float(np.rad2deg(d["phi"]).max()), 1))
