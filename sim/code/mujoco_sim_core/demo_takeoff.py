
"""Demo 1 (paper Fig. 6a/b, Supplementary Video 3):
driving -> take-off (drive config) -> flight (morph to quadrotor) ->
descent + morph -> dynamic wheel landing -> continue driving.
"""
import os, sys, argparse
import numpy as np, mujoco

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
DT, SUB, DTP = 0.05, 20, 0.001
PHI_DRIVE = np.deg2rad(56.0)
PHI_TAKEOFF = np.deg2rad(50.0)
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)

MODEL = mujoco.MjModel.from_xml_path(os.path.join(HERE, "atmo.xml"))
D = mujoco.MjData(MODEL)
jid = lambda n: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_JOINT, n)
bid = lambda n: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, n)
aid = lambda n: mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
ROT = [bid("rotor%d" % i) for i in range(4)]
ZREST = np.array([[0.0, -0.004], [0.3, 0.027], [0.6, 0.053],
                  [0.9, 0.079], [1.2, 0.105], [1.5, 0.131], [1.8, 0.157]])


ZREST = np.array([[0.000,-0.0039],[0.200,0.0245],[0.400,0.0483],[0.600,0.0665],[0.800,0.0782],[1.000,0.0830],[1.200,0.0807],[1.400,0.0709],[1.480,0.0658]])
def z_rest(phi):
    return float(np.interp(phi, ZREST[:,0], ZREST[:,1]))



def clearance(xned, phi):
    return abs(float(xned[2])) - z_rest(phi)


MS.wheel_height = lambda z, phi: float(abs(float(np.ravel([z])[0])) - z_rest(float(np.ravel([phi])[0])))


def reset(alt, phi):
    mujoco.mj_resetData(MODEL, D)
    D.qpos[2] = alt
    D.ctrl[0], D.ctrl[1] = phi, -phi
    mujoco.mj_forward(MODEL, D)


def settilt(phi):
    D.ctrl[0] = -phi
    D.ctrl[1] = phi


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


def apply(u, gain):
    for i, b in enumerate(ROT):
        R = D.xmat[b].reshape(3, 3)
        D.xfrc_applied[b, 0:3] = R[:, 2] * (KT * float(u[i]) * gain)


def set_wheels(w):
    for i in range(4):
        a = aid("wheel%d" % i)
        D.ctrl[(2 + i) if a < 0 else a] = w


def step(u, phi, gain, wheels=0.0):
    settilt(phi); apply(u, gain); set_wheels(wheels)
    for _ in range(SUB):
        mujoco.mj_step(MODEL, D)


def run(verbose=False, save_qpos=False):
    reset(z_rest(PHI_DRIVE) + 0.01, PHI_DRIVE)
    qpos_log = [] if save_qpos else None
    for _ in range(200):
        step(np.zeros(4), PHI_DRIVE, 1.0, wheels=0.0)
    mpc = NMPC(max_iter=120)
    miss = Mission(t_climb=0.0, t_hover=0.8, v_down=0.45, v_fwd=0.35)
    rows, t = [], 0.0
    phi = PHI_DRIVE
    u = np.zeros(4); u_prev = np.zeros(4)
    phase = "drive"; t_phase = 0.0; t_air = None; land = None

    def log(phase):
        xn = state_ned()
        rows.append(dict(t=t, phase=phase, x=D.qpos[0], alt=D.qpos[2], vz=-D.qvel[2],
                         phi=phi, u=np.array(u, float), wheels=D.ctrl[2],
                         ge=float(ge.gain(phi, max(clearance(xn, phi), 0.0))),
                         alpha=float(np.cos(phi))))
        if save_qpos:
            qpos_log.append(np.array(D.qpos, float))

    while t < 22.0:
        xn = state_ned()
        alt = D.qpos[2]
        t_phase += DT
        if phase == "drive":
            u = np.zeros(4)
            step(u, phi, 1.0, wheels=8.0)
            if t_phase > 1.2:
                phase, t_phase = "takeoff", 0.0
        elif phase == "takeoff":
            u = np.ones(4)
            phi = max(PHI_TAKEOFF, phi - P["v_max_absolute"] * DT)
            step(u, phi, 1.0, wheels=8.0)
            if alt > 0.55 or t_phase > 2.0:
                phase, t_phase, t_air = "climb", 0.0, t
                mpc.last = None
        elif phase in ("climb", "hover"):
            vz_cmd = -0.55 if phase == "climb" else 0.0
            x_ref = np.zeros(12)
            x_ref[0], x_ref[1], x_ref[2] = xn[0], xn[1], xn[2] + vz_cmd * DT
            x_ref[8] = vz_cmd
            u, ct, st = mpc.solve(xn, phi, x_ref, np.full(4, UH), 1.0)
            u_prev = u
            phi = max(0.0, phi - P["v_max_absolute"] * DT)
            step(u, phi, 1.0, wheels=0.0)
            if phase == "climb" and alt > 1.45:
                phase, t_phase = "hover", 0.0
            elif phase == "hover" and t_phase > 1.0:
                phase, t_phase = "land", 0.0
                mpc.last = None
        elif phase == "land":
            md = miss.update(xn, phi, t_phase, u_prev)
            gain = ge.gain(phi, max(clearance(xn, phi), 0.0))
            u, ct, st = mpc.solve(xn, phi, md["x_ref"], md["u_ref"], md["alpha"])
            u_prev = u
            phi = float(np.clip(phi + md["tilt_vel"] * P["v_max_absolute"] * DT, 0.0, P["max_tilt_on_land"]))
            step(u, phi, gain, wheels=8.0 if md["near_ground"] else 0.0)
            if md["mission_done"]:
                phase, t_phase, land = "drive2", 0.0, t
        else:  # drive2
            u = np.zeros(4)
            phi = min(P["max_tilt_on_land"], phi + P["v_max_absolute"] * DT)
            step(u, phi, 1.0, wheels=8.0)
            if t_phase > 1.5:
                break
        log(phase)
        if verbose and len(rows) % 10 == 0:
            print("t=%5.2f %-7s alt=%5.2f phi=%5.1f u=%.2f x=%5.2f wheels=%5.1f"
                  % (t, phase, D.qpos[2], np.rad2deg(phi), np.mean(u), D.qpos[0], D.ctrl[2]), flush=True)
        if D.qpos[2] > 6 or not np.isfinite(D.qpos).all():
            print("!! diverged at", t); break
        t += DT

    d = {k: np.array([r[k] for r in rows if not isinstance(r[k], str)]) for k in rows[0] if k != "phase"}
    d["phase"] = np.array([r["phase"] for r in rows])
    if save_qpos:
        d["qpos"] = np.asarray(qpos_log, float)
        print("[demo_takeoff] recorded qpos", d["qpos"].shape, flush=True)
    np.savez(os.path.join(OUT, "demo_takeoff.npz"), **d)
    summary = dict(t_air=t_air, t_land=land, max_alt=float(d["alt"].max()),
                   max_tilt_deg=float(np.rad2deg(d["phi"]).max()),
                   dist_x=float(d["x"][-1] - d["x"][0]))
    print("SUMMARY:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()})
    return d, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--save-qpos", action="store_true",
                    help="also store per-control-step qpos in the npz (default off)")
    a = ap.parse_args()
    save_qpos = a.save_qpos or os.environ.get("ATMO_RECORD_QPOS", "0").lower() in ("1", "true", "yes", "on")
    run(a.verbose, save_qpos=save_qpos)