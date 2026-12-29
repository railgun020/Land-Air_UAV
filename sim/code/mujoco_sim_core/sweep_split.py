"""Extra static sweep: wheel loads vs thrust allocation in the split pose on a slope.

Appends to check_split.py:  python check_split.py --sweep
"""
import numpy as np
import mujoco
import build_split as B
from check_split import load, reset, settle, wheel_loads, NAMES


def split_pose_model(deg):
    fn = "atmo_split_slope.xml" if deg == 25.0 else "atmo_split_slope%d.xml" % round(deg)
    return load(fn)


def hold(m, d, u, front, rear, t=3.0):
    """Settle with the thrust on while a speed PI brakes the wheels (as in demo_split)."""
    KT = 28.15
    tau_i = 0.0
    dt = 0.02
    nsub = int(round(dt / m.opt.timestep))
    aid_arm = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "servo" + n) for n in NAMES]
    aid_whl = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "drive" + n) for n in NAMES]
    rot = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rotor" + n) for n in NAMES]
    for _ in range(int(t / dt)):
        tau_i = float(np.clip(tau_i + 3.0 * (0.0 - d.qvel[0]) * dt, -1.2, 1.2))
        tau = float(np.clip(6.0 * (0.0 - d.qvel[0]) + tau_i, -2.2, 2.2))
        for i, n in enumerate(NAMES):
            d.ctrl[aid_arm[i]] = front if n[0] == "F" else rear
            d.ctrl[aid_whl[i]] = tau
            R = d.xmat[rot[i]].reshape(3, 3)
            d.xfrc_applied[rot[i], 0:3] = R[:, 2] * KT * u[i]
        for _ in range(nsub):
            mujoco.mj_step(m, d)


def sweep(deg=25.0):
    m = split_pose_model(deg)
    d = mujoco.MjData(m)
    gam = np.deg2rad(33.0)
    print("slope %.0f deg, split pose front %.0f / rear %.0f" % (deg, 33 + 90, 33))
    print(" u_front u_rear |  N_FL  N_FR  N_RL  N_RR | N_front N_rear  pitch   vx")
    for uf in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        for ur in (0.00, 0.08, 0.12, 0.16, 0.20):
            reset(m, d, 2.6, 0.0, 0.65, gam, {"FL": gam + np.pi / 2, "FR": gam + np.pi / 2,
                                              "RL": gam, "RR": gam})
            hold(m, d, np.zeros(4), gam + np.pi / 2, gam, 1.0)   # settle with the wheels braked
            u = np.array([uf, uf, ur, ur])
            hold(m, d, u, gam + np.pi / 2, gam, 2.5)
            ld = wheel_loads(m, d)
            R = np.zeros(9); mujoco.mju_quat2Mat(R, d.qpos[3:7]); R = R.reshape(3, 3)
            pitch = np.rad2deg(np.arcsin(np.clip(R[2, 0], -1, 1)))
            print("   %.2f   %.2f   | %5.1f %5.1f %5.1f %5.1f |  %5.1f   %5.1f   %5.1f  %+.2f"
                  % (uf, ur, ld["FL"], ld["FR"], ld["RL"], ld["RR"],
                     ld["FL"] + ld["FR"], ld["RL"] + ld["RR"], pitch, d.qvel[0]), flush=True)


if __name__ == "__main__":
    sweep()
