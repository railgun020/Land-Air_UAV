"""Static verification of the split-mode model (geometry / contacts / thrust axes).

Checks, without any controller:
  1. flat ground, arms at 0 deg            -> resting height, wheel loads
  2. flat ground, split pose (90/0 deg)    -> body pitch, wheel loads
  3. 25 deg slope, whole drive pose        -> pitch, which wheels carry the load
  4. thrust axes of the 4 rotors in the world frame, front/rear angle

Run: ~/项目/机器人/atmo_simv/bin/python check_split.py
"""
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_split as B

NAMES = [s[0] for s in B.STATIONS]


def load(fn):
    return mujoco.MjModel.from_xml_path(os.path.join(HERE, fn))


def reset(model, data, x, y, z, pitch=0.0, arms=None):
    mujoco.mj_resetData(model, data)
    data.qpos[0], data.qpos[1], data.qpos[2] = x, y, z
    c, s = np.cos(-pitch / 2), np.sin(-pitch / 2)      # nose-up = rotation about -y
    data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6] = c, 0.0, s, 0.0
    if arms is not None:
        for n in NAMES:
            a = arms[n]
            data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm" + n)]] = a
            data.ctrl[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "servo" + n)] = a
    mujoco.mj_forward(model, data)


def settle(model, data, ths=2.0):
    """Settle in place.  The wheels get the same speed-PI brake as demo_split, otherwise
    the (torque-driven, free) wheels let the robot roll down the ramp during the settle."""
    aid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "drive" + n) for n in NAMES]
    dt, tau_i = model.opt.timestep, 0.0
    for _ in range(int(round(ths / dt))):
        tau_i = float(np.clip(tau_i + 3.0 * (0.0 - data.qvel[0]) * dt, -1.2, 1.2))
        tau = float(np.clip(6.0 * (0.0 - data.qvel[0]) + tau_i, -2.2, 2.2))
        for a in aid:
            data.ctrl[a] = tau
        mujoco.mj_step(model, data)


def wheel_loads(model, data):
    """Normal force per wheel geom (contact frame normal), in N."""
    out = {n: 0.0 for n in NAMES}
    out["other"] = 0.0
    gid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel%s_geom" % n) for n in NAMES}
    f = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        mujoco.mj_contactForce(model, data, i, f)
        hit = [n for n, g in gid.items() if g in (c.geom1, c.geom2)]
        if hit:
            out[hit[0]] += f[0]
        else:
            out["other"] += f[0]
    return out


def report(model, data, tag):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, data.qpos[3:7])
    R = R.reshape(3, 3)
    pitch = np.rad2deg(-np.arcsin(np.clip(R[2, 0], -1, 1)))
    roll = np.rad2deg(np.arctan2(R[2, 1], R[2, 2]))
    loads = wheel_loads(model, data)
    axes = {}
    for n in NAMES:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rotor" + n)
        axes[n] = data.xmat[b].reshape(3, 3)[:, 2].copy()
    arm = {n: np.rad2deg(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "arm" + n)]]) for n in NAMES}
    print("\n--- %s ---" % tag)
    print("  base pos   = (%.4f, %.4f, %.4f)" % tuple(data.qpos[0:3]))
    print("  pitch=%.2f deg  roll=%.2f deg" % (pitch, roll))
    print("  arm qpos   = " + "  ".join("%s %6.2f" % (n, arm[n]) for n in NAMES))
    print("  wheel loads= " + "  ".join("%s %5.1f N" % (n, loads[n]) for n in NAMES)
          + ("   other %5.1f N" % loads["other"] if loads["other"] > 1e-3 else ""))
    print("  total load = %.1f N" % sum(loads.values()))
    fl = 0.5 * (axes["FL"] + axes["FR"])
    rl = 0.5 * (axes["RL"] + axes["RR"])
    ang = lambda v: np.rad2deg(np.arccos(np.clip(v[2], -1, 1)))
    print("  thrust axes from vertical: front %s  rear %s" %
          (" ".join("%.1f" % ang(a) for a in (axes["FL"], axes["FR"])),
           " ".join("%.1f" % ang(a) for a in (axes["RL"], axes["RR"]))))
    print("  front thrust dir (world) = (%+.3f %+.3f %+.3f), rear = (%+.3f %+.3f %+.3f)"
          % (tuple(fl) + tuple(rl)))
    print("  angle(front,rear thrust) = %.2f deg ; arm(FL,RL) difference = %.2f deg"
          % (np.rad2deg(np.arccos(np.clip(fl @ rl, -1, 1))), abs(arm["FL"] - arm["RL"])))
    # wheel heights above the drive surface
    print("  wheel centre heights above base: " + " ".join(
        "%s %+.4f" % (n, data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheel" + n)][2]
                      - data.qpos[2]) for n in NAMES))
    return dict(pitch=pitch, loads=loads, axes=axes, arm=arm)


def main():
    flat = load("atmo_split.xml")
    slope = load("atmo_split_slope.xml")

    # 1. flat, arms 0
    d = mujoco.MjData(flat)
    reset(flat, d, 0.0, 0.0, 0.20, 0.0, {n: 0.0 for n in NAMES})
    settle(flat, d)
    report(flat, d, "flat ground, arms 0/0")

    # 2. flat, split pose
    reset(flat, d, 0.0, 0.0, 0.20, 0.0, {"FL": np.pi / 2, "FR": np.pi / 2, "RL": 0.0, "RR": 0.0})
    settle(flat, d)
    report(flat, d, "flat ground, split pose front 90 / rear 0")

    # 3. slope, split pose (drop in with an initial pitch guess)
    sd = mujoco.MjData(slope)
    for pitch_guess in (0.0, 30.0):
        reset(slope, sd, 2.0, 0.0, 0.62, np.deg2rad(33.0),
              {"FL": np.radians(123.0), "FR": np.radians(123.0), "RL": np.radians(33.0),
               "RR": np.radians(33.0)})
        settle(slope, sd)
        report(slope, sd, "25 deg slope, split pose front 123 / rear 33 (guessed pitch 33)")

    # 4. what front angle keeps the body aligned with the slope, rear 0
    print("\nSurvey: rear arm = 0, sweep the front arm on the slope")
    for fa in (60, 75, 90, 100, 110, 123):
        reset(slope, sd, 2.0, 0.0, 0.62, np.deg2rad(30.0),
              {"FL": np.radians(fa), "FR": np.radians(fa), "RL": 0.0, "RR": 0.0})
        settle(slope, sd)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, sd.qpos[3:7]); R = R.reshape(3, 3)
        pitch = np.rad2deg(-np.arcsin(np.clip(R[2, 0], -1, 1)))
        loads = wheel_loads(slope, sd)
        print("  front %5.1f deg -> pitch %6.2f deg, loads F %5.1f  R %5.1f, x=%.3f z=%.3f"
              % (fa, pitch, loads["FL"] + loads["FR"], loads["RL"] + loads["RR"],
                 sd.qpos[0], sd.qpos[2]))


if __name__ == "__main__":
    main()
