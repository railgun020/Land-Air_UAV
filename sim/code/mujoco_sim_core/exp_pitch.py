"""Open-loop identification of the split-mode pitch channel.

Restores the plant state from out/demo_split.npz at the moment the rear pair is
airborne, freezes every other loop, then steps a single input (rear thrust,
front thrust or wheel torque) and prints the body-pitch response.

Usage: ~/项目/机器人/atmo_simv/bin/python exp_pitch.py [--t 10.6] [--what ur|uf|tau] [--amp 0.05]
"""
import os
import sys
import argparse
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import demo_split as D

OUT = os.path.join(HERE, "out")


def load_state(t_target, slope=25.0):
    z = np.load(os.path.join(OUT, "demo_split.npz"), allow_pickle=True)
    tt = z["t"]
    i = int(np.argmin(np.abs(tt - t_target)))
    return z, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=10.6)
    ap.add_argument("--what", default="ur")
    ap.add_argument("--amp", type=float, default=0.05)
    ap.add_argument("--slope", type=float, default=25.0)
    ap.add_argument("--dur", type=float, default=2.5)
    ap.add_argument("--delay", type=float, default=0.5)
    args = ap.parse_args()

    z, i = load_state(args.t, args.slope)
    S = D.SplitSim(args.slope)
    mujoco.mj_resetData(S.M, S.D)
    S.D.qpos[:] = z["qpos"][i]
    S.D.qvel[:] = z["qvel"][i] if "qvel" in z else 0.0
    mujoco.mj_forward(S.M, S.D)

    uR0 = float(z["u"][i][list(D.REAR)].mean())
    uF0 = float(z["u"][i][list(D.FRONT)].mean())
    tau0 = float(z["tau"][i])
    armF = float(z["arm_d"][i][0])
    armR = float(z["arm_d"][i][2])
    print("restore t=%.2f  pitch=%.2f  uR=%.3f uF=%.3f tau=%.3f  armF=%.1f armR=%.1f"
          % (z["t"][i], z["pitch"][i], uR0, uF0, tau0,
             np.rad2deg(armF), np.rad2deg(armR)))

    u = np.zeros(4)
    u[list(D.REAR)] = uR0
    u[list(D.FRONT)] = uF0
    t = 0.0
    rows = []
    while t < args.dur:
        uu = u.copy()
        if t >= args.delay:
            if args.what == "ur":
                uu[list(D.REAR)] += args.amp
            elif args.what == "uf":
                uu[list(D.FRONT)] += args.amp
        tau = tau0 + (args.amp if (args.what == "tau" and t >= args.delay) else 0.0)
        S.step(uu, armF, armR, tau, True)
        st = S.state()
        loads = S.wheel_loads()
        rows.append((t, st["pitch"], st["pitch_rate"], st["vx"],
                     float(loads[list(D.FRONT)].sum()), float(loads[list(D.REAR)].sum())))
        t += D.DT
    print("   t   pitch   rate    vx     Nf     Nr")
    for k in range(0, len(rows), 2):
        r = rows[k]
        print("%5.2f %7.2f %7.1f %6.3f %6.1f %6.1f" % r)


if __name__ == "__main__":
    main()
