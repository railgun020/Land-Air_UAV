"""Complete flight mission for the split ATMO airframe (MuJoCo).

Mission
    settle -> drive -> brake -> vertical take-off -> hover -> forward cruise
    -> hover -> return -> hover -> gentle landing -> settle -> drive away

The point of this demo is the *whole* flight envelope on the four-arm split
airframe: wheel contact before/after flight, four rotors lifting the same
airframe, a coordinated forward cruise, and a controlled touchdown.  The split
slope-climb behaviour stays in demo_split.py; this file only adds the flight
half that was missing from the earlier recording (the old two-arm take-off
recording ended in a hard landing and broken wheel/arm geometry).

Usage
    ~/项目/机器人/atmo_simv/bin/python demo_flight_split.py --verbose
    ~/项目/机器人/atmo_simv/bin/python demo_flight_split.py --save-qpos
"""
import os
import sys
import argparse
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flight_ctrl import FlightCtrl, KT, G

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

DT, SUB = 0.02, 20
MODEL = "atmo_split_slope.xml"


def smooth(a):
    a = np.clip(float(a), 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def dsmooth(a):
    a = np.clip(float(a), 0.0, 1.0)
    return 6.0 * a * (1.0 - a)


def ddsmooth(a):
    a = np.clip(float(a), 0.0, 1.0)
    return 6.0 - 12.0 * a


def cubic(p0, p1, T, t):
    """Cubic smoothstep from p0 to p1 over T seconds; returns p, v, a."""
    u = np.clip(t / max(T, 1e-9), 0.0, 1.0)
    d = np.asarray(p1, float) - np.asarray(p0, float)
    return (np.asarray(p0, float) + d * smooth(u),
            d * dsmooth(u) / max(T, 1e-9),
            d * ddsmooth(u) / max(T, 1e-9) ** 2)


class Mission:
    def __init__(self, model, data):
        self.M, self.D = model, data
        self.ctrl = FlightCtrl(model, data)
        self.base = self.ctrl.base
        self.whl = self.ctrl.whl_act
        self.arm = self.ctrl.arm_act
        self.names = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheel" + n)
                      for n in ("FL", "FR", "RL", "RR")]
        self.wheel_gid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                            "wheel%s_geom" % n)
                          for n in ("FL", "FR", "RL", "RR")]

    def contacts(self):
        n = 0
        for c in self.D.contact[:self.D.ncon]:
            if c.geom1 in self.wheel_gid or c.geom2 in self.wheel_gid:
                n += 1
        return n

    def set_wheels(self, tau):
        for a in self.whl:
            self.D.ctrl[a] = float(np.clip(tau, -3.5, 3.5))

    def set_arms(self, angle):
        for a in self.arm:
            self.D.ctrl[a] = float(angle)

    def hold_ground(self, tau=0.0):
        self.D.xfrc_applied[:] = 0.0
        self.set_arms(0.0)
        self.set_wheels(tau)
        for _ in range(SUB):
            mujoco.mj_step(self.M, self.D)

    def fly(self, p_ref, v_ref, a_ref=(0, 0, 0), yaw=0.0):
        T, tau, s, eR = self.ctrl.command(p_ref, v_ref, a_ref, yaw)
        self.ctrl.apply(T, tau)
        for _ in range(SUB):
            mujoco.mj_step(self.M, self.D)
        return T, tau, s, eR


def run(verbose=False, save_qpos=False, t_end=40.0, model=None):
    M = mujoco.MjModel.from_xml_path(os.path.join(HERE, model or MODEL))
    D = mujoco.MjData(M)
    ctrl = FlightCtrl(M, D)
    mis = Mission(M, D)

    # settle on the floor
    mujoco.mj_resetData(M, D)
    D.qpos[0] = -3.0
    D.qpos[2] = 0.30
    for _ in range(300):
        mis.hold_ground(0.0)
    z0 = float(D.qpos[2])
    x0 = float(D.qpos[0])
    print("settled x=%.3f z=%.4f contacts=%d" % (x0, z0, mis.contacts()), flush=True)

    rows, qpos_log = [], []
    t = 0.0
    t_phase = 0.0
    phase = "drive"
    drive_x0 = x0
    drive_x1 = x0 + 1.60
    take_x = drive_x1
    take_z = z0 + 1.40
    out_p = np.array([take_x + 4.60, 0.65, take_z + 1.00])
    back_p = np.array([take_x, 0.0, take_z])
    land_p = np.array([take_x, 0.0, z0])
    v_ref = 0.0
    tau_i = 0.0
    flight_T = 0.0
    flight_tau = np.zeros(3)
    contact_n = 0
    z_phase0 = z0

    def log():
        s = ctrl.state()
        rows.append(dict(t=t, phase=phase, p=s["p"].copy(), v=s["v"].copy(),
                         R=s["R"].copy(), pitch=s["pitch"], roll=s["roll"],
                         T=flight_T, tau=flight_tau.copy(),
                         contacts=mis.contacts(), z0=z0, x0=x0,
                         u=flight_T / (4.0 * KT)))
        if save_qpos:
            qpos_log.append(np.array(D.qpos, float))

    # nominal segment times
    t_drive = 4.0
    t_brake = 0.8
    t_take = 4.5
    t_hover1 = 1.0
    t_out = 7.5
    t_hover2 = 1.2
    t_back = 7.5
    t_hover3 = 1.2
    t_land = 4.5
    t_after = 1.2
    t_drive2 = 3.2
    total = (t_drive + t_brake + t_take + t_hover1 + t_out + t_hover2 +
             t_back + t_hover3 + t_land + t_after + t_drive2 + 1.0)
    t_end = min(t_end, total)

    while t < t_end:
        # phase timeline
        if phase == "drive":
            u = min(t_phase / t_drive, 1.0)
            # target speed decays at the end of the run, not a step
            v_ref = 0.75 * smooth(u / 0.25) * (1.0 - smooth((u - 0.75) / 0.25))
            px, vx_ref, ax_ref = cubic(drive_x0, drive_x1, t_drive, t_phase)
            e = vx_ref - D.qvel[0]
            tau_i = float(np.clip(tau_i + 2.4 * e * DT, -1.2, 1.2))
            tau = float(np.clip(2.2 * e + tau_i, -3.2, 3.2))
            mis.hold_ground(tau)
            if t_phase >= t_drive:
                phase, t_phase = "brake", 0.0
                tau_i = 0.0
        elif phase == "brake":
            e = 0.0 - D.qvel[0]
            tau = float(np.clip(3.0 * e, -3.2, 3.2))
            mis.hold_ground(tau)
            if t_phase >= t_brake:
                phase, t_phase = "takeoff", 0.0
                z_phase0 = float(D.qpos[2])
        elif phase == "takeoff":
            p_ref, v_ref, a_ref = cubic([take_x, 0.0, z_phase0],
                                        [take_x, 0.0, take_z], t_take, t_phase)
            flight_T, flight_tau, s, eR = mis.fly(p_ref, v_ref, a_ref)
            if t_phase >= t_take:
                phase, t_phase = "hover1", 0.0
        elif phase == "hover1":
            p_ref = np.array([take_x, 0.0, take_z])
            flight_T, flight_tau, s, eR = mis.fly(p_ref, np.zeros(3))
            if t_phase >= t_hover1:
                phase, t_phase = "outbound", 0.0
        elif phase == "outbound":
            p_ref, v_ref, a_ref = cubic([take_x, 0.0, take_z], out_p, t_out, t_phase)
            flight_T, flight_tau, s, eR = mis.fly(p_ref, v_ref, a_ref)
            if t_phase >= t_out:
                phase, t_phase = "hover2", 0.0
        elif phase == "hover2":
            p_ref = out_p
            flight_T, flight_tau, s, eR = mis.fly(p_ref, np.zeros(3))
            if t_phase >= t_hover2:
                phase, t_phase = "return", 0.0
        elif phase == "return":
            p_ref, v_ref, a_ref = cubic(out_p, back_p, t_back, t_phase)
            flight_T, flight_tau, s, eR = mis.fly(p_ref, v_ref, a_ref)
            if t_phase >= t_back:
                phase, t_phase = "hover3", 0.0
        elif phase == "hover3":
            p_ref = back_p
            flight_T, flight_tau, s, eR = mis.fly(p_ref, np.zeros(3))
            if t_phase >= t_hover3:
                phase, t_phase = "land", 0.0
                z_phase0 = float(D.qpos[2])
        elif phase == "land":
            p_ref, v_ref, a_ref = cubic([take_x, 0.0, z_phase0],
                                        land_p, t_land, t_phase)
            # flare: do not drive the reference below the floor
            flight_T, flight_tau, s, eR = mis.fly(p_ref, v_ref, a_ref)
            if mis.contacts() > 0 and D.qpos[2] < z0 + 0.04:
                phase, t_phase = "settle", 0.0
        elif phase == "settle":
            flight_T = 0.0
            flight_tau[:] = 0.0
            mis.hold_ground(0.0)
            if t_phase >= t_after:
                phase, t_phase = "drive2", 0.0
                drive_x0 = float(D.qpos[0])
                drive_x1 = drive_x0 + 1.2
        elif phase == "drive2":
            u = min(t_phase / t_drive2, 1.0)
            v_ref = 0.62 * smooth(u / 0.3) * (1.0 - smooth((u - 0.7) / 0.3))
            e = v_ref - D.qvel[0]
            tau_i = float(np.clip(tau_i + 1.6 * e * DT, -0.8, 0.8))
            tau = float(np.clip(2.0 * e + tau_i, -2.8, 2.8))
            mis.hold_ground(tau)
            if t_phase >= t_drive2:
                break
        else:
            break

        log()
        if verbose and len(rows) % 25 == 0:
            s = ctrl.state()
            print("t=%5.2f %-8s x=%5.2f y=%5.2f z=%5.2f vx=%5.2f pitch=%5.1f T=%5.1f c=%d"
                  % (t, phase, s["p"][0], s["p"][1], s["p"][2], s["v"][0],
                     s["pitch"], flight_T, mis.contacts()), flush=True)
        if not np.isfinite(D.qpos).all() or D.qpos[2] > 8.0:
            print("!! diverged", t, D.qpos[:3], flush=True)
            phase = "ABORT"
            break
        t += DT
        t_phase += DT

    d = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "phase"}
    d["phase"] = np.array([r["phase"] for r in rows])
    if save_qpos:
        d["qpos"] = np.asarray(qpos_log, float)
        print("recorded qpos", d["qpos"].shape, flush=True)

    # summary metrics
    air = d["phase"] != "drive"
    air &= d["phase"] != "brake"
    air &= d["phase"] != "settle"
    air &= d["phase"] != "drive2"
    zmax = float(d["p"][:, 2].max())
    pmax = float(np.max(np.abs(d["pitch"][air]))) if air.any() else 0.0
    rmax = float(np.max(np.abs(d["roll"][air]))) if air.any() else 0.0
    touch = int(np.sum((d["contacts"] > 0) & (d["phase"] == "land")))
    summary = dict(z0=round(z0, 4), z_max=round(zmax, 3),
                   pitch_abs_max=round(pmax, 2), roll_abs_max=round(rmax, 2),
                   airtime_s=round(float(np.sum(air)) * DT, 2),
                   touchdown_contact_frames=touch,
                   x_final=round(float(d["p"][-1, 0]), 2),
                   aborted=bool(np.any(d["phase"] == "ABORT")))
    np.savez(os.path.join(OUT, "demo_flight.npz"), **d,
             summary=np.array([(k, float(v)) for k, v in summary.items()]))
    print("SUMMARY:", summary, flush=True)
    return d, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--save-qpos", action="store_true")
    ap.add_argument("--t-end", type=float, default=40.0)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    run(a.verbose, save_qpos=a.save_qpos, t_end=a.t_end, model=a.model)
