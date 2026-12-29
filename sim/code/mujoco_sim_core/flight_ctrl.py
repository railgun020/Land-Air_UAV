"""Minimal geometric flight controller for the split ATMO airframe.

The four arms are held at 0 rad (rotors up); wheel motors are off.  The plant is
the same MJCF used by demo_split.py, so qpos/qvel are compatible with record.py.
The controller is intentionally small and deterministic: a position/velocity
outer loop produces a thrust vector, a rotation-matrix attitude loop produces a
body torque, and the torque is applied as a body wrench (the four rotors are
still drawn and their equal thrust is applied at their real positions).
"""
import numpy as np
import mujoco

KT = 28.15
G = 9.81


def rot_from_quat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]], float)


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class FlightCtrl:
    def __init__(self, model, data, kp=(0.9, 0.9, 2.6), kd=(2.2, 2.2, 4.0),
                 kr=(1.15, 1.15, 0.30), kw=(0.62, 0.62, 0.12)):
        self.M, self.D = model, data
        self.m = float(model.body_mass.sum())
        self.kp = np.asarray(kp, float)
        self.kd = np.asarray(kd, float)
        self.kr = np.asarray(kr, float)
        self.kw = np.asarray(kw, float)
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.rot = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rotor" + n)
                    for n in ("FL", "FR", "RL", "RR")]
        self.arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "servo" + n)
                        for n in ("FL", "FR", "RL", "RR")]
        self.whl_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "drive" + n)
                        for n in ("FL", "FR", "RL", "RR")]

    def state(self):
        d = self.D
        R = rot_from_quat(d.qpos[3:7])
        return dict(p=d.qpos[0:3].copy(), v=d.qvel[0:3].copy(), R=R,
                    omega=d.qvel[3:6].copy(),
                    pitch=float(np.rad2deg(np.arcsin(np.clip(R[2, 0], -1, 1)))),
                    roll=float(np.rad2deg(np.arcsin(np.clip(R[2, 1], -1, 1)))))

    def command(self, p_ref, v_ref, a_ref=(0, 0, 0), yaw_ref=0.0):
        s = self.state()
        p_ref = np.asarray(p_ref, float)
        v_ref = np.asarray(v_ref, float)
        a_ref = np.asarray(a_ref, float)
        a_des = a_ref + self.kp * (p_ref - s["p"]) + self.kd * (v_ref - s["v"])
        # keep the requested tilt sane (about 22 deg); vertical can be stronger
        xy = a_des[:2]
        n = np.linalg.norm(xy)
        if n > 4.0:
            a_des[:2] = xy * (4.0 / n)
        a_des[2] = float(np.clip(a_des[2] + G, 0.2 * G, 1.8 * G))

        F = self.m * a_des
        z_b = F / max(np.linalg.norm(F), 1e-9)
        x_c = np.array([np.cos(yaw_ref), np.sin(yaw_ref), 0.0])
        y_b = np.cross(z_b, x_c)
        ny = np.linalg.norm(y_b)
        if ny < 1e-6:
            y_b = np.array([0.0, 1.0, 0.0])
        else:
            y_b /= ny
        x_b = np.cross(y_b, z_b)
        Rd = np.column_stack((x_b, y_b, z_b))
        E = Rd.T @ s["R"] - s["R"].T @ Rd
        eR = 0.5 * vee(E)
        omega_b = s["R"].T @ s["omega"]
        tau = -self.kr * eR - self.kw * omega_b
        tau = np.clip(tau, -0.8, 0.8)
        T = float(F @ z_b)
        return T, tau, s, eR

    def apply(self, T, tau):
        d = self.D
        d.xfrc_applied[:] = 0.0
        # equal rotor thrust at the real rotor positions (zero net moment by symmetry)
        R = rot_from_quat(d.qpos[3:7])
        f = R[:, 2] * (T / 4.0)
        for b in self.rot:
            d.xfrc_applied[b, 0:3] = f
        # equivalent control moment from rotor differential thrust
        d.xfrc_applied[self.base, 3:6] = R @ np.asarray(tau, float)
        for a in self.arm_act:
            d.ctrl[a] = 0.0
        for a in self.whl_act:
            d.ctrl[a] = 0.0

    def step(self, T, tau, n=20):
        self.apply(T, tau)
        for _ in range(n):
            mujoco.mj_step(self.M, self.D)
