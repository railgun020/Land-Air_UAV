import os, numpy as np, mujoco
M = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(__file__), "atmo.xml"))
D = mujoco.MjData(M)
KT, MM, G = 28.15, 5.728, 9.81
rot = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f"rotor{i}") for i in range(4)]
opt = M.opt
for u in [0.40, 0.478, 0.55, 0.65, 1.0]:
    mujoco.mj_resetData(M, D); D.qpos[2] = 2.0; D.ctrl[:] = 0.0
    mujoco.mj_forward(M, D)
    z0 = D.qpos[2]
    n = int(0.30 / opt.timestep)
    for k in range(n):
        for bid in rot:
            R = D.xmat[bid].reshape(3, 3)
            D.xfrc_applied[bid, 0:3] = R[:, 2] * (KT * u)
        mujoco.mj_step(M, D)
    a = 2.0 * (D.qpos[2] - z0 - D.qvel[2] * 0.0) / (0.30 ** 2)  # crude
    # better: use final velocity (v0=0)
    a = D.qvel[2] / 0.30
    F_eff = MM * (a + G)
    print(f"u={u:.3f} a={a:6.2f} m/s^2  F_eff={F_eff:6.1f} N  -> kT_eff={F_eff/(4*u):6.2f} N/unit  (model {KT})")
