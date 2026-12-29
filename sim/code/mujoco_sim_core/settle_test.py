
import numpy as np, mujoco, os
os.chdir("/home/zy/学校/课设/mujoco_sim")
m = mujoco.MjModel.from_xml_path("atmo.xml"); d = mujoco.MjData(m)
print("nq", m.nq, "nbody", m.nbody, "njnt", m.njnt)
aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "armL")
rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "armR")
b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
for phi in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5):
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 1.2
    for k in range(4000):
        d.qpos[aid] = phi; d.qpos[rid] = -phi
        mujoco.mj_step(m, d)
    zs = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): float(d.xpos[i, 2]) for i in range(m.nbody)}
    nc = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)) for c in d.contact[:d.ncon]]
    print("phi %.2f base_z %.4f wheels %s contacts %s" % (phi, zs["base"], [round(zs["wheel%d" % i], 3) for i in range(4)], nc))
