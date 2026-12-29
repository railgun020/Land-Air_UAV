
import os, numpy as np, mujoco
XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "atmo.xml")
M = mujoco.MjModel.from_xml_path(XML)
print("nq", M.nq, "nbody", M.nbody, "ngeom", M.ngeom)
D = mujoco.MjData(M)
bid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, n)
gid = lambda i: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_GEOM, i)
for phi in [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]:
    mujoco.mj_resetData(M, D)
    D.qpos[2] = 2.0
    for k in range(3000):
        D.qpos[7] = phi
        D.qpos[8] = -phi
        D.qvel[6] = 0.0
        D.qvel[7] = 0.0
        mujoco.mj_step(M, D)
    wz = [round(float(D.xpos[bid(f"wheel{i}")][2]), 3) for i in range(4)]
    cs = set()
    for c in D.contact[:D.ncon]:
        cs.add(tuple(sorted((gid(c.geom1), gid(c.geom2)))))
    print(f"phi {phi:.2f}  base_z {D.qpos[2]:.4f}  wheel_z {wz}  ncon {D.ncon}  {sorted(cs)[:4]}")
mujoco.mj_resetData(M, D)
for i in range(M.nbody):
    print("body", mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, i), np.round(D.xpos[i], 3))
