import os, numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__))
M = mujoco.MjModel.from_xml_path(os.path.join(HERE, 'atmo.xml'))
D = mujoco.MjData(M)
for i in range(M.nbody):
    print(i, mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, i), 'parent', M.body_parentid[i], 'pos', np.round(M.body_pos[i], 4))
for phi in (0.0, 0.6):
    mujoco.mj_resetData(M, D)
    D.qpos[2] = 1.0
    for _ in range(600):
        D.ctrl[0] = phi
        D.ctrl[1] = -phi
        mujoco.mj_step(M, D)
    print('--- phi', phi, 'base z', round(float(D.qpos[2]), 4))
    for g in range(M.ngeom):
        nm = mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_GEOM, g)
        z = float(D.geom_xpos[g][2])
        sz = np.round(M.geom_size[g], 3)
        t = int(M.geom_type[g])
        low = z - (0.125 if t == 5 and nm and nm.startswith('wheel') else 0.0)
        print('   ', nm, 'type', t, 'size', sz, 'center_z', round(z, 4), 'lowest', round(low, 4))
