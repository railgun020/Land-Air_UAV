"""Measure the resting base height z_rest(phi) of the MJCF (wheels on the floor)."""
import os
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
M = mujoco.MjModel.from_xml_path(os.path.join(HERE, "atmo.xml"))
D = mujoco.MjData(M)
aL = M.jnt_qposadr[1]
aR = M.jnt_qposadr[4]
rows = []
for phi in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.48]:
    mujoco.mj_resetData(M, D)
    D.qpos[2] = 0.7
    for _ in range(2500):
        D.ctrl[0] = -phi
        D.ctrl[1] = phi
        mujoco.mj_step(M, D)
    rows.append((phi, float(D.qpos[2]), float(D.qpos[aL]), float(D.qpos[aR])))
    print("phi %5.2f  rest_z %7.4f  armL %6.3f  armR %6.3f" % rows[-1], flush=True)
print("ZREST = np.array([%s])" % ", ".join("[%.3f, %.4f]" % (r[0], r[1]) for r in rows))
