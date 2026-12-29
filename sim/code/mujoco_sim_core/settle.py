import numpy as np, mujoco
m=mujoco.MjModel.from_xml_path('atmo.xml'); d=mujoco.MjData(m)
arm=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n) for n in ('armL','armR')]
qadr=[m.jnt_qposadr[a] for a in arm]
for phi in [0.0,0.3,0.6,0.9,1.2]:
    mujoco.mj_resetData(m,d)
    d.qpos[2]=0.5
    for k,a in enumerate(qadr):
        d.qpos[a]= phi if k==0 else -phi
    for _ in range(4000):
        mujoco.mj_step(m,d)
    print(f"phi={phi:.2f}: base z={d.qpos[2]:.4f}  contacts={d.ncon}")
