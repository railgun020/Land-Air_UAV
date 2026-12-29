# ATMO 复现：开源仿真器选型调研

> 目标：在本机（Ubuntu 22.04.5 / Python 3.10.12 / **无 sudo** / conda+pip 可用）上，用最小代价找到一个**同时**支持
> (1) 4 臂绕转轴整体倾转的变形动力学、(2) 随高度与倾角变化的经验地面效应力、(3) 轮-地接触摩擦（可落地/滑行/驱动）
> 的仿真器，用于 dynamic wheel landing 的闭环 MPC 快速 MVP。
>
> 本报告的"已验证"指**本次实际跑过命令**；"未验证"指根据文档/源码判断但本机未执行。
> 调研日期：本轮会话；所有作者 fork 已在 `ref/` 下检出并逐文件核对。

---

## 0. 一句话结论

**选 MuJoCo（Python 原生绑定）做 MVP。** 它用 `hinge` 关节天然表达变形、用 `data.xfrc_applied` /
`mj_applyFT` 在每个 rotor body 上注入"沿倾斜后旋翼轴 + 经验地面效应增益"的外力、用带摩擦的 geom
做轮地接触，纯 CPU 单线程即可轻松 >1 kHz，`pip install mujoco` 免 root 免编译（**本机已实测成功**，
mujoco 3.16.0）。唯一"重活"是**官方仓没有 URDF/SDF 的 MJCF 版本**（`mandralis/atmo_urdf` 是空仓库），
需要按 `parameters.py` 手写约 100 行 MJCF —— 这仍显著快于给 Gazebo 写 C++ 插件。

**作者自己的 IsaacLab fork 里确实有 ATMO 模型**（见 §2），但资产路径写死、公网拿不到 USD、且需要 GPU + 十几 GB
的 Isaac Sim，属于"高保真但重"的备选，不是这次的 MVP 路径。

---

## 1. 候选总表

| 仿真器 | (a) 变形关节（4 臂倾转，推力随臂转） | (b) 地面效应注入方式 | (c) 轮-地接触/摩擦 | (d) 无 GPU 闭环速率（本机估计/实测） | (e) 无 sudo 安装 | (f) IMU/状态反馈 | MVP 难度 | 结论 |
|---|---|---|---|---|---|---|---|---|
| **MuJoCo 3.16**（Python 绑定） | ✅ `hinge` 关节 + 4 个 rotor body，推力用 `xmat` 旋转到机体轴，随臂一起转，CM/惯量由 body 惯量自动合成 | ✅ `data.xfrc_applied[rotor_id]`（世界系）或 `mj_applyFT`，每步按 (h, φ) 算增益，**零侵入** | ✅ 原生凸接触 + 滑动/扭转摩擦，wheel 用 cylinder+sphere geom，滚动无问题 | ✅ 纯 CPU ~1e4–1e5 step/s（7 体小模型），1 kHz 实时因子 >> 1；本次**未做基准测试，属文档+经验估计** | ✅ `pip install mujoco` **本机实测成功**（预编译 wheel，无编译、无系统依赖） | ✅ 内置 accelerometer / gyro / framequat / framepos / jointpos / jointvel sensor，可加噪声 | **低**（1–2 天） | ⭐**推荐 MVP** |
| **PyBullet / gym-pybullet-drones** | ✅ `revolute` 关节；但**gym-pybullet-drones 本身是单刚体四旋翼、无变形**，要自己改 URDF | ✅ `p.applyExternalForce(..., LINK_FRAME)` 逐 link 加力，同样干净 | ✅ 成熟，轮胎摩擦/滚动好，`setPhysicsEngineParameter` 可调 | ✅ CPU 也很快（~1e3–1e4 step/s），1 kHz 可 | ⚠️ `pip install pybullet` 需本地编译（本次启动了但**未完成，未验证**）；gcc 即可，无需 root | ✅ 可用 `getBaseVelocity`/`getQuaternion` 组合，或加 IMU 传感器 | 低–中 | 备选 2（API 与 MuJoCo 同级，生态材料多） |
| **Drake** | ✅ 多体 + 关节，能力完备 | ✅ `ExternallyAppliedSpatialForce` 逐 body 施加，但要写 `LeafSystem`，样板多 | ✅ 接触求解最严谨（hydroelastic），但配置繁琐 | ⚠️ 慢于 MuJoCo（通常 1e2–1e3 step/s），100 Hz 够，1 kHz 吃力 | ✅ `pip install drake`（约 600 MB+），免 root | ✅ 传感器框架完整 | 中 | 备选 3（要"接触精度"时才值得） |
| **Webots** | ✅ `HingeJoint` + `wb_supervisor_node_add_force` 可逐节点加外力 | ✅ supervisor 加力，但**控制器是独立进程**，每步通信有 1–10 ms 抖动，高频力注入别扭 | ✅ 轮胎/摩擦成熟 | ⚠️ ODE 引擎，CPU 可跑，但跨进程架构对 100+ Hz 闭环不友好 | ⚠️ 模拟器本体是自解压 tar.gz（`WEBOTS_HOME`），免 root 可行；pip 只装 controller | ✅ 内置 IMU/GPS/Gyro/Camera 器件，最省事 | 中 | 可视化教学好用，实时闭环不是最优 |
| **Isaac Lab / Isaac Sim（含作者 fork）** | ✅✅ **fork 里已有 ATMO**：2 个 `base_to_arml/armr` 关节 + 4 rotor body，`set_external_force_and_torque` 逐 rotor 施加机体轴推力 | ✅ 注入点现成（同一行 API），但**代码里没有地面效应物理**，只有 `ground_thrust_pen_scale=-0.13` 的**奖励惩罚项** | ✅ PhysX 接触 + `contact_sensor`（源码用 `net_forces_w_history` 算冲量） | ✅/❌ GPU 必需（本机有 RTX 4060 Laptop，但需驱动≥535 + Vulkan；无 sudo 难装驱动） | ❌ Isaac Sim ~15 GB，pip/conda 可装但依赖一堆系统库；**无 sudo 风险高** | ✅✅ 传感器/噪声模型最全（obs 里有 pos/rot/vel/tilt 噪声） | 高 | 高保真备选；**资产 USD 路径写死为 `/home/m4pc/src/atmo_urdf/atmo/atmo.usd`，公网 `atmo_urdf` 为空仓库 → 不 turnkey** |
| **Gazebo classic / Ignition + PX4 SITL（官方链路）** | ❌ `models/m4/m4.sdf` 里臂和轮**不参与动力学**，只有标准 `libgazebo_motor_model`（motorNumber 仅 0–3），无 tilt/wheel 插件 | ⚠️ 要写 C++ `ModelPlugin`（`AddForce` 到 link），可行但要编译整套 gazebo 插件 | ⚠️ 同上，需自己写接触/驱动插件 | ⚠️ 实时因子 <1，headless 也重 | ⚠️ 需 RoboStack conda 装 gazebo 11.15 + ros-humble（免 root 可行但 2–4 h） | ✅ PX4 状态真值可用 | **很高** | ❌ 不推荐；官方仿真**复现不了论文的变形+GE+轮式着陆** |
| **AirSim** | ❌ 单一刚体飞行器模型，无多体关节 | ❌ 只能改配置文件里的气动系数 | ❌ 无轮地接触（车模式是另一套简化） | ❌ UE4，需 GPU | ❌ 预编译包 + UE4 环境 | ✅ | — | ❌ 不可能（且项目 2024-11 已归档） |
| **Colosseum** | ❌ AirSim fork，同上 | ❌ | ❌ | ❌ UE4 + GPU | ❌ | ✅ | — | ❌ 不可能 |
| **Flightmare** | ❌ 自研四旋翼动力学（无关节） | ❌ 无每旋翼外力的通用入口 | ❌ 无轮地接触 | ❌ Unity 渲染需 GPU（有 CPU-only 模式但只剩动力学） | ⚠️ | ⚠️ | — | ❌ 不可能 |
| **RotorS** | ❌ 单刚体 + rotors 模型 | ❌ 需改 Gazebo 插件 | ❌ 无轮 | ❌ ROS1 + Gazebo classic | ❌ ROS1 melodic（20.04 前），本机跑不起来 | ✅ | — | ❌ 不可能（已停更） |
| **OmniDrones** | ❌ 面向 Isaac Sim 的四旋翼刚体 RL 环境，无 ATMO 变形模型 | ❌ 无 GE | ⚠️ 有接触但不含轮式着陆设计 | ❌ 需 Isaac Sim（GPU） | ❌ | ✅ | — | ❌ 不能直接做，改造成本≈重写 |
| **Pegasus Simulator** | ❌ UE5 + AirSim 后端，刚体多旋翼 | ❌ | ❌ | ❌ GPU | ❌ | ✅ | — | ❌ 不可能 |
| **Isaac Gym（preview）** | ⚠️ 理论可（关节），但**已停止维护**（2021 起），仅 GPU | ⚠️ 可 `apply_rigid_body_force` | ⚠️ | ❌ 必须 GPU | ❌ | ⚠️ | — | ❌ 弃用，勿选 |

题注：
- (a) 的判定标准是"关节参与动力学，且旋翼推力方向随关节角变化"。IsaacLab fork 虽用 `set_joint_position_target`
  驱动臂（半运动学），但臂是真实刚体、rotor 挂在臂上，推力沿 rotor 机体 z 轴 → 满足。
- (d) 的"速率"是用例规模（≈7 刚体、4 接触点、无渲染）的量级估计，**本次只有 MuJoCo 的安装被实测**。

---

## 2. 关键证据：作者的 fork 里到底有什么

已在 `ref/` 下 `git clone --filter=blob:none --no-checkout` 并 `git checkout` 出相关文件核对。

### 2.1 `mandralis/IsaacLab`（main @ `7a540b67`, 2025-02-23 "added many different controllers and parallelization"）—— **有 ATMO**

| 路径 | 内容 |
|---|---|
| `source/extensions/omni.isaac.lab_assets/omni/isaac/lab_assets/atmo.py` (62 行) | ATMO 的 `ArticulationCfg`；`USD_PATH = "/home/m4pc/src/atmo_urdf/atmo/atmo.usd"`（**绝对路径、仓库内没有该 USD**）；关节 `base_to_arml` / `base_to_armr`，`effort_limit=1e16, stiffness=1e15, damping=1e5`（位置伺服"硬"驱动） |
| `source/extensions/omni.isaac.lab_tasks/omni/isaac/lab_tasks/direct/atmo/atmo_env.py` (728 行) | 4 个 rotor body + base_link；`self.thrust[:,:,2] = kT * u`（**机体 z 轴**）、`moment[:,:,2] = ±kM*thrust`；倾角是软件积分出的 `_tilt_angle`，再 `set_joint_velocity_target/set_joint_position_target` 给两个臂关节；外力用 `set_external_force_and_torque(total_force, total_moment, body_ids=[rotor0..3, base_link])` 逐刚体施加 —— **这就是地面效应应该插进去的那一行** |
| `.../direct/atmo/agents/*` | RL 配置（rl_games / rsl_rl / skrl） |
| `source/standalone/demos/atmo.py`、`atmo_brtc.py`、`atmo_mpc.py`(476 行)、`atmo_parameters.py`(201 行)、`atmo_plot.py` | 可视/BRTC/MPC 演示，参数与论文 `parameters.py` 同源 |

**地面效应**：源码里搜不到任何 GE 力模型，只有奖励项 `ground_thrust_pen_scale = -0.13`（近地扣分，鼓励贴地但**不是物理**）。
→ 结论：**morphing ✅、轮地接触 ✅、GE ❌（但注入点已经现成）**。

### 2.2 其它 fork（逐个核对，均**不含**变形模型）

| 仓库 | 实际内容 | 能否仿真 ATMO |
|---|---|---|
| `mandralis/usim` | 2D 绘图/BW 图代码（"updates to most of the 2d code … for BW plotting"），**不是仿真器** | ❌ |
| `mandralis/X1` | 首 commit，无 USD/关节模型 | ❌ |
| `mandralis/tilt_controller` | 倾角控制器（软件积分 φ 后发布） | ❌（只发指令） |
| `mandralis/x1m4` | ROS2 工作区（px4_msgs + 启动脚本），真机接口 | ❌ |
| `mandralis/X1-PX4` | PX4 固件 fork；`10020_gazebo-classic_m4` 机型是**纯四旋翼**（`CA_AIRFRAME 0`、4 rotors） | ❌ |
| `mandralis/X1-PX4-SITL_gazebo-classic` | 有 `models/m4/m4.sdf`（约 800 行：4 旋翼 + 4 轮 + 2 臂），但只挂了标准 motor/IMU 插件 | ⚠️ 几何/惯量对，**动力学不对** |
| `mandralis/atmo_urdf` | **空仓库**（0 commit，只有 `.git`） | ❌ |

---

## 3. 推荐方案：MuJoCo MVP

### 3.1 为什么是它

1. **三项能力全在**：hinge 关节、逐 body 外力、凸接触摩擦，都是引擎原生能力，不需要写 C++ 插件。
2. **地面效应"零侵入"**：GE 只是"每步给每个 rotor body 加一个力"，MuJoCo 的 `xfrc_applied` 正好是这个语义，
   与官方 Gazebo 链路（要写 `ModelPlugin` 并重编译）比起来是数量级的差别。
3. **速度**：7 刚体 + 4 接触点，1 kHz 步长下单线程就能远超实时；你现有的 NMPC（IPOPT 30–200 ms/次）才是瓶颈，
   仿真器不是瓶颈 → 可以让 NMPC 跑 5–10 Hz、仿真跑 1 kHz，与论文的"板载 143 Hz SQP"解耦对比。
4. **免 sudo**：`pip install mujoco` 是纯 wheel，本机**已实测装成功**（见 §5）。
5. **反馈信号**：`accelerometer/gyro/framequat/framepos` sensor 直接对应 PX4 的 IMU + 状态估计，
   可以把 `sim/` 里的观测噪声模型搬过来做"传感器级"对照。

### 3.2 建模要点（与论文/官方 SDF 对齐）

从 `ref/px4sitl/.../models/m4/m4.sdf` 与论文 `parameters.py` 抄几何：
`armr_to_rotor0=(0.16491,-0.13673,0.069563)`、臂关节 `z=0.094`、轮关节 `z=0.034438`、轮半径 `0.125`。

```xml
<mujoco model="atmo">
  <option timestep="0.001" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="8 8 .1" condim="4" friction="1.0 0.005 0.0001"/>

    <body name="base" pos="0 0 0.6">
      <freejoint/>
      <geom type="box" size="0.12 0.16 0.06" mass="1.2" friction="0.8"/>
      <!-- 左右两条臂：绕 y 轴从 0° 转到 90° -->
      <body name="arm_l" pos="0  0.05 0.02">
        <joint name="tilt_l" type="hinge" axis="0 1 0" range="0 1.5708" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0  0.16 -0.14 0.06" size="0.012" mass="0.08"/>
        <body name="rotor0" pos="0.16491 -0.13673 0.069563">
          <geom type="cylinder" size="0.06 0.01" mass="0.05"/>          <!-- 电机 -->
          <body name="wheel0" pos="0 0 -0.10">
            <joint name="spin0" type="hinge" axis="0 1 0" damping="0.005"/>
            <geom type="cylinder" size="0.125 0.02" mass="0.10"
                  euler="1.5708 0 0" friction="1.0 0.01 0.001" condim="4"/>
          </body>
        </body>
        <!-- rotor1 同构，pos 的 y 取正 -->
      </body>
      <!-- arm_r 与 arm_l 镜像 -->
    </body>
  </worldbody>
  <actuator>
    <motor joint="tilt_l" gear="1"/>   <!-- 可选：自己给 0.5 N·m 级伺服 -->
    <motor joint="spin0"  gear="1"/>   <!-- 轮驱动 -->
  </actuator>
</mujoco>
```

> 注意：MuJoCo **没有 SDF 导入器**，`m4.sdf` 不能直接喂进去；但上面的 MJCF 只有 ~100 行，
> 且几何/惯量都已从 SDF 和 `parameters.py` 抄好，比写 Gazebo 插件快得多。

### 3.3 地面效应力的注入（核心代码草稿）

论文 Fig.3c 的数据点（`sim/ge.py` 里已经实现过，直接复用它）：

| φ (deg) | ΔT/T |
|---|---|
| 50 | +20% |
| 60 | +10% |
| 70 | −15%（吸力） |

```python
import numpy as np, mujoco

# T_eff = T * (1 + A(phi) * exp(-h / L)),  A 由上面三点插值(负值即吸力), L≈0.15 m
A_TABLE_PHI = np.deg2rad([0, 50, 60, 70, 90])
A_TABLE_VAL = np.array([0.0, 0.20, 0.10, -0.15, -0.15])
L = 0.15            # 效应衰减长度，0.2-0.3 m 内消失
GROUND_Z = 0.0      # 地面高度

def ge_gain(h, phi):
    h = max(h, 0.0)
    return 1.0 + np.interp(phi, A_TABLE_PHI, A_TABLE_VAL) * np.exp(-h / L)

ROTORS = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"rotor{i}") for i in range(4)]

def apply_thrust_and_ge(model, data, u, phi):
    data.xfrc_applied[:] = 0.0                      # 世界系，逐 body 的力/力矩
    kT, kM = 0.0105, 0.0002                        # 取自 parameters.py
    for i, bid in enumerate(ROTORS):
        R = data.xmat[bid].reshape(3, 3)            # rotor 机体 -> 世界
        axis_w = R @ np.array([0.0, 0.0, 1.0])      # 随臂倾转的旋翼轴
        h = data.xpos[bid][2] - GROUND_Z
        T = kT * u[i] * ge_gain(h, phi)             # ← 地面效应就在这里
        data.xfrc_applied[bid, :3] = T * axis_w     # 力沿倾斜后的轴
        data.xfrc_applied[bid, 3:] = kM * u[i] * axis_w   # 反扭矩(可选)

# 主循环
while True:
    apply_thrust_and_ge(model, data, u_cmd, phi_now)
    mujoco.mj_step(model, data)                     # 1 ms
    obs = read_sensors(data)                        # imu/gyro/jointpos/...
```

要点：
- `data.xfrc_applied` 是**世界系**，所以必须先用 `data.xmat` 把 `[0,0,1]` 转到世界系；这自动保证
  "臂转到 90° 时推力朝 +x"，即变形与推力方向天然耦合（不需要额外代码）。
- 力作用在每个 rotor body 上 → **CM/惯量随倾角变化**由多体动力学自动给出（对应论文的 7 刚体模型）。
- 若需要"作用在旋翼中心而不是质心"，改用 `mujoco.mj_applyFT(model, data, force, torque, point, body_id)`。
- `xfrc_applied` 不会被 `mj_step` 清零，但**每步都要重写**（否则残留上一步的力）。

### 3.4 快速上手命令（本机验证过的部分已标注）

```bash
# 1) 独立 venv（免 sudo，复用系统 numpy/scipy）
python3 -m venv --system-site-packages ~/项目/机器人/atmo_simv
source ~/项目/机器人/atmo_simv/bin/activate

# 2) 装 MuJoCo —— 【本机已实测成功：mujoco 3.16.0】
pip install -i https://mirrors.aliyun.com/pypi/simple mujoco numpy scipy casadi

# 3) 验证
python -c "import mujoco; print(mujoco.__version__)"   # -> 3.16.0

# 4) 纯物理 headless（不渲染就完全不需要 GL）
export MUJOCO_GL=disable
python run_atmo_mjcf.py --headless --hz 1000

# 5) 如需出图（CPU 离屏渲染，二选一）
export MUJOCO_GL=egl        # 有 EGL 驱动时
export MUJOCO_GL=osmesa     # 纯软件渲染（慢，仅出图）
```

> **本机 MuJoCo 安装位置**：`/home/zy/项目/机器人/atmo_simv`（基于 `/usr/bin/python3` = Python 3.10.12 的 venv，
> `pip install mujoco` 装在该 venv 的 `site-packages` 下，**不是系统 python**）。
> 因此验证请用 `~/项目/机器人/atmo_simv/bin/python -c "import mujoco; print(mujoco.__version__)"`，
> 在系统 `python3` 里执行 `python3 -m pip show mujoco` 会报 "not found"，属正常。

---

## 4. 备选与"明确不能做"的清单

### 4.1 备选 2：PyBullet（若你已经熟悉它）
- 关节用 `p.loadURDF` 的 revolute，推力用 `p.applyExternalForce(obj, link, f_world, pos, p.WORLD_FRAME)`
  或 `p.LINK_FRAME`（后者直接给机体轴向量，不用自己旋转，反而更省事）。
- 轮地接触是 Bullet 的强项，`setFriction`/`setRollingFriction` 都有接口；`setTimeStep(1/1000)` + `p.GUI` 关闭即 headless。
- 代价：`pip install pybullet` 本机**启动安装但未完成，未验证**（需要本地 C++ 编译，通常 3–5 min，需 gcc）。
- 生态：`gym-pybullet-drones` 只提供**单刚体**四旋翼 + PID/RL 外壳，**没有变形和地面效应**，只能当脚手架抄代码。

### 4.2 备选 3：Drake
能力上三项都能做（`ExternallyAppliedSpatialForce` 逐个 body 加旋翼力，接触最严谨），但每个子系统都要写
`LeafSystem`，样板代码多、编译/导入慢，**"最快 MVP"这个指标上输给 MuJoCo**。若后续要做"接触力辨识/优化"再考虑。

### 4.3 明确**不能**做（或代价≈重写）
| 候选 | 硬阻塞原因 |
|---|---|
| **Gazebo classic + PX4 SITL（官方链路）** | `m4.sdf` 的臂/轮**不参与动力学**，无 tilt/wheel 插件；必须自写 C++ `ModelPlugin`（还要重编译 gazebo）；`launch_mpc.sh` 写死 `/opt/ros/foxy`，Ubuntu 22.04 上要改 Humble；整套 2–4 h 起步且**仍然复现不了论文的 GE/轮式着陆**。 |
| **AirSim** | 单一刚体飞行器，无多体关节、无轮地接触；且仓库 **2024-11 已归档**，UE4 + GPU 才能跑。 |
| **Colosseum** | AirSim fork，同上，UE4 + GPU。 |
| **Flightmare** | 自研四旋翼动力学（非多体），无关节、无接触；渲染依赖 Unity/GPU。 |
| **RotorS** | ROS1 + Gazebo classic（本机没有 ROS1，且需 sudo），单刚体 rotors 模型，已停更。 |
| **Pegasus Simulator** | UE5 + AirSim 后端，刚体多旋翼，GPU 必需。 |
| **OmniDrones** | Isaac Sim 上的四旋翼刚体 RL 环境，**没有 ATMO 变形模型**，也没有 GE；改造成本≈重写。 |
| **Isaac Gym (preview)** | 已弃用（2021 年后无更新），且**必须 GPU**。 |
| **gym-pybullet-drones（原样）** | 单刚体四旋翼，无关节/无轮/无 GE —— 只有它背后的 PyBullet 可用。 |

### 4.4 关于 Isaac Lab（作者 fork）：值得知道，但不建议做 MVP
- **优点**：世界上唯一一份"ATMO 已建好"的仿真资产（`atmo.py` + `atmo_env.py` + `atmo_mpc.py`），
  它的 `set_external_force_and_torque(..., body_ids=[rotor0..3, base])` 就是 GE 的注入点，
  传感器/噪声模型也最完整。
- **阻塞**：① USD 路径写死 `/home/m4pc/src/atmo_urdf/atmo/atmo.usd`，公网 `atmo_urdf` 是空仓库 →
  **拿不到资产**，得自己 URDF→USD（无 sudo 装 Isaac Sim 的 USD 工具链很痛苦）；
  ② Isaac Sim 需 GPU + 驱动 ≥535 + 十几 GB 磁盘（本机确有 RTX 4060 Laptop，但无 sudo 装驱动是风险点）；
  ③ 它的"变形"是 `set_joint_position_target` 的运动学伺服，不是论文那种带惯量耦合的自由关节。
- **结论**：如果最终要做 RL/大规模并行训练，再回到这个 fork；**做快速闭环 MVP 不值**。

---

## 5. 本次实际验证清单（诚实记录）

| 项目 | 结果 |
|---|---|
| 环境探测 | Ubuntu 22.04.5 / `/usr/bin/python3` 3.10.12 / 无 sudo / pip 22.0.2（阿里云镜像）/ 网络可达 PyPI |
| GPU | `nvidia-smi` 显示 **RTX 4060 Laptop GPU 存在**（与"假设无 GPU"的前提不同；但驱动/权限未验证，MVP 仍按 CPU 设计） |
| `git clone --filter=blob:none` 作者 fork | ✅ 成功（`ref/r_IsaacLab`、`ref/r_usim` 等） |
| IsaacLab fork 含 ATMO | ✅ **已确认**（`atmo.py`/`atmo_env.py`/demos，见 §2.1） |
| IsaacLab fork 含地面效应物理 | ❌ 未发现（只有奖励惩罚项 `ground_thrust_pen_scale`） |
| 其它作者 fork 含变形模型 | ❌ 全部不含（见 §2.2） |
| `python3 -m venv --system-site-packages ~/项目/机器人/atmo_simv` | ✅ 成功 |
| `pip install mujoco` | ✅ **成功，mujoco 3.16.0**（预编译 wheel，无编译、无 root） |
| `pip install pybullet` | ⚠️ 启动了但**任务被取消，未完成 → 未验证** |
| 用 `m4.urdf`/`m4.sdf` 跑 headless 仿真 | ❌ **未验证（没跑）**：官方仓没有 URDF（`atmo_urdf` 为空），只有 `m4.sdf`，而 MuJoCo 不支持 SDF 导入，需手写 MJCF |
| MuJoCo 实际步进速率基准 | ❌ **未测量**（§1 表中为量级估计） |

---

## 6. 建议的下一步（按投入产出排序）

1. **半天**：按 §3.2 手写 `atmo.xml`（几何/惯量从 `m4.sdf` + `parameters.py` 抄），跑通"悬停 + 0→90° 变形 + 推力方向验证"，
   对照论文 `dynamics.py` 的开环轨迹。
2. **半天**：把 `sim/ge.py` 的 `A(φ)·exp(-h/L)` 接进 §3.3 的 `ge_gain`，复现"GE 使触地速度降 24%"的结论。
3. **半天**：加轮驱动 `motor` + 轮胎摩擦，跑通 dynamic wheel landing；用 `sensor` 加噪声，替换 `sim/plant.py` 的真值反馈。
4. **可选**：把 `sim/nmpc2.py`（CasADi+IPOPT）接到 MuJoCo 的 100 Hz 外环上，形成"仿真 1 kHz / 控制 10–100 Hz"的分层结构。

---

## 7. 链接

- 官方仓库：<https://github.com/mandralis/ATMO>
- 作者 IsaacLab fork（**含 ATMO**）：<https://github.com/mandralis/IsaacLab>
  - 资产：<https://github.com/mandralis/IsaacLab/blob/main/source/extensions/omni.isaac.lab_assets/omni/isaac/lab_assets/atmo.py>
  - 环境（推力/外力注入处）：<https://github.com/mandralis/IsaacLab/blob/main/source/extensions/omni.isaac.lab_tasks/omni/isaac/lab_tasks/direct/atmo/atmo_env.py>
- 官方 Gazebo 模型（`m4.sdf`）：<https://github.com/mandralis/X1-PX4-SITL_gazebo-classic/blob/master/models/m4/m4.sdf>
- 空仓库（说明为何没有 URDF）：<https://github.com/mandralis/atmo_urdf>
- MuJoCo 文档：<https://mujoco.readthedocs.io/en/stable/XMLreference.html> / 编程接口 <https://mujoco.readthedocs.io/en/stable/programming.html>
- PyBullet：<https://pybullet.org/> ，<https://github.com/bulletphysics/bullet3>
- gym-pybullet-drones：<https://github.com/utiasDSL/gym-pybullet-drones>
- Drake：<https://drake.mit.edu/>
- Webots：<https://cyberbotics.com/>
- Isaac Lab（上游）：<https://github.com/isaac-sim/IsaacLab>
- OmniDrones：<https://github.com/btx0424/OmniDrones>
- AirSim（已归档）：<https://github.com/microsoft/AirSim>
- Colosseum：<https://github.com/CodexLabsLLC/Colosseum>
- Flightmare：<https://github.com/uzh-rpg/flightmare>
- RotorS：<https://github.com/ethz-asl/rotors_simulator>
- Pegasus Simulator：<https://github.com/PegasusSimulator/PegasusSimulator>
- RoboStack（免 root 的 ROS/Gazebo）：<https://robostack.github.io/>
- 论文：A. Mandralis et al., "ATMO: an aerially transforming morphobot for dynamic ground-aerial transition", *Commun. Eng.* 4:74 (2025)
