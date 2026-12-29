# ATMO 陆空两模态无人机仿真 —— 交接文档（HANDOVER）

> **下一会话先读：`HANDOVER_NEXT.md`（已知问题、优先级、执行顺序）。**

> 面向下一个会话：先读本文件；再看 docs/program-notebook.md（中枢索引）与 mujoco_sim/DEMOS.md（demo 细节）。
> 最后更新：2026-10-22（PX4/Gazebo iris 基线完成；下一会话交接见 HANDOVER_NEXT.md）。

## 0. 一句话状态

- **MuJoCo 路线（主力，物理级）**：已完成。四臂 split 拓扑 + 载荷分配闭环 + 两轮着地飞行爬坡；**本轮新增完整飞行闭环（行驶→起飞→巡航→返航→着陆→行驶）与 61.8 s 1080p 行为 DEMO**。
- **ROS2 官方路线（控制器级）**：本轮已编译并跑通。colcon 三包全绿，NMPC 实时求解 2.4 ms/次、9338 次 status=0。
- **PX4 / Gazebo**：系统 Gazebo 11.10.2 + MAVROS 2.16.0；PX4-Autopilot 已编译，官方 **iris 基线起飞→悬停→着陆**已在 PX4 SITL + Gazebo classic + MAVROS 上跑通（遥测日志见 `px4_sitl/out/`）。
- **下一个会话要做**：按 HANDOVER_NEXT.md 解决已知问题，核心目标是把 ATMO m4 模型/airframe 接入 PX4 SITL，跑 ATMO 悬停/offboard；工程迁 ASCII 路径（可选）。

## 1. 环境与硬约束（都实测过）

| 项 | 状态 |
|---|---|
| OS / Python | Ubuntu 22.04，系统 python3.10（casadi 3.8 via pip --user） |
| MuJoCo | ~/项目/机器人/atmo_simv/bin/python（mujoco 3.16，venv --system-site-packages） |
| 渲染（MuJoCo） | **EGL 离屏可用**：MUJOCO_GL=egl；**GLFW 窗口不可用**（GLX BadValue） |
| 渲染（Gazebo） | 系统 Gazebo 11.10.2；Xvfb 下 gzserver+gzclient 可存活并出 H.264（conda 版仍可能受中文路径影响） |
| ROS2 | Humble 已装（/opt/ros/humble）；colcon 可用 |
| acados | 源码编到 ~/acados（lib/libacados.so 存在）；Python 接口已 pip install --user -e |
| 其他 | ffmpeg（h264 可用）、node v22 / bun、Xvfb、无 sudo 默认（用户可 sudo） |
| 硬约束 | 工作区路径含中文 `/home/zy/学校/课设` —— **ROS2/colcon/rosidl 会截断路径**（见 §5） |

## 2. 两条路线的进度

### 2.1 MuJoCo（物理级，已完成）
- atmo.xml / atmo_slope.xml：官方 m4.sdf 几何的**两臂**拓扑（demo ①②③ 用）。
- atmo_split.xml / atmo_split_slope.xml：**四独立臂** topology（demo ⑤ 用），build_split.py 生成。
- 四个 demo：landing.py / demo_takeoff.py / demo_slope.py / demo_split.py（run_all.sh 串联）。
- 视频：mujoco_sim/out/videos/{landing,takeoff,slope,split}.mp4，由 record.py（EGL+ffmpeg）渲染。

### 2.2 ROS2（控制器级，本轮跑通）
- 官方仓库 ATMO/atmo_ws 的副本在 **/home/zy/项目/机器人/ATMO_ros2**（ASCII 路径，必须在这里编）。
- 结果：colcon build 绿；ros2 launch atmo sim.launch.py 起 mpc_controller_sim + tilt_controller_sim 无错。
- 尚未接入 PX4 uORB 话题，所以只有求解、没有飞行轨迹。

### 2.3 Gazebo / PX4（iris 基线已通）
- 系统 Gazebo 11.10.2 + libgazebo-dev + mavros 2.16.0 已装；PX4-Autopilot 已编译（`/home/zy/data/zy-data/PX4-Autopilot`，commit `1555f2b`）。
- 官方 iris 机型已跑通 `AUTO.TAKEOFF → 悬停 → AUTO.LAND → disarm`，MAVROS 端收到 `connected=true`、悬停 `rel_alt=1.726 m`。

## 3. 关键数字（可直接引用）

### 3.1 split 两轮着地飞行爬坡（current control law）
| 指标 | 25 度 | 35 度 |
|---|---|---|
| 后轮法向力 | 0.00 N | 0.00 N |
| 前轮法向力 | 31.1 N | 31.4 N |
| 四轮同时接触比例 | 0.218 | 0.153 |
| 俯仰相对 th_ref 偏差 | 1.71 deg | 1.74 deg |
| 爬坡 dx | 2.70 m | 3.45 m |
| 前后推力轴夹角 | 89.99 deg | 90.00 deg |
| 轮毂稳态扭矩 | 0.017 N.m | 0.191 N.m |

### 3.2 四段 MP4（mujoco_sim/out/videos/）
landing 350 帧/14.00 s/0.18 MB；takeoff 410/16.40/0.28；slope 333/13.32/0.34；split 392/15.68/0.42（全 640x480 @25 fps, h264）。

### 3.3 ROS2 控制器级（100 s 采样）
9479 次求解发布，9338 次 mpc_status=0，约 2.4 ms/次，发布 u=[0.4695 0.4868 0.4695 0.4868]（与 MuJoCo 悬停 0.478 一致）。

## 4. split 控制律（当前生效常数）

四回路（demo_split.py）：
- 后旋翼：前馈 U_REAR_CLIMB=0.45 + 俯仰 PD（KP_PITCH=1.20/rad，KD 0.03，死区 4 deg，d_u 限幅 +-0.15）+ 后轮法向力 PI（N_REAR_REF=0.5 N，KP_LOAD 0.03，KI_LOAD 0.008，低通 0.12 s）。
- 前旋翼：速度环 KP_VF=0.9 + 坡度前馈 0.006/deg（**仅在 N_rear>3 N 时以 1.5 s 常数累积，上限 0.08，脱地时 0.3 s 归零**）。
- 轮毂：扭矩 PI（KP_TAU 2.0，KI_TAU 0.8，TAU_MAX 1.6）。
- 姿态：trim 末尾冻结 **th_ref**，爬坡段用它做固定参考（GAMMA_TAU_CLIMB=1e9 即不再自适应）。这一条是"后轮能离地而不翻车"的关键。

**回滚到四轮模式**（未在本轮姿态控制器加入后重新验证，仅作参考）：N_REAR_REF=8.0、GAMMA_TAU_CLIMB=2.0，并关闭 th_ref 分支。

## 5. ROS2 链路：根因与 6 处修复（下一个会话必读）

**根因**：工作区路径含中文。rosidl 生成后引用路径被截成 /ATMO/atmo_ws/...，元组缺 ':' 分隔，导致 rosidl_generate_interfaces.cmake:240 的 list(GET ... 1) 报 "list index 1 out of range"。对照实验：custom_msgs 复制到 /tmp/tw（ASCII）后 6.11 s 编译通过。
**解决**：cp -r 到 /home/zy/项目/机器人/ATMO_ros2 再编（原中文目录保持不动）。

六处修复（按遇到顺序）：
1. src/custom_msgs/msg/LoadCell.msg 是 **CRLF**，转 LF（其他 msg 也要检查）。
2. 构建需 export ATMO=/home/zy/项目/机器人/ATMO_ros2。
3. LD_LIBRARY_PATH 不能覆盖：**先 source /opt/ros/humble/setup.bash，再 export LD_LIBRARY_PATH=/home/zy/项目/机器人/acados/lib:$LD_LIBRARY_PATH**（顺序错了会 ImportError: librcl_action.so）。
4. 之前 120 s 超时打断，px4_msgs 的 install 不完整（缺 share/px4_msgs/package.sh）→ 单独 colcon build --packages-select px4_msgs 重装。
5. 官方 bug：src/atmo/atmo/mpc/mpc.py:35 多一个右括号（export_robot_model())）。
6. 官方 bug：src/atmo/atmo/mpc/parameters.py 里 T_max=4*kT 写在 kT 定义之前（KeyError: 'kT'）→ 移到 kT 之后。
另：~/acados/interfaces/acados_template 需 pip install --user -e .；首次运行会现场 cc 编译 acados 求解器（正常）。

复现命令见 HANDOVER 旧 §8.3 或直接：
    cp -r "/home/zy/学校/课设/ATMO" /home/zy/项目/机器人/ATMO_ros2
    cd /home/zy/项目/机器人/ATMO_ros2/atmo_ws
    source /opt/ros/humble/setup.bash
    export ATMO=/home/zy/项目/机器人/ATMO_ros2
    unset LD_LIBRARY_PATH
    colcon build --symlink-install
    source install/setup.bash
    export ACADOS_SOURCE_DIR=/home/zy/项目/机器人/acados
    export LD_LIBRARY_PATH=/home/zy/项目/机器人/acados/lib:$LD_LIBRARY_PATH
    ros2 launch atmo sim.launch.py

## 6. 目录地图（相对 /home/zy/学校/课设）

    sim/               离线 ODE（论文 dynamics + NMPC，casadi/IPOPT）
    mujoco_sim/        MuJoCo 主力：build_atmo.py / build_split.py / 四个 demo / record.py / view_split.py / check_split.py / sweep_split.py
    mujoco_sim/out/    交付物：demo_split.{png,gif,npz}、videos/{4 mp4 + frames/}、dev/（调试残留）
    gazebo_sim/        官方 Gazebo 路线半成品（atmo.world、libatmo_plugin.so）
    ATMO/              官方仓库原样（中文路径，**不要在这里 colcon build**）
    docs/              program-notebook.md + architecture/01-split-model-and-control.md
    HANDOVER.md        本文件
    /home/zy/项目/机器人/ATMO_ros2  ROS2 可编译副本（ASCII）
    ~/acados           acados 源码构建

## 7. 已知问题 / 未验证

1. morph 变形段 wheels_min=0（瞬时整车离地，全坡度）；已试预载/速度/时长/刹车上限均无效，需结构性改造（前后错开折腿或车轮滑移容差）。
2. 35 度 morph 段 vx_min 约 -0.26 m/s（后退滑移）；25 度约 -0.08。
3. mujoco_sim/DEMOS.md §5.4/§5.5 正文数字仍是更早一版（四轮模式 3.2 N/47%），文末有进展记录；需要的话同步一次。
4. view_split.py 的 window 模式（launch_passive）本机无法验证（GLX 不可用），只有 --stream 验证过。
5. split.mp4 绑定某一次 out/demo_split.npz；重跑 demo_split.py 后需重渲：
   ~/项目/机器人/atmo_simv/bin/python record.py --npz out/demo_split.npz --split-look --slope auto --out out/videos/split.mp4
6. drive_controller_sim 未单独启动验证（sim.launch.py 只起 mpc + tilt + rosbag）。
7. 系统版 Gazebo 11.10.2 + PX4-Autopilot 已编译；iris 基线已通。遗留问题是 gzclient 3D 视口不稳定、ATMO m4/offboard 未接入。

## 8. 下一步（用户的 2 和 3）

### 目标 2：PX4 SITL + Gazebo classic + MAVROS 打通完整飞行

> 2026-10-22 更新：步骤 1/2/5 已完成；iris 基线已通。下一步从步骤 3（替换 ATMO m4）开始。
风险提示：即使跑通，Gazebo 里臂/轮**不参与动力学**，φ 只是软件积分 → 仍看不到动轮着陆/GE/轮地接触。物理级证据只能来自 MuJoCo。
建议顺序（每步先验证再进下一步）：
1. ~~sudo apt install gazebo libgazebo-dev~~ 已装（11.10.2）；Xvfb 下已验证可出图。
2. PX4：git clone --recursive https://github.com/PX4/PX4-Autopilot（用支持 gazebo-classic 的版本），make px4_sitl gazebo-classic 先跑通原生机型。
3. 换官方 m4 模型：把 ref/px4sitl/models/m4（或 gazebo_sim/models/m4）放进 PX4 的 sitl_gazebo/models，用官方 fork 的 airframe 10020_gazebo-classic_m4。
4. 桥接：px4_msgs 走 uXRCE-DDS（PX4 v1.14+），需要起 MicroXRCEAgent 且端口与 PX4 配置一致 —— **此步未在本会话验证**，是 sim 节点收到数据的必要条件。
5. MAVROS（若走 MAVLink 路线）：sudo apt install ros-humble-mavros ros-humble-mavros-extras + geographiclib 数据集脚本。
6. 起来后：ros2 launch atmo sim.launch.py，用 ros2 topic hz /px4_msgs 类话题确认闭环。

### 目标 3：工程迁到 ASCII 路径
建议整体迁移（不止 ATMO）：rsync -a "/home/zy/学校/课设/" /home/zy/atmo_course/，然后修正 HANDOVER.md / DEMOS.md / 脚本里的绝对路径引用；MuJoCo 侧对中文路径没意见，但迁移后两边统一更好维护。

## 9. 排障速查（本轮踩过的坑）

- colcon 报 list index 1 out of range + /ATMO/... 路径 → 路径含中文，换 ASCII 路径。
- ImportError: librcl_action.so → LD_LIBRARY_PATH 覆盖了 ROS 的，改成先 source 再 prepend。
- ModuleNotFoundError: acados_template → pip install --user -e ~/acados/interfaces/acados_template。
- KeyError: 'kT' → parameters.py 的 T_max 顺序（官方 bug）。
- SyntaxError: unmatched ')' → mpc.py:35 官方 bug。
- atmo 报缺 share/px4_msgs/package.sh → px4_msgs 的 install 没跑完，重装该包。
- MuJoCo 无窗口 → 用 MUJOCO_GL=egl + record.py / view_split.py --stream。
- matplotlib 写 ~/.config 失败 → export MPLCONFIGDIR=/tmp/mpl。


---

## 10. 2026-10-21 增补：MuJoCo 完整飞行 + 行为 DEMO

### 10.1 交付物

| 文件 | 内容 |
|---|---|
| mujoco_sim/out/videos/atmo_behavior_demo.mp4 | **最终成片**：1920×1080 / 30 fps / H.264 / 61.834 s / 23.3 MB；片头 + 完整飞行 + 章节卡 + 四臂分裂爬坡 + 片尾 |
| mujoco_sim/out/demo_flight.npz | 完整飞行 50 Hz 轨迹（1826 状态，36.5 s，含 qpos/qvel/p/v/pitch/T/phase） |
| mujoco_sim/demo_flight_split.py | 完整飞行任务状态机（MuJoCo 物理，50 Hz 控制） |
| mujoco_sim/flight_ctrl.py | 几何位置/姿态飞行控制器（推力矢量 + 姿态力矩） |
| mujoco_sim/make_showcase.py | 由物理 MJCF 生成纯视觉 MJCF（skybox/网格/材质/STL 轮毂与桨叶，不改物理） |
| mujoco_sim/record_showcase.py | 1080p EGL 渲染 + PIL HUD + ffmpeg 编排/合成 |

### 10.2 完整飞行任务

```bash
cd /home/zy/学校/课设/mujoco_sim
~/项目/机器人/atmo_simv/bin/python demo_flight_split.py --verbose --save-qpos
MUJOCO_GL=egl ~/项目/机器人/atmo_simv/bin/python record_showcase.py
```

阶段：drive → brake → takeoff → hover1 → outbound → hover2 → return → hover3 → land → settle → drive2。

验收数字（demo_flight.npz）：
- 连续任务 36.5 s；起飞到触地 airtime 27.32 s；最大高度 **2.396 m**；最大速度 **1.210 m/s**；最大 |pitch| **6.08°**；最大 |roll| **0.58°**；无发散。
- 起飞、巡航、返航、下降、触地、再行驶均在同一个 MuJoCo 世界内连续完成；轮地接触与四旋翼推力同一套物理。
- 成片同时包含 split 爬坡章：demo_split.npz 的 25° 坡，climb_dx=2.699 m，前后推力轴 89.99°。

### 10.3 重要修复：record.py 自由关节四元数地址错误

旧版 `record.py` 的 `free_joint_adr()` 返回自由关节的**位置地址**，随后把 `[x,y,z,qw]` 当成四元数做符号连续化和归一化；结果 qpos 位置被缩放/翻转，所有旧 640×480 MP4 的机体位置和相机跟随都可能被污染。

已改为 `free_joint_quat_adr()`（返回 `jnt_qposadr+3`），只处理 quaternion 块，不再触碰 x/y/z。**旧的 landing/takeoff/slope/split.mp4 是修复前渲染的，建议重渲**：

```bash
cd mujoco_sim
MUJOCO_GL=egl ~/项目/机器人/atmo_simv/bin/python record.py --npz out/demo_takeoff.npz --model atmo.xml --tint vehicle --grey-floor --out out/videos/takeoff.mp4
MUJOCO_GL=egl ~/项目/机器人/atmo_simv/bin/python record.py --npz out/demo_split.npz --split-look --slope auto --out out/videos/split.mp4
```

### 10.4 PX4 / Gazebo 现状

- 系统 `gazebo 11.10.2`、`libgazebo-dev`（含 `gazebo-config.cmake`）、`mavros 2.16.0` 已安装；Xvfb 下 gzserver+gzclient 可存活并出 H.264。
- PX4-Autopilot 已编译，iris 基线已跑通（详见 §11）；ATMO m4 尚未接入。即使接入，Gazebo 中臂/轮不参与动力学，无法替代 MuJoCo 的轮地接触/变形证据。
- 本轮结论：**行为 DEMO 以 MuJoCo 物理级为准**；PX4 仅作为后续控制器/通信链路验证，不作为本视频的物理依据。


---

## 11. 2026-10-21 增补：PX4 SITL + Gazebo classic + MAVROS iris 基线

### 11.1 已验证链路

```
PX4 SITL (px4 -d) <-> Gazebo classic 11.10.2 (gzserver empty.world)
        <-> MAVROS 2.16.0 (UDP 14540/14580) <-> ROS 2 Humble
```

- PX4 源码/构建：`/home/zy/data/zy-data/PX4-Autopilot`，commit `1555f2b`，构建目录 `build/px4_sitl_default`。
- 启动：`HEADLESS=1 NO_PXH=1 PX4_SIM_MODEL=iris make px4_sitl gazebo-classic`（`NO_PXH=1` 传 `-d`，避免无 tty 时 pxh 刷屏）。
- MAVROS：`GEOGRAPHICLIB_DATA=/home/zy/data/zy-data/geographiclib ros2 launch mavros px4.launch fcu_url:=udp://:14540@127.0.0.1:14580`。
- 动作：`set_mode AUTO.TAKEOFF` → `cmd/arming true` → 悬停 → `set_mode AUTO.LAND` → `armed=false`。

### 11.2 证据与交付

| 文件 | 内容 |
|---|---|
| `px4_sitl/README.md` | 复现步骤、已知问题 |
| `px4_sitl/run_iris_demo.sh` | 启动 logger → 调 MAVROS → 出图（需先起 PX4 与 MAVROS） |
| `px4_sitl/px4_flight_logger.py` | 订阅 state/pose/rel_alt，写 CSV（0.05 s 采样） |
| `px4_sitl/out/px4_flight.csv` | 556 行飞行日志 |
| `px4_sitl/out/px4_flight_plot.png` | 起飞-悬停-着陆曲线 |
| `docs/architecture/03-px4-gazebo-baseline.md` | 链路/证据/边界 |

实测：`AUTO.TAKEOFF` 与 `AUTO.LAND` 均 `mode_sent=True`；`arming` `success=True`；悬停 `rel_alt=1.726 m`；最终 `armed=false, mode=AUTO.LOITER`；Gazebo 位姿 `z=0.1045 m`。

### 11.3 已知问题

1. `AUTO.LAND` 末端 MAVROS 局部高度出现约 -1.5 m 瞬态（PX4 EKF 原点重置）；Gazebo 位姿仍在地面，`armed=false`。验收以 Gazebo 位姿 + disarm 为准。
2. Xvfb 下 `gzclient` 3D 视口不稳定（常黑屏），但无头 gzserver 的物理/MAVLink/传感器数据正常。
3. MAVROS 缺 `egm96-5.pgm` 会 abort；已用本地 `GEOGRAPHICLIB_DATA` 绕过。

### 11.4 下一步

1. 将 `gazebo_sim/models/m4` 放进 PX4 Gazebo 模型路径，添加 `10020_gazebo-classic_m4` airframe。
2. 先跑 m4 悬停，再通过 MAVROS `/mavros/setpoint_raw/local` 或 uXRCE-DDS 接入 ATMO 控制器。
3. Gazebo 不包含 ATMO 臂/轮接触与变形，物理级行为证据仍以 MuJoCo 为准。
