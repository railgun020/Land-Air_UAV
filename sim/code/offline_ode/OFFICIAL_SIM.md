# 官方仿真链路调研（2025-10，联网核查）

**一句话结论：官方 Gazebo 链路能装、能飞，但仿真里没有“变形 + 地面效应 + 轮式着陆”，因此无法复现论文的 dynamic wheel landing；本目录的离线闭环仿真补的正是这一块。**

## 核查证据

| 项 | 结果 |
|---|---|
| `mandralis/ATMO` | 只有 ROS2 节点（`*_controller_sim.py` 是 PX4 消息管道），仓库内无 SDF/URDF/网格；单 commit、无 tag |
| `mandralis/atmo_urdf` | **空仓库**（0 commit） |
| `mandralis/X1-PX4-SITL_gazebo-classic` | PX4 `sitl_gazebo` 的 fork；含 `models/m4/m4.sdf`（800 行：4 旋翼 + 4 轮 + 2 臂），仅标准 `libgazebo_motor_model` 等插件，`motorNumber` 只到 3 |
| SDF 几何 vs 论文参数 | `armr_to_rotor0=(0.16491,-0.13673,0.069563)`、臂关节 `z=0.094`、轮关节 `z=0.034438`（轮半径 0.125）→ 与 `parameters.py` 的 `r_AR1`、`h_bot_pivot`、`l_pivot_wheel` 一致 |
| `mandralis/X1-PX4` | 固件 fork；`ROMFS/px4fmu_common/init.d-posix/airframes/10020_gazebo-classic_m4` 是**纯四旋翼**（`CA_AIRFRAME 0`、4 rotors、CT 29、KM 0.09） |
| `tilt_controller_sim.py` | 倾角 φ 仅在软件里积分后发布；Gazebo 中臂/轮不参与动力学，SITL fork 也无 tilt/wheel 插件 |
| 本机环境 | 无 sudo、无 ROS2、无 Gazebo；但 RoboStack `ros-humble-ros-base` 与 conda-forge `gazebo 11.15.1` 均可用（conda 装不需要 root） |

## 若一定要跑官方链路（估计 2–4 小时，且仍不会模拟变形/GE）

```bash
# 1) 免 root 装 ROS2 Humble + Gazebo classic
conda create -n atmo -c conda-forge -c robostack-humble ros-humble-ros-base gazebo cmake ninja colcon-common-extensions

# 2) 固件 + 仿真器 fork
git clone https://github.com/mandralis/X1-PX4 && cd X1-PX4 && git submodule update --init --recursive
git clone https://github.com/mandralis/X1-PX4-SITL_gazebo-classic
# 放到 PX4 期望的 Tools/simulation/gazebo-classic/sitl_gazebo-classic 后再 make px4_sitl gazebo-classic

# 3) uXRCE-DDS agent（可编到本地前缀）+ acados（源码编译，约 10 分钟）

# 4) colcon build atmo_ws（需 export ATMO=<repo>），再 ros2 launch atmo sim.launch.py
```

## 阻塞点 / 注意

- `launch_mpc.sh` 写死 `/opt/ros/foxy/...`，而作者后续仓库 `x1m4` 用的是 **Humble**；Ubuntu 22.04 上要用 Humble，需改 launch 与少量 API。
- `atmo/mpc/parameters.py` 有排序 bug（`T_max` 引用尚未定义的 `kT`），直接 `import` 会 `KeyError: 'kT'`；本目录 `atmo_model.py` 在加载时绕过该行，未改动官方仓库。
- 仿真中没有地面效应模型，所以“靠 GE 压住落地速度”的现象在该仿真里不会出现；论文的 landing 结果本身也是真机实验。

## 参考链接

- https://github.com/mandralis/ATMO
- https://github.com/mandralis/X1-PX4
- https://github.com/mandralis/X1-PX4-SITL_gazebo-classic  （`models/m4/m4.sdf`）
- https://github.com/mandralis/atmo_urdf  （空仓库）
- https://github.com/mandralis/x1m4  （ATMO 代码的前身工作区，ROS2 Humble）
