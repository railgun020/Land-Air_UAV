# PX4 SITL + Gazebo classic 复现记录（iris + m4）

> 执行清单见 [`../HANDOVER_NEXT.md`](../HANDOVER_NEXT.md)；模型审计见 [`../gazebo_sim/MODEL_AUDIT.md`](../gazebo_sim/MODEL_AUDIT.md)。

> 状态：2026-10-27。iris 基线、**m4 悬停**、**m4 Offboard** 均已跑通。
> m4 使用 `gazebo_sim/px4_models/m4/m4.sdf` + airframe `10021_gazebo-classic_m4`；
> 悬停版固定臂、禁用轮/臂辅助通道，不用于轮地/变形证据。

## m4 快速启动

```bash
bash px4_sitl/run_m4_sitl.sh       # 显式 gzserver + spawn m4 + PX4
```

另开终端：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=42 GEOGRAPHICLIB_DATA=/home/zy/data/zy-data/geographiclib
ros2 launch mavros px4.launch fcu_url:=udp://:14540@127.0.0.1:14580
/usr/bin/python3 px4_sitl/offboard_hold.py
```

验收数据：`px4_sitl/out/m4_verification.txt`、`px4_sitl/out/offboard_hold.csv`；
视频：`gazebo_sim/out/m4_hover_offboard.mp4`。

## 1. 环境

| 项 | 值 |
|---|---|
| PX4-Autopilot | `/home/zy/data/zy-data/PX4-Autopilot`，commit `1555f2b`（2024-08-21） |
| 构建目录 | `/home/zy/data/zy-data/PX4-Autopilot/build/px4_sitl_default` |
| Gazebo | 系统 `gazebo 11.10.2`（`gzserver`） |
| MAVROS | `ros-humble-mavros 2.16.0` |
| ROS | Humble，`ROS_DOMAIN_ID=42` |
| 地理数据集 | `/home/zy/data/zy-data/geographiclib/geoids/egm96-5.pgm` |

## 2. 启动 PX4 + Gazebo（无头）

```bash
unset LD_LIBRARY_PATH
cd /home/zy/data/zy-data/PX4-Autopilot
export TMPDIR=/home/zy/data/zy-data/tmp
mkdir -p "$TMPDIR"
HEADLESS=1 NO_PXH=1 PX4_SIM_MODEL=iris make px4_sitl gazebo-classic
```

说明：`NO_PXH=1` 把 PX4 以 `-d` 启动，避免交互式 pxh 提示刷屏；`HEADLESS=1` 不启动 gzclient。

## 3. 启动 MAVROS

```bash
unset LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=42
export GEOGRAPHICLIB_DATA=/home/zy/data/zy-data/geographiclib
ros2 launch mavros px4.launch fcu_url:=udp://:14540@127.0.0.1:14580
```

## 4. 飞行命令（已验证）

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=42
# 1) 进入自动起飞模式
ros2 service call /mavros/set_mode mavros_msgs/srv/SetMode "{custom_mode: AUTO.TAKEOFF}"
# 2) 解锁（PX4 随后自动起飞）
ros2 service call /mavros/cmd/arming mavros_msgs/srv/CommandBool "{value: true}"
# 3) 悬停约 10 s 后着陆
ros2 service call /mavros/set_mode mavros_msgs/srv/SetMode "{custom_mode: AUTO.LAND}"
```

## 5. 实测证据（2026-10-21 两轮）

- `AUTO.TAKEOFF` → `mode_sent=True`；`arming` → `success=True, result=0`。
- 悬停：`/mavros/global_position/rel_alt = 1.726 m`（另一轮 1.768 m）。
- `AUTO.LAND` → `mode_sent=True`；最终 `/mavros/state`：`armed=false, connected=true, mode=AUTO.LOITER`。
- Gazebo 最终位姿：`gz model -m iris -p` → `x=1.026, y=0.736, z=0.1045 m`（地面静止）。
- 飞行日志：`out/px4_flight.csv`（556 行，0.05 s 采样，含 t/x/y/z/rel_alt/armed/mode）。
- 曲线：`out/px4_flight_plot.png`（起飞→1.9 m→悬停 1.7 m→着陆；末端 EKF 局部原点重置造成的负值已裁到 0）。

## 6. 已知问题

1. `AUTO.LAND` 末端 `/mavros/local_position` / `rel_alt` 会出现负值（PX4 EKF 局部原点重置），但 Gazebo 模型最终 z=0.1045 m 且 `armed=false`，说明已真实落地。
2. 本机 Xvfb 下 Gazebo GUI（`gzclient`）3D 视口不稳定，经常只出 GUI 框和黑场景；无头 gzserver 物理与传感器数据正常。复现飞行以 MAVROS 日志/CSV 为准。
3. MAVROS 必须设置 `GEOGRAPHICLIB_DATA`，否则因缺 `egm96-5.pgm` 启动即 abort。

## 7. m4 已验证结果

- 悬停 z=2.1417 m，roll=0.0322，pitch=0.0281。
- Offboard 30 Hz、177 样本/6 s，z=1.4973–1.5569 m。
- AUTO.LAND 后 z=0.0478 m、直立、`armed=false`。
- 详见 `out/m4_verification.txt`、`out/offboard_hold.csv`、`../gazebo_sim/MODEL_AUDIT.md`。

## 8. 下一步

轮地驱动与变形机构需另建模型，并加接触/滑移/对称验收；悬停模型不可作为这两项证据。
