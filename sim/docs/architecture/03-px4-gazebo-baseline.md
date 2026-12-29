# PX4 SITL + Gazebo classic + MAVROS：iris 与 m4

> 状态：2026-10-27。iris 基线、m4 悬停、m4 Offboard 均已跑通；录像改用模型内嵌 chase camera。代码/记录：`px4_sitl/`、`gazebo_sim/MODEL_AUDIT.md`。

## 1. 目标与边界

本模块先复现 PX4 官方 `iris` 机型的最小闭环：

```
PX4 SITL (px4 -d) <-> Gazebo classic 11.10.2 (gzserver empty.world)
        <-> MAVROS 2.16.0 (UDP 14540/14580) <-> ROS 2 Humble
```

验收动作：`AUTO.TAKEOFF` → `arm` → 悬停 → `AUTO.LAND` → `disarm`。

## 1.1 m4 接入与验证（2026-10-27）

- m4 模型：`gazebo_sim/px4_models/m4/m4.sdf`；airframe：`10021_gazebo-classic_m4`（SYS_AUTOSTART=10021）。
- 修复：IMU/GPS 非法 joint parent、缺失轮网格、轮盘水平安装、机架碰撞先着地、PX4 `CA_ROTOR*_PY` 的 FLU/FRD 符号、辅助轮/臂通道默认 -10 rad/s。
- 悬停：z=2.1417 m，roll=0.0322 rad，pitch=0.0281 rad。
- Offboard：30 Hz 位置设定，177 样本/6 s，z=1.497–1.557 m。
- AUTO.LAND 后 z=0.0478 m，直立，`armed=false`。
- 录像：`gazebo_sim/out/m4_hover_offboard.mp4`（960×540/15 fps）。

**边界**：悬停模型把臂固定为零位，仅验证 PX4 四旋翼飞行；轮式行驶、变形、GE、轮地接触动力学不在该模型内。本模块的 Gazebo 模型不复制 MuJoCo 的轮地证据。`

## 2. 环境

| 项 | 值 |
|---|---|
| PX4-Autopilot | `/home/zy/data/zy-data/PX4-Autopilot`，commit `1555f2b` |
| Gazebo | 系统 `gazebo 11.10.2` / `gzserver` |
| MAVROS | `ros-humble-mavros 2.16.0` |
| ROS | Humble；`ROS_DOMAIN_ID=42` |
| 地理数据集 | `/home/zy/data/zy-data/geographiclib/geoids/egm96-5.pgm` |

## 3. 启动链

### 3.1 PX4 + Gazebo（无头）

```bash
unset LD_LIBRARY_PATH
cd /home/zy/data/zy-data/PX4-Autopilot
export TMPDIR=/home/zy/data/zy-data/tmp
HEADLESS=1 NO_PXH=1 PX4_SIM_MODEL=iris make px4_sitl gazebo-classic
```

- `NO_PXH=1`：`sitl_run.sh` 给 PX4 传 `-d`，避免 `pxh>` 提示在无 tty 下刷屏。
- `HEADLESS=1`：不启动 gzclient；gzserver 仍加载 `empty.world` 并生成 `iris`。
- 成功标志：日志出现 `Ready for takeoff!`，`gz topic -l` 出现 `/gazebo/default/iris/groundtruth`。

### 3.2 MAVROS

```bash
unset LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=42
export GEOGRAPHICLIB_DATA=/home/zy/data/zy-data/geographiclib
ros2 launch mavros px4.launch fcu_url:=udp://:14540@127.0.0.1:14580
```

`GEOGRAPHICLIB_DATA` 必须指向含 `geoids/egm96-5.pgm` 的目录；系统 `/usr/share/GeographicLib` 无写权限。

## 4. 飞行命令

```bash
ros2 service call /mavros/set_mode mavros_msgs/srv/SetMode "{custom_mode: AUTO.TAKEOFF}"
ros2 service call /mavros/cmd/arming mavros_msgs/srv/CommandBool "{value: true}"
# 悬停 10 s
ros2 service call /mavros/set_mode mavros_msgs/srv/SetMode "{custom_mode: AUTO.LAND}"
```

## 5. 实测证据

- `AUTO.TAKEOFF`: `mode_sent=True`；`arming`: `success=True, result=0`。
- 悬停：`/mavros/global_position/rel_alt = 1.726 m`。
- 最终 `/mavros/state`: `connected=true, armed=false, mode=AUTO.LOITER, system_status=3`。
- Gazebo 最终位姿：`gz model -m iris -p` → `1.02625 0.735771 0.104544` m。
- `out/px4_flight.csv`: 556 行，0.05 s 采样；`out/px4_flight_plot.png`: 起飞-悬停-着陆曲线。

## 6. 已知问题 / 解释

1. **AUTO.LAND 末端局部高度为负**：PX4 EKF 局部原点在触地/disarm 附近重置，`local_position.z` 与 `rel_alt` 会出现约 -1.5 m 的瞬态；Gazebo 模型位姿仍为地面上方 0.1045 m，`armed=false`。验收以 Gazebo 位姿 + disarm 状态为准，曲线中负值仅作参考。
2. **Xvfb 下 gzclient 3D 视口不稳定**：经常只显示 GUI 框架或黑场景；无头 gzserver 的物理、MAVLink、传感器数据均正常。复现飞行用 MAVROS 日志/CSV。
3. **地理数据集**：MAVROS 默认查 `/usr/share/GeographicLib`，无 sudo 时用 `GEOGRAPHICLIB_DATA` 指向本地数据集。

## 7. 复现脚本

- `px4_sitl/run_iris_demo.sh`：启动 logger → 调 MAVROS 服务 → 等待日志 → 出图。
- `px4_sitl/flight_test.sh`：纯飞行动作（不负责启动 PX4/MAVROS）。
- `px4_sitl/px4_flight_logger.py`：订阅 `/mavros/state`、`/mavros/local_position/pose`、`/mavros/global_position/rel_alt`，写 CSV。
- `px4_sitl/plot_flight.py`：CSV → PNG。

## 8. 下一步

1. 建立独立的 m4 **轮地驱动**模型：保留 revolute 臂、受控轮驱，并验收四轮接触力、轮速-车速一致性、滑移界限。
2. 建立独立的**变形机构**模型，验证蜗轮自锁与左右对称，不与悬停模型混用。
3. MuJoCo 侧统一质量/惯量/轮几何后再重跑；旧结果标记为待复核，不作证据。
4. 若后续迁移新 Gazebo，需重做 airframe/模型/插件，不可原样搬 Gazebo classic SDF。