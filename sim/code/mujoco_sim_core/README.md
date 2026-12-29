# MuJoCo MVP —— ATMO 动轮着陆（变形 + 地面效应 + 轮地接触）

为什么走这条路：官方 Gazebo/PX4 链路只仿真"四旋翼 + 软件倾角"（见 ../sim/OFFICIAL_SIM.md），
而 conda 版 Gazebo classic 在无 X 显示环境下渲染子系统初始化失败（conda-forge 无 xorg-server/Xvfb 包）。
MuJoCo 只需 `pip install mujoco`（免 sudo、无渲染、可 1 kHz），且变形关节、轮地接触、外力注入都是原生的。

## 组成
| 文件 | 作用 |
|---|---|
| `atmo.xml` | 按官方 `m4.sdf` + 论文 `parameters.py` 生成的 MJCF：base 2.33 kg / 2×arm 1.537 kg / 4×rotor / 4×wheel(r=0.125, 薄圆柱)；臂为 x 轴铰链，位置执行器模拟蜗轮自锁 |
| `build_atmo.py` | 重新生成 `atmo.xml` |
| `check_model.py` | 静置标定：不同倾角下的支撑高度 z_rest(φ) |
| `landing.py` | 闭环：MuJoCo 物理(1 kHz) + 论文 MPC(sim/nmpc2.py, 50 Hz) + 经验地面效应 |
| `demo_flight_split.py` / `flight_ctrl.py` | 四臂 split 构型的**完整飞行闭环**：行驶 → 垂直起飞 → 前飞巡航 → 返航 → 着陆 → 再行驶（36.5 s；几何位置/姿态环，不是 NMPC） |
| `plot_compare.py` | GE on/off 对比图 |

## 关键实现
- **推力**：每旋翼 `F = kT·u·GE`，沿该转子局部 z 轴（`R[:,2]`）用 `xfrc_applied` 施加 → 变形后推力方向自然跟着臂转。
- **地面效应**：`GE = 1 + A(φ)·exp(-h/0.15)`，A(φ) 取论文 Fig.3c（50° ≈ +20%、60° ≈ +10%、70° ≈ −15%）；h 由标定的 z_rest(φ) 得到。
- **轮地接触**：MuJoCo 碰撞 + 摩擦（圆柱轮，friction 1.4）。
- **状态映射**：MuJoCo(ENU/y 左/z 上) → 论文 NED(y 右/z 下)：`p=(x,−y,−z)`、`roll→roll, pitch→−pitch, yaw→−yaw`。

## 结果（本机，2 m 起降 + 前飞 + 变形 + 着陆）
| 工况 | 触地垂直速度 | 着陆时刻 | MPC 平均耗时 |
|---|---|---|---|
| 地面效应 ON  | **0.825 m/s** | 5.00 s | 33 ms |
| 地面效应 OFF | **0.925 m/s** | 4.95 s | 34 ms |

图中可见：倾角 2.6 s 起从 0 爬到 85°（着陆后进驱动构型）、GE 峰值 1.17、触地前推力饱和到 1.0、着陆后 6.2 m 处停住。

## 完整飞行与行为 DEMO

```bash
cd mujoco_sim
~/项目/机器人/atmo_simv/bin/python demo_flight_split.py --save-qpos        # 跑物理，写 out/demo_flight.npz
~/项目/机器人/atmo_simv/bin/python make_showcase.py                        # 生成纯视觉 MJCF（可选）
MUJOCO_GL=egl ~/项目/机器人/atmo_simv/bin/python record_showcase.py        # 渲染 + HUD + 合成
```

成片：`out/videos/atmo_behavior_demo.mp4`（1920×1080 / 30 fps / 61.8 s，含完整飞行 + 四臂分裂爬坡）。

**渲染注意**：`record.py` 的 free-joint 插值曾把 `[x,y,z,qw]` 当作四元数归一化（导致位置被缩放）；2026-10-21 已修，旧 640×480 四段视频需要用同一命令重渲。详见 `DEMOS.md` §9。

## 复现
```bash
~/项目/机器人/atmo_simv/bin/python landing.py --ge both   # 两例各约 2-3 分钟
python3 plot_compare.py                       # out/compare_mujoco.png
```

## 已知近似 / 限制
- `K_CAL`（推力标定）实测 1.42 会让闭环发散，已回退 1.0；因此触地速度比纯 ODE 复现（0.378/0.495）偏大。
- 两臂 demo 的轮子为圆柱近似；四臂 split/完整飞行 demo 使用带铰链的真实轮毂和轮速/扭矩控制。
- PX4 尚未接入；ROS2 控制器级验证见 HANDOVER.md。MuJoCo 侧使用 EGL 无头渲染（RViz/Gazebo 不参与本演示的物理）。

## PX4 SITL 基线

官方 PX4 + Gazebo classic + MAVROS 的 iris 起飞/悬停/着陆复现见 [../px4_sitl/README.md](../px4_sitl/README.md)。物理级 ATMO 行为仍以本目录的 MuJoCo demo 为准。
