# 完整飞行行为 DEMO：物理闭环、渲染与数据流

> 状态：2026-10-21 已跑通并交付。对应代码：`mujoco_sim/demo_flight_split.py`、`flight_ctrl.py`、`make_showcase.py`、`record_showcase.py`。
> 产物：`mujoco_sim/out/videos/atmo_behavior_demo.mp4`（1920x1080 / 30 fps / 61.8 s / H.264）。

## 1. 目标与边界

本模块补齐 split 四臂构型的**完整飞行包线**：地面行驶 → 垂直起飞 → 前飞巡航 → 返航 → 缓慢着陆 → 再次行驶。
物理模型仍是 `atmo_split*.xml`：四个独立臂、四个旋翼力、四个轮地接触，物理 1 kHz、控制 50 Hz。

不在本模块内：PX4 SITL 闭环、MAVROS 控制、真实飞控固件。Gazebo/PX4 是另一条软件在环路线；其 Gazebo 经典物理不包含本项目的臂/轮接触与变形，不能替代 MuJoCo 的轮地/地面效应证据。

## 2. 组件与职责

| 文件 | 职责 |
|---|---|
| `demo_flight_split.py` | 任务状态机与物理闭环；输出 `out/demo_flight.npz`（qpos、t、phase、p、v、pitch、T 等） |
| `flight_ctrl.py` | 几何飞行控制器：位置/速度外环 → 推力矢量 → 期望姿态 → 力矩；四旋翼等推力分配 |
| `make_showcase.py` | 从物理 MJCF 生成**纯视觉** showcase MJCF：天空、棋盘地面、坡道材质、灯光、阴影、真实轮/桨 STL；不改变任何物理字段与 qpos 布局 |
| `record_showcase.py` | 读取 npz 的 qpos，EGL 1080p 渲染，PIL 逐帧 HUD，ffmpeg H.264 编码；拼接片头/章节/片尾 |
| `record.py` | 通用 qpos→MP4 重采样与编码工具；本模块修复了 free joint 四元数地址 bug（见 §5） |

## 3. 控制与任务流

### 3.1 控制器

状态来自 MuJoCo：根位置 `p=qpos[0:3]`、根四元数 `q=qpos[3:7]`、线速度 `v=qvel[0:3]`、角速度 `omega=qvel[3:6]`（世界系）。

1. 外环：`a_des = a_ref + kp*(p_ref-p) + kd*(v_ref-v)`，水平加速度限幅 4 m/s²，垂直加速度限幅 `[0.2g, 1.8g]`。
2. 推力矢量：`F = m*a_des`；`z_b = F/|F|`；按 yaw 参考构造 `x_b,y_b`，得到 `R_d=[x_b y_b z_b]`。
3. 姿态：`e_R = 0.5*vee(R_d^T R - R^T R_d)`，`omega_b=R^T omega`，`tau=-k_R e_R-k_omega omega_b`，力矩限幅 ±0.8 N·m。
4. 执行：四个旋翼各施加 `T/4` 沿机体 z 的真实位置力；姿态力矩作为机体等效力矩施加（等价于四旋翼差动推力），轮毂与臂伺服在飞行段置零。

默认增益：`kp=(0.9,0.9,2.6)`、`kd=(2.2,2.2,4.0)`、`kR=(1.15,1.15,0.30)`、`kOmega=(0.62,0.62,0.12)`。位置/速度参考由三次 smoothstep 轨迹给出，带速度与加速度前馈。

### 3.2 状态机

`drive → brake → takeoff → hover1 → outbound → hover2 → return → hover3 → land → settle → drive2`

- 地面段：轮毂 PI 速度环，四臂 0 rad，旋翼不转。
- 起飞段：`z_ref: z0→z0+1.40 m`，4.5 s 三次轨迹；轮毂力矩 0。
- 巡航段：`x: -1.40→3.21 m`，`y: 0→0.66 m`，`z: 1.40→2.40 m`，7.5 s；返航对称。
- 着陆段：`z_ref→z0`，4.5 s；轮地接触且高度 <4 cm 后切 `settle`，推力置零。
- 结束段：轮毂驱动前进 1.2 m，停车。

## 4. 数据流

```
demo_flight_split.py (1 kHz MuJoCo + 50 Hz control)
  → out/demo_flight.npz (qpos @50 Hz, t, phase, p,v,pitch,T)
  → record_showcase.load_clip / record.resample (30 fps)
  → atmo_showcase_slope.xml (visual-only, same nq=15)
  → mujoco.Renderer (EGL 1920x1080)
  → PIL HUD (phase/chapter/telemetry/progress)
  → ffmpeg libx264 (CRF17, yuv420p, faststart)
  → out/videos/atmo_behavior_demo.mp4
```

showcase 模型只增加视觉 geom（天空、材质、灯光、轮/桨 STL、机身外壳、彩色轮毂），不增加 joint，不改变 `nq/nv` 与 qpos 顺序；因此录制的物理 qpos 可原样回放。

## 5. 已修复的关键缺陷：qpos 位置被当成四元数

旧 `record.py` 的 `free_joint_adr()` 返回 free joint 的**位置地址**（adr），随后代码把 `qpos[adr:adr+4]` 当成 `[x,y,z,qw]` 做符号连续化和归一化。结果根位置被缩放/翻转，画面中的机器人位置与 npz 不一致，摄像机跟随也因此偏移。

修复：新增 `free_joint_quat_adr()`，返回 `jnt_qposadr+3`；只对四元数块 `qpos[adr+3:adr+7]` 做符号连续化与归一化。修复后重采样位置与原始 qpos 在采样时刻逐点一致（已用 t=8.0/21.67/31.0 s 三点核对）。

**影响**：此前用 `record.py` 生成的 640x480 四段视频存在位置缩放，属于旧产物；新版 1080p 成片已用修复后的代码生成。旧视频如要交付应重渲。

## 6. 验收指标

| 指标 | 数值 |
|---|---|
| 连续任务时长 | 36.5 s（50 Hz，1826 帧） |
| 最大高度 | 2.396 m |
| 最大速度 | 1.210 m/s |
| 最大俯仰 | 6.08° |
| 最大滚转 | 0.58° |
| 空中时间 | 27.32 s |
| 着陆后 | 四轮接触、切推力、继续行驶 1.2 m |
| 最终视频 | 1920x1080, 30 fps, 61.834 s, 23.3 MB, H.264 |

split 章节沿用 `out/demo_split.npz`：25° 坡、爬坡 Δx 2.699 m、前后推力轴 89.99°、后轮法向力目标 0.5 N 的载荷闭环。

## 7. 复现

```bash
cd mujoco_sim
~/项目/机器人/atmo_simv/bin/python demo_flight_split.py --verbose --save-qpos
~/项目/机器人/atmo_simv/bin/python make_showcase.py
MUJOCO_GL=egl ~/项目/机器人/atmo_simv/bin/python record_showcase.py
```

临时帧目录默认写 `/home/zy/data/zy-data/atmo_showcase_frames`（根分区空间紧张时仍可渲染）；可用 `ATMO_SHOWCASE_TMP` 覆盖。

## 8. 已知限制

1. 姿态力矩按等效力矩施加，不是四个旋翼的显式差动分配；旋翼推力仍按真实位置施加，视觉上四桨有转动。
2. 轮毂/臂在飞行段锁 0；没有做空中变形。split 变形只在坡面章节展示。
3. showcase 模型使用 wheel0/rotor0 的 STL 复制到四个站位，未按左右镜像；外观近似，不影响 qpos。
4. 音频未加入；成片为无音轨 H.264。
