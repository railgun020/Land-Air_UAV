# ATMO m4 Morph 交接文档（2026-10-28）

> 本文档是当前会话的交接入口。上一阶段（PX4 悬停/Offboard、Gazebo 3D 录像）已完成，
> 详见 `docs/architecture/03-px4-gazebo-baseline.md` 与 `gazebo_sim/MODEL_AUDIT.md`。
> 本文只讲 **m4 的 90° 臂展开 morph** 这条线。
>
> 硬约束：**不运行 MuJoCo**。

## 0. 一句话状态

**地面折叠→地面展开→起飞已跑通（有数据），但悬停姿态控制未收敛，morph 演示视频尚未产出。**
目标保持 active，未标记完成。

## 1. 目标与验收标准

用户要求：在 Gazebo classic 中验证

1. 地面形态：双臂 +90°、轮子着地；
2. 展开到 0°（旋翼朝天）；
3. 升空悬停；
4. 全程有位姿 / 接触 / 录像证据；
5. 给出官方角度约定与 PX4 辅助通道驱动路径的解析。

## 2. 已完成（有证据）

### 2.1 官方角度约定（已确认）

- 论文 `work/paper.txt:208`：**φ=0 为飞行构型，φ=π/2 为行驶构型**。
- 几何验算（`base_to_arml` 轴 -x、`base_to_armr` 轴 +x；轮相对枢轴 (0, ±0.13673, 0.034438)，枢轴 z=0.094）：
  - 0°：桨轴 (0,0,1) 朝天；轮心 z=+0.1284（轮盘水平收起）。
  - 两臂**同号 +1.5708**：轮心 z=-0.0427，轮底 -0.1697（轮子竖直可滚、桨轴水平）。
- **实测验证**：命令 +1.5708 时 base_link z 由 -0.040 抬到 **+0.170**（站在四轮上）；命令 -1.5708 时轮子朝上收起（错误方向）。→ 地面形态用 **+1.5708**。

### 2.2 模型资产

- `gazebo_sim/px4_models/m4/m4_morph.sdf`
  - 双臂 revolute（官方轴），关节限位 ±1.65 rad；
  - 4 个 rotor 关节 `effort` 由 0 改为 -1（否则推力无法传递）；
  - rotor 关节限位保留，4 个 `libgazebo_motor_model` 插件（motorNumber 0..3）；
  - 无 `libgazebo_mavlink_interface`（本演示不走 PX4）；
  - base 碰撞为 0.24×0.14×0.05 box（z=0.065）；
  - 内嵌 chase camera（保存到 `gazebo_sim/out/m4_morph_frames`，**当前未产出帧**）。
- `gazebo_sim/morph_demo_plugin.cpp`（+ CMake 目标 `atmo_morph_demo`）
  - 双臂 PD 力矩控制（`SetForce`，非运动学写位姿）；
  - 状态机：0 等待 → 1 地面折到 +90° → 2 地面展开回 0° → 3 电机加速/起飞 → 4 悬停 → 5 停桨；
  - 电机命令发到 `/gazebo/default/m4_morph/gazebo/command/motor_speed`
    （**必须带 world/model 前缀**；裸 `/gazebo/command/motor_speed` 无订阅者）；
  - 当前 PD：`kp=30, kd=2.5, tauMax=8.0`；电机基准 `rotorCmd` 上限 1401。

### 2.3 实测数据（`gazebo_sim/out/m4_morph_metrics.csv`，最近一次完整运行）

| 状态 | 含义 | 实测 |
|---|---|---|
| 0 | 初始静置 | t=18.7 前，z=0.150 |
| 1 | 地面折到 +90° | t 18.7–24.7，armL 0.08→1.56、armR 0.08→1.57，**z -0.040→0.170**（站轮） |
| 2 | 地面展开回 0° | t 24.7–26.7，arm 1.55→0.08，z 落回 -0.040 |
| 3 | 电机加速/起飞 | t 26.7–27.2，z -0.040→**0.438** |
| 4 | 悬停尝试 | t 27.2–32.2，z 0.160–**17.274**（发散），|roll| 最大 3.142 rad、|pitch| 最大 0.956 rad |
| 5 | 停桨 | t 32.2 起，z 回到 0.161（侧翻残骸） |

要点：**起飞本身已经成立**（state 3 到 0.438 m，之前另一轮 0.512→0.638 m），
但一到悬停段姿态就发散，飞行高度失控。

## 3. 未完成 / 已知失败

1. **悬停姿态不收敛**（核心阻塞）
   - 现象：起飞后 pitch 单调增大（-0.16 → -1.5 rad），roll 后期到 ±3.14；高度冲到 17 m 后坠落侧翻。
   - 已试过差动符号两种接法（+pitch 给前部 / -pitch 给前部），现象相同 → **不是简单符号问题**。
   - **高置信假设（未验证）**：基准转速已顶到 1401 上限，`spd = rotorCmd ± pitchCmd ± rollCmd` 正向修正全部被 clamp 饱和，只有负向生效 → 差动权限接近 0 且单向。
     下一步应把悬停基准降到 ~1150–1200（1401 的 82–86%），留出 ±200 的差动余量。
2. **morph 演示视频未产出**
   - `gazebo_sim/out/m4_morph_frames` 在多次运行中均为空；
   - camera sensor 已确认挂在 `base_link` 内（XML 解析验证），但与 iris/m4 悬停录像的差异（world 文件、启动方式）尚未定位。
3. **PX4 辅助通道未接入**
   - 调研结论（源码级，未实测）：官方 m4 `control_channels` input 4/5 = tilt（`input_offset=0, input_scaling=1.57`），6..9 = 轮（`(input-0.5)*20`）；
   - PX4 v1.14.4 对未分配输出填 0 → armed 时轮子目标 -10 rad/s（这是早期"地面形态悬停又转轮"的配置层原因）；
   - 通过 MAVROS 驱动 aux 通道需要 `SET_ACTUATOR_CONTROL_TARGET`（`/mavros/actuator_control`），是否直达 input 4/5 未验证；可靠路线是自定义 airframe + 输出映射。
4. **地面折叠阶段的接触证据未单独固化**
   - 折叠后 z=0.170 与几何预期一致（轮底 -0.1697+base z），但还没有像 `wheel_contact_evidence.txt` 那样抓一份四轮 `physics/contacts` 证据。

## 4. 已踩过的坑（避免重复）

| 坑 | 结论 |
|---|---|
| `gz joint --pos-t` 位姿 PID 保持 90° | 不可用：实测发散、模型穿透（z=-40620） |
| 电机话题名 | 必须 `/gazebo/default/m4_morph/gazebo/command/motor_speed` |
| rotor joint `effort=0` | 官方原值；推力需改为 -1 才有效 |
| 折叠方向 | +1.5708 才是轮子朝下；-1.5708 轮子朝上 |
| 臂限位 | 原 SDF 无 limit；不加上限会绕到 ±π 翻臂 |
| `gz model -p` | 返回模型顶层坐标（有偏移），判断离地要用 `base_link` 的 WorldPose（插件日志）或 `pose/info` |
| 基准转速 1050 | 不足以起飞（推力裕度不足），1401 可起飞 |
| 时间基准 | 早先计划按绝对 sim time 导致状态机错位；现改用相对 `planBase_` 并只做状态机 |

## 5. 关键资产

| 文件 | 用途 |
|---|---|
| `gazebo_sim/px4_models/m4/m4_morph.sdf` | morph 演示模型 |
| `gazebo_sim/morph_demo_plugin.cpp` | PD 臂控 + 状态机 + 电机命令 |
| `gazebo_sim/CMakeLists.txt` | `atmo_morph_demo` 目标（链接 mav_msgs） |
| `gazebo_sim/out/m4_morph_metrics.csv` | 位姿/臂角/转速逐 0.02 s 日志 |
| `gazebo_sim/out/morph_demo.log` | gzserver 日志（常为空，用 `--verbose` 重跑可查） |
| `gazebo_sim/out/m4_morph_frames/` | chase camera 帧（当前为空） |
| `gazebo_sim/out/m4_morph_evidence.txt` | 本线阶段证据汇总（2026-10-28 早） |

## 6. 复现

```bash
# 1) 编译
unset LD_LIBRARY_PATH
cmake --build gazebo_sim/build --target atmo_morph_demo -j2

# 2) 启动隔离 world（11346，避免干扰 11345）
export DISPLAY=:99 LIBGL_ALWAYS_SOFTWARE=1
export OGRE_RESOURCE_PATH=/usr/lib/x86_64-linux-gnu/OGRE-1.9.0
export GAZEBO_RESOURCE_PATH=/usr/share/gazebo-11
export GAZEBO_MODEL_DATABASE_URI=http://127.0.0.1:9
export GAZEBO_MODEL_PATH=/home/zy/学校/课设/gazebo_sim/px4_models:/home/zy/data/zy-data/PX4-Autopilot/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models:/home/zy/.gazebo/models
export GAZEBO_PLUGIN_PATH=/home/zy/学校/课设/gazebo_sim/build:/home/zy/data/zy-data/PX4-Autopilot/build/px4_sitl_default/build_gazebo-classic:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins
export GAZEBO_MASTER_URI=http://localhost:11346
/usr/bin/gzserver gazebo_sim/worlds_flat.world --verbose

# 3) 另开终端 spawn
export GAZEBO_MASTER_URI=http://localhost:11346
gz model --spawn-file=gazebo_sim/px4_models/m4/m4_morph.sdf --model-name=m4_morph -z 0.15

# 4) 看数据
watch -n1 'tail -3 gazebo_sim/out/m4_morph_metrics.csv'
```

## 7. 下一步（按优先级）

1. **降基准转速到 ~1150–1200，留差动余量**，重跑；观察 state 4 的 roll/pitch 是否收敛。
2. 若仍发散：按真实几何写 mixer（每桨推力 = 基准 + 位置/转向系数 × 力矩需求），并加反扭前馈（每桨 -0.018·F 到臂关节）。
3. 修 chase camera 帧输出：先用 `gzserver --verbose` 看渲染错误；对照可用的 `m4.sdf` 相机块与 world 差异；必要时改用已验证的 `libatmo_follow_camera_plugin.so` 世界相机。
4. 姿态稳定后再录 `m4_morph_demo.mp4` 并补四轮接触证据。
5. PX4 辅助通道：先做 `/mavros/actuator_control` 到 input 4/5 的实测（发一条已知值，看 `gz model -i` 的 tilt 关节角），再决定是否改 airframe。

## 8. 清理

```bash
pkill -9 -x px4 || true
pkill -9 -x gzserver || true
pkill -9 -x gzclient || true
pkill -9 -f '[m]avros_node' || true
pgrep -af 'gzserver|px4|mavros' | grep -v pgrep || echo clean
```

当前已清理：无 gzserver / px4 / mavros / Xvfb 残留（2026-10-28 13:15）。

## 9. 参考

- 论文：`work/paper.txt`（φ=0/π2 约定见 208 行；Fig.6a 行驶起飞见 446 行附近）
- 模型审计：`gazebo_sim/MODEL_AUDIT.md`
- 上一阶段（PX4 悬停/Offboard/录像）：`docs/architecture/03-px4-gazebo-baseline.md`
- 模型一致性检查：`gazebo_sim/check_model_consistency.py`（PASS）
