# Land-Air_UAV 上位机与物理仿真归档（`sim/`）

本目录归档陆空两栖无人机课设的**上位机/仿真阶段成果（R35–R39 主线，含早期 ODE/NMPC、MuJoCo Split、PX4 SITL 交接与项目笔记本）**。

> **非侵入原则**：本分支（`feature/sim-host-archive`）**不修改**仓库根目录及 `APP/`、`BSP/`、`Core/`、`Drivers/`、`LIB/`、`Middlewares/`、`MDK-ARM/`、`Land-Air_UAV.ioc` 下任何 STM32H723 嵌入式固件文件，保持 `main` 的 Keil 工程 100% 原样可编译。

---

## 一、与实机嵌入式固件（仓库主干）的对齐关系与差异

| 维度 | 实机固件（`railgun020/Land-Air_UAV` 主干） | R9/HW2 仿真（本目录 `sim/`） | 对齐/待补齐说明 |
| --- | --- | --- | --- |
| 主控与上位机 | STM32H723ZGTx + FreeRTOS；遥控经 Pixhawk 6C（UART4 MAVLink） | 模拟 Jetson 外环（50 Hz）+ STM32 内环（300 Hz）+ 原生 MuJoCo（1200 Hz） | 控制接口可后续通过 `fc_link` / MAVLink 桥接对齐 |
| 关节舵机（开合/摆臂） | 4× 飞特 STS3250（`USART2`, ID 1–4, 1 Mbps HDSEL） | 4× 独立 `swing` 关节（质量合计 2.10 kg） | **自由度一致（4）**；需实测零点/软限位与堵转保持功耗 |
| 关节舵机（前后俯仰/倾转） | 4× 飞特 STS3250（`USART3`, ID 5–8, 1 Mbps HDSEL） | 4× 独立 `tilt` 关节（质量合计 0.76 kg） | **自由度一致（4）**；R39 发现平地滚行舵机保持占 **54.1%** 功耗 |
| 地面轮驱电机 | 2× 前轮 MG310（TIM4 PWM + TIM2/TIM23 编码器回传）；后 2 轮暂无编码器 | 4× 独立轮毂驱动（`nu = 16` 总执行器） | **差异点**：实机当前仅闭环前 2 轮，后 2 轮待补编码器或按两驱模型重验 |
| 旋翼动力与电池 | Pixhawk 6C 控制 4× 旋翼（原装单向正推） | 原装单向正推 `prop_mode = "pos_prop"`；双 4S（飞行 10 Ah / 地面 4 Ah） | **参数基线**：`sim/config/HW2.json`（整机 6.2808 kg） |
| 传感器真值边界 | 实机 IMU / 编码器 / 舵机反馈 / 电池 ADC | R36/R38/R39 均强制 `oracle = False`（无真值泄漏） | R37 标定用 `oracle = True`（已在报告中明确标注） |

> **关键对比结论（R39 文献与 DoF 核查）**：本机 `R9/HW2` 拥有 **`nu = 16`** 个独立主动执行器（`4 桨 + 4 独立倾转 + 4 独立摆臂 + 4 独立轮驱`），明显高于原版 **ATMO**（*Communications Engineering* 2025, 4:74）的 **`7`** 个（单电机蜗轮蜗杆联动倾转 + 左右皮带差速轮驱）。因此 R9 具备非对称倾转抗侧风能力，但机构死重（摆臂+倾转 2.86 kg，占 45.5%）与舵机保持功耗也显著更高。

---

## 二、目录结构

```text
sim/
├── README.md                          # 本文件
├── .gitignore                         # 忽略运行缓存、大体积轨迹、外部 ZIP
├── config/
│   └── HW2.json                       # 冻结硬件与双 4S 电池参数（1.0 KB）
├── docs/
│   ├── program-notebook.md            # 项目笔记本（已补充 R34–R39 总览与相对链接）
│   ├── program-notebook-history-20261219.md
│   ├── HANDOVER.md                    # 早期交接：MuJoCo Split / ROS2 / PX4
│   ├── HANDOVER_NEXT.md               # Gazebo classic / m4 morph 交接
│   ├── HANDOVER_R39_AMPHIB_VS_QUAD.md # R39 任务书与对照规范
│   └── architecture/                  # 01–08 专题文档（控制、飞行、PX4、复现、工作流）
├── code/
│   ├── atmo_r11/                      # 共享物理内核、HW2 场景与地形定义（精简版）
│   ├── atmo_r34/                      # R34 基础植物模型与场景构造（R35–R39 依赖）
│   ├── atmo_r35/                      # R35 物理边界、传感器套组 & 航电接口
│   ├── atmo_r36/                      # R36 动态避障（Track A）+ 恶劣扰动 RL（Track B）
│   ├── atmo_r37/                      # R37 原装正推横贴 30°–41.5° 连续上墙稳爬
│   ├── atmo_r38/                      # R38 纯机载无真值估计 + 10 Hz Residual PPO
│   ├── atmo_r39/                      # R39 两栖 vs 原版 ATMO vs 纯四旋翼公平对照
│   ├── mujoco_sim_core/               # 早期 MuJoCo 核心脚本、XML 与 DEMOS.md
│   ├── px4_sitl/                      # PX4 SITL + MAVROS 脚本
│   └── offline_ode/                   # 早期论文 ODE + NMPC（CasADi/IPOPT）
└── deliverables/
    ├── r35_plan_e/                    # R35 报告、审计、理论边界、越障矩阵与 2×2 视频
    ├── r36/                           # R36 报告、审计、43 项调研、最佳 PPO 权重与双 2×2 视频
    ├── r37/                           # R37 报告、审计、8 算例汇总与 2×2 视频
    ├── r38/                           # R38 报告、审计、38 算例消融、最佳 PPO 权重与 2×2 视频
    └── r39/                           # R39 完整闭环：报告、审计、5 张高清图、24 源文献、双 2×2 视频
```

---

## 三、R35–R39 核心成果里程碑

| 轮次 | 核心主题 | `oracle` | 独立审计 | 关键定量结论 | 报告与视频 |
| --- | --- | :---: | :---: | --- | --- |
| **R35** | 物理边界与复合地形越障 | 爬墙 `true` / 越障 `false` | `PASS`（16/16） | 横贴 `ψ=-90°` 突破至 `40°` 净爬升；`nominal` 越障 **14/14（100%）**；`harsh` 无翻车 | [R35 报告](deliverables/r35_plan_e/README.md) · [爬墙视频](deliverables/r35_plan_e/videos/r35_wall_climb_2x2.mp4) · [越障视频](deliverables/r35_plan_e/videos/r35_obstacle_2x2.mp4) |
| **R36** | 动态避障 + 恶劣扰动 RL | `false` | `PASS`（13P/1W/0F） | 窄廊纯地面全败，两栖越顶 `5/8`；修复 12.8 V 断崖 + 残差 PPO 使 `heldout_harsh_12` 达 **`11/12`**（`nw: 341→1`） | [R36 报告](deliverables/r36/README.md) · [Track A](deliverables/r36/videos/r36_track_a_dyn_avoid_2x2.mp4) · [Track B](deliverables/r36/videos/r36_track_b_rl_harsh_2x2.mp4) |
| **R37** | 原装正推横贴连续平地上墙 | `true`（标定） | `PASS`（7/7） | 连续 6 阶段单次仿真（无瞬移/无重置），`30°/35°/40°/41.5°` 稳爬 **`17.09 / 13.18 / 12.12 / 11.71 s`**（全 `nw=0`） | [R37 报告](deliverables/r37/README.md) · [2×2 视频](deliverables/r37/videos/r37_stock_broadside_2x2.mp4) |
| **R38** | 纯机载无真值估计 + Residual PPO | `false` | `PASS` | `35°/40°/41.5°` 稳爬 **`16.84 / 18.01 / 19.02 s`**（超越 R37 `oracle=true`），终端定位误差 `5–12 mm`，`soc085` `minL` `+29.8%` | [R38 报告](deliverables/r38/README.md) · [2×2 视频](deliverables/r38/videos/r38_onboard_rl_2x2.mp4) |
| **R39** | **两栖 vs 原版 ATMO vs 纯四旋翼公平对照** | `false` | `PASS`（9/9） | 62 算例 1200 Hz 闭合：死重回本临界 **`D* = 18.15 m`**（18 m `+2.1%`，30 m **省 35.3%**）；低顶窄廊 `0.057 Wh` vs 四旋翼卡死；驻留对比落地省 **11.8×**；强侧风省 **21.1×**、横偏小 **71.1×**；非对称倾转消融抗单侧凸起+侧风不倾覆 | [R39 报告](deliverables/r39/README.md) · [场景对比视频](deliverables/r39/videos/r39_amphib_vs_quad_scenes_2x2.mp4) · [驻留/侧风视频](deliverables/r39/videos/r39_perch_wind_2x2.mp4) |

---

## 四、R39 代表图表预览

- [fig1 总能耗对数对比（8 场景）](deliverables/r39/physics/fig1_energy_comparison.png)
- [fig2 单位距离能耗 `Wh/m` 与耗时权衡](deliverables/r39/physics/fig2_wh_per_m_and_time.png)
- [fig3 10%–32% 死重回本曲线与实测交叉验证](deliverables/r39/physics/fig3_breakeven_deadweight.png)
- [fig4 强弱侧风与低 SOC 生存边界](deliverables/r39/physics/fig4_adverse_wind_and_soc.png)
- [fig5 R9 质量分解、滚行功耗拆分与高自由度消融](deliverables/r39/physics/fig5_hdof_ablation_and_mass.png)

> 全部 8 部 `2×2` 视频均通过 `recording_on_vs_off` 零偏核验（R39 全部 8 组逐控制步 `max_abs_diff = 0.0`）。

---

## 五、未入库的大体积资产（External Assets）

为保持 Git 仓库轻量化（本次归档增量 ~26 MB），以下原始 CAD/轨迹/构建产物**未提交**至仓库：

| 文件 / 目录 | 体积 | 说明 / 校验指纹（SHA-256） |
| --- | :---: | --- |
| `deliverables/r9/props/1215_R9_1170-3.zip` | 76.1 MB | R9 原始 SolidWorks/MuJoCo 装配与网格资产（复跑 R34–R39 需本地放置）<br>`bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537` |
| `deliverables/r11/hw2/physics/HW2.json` | 1.0 KB | **已入库**：`sim/config/HW2.json`<br>`e5213b57af53d8ff954bd97c4c6d0ff7f026f6e843517c5b3c31e74f5327b2bb` |
| `deliverables/*/runs/`、`traces/`、`*.csv.gz`、`*.npz` | 数 GB | 逐步原始物理日志（复跑脚本可再生） |
| `baseline_protected_snapshot.json` | 4.3 MB | 本地全盘受保护目录 SHA-256 快照（仅本地审计用） |
| `envs/`、`gazebo_sim/build/`、`docs/forge/` | >15 GB | 本地虚拟环境、Gazebo 编译产物与历史证据归档 |

---

## 六、诚实边界与后续建议

1. **平地滚行舵机保持功耗偏高（54.1%）**：建议参考原版 ATMO 的自锁传动或待机断电策略，在纯平巡航与长时驻留阶段压降舵机功耗。
2. **机构轻量化空间**：`4× swing`（2.10 kg）+ `4× tilt`（0.76 kg）占整机 **45.5%**；若能压减死重至 15%–20%，等能耗回本占比可从 45.0% 降至 23.7%–30.6%。
3. **固件与仿真协同**：仓库主干当前仅对前 2 路 MG310 轮毂电机启用编码器闭环；后续需决定补齐后 2 轮编码器，或在 `sim/` 中增加“前驱双主动轮 + 后从动轮”对照验证。
4. **S 弯窄廊与恶劣多源扰动**：R39 S 弯窄廊与 R38 `harsh` 组合低电量场景仍存在未通过边界，已在对应报告中如实披露。

## 七、本地只读查阅与复跑提示

- 无需任何本地大文件即可直接浏览本目录下所有报告、汇总 JSON/CSV、高清图表与 `2×2` 视频。
- 若需本地复跑 R39：需准备 Python 3.10+、`mujoco`、`numpy`、`matplotlib`、`ffmpeg` 及上述外部 R9 装配包 `1215_R9_1170-3.zip`（原工作区目录结构下放置于 `deliverables/r9/props/`），并在 `PYTHONPATH` 中包含 `sim/code`。
