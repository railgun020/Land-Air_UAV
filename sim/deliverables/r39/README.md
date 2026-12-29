# R39 总览报告：R9/HW2 翼轮两栖无人机 vs 原版 ATMO vs 同源纯四旋翼公平对照

> **定位与纪律声明**：本报告汇总 R39 全流程闭环证据（**56 条主矩阵 + 6 条高自由度消融 = 62 条原生 MuJoCo 1200 Hz 仿真算例**、权威联网文献与 DoF 专项核查、2×2 同屏对比视频与零偏校验、独立审计脚本）。所有仿真均严格执行：`dt = 1/1200 s`、`g = [0, 0, -9.81] m/s²`、`prop_mode = "pos_prop"`、`oracle = False`、非风场零外力作弊、纯四旋翼零轮驱/舵机扣费（`wheel_Wh == 0`, `servo_Wh == 0`），并同时提供**同硬件对照（`quad_same_hw`）**与**去死重减重对照（`quad_lightweight`, -32.0% 至 4.2708 kg）**及**地面停机等待对照（`quad_lw_landed`）**，严禁稻草人对比。

---

## 一、核心结论（Executive Summary）

1. **构型与自由度核查（回应用户关键提示）**：我们的 **R9/HW2 实机拥有 `nu = 16` 个独立主动执行器**（`4× 旋翼 + 4× 独立倾转 + 4× 独立摆臂/偏航 + 4× 独立轮毂驱动`），显著高于 **原版 ATMO**（Mandralis et al., *Communications Engineering* 2025, 4:74）的 **`7` 个独立执行器**（`4× 旋翼 + 1× 单电机联动蜗轮蜗杆倾转 + 2× 左右皮带差速轮驱`，无摆臂）。两者并非同一自由度等级：高自由度赋予 R9 **非对称倾转 + 独立轮驱抗侧风越单侧凸起**的能力，但也带来了可观的机构质量与静载舵机功耗代价（平地滚行中舵机保持功耗占 **54.1%**）。
2. **能量优势与死重回本临界点（诚实边界）**：
   - 在固定 4.8 m 障碍跨越、`quad_lightweight` 减重 32%（`4.2708 kg` vs `6.2808 kg`）的严苛口径下，模型预测的等能耗临界总距离为 **`D* = 18.15 m`**（含一次完整起降切换惩罚 **`E_trans = 0.910 Wh`**）。
   - **实测交叉验证完美吻合**：`18 m` 混合任务（`long_range_hybrid`，实际 `D = 17.83 m`）中两栖消耗 **`1.909 Wh`**，纯减重四旋翼 **`1.870 Wh`**（比值 **`1.021`**，两栖略多耗 **+2.1%**，恰好位于回本线临界点以内）；延展至 **`30 m` 任务（`long_range_30m`）** 后，两栖仅 **`1.954 Wh`**，纯减重四旋翼 **`3.021 Wh`**（比值 **`0.647`**，**净省 35.3%**）。
   - **纯空中/高空大间隙边界（四旋翼胜）**：在 `rough_high_gap_quad_wins` 中，减重四旋翼 **`1.292 Wh`** 明显优于被迫飞越的 R9 **`2.307 Wh`**（`1.785×`），两栖在该类任务上纯属负收益。
3. **两栖压倒性优势场景**：
   - **低顶窄廊（`low_ceiling_narrow`, 0.76 m 净高）**：两栖 **`0.057 Wh`（13.20 s）无碰撞滚过**；两种纯四旋翼均**卡死在隧道口 `x = 2.51 m`**（约 28.5k 步撞壁，空耗 5.83 / 10.07 Wh 至 26 s 超时 `BLOCKED`）。
   - **驻留等待（`perch_and_wait`, 10 s 停机等待）**：两栖 **`0.093 Wh`**；对比**公平停机落地的 `quad_lw_landed`**（`1.105 Wh`）仍省 **11.8×**（对比悬停 `quad_lightweight` `2.990 Wh` 省 **32.0×**）。但若两栖等待期间维持舵机带电（`12.92 W` vs `quad_lw_landed` `7.88 W`），其 `1.03 Wh` 的地面通行优势会在 **`T_wait ≈ 734 s (12.2 min)`** 后被反超；关闭非必要待机舵机至 `5.0 W` 则全程占优。
   - **强侧风（`adverse_crosswind_strong`, 峰值 ~18.4 N）**：两栖贴地滚行 **`0.078 Wh`**，最大横偏 **`0.017 m`**；`quad_lightweight` **`1.648 Wh`（21.1×）**，最大横偏 **`1.208 m`（71.1×）**、倾角 `30.7°`。
   - **低 SOC / 高内阻生存边界（`R = 0.024–0.025 Ω`）**：在 `SOC = 0.22 / 0.30 / 0.40 / 0.50` 下，纯四旋翼在起飞瞬间（`0.06–0.08 s`）即触发最大功率传输电压塌陷（`V_term = 0.5·V_oc` 崩溃点，`dist ≈ 0.001 m`）；两栖则可在健康的地面母线（`>14.49 V`）上**滚行推进 `5.20 m`**，仅在试图起跳切飞时（`5.70–5.72 s`）发生飞行母线塌陷。至 **`SOC = 0.65`** 时（`V_oc = 15.40 V`, 塌陷阈值 `7.70 V`），三机峰值 ESC 电流 `79.40–79.99 A`、最低电压 `7.78–7.84 V`（略高于 `7.70 V`），均安全存活完赛。
4. **高自由度消融（诚实得失）**：
   - 在 **`hdof_asym_bump_wind`（单侧凸起 + 13 N 侧风）** 中，启用非对称倾转（`max_alpha_asym = 16.0°`）的 **`r9_hdof_active`** **成功通关**（`0.088 Wh`, 最大倾角 **`9.25°`**, 横偏 `0.146 m`）；联动锁定模拟低自由度的 **`coupled_lowdof_proxy`** 在 `t = 4.22 s, x = 3.39 m` **倾覆（`65.76°`）**；`quad_lightweight` 虽通关但耗电 **`1.398 Wh`（15.83×）** 且横偏 `0.880 m`。
   - 在 **`hdof_narrow_s_corridor`（窄廊 S 弯）** 中，三者均未抵达终点（诚实边界）：`quad_lightweight` 卡在 `x = 1.99 m`（86,980 撞壁步，`5.870 Wh`）；`r9_hdof_active`（`x = 6.37 m`, `0.134 Wh`, 10,072 撞壁步）比 `coupled_lowdof_proxy`（`x = 6.27 m`, `0.160 Wh`, 15,787 撞壁步）能耗低 **16.5%**、撞壁步少 **36.2%**，说明差速转向仍需进一步规划优化才能彻底过弯。

---

## 二、构型与驱动自由度对比表（R9/HW2 vs 原版 ATMO vs 代表文献 vs 纯四旋翼）

数据源自本机 `HW2.json` / `atmo_r39/plant.py`（`MjModel` 核实 `nu = 16`, `4×4` 阵列）以及 `kimi-research` 经全文解析核验的 [literature_review.md](research/literature_review.md) 与 [benchmarks.json](research/benchmarks.json)：

| 平台 | 年份/来源 | 质量 (kg) | 独立执行器总数 `nu` | `prop_dof` | `tilt_dof` | `swing_dof` | `wheel_drive_dof` | 机构特点与死重/能效关键事实 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **R9 / HW2（本项目实机）** | 2026 实测模型 | **6.2808** | **16** | **4** | **4** | **4** | **4** | 四角全独立（倾转 + 摆臂 + 轮毂 + 旋翼）；支持非对称倾转/矢量调姿与独立差速；地面滚行 13.69 W（舵机 54.1%） |
| **原版 ATMO** | 2025 *Comm. Eng.* 4:74 | 5.5 | **7** | 4 | **1** | 0 | **2** | **单 brushed DC 电机 + 自锁蜗轮蜗杆联动同步对称倾转**（零保持功耗）；左右皮带各 1 电机带 2 轮差速；4 轮兼桨罩重 1.20 kg (21.8%) |
| **M4** | 2023 *Nat. Commun.* | 5.6 (Table 1) | **16** | 4 | 0\* | **8** | 4 | 4 腿×2 髋部舵机（侧摆+前后摆）实现变构型，桨与轮同轴固定无独立 tilt；轮+轮电机 1.98 kg (35.4%)；平地 UGV 30 W / UAS 3000 W |
| **Duawlfin** | 2025 HiPeRLab | 0.8155 | **4** | 4 | 0 | 0 | 0 | 复用 4 个旋翼电机经皮带+单向轴承+机械差速器驱轮；地面机构 0.153 kg (18.7%)，悬停仅 +3.1%，CoT_g=0.488 vs CoT_a=15.57 |
| **Drivocopter (1st gen)** | 2019 Caltech 论文 | — | **8** | 4 | 0 | 0 | 4 | 4 旋翼 + 4 独立轮驱（死重 +0.6 kg）；Ackermann 改型把地面 CoT 从 2.0 降至 0.5（-75%） |
| **Roller-Quadrotor** | 2023 ZJU | ~1.5 | **5** | 4 | 0 | 0 | 1 | 1 舵机驱单主轮 + 旋翼差动辅助转向；15.6 W @ 0.18 m/s，可过半轮径窄缝 |
| **TABV** | 2022 *RA-L* (ZJU) | 0.8477 | **4** | 4 | 0 | 0 | 0 | 4 被动轮（0.14 kg, 16.5%），靠旋翼俯仰推进，同速 1 m/s 节能 ~7× |
| **Rollocopter** | 2019 *IROS* (JPL) | 4.231 | **4** | 4 | 0 | 0 | 0 | 被动轮（0.50 kg, 11.8%），194.5 W 滚 vs 971.9 W 飞，文献实测回本滚行时间占比 41.4% |
| **HyTAQ** | 2013/14 *T-RO* / 专利 | 0.57 | **4** | 4 | 0 | 0 | 0 | 被动滚笼（0.12 kg, 21.1%），悬停 110 W；油毡 9.0 km/50 min vs 飞 3.6 km/5.5 min（>8 m/s 后滚效率反低于飞） |
| **纯四旋翼 `quad_same_hw`** | 本项目对照 | 6.2808 | **4** | 4 | 0 | 0 | 0 | 与 R9 同重/同桨/同电池，锁定轮驱与舵机扣费（剥离模态效应） |
| **纯四旋翼 `quad_lightweight`** | 本项目对照 | **4.2708** | **4** | 4 | 0 | 0 | 0 | 剥离 4 轮（1.56 kg）+ 4 轮驱（0.10 kg）+ 地面电池（0.35 kg）= **-32.00%**，公平体现去死重收益 |

*\* M4 桨/护罩固定于支腿内，推力转向靠整腿绕 8 个髋部摆动关节实现，非 R9 式独立桨轴倾转舵机。*

**R9 质量分解（MuJoCo `body_mass` 精确求和 = `6.2808 kg`）**：`4× swing` **2.1000 kg (33.4%)** + `base` **1.6500 kg (26.3%)** + `4× wheel` **1.5600 kg (24.8%)** + `4× tilt` **0.7600 kg (12.1%)** + `4× prop` **0.1108 kg (1.8%)** + `4× drive` **0.1000 kg (1.6%)**。可见**高自由度摆臂与倾转机构合计 2.86 kg（45.5%）**——这正是后续轻量化与工程取舍的头号目标。

---

## 三、R39 主矩阵核心数据汇总（1200 Hz 原生 MuJoCo）

完整 62 条记录见 [r39_summary.csv](physics/r39_summary.csv) 与 [r39_summary.json](physics/r39_summary.json)。

| 场景 | `amphib` (6.28 kg) | `quad_same_hw` (6.28 kg) | `quad_lightweight` (4.27 kg) | 关键对比 / 诚实边界 |
| :--- | :---: | :---: | :---: | :--- |
| **`calib_roll`** (平地 9.78 m) | **0.0422 Wh** (13.69 W, 11.10 s) | — | — | `wheel` 9.4% / `servo` **54.1%** / `hotel` 36.5%；`e_g = 4.32 Wh/km` |
| **`calib_hover`** (11.5 s) | 3.956 Wh (1238.3 W) | 3.889 Wh (1217.5 W) | **2.220 Wh** (694.8 W) | 减重 -32% 使悬停功率降 **43.9%** |
| **`calib_fly`** (11.81 m) | 2.310 Wh (6.62 s) | 2.271 Wh (6.62 s) | **1.293 Wh** (6.58 s) | `e_fly_lw = 109.5 Wh/km` vs `e_fly_am = 195.6 Wh/km`（`1.787×`） |
| **`long_range_hybrid`** (18 m) | 1.909 Wh (10.90 s, PASS) | 3.288 Wh (9.66 s, PASS) | **1.870 Wh** (9.62 s, PASS) | 对 `same_hw` 省 41.9%；对 `quad_lw` **+2.1%（临界未回本）** |
| **`long_range_30m`** (30 m) | **1.954 Wh** (26.04 s, PASS) | 5.320 Wh (15.74 s, PASS) | 3.021 Wh (15.70 s, PASS) | 对 `same_hw` 省 **63.3%**；对 `quad_lw` 省 **35.3%**（越过 `D*=18.15 m`） |
| **`perch_and_wait`** (等待 10 s) | **0.0934 Wh** (23.24 s, PASS) | 5.264 Wh (15.24 s, PASS) | 2.990 Wh 悬停 / **1.105 Wh** 停机落地 | 对悬停省 **32.0×**；对公平停机落地 `quad_lw_landed` 省 **11.8×** |
| **`low_ceiling_narrow`** (0.76 m) | **0.0571 Wh** (13.20 s, PASS) | 10.073 Wh (**BLOCKED**) | 5.825 Wh (**BLOCKED**) | 四旋翼均卡死隧道口 `x=2.51 m`（28.5k 撞壁步） |
| **`low_ceiling_wide`** (2.4 m) | **0.0570 Wh** (13.20 s, PASS) | 2.667 Wh (7.82 s, PASS) | 1.518 Wh (7.78 s, PASS) | 两栖省 **26.7×**（慢 1.70×） |
| **`adverse_crosswind_mild`** (8 N) | **0.0592 Wh** (横偏 0.010 m) | 2.309 Wh (横偏 0.354 m) | 1.345 Wh (横偏 0.545 m) | 两栖省 **22.7×**，轨道几乎无漂移 |
| **`adverse_crosswind_strong`** (18 N) | **0.0781 Wh** (横偏 **0.017 m**) | 2.688 Wh (横偏 0.790 m) | 1.648 Wh (横偏 **1.208 m**) | 两栖省 **21.1×**，横偏小 **71.1×** |
| **`rough_high_gap_quad_wins`** | 2.307 Wh (6.60 s, PASS) | 2.268 Wh (6.60 s, PASS) | **1.292 Wh** (6.56 s, PASS) | **诚实边界：纯四旋翼完胜（少耗 44.0%）** |
| **`low_soc` (`SOC=0.22..0.50`)** | 滚行 **5.20 m** 后起跳塌陷 | `0.06–0.08 s` 原地塌陷 | `0.06–0.08 s` 原地塌陷 | 地面母线健康 `>14.49 V`；`SOC=0.65` 时三机均 `minV > 7.70 V` 完赛 |

---

## 四、死重回本临界分析（Break-Even Analysis）

解析模型与实测交叉验证见 [break_even_analysis.json](physics/break_even_analysis.json)：

$$r_{\text{be}}(D) = \frac{e_{\text{fly,am}} - e_{\text{fly,quad}}}{e_{\text{fly,am}} - e_g} + \frac{E_{\text{trans}}}{(e_{\text{fly,am}} - e_g)\,D}$$

其中实测标定：`e_g = 4.316 Wh/km`、`e_fly_am = 195.615 Wh/km`、`E_trans = 0.9097 Wh`（两次独立估计半差仅 `±0.0034 Wh`，相对标准差 `0.53%`）。

| 死重占比（相对 6.2808 kg） | 四旋翼质量 (kg) | `e_fly_quad` (Wh/km) | 渐近回本占比 `r_be,∞` | 含切换 `D=15 m` | 含切换 `D=30 m` | 含切换 `D=50 m` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **32%**（剥离轮+驱+地面电） | 4.2708 | 109.49 | **45.0%** | 76.7% | **60.9%** | 54.5% |
| **26.4%**（仅剥离轮+驱） | 4.6208 | 123.06 | **37.9%** | 69.6% | 53.8% | 47.4% |
| **25%** | 4.7106 | 124.45 | **37.2%** | 68.9% | 53.1% | 46.7% |
| **20%** | 5.0246 | 137.05 | **30.6%** | 62.3% | 46.5% | 40.1% |
| **15%** | 5.3387 | 150.23 | **23.7%** | 55.4% | 39.6% | 33.2% |
| **10%** | 5.6527 | 163.85 | **16.6%** | 48.3% | 32.5% | 26.1% |

---

## 五、交付资产清单

- **高清图表（`deliverables/r39/physics/`）**：
  - [fig1_energy_comparison.png](physics/fig1_energy_comparison.png) — 8 场景总能耗对数对比（含低顶卡死与强侧风/纯四旋翼边界标注）
  - [fig2_wh_per_m_and_time.png](physics/fig2_wh_per_m_and_time.png) — 单位前向能耗 `Wh/m` 与任务耗时权衡
  - [fig3_breakeven_deadweight.png](physics/fig3_breakeven_deadweight.png) — 10%–32% 死重回本曲线 + 18 m/30 m 实测点交叉验证
  - [fig4_adverse_wind_and_soc.png](physics/fig4_adverse_wind_and_soc.png) — 强弱侧风能耗/横偏 + 低 SOC 扫描推进距离与最低母线电压
  - [fig5_hdof_ablation_and_mass.png](physics/fig5_hdof_ablation_and_mass.png) — R9 质量构成、平地滚行功耗拆分与高自由度消融对比
- **2×2 同屏对比视频与零偏核验（`deliverables/r39/videos/`）**：
  - 主视频：[r39_amphib_vs_quad_scenes_2x2.mp4](videos/r39_amphib_vs_quad_scenes_2x2.mp4)（1280×720, h264/yuv420p, 1.845 MiB, 26.0 s）
  - 辅助视频：[r39_perch_wind_2x2.mp4](videos/r39_perch_wind_2x2.mp4)（1280×720, h264/yuv420p, 1.763 MiB, 23.4 s）
  - 抽帧拼图：[r39_contact_sheet_2x2.png](videos/frames/r39_contact_sheet_2x2.png)、[r39_perch_wind_contact_sheet.png](videos/frames/r39_perch_wind_contact_sheet.png)
  - 零偏报告：[video_report.json](videos/video_report.json)（全部 8 组 `recording_on_vs_off` 逐控制步 `x, y, z, flight_Wh, ground_Wh` **`max_abs_diff = 0.0`**）
- **调研与基准数据（`deliverables/r39/research/`）**：
  - [literature_review.md](research/literature_review.md)（24 组来源 + 1 份 NASA NTRS 报告，22 项全文经本机 HTTP 200 下载解析）
  - [benchmarks.json](research/benchmarks.json)（9 个代表构型，17 个标准化字段齐备，DoF 分项严格闭合）
- **原始数据与分析产物（`deliverables/r39/physics/`）**：
  - [r39_raw_results.json](physics/r39_raw_results.json)（56 算例）、[r39_hdof_results.json](physics/r39_hdof_results.json)（6 算例）、[r39_summary.csv](physics/r39_summary.csv)、[r39_summary.json](physics/r39_summary.json)、[break_even_analysis.json](physics/break_even_analysis.json)
- **独立审计**：[verify_r39.py](audit/verify_r39.py) 与 [audit_report.json](audit/audit_report.json)

---

## 六、局限性与工程改进建议

1. **单随机种子与理想传感器/地面**：本轮主矩阵采用单种子 `seed=39000`、干燥平地/规则障；后续可补充多随机种子、湿滑/碎石 `Crr` 灵敏度扫描及地面-空中动态风阵风耦合。
2. **平地滚行舵机功耗偏高（54.1%）**：`calib_roll` 中舵机保持耗电 `0.02284 Wh`（占总 `0.04222 Wh` 的 **54.1%**），远大于轮毂牵引耗电 `0.00396 Wh`（9.4%）。借鉴原版 ATMO 的**自锁传动/待机断电策略**，可在纯平巡航和驻留等待中把地面功率从 `13.7 W` 压至 `~5–7 W`，并使 `perch_and_wait` 对 `quad_lw_landed` 全时段占优。
3. **机构轻量化空间巨大**：`4× swing`（2.10 kg）+ `4× tilt`（0.76 kg）合计占整机 **45.5%**；若结合任务需求评估"保留 4 轮独立倾转、精简摆臂行程或采用半联动"方案，可显著把死重压至 `15%–20%` 区间，使回本占比从 `45.0%` 降至 `23.7%–30.6%`。
4. **S 弯窄廊差速规划**：当前 `r9_hdof_active` 虽比低自由度代理少撞壁 36.2%，但仍需改进曲率前瞻与原地微调策略方可无碰穿越极限 S 弯。
