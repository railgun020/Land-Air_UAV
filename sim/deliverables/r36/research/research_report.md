# R36 权威联网调研报告：纯动态避障（Track A）与抗模式横跳 RL/Residual RL（Track B）

> **编制角色**：`r36-research` ｜ **日期**：2026-12-28 ｜ **服务对象**：`r36-dyn-avoid`（Track A）、`r36-rl-harsh`（Track B）  
> **数据来源声明**：本报告引用的 43 篇论文/基准/工具链条目均通过本轮联网检索（`search_web`）核验标题、作者、年份、arXiv ID/DOI 或官方仓库 URL，完整结构化索引见同目录 [sources.json](sources.json)。凡本轮未直接核验到精确页码/子表数字的细节，文中均显式标注，**不编造任何实验数据**。

---

## 0. 背景对齐：R35 基线痛点（直接取自实仿产物）

基于只读检查 [README.md](../../r35_plan_e/README.md) 与 [obstacle_matrix.json](../../r35_plan_e/obstacles/obstacle_matrix.json)，R35（ATMO R9，`1200 Hz` 原生 MuJoCo 闭环，无真值飞控 `oracle = false`，双 4S 电源基线）在 `nominal_14` 达成 `14/14`（100%）严格通过，但在 `harsh_regression`（12 个恶劣扰动同源种子算例）仅 **`3/12` 严格通过、`5/12` 通行通过、1 卡死、0 翻车**。

下表汇总全部 12 个 `harsh` 算例的实测失败模式（直接由 `obstacle_matrix.json` 导出）：

| 算例 `case_id` | 严口径 | 通行 | `fail_reason` | 模式切换次数 `sw` | 最大横向偏离 `|y|` (m) | 最大偏航 `yaw` (°) | 非轮接触 `nw` | 抵达时间 (s) |
| --- | :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: |
| `mixed_harsh_s3500` | False | True | `nonwheel_contact` | 11 | 1.521 | 46.3 | 30 | 20.295 |
| `mixed_harsh_s3501` | True | True | `PASS` | 11 | 1.847 | 52.2 | 0 | 19.674 |
| `mixed_harsh_s3502` | True | True | `PASS` | 7 | 0.150 | 16.0 | 0 | 16.580 |
| `ditch_harsh_s3500` | False | False | `lateral_departure` | **19** | **3.502** | **90.3** | 0 | `None` |
| `ditch_harsh_s3501` | True | True | `PASS` | 6 | 0.107 | 63.7 | 0 | 16.511 |
| `ditch_harsh_s3502` | False | False | `lateral_departure` | **19** | **3.620** | **92.6** | 0 | `None` |
| `stairs_40_harsh_s3500` | False | False | `stalled` | **19** | 1.218 | 26.2 | 0 | `None` |
| `stairs_40_harsh_s3501` | False | False | `timeout` | **19** | 1.803 | 37.7 | 0 | `None` |
| `stairs_40_harsh_s3502` | False | False | `timeout` | **17** | 1.963 | 52.9 | 0 | `None` |
| `ramp_harsh_s3500` | False | True | `nonwheel_contact` | 6 | 0.088 | 17.4 | 1 | 13.487 |
| `ramp_harsh_s3501` | False | False | `timeout` | **19** | 0.847 | 27.7 | 0 | `None` |
| `ramp_harsh_s3502` | False | False | `lateral_departure` | **19** | **3.377** | **91.1** | 0 | `None` |

**根因诊断（直接映射到 R36 两大研究命题）**：
1. **模式横跳（Mode Chattering）**：9 个失败算例中有 **6 个触发 `sw=19`（疑似触及记录/逻辑上限）**、1 个 `sw=17`，典型如 `GROUND_CRUISE ↔ AIR_PREP ↔ AIR_TAKEOFF ↔ SLOPE_ASSIST` 反复振荡，直接消耗时间/电量并导致 `stalled`/`timeout`。
2. **偏航与横向发散（Lateral Departure）**：3 个 `lateral_departure` 算例均同时伴随 `sw=19` 与 **`yaw = 90.3°–92.6°`、`|y| = 3.377–3.620 m`**，说明频繁模式切换叠合扰动放大了无真值航向估计与横向控制偏差。
3. **动态避障空白**：R35 全部场景均为静态障碍/地形越障，尚未建立无真值泄漏、同场公平对比的**纯动态避障（Track A）**权威评测框架。

---

## 1. 主题一：纯动态避障权威 Benchmark、评价指标与前沿算法（支撑 Track A）

### 1.1 权威动态避障 Benchmark / 数据集 / 仿真套件对比

| Benchmark / 框架 | 年份 / 机构 | 平台 | 障碍运动模型 | 传感输入假设 | 核心评价指标 | 对 R36 Track A 的借鉴价值 |
| --- | --- | --- | --- | --- | --- | --- |
| **BARN** (`2008.13315`) | 2020 / UT Austin | 地面 UGV（Jackal） | 静态（300 个元胞自动机地图，按难度排序） | 局部激光雷达 / 里程计（无全局真值障碍） | SR、TTG、碰撞判定 | 按量化难度梯度（Easy/Med/Hard）分层组织地图 |
| **DynaBARN** (SSRR 2022) | 2022 / UT Austin & GMU | 地面 UGV（Jackal） | **多运动廓线（motion profiles）**：不同速度、加减速、轨迹平滑度/可预测性（60 个 Gazebo 场景） | 局部激光/深度感知 + 里程计 | SR、CR（**单次轻碰即失败**）、TTG | **核心借鉴**：禁止仅用单一匀速障碍模型，应设计多运动廓线分层难度 |
| **Arena-Bench / Arena-Rosnav** (`2206.05728`) | 2022 / TU Berlin | 多底盘（差速/阿克曼/全向） | Pedsim 社会力模型（如 5/10 行人，均速 ~0.3 m/s）及动态随机路径 | 局部 LiDAR / 局部代价图（同一接口对比 DWA/TEB/MPC/CADRL/DRL） | 安全（CR、最小间距、违规时长）、效率（SR、时间、路径长、均速）、鲁棒（超时/冻结/恢复）、平滑（线/角加速度、jerk） | **核心借鉴**：4 类指标体系 + 冻结/恢复行为统计，同场统一接口公平比较 |
| **SocNavBench** (`2103.00047`) | 2021 / CMU | 地面移动机器人 | 真实行人轨迹回放（ETH/UCY 数据集） | 视觉/深度渲染 + 局部检测 | 社交舒适度、碰撞、路径效率、最小间距 | 交叉/非匀速/急停等真实非合作运动参考 |
| **SocialGym** (`2109.11011`) | 2021 / UT Austin | 2D 地面机器人 | 多智能体交互动态障碍 | 抽象局部 LiDAR 扫描与行人检测 | SR、CR、导航时间、舒适间距 | 轻量级局部感知契约模板（无像素开销、防真值泄漏） |
| **Flightmare** (`2009.00563`) | 2020 / UZH-RPG | 四旋翼 UAV | 可配置动态/静态障碍 | 解耦物理（可达 200 kHz）与渲染（可达 230 Hz） | 任务成功率、轨迹追踪误差、计算吞吐 | 高频仿真-控制解耦思想（适配 R36 1200 Hz 物理 + 低频规划） |
| **Agilicious** (Sci. Robot. 2022) | 2022 / UZH-RPG | 开源敏捷四旋翼 | 静态/动态门与障碍 | 板载双目/IMU/VIO（GPU 推理） | 飞行速度、追踪 RMSE、控制延迟 | 验证 Jetson 级嵌入式板端算力预算可行性 |
| **Agile Autonomy** (`2110.05113`) | 2021 / UZH-RPG | 四旋翼 UAV | 复杂未知自然障碍（森林等） | 仅板载深度/IMU（特权教师仅训练期可见） | SR、平均飞行速度、碰撞率 | 明确区分训练期特权信息与评测期无真值感知 |
| **Fast-Planner** (`1907.01531`) | 2019 / HKUST | 四旋翼 UAV | 未知静态/准动态障碍 | 局部深度点云 → **ESDF 地图** | 规划时间（ESDF 4.01 ms + 优化 3.29 ms = **7.30 ms**）、动力学可行性 | 作为 ESDF 开销反面基准，解释为何板端避障应尽量免 ESDF |
| **EGO-Planner** (`2008.08835`) | 2020 / ZJU FAST | 四旋翼 UAV | 未知杂乱环境 | 局部深度/占据栅格（**ESDF-free**） | 平均规划 **0.81 ms**（`t_ESDF=0 ms`，相对 Fast-Planner ~9× 提速） | 证明直接对局部障碍/引导路径提取梯度可达到亚毫秒级 |
| **EGO-Swarm / Sci. Robot. 2022** | 2021–2022 / ZJU FAST | 微型多机编队 | 密林静态 + 同伴动态轨迹 | 板载深度 + 轻量无线轨迹广播（MINCO） | 机间最小间距、成功率、重规划延迟 | 局部窗口/异步重规划范式 |
| **MADER / RMADER** (`2010.11061` / `2209.13667`) | 2020 / 2023 / MIT ACL | 3D 多机 UAV | 不可预测动态障碍 + 异步同伴 | MINVO 外包单纯形 + 两阶段延迟校验 | RMADER 在通信延迟下 **100%** 无碰撞（基线约 83%） | 显式处理**感知/通信延迟**与安全备份校验 |
| **FASTER** (`2001.04420`) | 2021 / MIT & JPL | UAV / 地面 | 未知环境（高至 7.8 m/s） | 局部占据栅格（已知自由 + 未知空间） | 高速安全性、重规划时间（MIQP） | “始终保留已知自由空间安全备份轨迹”的递归安全思想 |
| **TARE** (`2103.00050`) | 2021 / CMU | 地面/空中 | 大尺度复杂 3D 未知环境 | 局部稠密 + 全局稀疏点云 | 探索体积效率 +80%，耗时降 >50% | 多尺度局部稠密/全局稀疏预算分配 |
| **SPL 评测共识** (`1807.06757`) | 2018 / 多机构共识 | 具身导航通用 | 通用 | 统一任务接口 | $\text{SPL}=\frac{1}{N}\sum_{i=1}^N S_i\frac{l_i}{\max(p_i,l_i)}$ | **必选核心指标**：惩罚“绕大圈/原地打转但最终碰巧成功” |

> **关键量化注记**：
> - 在 **DynaBARN**（SSRR 2022）的经典基线测试中，单次轻碰即判定失败；在简单与中等动态场景，**DWA 成功率约为 TEB 的 2 倍**；在困难动态场景，**TEB 成功率接近 0%，DWA 仍维持约 17%**。
> - 在 **EGO-Planner**（`arXiv:2008.08835`）表 III 中：EWOK 耗时 `246.12 + 1.39 ≈ 247.51 ms`，Fast-Planner 耗时 `4.01 + 3.29 = 7.30 ms`，EGO-Planner 仅 **`0 + 0.81 = 0.81 ms`**。
> - **RMADER**（`arXiv:2209.13667`）针对真实通信延迟引入 Delay Check 与两阶段发布，将异步多机无碰撞成功率提升至 **100%**（对照异步基线约 83%）。

### 1.2 动态避障前沿算法对比（面向 Jetson 级板端算力与陆空两栖平台）

| 类别 | 算法 | 代表文献 | 核心公式要点 | 板端算力量级 | 对非完整地面/低空两栖的适配性与工程陷阱 |
| --- | --- | --- | --- | --- | --- |
| **反应式/几何** | **APF / 改进 APF** | Khatib (1986) 及相对速度/目标距改进变体 | $\mathbf{F}=\mathbf{F}_{\text{att}}(\mathbf{p}-\mathbf{p}_g)+\mathbf{F}_{\text{rep}}(d,\mathbf{v}_{\text{rel}},\|\mathbf{p}-\mathbf{p}_g\|)+\mathbf{F}_{\text{rot}}$ | 微秒级（`<0.1 ms`） | **陷阱**：对称障碍局部极小值死锁、狭缝震荡、目标附近被斥力挡住（GUCON）。**工程必加**：相对速度项、目标距离衰减因子、死锁正交扰动与速度阻尼。 |
| **反应式/几何** | **VO / RVO / ORCA / NH-ORCA** | Fiorini & Shiller (1998); van den Berg (2008/2011); Alonso-Mora (DARS 2010/STAR 2013) | 速度障碍锥 $\mathrm{VO}_{A|B}^{\tau}=\{\mathbf{v}:\exists t\in(0,\tau],\, t\mathbf{v}\in D(\mathbf{p}_B-\mathbf{p}_A, r_A+r_B)\}$；ORCA 以最小修正半平面求 LP：$\min_{\mathbf{v}\in \cap H_{A|B}^\tau}\|\mathbf{v}-\mathbf{v}_{\text{pref}}\|^2$；**NH-ORCA** 引入非完整跟踪误差膨胀半径与允许全向速度集 $S_{AHV}$ | 低（`<0.5 ms`） | **优势**：显式处理动态障碍速度向量与 TTC 视野 $\tau$，计算极轻。**陷阱**：对**非合作/急停/折返**障碍不应默认 50/50 互惠（应设责任权重 $\alpha=1.0$ 独担避让，否则对迎面匀速障碍少避一半！）；未膨胀跟踪误差会因轮式转向滞后擦碰。 |
| **反应式/采样** | **DWA / Dynamic-DWA** | Fox, Burgard & Thrun (1997) | 在可达速度窗口 $V_d = V_s \cap V_a \cap V_{\text{brake}}$ 内采样 $(v,\omega)$，前向滚转短圆弧评分：$G(v,\omega)=\alpha\,\text{head}+\beta\,\text{dist}_{\text{pred}}+\gamma\,\text{vel}$ | 低（`0.5–3 ms`） | **优势**：原生满足加减速与制动距离约束，DynaBARN 强基线。**陷阱**：经典版将障碍视为静止，必须注入局部测速后的前向线性外推 $\hat{\mathbf{p}}_j(t)=\mathbf{p}_j+\hat{\mathbf{v}}_j t$（Dynamic-DWA）；短视野易在交叉高速障碍前“急刹冻结”。 |
| **轨迹优化** | **TEB** | Rösmann et al. (2013/2017) | 将位姿-时间间隔序列 $(\mathbf{s}_k, \Delta T_k)$ 建为稀疏超图（`g2o`）多目标非线性优化 | 中（`5–30 ms`） | **陷阱**：在 DynaBARN 动态困难场景下因优化重解滞后与急停转向抖动表现弱于 DWA；嵌入式需限迭代步数与滑窗长度。 |
| **随机 MPC** | **MPPI / BR-MPPI** | Williams et al. (2017/2018); `2407.13693`; `2506.07325` | 信息论路径积分加权：$u_t^*=\sum_{k=1}^K \frac{\exp(-S(\tau_k)/\lambda)}{\sum_j \exp(-S(\tau_j)/\lambda)} u_{t,k}$；BR-MPPI 将 CBF 不等式转化为带 barrier-rate 参数的流形投影 | 中高（CPU 易慢；GPU/JAX 可达 `≥100 Hz`） | **优势**：天然适配非光滑地形/执行器饱和/非二次成本。**陷阱**：无 GPU 并行时 1200 Hz 下只宜做 `10–25 Hz` 局部规划层；纯成本惩罚缺乏硬安全保证，狭窄动态场景易发生 sample starvation。 |
| **连续多项式优化** | **EGO-Planner / MINCO / MADER** | `2008.08835`; `2103.00190`; `2010.11061` | MINCO/B 样条参数化 + ESDF-free 梯度斥力或 MINVO 分离超平面约束 | 低至中（EGO `~0.81 ms`；MADER `~10 ms` 量级） | **适用性**：非常适合飞行/空中越障阶段；但对于地面带非完整约束与接触打滑的 R9 平台，需叠加底盘速度跟踪器与动态包络膨胀。 |
| **形式安全滤波** | **CBF-QP / HOCBF / DHOCBF / D-CBF** | Ames et al. (`1609.06408`); Xiao & Belta (TAC 2022); `2403.19122`; `2309.17226` | 位置安全函数 $h(\mathbf{x},t)=\|\mathbf{p}-\mathbf{p}_o(t)\|^2-R_{\text{safe}}^2\ge 0$；因速度/加速度控制相对阶 $r=2$，使用 **HOCBF**：$\ddot{h}+(\alpha_1+\alpha_2)\dot{h}+\alpha_1\alpha_2 h\ge 0$（离散版 DHOCBF），嵌入最小修正 QP：$\min_{\mathbf{u}}\|\mathbf{u}-\mathbf{u}_{\text{nom}}\|^2$ | 极低（小规模 QP `<0.3–1 ms`） | **优势**：可作为任意基线（甚至 RL）之上的**独立安全滤层**，显式纳入 $\dot{\mathbf{p}}_o(t)$ 与安全裕度。**陷阱**：多动态障碍叠加执行器饱和时 QP 可能无可行解（需 slack 松弛变量 + 安全制动回退）；预测速度噪声会诱发高频边界抖动，需对 $\hat{\mathbf{v}}_o$ 滤波并加入安全缓冲半径。 |
| **学习类** | **CADRL / GA3C-CADRL / SARL** | Chen et al. (`1609.07845`); Everett et al. (`1805.01956`); CrowdNav | LSTM/注意力编码可变数量动态障碍相对状态，输出最优局部避碰速度 | 推理 `<1–2 ms` | **陷阱**：强烈依赖训练分布内的障碍运动模型（如匀速/ORCA），面对分布外急停/随机折返泛化可能退化，且无形式安全保证；适合作为 Track A 的扩展对照而非零样本唯一安全层。 |

### 1.3 直接可落地的 **R36 Track A（纯动态避障赛道）** 设计建议

为满足 **1200 Hz 原生 MuJoCo 同场公平对比、严格无真值泄漏、Jetson 级板端可部署**，建议 `r36-dyn-avoid` 采用如下标准化设计：

1. **统一无真值局部感知契约（Zero Truth Leakage）**
   - 规划器仅运行在低频（如 **`20–50 Hz`**，每 24–60 个 1200 Hz 物理子步执行一次），输出目标 `(v_cmd, yaw_rate_cmd)` 或 `(vx_cmd, vy_cmd)` 给统一的底层 1200 Hz 地面/飞控执行器。
   - **传感器模型**：仅允许使用局部有限视距（如 `R_sense = 5.0 m`）的 **2D/2.5D LiDAR 射线簇或带噪局部障碍检测**，叠加卡尔曼滤波 / $\alpha$-$\beta$ 滤波估计障碍相对位置与速度 $(\hat{\mathbf{p}}_j, \hat{\mathbf{v}}_j)$，并注入真实感测延迟（如 `1–2` 规划帧）与高斯测距/测速噪声。严禁直接读取 `mjData` 中障碍真实未来轨迹或全局真值速度！

2. **多运动廓线场景矩阵（借鉴 DynaBARN + Arena-Bench）**
   - **S1 匀速横穿（Constant Velocity Crossing）**：2–4 个障碍垂直/斜向匀速横穿走廊。
   - **S2 变速/急停（Stop-and-Go / Variable Accel）**：障碍在机器人前方突然减速至 0 或加速切入。
   - **S3 交叉对向（Head-on & Multi-way Cross）**：多障碍在窄通道交汇，测试是否发生死锁冻结。
   - **S4 随机折返/非合作（Stochastic Reversal）**：障碍随机转向折返，检验算法在非互惠/预测失效下的鲁棒性。
   - 至少在每类场景跑多随机种子，报告 **严格单次轻碰即失败** 与 **软擦碰统计** 两口径。

3. **同场公平对比的 4 个算法配置（推荐 2 严格基线 + 2 进阶）**
   - **基线 1：`IAPF-Vel`（改进相对速度人工势场）** — `<0.1 ms`，加入相对速度斥力项、目标距衰减因子与局部死锁正交逃逸力，作为最轻反应式下限基线。
   - **基线 2：`Dynamic-DWA`（预测型动态窗口法）** — `~0.5–2 ms`，在可达 `(v, omega)` 窗口采样前向 1.2–2.0 s 圆弧轨迹，使用滤波估计的 $\hat{\mathbf{p}}_j+\hat{\mathbf{v}}_j t$ 做动态距离评分；必调参数：`sim_time`, `v_samples`, `w_samples`, `w_clearance`, `w_heading`, `w_vel`。
   - **进阶 3：`NH-ORCA-NC`（非合作非完整互惠速度障碍）** — `<0.5 ms`，关键改造：**对非合作动态障碍将避让责任比例设为 `α=1.0`（而非默认 `0.5`）**，按差速底盘跟踪误差膨胀安全半径 $r_{\text{eff}}=r_{\text{robot}}+r_{\text{obs}}+e_{\text{track}}+m_{\text{noise}}$，TTC 视野取 $\tau=2.0\text{–}3.5\text{ s}$。
   - **进阶 4：`DWA/NOM + DHOCBF-QP`（高阶控制障碍函数安全滤波器）** — `<1 ms`，在名义目标跟踪或 `Dynamic-DWA` 输出外包裹二阶/离散 HOCBF-QP 安全层（带松弛变量防无解），显式注入滤波障碍速度 $\hat{\mathbf{v}}_j$ 与保守加速度上界 $a_{o,\max}$，同时可输出“安全干预率/松弛激活率”评估边界压力。
   - *可选第 5 组（算力充足时）*：简化 CPU 向量化 **MPPI**（10–20 Hz，样本数 $K=128\text{–}256$、视野 $H=20$）验证采样 MPC 对比。

4. **统一评测指标卡（兼容 R35 + 对标 Arena-Bench / SPL）**
   - **安全**：`SR`（严格无碰抵达率）、`CR`（碰撞率，区分轻碰/重碰）、最小障碍表面净距 `d_min`、最小 `TTC_min`、安全缓冲区入侵时长占比。
   - **效率**：`SPL`（必选）、`TTG`（抵达时间，失败记惩罚或分列）、实际路径长度比 `L / L_opt`、能耗（`flight_Wh + ground_Wh`）。
   - **平滑与活跃度**：线/角加速度 RMS 与峰值、指令 `jerk`（防抖）、冻结/停滞时间占比（`v < 0.05 m/s`）。
   - **实时性与公平性**：每帧规划耗时 `mean / p95 / p99 (ms)`（确认满足 Jetson 级预算 `< 20 ms @ 50 Hz`）与 `zero_truth_leakage` 静态断言。

---

## 2. 主题二：陆空两栖 / 多模态抗模式横跳 RL & Residual RL（支撑 Track B）

### 2.1 陆空两栖 / 多模态机器人模态切换与控制文献

| 系统 / 论文 | 年份 / 来源 | 切换与控制架构 | 关键定量结论 / 对 R36 的启示 |
| --- | --- | --- | --- |
| **HyTAQ** (Kalantari & Spenko) | 2013 ICRA / 2014 T-RO (`10.1109/ICRA.2013.6631208`) | 被动滚动圆柱笼 + 四旋翼推力地面滚动/越障起飞 | 确立“地面省电巡航 + 遇障空中跨越”基本能源权衡；不涉及主动变形铰链 |
| **M4** (Sihite et al.) | 2023 *Nature Communications* (`10.1038/s41467-023-39018-y`) | 四附肢复用（涵道兼作车轮/腿）多模态变形 | 证明附肢复用可大幅提升运动可塑性；但**需着陆后变形**，在起伏地形易机械卡阻 |
| **ATMO** (Mandralis et al.) | 2025 `arXiv:2503.00609` | 单电机联动变形 + **150 Hz 形状/高度自适应 MPC** | 通过测力与烟雾实验识别关键倾角 **~60°** 地面效应；**启示**：切换控制器必须显式耦合当前机身高度/姿态与倾角，并在越过阈值 $z^*$ 时平滑过渡代价权重，而非硬切换跳变 |
| **TABV Temporal Mode Switching** (Pang et al.) | 2026 `arXiv:2609.26564` | **双分支时序模式选择器**（20 帧单点 ToF + IMU/里程计 + 垂向参考意图）+ 分离式地面/空中 RL 策略（统一推力-角速率接口） | 无需稠密地图或显式地形分类，101 m 交替陆空轨迹实测位置 RMSE 达 **0.08 m**；**核心启示**：**时序历史窗口**（避免单帧噪声诱发误切）+ **高层离散模式选择与底层稳定执行解耦**是消除陆空切换抖动的关键前沿范式 |

### 2.2 抗模式横跳、Residual RL 与 Reward Shaping 关键方法对比

| 范式 | 代表文献 | 核心机制与公式要点 | 解决 R35 哪类失败 | 主要风险 / 工程陷阱 |
| --- | --- | --- | --- | --- |
| **Residual Policy Learning (RPL / RRL)** | Silver et al. (`1812.06298`); Johannink et al. (`1812.03201`) | $\mathbf{u}_t = \text{clip}(\mathbf{u}_{\text{base}}(s_t) + \Delta_{\max}\cdot\pi_\theta(s_t), \mathbf{u}_{\min}, \mathbf{u}_{\max})$；**关键实践**：对输出均值层做 **zero-init**（初始残差严格为 0），训练第 0 步退化为经验证的 R35 基线控制器 | 消除无真值扰动下的 `yaw` 偏航漂移与横向发散（`|y|>3.5 m`），保留名义 14/14 基线安全底线 | 残差幅值 $\Delta_{\max}$ 过大可能破坏基线稳定性甚至诱发早期翻车；建议从 `10%–25%` 动作量级起步并做输出限幅 |
| **HyRL / MultiHyRL（滞环 + 驻留时间混合控制）** | de Priester et al. (`2204.00654`, RLC 2024) | 切换条件采用**双阈值滞环**（$\theta_{\text{enter}} > \theta_{\text{exit}}$）+ **最小驻留时间（dwell time）定时器** $\tau \ge T_{\text{dwell}}$（仅紧急翻车/坠落安全阀可旁路） | **直接根治 `sw=19` 乒乓横跳 / Zeno 现象**（例如 `GROUND ↔ AIR_PREP ↔ SLOPE_ASSIST` 秒级反复跳转） | $T_{\text{dwell}}$ 过长会导致真正遇陡坎/深沟时反应迟钝（需区分“允许升级为飞行”与“切回地面”的非对称驻留时长） |
| **CAPS（动作平滑正则化）** | Mysore et al. (`2012.06644`, ICRA 2021) | 在策略损失中直接叠加时间平滑项与空间平滑项：$\mathcal{L}_{\text{CAPS}} = \lambda_T \|\pi_\theta(s_t)-\pi_\theta(s_{t-1})\|_2 + \lambda_S \|\pi_\theta(s_t)-\pi_\theta(\bar{s}_t)\|_2,\;\bar{s}_t\sim\mathcal{N}(s_t,\sigma^2)$ | 抑制残差动作高频抖动、舵机/电机振荡与过流发热（原文在实体四旋翼降低近 **80%** 功耗） | $\lambda_T, \lambda_S$ 过大导致策略迟钝/欠响应；须先做观测归一化再设空间扰动半径 $\sigma$ |
| **Semi-MDP / Options / Switching Cost** | Bacon et al. (`1609.05140`); 近期 SMDP/action-persistence 研究 | 高层以宏观时间尺度/事件驱动选择模式 $m\in\mathcal{M}$，在奖励中加入显式切换/审议代价：$-c_{\text{sw}}\cdot\mathbb{I}(m_t\ne m_{t-1})$ 或动作保持（action repeat $k$ 步） | 缩小信誉分配视野，防止高层策略把“每步微调切换”当作免费自由度 | 若无 `T_dwell` 硬护栏，单纯小 $c_{\text{sw}}$ 仍可能在边界处震荡；若 $c_{\text{sw}}$ 过大则策略彻底放弃起飞并卡死（stalled） |
| **Reward Hacking 防护理论** | Skalse et al. (`2209.13085`); Amodei et al. (`1606.06565`) | 形式化表明绝大多数代理奖励不满足严格不可作弊条件；**不可仅靠软惩罚实现安全红线** | 防止策略为躲避 `sw` 惩罚原地停摆，或为刷进度斜穿边界触发 `lateral_departure` | 须用“**硬约束（`T_dwell`、滞环、边界安全护栏）+ 有界密集奖励 + 进度主目标**”组合 |
| **Domain / Dynamics Randomization + 课程学习** | Peng et al. (`1710.06537`); Bengio et al. (ICML 2009) | 训练期随机化摩擦、坡度/沟宽/障碍高度、感测偏置/噪声/延迟与风扰；由 nominal 渐进过渡到 harsh | 避免过拟合单一固定种子（R35 仅 3/12 通过 `harsh` 的本质是分布外失稳） | 初始直接上全强度 harsh 会导致探索全失败、梯度无信号 |

### 2.3 开源工具链与本地训练最佳实践（CPU + RTX 4060 8GB）

基于 **Gymnasium** (`2407.17032`) + **Stable-Baselines3** (`JMLR v22/20-1364`) + **MuJoCo** + **Andrychowicz et al.** (`2006.05990`) + **rliable** (`2108.13264`)：

1. **重要性能警示（SB3 官方文档结论）**：
   - 对于 **`MlpPolicy` PPO**，SB3 官方文档明确指出：**应优先使用 `device="cpu"` 配合 `SubprocVecEnv`**（多进程并行收集 1200 Hz MuJoCo 经验），而非默认 `DummyVecEnv` 或盲目上 GPU——小 MLP 下 CPU↔GPU 频繁张量搬运反而更慢，**RTX 4060 8GB 适合留给视觉 CNN、较大规模批处理或离线评测渲染**。
   - **必须启用 `VecNormalize`**（挂载在 `SubprocVecEnv` 外层），同步归一化观测与奖励；保存模型时必须同时保存 `vecnormalize.pkl` 统计量，**评估时设 `training=False, norm_reward=False`**，严防训练/评测分布错位。
   - **`MaskablePPO`（`sb3-contrib`）限制**：**原生仅支持离散动作空间（`Discrete` / `MultiDiscrete` / `MultiBinary`），不支持纯连续 `Box` 空间**！因此只有“高层离散模式调度器”（方案 B1）可直接用 `MaskablePPO`（且配合 `SubprocVecEnv` 时需在自定义 `Env` 类内部实现 `action_masks()` 方法，不能套用 `ActionMasker` 包装器）；连续残差控制（方案 B2）必须使用标准 `PPO` / `RecurrentPPO` / `SAC`。
2. **连续控制 PPO 推荐起步超参**（来自 SB3 RL Zoo / Andrychowicz et al. 2020）：
   - 网络：`net_arch=dict(pi=[64, 64], vf=[64, 64])` 或 `[128, 128]`（低维状态无需大模型），激活函数 `tanh`，启用正交初始化（SB3 默认）。
   - `learning_rate`: `3e-4`（可配合线性退火）；`gamma = 0.99`；`gae_lambda = 0.95`；`clip_range = 0.2`；`ent_coef = 0.0`（离散高层模式调度可试 `0.005–0.01` 防止早期策略塌缩）；`vf_coef = 0.5`；`max_grad_norm = 0.5`；`n_epochs = 10`；`batch_size = 64`（多环境并行时总 batch = `n_envs * n_steps`，宜令 `n_envs * n_steps` 处于 `2048–8192` 区间）。
3. **跨 seed 泛化与防过拟合评测标准（`rliable`, NeurIPS 2021）**：
   - 严禁只挑单一最好 seed 汇报！训练与测试种子必须严格隔离（如训练用随机生成地形/扰动种子，最终验收锁死独立未见过的 **R35 `harsh_12` 同源种子 + 额外 OOD 扰动种子**）。
   - 聚合报告采用 **`rliable` 的四分位均值（IQM）+ 分层 Bootstrap 95% 置信区间**，同时给出每项硬指标（严口径通过率、通行率、切换次数 `sw` 中位数/最大值、最大 `|y|` 与 `yaw`、`nw` 接触数）的基线对照表。

### 2.4 直接可落地的 **R36 Track B（抗模式横跳 RL & Residual RL）** 架构建议

强烈建议 `r36-rl-harsh` **先冻结已验证的 1200 Hz 底层姿态/飞控/电机安全限幅（不从零端到端训电机 PWM）**，优先按 **“先稳切换、再补残差”** 两条互补路径推进并做消融对比：

#### 路径 B1：高层离散模式调度（SMDP + 硬滞环/驻留 + `MaskablePPO`）
- **决策频率**：低频 **`5–10 Hz`**（每 120–240 个 1200 Hz 物理子步决策一次），天然构成 Semi-MDP 时间抽象。
- **动作空间**：离散模式请求 $m_t \in \{\text{GROUND\_CRUISE}, \text{SLOPE\_ASSIST}, \text{AIR\_TAKEOFF}, \text{AIR\_HOLD/LAND}\}$（或简化为 `HOLD_CURRENT / ESCALATE_AIR / DESCEND_GROUND` 3 动作相对指令）。
- **硬护栏（借鉴 HyRL `2204.00654`）**：
  - 在 `Env.action_masks()` 中动态屏蔽违反 **最小驻留时间 `T_dwell`**（例如地面→起飞后至少保持 `1.0–1.5 s`、切回地面后冷却 `0.8–1.2 s`）或违反物理可行条件（如离地高度过高时禁止直接切 `GROUND_CRUISE`）的动作，**从结构上根除 `sw=19` 横跳**。
  - 若使用固定低层状态机过渡态（`AIR_PREP`/`AIR_LAND`），则过渡态期间自动 mask 掉其他模式指令，防止过渡中断。
- **观测空间（严格无真值，借鉴 `2609.26564`）**：近 `K=10–20` 帧时序堆叠（或 `RecurrentPPO`）的局部可观量：`[roll, pitch, yaw_err_est, vx_est, vy_est, vz_est, z_agl_tof, current_mode_onehot, dwell_elapsed_norm, recent_switch_count, terrain_ahead_profile_tof, battery_V_norm]`。

#### 路径 B2：Zero-Init 有界 Residual PPO（连续偏航/横向/推力微调残差）
- **前提**：先挂载滞环+驻留护栏得到**低横跳基线控制器** `u_base`（确保 `sw` 从 19 降至 `≤6–8`），再在其上叠加残差：
  $$\mathbf{u}_{\text{cmd}}(t) = \mathbf{u}_{\text{base}}(t) + \mathrm{clip}\big(\mathbf{W}_{\Delta}\cdot\pi_\theta(\mathbf{o}_t),\; -\boldsymbol{\Delta}_{\max},\; +\boldsymbol{\Delta}_{\max}\big)$$
- **残差建议维度（精简低维、高杠杆）**：`[Δyaw_rate_cmd, Δvy_or_steer_bias, Δpitch_trim, Δthrust_bias]`（3–4 维即可直击 `|y|` 侧偏、`yaw=90°` 发散与 `stairs_40` 卡死，远优于直接输出 16 维 `ctrl`）。
- **Zero-Init 实现要点**：将 Actor 最终线性层权重和偏置初始化为 `0`（或极小值 `1e-3`），确保训练初始期行为与强基线 100% 一致；初始残差限幅 $\Delta_{\max}$ 设为基线常用范围的 `15%–25%`。

#### 统一防作弊奖励函数模板（建议 `r36-rl-harsh` 据量纲标定）
$$r_t = \underbrace{w_p \cdot \text{clip}\!\left(\frac{\Delta x_{\text{est}}}{dt},\,-v_p,\,v_p\right)}_{\text{前向进度（有界）}} + \underbrace{w_g \cdot \mathbb{I}(\text{goal})}_{\text{抵达奖励}} - \underbrace{w_y \cdot \phi(|y|; y_{\text{soft}}, y_{\text{lim}})}_{\text{横向走廊势垒}} - \underbrace{w_\psi \cdot \psi_{\text{err}}^2}_{\text{偏航收敛}} - \underbrace{w_{\text{sw}} \cdot \mathbb{I}(m_t \ne m_{t-1})}_{\text{切换代价}} - \underbrace{w_{\text{rate}} \|a_t - a_{t-1}\|_2^2}_{\text{动作率/CAPS 平滑}} - \underbrace{w_{\text{nw}} \cdot \mathbb{I}(\text{nonwheel})}_{\text{非轮接触}} - \underbrace{w_{\text{fail}} \cdot \mathbb{I}(\text{flip/out})}_{\text{终止惩罚}}$$

**反 Reward Hacking 核查清单**：
- **严禁无上限累积存活正奖励**（否则策略学会原地徘徊刷分）。
- **必须设进度上限**并确保 `w_sw` 不超过成功抵达带来的净期望增益（防止策略为省切换费在陡坎前直接躺平 `stalled`）。
- **横向走廊惩罚采用递增势垒**（如 `|y| < 0.5 m` 零/微惩罚，`0.5 < |y| < 1.5 m` 二次增长，`> 2.0 m` 触发硬终止扣分），比全段大权重更易训练。
- **阶段课程学习（3 阶段）**：
  - Stage 1（Nominal + 弱噪声）：`mixed/ditch/ramp/stairs_40` 基础地形，固定较低扰动，验证策略收敛且优于或持平基线 `14/14`；
  - Stage 2（中度 DR）：随机化地面摩擦、风扰、IMU/偏航漂移、ToF 噪声与延迟，引入 `10–20%` 强扰动样本；
  - Stage 3（Harsh 全量 DR + 回归锁定）：混合全强度恶劣扰动；用**独立未见过的 R35 `harsh_12` 种子**做严格盲测（同时对比基线控制器、纯滞环/驻留规则版、B1 高层 RL、B1+B2 残差 RL 四组消融！）。

> **务实提醒（消融优先级）**：在启动耗时 RL 训练之前，**强烈建议先实现“纯规则版滞环 + 非对称最小驻留时间 + 偏航走廊恢复”作为强对照组（R36-Rule-Baseline）**！如此才能科学量化 RL（B1/B2）相较纯控制理论改进的真实增益，避免把“规则修好横跳”误归功于 RL。

---

## 3. 完整参考文献列表（全部经 `search_web` 核验）

1. Perille, D., Truong, A., Xiao, X., & Stone, P. (2020). *Benchmarking Metric Ground Navigation*. IEEE SSRR. [arXiv:2008.13315](https://arxiv.org/abs/2008.13315)
2. Nair, A., Jiang, F., Hou, K., Xu, Z., Li, S., Xiao, X., & Stone, P. (2022). *DynaBARN: Benchmarking Metric Ground Navigation in Dynamic Environments*. IEEE SSRR 2022, pp. 347–352. [GitHub](https://github.com/aninair1905/DynaBARN)
3. Kästner, L., et al. (2022). *Arena-Bench: A Benchmarking Suite for Obstacle Avoidance Approaches in Highly Dynamic Environments*. IEEE RA-L. [arXiv:2206.05728](https://arxiv.org/abs/2206.05728)
4. Anderson, P., et al. (2018). *On Evaluation of Embodied Navigation Agents*. [arXiv:1807.06757](https://arxiv.org/abs/1807.06757)
5. Biswas, A., et al. (2021). *SocNavBench: A Grounded Simulation Testing Framework for Evaluating Social Navigation*. [arXiv:2103.00047](https://arxiv.org/abs/2103.00047)
6. Holtz, J., & Biswas, J. (2021). *SOCIALGYM: A Framework for Benchmarking Social Robot Navigation*. [arXiv:2109.11011](https://arxiv.org/abs/2109.11011)
7. Song, Y., Naji, S., Kaufmann, E., Loquercio, A., & Scaramuzza, D. (2020). *Flightmare: A Flexible Quadrotor Simulator*. CoRL 2020. [arXiv:2009.00563](https://arxiv.org/abs/2009.00563)
8. Foehn, P., et al. (2022). *Agilicious: Open-Source and Open-Hardware Agile Quadrotor for Vision-Based Flight*. Science Robotics. [GitHub](https://github.com/uzh-rpg/agilicious)
9. Loquercio, A., Kaufmann, E., Ranftl, R., Müller, M., Koltun, V., & Scaramuzza, D. (2021). *Learning High-Speed Flight in the Wild*. Science Robotics. [arXiv:2110.05113](https://arxiv.org/abs/2110.05113)
10. Zhou, B., Gao, F., Wang, L., Liu, C., & Shen, S. (2019). *Robust and Efficient Quadrotor Trajectory Generation for Fast Autonomous Flight* (Fast-Planner). IEEE RA-L. [arXiv:1907.01531](https://arxiv.org/abs/1907.01531)
11. Zhou, X., Wang, Z., Ye, H., Xu, C., & Gao, F. (2020). *EGO-Planner: An ESDF-free Gradient-based Local Planner for Quadrotors*. IEEE RA-L. [arXiv:2008.08835](https://arxiv.org/abs/2008.08835)
12. Zhou, X., Zhu, J., Zhou, H., Xu, C., & Gao, F. (2021). *EGO-Swarm: A Fully Autonomous and Decentralized Quadrotor Swarm System in Cluttered Environments*. ICRA 2021. [arXiv:2011.04183](https://arxiv.org/abs/2011.04183)
13. Zhou, X., et al. (2022). *Swarm of micro flying robots in the wild*. Science Robotics. [DOI:10.1126/scirobotics.abm5954](https://doi.org/10.1126/scirobotics.abm5954)
14. Wang, Z., Zhou, X., Xu, C., & Gao, F. (2022). *Geometrically Constrained Trajectory Optimization for Multicopters* (MINCO/GCOPTER). IEEE T-RO, 38(5), 3259–3278. [arXiv:2103.00190](https://arxiv.org/abs/2103.00190)
15. Tordesillas, J., & How, J. P. (2020). *MADER: Trajectory Planner in Multi-Agent and Dynamic Environments*. [arXiv:2010.11061](https://arxiv.org/abs/2010.11061)
16. Kondo, K., Tordesillas, J., Lusk, P. C., et al. (2023). *Robust MADER: Decentralized and Asynchronous Multiagent Trajectory Planner Robust to Communication Delay*. IEEE RA-L. [arXiv:2209.13667](https://arxiv.org/abs/2209.13667)
17. Tordesillas, J., Lopez, B. T., Everett, M., & How, J. P. (2021). *FASTER: Fast and Safe Trajectory Planner for Navigation in Unknown Environments*. IEEE T-RO. [arXiv:2001.04420](https://arxiv.org/abs/2001.04420)
18. Cao, C., Zhu, H., Choset, H., & Zhang, J. (2021). *TARE: A Hierarchical Framework for Efficiently Exploring Complex 3D Environments*. RSS 2021. [arXiv:2103.00050](https://arxiv.org/abs/2103.00050)
19. Chen, Y. F., Liu, M., Everett, M., & How, J. P. (2017). *Decentralized Non-communicating Multiagent Collision Avoidance with Deep Reinforcement Learning* (CADRL). ICRA 2017. [arXiv:1609.07845](https://arxiv.org/abs/1609.07845)
20. Everett, M., Chen, Y. F., & How, J. P. (2018). *Motion Planning Among Dynamic, Decision-Making Agents with Deep Reinforcement Learning* (GA3C-CADRL). IROS 2018. [arXiv:1805.01956](https://arxiv.org/abs/1805.01956)
21. Ames, A. D., Xu, X., Grizzle, J. W., & Tabuada, P. (2017). *Control Barrier Function Based Quadratic Programs for Safety Critical Systems*. IEEE TAC. [arXiv:1609.06408](https://arxiv.org/abs/1609.06408)
22. Liu, et al. (2024). *Safety-Critical Planning and Control for Dynamic Obstacle Avoidance Using Control Barrier Functions* (DHOCBF). [arXiv:2403.19122](https://arxiv.org/abs/2403.19122)
23. Dai, et al. (2023). *Differentiable Optimization Based Time-Varying Control Barrier Functions for Dynamic Obstacle Avoidance*. [arXiv:2309.17226](https://arxiv.org/abs/2309.17226)
24. CBFkit Authors (2024). *Model Predictive Path Integral Methods with Reach-Avoid Tasks and Control Barrier Functions*. [arXiv:2407.13693](https://arxiv.org/abs/2407.13693)
25. Kim, T., et al. (2025). *BR-MPPI: Barrier-Rate Guided MPPI for Enforcing Multiple Inequality Constraints with Learned Signed Distance Fields*. [arXiv:2506.07325](https://arxiv.org/abs/2506.07325)
26. Kalantari, A., & Spenko, M. (2013/2014). *Design and experimental validation of HyTAQ, a Hybrid Terrestrial and Aerial Quadrotor*. ICRA 2013 [DOI:10.1109/ICRA.2013.6631208](https://doi.org/10.1109/ICRA.2013.6631208) / IEEE T-RO 2014 `10.1109/TRO.2014.2337555`.
27. Sihite, E., Kalantari, A., Nemovi, R., Ramezani, A., & Gharib, M. (2023). *Multi-Modal Mobility Morphobot (M4) with appendage repurposing for locomotion plasticity enhancement*. Nature Communications. [DOI:10.1038/s41467-023-39018-y](https://doi.org/10.1038/s41467-023-39018-y)
28. Mandralis, I., Nemovi, R., Ramezani, A., Murray, R. M., & Gharib, M. (2025). *ATMO: An Aerially Transforming Morphobot for Dynamic Ground-Aerial Transition*. [arXiv:2503.00609](https://arxiv.org/abs/2503.00609)
29. Pang, R., Li, M., et al. (2026). *Learning Air-Ground Motion Control with Temporal Mode Switching and Cross-Terrain Tracking*. [arXiv:2609.26564](https://arxiv.org/abs/2609.26564)
30. Silver, T., Allen, K. R., Tenenbaum, J. B., & Kaelbling, L. P. (2018). *Residual Policy Learning*. [arXiv:1812.06298](https://arxiv.org/abs/1812.06298)
31. Johannink, T., Bahl, S., Nair, A., et al. (2019). *Residual Reinforcement Learning for Robot Control*. ICRA 2019. [arXiv:1812.03201](https://arxiv.org/abs/1812.03201)
32. de Priester, J., Sanfelice, R. G., & van de Wouw, N. (2022). *Hysteresis-Based RL: Robustifying Reinforcement Learning-based Control Policies via Hybrid Control*. ACC 2022. [arXiv:2204.00654](https://arxiv.org/abs/2204.00654)（扩展 MultiHyRL 见 RLJ/RLC 2024）
33. Mysore, S., Mabsout, B. E., Mancuso, R., & Saenko, K. (2021). *Regularizing Action Policies for Smooth Control with Reinforcement Learning* (CAPS). ICRA 2021. [arXiv:2012.06644](https://arxiv.org/abs/2012.06644)
34. Bacon, P.-L., Harb, J., & Precup, D. (2017). *The Option-Critic Architecture*. AAAI 2017. [arXiv:1609.05140](https://arxiv.org/abs/1609.05140)
35. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
36. Schulman, J., Moritz, P., Levine, S., Jordan, M. I., & Abbeel, P. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016. [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
37. Peng, X. B., Andrychowicz, M., Zaremba, W., & Abbeel, P. (2018). *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization*. ICRA 2018. [arXiv:1710.06537](https://arxiv.org/abs/1710.06537)
38. Skalse, J., Howe, N. H. R., Krasheninnikov, D., & Krueger, D. (2022). *Defining and Characterizing Reward Gaming*. NeurIPS 2022. [arXiv:2209.13085](https://arxiv.org/abs/2209.13085)
39. Amodei, D., et al. (2016). *Concrete Problems in AI Safety*. [arXiv:1606.06565](https://arxiv.org/abs/1606.06565)
40. Andrychowicz, M., et al. (2020). *What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study*. ICLR 2021. [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)
41. Raffin, A., et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. JMLR 22(268). [jmlr.org/papers/v22/20-1364.html](https://jmlr.org/papers/v22/20-1364.html)
42. Towers, M., et al. (2024). *Gymnasium: A Standard Interface for Reinforcement Learning Environments*. [arXiv:2407.17032](https://arxiv.org/abs/2407.17032)
43. Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. C., & Bellemare, M. G. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (`rliable`). NeurIPS 2021. [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)

> **另注（经典教科书/基础文献）**：上文算法表中提及的 Khatib (1986, APF)、Fox et al. (1997, DWA)、Fiorini & Shiller (1998, VO)、van den Berg et al. (2008 RVO / 2011 ORCA)、Alonso-Mora et al. (2010/2013 NH-ORCA)、Rösmann et al. (2013/2017 TEB)、Xiao & Belta (2022 HOCBF, IEEE TAC 67(7))、Williams et al. (2017/2018 MPPI/IT-MPC) 及 Bengio et al. (2009 Curriculum Learning) 均已在 `search_web` 中核验存在与核心公式/结论，但因部分经典出版物无开放 arXiv 直链，未强行写入猜测 URL 至 `sources.json`。
