# R39 交接文档：翼轮/陆空两栖（ATMO/R9）vs 纯四旋翼优势场景验证

> **核心目标转向**：不再执着于“四轮严格贴地 / 横贴斜墙稳爬 ≥10 s”。本轮（R39）要回答的核心科学/工程问题是：
> **利用翼轮两栖构型能力（无需强制四轮全程贴地），在哪些典型任务与恶劣环境下，ATMO（R9/HW2）比同源基线的纯四旋翼明显更好？在哪些场景下纯四旋翼反而占优？**
> 所有结论必须来自可复现的权威调研 + **原生 MuJoCo 1200 Hz 物理闭环公平对照实验** + 视频与独立审计证据。

---

## 1. 当前工作区现状与已有资产（截至 R38）

### 1.1 受保护基准（严禁修改）
- 历史快照：`baseline_protected_snapshot.json`（未入库：`deliverables/r38/audit/baseline_protected_snapshot.json`）（共 **23,384** 个受保护文件，含 R9 `1215_R9_1170-3.zip`、`HW2.json`、`R17-inputs.sha256`、`atmo_r34..r37` 与 `deliverables/r34..r37`；R38 亦应只读保护，新代码与产物隔离于 `atmo_r39/` 与 `deliverables/r39/`）。
- 物理与硬件红线：MuJoCo **1200 Hz**（`dt = 1/1200 s`）、`gravity = [0, 0, -9.81]`、零基座外力（`max_abs_xfrc_base = 0.0`, `max_abs_qfrc_applied = 0.0`）、原装单向正推 `prop_mode="pos_prop"`（ESC 峰值 `≤ 80 A`）、优先 **`oracle = False`**（无真值泄漏）。

### 1.2 已完成的恶劣环境 / 两栖相关工作（回答“目前已做到哪一步”）

| 轮次 | 主题与关键代码 | 核心结论与局限（是否涉及恶劣飞行/两栖穿越） | 视频路径 |
| --- | --- | --- | --- |
| **R34** | 多倾角与基础对比 | 早期 `ψ=0°` 爬墙与地形基线（`mixed` 失败）。 | `r34_angle_comparison.mp4`（未入库：`deliverables/r34/videos/r34_angle_comparison.mp4`） (`788K`) |
| **R35** | 越障 + 爬墙理论边界<br>`atmo_r35/`（含 `avionics/`、`multiscene/`、`dr/`） | **已完成无真值越障**：`nominal` 14/14 全通（`curb_80` / `speed_bumps` / `ditch_ramp` / `asym_bump` / `rocky_ramp` / `wall_obstacle_approach`）；`harsh` 仅 `3/12` strict（`5/12` trav，0 翻车）；另含 `8 s` 竖墙 `Back-Down` 粘墙缓滑与 `ψ=-90°` 横贴 `40°` 理论突破。 | [r35_obstacle_2x2.mp4](../deliverables/r35_plan_e/videos/r35_obstacle_2x2.mp4) (`1.3M`)<br>[r35_wall_climb_2x2.mp4](../deliverables/r35_plan_e/videos/r35_wall_climb_2x2.mp4) (`528K`) |
| **R36 Track A** | 纯动态避障 vs 两栖越顶<br>`atmo_r36/dyn_avoid/` | **已完成窄走廊两栖越顶穿越**：纯地面 4 算法在 `corridor_weave` 为 `0/16`，`amphib_over_cbf` 达成 `2/2`（总计 `5/8`）；但有 2 例 `hard` 档 `flip_over`、峰值 `78.9 A` 贴近红线。**未做纯四旋翼公平对照**。 | [r36_track_a_dyn_avoid_2x2.mp4](../deliverables/r36/videos/r36_track_a_dyn_avoid_2x2.mp4) (`888K`) |
| **R36 Track B** | 恶劣扰动抗横跳 RL<br>`atmo_r36/rl_harsh/` | **已完成恶劣地面/斜坡混合扰动穿越**：根治 12.8 V 断崖死锁与 `SLOPE_ASSIST` 回退 bug；`heldout_harsh_12` strict 达 `11/12`（`nw=1`），`unseen_harsh_12` 达 `9/12`（`12/12` trav），`unseen_stress_12` 仍仅 `1/12` strict。 | [r36_track_b_rl_harsh_2x2.mp4](../deliverables/r36/videos/r36_track_b_rl_harsh_2x2.mp4) (`2.6M`) |
| **R37** | 原装横贴 `30°–41.5°` 上墙稳爬<br>`atmo_r37/`（`oracle=True`） | 聚焦**四轮贴地稳爬**：`30°/35°/40°/41.5°` 达成 `17.1/13.2/12.1/11.7 s`（`nw=0`）。 | [r37_stock_broadside_2x2.mp4](../deliverables/r37/videos/r37_stock_broadside_2x2.mp4) (`2.3M`) |
| **R38** | 纯机载 `oracle=False` + 10 Hz Residual PPO<br>`atmo_r38/` | 审计 **`PASS`（8/0/0）**：`nominal` + `41.5°` 达成 `16.8–19.0 s`（`nw=0`, `errE=5–12 mm`），`mild_40`/`soc085`/`mass105` 全通；`harsh` 9 集仍 `0/9`（飞跃段电压跌落失稳）。详见 [deliverables/r38/README.md](../deliverables/r38/README.md)。 | [r38_onboard_rl_2x2.mp4](../deliverables/r38/videos/r38_onboard_rl_2x2.mp4) (`2.1M`) |

> **关键空白**：目前**尚未系统做过“恶劣环境纯飞行穿越（阵风/强侧风/低电量/顶板限高/窄门缝）”**，也**尚未做过“两栖 ATMO vs 同源基线纯四旋翼”的公平能耗/续航/任务成功率对比矩阵**。这正是 R39 的切入点。

### 1.3 可直接复用的核心模块
- 航电与无真值传感器：[atmo_r35/avionics/](../code/atmo_r35/avionics)（`sensors.py`, `jetson_node.py`, `stm32_node.py`, `link.py`）与 [atmo_r38/sensors.py](../code/atmo_r38/sensors.py)、[atmo_r38/estimator.py](../code/atmo_r38/estimator.py)
- 多地形与动态避障：[atmo_r35/multiscene/builder.py](../code/atmo_r35/multiscene/builder.py)（内含已有 `gust_stress` 风扰接口）、[atmo_r36/dyn_avoid/](../code/atmo_r36/dyn_avoid)（`mj_multiRay` 激光感知 + Kalman + 场景构建）
- RL 运行环境：`/home/zy/.venvs/r36_rl`（CPU `MlpPolicy` + `SubprocVecEnv`；单 `R9 MjModel` 内存约 `2.75 GB`，宿主机可用内存约 `28 GiB`、根分区与 `/dev/shm` 可用约 `20 GiB`，注意控制并行度防 OOM）
- MuJoCo 已知坑：缓存 `MjModel` 修改 `body_mass / body_inertia / body_ipos` 后**必须**调用 `mj_resetData + mj_setConst(m, d)` 重算 `dof_invweight0`。

---

## 2. R39 核心研究范围与公平对照设计建议

### 2.1 对照组（务必公平透明，杜绝稻草人）
至少设立两类纯四旋翼对标 Baseline（建议在理论与仿真报告中同时披露）：
1. **同平台锁翼轮对照（`quad_same_hw`）**：锁定 `alpha=0°`、关闭轮驱、仅用 4 旋翼飞行（同质量、同电池、同推力模型，最严格对照）；
2. **减重纯四旋翼对照（`quad_lightweight`，解析或仿真）**：扣除轮驱机构估算质量（依据真实文献/BOM 扣除，如明确标注假设值）后重算悬停功率与续航，用于诚实回答“带上轮子多出来的死重什么时候值回票价”。

### 2.2 候选优势场景矩阵（由 Helium 总指挥统筹裁剪为高价值可跑子集）
1. **长距混合任务 / 能耗-续航对比（`long_range_energy`）**：平地/缓坡巡航 + 断崖/深沟/高坎短飞跨越 → 统计总能耗（Wh）、续航倍率、任务完成时间、峰值电流与温升/电压跌落。
2. **长时驻留 / 低能耗待机侦察（`perch_and_wait` / `intermittent_mission`）**：起飞穿越 → 落地停桨轮行/待机观测 → 再起飞（突出两栖几乎零悬停功耗优势，可与纯四旋翼反复悬停/起降对比）。
3. **受限低空与狭窄缝隙穿越（`low_ceiling_narrow`）**：低顶板走廊、横梁下穿、狭窄门洞 + 地面颠簸/障碍（纯四旋翼受下洗流地面效应扰动及桨叶净空限制，两栖可贴地轮滚穿过，且允许单双轮抬起或擦碰容错，**不强求四轮全程贴地**）。
4. **恶劣环境与扰动穿越（`adverse_env`）**：
   - **强侧风/阵风走廊**（飞行下风偏/能耗暴增 vs 地面/半卸载轮滚抗风）；
   - **低电量 / 高内阻电压跌落（`SOC` 低）**（纯四旋翼电压砸穿掉高坠机 vs 两栖降落轮行/滚飞续行）；
   - **动态障碍突发侵入**（空中急停能耗与惯性冲击 vs 落地制动/越顶两用）。
5. **诚实边界（纯四旋翼占优场景，必报）**：大面积碎石/泥泞/无法滚动地形、纯高空越障、强连续阶梯爬升（轮组变成死重，能耗与敏捷性劣于轻量化纯四旋翼）。

### 2.3 交付物与验收标准
- 隔离目录：`atmo_r39/` 与 `deliverables/r39/`（包含 `research/`、`physics/`、`videos/`、`audit/`、`README.md`）。
- 量化核心指标：任务成功率、总能耗（Wh）与单位距离能耗（Wh/m）、到达时间、最低电压 / 峰值电流、非致命碰撞/翻车率、以及“死重回本阈值”（任务中地面行驶占比 / 待机时长临界点）。
- 至少产出 1 部 `1280×720` `2×2`（`≤ 5 MiB`，同源 `recording_on_vs_off` 零偏校验 + 抽帧目视核验）**两栖 vs 纯四旋翼同场景同屏对比视频**。
- 独立审计脚本 `deliverables/r39/audit/verify_r39.py` 校验基准零修改、物理红线（1200 Hz / 零外力 / `pos_prop`）、数据一致性与视频零偏。

---

## 3. 子代理与孙代理编排及模型派发硬规范

> **已通过 `list_subagent_models` 实时核实的精确标识（2026-12-28）：**
> - Helium（原 Neon 职责：总指挥 / 统筹 / 算法 / 公平对照与核心物理审计）：`provider="antigravity-acp"`, `model="gemini-helium"`（列表返回 `antigravity-acp/gemini-helium`）
> - Kimi K3.2 Flash（原 Helium 职责：联网调研 / 辅助工程 / 批跑 / 视频 / 文档整理）：`provider="magpie"`, `model="auto/kimi-k3.2-flash"`（列表返回 `magpie/auto/kimi-k3.2-flash`）

### 3.1 强制调用规则（违反将报错 `MODEL_ROUTE_NOT_ALLOWED`）
1. **每次按指定模型派发前**，必须先**带参数**分别调用 `list_subagent_models(provider="antigravity-acp")` 与 `list_subagent_models(provider="magpie")` 获取并核对精确 `provider` 与 `model` ID（无参调用 `list_subagent_models()` 只返回 provider 列表，不含 model ID）。
2. 调用 `subagent` 时，**必须同时显式传入 `provider` 与精确 `model` ID**：
   - Helium：`provider="antigravity-acp", model="gemini-helium"`
   - Kimi K3.2 Flash：`provider="magpie", model="auto/kimi-k3.2-flash"`
3. **禁止**省略 `provider`/`model`，**禁止**使用显示名（如 `"Gemini Helium (High)"` 或 `"Kimi K3.2 Flash"`）。
4. **`subagent_fork` 不支持覆盖 `provider`/`model`**（固定继承父代理模型）；任何需要指定或切换模型的派发**必须使用 `subagent`**。

### 3.2 推荐三级指挥拓扑（1 子代理 Helium 指挥多孙代理 Kimi K3.2 Flash；重算法/审计可按需并入或增派 Helium）

```text
主对话
 └─ 子代理 Helium [总指挥]（provider="antigravity-acp", model="gemini-helium"）
      负责（原 Neon 职责）：需求拆解、实验矩阵与公平对照组口径拍板、核心算法/两栖过渡控制架构、
      物理能量核算与临界回本点推导、独立审计脚本 verify_r39.py 把关与最终结论验收
      ├─ 孙代理 Kimi K3.2 Flash A（provider="magpie", model="auto/kimi-k3.2-flash"）
      │    负责（原 Helium 职责）：权威联网调研（M4/ATMO/HyTAQ/TABV 等两栖 vs 纯四旋翼优势场景、死重占比、能耗与风扰基准数据，核验真实 URL）
      ├─ 孙代理 Kimi K3.2 Flash B（provider="magpie", model="auto/kimi-k3.2-flash"）
      │    负责：外围工程脚本、数据汇总与格式校验、日志/指标抽取、文档初稿
      ├─ 孙代理 Kimi K3.2 Flash C（provider="magpie", model="auto/kimi-k3.2-flash"）
      │    负责：批跑编排（控内存并发）、2×2 同屏对比视频渲染与 recording_on_vs_off 零偏校验、抽帧检查与总览报告撰写
      └─ [可选按需] 孙代理 Helium（provider="antigravity-acp", model="gemini-helium"）
           若公平对照控制器或独立物理审计需要并行拆出，由总指挥增派 Helium 承担（核心算法不建议下放到 flash 模型）
```

---

## 4. 一句话交接提示词（可直接复制到新会话启动）

> 阅读 [HANDOVER_R39_AMPHIB_VS_QUAD.md](HANDOVER_R39_AMPHIB_VS_QUAD.md)，按“1 个总指挥子代理 Helium 指挥多个孙代理（Kimi K3.2 Flash 承担联网调研/外围脚本/批跑/视频/文档，Helium 负责统筹/算法/公平对照/物理审计）”推进 R39：不再强求四轮贴地，聚焦验证两栖 ATMO 相比同源纯四旋翼的优势场景、不利场景与临界回本点；派发前必须先带参调用 `list_subagent_models(provider="antigravity-acp")` 与 `list_subagent_models(provider="magpie")`，再用 `subagent` 显式传入精确 `provider="antigravity-acp", model="gemini-helium"` 或 `provider="magpie", model="auto/kimi-k3.2-flash"`（禁省略、禁显示名、禁 `subagent_fork`）。
