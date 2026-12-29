# 历史项目笔记本快照｜2026-12-19

本页保留旧笔记正文及原相对链接。[字节级备份](forge/evidence/handoff-20261220/program-notebook.before.md)仅用于比对。当前研究入口为[项目笔记本](program-notebook.md)。下面的“新工作”只描述当时阶段，不是 R11/R12 当前状态。

**2026-12-19 · 仅仿真。** [定版复核入口：双机位、日志与重跑](../deliverables/README.md) · [06 新任务与独立 AI 闭环](architecture/06-replay.md) · [05 旧件档案与只读复验](architecture/05-archive.md)。新片不沿用旧轨迹，旧脚本不要原地运行。

## 新工作与验收状态

```mermaid
graph LR
    A[atmo_repro/dynamics] -->|两项独立运行| S[各自 sim 清单与原生步]
    S -->|各自取样| R[visual 双机位渲染]
    R --> F[定版影片与逐帧索引]
    S --> C[来源及解码检查]
    F --> C
    B[atmo_ai 传感与任务估计] --> G[安全门与控制]
    G --> P[独立动力学]
    P -->|下一拍观测| B
    P --> T[事后评分]
```

- [06 复现链](architecture/06-replay.md)：分环境运行物理任务，固定同次日志后渲染、校验；失配停止引用。
- **定版不等于验收通过。** 独审总判 FAIL，用户终签未核实；契约和阈值不变。
- 原机飞行 22 秒（每路 660 帧）：[全机](../deliverables/atmo/flight/media/release/main.mp4) · [轮桨细节](../deliverables/atmo/flight/media/release/detail.mp4)；四臂研究改型坡道 17 秒（每路 510 帧）：[全机](../deliverables/atmo/slope-v5/media/release/main.mp4) · [细节](../deliverables/atmo/slope-v5/media/release/detail.mp4)。
- [定版核实](forge/evidence/C2-verify/pair.md)：两任务各自双机位同跑，1200 Hz 供片，2400 Hz 仅复测。时序已核，不能替代完整人工审片或物理验收。
- 飞行预倾、首触后一秒内四轮合载为零分别累计 524、312 步（436.7、260 ms），不是连续时长。[轮缘 v3](forge/44-reports/AD-rim-final.md)预倾零载 495/1440、963/2880 步，严格双频失败，停止该反馈试验，不替换原机。
- 最后一组 [flight-v4 C01 接触试验](forge/evidence/C2-verify/contact.md)在 1200、2400 Hz 下均未通过严格正载要求。[产品复算 JSON](forge/evidence/product/flight-contact-C01-independent.json)显示，按上述频率顺序，全轮失载（四轮合载 ≤ 0 N）在预倾阶段累计 63/1440、118/2880 步，首触后 1 秒累计 15/1200、24/2400 步。[执行报告](forge/44-reports/AD-contact-final.md)另记启桨至离地累计 5、17 步；触地至结束累计 16、26 步，已包含首秒。此后未再调参。C01 失败，不供片；飞行保留首版录像，物理验收未签。坡道 slope-v5 及定版媒体不变。
- **F5 仅候审，未签收，不替换原 flight 或 slope-v5。** [合片](forge/evidence/product/f5-final-view-AmG1uXkm/ATMO-F5-release.mp4) · [主片](../deliverables/atmo/flight-v5/media/release/main.mp4) · [同步近景](../deliverables/atmo/flight-v5/media/release/detail.mp4)（各 22 秒、660 帧）。主片远侧左后桨有自遮挡，由同步近景补足。仅配本版日志（[动力学](../deliverables/atmo/flight-v5/sim/dynamics.csv)、[状态](../deliverables/atmo/flight-v5/sim/state.csv)、[帧步对照](../deliverables/atmo/flight-v5/media/release/sync.csv)），不混用旧数据或旧 153 MB 审阅包。1200 Hz 日志记录离地约 2.991 s、首次触地 18.855 s。两侧联动的派生接触模型并非原 XML，四个轮地接触对未经实胎标定。初始未预压、零载；此后离地前及触地后四轮法向总载连续为正，不等于各轮恒正，横擦积分较原版上升。[测量报告](forge/44-reports/F5-measure.md) · [画面报告](forge/44-reports/F5-visual.md) · [pair.sha256](forge/evidence/product/f5-final-view-AmG1uXkm/pair.sha256)。
- 坡道 slope-v5 在 1200/2400 Hz 的 `2 ≤ x < 5 m` 区间分别 6512、13023 步双前轮均正载；全程至少一前轮非正载分别 1/20400、2/40800 步，不能宣称全程双正载。[坡道 v3 仅历史候审](forge/evidence/C2-verify/hold.md)，含坡顶区间至少一前轮非正载 51/5291 步。
- [+Y 原型](../deliverables/ai/README.md)：旧 B-R 异步许可过期，迟报错放 6/32；I2 同测 0/32，仅限定原型通过。健康集未显示 PPO 优势。B-X2 与 R2 已复算，非再训练。±X 空中救回 88/360，矩阵失败 452/732；+Y 空中续飞 0，不能混轴。
- V 方向任务独审失败（放行 2/8）；迟报门控 20/20 不代表方向成功率。板端未验，AI 不控制影片。
- [Portable-B 原型包](forge/evidence/portable-B/Portable-B.tar.gz)（59,957 字节）解包后可复跑，需预装 Python、NumPy、OpenCV 及配套系统库。约 153 MiB 的审阅包无代码。原型仅做桌面仿真，非实机验证；+Y 含 PPO，±X 无 PPO，包内不含 SmolVLM。[复跑说明](forge/44-reports/Portable-B.md) · [跨环境独立复验](forge/evidence/product/portable-product-tFwBItU5/independent-review.md)：±X 的 732 条结局一致，部分数值有微小浮点差异。
- [补充核实](forge/evidence/C2-verify/withdraw.md) · [独审](forge/50-acceptance.md) · [产品初签](forge/evidence/product/initial-acceptance.md)：画面绑定不能替代接触验收。旧片三帧异常及归因边界见专题 06。

## R6 进展与验收状态（1215 `free-v1`、D6 v1/v2、L6、H6、E6 与日志门禁）

- **总状态（离线研究仿真 · 未终签）**：[Q6 阶段三独审](forge/50-acceptance-r6.md)（当前 12:46 增补版 `4c841ef9...` 已并入 `d6v2`/`l6`/`media_v2`/`c6p_freev1`；12:08 版 `f31d2a1f...` 时尚未并入后两项）总判 **`PARTIAL_STAGE3_NOT_FINAL`**，不签全局 PASS/CONDITIONAL；D6-v1 与 D6-v2 双视角 1080p30 及并排成片均待用户肉眼终签。入口：[07 R6 专题](architecture/07-r6.md) · [R6 交付入口](../deliverables/r6/README.md) · [R6 契约](forge/00-contract-r6.md) · [分工矩阵](forge/43-team.md) · [R6 接口](forge/45-handoffs/R6-interface.md) · [收口核实](forge/evidence/N6-verify-closeout.md)。
- **1215 组内原件与 C6P `free-v1` 地面验证（三项必分清）**：
  - ① 第一层 C6 静态（[cad/manifest.json](../deliverables/r6/cad/manifest.json) · [C6 接口](forge/45-handoffs/C6-interface.md)）：原用户微信临时源路径虽已失效，但本地提取归档与几何缓存完整可验——`c6.1`（`e17ca053...`）**75/75 OK**、原 ZIP 规范哈希 `2655cf08...` 四处一致、三档许可门仍严格全 `false`（**绝不将微信临时路径失效误作原装配被改**）。② 初版 11:25 固定台架 `C6P.zip`（`471c0f53...` / `a0d7e6b3...`）原字节已被覆盖未保全且旧清单永久黑名单拒收，不再以根路径 `deliverables/r6/cad/provisional/C6P.zip` 提供下载，正式入口固定指向 43/43 完整的 `free-v1/`。③ 独立自由基座 `free-v1` 严格仅限地面离线仿真（`local_free_base_simulation_only`，`calibrated/motion_release/physical_release/flight_allowed/transition_allowed/hardware_allowed` 全 `false`，绝非空中飞行或实机认证）。
  - 封存与实测：[free-v1/parameters.md](../deliverables/r6/cad/provisional/free-v1/parameters.md) · [free-v1/manifest.json](../deliverables/r6/cad/provisional/free-v1/manifest.json)（`26ec8094...`）· [free-v1/C6P.zip](../deliverables/r6/cad/provisional/free-v1/C6P.zip)（`7b2f1393...`，43/43 散列+包内一致）· [motion/c6p/gate_status.json](../deliverables/r6/motion/c6p/gate_status.json)（`f0e3c212...`）· [free_v1_verification.json](../deliverables/r6/motion/c6p/free_v1_verification.json)（`8c85292e...`）· [ground_rollout/manifest.json](../deliverables/r6/motion/c6p/ground_rollout/manifest.json)（`27d3cb52...`）· [sim_warnings.log](../deliverables/r6/motion/c6p/ground_rollout/sim_warnings.log) · [SHA256SUMS](../deliverables/r6/motion/c6p/SHA256SUMS)（7/7 OK）· [D6-c6p-report.md](forge/44-reports/D6-c6p-report.md) · [C6P-seal.md](forge/44-reports/C6P-seal.md) · [C6P-freeaudit.md](forge/44-reports/C6P-freeaudit.md) · [Q6 c6p_freev1_audit.md](forge/evidence/Q6-stage3/c6p_freev1/c6p_freev1_audit.md)（**`PASS_GROUND_OFFLINE_SIM_ONLY_WITH_MINOR_HYGIENE_NOTES`**，11/11 全通 + 9000 步冷重积分最大差 `4.998e-11`）。16 通道参数：站序 `(14,136,245,354)→(FL,FR,RR,RL)` 强制按名映射（与 D6 后两站对调）；`tilt 0.6/1.2`、`swing 0.8/1.5`、`wheel 8.0/0.6`、`prop 450.0/0.12`、`drive_*` 从动 `-208/24`；9000 步地面直行 `dx=1.132086 m`、落地后 8980/8980 步（100%）四轮正支撑、末端总法向力 `57.349264 N` vs `57.349260 N`、0 告警/0 外力/0 意外接触、32/32 探针全通。
- **D6 等效研究机（v1 与 v2 各自独立绑定、严禁混用；均属传统经典动力学基线 `is_rl_policy=false`，绝非 1215 或 RL）**：
  - **D6-v1**（`deliverables/r6/motion/sim/` `9d40face...`，一字节未改）：独立绑定 `deliverables/r6/media/`（`dc56d326...`）与产品合片 `D6-pair-hrG6aQWI/R6-rolling-takeoff-equivalent.mp4`（非媒体取证见 [motion.json](forge/evidence/product/r6/paired-YQnlClsm/motion.json) · [review.jpg](forge/evidence/product/r6/D6-visual-GfQNK0f7/review.jpg) · [pair.sha256](forge/evidence/product/r6/D6-pair-hrG6aQWI/pair.sha256)，视频直链见 [07 R6 专题](architecture/07-r6.md) 与 [R6 交付入口](../deliverables/r6/README.md)）。
  - **D6-v2**（[sim_v2/manifest.json](../deliverables/r6/motion/sim_v2/manifest.json) `7fe779e4...` + 2400 Hz CSV + [D6-motion-v2.md](forge/44-reports/D6-motion-v2.md) + [Q6 d6v2_audit.md](forge/evidence/Q6-stage3/d6v2/d6v2_audit.md) `d62dacaa...` **`PASS_PHYSICS_BASELINE_NON_1215_NON_RL`**，`D6-DEFECT-01~03` 全关闭）：`0.30 m→首触` 降至 `0.5367 s / 0.5333 s`（反快 F5 32.7%/33.1%）、首触 250 ms 合载峰 `67.310 N / 85.493 N`（0 总零载）；独立绑定 `deliverables/r6/media_v2/`（21/21 OK，`52984d7e...`）与产品合片 `D6v2-final-TLHbvtRw/R6-D6v2-equivalent-classical.mp4`（`3840×1080 / 30 fps / 540 帧 / 18.0 s`，`b74bc436...`；非媒体取证见 [R6-media-v2-release.md](forge/44-reports/R6-media-v2-release.md) · [Q6 media_v2_audit.md](forge/evidence/Q6-stage3/media_v2/media_v2_audit.md) PASS 附 1 项轻微暂存路径瑕疵、不代替肉眼终签 · [review.jpg](forge/evidence/product/r6/D6v2-final-TLHbvtRw/review.jpg) · [inputs.sha256](forge/evidence/product/r6/D6v2-final-TLHbvtRw/inputs.sha256) 9/9 · [review.sha256](forge/evidence/product/r6/D6v2-final-TLHbvtRw/review.sha256) 2/2 · [measurement-1200.json](forge/evidence/product/r6/D6v2-final-TLHbvtRw/measurement-1200.json) · [measurement-2400.json](forge/evidence/product/r6/D6v2-final-TLHbvtRw/measurement-2400.json)，视频直链见 [07 R6 专题](architecture/07-r6.md) 与 [R6 交付入口](../deliverables/r6/README.md)）。
- **E6 消融（旧 `+Y` 轴 17 维线性 PPO，裁决 `NO-GO`）**：7,200 局（100 独立场景，双轴交叉 Bootstrap），[E6 交接](forge/45-handoffs/E6-results.md) · [verification.json](../deliverables/r6/ablation/verification.json)。`G4_ppo vs G5_perm` 在 `C0/S1/S3` 因 `ARM_TAU=0.085 s` 低通致 `arm_rms` 高 `17.5%–19.8%` 而更耗能；`S2` 存省能与残差峰 `3.73×`/偏航峰 `4.63×` 权衡；严禁外推至 X 轴构型、MuJoCo 或实机。
- **L6 / H6 / T6（严禁报过）**：L6 2.6 s 短窗 [trained/manifest.json](../deliverables/r6/learning/trained/manifest.json)（`a9b99297...`）仍为 [Q6 l6_audit.md](forge/evidence/Q6-stage3/l6/l6_audit.md) **`FAIL_LEARNING_EFFICACY`**（`0/60`，3 项 P0）；`learning/extended/` 已落盘 [frozen_test_split.json](../deliverables/r6/learning/extended/frozen_test_split.json)（60 场景）与 [step1_short_window_20s_eval.json](../deliverables/r6/learning/extended/step1_short_window_20s_eval.json)（`6456435c...`，20 s 诊断旧 3-seed 短窗策略 `mission_complete=0/180`、71 撞/62 超时/47 拒飞，`traditional_baseline` `0/60` / 41 撞），**20 s 延长线新训练尚未封存与审计**。H6 `fault/phase1_baseline/` 已落盘 5 文件（[manifest.json](../deliverables/r6/fault/phase1_baseline/manifest.json) `eadc8b94...` · [summary.json](../deliverables/r6/fault/phase1_baseline/summary.json) `cc00b0a7...` · [trials.csv](../deliverables/r6/fault/phase1_baseline/trials.csv) · [smoke_weights.npz](../deliverables/r6/fault/phase1_baseline/smoke_weights.npz) · [smoke_weights_int8.npz](../deliverables/r6/fault/phase1_baseline/smoke_weights_int8.npz)，无 `SHA256SUMS`/无 Q6 审计），仅为 **`smoke_only_not_trained_e6_gated`**（独立等效四臂镜像 X 改型，非 1215、未建模实体断叶；696 局基准 `nonlearning_history` 配对 `delta_safe_outcome_count=-1`，未证出获救净增益）。T6 无封存产物。
- **`MUJOCO_LOG.TXT` 收口恢复与 `check.sh` 实测**：见 [restore-audit-closeout.json](forge/evidence/N6-log-restore/restore-audit-closeout.json) 与 [check-after-closeout.log](forge/evidence/N6-log-restore/check-after-closeout.log)——前 5 门全通（482 B / `3e6e5a12...`，原前 114 B `43b57aa5...` 与追加 368 B `1b67ead3...` 快照完整），但检测瞬间存在 2 个仓库根 cwd 活跃 `libmujoco` 进程（`extended_train`，PID `1160317, 1162270`）触发 Gate 6 拒绝截断（`restore_executed: false`），原版 `check.sh` 实测 **`RAW_EXIT_CODE=1`**（仅 `MUJOCO_LOG.TXT: 失败`）。

## 旧项目地图与架构摘要

```mermaid
graph TD
    Archive[旧仿真工程] --> ODE[sim 离线闭环]
    Archive --> MJ[mujoco_sim]
    MJ --> Two[两臂]
    MJ --> Split[四臂 split]
    MJ --> Show[展示回放]
    Archive --> GZ[gazebo_sim 模型与插件]
    Archive --> PX[px4_sitl 软件在环]
    PX --> GZ
```

- `sim/`：ODE 着陆与地效对比，不与 MuJoCo 数值直接对拍。
- `mujoco_sim/`：两臂与四臂分开建模；旧四臂以独立前后臂协调坡面载荷，完整飞行用几何控制。展示模型只用于渲染。
- `gazebo_sim/` 与 `px4_sitl/`：区分 iris、10021 固定臂 m4、两臂 morph 和四臂 split。ROS2 控制器求解记录不等于飞行闭环。
- `ATMO/`、`work/`、`ref/`：参数、论文摘录及参考资料，保留原件。

## 旧数据流摘要

```mermaid
graph LR
    Params[论文参数] --> ODE[ODE 闭环]
    Build[四臂生成器] --> XML[物理 XML]
    XML --> Task[飞行或坡面任务]
    Task --> Ctrl[控制器]
    Ctrl --> Plant[物理步进]
    Plant -->|状态与接触| Task
    Task --> Logs[两份 NPZ]
    Logs --> Render[展示回放与 HUD]
    Visual[展示 XML] --> Render
    Render --> Film[两章合辑]
```

## 旧配置加载链与运行流

1. [论文参数](../ATMO/atmo_ws/src/atmo/atmo/mpc/parameters.py)供 ODE 模型使用。旧 ODE 批处理从 PATH 找 python3，分别启闭 GE 后绘图。
2. MuJoCo 生成器把几何写入 XML，任务从 XML 取质量和惯量。四臂默认 25°，多坡由 `--slopes` 指定。旧批处理固定 `$HOME/项目/机器人/atmo_simv/bin/python`，绘图的 `MPLCONFIGDIR` 优先沿用非空环境值，否则用 `/tmp/mpl`。
3. 完整飞行与坡面任务分开，前者行驶、制动、起飞、返航、着陆再行驶，后者接坡、变形、调整、爬坡、保持。各自写轨迹后，录像器另读两份轨迹拼片。批处理不含完整飞行和录片。
4. 两套批处理会写旧树，管道可能掩盖错误；录像器完整分支还会覆盖固定路径。查档仅执行专题 05 的只读检查，失败即停，保留差异。

## 风险、决策与资料索引

按路径、摘要、模型版本、运行 ID 区分记录，不按日期或同名文件自动覆盖结论。旧 split 从 5.728 kg 静改至 5.488 kg（不含 IMU），静态通过不恢复旧动态指标。10-28 morph 同段有成功与发散两说，现有影片不能裁决；10-29 四臂重录另计。

- [01 split 模型与控制](architecture/01-split-model-and-control.md)：几何和旧坡面控制，不沿用旧位移数据。
- [02 完整飞行](architecture/02-full-flight-demo.md)：旧任务与视觉拼片，区分任务时间和影片时长。
- [03 PX4 与 Gazebo](architecture/03-px4-gazebo-baseline.md)：iris 通信与固定臂 m4 基线，不外推变形能力。
- [04 模型一致性](architecture/04-model-consistency.md)：静态比较及改模分界，不是动态重跑。
- [05 旧件档案](architecture/05-archive.md)：分期矛盾、旧入口、失效范围、硬链接和只读校验。

[旧笔记全文](forge/evidence/C-verify/notebook.before.md) · [核实包](forge/evidence/C-verify/2026-12-19-archive.md) · [指纹索引](forge/evidence/C-verify/index.tsv) · [旧说明](../README.md) · [历史交接](../HANDOVER.md) · [后续交接](../HANDOVER_NEXT.md) · [论文](../两模态无人机.pdf) · [摘录](../work/paper.txt)
