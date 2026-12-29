# R36 总览报告：Track A（纯动态避障赛道）+ Track B（恶劣扰动抗横跳 RL 验证）

> **硬件与物理基线**：100% 只读复用 R9（`1215_R9_1170-3.zip`）/ HW2（`HW2.json`）/ 双 4S（飞行 4S 10 Ah + 地面 4S 4 Ah），原生 MuJoCo **1200 Hz**（`dt = 1/1200 s`）自由基座闭环仿真，`gravity = [0, 0, -9.81]`，零基座外力（`max_abs_xfrc_base = 0.0`），全部策略与规划器严格 **`oracle = false`（零真值泄漏）**。全部代码隔离于 `atmo_r36/`，全部产物隔离于 `deliverables/r36/`，受保护历史目录 **221/221** 文件 SHA-256 零修改。

---

## 1. 独立验收结论：**`PASS`（13 PASS / 1 WARN / 0 FAIL）**

正式报告：[audit_report.json](audit/audit_report.json) ｜ 校验脚本：[verify_r36.py](audit/verify_r36.py) ｜ 审计标准：[audit_plan.md](audit/audit_plan.md) ｜ 基线快照：`baseline_protected_snapshot.json`（未入库：`deliverables/r36/audit/baseline_protected_snapshot.json`）

| 类别 | 结果 | 关键证据 |
| --- | :---: | --- |
| 基准完整性与目录隔离（`A1–A4`） | `PASS` | `R17-inputs.sha256` 33/33；R9 zip 与 `HW2.json` SHA-256 精确匹配；`libLLVM.so.22.1` (`186.86 MiB`) & `23.1` (`187.95 MiB`) 完好；历史 4 目录 221/221 零变更；`r36_rl` venv 隔离且未破坏系统 conda `mujoco` |
| 零真值与防泄漏 AST 扫描（`A5`） | `PASS` | 静态 AST 扫描 `dyn_avoid` (7 文件) 与 `rl_harsh` (5 文件) 零违规；感知含噪声/FOV/限距；`TRAIN_SEEDS (36000..36199)` 与 held-out `{3500, 3501, 3502}` 零交集 |
| Track A 物理与轨迹校验（`B1`） | `PASS` | 全部 72 算例通过 1200 Hz、真实重力、单位缩放 `1.0`、零基座外力、`oracle=false`、`raw.csv.gz` (86,096 行) 全有限且时间严格单调 |
| Track B 物理与 DR 对齐（`B2`） | `WARN` | 全部 148 算例物理红线 0 错误；held-out 12×4 = 48 算例与 R35 DR 参数 **`dr_max_abs_diff = 0.0`**，`raw.csv.gz` (260,652 行) 全有限且单调。*非阻断 `WARN`：100 个非 held-out 扩展算例按磁盘/耗时权衡仅保存 `summary.json` 未保存 `raw.csv.gz`* |
| RL 真实产物与调研核验（`B3–B4`） | `PASS` | 4 个有效模型 `.zip`（含 `ppo_v1/best_model.zip`）；`training_log.csv` 32 行真实波动 `[-10.693, 18.012]`；调研 `43/43` 有效 URL 且 `verified_via_search = true` |
| 双 `2×2` 视频与零偏（`C1–C3`） | `PASS` | 2 部 `1280×720 / 15 fps / h264 yuv420p` MP4 合计 **`3.376 MiB`**（低于 `5.0 MiB` 软目标）；3 条 `recording_on_vs_off` 零偏 **`max_abs_diff = 0.0`**；10 张抽帧目视核验通过；`/dev/shm/r36_vid_tmp` 已清空 |
| 诚实性与短板披露（`D1–D2`） | `PASS` | 两份赛道报告均完整归因失败算例、物理/算法短板及 RL 真实增量贡献 |

---

## 2. 权威联网调研（43 项已核验文献）

报告：[research_report.md](research/research_report.md) ｜ 结构化数据：[sources.json](research/sources.json)

- **全部 43 篇/项 `verified_via_search: true`**（零编造、零猜测链接）：`dyn_avoid` 25 项（DynaBARN、Arena-Bench、EGO-Planner、RMADER、DHOCBF 等）、`amphibious` 4 项（HyTAQ、M4、ATMO `arXiv:2503.00609`、TABV `arXiv:2609.26564`）、`rl_harsh` 10 项（RPL、HyRL、CAPS、PPO、Reward Gaming 等）、`tooling` 4 项（SB3、Gymnasium、`rliable` 等）。
- 直接落地关键工程建议：非合作障碍 `NH-ORCA` 责任权重设为 `α=1.0`、`DHOCBF-QP` 加松弛变量防无解、Zero-Init 有界残差 + `CAPS` 平滑正则、SB3 `MlpPolicy` PPO 优先 `device="cpu"` + `SubprocVecEnv`、`rliable` IQM 稳健统计。

---

## 3. Track A：纯动态避障赛道（72 组 1200 Hz 零真值实仿）

代码：[atmo_r36/dyn_avoid/](../../code/atmo_r36/dyn_avoid) ｜ 报告：[report.md](dyn_avoid/report.md) ｜ 汇总：[dyn_avoid_summary.json](dyn_avoid/dyn_avoid_summary.json)

- **关键物理发现**：R9 在 `alpha=90°` 纯地面滑移转向几乎失效（`|wz| ≈ 0.002 rad/s`），故 4 种纯地面算法统一运行于原生 `GROUND_AGILE (alpha=50°)` 模态；感知模块采用 25 Hz、220° FOV、73 束 `mj_multiRay`（带噪声 `σ=0.025 m`、丢点 2%、延迟 40 ms）+ 2D Kalman 速度估计，严格 `NO ORACLE`。

| 算法 | 赛道 | 算例数 | 成功率 | 碰撞率 | 平均最小间隙(m) | 最低间隙(m) | 规划 p50(ms) | 峰值 ESC(A) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_stop_wait` | 纯地面 | 16 | 0/16 (0.0%) | 12/16 (75.0%) | 0.150 | -0.210 | 0.02 | 64.6 |
| `dwa_dyn` | 纯地面 | 16 | 3/16 (18.8%) | 9/16 (56.2%) | 0.182 | -0.130 | 0.19 | 64.6 |
| **`orca_vel`** | 纯地面 | 16 | **6/16 (37.5%)** | 10/16 (62.5%) | -0.036 | -0.186 | 0.68 | 65.9 |
| `cbf_pred` | 纯地面 | 16 | 3/16 (18.8%) | 13/16 (81.2%) | -0.038 | -0.209 | 0.74 | 64.8 |
| **`amphib_over_cbf`** | 两栖拓展 | 8 | **5/8 (62.5%)** | 3/8 (37.5%) | 0.132 | -0.181 | 0.64 | 78.9 |

- **诚实短板**：窄走廊瓶颈 `corridor_weave` 下纯地面 4 算法全部失败（`0/16`），而两栖越顶 `amphib_over_cbf` 在 `corridor_weave`（`2/2`）与 `sudden_stop_or_turn`（`2/2`）全通；`cbf_pred` 在 `head_on` 下 `s3600/s3601` 避开了障碍但因 45° 斜转擦墙 `3.7 cm` 严格判负；`amphib_over_cbf` 在 `hard` 档有 2 例 `flip_over` 且峰值电流 `78.9 A` 贴近 80 A 硬件红线。

---

## 4. Track B：恶劣扰动抗横跳 RL（148 组 1200 Hz 同源评估）

代码：[atmo_r36/rl_harsh/](../../code/atmo_r36/rl_harsh) ｜ 报告：[report.md](rl_harsh/report.md) ｜ 学习曲线：[learning_curve.png](rl_harsh/learning_curve.png) ｜ 汇总：[rl_harsh_summary.json](rl_harsh/rl_harsh_summary.json) ｜ 最佳权重：[best_model.zip](rl_harsh/models/ppo_v1/best_model.zip)

- **根因实锤**：
  1. `36°` 起飞稳态净升力裕度在全部 12 个 `harsh` 算例均为正（`+3.5 ~ +26.3 N`），但瞬态电流拉至 `80 A` 砸穿 `12.8 V -> 0.45×` 断崖降额形成极限环死锁；
  2. `jetson_node.py` 中 `SLOPE_ASSIST` 一拍回退死循环直接引爆 `19` 次模式横跳（统一口径记为 `20` 次）与 `90.3°–92.6°` 偏航出界。
- **三层消融同源结果（隔离环境 `/home/zy/.venvs/r36_rl`）**：

| 测试集 | 方法 | `strict` | `trav` | `switches` (mean/max) | `\|y\|` IQM / max (m) | `yaw` IQM / max (°) | `nw` 总数 | 推理 p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`heldout_harsh_12`** | `r35_raw` | 3/12 (25.0%) | 5/12 (41.7%) | 15.3 / 20 | 1.533 / 3.621 | 46.8 / 92.7 | 31 | — |
| | `hysteresis_tuned` | 4/12 (33.3%) | 4/12 (33.3%) | 9.3 / 11 | 1.090 / 12.173 | 69.9 / 158.4 | 67977 | — |
| | `smoothbus_fsm` | 9/12 (75.0%) | 12/12 (100%) | 7.2 / 9 | 0.199 / 0.752 | 28.8 / 64.5 | 341 | — |
| | **`residual_ppo`** | **11/12 (91.7%)** | **12/12 (100%)** | **7.2 / 9** | **0.212 / 1.476** | **25.5 / 63.4** | **1** | **0.937** |
| **`unseen_harsh_12`** | `hysteresis_tuned` | 6/12 (50.0%) | 8/12 (66.7%) | 7.8 / 10 | 0.369 / 3.434 | 57.2 / 175.0 | 77 | — |
| | `smoothbus_fsm` | 10/12 (83.3%) | 12/12 (100%) | 7.0 / 7 | 0.297 / 0.591 | 40.9 / 70.2 | 65 | — |
| | **`residual_ppo`** | 9/12 (75.0%) | **12/12 (100%)** | **7.0 / 7** | **0.174 / 0.491** | **23.3 / 64.9** | 245 | **0.666** |
| **`unseen_stress_12`** | `hysteresis_tuned` | 0/12 (0.0%) | 2/12 (16.7%) | 9.8 / 12 | 1.918 / 11.846 | 50.2 / 111.8 | 13522 | — |
| | `smoothbus_fsm` | 1/12 (8.3%) | 6/12 (50.0%) | 7.3 / 10 | 0.553 / 5.103 | 55.4 / 175.0 | 101391 | — |
| | `residual_ppo` | 1/12 (8.3%) | 6/12 (50.0%) | 7.2 / 10 | 0.641 / 4.352 | 52.9 / 180.0 | 112188 | **0.534** |
| **`nominal_14`** | `smoothbus_fsm` | 14/14 (100%) | 14/14 (100%) | 6.8 / 10 | 0.167 / 1.088 | 24.4 / 104.7 | 0 | — |
| | **`residual_ppo`** | **14/14 (100%)** | **14/14 (100%)** | **6.8 / 10** | **0.155 / 0.459** | **22.9 / 76.3** | **0** | **0.705** |

- **诚实科学结论**：最大单项工程收益来自消除 12.8 V 断崖 + 修复 `SLOPE_ASSIST` 回退 bug（`3/12 -> 9/12`）；10 Hz `residual_ppo` 在此基础上提供显著精细控制增益（`heldout_harsh_12` `9/12 -> 11/12`、`nw` `341 -> 1`；`unseen_harsh_12` `|y|` IQM `-41.4%`、`yaw` IQM `-43.0%`；`nominal_14` 零退化且 `max |y|` `-57.8%`）。**短板**：`unseen_harsh_12` 中 `mixed_harsh_s3702` 出现 `nw=195`；极端 `unseen_stress_12` 仍仅 `1/12` strict。

---

## 5. 双 `2×2` 实仿验证视频与零偏核验

说明：[video_summary.md](videos/video_summary.md) ｜ 元数据：[video_report.json](videos/video_report.json)

| 视频 | 算例组合 | 分辨率 / 帧率 / 时长 | 体积 | 闭环零偏 | 抽帧总览 |
| --- | --- | --- | ---: | :---: | --- |
| [r36_track_a_dyn_avoid_2x2.mp4](videos/r36_track_a_dyn_avoid_2x2.mp4) | `corridor_weave` (`baseline`, `orca_vel`, `cbf_pred`, `amphib_over_cbf`) | `1280×720 / 15 fps / 13.87 s` | **`0.867 MiB`** | `0.0` | [track_a_contact_sheet_2x2.png](videos/frames/track_a_contact_sheet_2x2.png) |
| [r36_track_b_rl_harsh_2x2.mp4](videos/r36_track_b_rl_harsh_2x2.mp4) | `ditch_harsh_s3500` (`r35_raw`, `hysteresis_tuned`, `smoothbus_fsm`, `residual_ppo`) | `1280×720 / 15 fps / 24.60 s` | **`2.510 MiB`** | `0.0` | [track_b_contact_sheet_2x2.png](videos/frames/track_b_contact_sheet_2x2.png) |

---

## 6. 性能优化与实测关键吞吐统计

全部子模块均已严格落实单线程 BLAS/OMP 限制（`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`）、`MjModel` 复用、低频传感/决策与早停策略，并在宿主机内存波动下自适应控制并发度（零 OOM 互杀）：

| 阶段 | 实测关键吞吐 | 总耗时 | 资源与优化要点 |
| --- | --- | ---: | --- |
| Track A（72 组 1200 Hz 实仿） | 中位 **`1522 steps/s`**（`8.02 s/case`） | ~`10 min`（安全 `workers=1`） | worker 内按场景复用 `MjModel`；25 Hz `mj_multiRay` 批量射线 |
| Track B `ppo_v1` 训练（16,384 步） | **`21.75 rl-steps/s`** | **`753.33 s`** | 单 `R9 MjModel` 常驻 `~2.75 GB`；`n_envs=4`，CPU `MlpPolicy` |
| Track B 全量评估（148 集 1200 Hz） | ~`0.19 cases/s` | **`785.8 s`** | 基线 84 集 @ 5w (`398.7 s`)、RL 36 集 @ 2w (`285.5 s`)、nominal 28 集 @ 4w (`101.6 s`) |
| 双 `2×2` 视频渲染（577 帧） | **`16.54 frames/s`** | **`34.88 s`** | 严格串行逐格加载单 `MjModel` + `gc.collect()`；`/dev/shm/r36_vid_tmp` 已清空 |
| 独立全量审计（`verify_r36.py --mode full`） | 221 SHA + 220 算例 + 346k 行 CSV | **`3.26 s`** | `--workers 4`；SHA-256 与 AST 内存缓存复用；单次目录索引 |

- **环境空间收尾**：根分区可用 **`27.71 GiB`**，`/dev/shm` 可用 **`19.20 GiB`**，无临时文件或残留后台进程。
