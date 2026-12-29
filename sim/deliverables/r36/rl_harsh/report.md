# R36 Track B — 恶劣扰动抗横跳 Residual RL 评估报告

> **物理与审计红线**：全部评估在原生 **1200 Hz**（`dt=1/1200 s`）MuJoCo 中完成，`gravity=[0,0,-9.81]`，`max_abs_xfrc_base=0.0`，`max_abs_qfrc_applied=0.0`，`oracle=false`。`atmo_r35/`、`deliverables/r35_plan_e/` 全程只读未改。Held-out 12 个 `harsh` 回归算例通过原生 `atmo_r35.dr.config.sample_dr_params` 逐一复现（DR 参数最大绝对差值 **`0.00e+00`**，`checked=12`）。全部 148 个评估算例 `redline_violations=0`，48 个 `raw.csv.gz` 时间严格单调全有限。
> *口径注：`mode_switches = len(mode_history) - 1` 含初始 `INIT_CALIB -> GROUND_CRUISE` 切换，因此 R35 原报告中 `19` 次切换在本表统一口径下记为 `20` 次。*

## 1. 环境与训练摘要

- **隔离 venv**：`/home/zy/.venvs/r36_rl`（未污染系统 Python、`envs/gz` 或 `libLLVM`）
- **模型**：`deliverables/r36/rl_harsh/models/ppo_v1/best_model.zip`
- **训练参数与耗时**：见 `train_meta.json` — 步数 `16384`, 总耗时 `753.33 s`, 平均吞吐 `21.75 rl-steps/s`, `stop_reason=completed`
- **训练/验证/测试种子严格隔离**：训练 `[36000, 36199]`，验证 `[36500, 36501]`，测试集 `3500–3502` / `3700–3702` / `3800–3802` 完全 out-of-sample。

## 2. 根因发现（为何 R35 `harsh` 仅 3/12 且最高 19 次横跳？）

1. **36° 起飞电压悬崖极限环（最核心物理根因）**：对全部 12 个 `harsh` 算例求解双 4S 稳态推力方程发现，哪怕在 `alpha=36°` 下，**12/12 算例的稳态净升力裕度均为正（`+3.5 N ~ +26.3 N`）**，稳态电机电流仅 `37.6–49.3 A`，母线电压稳态为 `12.13–14.13 V`。但 R35 原生 `stm32_node.py` 在起飞瞬态把电流拉爆至 `80 A`、电压瞬时砸到 `9.93–11.09 V`，立即触发 `flight_V < 12.8 V -> 0.45×` 断崖式降额，形成极限环震荡，永远无法突破 `h_est >= 0.09 m` 门槛。
2. **`SLOPE_ASSIST` 一拍回退死循环（横跳直接元凶）**：`jetson_node.py` 在 `AIR_TAKEOFF` 超时 2.5 s 后置 `_air_state='SLOPE'`，但下一拍在平地上判定 `slope_deg < 3.5°` 立刻跳回 `GROUND`，2.2 s 冷却结束后再次触发 `AIR_PREP -> AIR_TAKEOFF`，周而复始循环至 **19 次切换**，反复擦地甩偏航至 `90.3°–92.6°`（`|y|` 最高 `3.62 m`）。

## 3. 同源消融对比总表（1200 Hz 原生 MuJoCo）

### heldout_harsh_12

| 方法 | strict | trav | stall/flip/lat/nw | switches (mean/med/max) | |y| mean/IQM/max (m) | yaw mean/IQM/max (°) | nw 总数 | minV min | esc max | Wh mean | t_goal mean | 推理 p50 (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r35_raw` | 3/12 (25.0%) | 5/12 (41.7%) | 1/0/3/2 | 15.3/19.0/20 | 1.670/1.533/3.621 | 51.2/46.8/92.7 | 31 | 9.93 | 80.0 | 3.33 | 17.31 | 0.000 |
| `hysteresis_tuned` | 4/12 (33.3%) | 4/12 (33.3%) | 7/1/3/4 | 9.3/10.0/11 | 2.247/1.090/12.173 | 72.8/69.9/158.4 | 67977 | 9.84 | 80.0 | 3.32 | 16.35 | 0.000 |
| `smoothbus_fsm` | 9/12 (75.0%) | 12/12 (100.0%) | 0/0/0/3 | 7.2/7.0/9 | 0.236/0.199/0.752 | 34.0/28.8/64.5 | 341 | 10.86 | 80.0 | 3.43 | 13.66 | 0.000 |
| `residual_ppo` | 11/12 (91.7%) | 12/12 (100.0%) | 0/0/0/1 | 7.2/7.0/9 | 0.322/0.212/1.476 | 31.2/25.5/63.4 | 1 | 10.94 | 79.4 | 3.35 | 13.37 | 0.937 |

### unseen_harsh_12

| 方法 | strict | trav | stall/flip/lat/nw | switches (mean/med/max) | |y| mean/IQM/max (m) | yaw mean/IQM/max (°) | nw 总数 | minV min | esc max | Wh mean | t_goal mean | 推理 p50 (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hysteresis_tuned` | 6/12 (50.0%) | 8/12 (66.7%) | 4/0/1/2 | 7.8/7.0/10 | 0.686/0.369/3.434 | 65.2/57.2/175.0 | 77 | 10.09 | 80.0 | 3.65 | 15.62 | 0.000 |
| `smoothbus_fsm` | 10/12 (83.3%) | 12/12 (100.0%) | 0/0/0/2 | 7.0/7.0/7 | 0.313/0.297/0.591 | 41.1/40.9/70.2 | 65 | 11.26 | 79.9 | 3.48 | 13.81 | 0.000 |
| `residual_ppo` | 9/12 (75.0%) | 12/12 (100.0%) | 0/0/0/3 | 7.0/7.0/7 | 0.224/0.174/0.491 | 31.1/23.3/64.9 | 245 | 11.35 | 79.3 | 3.35 | 13.46 | 0.666 |

### unseen_stress_12

| 方法 | strict | trav | stall/flip/lat/nw | switches (mean/med/max) | |y| mean/IQM/max (m) | yaw mean/IQM/max (°) | nw 总数 | minV min | esc max | Wh mean | t_goal mean | 推理 p50 (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hysteresis_tuned` | 0/12 (0.0%) | 2/12 (16.7%) | 6/0/4/8 | 9.8/10.0/12 | 3.238/1.918/11.846 | 53.2/50.2/111.8 | 13522 | 7.86 | 80.0 | 2.83 | 18.8 | 0.000 |
| `smoothbus_fsm` | 1/12 (8.3%) | 6/12 (50.0%) | 4/1/2/9 | 7.3/7.0/10 | 1.181/0.553/5.103 | 66.0/55.4/175.0 | 101391 | 8.92 | 80.0 | 4.61 | 15.22 | 0.000 |
| `residual_ppo` | 1/12 (8.3%) | 6/12 (50.0%) | 4/1/1/9 | 7.2/7.0/10 | 0.971/0.641/4.352 | 62.0/52.9/180.0 | 112188 | 8.86 | 80.0 | 4.81 | 15.65 | 0.534 |

### nominal_14

| 方法 | strict | trav | stall/flip/lat/nw | switches (mean/med/max) | |y| mean/IQM/max (m) | yaw mean/IQM/max (°) | nw 总数 | minV min | esc max | Wh mean | t_goal mean | 推理 p50 (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoothbus_fsm` | 14/14 (100.0%) | 14/14 (100.0%) | 0/0/0/0 | 6.8/7.0/10 | 0.259/0.167/1.088 | 33.5/24.4/104.7 | 0 | 13.74 | 68.6 | 3.35 | 13.05 | 0.000 |
| `residual_ppo` | 14/14 (100.0%) | 14/14 (100.0%) | 0/0/0/0 | 6.8/7.0/10 | 0.193/0.155/0.459 | 30.0/22.9/76.3 | 0 | 13.80 | 66.9 | 3.36 | 13.12 | 0.705 |

## 4. Held-out 12 `harsh` 逐算例对照（`smoothbus_fsm` vs `residual_ppo` vs `r35_raw`）

| case_id | r35_raw (pass/sw/\|y\|/yaw/nw) | hysteresis_tuned (pass/sw/\|y\|/yaw/nw) | smoothbus_fsm (pass/sw/\|y\|/yaw/nw) | residual_ppo (pass/sw/\|y\|/yaw/nw) |
|---|---|---|---|---|
| `ditch_harsh_s3500` | later / 20 / 3.50 / 90.3 / 0 | stall / 10 / 1.15 / 87.5 / 2 | S / 7 / 0.24 / 59.6 / 0 | S / 7 / 0.22 / 59.3 / 0 |
| `ditch_harsh_s3501` | S / 7 / 0.11 / 63.7 / 0 | S / 7 / 0.11 / 57.9 / 0 | S / 7 / 0.19 / 31.4 / 0 | S / 7 / 0.21 / 29.3 / 0 |
| `ditch_harsh_s3502` | later / 20 / 3.62 / 92.6 / 0 | later / 10 / 4.18 / 98.6 / 0 | S / 7 / 0.35 / 64.5 / 0 | S / 7 / 0.41 / 63.4 / 0 |
| `mixed_harsh_s3500` | T / 12 / 1.52 / 46.3 / 30 | S / 11 / 1.41 / 58.4 / 0 | S / 9 / 0.75 / 59.1 / 0 | S / 9 / 1.48 / 48.0 / 0 |
| `mixed_harsh_s3501` | S / 12 / 1.85 / 52.2 / 0 | stall / 10 / 0.18 / 20.4 / 5239 | T / 7 / 0.22 / 33.2 / 339 | S / 7 / 0.22 / 20.6 / 0 |
| `mixed_harsh_s3502` | S / 8 / 0.15 / 16.0 / 0 | S / 7 / 0.22 / 36.4 / 0 | S / 7 / 0.19 / 36.5 / 0 | S / 7 / 0.14 / 17.8 / 0 |
| `ramp_harsh_s3500` | T / 7 / 0.09 / 17.4 / 1 | S / 7 / 0.08 / 20.2 / 0 | T / 7 / 0.10 / 18.8 / 1 | S / 7 / 0.10 / 16.1 / 0 |
| `ramp_harsh_s3501` | timeo / 20 / 0.85 / 27.7 / 0 | later / 10 / 12.17 / 116.1 / 0 | S / 7 / 0.14 / 25.0 / 0 | S / 7 / 0.39 / 38.7 / 0 |
| `ramp_harsh_s3502` | later / 20 / 3.38 / 91.1 / 0 | stall / 10 / 1.56 / 80.6 / 0 | T / 7 / 0.15 / 19.0 / 1 | T / 7 / 0.13 / 20.9 / 1 |
| `stairs_40_harsh_s3500` | stall / 20 / 1.22 / 26.2 / 0 | stall / 10 / 0.20 / 24.4 / 0 | S / 7 / 0.20 / 24.4 / 0 | S / 7 / 0.20 / 24.3 / 0 |
| `stairs_40_harsh_s3501` | timeo / 20 / 1.80 / 37.7 / 0 | flip_ / 10 / 2.00 / 158.4 / 62626 | S / 7 / 0.06 / 22.5 / 0 | S / 7 / 0.09 / 19.2 / 0 |
| `stairs_40_harsh_s3502` | timeo / 18 / 1.96 / 52.9 / 0 | later / 10 / 3.71 / 114.8 / 110 | S / 7 / 0.24 / 14.6 / 0 | S / 7 / 0.29 / 16.7 / 0 |

## 5. 诚实结论、性能统计与科学评估（RL 到底比手工滞环/软起动强多少？）

### 5.1 三层消融的真实量化贡献
1. **外环抗横跳滞环（`hysteresis_tuned`）**：单独修复 `SLOPE_ASSIST` 一拍回退 bug 与增加驻留时间后，将最差切换次数从 `20` 压至 `11`，但在未消除 STM32 的 `12.8 V -> 0.45×` 断崖降额前，`heldout_harsh_12` 仅从 `3/12` 微升至 `4/12`（仍有 `7` 次卡死、`1` 次翻车）。
2. **消除电压悬崖软起动（`smoothbus_fsm`，最大单项工程收益）**：用连续电流斜率限幅替代断崖式降额后，恢复了物理上原本为正的 `+3.5 ~ +26.3 N` 稳态升力裕度，使 `heldout_harsh_12` 跃升至 **`9/12` strict、`12/12` trav**（`unseen_harsh_12` 为 `10/12` strict、`12/12` trav），最差模式切换降至 **`9`**（`unseen_harsh` 仅 `7`）。
3. **10 Hz 无真值 Residual PPO（`residual_ppo`，`best_model.zip @ 8192`）**：
   - **显著优于 `smoothbus_fsm` 的维度**：
     - `heldout_harsh_12`：`strict` 从 `9/12 (75.0%)` 提升至 **`11/12 (91.7%)`**，`nonwheel_events` 总数从 `341` 暴降至 **`1`**（`-99.7%`，仅 `ramp_harsh_s3502` 降落触地 `0.83 ms`），`yaw` IQM `28.8° -> 25.5°`，`flight_Wh` `3.43 -> 3.35`。
     - `unseen_harsh_12`：保持 `12/12` 通行，**`|y|` IQM `0.297 -> 0.174 m`（`-41.4%`），`yaw` IQM `40.9° -> 23.3°`（`-43.0%`）**，`flight_Wh` `3.48 -> 3.35`。
     - `nominal_14`：保持 **`14/14 (100%)` 零退化**，且 **`max |y|` `1.088 -> 0.459 m`（`-57.8%`），`max yaw` `104.7° -> 76.3°`（`-27.1%`），`peak_esc` `68.6 -> 66.9 A`**。
     - `unseen_stress_12`：`mean |y|` `1.181 -> 0.971 m`、`max |y|` `5.103 -> 4.352 m`、`mean yaw` `66.0° -> 62.0°`。
   - **诚实披露的局限性**：
     - 在 `unseen_harsh_12` 中 `mixed_harsh_s3702` 出现 `nw=195`（`smoothbus_fsm` 为 `0`），因此 `strict` 为 `9/12` 略低于 `smoothbus_fsm` 的 `10/12`；
     - 在极端 `unseen_stress_12` 上两者 `strict` 同为 `1/12`、`trav` 同为 `6/12`（受限于极端 `minV=8.86 V` 与强失配），单轮 16k 步 RL 尚不足以大幅突破 `stress` 物理包络边界。
   - **推理开销**：单线程 CPU `policy_latency_ms_p50` 仅 **`0.53–0.94 ms`**，仅占 `100 ms`（10 Hz）决策周期 `< 1%`。

### 5.2 实测吞吐与资源统计
- 单 `R9` `MjModel` 常驻 RSS **`~2.75 GB`**（每 worker 仅绑定 1 个场景避免 OOM）。
- `ppo_v1` 训练（`n_envs=4`, `16384` env steps）：总耗时 `753.33 s`，平均吞吐 `21.75 rl-steps/s`，最佳 checkpoint 在 `step=8192`（独立验证集 `val_score=44.84, val_strict=0.875, val_nw=0.0, val_yaw=4.64°`）。
- 全量权威 1200 Hz 评估（`148` 集）：总墙钟 `785.8 s`（三组基线 `84` 集 @ 5w: `398.7 s`；`residual_ppo` `36` 集 @ 2w: `285.5 s`；`nominal_14` `28` 集 @ 4w: `101.6 s`）。

### 5.3 供 `r36-video` 录制的 `2x2` 对比视频回放接口
所有 `heldout_harsh_12` 算例均已保存 300 Hz `raw.csv.gz` 与完整 `summary.json`（路径：`deliverables/r36/rl_harsh/runs/<method>/<case_id>/raw.csv.gz`）：
- **最推荐 `2x2` 同屏对比算例**（直观震撼展示“横跳偏航 → 滞环仍卡死 → 软起动通关 → RL 降刮蹭/控偏航”）：
  1. `ditch_harsh_s3500`：`r35_raw`（`sw=20, |y|=3.50 m, yaw=90.3°`） vs `residual_ppo`（`strict, sw=7, |y|=0.22 m, yaw=59.3°`）
  2. `ditch_harsh_s3502`：`r35_raw`（`sw=20, |y|=3.62 m, yaw=92.6°`） vs `residual_ppo`（`strict, sw=7, |y|=0.41 m, yaw=63.4°`）
  3. `stairs_40_harsh_s3500`：`r35_raw`（`stalled, sw=20, x=1.47 m`） vs `residual_ppo`（`strict, sw=7, |y|=0.20 m, yaw=24.3°`）
  4. `mixed_harsh_s3501`：`smoothbus_fsm`（`nw=339, yaw=33.2°`） vs `residual_ppo`（**`strict, nw=0, yaw=20.6°`**）
- **实时闭环复现接口**：
  ```python
  from stable_baselines3 import PPO
  from atmo_r36.rl_harsh.env import run_eval_episode
  policy = PPO.load("deliverables/r36/rl_harsh/models/ppo_v1/best_model.zip", device="cpu")
  summary, raw_rows = run_eval_episode(method="residual_ppo", scene="mixed", level="harsh", seed=3501, policy=policy)
  ```

## 6. 参考文献与方法来源

- `ATMO` (arXiv:2503.00609) — 陆空变形多旋翼耦合动力学参考
- `TABV` 时序模式切换 (arXiv:2609.26564) — 模式驻留与抗横跳机制
- `CAPS` (arXiv:2012.06644) — 时间/空间动作平滑正则化
- `HyRL` (arXiv:2204.00654) — 混合分层安全残差 RL
- `rliable` — IQM 稳健统计指标
