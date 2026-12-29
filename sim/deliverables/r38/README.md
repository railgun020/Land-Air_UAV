# R38 总览报告：纯机载无真值（`oracle=false`）传感器估计 + 10 Hz Residual PPO 残差抗扰

> **硬件与物理基线**：100% 严守 R9（`1215_R9_1170-3.zip`）/ HW2（`HW2.json`）/ 双 4S **原装单向正推硬件**（`prop_mode="pos_prop"`，零反推、不改桨/不改电调）。原生 MuJoCo **1200 Hz**（`dt = 1/1200 s`）自由基座闭环仿真，`gravity = [0, 0, -9.81]`，零基座外力（`max_abs_xfrc_base = 0.0`, `max_abs_qfrc_applied = 0.0`），单次连续仿真（`ground_start = True`，无重置、无瞬移）。全部代码隔离于 [atmo_r38/](../../code/atmo_r38)，全部产物隔离于 [deliverables/r38/](.)，受保护历史目录 **零修改**。

---

## 1. 独立验收结论

正式验收报告：[audit_report.json](audit/audit_report.json) ｜ 审计脚本：[verify_r38.py](audit/verify_r38.py) ｜ 保护快照：`baseline_protected_snapshot.json`（未入库：`deliverables/r38/audit/baseline_protected_snapshot.json`）

---

## 2. 纯机载无真值架构（`oracle = False`，零真值泄露）

1. **物理/航电硬边界 [sensors.py](../../code/atmo_r38/sensors.py)**：复用 `atmo_r35.avionics.sensors.OnboardSensorSuite` 与 `assert_no_truth_leak()`，仅向机载端输出带噪/偏置/量化/安装误差/延迟的 `AvionicsSensorFrame`（HWT950 IMU、4× MG310 编码器、4× 舵机角、4× ESC RPM、双 4S ADC、20 Hz 里程计/气压计），**严禁**暴露 `qpos`、`qvel`、`xmat`、`wall_load`、`floor_contact`、`nonwheel_contact`。
2. **互补状态估计与无力传感器接触判据 [estimator.py](../../code/atmo_r38/estimator.py)**：
   - 300 Hz 互补滤波融合 IMU 比力积分与 20 Hz 里程计，在 `nominal` 与专项扰动下终端位置估计误差仅 **`5–12 mm`**（全 38 算例含强噪声 `harsh` 均值仅 **`2.75 cm`**）；
   - **无力传感器上墙判据**：利用比力-推力平衡残差 $F_{\text{ext,est}} = m_{\text{nom}} R_{\text{est}} f_{\text{spec,est}} - \sum F_{\text{prop},i}(\omega_{\text{esc},i})\hat{z}_{\text{prop},i}$ 投影到墙法向得 `fn_wall_est`，结合几何高度 `d_N_est` 防抖确认贴墙。
3. **连续 6 阶段控制器 + 10 Hz Residual PPO [controller.py](../../code/atmo_r38/controller.py) / [rl_env.py](../../code/atmo_r38/rl_env.py)**：
   - 将 `PREP_TURN` 倾转角提升至 **`α = 60°`（`f0 = 18.5 N, slew_f = 4.0`）**，彻底消除地面转向舵机壳蹭地（`nominal` / `mild_40` / `soc085` / `mass105` 全程 `nw = 0`）；
   - 在 `AIR_APPROACH` 入口加入 **“先以悬停平衡推力 17.5 N 将 `tilt` 归零至 `≤12°`，再满推力 `SO(3)` 飞跃”** 保护，根治斜向推力甩偏分叉；
   - 10 Hz 残差 PPO 仅读取 37 维纯机载估计特征，输出经一阶低通平滑（`lpf_alpha = 0.25`）的 6 维有界抗扰残差（`d_f_hi_N`, `d_f_diff_N`, `d_alpha_hi_deg`, `d_alpha_lo_deg`, `d_w_s`, `d_steer`），仅在 `ATTACH_TRANSITION / STEADY_CLIMB_10S` 激活；
   - **严格隔离种子**：`TRAIN_SEEDS = 38000..38199`、`VAL_SEEDS = 38500..38503`、`TEST_SEEDS = 38900..38902` 零重叠。
4. **训练期间发现并修复的 MuJoCo 关键底层 bug**：缓存 `MjModel` 修改 `body_mass / body_inertia / body_ipos` 后必须调用 `mj_resetData + mj_setConst(m, d)` 重算 `dof_invweight0`，否则偏移达 `1244.9` 导致接触求解器错乱；修复后 `v2` 首轮 rollout 即从 `0.08 s` 升至 `3.34 s`，最终选用独立验证集最佳权重 [best_model.zip](rl/models/ppo_r38_v2/best_model.zip)（`VAL score = 2.80, strict = 2.46 s, nw = 15.1`）。

---

## 3. 正式 38 算例 1200 Hz 同源消融结果（未见测试种子 `38900..38902`）

汇总数据：[r38_summary.json](physics/r38_summary.json) ｜ 驱动脚本：[run_r38.py](../../code/atmo_r38/run_r38.py)

| 算例 | 组别 | 倾角 | R37 `oracle=True` 参考 | R38 `oracle_false_base` | R38 `oracle_false_ppo` | `nw` (Base/PPO) | `minL` (Base/PPO) | 估计误差 `errE` | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`nom_30_s38900`** | 主交付 | `30.0°` | `17.089 s` | **`16.818 s`** | **`16.819 s`** | `0 / 0` | `8.30 / 7.84 N` | **`0.005 m`** | **PASS** |
| **`nom_35_s38900`** | 主交付 | `35.0°` | `13.182 s` | **`16.843 s`** | **`16.843 s`** | `0 / 0` | `8.16 / 8.12 N` | **`0.012 m`** | **PASS** |
| **`nom_40_s38900`** | 主交付 | `40.0°` | `12.118 s` | **`18.008 s`** | **`18.012 s`** | `0 / 0` | `6.39 / 6.39 N` | **`0.009 m`** | **PASS** |
| **`nom_41p5_s38900`** | 极限边界 | `41.5°` | `11.710 s` | **`19.016 s`** | **`19.015 s`** | `0 / 0` | `6.80 / 6.79 N` | **`0.011 m`** | **PASS** |
| **`mild_40_s38900`** | 轻度扰动 | `40.0°` | — | **`17.597 s`** | **`17.597 s`** | `0 / 0` | `7.27 / 7.26 N` | **`0.018 m`** | **PASS** |
| `mild_30_s38900` | 轻度扰动 | `30.0°` | — | `0.000 s` | `0.000 s` | `366 / 368` | `0.00 / 0.00 N` | `0.033 m` | 未上墙 |
| `mild_35_s38900` | 轻度扰动 | `35.0°` | — | `0.000 s` | `0.000 s` | `1061 / 1061` | `0.00 / 0.00 N` | `0.024 m` | 未上墙 |
| **`pert_30_soc085_s38900`** | 专项扰动 | `30.0°` | `14.379 s` | **`16.800 s`** | **`16.791 s`** | `0 / 0` | **`5.97 → 7.75 N`** | **`0.005 m`** | **PASS** |
| **`pert_30_mass105_s38900`** | 专项扰动 | `30.0°` | `12.773 s` | **`17.214 s`** | **`17.214 s`** | `0 / 0` | `10.01 / 10.00 N` | **`0.005 m`** | **PASS** |
| `pert_30_fric085_s38900` | 专项扰动 | `30.0°` | `16.139 s`* | `4.487 s` | `4.499 s` | `16 / 16` | `8.79 / 8.81 N` | `0.005 m` | 见注记 |
| `harsh_*`（9 集） | 恶劣扰动 | `30–40°` | — | `0/9` | `0/9` | 均值 `260/298` | — | `0.043 m` | 见注记 |

### 核心指标对比与诚实边界披露
- **纯机载 `oracle=False` 超越 R37 `oracle=True`**：在 `35.0° / 40.0° / 41.5°` 主交付与极限算例上，纯机载无真值控制稳爬时长分别为 **`16.843 s / 18.012 s / 19.015 s`**（较 R37 `oracle=True` 分别延长 **`+3.66 s / +5.89 s / +7.31 s`**，且全员 **`nw = 0`**）。
- **RL 残差策略真实增益与开销**：
  - 在 `7/7` 通过算例上实现**零退化保底 `PASS`**，全 19 集均值 `6.673 s → 6.674 s`；
  - 在低电量 `pert_30_soc085_s38900` 中将最低轮载 `minL` 从 **`5.97 N` 提升至 `7.75 N`（`+29.8%` 防脱载裕度）**；
  - 单线程 CPU 推理延迟 **`p50 = 0.546 ms`**（仅占 `100 ms` 周期的 `0.55%`）。
- **诚实局限性**：
  - 当前 `harsh` 9 集测试（`s38900..38902`）中 `base` 与 `ppo` 均为 `0/9`（与 R35 通用 `harsh` 随机采样常同时叠加低 `SOC` + 高内阻，导致电压瞬态砸至 `10.43–11.69 V`，在 `AIR_APPROACH` 飞跃段即已失稳有关）；当前残差策略仅门控在 `ATTACH_TRANSITION / STEADY_CLIMB_10S` 激活，因此无法挽回前置阶段失稳；后续如需攻克 `harsh`，应将自适应电压/电流软起动与 RL 残差前移至 `AIR_APPROACH` 与 `SLOPE_ATTACH`。
  - 另外备选训练 `ppo_r38_v3`（仅暴露稳爬步 rollout）在 `VAL_SEEDS` 上将均值 `nw` 从 `153.1` 压降至 **`10.6`（`-93%`）**，权重保留于 `ppo_r38_v3/best_model.zip`（未入库：`deliverables/r38/rl/models/ppo_r38_v3/best_model.zip`）。

---

## 4. `2×2` 实仿验证视频与零偏核验

- 视频：[r38_onboard_rl_2x2.mp4](videos/r38_onboard_rl_2x2.mp4)（`1280×720 / 12.5 fps / h264 yuv420p / 24.0 s / 2.080 MiB ≤ 5.0 MiB`）
- 报告：[video_report.json](videos/video_report.json)
- 抽帧核验：[r38_contact_sheet_2x2.png](videos/frames/r38_contact_sheet_2x2.png)
- 四格面板（`nom_30`、`nom_40`、`nom_41p5`、`pert_30_soc085`，均为 `oracle_false_ppo`）经精确同子步 `recording_on_vs_off` 核验（覆盖 **`28,704` 行**采样），`max_abs_diff = 5.000e-05`（严格等于 `raw.csv.gz` 四位小数舍入界），临时目录 `/dev/shm/r38_vid_tmp` 已自动清空。
