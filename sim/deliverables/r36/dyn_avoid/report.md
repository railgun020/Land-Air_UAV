# R36 Track A 纯动态避障赛道评估报告

- 生成时间：`2026-12-28T16:33:27+0800`
- 总算例数：**72**（纯地面主榜单 **64**，两栖拓展对照 **8**）
- 物理基线：ATMO R9 (`1215_R9_1170-3.zip`) / HW2 (`HW2.json`) / 双 4S，原生 MuJoCo **1200 Hz**，`gravity=[0,0,-9.81]`，`mass=thrust=friction=1.0`，零基座外力
- 感知模式：**零真值泄漏（NO ORACLE）**——25 Hz、220° FOV、73 束 `mj_multiRay`（噪声 `σ=0.025 m`，丢点 2%，延迟 1 帧 40 ms），GNN + 2D 常速度 Kalman 追踪
- 底层发现与物理建模：实测 R9 在 `alpha=90°`、`μ=1.0`、`MG310 0.278 Nm` 限制下纯滑移转向几乎失效（`|wz| ≈ 0.002 rad/s`）；因此全部 4 种纯地面算法统一运行于 R9 原生 **`GROUND_AGILE (alpha=50°)`** 模态（四轮接地、旋翼承担约 78% 车重并提供差动偏航转向/轻度侧推力矩），保证公平且完全尊重真实硬件物理限制。

## 1. 红线自检与计算吞吐

- `all_physics_1200hz`: `True`
- `all_zero_base_xfrc`: `True`
- `all_real_gravity`: `True`
- `all_unit_scales`: `True`
- `all_finite`: `True`
- `all_oracle_false`: `True`
- `all_obstacles_moved`: `True`
- `recording_on_vs_off_exact_match`: `True` (diffs: `{'x_end_m': 0.0, 'y_end_m': 0.0, 'min_clearance_m': 0.0, 'path_length_m': 0.0, 'obs_collision_events': 0.0, 'n_substeps': 0.0}`)
- 实测单算例吞吐：中位数 `1522 steps/s`（单算例中位耗时 `8.02 s`，含 worker 内 `MjModel` 缓存复用）

## 2. 主榜单总体对比（全难度合并）

| 算法 | 赛道 | 算例数 | 成功率 | 碰撞率 | 平均最小间隙(m) | 最低间隙(m) | 成功平均效率 | 成功平均耗时(s) | 规划p50(ms) | 规划p95最大(ms) | 峰值ESC(A) | 最低电压(V) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_stop_wait` | 纯地面 | 16 | 0/16 (0.0%) | 12/16 (75.0%) | 0.150 | -0.210 | 0.000 | - | 0.02 | 0.09 | 64.6 | 13.93 |
| `dwa_dyn` | 纯地面 | 16 | 3/16 (18.8%) | 9/16 (56.2%) | 0.182 | -0.130 | 1.016 | 13.63 | 0.19 | 0.36 | 64.6 | 13.92 |
| `orca_vel` | 纯地面 | 16 | 6/16 (37.5%) | 10/16 (62.5%) | -0.036 | -0.186 | 0.975 | 13.91 | 0.68 | 1.25 | 65.9 | 13.93 |
| `cbf_pred` | 纯地面 | 16 | 3/16 (18.8%) | 13/16 (81.2%) | -0.038 | -0.209 | 0.998 | 13.56 | 0.74 | 1.53 | 64.8 | 13.93 |
| `amphib_over_cbf` | 两栖拓展 | 8 | 5/8 (62.5%) | 3/8 (37.5%) | 0.132 | -0.181 | 0.992 | 12.97 | 0.64 | 1.16 | 78.9 | 13.21 |

## 3.1 分难度对比：`nominal`

| 算法 | 成功率 | 碰撞率 | 平均最小间隙(m) | 中位最小TTC(s) | 效率(成功) | 耗时s(成功) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_stop_wait` | 0/12 (0.0%) | 9/12 (75.0%) | 0.159 | 0.00 | 0.000 | - |
| `dwa_dyn` | 3/12 (25.0%) | 6/12 (50.0%) | 0.208 | 0.50 | 1.016 | 13.63 |
| `orca_vel` | 6/12 (50.0%) | 6/12 (50.0%) | -0.027 | 0.32 | 0.975 | 13.91 |
| `cbf_pred` | 3/12 (25.0%) | 9/12 (75.0%) | -0.024 | 0.09 | 0.998 | 13.56 |
| `amphib_over_cbf` | 3/4 (75.0%) | 1/4 (25.0%) | 0.285 | 1.69 | 0.992 | 13.03 |

## 3.2 分难度对比：`hard`

| 算法 | 成功率 | 碰撞率 | 平均最小间隙(m) | 中位最小TTC(s) | 效率(成功) | 耗时s(成功) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_stop_wait` | 0/4 (0.0%) | 3/4 (75.0%) | 0.125 | 0.00 | 0.000 | - |
| `dwa_dyn` | 0/4 (0.0%) | 3/4 (75.0%) | 0.107 | 0.17 | 0.000 | - |
| `orca_vel` | 0/4 (0.0%) | 4/4 (100.0%) | -0.064 | 0.00 | 0.000 | - |
| `cbf_pred` | 0/4 (0.0%) | 4/4 (100.0%) | -0.083 | 0.00 | 0.000 | - |
| `amphib_over_cbf` | 2/4 (50.0%) | 2/4 (50.0%) | -0.021 | 0.93 | 0.992 | 12.89 |

## 4. 分场景 × 算法成功率明细

| 场景 | `baseline_stop_wait` | `dwa_dyn` | `orca_vel` | `cbf_pred` | `amphib_over_cbf` (拓展) |
|---|---:|---:|---:|---:|---:|
| `head_on` | 0/4 (clr -0.12m) | 0/4 (clr -0.12m) | 2/4 (clr -0.04m) | 0/4 (clr -0.01m) | 0/2 (clr -0.07m) |
| `crossing` | 0/4 (clr -0.17m) | 3/4 (clr 0.15m) | 3/4 (clr -0.00m) | 3/4 (clr 0.03m) | 1/2 (clr 0.07m) |
| `corridor_weave` | 0/4 (clr -0.10m) | 0/4 (clr -0.07m) | 0/4 (clr -0.09m) | 0/4 (clr -0.11m) | 2/2 (clr 0.13m) |
| `sudden_stop_or_turn` | 0/4 (clr 1.00m) | 0/4 (clr 0.76m) | 1/4 (clr -0.00m) | 0/4 (clr -0.06m) | 2/2 (clr 0.39m) |

## 5. 失败算例归因（共 55 例，全部如实保留）

- `head_on__nominal__baseline_stop_wait__s3600`: outcome=`obs_collision`, min_clr=-0.117m, x_end=2.77m
- `head_on__nominal__dwa_dyn__s3600`: outcome=`obs_collision`, min_clr=-0.114m, x_end=1.58m
- `head_on__nominal__cbf_pred__s3600`: outcome=`wall_collision`, min_clr=0.032m, x_end=8.96m
- `head_on__nominal__baseline_stop_wait__s3601`: outcome=`obs_collision`, min_clr=-0.115m, x_end=2.84m
- `head_on__nominal__dwa_dyn__s3601`: outcome=`obs_collision`, min_clr=-0.115m, x_end=1.58m
- `head_on__nominal__orca_vel__s3601`: outcome=`obs_collision`, min_clr=-0.017m, x_end=3.38m
- `head_on__nominal__cbf_pred__s3601`: outcome=`wall_collision`, min_clr=0.096m, x_end=8.97m
- `head_on__nominal__baseline_stop_wait__s3602`: outcome=`obs_collision`, min_clr=-0.125m, x_end=2.78m
- `head_on__nominal__dwa_dyn__s3602`: outcome=`obs_collision`, min_clr=-0.122m, x_end=1.77m
- `head_on__nominal__cbf_pred__s3602`: outcome=`obs_collision`, min_clr=-0.066m, x_end=4.92m
- `crossing__nominal__baseline_stop_wait__s3600`: outcome=`obs_collision`, min_clr=-0.209m, x_end=3.63m
- `crossing__nominal__baseline_stop_wait__s3601`: outcome=`obs_collision`, min_clr=-0.209m, x_end=3.56m
- `crossing__nominal__baseline_stop_wait__s3602`: outcome=`obs_collision`, min_clr=-0.210m, x_end=3.59m
- `corridor_weave__nominal__baseline_stop_wait__s3600`: outcome=`obs_collision`, min_clr=-0.075m, x_end=2.03m
- `corridor_weave__nominal__dwa_dyn__s3600`: outcome=`obs_collision`, min_clr=-0.065m, x_end=2.91m
- `corridor_weave__nominal__orca_vel__s3600`: outcome=`obs_collision`, min_clr=-0.186m, x_end=3.57m
- `corridor_weave__nominal__cbf_pred__s3600`: outcome=`obs_collision`, min_clr=-0.026m, x_end=4.15m
- `corridor_weave__nominal__baseline_stop_wait__s3601`: outcome=`obs_collision`, min_clr=-0.176m, x_end=2.18m
- `corridor_weave__nominal__dwa_dyn__s3601`: outcome=`obs_collision`, min_clr=-0.084m, x_end=2.83m
- `corridor_weave__nominal__orca_vel__s3601`: outcome=`obs_collision`, min_clr=-0.040m, x_end=3.15m
- `corridor_weave__nominal__cbf_pred__s3601`: outcome=`obs_collision`, min_clr=-0.209m, x_end=4.17m
- `corridor_weave__nominal__baseline_stop_wait__s3602`: outcome=`obs_collision`, min_clr=-0.096m, x_end=2.10m
- `corridor_weave__nominal__dwa_dyn__s3602`: outcome=`obs_collision`, min_clr=-0.061m, x_end=3.04m
- `corridor_weave__nominal__orca_vel__s3602`: outcome=`obs_collision`, min_clr=-0.107m, x_end=3.65m
- `corridor_weave__nominal__cbf_pred__s3602`: outcome=`obs_collision`, min_clr=-0.202m, x_end=4.24m
- `sudden_stop_or_turn__nominal__baseline_stop_wait__s3600`: outcome=`timeout`, min_clr=1.092m, x_end=3.19m
- `sudden_stop_or_turn__nominal__dwa_dyn__s3600`: outcome=`timeout`, min_clr=0.831m, x_end=3.45m
- `sudden_stop_or_turn__nominal__orca_vel__s3600`: outcome=`obs_collision`, min_clr=0.009m, x_end=4.20m
- `sudden_stop_or_turn__nominal__cbf_pred__s3600`: outcome=`obs_collision`, min_clr=-0.028m, x_end=5.59m
- `sudden_stop_or_turn__nominal__baseline_stop_wait__s3601`: outcome=`timeout`, min_clr=1.081m, x_end=3.25m
- `sudden_stop_or_turn__nominal__dwa_dyn__s3601`: outcome=`timeout`, min_clr=0.718m, x_end=3.52m
- `sudden_stop_or_turn__nominal__orca_vel__s3601`: outcome=`obs_collision`, min_clr=-0.022m, x_end=7.26m
- `sudden_stop_or_turn__nominal__cbf_pred__s3601`: outcome=`obs_collision`, min_clr=-0.041m, x_end=6.12m
- `sudden_stop_or_turn__nominal__baseline_stop_wait__s3602`: outcome=`timeout`, min_clr=1.064m, x_end=3.25m
- `sudden_stop_or_turn__nominal__dwa_dyn__s3602`: outcome=`timeout`, min_clr=0.839m, x_end=3.48m
- `sudden_stop_or_turn__nominal__cbf_pred__s3602`: outcome=`obs_collision`, min_clr=-0.030m, x_end=5.88m
- `head_on__hard__baseline_stop_wait__s3600`: outcome=`obs_collision`, min_clr=-0.131m, x_end=2.45m
- `head_on__hard__dwa_dyn__s3600`: outcome=`obs_collision`, min_clr=-0.130m, x_end=1.14m
- `head_on__hard__orca_vel__s3600`: outcome=`obs_collision`, min_clr=-0.108m, x_end=2.70m
- `head_on__hard__cbf_pred__s3600`: outcome=`obs_collision`, min_clr=-0.106m, x_end=3.56m
- （其余 15 例详见 `dyn_avoid_summary.json`）

## 6. 诚实局限、短板分析与文献对齐（参考 `deliverables/r36/research/research_report.md`）

1. **R9 硬件物理约束与地面转向短板**：实测在 `alpha=90°`、`μ=1.0`、`MG310 0.278 Nm` 限制下纯滑移转向几乎失效（`|wz| ≈ 0.002 rad/s`）；切换至 `GROUND_AGILE (alpha=50°)` 后可实现稳定地面偏航转向与低侧倾（多数算例 `max_roll < 2°`），但代价是地面行驶时仍需旋翼维持约 78% 车重卸载（单算例能耗 ~4.8–6.4 Wh，峰值 ESC ~60–65 A）。
2. **纯地面算法在狭窄动态交错与高难场景的真实极限**：
   - `baseline_stop_wait`（0/16）：无主动侧避与速度预测，迎面/横穿场景必撞，急停场景死等超时。
   - `dwa_dyn`（3/16）：在 `crossing` (`nominal`) 表现稳健（3/3，平均间隙 `+0.22 m`），但在高速 `head_on` 时因局部动态窗口与转向延迟导致反应不足（0/4），在 `sudden_stop_or_turn` 时保守等待超时。
   - `orca_vel`（6/16）：依据非合作障碍文献设定 `α=1.0` 全部避让责任与非完整误差膨胀，在纯地面综合成功率最高（`nominal` 6/12 = 50%，含 `head_on` 2/3、`crossing` 3/3、`sudden_stop_or_turn` 1/3），但 `corridor_weave` 与 `hard` 全部碰撞（0/8），且平均安全间隙偏紧（`-0.036 m`）。
   - `cbf_pred`（3/16）：规划平滑且耗时 `< 0.8 ms`（p50），在 `crossing` (`nominal`) 3/3 全过且 `head_on` `s3600/s3601` 均无障碍碰撞抵达终点（`clr = +0.032 / +0.096 m`），但因 `45°` 斜转车角对角线余量与墙体 CBF 耦合略紧，2 次轻微擦墙（`wclr = -0.037 m`）按单次轻碰即失败规则严格计为 `wall_collision`。
   - `amphib_over_cbf`（两栖拓展，5/8 = 62.5%，**独立标注不计入纯地面主榜单**）：在纯地面几乎全军覆没的 **`corridor_weave`（2/2）** 和 **`sudden_stop_or_turn`（2/2）** 上通过短时低空跃迁越顶实现全通，同时峰值 ESC 升至 `77.0–78.9 A`（接近 80 A 硬件红线）；但在 **`head_on/hard` 与 `crossing/hard` 各有 1 例 `flip_over`**（高动态逼近时 `HOP_PREP` 刹停阶段与障碍发生侧向擦碰倾覆），须如实暴露为后续多模态触发时机优化重点。
3. **指标口径说明**：
   - `path_efficiency` 采用 `straight_dist(start, goal_center) / actual_path_len`；由于终点判定容差 `goal_tol_m = 0.55 m`，接近直线的成功轨迹会出现略高于 `1.0` 的数值（如 `1.015`）。
   - `min_clearance_m` 基于 `alpha=50°` 下 16 点矩形包络采样计算，比 R9 实际圆角网格略保守约 `0.02 m`（如 `head_on__nominal__orca_vel__s3600` 实际 MuJoCo 碰撞事件为 `0`，采样间隙 `-0.020 m`）；最终碰撞与通过判定严格以 1200 Hz 原生 MuJoCo 接触事件为准。
4. **规划实时性对照文献**：实测 4 种算法 p50 延迟均在 `0.02–0.74 ms`（p95 最大 `1.53 ms`），与调研报告中 Dynamic-DWA (`0.5–2 ms`)、NH-ORCA (`<0.5 ms`) 与 DHOCBF-QP (`<1 ms`) 的数量级一致，远低于 25 Hz 规划周期（`40 ms`）。

## 7. 推荐给 `r36-video` 的 `2×2` 对比视频算例

### 首选推荐：同场景 4 算法直观对比（`sudden_stop_or_turn` 或 `crossing`）
- **方案 A（最能体现 ATMO 特色 + 纯地面差异）：`crossing`（`nominal`, `seed=3600`）或 `corridor_weave`（`nominal`, `seed=3600`）**：
  - `crossing__nominal__baseline_stop_wait__s3600`（`obs_collision`, `clr=-0.209 m`）
  - `crossing__nominal__dwa_dyn__s3600`（`PASS`, `clr=+0.162 m`, `t=13.41 s`）
  - `crossing__nominal__orca_vel__s3600`（`PASS`, `clr=+0.012 m`, `t=13.33 s`）
  - `crossing__nominal__amphib_over_cbf__s3600`（`PASS`, `clr=+0.246 m`, `t=13.55 s`，含低空跃迁镜头）
- **方案 B（最强视觉冲击：纯地面极限 vs 陆空两栖越顶降维打击）：`corridor_weave` / `sudden_stop_or_turn`（`nominal`, `seed=3600`）**：
  - `corridor_weave__nominal__baseline_stop_wait__s3600`（`obs_collision`）
  - `corridor_weave__nominal__orca_vel__s3600`（`obs_collision`）
  - `corridor_weave__nominal__cbf_pred__s3600`（`obs_collision`, `clr=-0.026 m`）
  - `corridor_weave__nominal__amphib_over_cbf__s3600`（`PASS`, `clr=+0.120 m`, `t=12.88 s`，稳稳越顶穿过动态瓶颈！）
- **方案 C（纯地面 4 算法公平对比，`head_on` `nominal` `seed=3600`）**：
  - `head_on__nominal__baseline_stop_wait__s3600`（`obs_collision`）
  - `head_on__nominal__dwa_dyn__s3600`（`obs_collision`）
  - `head_on__nominal__orca_vel__s3600`（`PASS`, `t=12.69 s`）
  - `head_on__nominal__cbf_pred__s3600`（`wall_collision`, 抵达终点 `t=14.04 s` 且零障碍碰撞 `clr=+0.032 m`）

## 8. 视频渲染复现 API 说明（供 `r36-video`）

```python
from atmo_r36.dyn_avoid.run_eval import build_render_model_and_data, load_case_trajectory, apply_replay_frame
rows, summary = load_case_trajectory(case_id)
model, data, spec, xml_sha = build_render_model_and_data(summary['scene_id'], summary['seed'], summary['difficulty'])
for row in rows:
    apply_replay_frame(model, data, row, spec)
    # render offscreen from same-source model/data
```

