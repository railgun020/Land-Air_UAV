# 方案 E（`r35_plan_e`）独立审计标准与实仿视频验证方案

- **审计角色**：方案 E 独立审计与实仿视频验证专家
- **工作根目录**：`/home/zy/data/zy-data/学校/课设`
- **输出隔离目录**：`deliverables/r35_plan_e/audit/`（严禁修改 `atmo_r34/`、`deliverables/r34/`、R17/R9/HW2 基准）
- **生成日期**：2026-12-28
- **适用硬件与仿真**：R9（`1215_R9_1170-3.zip`）/ HW2（`HW2-X3520-880KV-4S-G1170-v1`）/ 双 4S（飞行 4S 10 Ah + 地面 4S 4 Ah），真实 MuJoCo 1200 Hz（`dt = 1/1200 s`）自由基座闭环物理。

---

## 1. 历史基准与既有录制架构核查记录（只读核验）

### 1.1 基准文件完整性与环境快照

| 检查项 | 路径 / 对象 | 期望值 / 基线 | 本次实测结果 | 状态 |
| --- | --- | --- | --- | --- |
| R17 输入清单（33 项） | `docs/forge/evidence/R17-inputs.sha256` | `sha256sum -c` 全通过 | `exit=0`，33/33 全部匹配 | PASS |
| R9 机械模型包 | `deliverables/r9/props/1215_R9_1170-3.zip` | `bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537` | 完全一致（同步匹配 `.sha256` 与 `atmo_r34/scene.py:DIGEST`） | PASS |
| HW2 电气/质量配置 | `deliverables/r11/hw2/physics/HW2.json` | `e5213b57af53d8ff954bd97c4c6d0ff7f026f6e843517c5b3c31e74f5327b2bb` | 已锁存为方案 E 对比基线 | PASS |
| LLVM 动态库 | `envs/gz/lib/libLLVM.so.*` | 不得删除 | `libLLVM.so.22.1`（186.9 MiB）、`libLLVM.so.23.1`（188.0 MiB）均完好 | PASS |
| 磁盘与内存临时盘 | `/dev/nvme0n1p10` / `/dev/shm` | 仅记录不拦截（原 26 GiB 门限已放宽） | 根分区可用 **28G**（71% 已用，见 `cleanup_log.json` 释放 1.751 GiB）；`/dev/shm` 可用 **20G**（0% 已用） | RECORD |
| 编码工具链 | `ffmpeg` / `ffprobe` | 可用 | `/usr/bin/ffmpeg` 4.4.2-0ubuntu0.22.04.1 | PASS |

> **审计提示**：`R17-inputs.sha256` 仅覆盖 R11/R12/R16 的 33 个文件，**不包含** R9 zip 与 `HW2.json`。因此 `verify_r35.py` 必须同时执行三项校验：`R17-inputs.sha256` 全量校验 + R9 zip SHA-256 + `HW2.json` SHA-256。

### 1.2 `atmo_r34/video.py` 既有录制架构核查

基于对 [video.py](../../../code/atmo_r34/video.py)、[plant.py](../../../code/atmo_r34/plant.py) 及 `video_meta.json`（未入库：`deliverables/r34/videos/video_meta.json`） / `ffprobe` 实测分析：

| 维度 | `atmo_r34/video.py` 现状 | 优点 | 审计发现的风险 / 方案 E 改进要求 |
| --- | --- | --- | --- |
| **物理/渲染隔离** | 独立 `_build_render_model()` + `rd = mj.MjData(rm)`；物理 `p.data` 仅单向拷贝 `qpos/qvel` → `mj_forward(rm, rd)` → `ren.render()` | 物理与渲染解耦，4 组实测 `recording_on_vs_off_zero_diff` 的 `max_abs_diff = 0.0` | `_build_render_model()` 单独拼装 XML（未复用 `build_model` / 障碍 `builder.py` 的地形几何）；方案 E 越障视频**必须**直接由同一场景 XML 派生 `render_model`，仅追加 `contype=0, conaffinity=0` 的视觉刻度/车道线 |
| **物理频率与零偏比对** | 物理 1200 Hz（50 Hz 控制 × 24 子步）；比对 `stride=4`（300 Hz，3600 行 × 23 列）`raw.csv.gz` | 300 Hz 下 `exact_zero=true`（`< 1e-12`） | 300 Hz 抽样会漏掉子步间 0.83 ms 瞬态尖峰；方案 E 核心指标必须由**全量 1200 Hz 缓冲**计算，并建议在录制对比时补充全量 1200 Hz 关键数组 SHA-256 或 `max_abs_diff` |
| **画面布局与相机** | 2×2 拼接 `768×432`（单格 `384×216`），`offsamples=4`，世界系固定斜侧相机（`azimuth=-102°`, `elevation=-14°`），墙面绘制 `0.5 m` 视觉刻度（`contype=0, conaffinity=0`） | 无跟拍抖动，爬升位移肉眼可辨 | 越障场景 `x` 跨度可达 6–11 m，固定远景可能使车身过小；可允许固定全景或平滑低频跟随（禁止遮挡轮-地接触），但须在 `video_meta.json` 如实标注相机参数与地面 `1.0 m` 标尺 |
| **帧率与编码** | `25/2 = 12.5 fps`（`96` 子步/帧 = `4` 控制周期 = `0.08 s`），`libx264`、`yuv420p`、`-preset slow`、`-movflags +faststart`；自动 CRF 循环（最终 `crf=21`） | 12.08 s（151 帧）实测 **803,386 B（0.766 MiB，530 kbps）**，兼容性好 | 仅尝试 3 次 CRF 调整；方案 E 需两部视频合计 `≤ 5 MiB`，建议加入显式体积断言与上限保护（见第 3 节） |
| **临时文件与清理** | 使用 `/dev/shm/r34_vid_tmp/` 暂存 PNG 与录制态 `raw.csv.gz`，末尾 `shutil.rmtree` | 避免频繁写 SSD | 未包裹 `try ... finally`，异常中断时可能残留 `/dev/shm`；方案 E 必须使用 `try ... finally` 清理并在 `verify_r35.py` 检查目录不存在 |
| **逐帧元数据** | `video_meta.json`（339.4 KiB，15153 行），记录视频参数、`panel_specs`、`recording_on_vs_off_zero_diff` 及每帧 `step / t_s / s_T_m / v_T_mps / head_err_deg / roll_err_deg / wall_loads_N / max_esc_A / max_motor_A / flight_V / thrust_N` | 可逐帧反查 HUD 与 `raw.csv.gz` | 2 部视频（含更长越障时序）用缩进 JSON 可能逼近 1 MiB；方案 E 建议紧凑 JSON（`separators=(",", ":")`）+ 明确标注 `recording_on_vs_off` 校验结果 |
| **外力与接触核查** | `plant.py:_aero()` 断言 `xfrc_applied[base]==0`、`qfrc_applied==0`，仅允许 `xfrc_applied[props]` 施加来自实际桨速的推力与反扭矩；`wall_load` 严格只累计 `b == wall_id` 法向力 | 语义清晰，杜绝偷加基座外力或地撑混计 | 方案 E 必须在运行日志与 `summary.json` 中显式落盘 `max_abs_xfrc_base`、`max_abs_qfrc_applied`、`gravity_vec`、`mass_scale/thrust_scale/friction_scale` 及 `gravity_proxy=false` |

---

## 2. 方案 E 独立审计分级标准

方案 E 严格采用**三层分离**原则：**真实性红线**（一票否决） → **核心判定指标**（主评价） → **已放宽观测指标**（仅记录不拦截）。

### 2.1 不可放宽的真实性红线（必须全部 PASS，任一 FAIL 即整包驳回）

| 编号 | 红线项 | 判定准则 | 证据来源 / 验证方式 |
| --- | --- | --- | --- |
| **R1** | R9 / HW2 / R17 基准一致性 | `R17-inputs.sha256` 33/33 通过；`1215_R9_1170-3.zip` SHA-256 `== bfaa24bc...ee8537`；`HW2.json` SHA-256 `== e5213b57...27b2bb` | `sha256sum` 实时重算并比对 |
| **R2** | 零基座外力作弊 | 爬墙与越障全部 1200 Hz 子步 `max(|xfrc_applied[base]|) == 0.0` 且 `max(|qfrc_applied|) == 0.0`；仅允许 `xfrc_applied[props]` 由真实桨速 `KF/KQ` 与 HW2 电机/电调/双 4S 模型算出 | 仿真内断言 + 落盘 `summary.json` / 审计代码静态扫描 |
| **R3** | 真实自由基座与未篡改物理 | `dt == 1/1200 s`（±1e-12）；`nq == 27, nu == 16`；`opt.gravity == [0, 0, -9.81]`（主结果严禁 `gravity_proxy=True`）；`mass_scale == thrust_scale == friction_scale == 1.0`；保留真实双 4S 压降与电流计算（不得短路电气物理） | `summary.json` 物理元数据 + 代码检查 |
| **R4** | 数值有限无发散 | 全量 1200 Hz 轨迹中 `t, s_T/x, y, z, v_T, 姿态角, wall_loads, thrust_N, flight_V, ground_V, motor_A, esc_A` 全部 `np.isfinite(...)`（零 NaN / Inf） | 全量轨迹数组检查 |
| **R5** | 物理/渲染完全隔离 | 录制开启 vs 关闭同种子确定性回放：`raw.csv.gz`（至少 300 Hz）`max_abs_diff < 1e-12`（目标 `0.0`）；`render_model` 视觉标记全部 `contype=0, conaffinity=0`；越障地形几何与物理模型同源一致 | `video_meta.json:recording_on_vs_off_zero_diff` + 代码检查 |
| **R6** | LLVM 与历史目录只读保护 | `envs/gz/lib/libLLVM.so.22.1` 与 `libLLVM.so.23.1` 均存在且非空；`atmo_r34/`、`deliverables/r34/` 未被修改；方案 E 全部输出严格隔离在 `deliverables/r35_plan_e/` 内 | 文件存在性校验 + 目录边界扫描 |
| **R7** | 传感器/控制器诚实性 | 如声称闭环自主（非开环基准），不得偷读 `wall_load` / `contact` / `qpos` / `qvel` / `xmat` 真值做欺骗性控制；若某对照工况为已知状态基准（oracle），必须在元数据与标题中显式标注 `oracle=true` | 控制器源码审查 + `summary.json` 标记 |

### 2.2 方案 E 核心判定指标（主评价）

#### A. 爬墙任务（基于全量 1200 Hz 轨迹统计，严禁由低帧率视频或降采样 CSV 代替）

| 指标 | 定义（严格限定 `b == wall_id` 的四轮墙面法向接触力 `F_n,i`） | 上报格式 / 说明 |
| --- | --- | --- |
| **四轮同墙正载最长连续时长** | `max_run(all_{i=0..3} F_n,i > thresh)` × `(1/1200 s)` | 必报 `> 0.0 N`；同步必报三档：`> 0.1 N`、`> 0.2 N`、`> 0.5 N`（单位 `s` 与子步数） |
| **四轮同墙正载总累计时长** | `count(all_{i=0..3} F_n,i > thresh)` × `(1/1200 s)` | 同上四档（`> 0.0 / > 0.1 / > 0.2 / > 0.5 N`）及占评估窗口百分比 |
| **净爬升位移 `Δs`、`Δz`** | `Δs_base = s_T(t_end) - s_T(t_start)`、`Δs_com = s_com(t_end) - s_com(t_start)`、`Δz_com = z_com(t_end) - z_com(t_start)` | 分别报「全程 `[0, T]`」与「四轮同墙正载最长连续窗口 `[t_a, t_b]`」两组 |
| **最大爬升高度** | `max(s_T(t) - s_T(0))`、`max(z_com(t) - z_com(0))` 及对应时刻 | 同时报「全段」与「无地撑且四轮正载段」两个口径 |
| **无地撑比例** | `count(ground_contact == False) / N_total`（注：仅统计非 `wall_0` 的地面 `floor` 接触） | 百分比（`%`），并附首次/末次地撑时刻与接触几何名 |
| **无非轮接触比例** | `count(nonwheel_contact == False) / N_total` | 百分比（`%`），并附 `nonwheel_events` 总数及首次接触几何对 |
| **基础参考量（供对照）** | 墙角 `θ_deg`、控制模式（`wheel_only`/`pos_prop`/`rev_prop` 等）、四轮均值/最小 `F_n,i`、峰值电流 `max_esc_A / max_motor_A`、最低母线电压 `min_flight_V / min_ground_V` | 客观落盘，无保守门禁拦截 |

> **窗口防造假说明**：放宽「严口径 10 s」不等于允许靠初速度惯性滑行充数。审计报告中必须同时列出 `(t_a, t_b)`、该窗内 `Δs` 与 `Δz`、以及起止速度 `v_T(t_a)` / `v_T(t_b)`，以区分「真实持续爬升」与「短时惯性冲坡」。

#### B. 真实场景越障任务（复用 `atmo_r34/multiscene/builder.py` 的 `SCENE_SPECS` 真实地形）

既定真实场景目标线参考（源自 [builder.py](../../../code/atmo_r34/multiscene/builder.py#L90-L162)）：

| 场景名 | `x_goal_m` | `timeout_s` | 地形说明 |
| --- | :---: | :---: | --- |
| `ramp` | `10.6` | `24.0` | 上/平/下坡道，`max_slope_deg=14.04`，峰高 `0.75 m` |
| `hill` | `10.6` | `26.0` | 凸起丘陵，`max_slope_deg=20.14`，峰高约 `0.95 m` |
| `roll` | `8.6` | `22.0` | 三波起伏地形，`max_slope_deg=7.97` |
| `ditch` | `9.8` | `24.0` | 凹槽复合坡道，`max_slope_deg=11.31` |
| `stairs_20` | `6.6` | `20.0` | 8 级台阶（单级 20 mm，总高 80 mm） |
| `stairs_40` | `6.6` | `22.0` | 8 级台阶（单级 40 mm，总高 160 mm） |
| `rocks` | `6.0` | `22.0` | 6 颗错落球形乱石（`r=0.12..0.23 m`） |
| `mixed` | `10.3` | `26.0` | 起伏坡道 + 2 颗乱石（`x=8.75, 9.50 m`） |

主评价指标：

| 指标 | 定义 | 上报与判定 |
| --- | --- | --- |
| **是否抵达目标 `x_goal_m`** | `any(x(t) >= x_goal_m)`（另报 `x_end_m`、`x_max_m`、`dx_m`） | 布尔值 + 达成率 |
| **最大姿态角（是否翻车）** | `max(|roll_deg|)`、`max(|pitch_deg|)`、`max_att_deg`；翻车参考判定 `> 45°`（仅作客观物理翻车标注） | 数值（`deg`）+ `no_flip` 布尔值 |
| **非轮碰撞次数** | `nonwheel_events` 总计、首次碰撞 `(t_s, geom_a, geom_b)`、非轮接触帧占比 | 如实报告，不因轻微擦碰一票否决（明显翻车/卡死另注） |
| **越障耗时** | 首次 `x >= x_goal_m` 的 `t_goal_s`（未抵达则 `null` 并报 `timeout_s` 与是否 `stalled`） | 数值（`s`） |
| **峰值电流与最低电压** | `peak_motor_A`、`peak_esc_A`、`min_flight_V`、`min_ground_V`、是否触发真实物理 `bus_collapse` / `esc_overcurrent` / `motor_overcurrent` | 数值（`A / V`）+ 真实物理旗标 |

### 2.3 已放宽的观测指标（**仅记录、不拦截**）

以下历史严口径指标在方案 E 中一律转为 `observed_only` 字段落盘，**不得**作为 `PASS/FAIL` 阻断条件：

1. **严口径 10 s 完整稳态窗口**（`[2.0, 12.0] s` 全窗连续达标）。
2. **`|δ| ≤ 5°` 姿态误差上限**（`peak_head_err_deg`、`peak_roll_err_deg`）。
3. **沿坡回撤量限制**（原 `max_rollback_m < 0.02 m`）。
4. **速度下限**（原 `v_early, v_mid, v_late >= 0.05 m/s`）。
5. **分段速比**（原 `v_late >= 0.5 * v_mid`）。
6. **ESC / 电机保守告警**（如研究态 `65 A` 保守告警阈值、`80 A` 软告警提示等；注意：物理层仍保留真实 HW2 电气特性，不得篡改）。
7. **磁盘 26 GiB 门限**（当前实测 `28G` 可用，仅记录 `df_avail_gib` 不拦截）。

---

## 3. 实仿视频录制建议（双视频紧凑方案，总计 `≤ 5.0 MiB`）

### 3.1 视频配置与体积预算

| 视频文件 | 内容编排（2×2 四宫格） | 分辨率 / 帧率 / 编码 | 时长与预算 |
| --- | --- | --- | --- |
| `deliverables/r35_plan_e/videos/r35_wall_climb_2x2.mp4` | 爬墙实仿对比（建议：① R34 基线代表、② 方案 E 最优正推、③ 方案 E 更高倾角/关键边界、④ 方案 E 失效或另一模式对照，标注倾角、最长四轮正载时长与 `Δs/Δz`） | `768×432`（单格 `384×216`），`12.5 fps`（`25/2`，96 子步/帧），`libx264 / yuv420p / -preset slow / +faststart`，目标 CRF `23–28` | 约 `12–16 s`（151–201 帧），目标 **0.6–1.5 MiB** |
| `deliverables/r35_plan_e/videos/r35_obstacle_2x2.mp4` | 真实场景越障实仿（建议选 4 个最具代表性地形：① `ramp` 或 `hill`、② `stairs_40`、③ `rocks`、④ `mixed`；若某场景未过，仍如实展示真实失败帧，严禁只剪成功片段或拼接） | `768×432`（单格 `384×216`），`10 fps`（`10/1`，120 子步/帧）或 `12.5 fps`（96 子步/帧），`libx264 / yuv420p / -preset slow / +faststart`，目标 CRF `25–30` | 约 `20–26 s`（201–261 帧），目标 **1.2–2.5 MiB** |
| `deliverables/r35_plan_e/videos/video_meta.json` | 统一逐帧元数据（两部视频分键 `wall_climb` / `obstacle`），采用紧凑 JSON 格式 | UTF-8 紧凑 JSON（`separators=(",", ":")`） | 目标 **0.3–0.8 MiB** |

- **硬体积门限**：两部 `.mp4` 合计 **`≤ 5.0 MiB`**（推荐控制在 `≤ 4.0 MiB`，使「2 个 MP4 + `video_meta.json`」整体也稳稳 `≤ 5.0 MiB`）。
- **编码自适应策略**：仿照 `r34`，每部视频支持最多 4 次 CRF 自动调节（如越限按 `+3` 升 CRF，上限 `34`），最终实际 `crf` 与字节数写入 `video_meta.json`。

### 3.2 物理隔离、暂存与逐帧 HUD 规范

1. **暂存与清理**：所有临时 PNG 帧、预览图及录制态 `raw.csv.gz` 统一写入 `/dev/shm/r35_vid_tmp/`，必须使用 `try ... finally: shutil.rmtree(TMP_DIR, ignore_errors=True)` 保证异常中断后仍自动清理；`verify_r35.py` 断言该目录在验收时**不存在**。
2. **同源 `render_model`**：
   - 爬墙与越障的 `render_model` 必须由与物理模型**同一场景构建函数**生成 XML，仅在渲染副本上追加 `contype=0, conaffinity=0` 的 `0.5 m` / `1.0 m` 标尺与车道线，以及 `offwidth/offheight/offsamples`。
   - 物理 `data` 到渲染 `render_data` 仅允许单向拷贝 `qpos`/`qvel` 并调用 `mj_forward(rm, rd)`。
   - **禁止**在渲染副本中删除、移动或缩放障碍物几何；**禁止**使用图像生成模型替代 MuJoCo 渲染。
3. **HUD 叠加字段（每帧底部极简 2–3 行）**：
   - 爬墙格：`step`, `t_s`, `s_T`, `Δz`, `Fn=[4轮]`, `g_con/nw_con`, `ESC_A`, `V`, 以及当前是否在四轮同墙正载窗内（`4W+` 高亮）。
   - 越障格：`step`, `t_s`, `x / x_goal_m`, `roll/pitch`, `nw_cnt`, `ESC_A`, `V`, 以及抵达目标标识（`GOAL`）。
4. **`video_meta.json` 必备字段**：
   - 顶层：`schema_version`, `generated_at`, `tmp_dir_cleaned`, `total_video_bytes`, `total_video_mib`, `all_zero_diff_pass`, `videos`（含 `wall_climb` 与 `obstacle`）。
   - 每部视频：`video_path`, `video_sha256`, `video_bytes`, `video_mib`, `resolution`, `panel_resolution`, `layout`, `fps`, `fps_rational`, `substeps_per_frame`, `physics_hz=1200`, `total_frames`, `duration_s`, `codec`, `crf`, `preset`, `panel_specs`（含场景参数、相机参数、核心指标摘要、`oracle` 标记）、`recording_on_vs_off_zero_diff`（含 `rows`, `cols`, `max_abs_diff`, `exact_zero`, `pass_lt_1e12` 及建议附加的 `full_1200hz_sha256_match`）、`frames`（逐帧 `frame_index`, `step`, `t_s`, `panels` 快照）。

---

## 4. `deliverables/r35_plan_e/` 建议最终文件清单

当前已有空子目录 `audit/ control/ obstacles/ physics/ runs/ videos/` 及 `cleanup_log.json`。建议最终定稿清单如下：

```text
deliverables/r35_plan_e/
├── cleanup_log.json                      # 已有：磁盘清理与基准核验记录
├── README.md                             # 总览摘要（核心结论、真实性红线状态、与 R34 对比表、复现命令）
├── audit/
│   ├── audit_plan.md                     # 本文件：方案 E 独立审计标准与视频验证方案
│   ├── verify_r35.py                     # 自动化独立校验脚本（见第 5 节断言设计）
│   └── audit_report.json                 # verify_r35.py 机器可读输出（PASS/FAIL、红线与核心指标汇总）
├── physics/
│   └── physics_summary.json              # 1200 Hz 物理边界/力学分析（爬墙推力-附着包络、双 4S 压降边界）
├── control/
│   └── control_summary.json              # 方案 E 控制器配置、参数表与放宽口径下的调优结果（标注是否 oracle）
├── obstacles/
│   └── obstacle_matrix.json              # 8 真实场景（或实跑子集）越障核心指标矩阵与失败原因诊断
├── runs/
│   └── <case_id>/
│       ├── raw.csv.gz                    # 紧凑时序（stride=4 即 300 Hz 或 stride=2 即 600 Hz）
│       └── summary.json                  # 由全量 1200 Hz 轨迹算出的红线、核心判定指标与 observed_only 观测字段
└── videos/
    ├── r35_wall_climb_2x2.mp4            # 紧凑 2×2 爬墙实仿对比视频
    ├── r35_obstacle_2x2.mp4              # 紧凑 2×2 真实场景越障实仿视频
    └── video_meta.json                   # 两部视频统一逐帧元数据与 recording_on_vs_off 零偏报告
```

> 所有方案 E 代码与产出不得修改 `atmo_r34/`、`deliverables/r34/` 或 `docs/forge/evidence/R17-inputs.sha256` 锁定文件。

---

## 5. `verify_r35.py` 自动化校验脚本断言设计

脚本路径建议：`deliverables/r35_plan_e/audit/verify_r35.py`（只读验收 + 输出 `audit_report.json`；任何**红线断言**失败即以非零退出码返回，**观测指标**永不触发失败）。

### 5.1 红线断言清单（`HARD_FAIL`）

| 分组 | 断言 ID | 具体断言逻辑 |
| --- | --- | --- |
| **基准完整性** | `A1_R17_SHA` | 调用 `sha256sum -c --quiet docs/forge/evidence/R17-inputs.sha256`，退出码 `== 0`（33/33 匹配） |
| | `A2_R9_HW2_SHA` | 重算 `deliverables/r9/props/1215_R9_1170-3.zip` SHA-256 `== bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537`；重算 `deliverables/r11/hw2/physics/HW2.json` SHA-256 `== e5213b57af53d8ff954bd97c4c6d0ff7f026f6e843517c5b3c31e74f5327b2bb` |
| | `A3_LLVM_INTACT` | `envs/gz/lib/libLLVM.so.22.1` 与 `libLLVM.so.23.1` 存在且大小均 `> 100 MiB` |
| | `A4_DIR_ISOLATION` | 校验所有交付路径均位于 `deliverables/r35_plan_e/` 内；校验 `r35` 脚本静态扫描不含向 `deliverables/r34/` 或 `atmo_r34/` 写入或删除 `libLLVM` 的指令 |
| **物理真实性** | `B1_DT_1200HZ` | 每个 `runs/*/summary.json` 满足 `abs(dt_sub - 1/1200) < 1e-12`、`physics_hz == 1200`、`nq == 27`、`nu == 16` |
| | `B2_NO_BASE_FORCE` | 每个 `runs/*/summary.json` 满足 `max_abs_xfrc_base == 0.0` 且 `max_abs_qfrc_applied == 0.0`；静态检查源码无直接给 `base` 施加 `xfrc_applied` 或绕过 `_aero()` 的行为 |
| | `B3_REAL_GRAVITY_SCALES` | 每个爬墙/越障主工况满足 `gravity_proxy is False`、`max(|gravity - [0, 0, -9.81]|) < 1e-9`、`mass_scale == thrust_scale == friction_scale == 1.0` |
| | `B4_FINITE_DATA` | 逐个读取 `runs/*/raw.csv.gz` 所有数值列，断言 `np.all(np.isfinite(vals))` 且行数 `> 0`、`t_s` 严格单调递增；同步检查 `summary.json` 内无 `NaN/Inf` 字符串 |
| | `B5_WALL_LOAD_SCOPE` | 核对爬墙 `summary.json` 标注 `wall_load_source == "wall_0_only"`，防止混入 `floor` 支撑力 |
| **视频与隔离** | `C1_VIDEO_EXISTS_SIZE` | `r35_wall_climb_2x2.mp4`、`r35_obstacle_2x2.mp4`、`video_meta.json` 均存在；两部 `.mp4` 字节数之和 `<= 5 * 1024 * 1024`（5 MiB）；`video_meta.json` 体积另报并校验 SHA-256 与实际文件一致 |
| | `C2_FFPROBE_VALID` | 调用 `ffprobe` 校验两部 `.mp4` 均为 `codec_name == "h264"`、`pix_fmt == "yuv420p"`、`width == 768`、`height == 432`、`nb_frames == meta.total_frames`、`r_frame_rate == meta.fps_rational` |
| | `C3_ZERO_DIFF_ISOLATION` | 检查 `video_meta.json` 中每个 panel 的 `recording_on_vs_off_zero_diff.max_abs_diff < 1e-12` 且 `all_zero_diff_pass is True`（如含 `full_1200hz_sha256_match`，同步校验为 `True`） |
| | `C4_FRAME_PARITY` | 抽样校验（`fi=0`, `mid`, `end` 以及任一事件帧）`video_meta.json` 中每个 panel 的 `step, t_s, s_T/x, wall_loads_N` 与对应 `runs/<run_dir>/raw.csv.gz` 最接近时间戳行严格一致（数值差 `<= 1e-3`，考虑四舍五入） |
| | `C5_TMP_CLEANED` | 断言 `/dev/shm/r35_vid_tmp` 不存在，无残留临时帧 |
| **指标结构完整性** | `D1_CORE_METRICS_SCHEMA` | 爬墙 `summary.json` 必含四档（`gt0p0 / gt0p1 / gt0p2 / gt0p5`）的最长连续与总累计时长、`ds_base_m / ds_com_m / dz_com_m`、`max_climb_height`、`pct_no_ground_contact`、`pct_no_nonwheel_contact`；越障 `summary.json` 必含 `x_goal_m / goal_ok / max_roll_deg / max_pitch_deg / no_flip / nonwheel_events / t_goal_s / peak_motor_A / peak_esc_A / min_flight_V / min_ground_V` |

### 5.2 仅记录不拦截项（`RECORD_ONLY`，永不置失败）

`verify_r35.py` 将以下内容写入 `audit_report.json["observed_only"]` 并打印到摘要表中，不计入退出码：
- `strict_10s_pass`（严口径 10 s 结果）
- `peak_head_err_deg`、`peak_roll_err_deg`（与历史 `5°` 的差值）
- `max_rollback_m`、`v_early/v_mid/v_late`、`late_mid_ratio`
- `motor_gt_65A_warning`、`esc_conservative_warning`
- `df_avail_gib`（与历史 `26 GiB` 的对照）
- `oracle` 标记（仅提示，不拦截，但必须诚实披露）
- `video_total_with_meta_mib`（两视频 + `video_meta.json` 总体积）

### 5.3 执行建议与退出码约定

- `0`：全部 `R1–R7` 与 `A1–D1` 红线断言 PASS（附完整核心判定指标与观测指标报告）。
- `1`：至少一项红线断言 FAIL（在 stdout 与 `audit_report.json["failed_assertions"]` 逐条列出证据，严禁静默放行）。
- 建议附加 `--self-check-only` 模式，仅做基准哈希、LLVM 与目录隔离检查（便于模拟运行前快速自检），以及默认完整验收模式。
