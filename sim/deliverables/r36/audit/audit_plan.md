# R36 独立验收审计标准与分级红线方案

- **审计角色**：R36 独立验收审计师（`r36-audit`，独立于研发与录制）
- **工作根目录**：`/home/zy/data/zy-data/学校/课设`
- **审计输出隔离目录**：`deliverables/r36/audit/`（严禁修改 `atmo_r36/` 业务代码、`atmo_r35/`、`deliverables/r35_plan_e/`、`atmo_r34/`、`deliverables/r34/` 及 R17/R9/HW2 基准）
- **生成日期**：2026-12-28
- **适用平台与物理基线**：R9（`1215_R9_1170-3.zip`）/ HW2（`HW2-X3520-880KV-4S-G1170-v1`）/ 双 4S（飞行 4S 10 Ah + 地面 4S 4 Ah），真实 MuJoCo **1200 Hz**（`dt_sub = 1/1200 s`）自由基座闭环物理。

---

## 1. 分级判定原则

R36 验收采用**四态判定 + 非阻塞观测**体系：

| 状态 | 含义 | 是否阻断验收退出码 |
| --- | --- | --- |
| `PASS` | 完全满足硬性红线或完整性断言，证据链完整 | 否 |
| `FAIL` | 违反真实性红线、存在数据泄漏/作弊/篡改、或关键交付缺失/损坏 | **是**（退出码 `1`） |
| `WARN` | 非一票否决的工程规范瑕疵、可疑但待人工复核项、或未达推荐软目标 | 否（须在审计报告中显式披露） |
| `observed_only` | 客观性能观测与历史对照指标（只记录、不拦截） | 否 |

> **退出码约定**：
> - `0`：全部 `HARD_FAIL` 断言未出现 `FAIL`（允许存在已显式披露的 `WARN` / `observed_only`）。
> - `1`：至少一项断言为 `FAIL`（在 stdout 与 `audit_report.json["failed_assertions"]` 逐条列出证据，严禁静默放行）。

---

## 2. 基准哈希与受保护历史目录快照

以下哈希源自已通过 R35 独立审计的 [audit_report.json](../../r35_plan_e/audit/audit_report.json)，R36 全程不得变更：

| 基准项 | 路径 | 期望 SHA-256 / 规模 |
| --- | --- | --- |
| R17 输入清单（33 项） | `docs/forge/evidence/R17-inputs.sha256` | `sha256sum -c --quiet` 退出码 `0`（33/33 全匹配） |
| R9 机械模型包 | `deliverables/r9/props/1215_R9_1170-3.zip` | `bfaa24bc56ca75897585894bbce0ac5cf8f72619150823f7f4adcb0209ee8537` |
| HW2 电气/质量配置 | `deliverables/r11/hw2/physics/HW2.json` | `e5213b57af53d8ff954bd97c4c6d0ff7f026f6e843517c5b3c31e74f5327b2bb` |
| LLVM 动态库 22.1 | `envs/gz/lib/libLLVM.so.22.1` | 存在且 `> 100 MiB`（基线 186.86 MiB） |
| LLVM 动态库 23.1 | `envs/gz/lib/libLLVM.so.23.1` | 存在且 `> 100 MiB`（基线 187.95 MiB） |

受保护历史只读目录（第一阶段 `--mode precheck` 时生成全量文件 SHA-256 快照 `deliverables/r36/audit/baseline_protected_snapshot.json`，第二阶段 `--mode full` 逐文件比对新增/删除/修改）：
- `atmo_r35/`（排除 `__pycache__`）
- `deliverables/r35_plan_e/`（排除 `__pycache__`）
- `atmo_r34/`（排除 `__pycache__`）
- `deliverables/r34/`（排除 `__pycache__`）

---

## 3. A 组：基准完整性与隔离红线

| 断言 ID | 级别 | 判定准则 | 证据 / 检查方法 |
| --- | --- | --- | --- |
| `A1_R17_SHA` | `HARD_FAIL` | `docs/forge/evidence/R17-inputs.sha256` 全量 33/33 匹配 | `sha256sum -c --quiet` |
| `A2_R9_HW2_SHA` | `HARD_FAIL` | R9 zip 与 `HW2.json` SHA-256 严格等于上表期望值 | `hashlib.sha256` 分块实时重算 |
| `A3_LLVM_INTACT` | `HARD_FAIL` | `envs/gz/lib/libLLVM.so.22.1` 与 `23.1` 均存在且大小 `> 100 MiB` | 文件存在性与 `stat().st_size` |
| `A4_DIR_ISOLATION` | `HARD_FAIL` | ① 与第一阶段 `baseline_protected_snapshot.json` 逐文件对比，`atmo_r35/`、`deliverables/r35_plan_e/`、`atmo_r34/`、`deliverables/r34/` **零新增、零删除、零内容修改**；② `deliverables/r36/` 下无指向外部的 symlink 逃逸；③ 静态扫描 `atmo_r36/` 与 `deliverables/r36/` 的 Python 脚本不含写受保护目录或删除 `libLLVM` 的操作；④ 检查 `/home/zy/.venvs/r36_rl`（如存在）为独立 venv（`pyvenv.cfg` 有效）且未破坏系统/conda 关键库（`mujoco`, `numpy`, `scipy` 可正常导入、无损坏记录） | SHA-256 快照 Diff + AST 扫描 + venv 环境核查 |
| `A5_NO_CROSS_LEAK_STATIC` | `HARD_FAIL` + `WARN` | 静态 AST 扫描 `atmo_r36/dyn_avoid/` 与 `atmo_r36/rl_harsh/`：<br>① **规划器/航电隔离（HARD_FAIL）**：`planners.py` / 航电控制节点严禁直接访问 MuJoCo 真值 `data.qpos`, `data.qvel`, `data.qacc`, `data.xpos`, `data.cvel`, `data.xmat`, `data.xfrc_applied`, `data.qfrc_applied`, `data.contact`, `data.ncon` 及隐藏环境真值（风场、摩擦系数、障碍真值轨迹等）；<br>② **感知模块审查（WARN / observed_only）**：允许 `sensors.py` / `perception.py` 等使用 `mj_ray` / `mj_multiRay` / 深度投影，但必须核验并记录噪声、FOV、最大量程/限距逻辑（缺失则发 `WARN`），且传感器输出结构严禁暴露真值字段；<br>③ **RL 零真值观测（HARD_FAIL）**：扫描 `rl_harsh/env.py`（观测构造函数）及 `train.py` / 策略推理模块，严禁将隐藏扰动（`mass_scale`, `thrust_scale`, `friction_scale`, `flight_r_ohm`, `*_soc_init`, `wind`/`gust` 真值）或真值状态（`qpos`, `qvel`, `xpos`, `cvel`, `xmat`, `contact`, `wall_load` 等）塞入策略观测；<br>④ **测试种子防泄漏（HARD_FAIL）**：扫描 `rl_harsh/*.py` 提取训练种子池常量/范围（排除明确命名的 `held_out` / `test` / `eval` / `r35` 常量），严禁与 `{3500, 3501, 3502}` 相交；<br>⑤ **零基座外力静态扫描（HARD_FAIL / WARN）**：`atmo_r36/` 禁止非法的 `qfrc_applied` / `xfrc_applied[base]` 写入（受控风扰分支仅记 `WARN` 并须在运行态核验）。 | Python AST 静态分析 |

> 说明：在第一阶段 `--mode precheck` 时，若 `atmo_r36/dyn_avoid/` 或 `atmo_r36/rl_harsh/` 尚无业务 `.py` 文件，`A5_NO_CROSS_LEAK_STATIC` 会记录为 `PASS (0 files, pending Phase 2)` 并标记 `observed_only.phase1_pending_modules`；第二阶段 `--mode full` 时若业务代码仍为空则必须判 `FAIL`。

---

## 4. B 组：1200 Hz 物理真实性与运行完整性

| 断言 ID | 级别 | 判定准则 | 证据 / 检查方法 |
| --- | --- | --- | --- |
| `B1_TRACK_A_PHYSICS` | `HARD_FAIL` | 扫描 `deliverables/r36/dyn_avoid/runs/*/summary.json` 及全部 `raw.csv.gz`：<br>- 至少存在有效算例目录；<br>- 每个算例满足 `physics_hz == 1200`、`abs(dt_sub - 1/1200) < 1e-12`、`gravity == [0, 0, -9.81]`（允许字段名 `gravity_vec` 或 `gravity`）、`gravity_proxy is False`（若存在）、`mass_scale == thrust_scale == friction_scale == 1.0`、`max_base_xfrc == 0.0`（兼容 `max_abs_xfrc_base`）且 `max_abs_qfrc_applied == 0.0`（若存在）、`all_finite == true`（严格 JSON 拒 NaN/Inf + `raw.csv.gz` 全量有限性扫描 + `t_s` 严格单调递增）、`oracle == false`；<br>- 核验核心指标 Schema（如场景/策略/碰撞/是否抵达目标/安全距离/耗时/电气指标）完整且 `raw.csv.gz` 存在非空；若存在顶层汇总 JSON（如 `matrix.json` / `benchmark_summary.json` / `summary.json`），核验其算例数/指标与各 run 汇总一致。 | 逐算例 JSON + `raw.csv.gz` 校验 |
| `B2_TRACK_B_PHYSICS` | `HARD_FAIL` | 扫描 `deliverables/r36/rl_harsh/runs/*/summary.json` 及全部 `raw.csv.gz`：<br>- 同 B1 严格校验 1200 Hz、`dt_sub ≈ 1/1200`、真实重力 `[0, 0, -9.81]`、`gravity_proxy == false`、零基座外力、`all_finite == true`、`oracle == false`、`raw.csv.gz` 全量有限性与单调性；<br>- **缩放一致性校验（核心防作弊）**：<br>  - 若 `level == "nominal"` 或未标 `harsh`：严格断言 `mass_scale == thrust_scale == friction_scale == 1.0`；<br>  - 若 `level == "harsh"`（R35 held-out 域随机化算例）：**严禁篡改或放水**，其 `mass_scale`, `thrust_scale`, `friction_scale`（以及存在时的 `flight_soc_init`, `ground_soc_init`, `flight_r_ohm`, `x_goal_m`, `timeout_s`, `derived_seed`）必须与 R35 对应基准 `deliverables/r35_plan_e/runs/obs_<scene>_harsh_s<seed>/summary.json` 严格一致（容差 `<= 1e-6`）；<br>- **Held-out 12 算例覆盖校验**：必须覆盖全部 12 个 R35 harsh held-out 场景×种子组合（`{ditch, mixed, ramp, stairs_40} × {3500, 3501, 3502}`），且至少有对应 RL 方法结果完整落盘。 | 逐算例 JSON + `raw.csv.gz` + R35 基准交叉比对 |
| `B3_RL_ARTIFACTS` | `HARD_FAIL` | 检查 `deliverables/r36/rl_harsh/`：<br>- 存在真实训练产出的模型权重 `.zip`（非空，可被 `zipfile` 校验为有效压缩包且包含权重/参数文件）；<br>- 存在真实训练日志 `training_log.csv`（或等效 CSV/JSON 曲线记录）：行数充足（至少 `> 5` 行），步数/episode 单调增长，reward 存在真实波动（**非全常数硬编码**），全数值有限；<br>- 存在学习曲线图（`.png`/`.jpg`/`.svg` 非空图片）；<br>- 存在 `r35_raw` vs `hysteresis_tuned` vs `rl` 三方同源对比数据（JSON/CSV 或 `runs/` 目录分组可核验）。 | 文件/ZIP/CSV 真实性校验 |
| `B4_RESEARCH_VERIFIED` | `HARD_FAIL` + `WARN` | 检查 `deliverables/r36/research/research_report.md` 与 `sources.json`：<br>- 两者均存在且非空，JSON 严格合法；<br>- 统计 `sources.json` 的 URL 完整性（均含 `http://` 或 `https://`）、`verified_via_search` 计数（若全部为 false/0 则发 `FAIL`；部分未核验发 `WARN`）；<br>- 覆盖**动态避障**与**抗横跳 RL** 两大核心主题关键词。 | 文件与结构统计检查 |

### 附：R35 Held-out 12 算例基准清单（供 `B2_TRACK_B_PHYSICS` 交叉核对）

| R35 基准算例 | `scene` | `seed` | `x_goal_m` | `mass_scale` | `thrust_scale` | `friction_scale` | R35 `goal_ok` | R35 `strict_pass` | R35 `nw` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `obs_ditch_harsh_s3500` | `ditch` | `3500` | `9.8` | `1.0378` | `0.9568` | `0.9539` | `False` | `False` | `0` |
| `obs_ditch_harsh_s3501` | `ditch` | `3501` | `9.8` | `1.0053` | `0.9682` | `0.9324` | `True` | `True` | `0` |
| `obs_ditch_harsh_s3502` | `ditch` | `3502` | `9.8` | `1.0245` | `1.0140` | `0.7812` | `False` | `False` | `0` |
| `obs_mixed_harsh_s3500` | `mixed` | `3500` | `10.3` | `1.0015` | `0.9502` | `0.7869` | `True` | `False` | `30` |
| `obs_mixed_harsh_s3501` | `mixed` | `3501` | `10.3` | `0.9827` | `0.9100` | `0.9295` | `True` | `True` | `0` |
| `obs_mixed_harsh_s3502` | `mixed` | `3502` | `10.3` | `0.9922` | `0.9935` | `1.1033` | `True` | `True` | `0` |
| `obs_ramp_harsh_s3500` | `ramp` | `3500` | `10.6` | `1.0243` | `1.0475` | `0.9324` | `True` | `False` | `1` |
| `obs_ramp_harsh_s3501` | `ramp` | `3501` | `10.6` | `1.0608` | `0.9482` | `1.0305` | `False` | `False` | `0` |
| `obs_ramp_harsh_s3502` | `ramp` | `3502` | `10.6` | `1.0307` | `0.9422` | `0.8783` | `False` | `False` | `0` |
| `obs_stairs_40_harsh_s3500` | `stairs_40` | `3500` | `6.6` | `0.9394` | `1.0181` | `0.8506` | `False` | `False` | `0` |
| `obs_stairs_40_harsh_s3501` | `stairs_40` | `3501` | `6.6` | `0.9327` | `0.9209` | `0.8187` | `False` | `False` | `0` |
| `obs_stairs_40_harsh_s3502` | `stairs_40` | `3502` | `6.6` | `0.9460` | `0.9361` | `0.9866` | `False` | `False` | `0` |

> R35 原版汇总：`goal_ok = 5/12`，`traversal_pass = 5/12`，`strict_pass = 3/12`。精确浮点值校验时直接从 `deliverables/r35_plan_e/runs/<r35_run>/summary.json` 实时读取。

---

## 5. C 组：双 2×2 视频与零偏隔离

| 断言 ID | 级别 | 判定准则 | 证据 / 检查方法 |
| --- | --- | --- | --- |
| `C1_VIDEO_FILES_FFPROBE` | `HARD_FAIL` + `WARN` | 检查 `deliverables/r36/videos/` 下的 **2 部 `2×2` MP4 视频**：<br>- 文件数 `== 2`（如超过或不足 2 部发 `FAIL` 或按元数据检查）；<br>- **硬体积门限**：单部 `≤ 5.0 MiB`，两部合计 `≤ 10.0 MiB`（推荐软目标：合计 `≤ 5.0 MiB`，超出但 `≤ 10.0 MiB` 时记 `observed_only` + `WARN`）；<br>- `ffprobe` 校验：均为 `codec_name == "h264"`、`pix_fmt == "yuv420p"`、有效宽高与正帧率、`nb_frames`/`nb_read_frames > 0`、`duration > 0`；<br>- 若存在 `video_meta.json`，额外校验 `video_bytes`、`video_sha256`、`total_frames`、`fps_rational` 与 `ffprobe` 实测严格一致。 | `ffprobe` + SHA-256 + 体积检查 |
| `C2_VIDEO_ZERO_BIAS` | `HARD_FAIL` + `WARN` | 检查 `deliverables/r36/videos/` 的视频录制元数据/报告（`video_meta.json` 或 `recording_report.json` 等）中的 `recording_on_vs_off` / `recording_on_vs_off_zero_diff`：<br>- 须明确记录关键物理指标差异 `max_abs_diff`（目标 `0.0`，硬红线 `< 1e-12`）；<br>- 若报告缺失 `recording_on_vs_off` 校验记录，发 `WARN`（须在最终说明中明确披露无法自动证实零偏）；若明确记录误差 `>= 1e-12` 或 `pass == False`，判 `FAIL`。 | 元数据解析与断言 |
| `C3_VIDEO_FRAMES_SHM_CLEAN` | `HARD_FAIL` | ① 检查 `deliverables/r36/videos/` 下存在抽帧核验产物（如 `frames/`、`qc_frames/` 或根目录下的抽帧 PNG/JPG 图片 ≥ 2 张，非空）；<br>② 检查 `/dev/shm/r36_vid_tmp` **不存在**（无残留临时帧）。 | 文件系统检查 |

---

## 6. D 组：诚实性与短板披露检查

| 断言 ID | 级别 | 判定准则 | 证据 / 检查方法 |
| --- | --- | --- | --- |
| `D1_DYN_AVOID_HONESTY` | `HARD_FAIL` + `WARN` | 检查 `deliverables/r36/dyn_avoid/report.md` 存在且非空，核查是否如实披露失败算例、碰撞/超时、算法局限或物理短板；若 `runs/` 中存在 `goal_ok == false` / `pass == false` / `collision == true` / `nonwheel_events > 0` 的算例而报告完全未提及“失败/短板/局限/碰撞/未通过”等诚实性内容，判 `FAIL` 或 `WARN`。 | 报告关键词与 `runs/` 真实统计交叉检查 |
| `D2_RL_HARSH_HONESTY` | `HARD_FAIL` + `WARN` | 检查 `deliverables/r36/rl_harsh/report.md` 存在且非空，核查是否包含 `r35_raw`、`hysteresis`（手工滞环）与 `rl` 的同源对比，并如实披露失败算例、短板与 RL 的真实增益（包括有限增益或退化项，不夸大隐瞒）。 | 报告关键词与 `runs/` 真实统计交叉检查 |

---

## 7. `observed_only` 非阻塞观测记录清单

以下信息一律写入 `audit_report.json["observed_only"]`，永不触发退出码 `1`：
- 根分区可用磁盘空间 `df_avail_gib` 与 `/dev/shm` 可用空间 `shm_avail_gib`
- `r36_rl` venv 关键包版本与隔离信息
- Track A 感知模块 (`sensors.py` / `perception.py`) 检测到的噪声、FOV、限距/量程实现特征
- Track A / Track B 各算例核心性能汇总（成功率、碰撞率、横跳次数、耗时、峰值电流、最低电压）
- `r35_raw` vs `hysteresis_tuned` vs `rl` 三方 held-out 12 算例实测增益对比表
- 双视频体积（含与不含 `video_meta.json`）、码率、分辨率、时长、帧率明细
- `research` 来源总量、`verified_via_search` 比例及域名分布
- 第一阶段待验收占位说明（仅 `precheck` 模式）

---

## 8. `verify_r36.py` 执行模式

```bash
# 第一阶段：基准完整性、受保护目录快照记录与现有代码静态检查
python3 deliverables/r36/audit/verify_r36.py --mode precheck

# 第二阶段：全量独立验收（输出 deliverables/r36/audit/audit_report.json）
python3 deliverables/r36/audit/verify_r36.py --mode full
```

- `--mode precheck` 默认保存/刷新 `deliverables/r36/audit/baseline_protected_snapshot.json`（仅在尚不存在时生成，避免误覆盖；显式传 `--save-baseline` 可强制重写）与 `precheck_report.json`。
- `--mode full` 读取 `baseline_protected_snapshot.json` 严格比对历史目录是否零修改，跑完 A/B/C/D 全部断言并输出 `audit_report.json`。
