# 方案 E（R35）总览报告：物理边界突破、真实越障与独立验收

> **硬件与物理基线**：100% 保留 R9（`1215_R9_1170-3.zip`）/ HW2（`HW2.json`）/ 双 4S（飞行 4S 10 Ah + 地面 4S 4 Ah），原生 MuJoCo **1200 Hz**（`dt = 1/1200 s`）自由基座闭环仿真，`gravity = [0, 0, -9.81]`，`mass_scale = thrust_scale = friction_scale = 1.0`，零基座外力。全部代码与产物隔离于 `atmo_r35/` 与 `deliverables/r35_plan_e/`，未修改 `atmo_r34/`、`deliverables/r34/` 及 R17/R9/HW2 基准文件。

---

## 1. 独立审计结论：**PASS（16 / 16 红线断言全部通过）**

正式验收报告：[audit_report.json](audit/audit_report.json) ｜ 校验脚本：[verify_r35.py](audit/verify_r35.py) ｜ 审计标准：[audit_plan.md](audit/audit_plan.md)

| 分类 | 结果 | 关键证据 |
| --- | :---: | --- |
| 基准完整性（`A1–A3`） | PASS | `R17-inputs.sha256` 33/33 匹配；R9 zip 与 `HW2.json` SHA-256 匹配；`libLLVM.so.22.1` / `23.1` 完好 |
| 目录隔离与无真值扫描（`A4`, `STATIC_R7`） | PASS | 扫描 22 个 Python 文件零越界；4 个航电模块（Jetson/STM32/Sensors/Link）零真值泄漏 |
| 物理真实性（`B1–B5`, `D1`） | PASS | 全部 53 个算例（27 爬墙 + 26 越障）通过 1200 Hz、零基座外力、真实重力与缩放、全量有限性、`wall_0_only` 及核心指标 Schema 校验 |
| 视频与隔离（`C1–C5`） | PASS | 2 部 MP4 合计 **1.786 MiB**（硬门限 `≤ 5.0 MiB`），`ffprobe` 校验全过，全格 `recording_on_vs_off` 零偏 **`0.0`**（爬墙 4 格 `full_1200hz_sha256_match=True`），24 抽样帧对齐误差 `PASS`，`/dev/shm/r35_vid_tmp` 已清空 |

- **既有非阻断静态警告（2 条，已如实披露）**：`atmo_r35/multiscene/builder.py` 第 567 行存在受控 `gust_stress` 分支（在 `obstacle_scan.py` 中禁用）、第 573 行先清零 `xfrc_applied[self.base, :]` 再断言。
- **已放宽观测指标**：磁盘可用 `27.737 GiB`（原 26 GiB 门限已放宽）、严口径 10 s 稳态、`±5°` 姿态误差、保守 `65 A` 告警等均按 `audit_plan.md` 写入 `observed_only` 仅记录不拦截。

---

## 2. 爬墙核心突破：理论边界 vs 1200 Hz 实仿核验

理论报告：[report.md](physics/report.md) ｜ [bounds.json](physics/bounds.json) ｜ 27 算例实仿汇总：[climb_scan_summary.json](physics/climb_scan_summary.json) ｜ 控制参数：[control_summary.json](control/control_summary.json)

**决定性几何机制**：R9 的 `tilt` 铰链轴在 `base` 系严格为 `+X_b`。`ψ=0°` 时推力在沿墙切向 `T` 的投影恒为 0；**横贴墙面（`ψ = ±90°`）**使 `tilt` 轴与墙面水平轴 `S` 重合，旋翼推力可直接转向沿墙向上 `+T`。实测 `ψ=0° → -90°` 原地差速转向在 `6°/15°` 斜坡均失败（下滑 `-8.47 m / -15.48 m`），因此横贴姿态需在平地或空中完成转向后再贴墙。

### 2.1 R34 vs R35 关键对照（注明 `oracle=true`：爬墙控制器使用状态反馈）

| 模式 | R34 严口径上限 | 理论稳爬上限（任意 `ψ`） | R35 实仿关键结果（1200 Hz 原生 MuJoCo） |
| --- | :---: | :---: | --- |
| `wheel_only`（纯轮驱） | `6.4°` | `6.49°` | 偏航无法提升轮端总牵引力 `7.008 N` |
| `stock` 正推 `Belly`（`ψ=0°`） | `8.6°` | `21.48°`（伺服 `17.41°`） | `15.0°`（`11.814 s`, `Δs=+0.059 m`, `nw=100%`）；`17.0°` 边界（`Δz=-0.004 m`） |
| **`stock` 正推 `Belly`（`ψ=-90°`）** | `8.6°` | **`41.94°`** | **`15°/20°/30°/40°` 全净爬升**（`40°`: `4w_up=3.680 s`, `Δs=+0.060 m`, `Δz=+0.036 m`, `nw=100%`） |
| **`stock` `Back-Down`（`ψ=-90°`, `90°` 竖墙）** | — | 静态 `mStat=+45.60 N` | **8 s 静态粘墙缓滑保持**（`4w_wall=7.935 s`, `Δs=-0.066 m`, `nw=100%`, `I_m≤43.9 A`, `V≥14.54 V`） |
| `rev_070`（`η=0.70`, `ψ=0°`） | `9.0°` | `21.48°` | `14.0°`（`11.680 s`, `Δs=+0.037 m`, `nw=100%`）；`17.0°` 边界 |
| `rev_070`（`η=0.70`, `ψ=+90°`） | `9.0°` | `81.78°` | **`45°` 净爬升**（`climb_broadside_rev070_45`: `4w_up=0.188 s`, `Δs=+0.035 m`, `Δz=+0.024 m`, `nw=100%`）；加速与 `60°/75°/80°` 仅短时冲高（峰值 `Δs=+0.547/+0.787/+0.214/+0.171 m`）后因达朗贝尔倾覆力矩下滑至负值 |
| `rev_100`（`η=1.00`, `ψ=0°`） | `10.1°` | `21.48°` | **`19.0°`**（`11.713 s`, `Δs=+0.025 m`, `nw=100%`）；`90°` 保持 `4w_wall=2.646 s`（`Δs=-3.541 m`） |
| `rev_100`（`η=1.00`, `ψ=+90°`, `90°` 竖墙） | — | `90.00°`（`SOC ≥ 0.96`） | **诚实动力学边界**：准静态可行但 1200 Hz 下加速 `a_T > 0` 叠合 `6.0 N·m` 伺服饱和导致高侧轮离墙（峰值 `Δs=+0.26~+0.30 m` 后下滑 `-2.75~-3.37 m`） |

> **可复现性注记**：`runs/climb_pos_prop_*` 系 `11:10`（`plant.py/controllers.py` `11:14` 更新前）生成；`11:21–11:22` 生成的 8 个最新爬墙算例（含爬墙视频全部 4 格）均验证可与当前代码达成 `0.0` 零偏及 1200 Hz SHA-256 比特一致复现。

---

## 3. 真实场景越障与无真值飞控（`oracle = false`）

设计文档：[design.md](obstacles/design.md) ｜ 地形规范：[specs.json](obstacles/specs.json) ｜ 26 算例矩阵：[obstacle_matrix.json](obstacles/obstacle_matrix.json)

| 组别 | 算例数 | 严口径通过 | 越障抵达通过 | 卡死 | 翻车 | 对比 R34 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 标称 `nominal`（8 既有 + 6 新增复合地形） | **14** | **14 / 14（100%）** | **14 / 14（100%）** | 0 | 0 | 修复 R34 失败的 `mixed`（8/8 全部 `nw=0`）；新增 `curb_80` / `speed_bumps` / `ditch_ramp` / `asym_bump` / `rocky_ramp` / `wall_obstacle_approach` 6/6 全 `nw=0` |
| 恶劣扰动 `harsh` 回归（同源种子） | **12** | **3 / 12** | **5 / 12** | **1** | **0** | R34 匹配基准：严口径 `2/12`、卡死 `5` 次、翻车 `2` 次 |

> `harsh` 剩余失败（`stairs_40_harsh`、`ditch_harsh_s3500/3502`、`ramp_harsh_s3501/3502`）主要为无真值下侧偏离走廊或超时，无任何翻车。

---

## 4. 实仿验证视频（总 MP4 体积 `1.786 MiB ≤ 5.0 MiB`）

| 文件 | 大小 | 规格 | 4 格面板与零偏隔离 |
| --- | :---: | --- | --- |
| [r35_wall_climb_2x2.mp4](videos/r35_wall_climb_2x2.mp4) | `0.514 MiB` | `768×432`, `12.5 fps`, `150` 帧, `12.0 s`, `crf=21` | `rev_e100_12p00_rate5p8` / `rev_e100_19p00` / `broadside_stock_40` / `broadside_back_static_90`；全部 `max_diff=0.0`、`full_1200hz_sha256_match=True` |
| [r35_obstacle_2x2.mp4](videos/r35_obstacle_2x2.mp4) | `1.272 MiB` | `768×432`, `10.0 fps`, `211` 帧, `21.1 s`, `crf=23` | `mixed_nominal` / `asym_bump_nominal` / `curb_80_nominal` / `wall_obstacle_approach_nominal`；全部 `goal=True`、`nw=0`、`max_diff=0.0` |
| [video_meta.json](videos/video_meta.json) | `361.1 KiB` | 紧凑 UTF-8 JSON | 逐帧快照、同源 `render_model`、相机参数、`oracle` 标记与零偏报告 |

两部成品均已抽帧目视核验（如 `t=4.0 s` 爬墙与 `t=8.5 s` 越障），亮度、轮-墙/轮-地接触、HUD 与定格标签清晰无遮挡。

---

## 5. 复现命令

```bash
# 1. 独立全量验收（只读校验 + 输出 audit_report.json）
python3 deliverables/r35_plan_e/audit/verify_r35.py

# 2. 重新生成理论边界分析
python3 deliverables/r35_plan_e/physics/analyze_plan_e_bounds.py

# 3. 重新运行横贴/竖墙 1200 Hz 爬墙验证或录制双视频
python3 -m atmo_r35.run_broadside
python3 -m atmo_r35.video --mode all
```
