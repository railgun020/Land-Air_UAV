# R36 双 `2×2` 原生 MuJoCo 实仿验证视频摘要

- 生成时间：`2026-12-28`
- 录制脚本：[record_r36_videos.py](record_r36_videos.py)（严格串行逐格渲染，单 `MjModel` 常驻 + `gc.collect()` 释放，强制单线程 BLAS/OMP，直管 `ffmpeg rawvideo` + `xstack` 拼合）
- 零偏核验脚本：[verify_zero_bias_track_b.py](verify_zero_bias_track_b.py)（Track A 使用 `--mode zero_bias_a`）
- 结构化元数据与审计报告：[video_report.json](video_report.json)
- 隔离与只读声明：未修改 `atmo_r35/`、`deliverables/r35_plan_e/`、`atmo_r34/`、`deliverables/r34/` 或任何业务仿真代码；临时目录 `/dev/shm/r36_vid_tmp` 已在 `try/finally` 中彻底删除并验证不存在。

---

## 1. 两部视频 `ffprobe` 与体积总览

| 视频 | 文件 | 分辨率 | 帧率 | 总帧数 | 时长 | 编码/像素格式 | 码率 | 体积 | CRF | 渲染耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Track A** | [r36_track_a_dyn_avoid_2x2.mp4](r36_track_a_dyn_avoid_2x2.mp4) | `1280×720` | `15/1` | `208` | `13.87 s` | `h264 / yuv420p` (`+faststart`) | `524.4 kbps` | `0.867 MiB` (`908,900 B`) | `26` | `16.41 s` |
| **Track B** | [r36_track_b_rl_harsh_2x2.mp4](r36_track_b_rl_harsh_2x2.mp4) | `1280×720` | `15/1` | `369` | `24.60 s` | `h264 / yuv420p` (`+faststart`) | `855.7 kbps` | `2.510 MiB` (`2,631,385 B`) | `26` | `16.89 s` |
| **合计** | 2 部 `2×2` MP4 | — | `15 fps` | `577` | — | — | — | **`3.376 MiB`** | — | **`34.88 s`** |

- 硬门限（单部 `≤ 5.0 MiB`，合计 `≤ 10.0 MiB`）：**PASS**
- 最严软目标（合计 `≤ 5.0 MiB`）：**PASS**（`3.376 MiB`，余量 `1.624 MiB`）
- `/dev/shm/r36_vid_tmp` 清理状态：**`SHM_CLEAN=OK`（已删除，无残留）**

---

## 2. 视频编排与同源数据清单

### 2.1 Track A：`corridor_weave`（`nominal`, `s3600`）动态交错

采用 `atmo_r36.dyn_avoid.run_eval` 的 `load_case_trajectory` / `apply_replay_frame` 同源回放（仅将近侧墙 `corridor_wall_0` 设为半透明视觉玻璃以防遮挡，并加纯视觉终点绿柱 `contype=0 conaffinity=0`；零物理/几何改动）。视角 `azimuth=+34°`, `elevation=-28°`（起飞后平滑拉至 `-21°`）。

| 格位 | 算例 ID | 结果 | 关键指标 |
| --- | --- | --- | --- |
| 左上 | `corridor_weave__nominal__baseline_stop_wait__s3600` | `COLLISION` | `clr_min=-0.075 m`, `t_end=10.10 s` |
| 右上 | `corridor_weave__nominal__orca_vel__s3600` | `COLLISION` | `clr_min=-0.186 m`, `t_end=6.31 s` |
| 左下 | `corridor_weave__nominal__cbf_pred__s3600` | `COLLISION` | `clr_min=-0.026 m`, `t_end=10.48 s` |
| 右下 | `corridor_weave__nominal__amphib_over_cbf__s3600` | **`PASS`** | **`clr_min=+0.120 m`, `t_goal=12.88 s`, `z_max=2.06 m`** |

### 2.2 Track B：`ditch_harsh_s3500` 四层演进对比

使用同 `seed=3500`、`scene="ditch"`、`level="harsh"` 调用 `atmo_r35.multiscene.builder.build_multiscene_xml`（`xml_sha256` 严格一致 `cffdbc09...`），逐帧还原 `raw.csv.gz`（300 Hz）的 `(x, y, z)`、ZYX 欧拉角转四元数与平均倾转角 `alpha_avg_deg`，并叠加纯视觉 `1 m` 刻度、`±1.5 m` 走廊红线、沟沿黄条与 `x=9.8 m` 终点绿门。视角 `azimuth=+56°`, `elevation=-23°`（偏出时 `-27°`）。

| 格位 | 方法 | 结果 | 切换 `sw` | 最大 `|y|` | 最大 `yaw` | 非轮接触 `nw` | `t_end` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 左上 | `r35_raw` | `FAIL: lateral_departure` | `20` | `3.50 m` | `90.3°` | `0` | `24.00 s` |
| 右上 | `hysteresis_tuned` | `FAIL: stalled` | `10` | `1.15 m` | `87.5°` | `2` | `24.00 s` |
| 左下 | `smoothbus_fsm` | **`PASS`** | `7` | `0.24 m` | `59.6°` | `0` | `16.60 s` |
| 右下 | `residual_ppo` | **`PASS`** | `7` | `0.22 m` | `59.3°` | `0` | `17.50 s` |

---

## 3. 闭环零偏校验（`recording_on_vs_off`）

| 轨道 | 校验算例 | 比对项 | `max_abs_diff` | 判定 |
| --- | --- | --- | --- | --- |
| Track A | `corridor_weave__nominal__amphib_over_cbf__s3600` | 重跑无录制 vs 落盘 `summary.json`（10 项指标） | **`0.0`** | **EXACT MATCH** |
| Track B | `residual_ppo / ditch_harsh_s3500` | 重跑 `save_raw=True` vs `save_raw=False` vs 落盘 `summary.json`（14 项指标） | **`0.0`** | **EXACT MATCH** |

---

## 4. 抽帧目视核验结论

抽帧保存于 `deliverables/r36/videos/frames/`（各 4 张 `1280×720` 单帧 PNG + 1 张 `2×2` 总览 contact sheet）：
- Track A：[track_a_contact_sheet_2x2.png](frames/track_a_contact_sheet_2x2.png)（`00.28s`, `04.99s`, `08.87s`, `13.66s`）
- Track B：[track_b_contact_sheet_2x2.png](frames/track_b_contact_sheet_2x2.png)（`00.49s`, `06.89s`, `14.27s`, `24.23s`）

目视检查结论（经读图工具核验）：
1. **无黑帧/花屏/残影**，两部视频 4 格均严格对齐，色彩层次分明，地面飞行阴影清晰自然；
2. **Track A 经视角修正后零遮挡**：半透明近墙使 3 组纯地面算法避障与碰撞点清晰可见，`t=4.99 s` 下 `amphib_over_cbf` 跃至 `z=2.03 m` 越顶通过动态瓶颈的画面直观震撼，`t=13.66 s` 四格终态徽章齐备；
3. **Track B 地形/轮位/走廊边界对齐准确**：`r35_raw` 甩出红线 `|y|=3.50 m`、`hysteresis_tuned` 横卡坡脚、`smoothbus_fsm` 与 `residual_ppo` 飞跃 `1.2 m` 深沟穿过绿门一眼可见；
4. **HUD 排版清晰无溢出**：首轮检查发现终态横幅宽度略短（`yaw=...deg` 超出圆角框），已改为 `d.textlength(...)` 精确计算宽度并重渲复核通过。
