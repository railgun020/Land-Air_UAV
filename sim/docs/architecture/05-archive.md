# 05｜ATMO 旧件档案与基线校勘

[返回中枢](../program-notebook.md) · [原笔记全文](../forge/evidence/C-verify/notebook.before.md) · [核实包与逐行出处](../forge/evidence/C-verify/2026-12-19-archive.md) · [路径和指纹索引](../forge/evidence/C-verify/index.tsv)

**2026-12-19，上海时间，仅仿真。** 先按相对路径和 SHA256 识别文件，再问模型版本与运行 ID 是否一致。下文日期是记录日期，不按 mtime 给实验排序。流头只说明现存文件的编码信息；同名、同长、可回放都不能补足同次日志。

## 哪些结论不能沿用

| 记录（2026 年） | 当时的说法 | 本次取舍 |
|---|---|---|
| [README:6–52](../../README.md#L6)，无署期 | 记录了 ODE 和 MuJoCo；未通的是[官方 Gazebo:43](../../README.md#L43)；25° 位移 2.41 m | [01:42](01-split-model-and-control.md#L42)另记 2.70 m，不平均、不择优。保留 ref，不沿用删除建议。 |
| [10-21 控制器、飞行与 iris](../forge/evidence/C-verify/notebook.before.md#L114) | ROS2 控制器求解、MuJoCo 四臂连续任务、iris 软件在环各有记录 | 三者不是同一闭环。[交接:175–198](../../HANDOVER.md#L175) 的 36.5 s 任务含刹车；1080p30 行为片是两章合辑（61.833333 s，1855 帧），不是单次连续任务。 |
| [10-27 静态比较](04-model-consistency.md#L5) | 四臂 split 从 5.728 kg 改为 5.488 kg（不含 IMU），[静态检查记为 PASS（04:20）](04-model-consistency.md#L20) | [原笔记:73](../forge/evidence/C-verify/notebook.before.md#L73) 明示旧轨迹在修正前。旧 NPZ、图表、坡度与接触指标、飞行数值及影片均不能配当前 XML 作动态结论。 |
| [10-21 末段](../forge/evidence/C-verify/notebook.before.md#L135) 与 [交接:197](../../HANDOVER.md#L197) 对照 [10-27 专题 03](03-px4-gazebo-baseline.md#L18) 和 [后记:31](../forge/evidence/C-verify/notebook.before.md#L31) | 从 m4 未接入到 10021 固定臂悬停记录 | iris 不是 m4。iris_chase_flight.mp4 旧称 65.6 s，现为 81.5 s；不凭片名认定批次。 |
| [10-28 交接](../../HANDOVER_NEXT.md#L11) 与 [原笔记:32](../forge/evidence/C-verify/notebook.before.md#L32) | 两臂 morph 地面展开、悬停发散、无片；笔记同段又称已完成 | [现存片](../../gazebo_sim/out/m4_morph_demo.mp4) 7.4 s、37 帧，不裁定哪次成功。交接中的不运行 MuJoCo 是当时的任务限制。 |
| [10-29 追加:53–56](../forge/evidence/C-verify/notebook.before.md#L53) | land、takeoff、合辑一说 14.5、9、36.75 s，前两段另记 12.5、10 s | 现存流头如下；四臂变体不能替固定臂或两臂 morph 背书。刹车再展开不能证明带速起飞。 |

| Gazebo 720p 归档片 | 旧文标注构型 | 秒 / 帧 |
|---|---|---:|
| [land_drive](../../gazebo_sim/out/atmo_land_drive.mp4) | m4_split2 | 12.5 / 50 |
| [drive_takeoff](../../gazebo_sim/out/atmo_drive_takeoff.mp4) | m4_split2 | 10 / 25 |
| [slope_wair](../../gazebo_sim/out/atmo_slope_wair.mp4) | m4_split | 13.25 / 53 |
| [seamless_modes_demo](../../gazebo_sim/out/atmo_seamless_modes_demo.mp4) | 合辑，非单构型证明 | 35.75 / 128 |

另有独立的位置污染风险：[交接:186](../../HANDOVER.md#L186) 所指 `mujoco_sim/out/videos/{landing,takeoff,slope,split}.mp4` 四段 640×480 旧片，free-joint 四元数地址少偏移 3，归一化误缩放位置。此判定不扩大到 view_split_demo；修地址也不能恢复改质量前轨迹的效力。

## 旧入口辨认（不要原地运行）

| 层 | 入口与产物 | 证据边界 |
|---|---|---|
| ODE | [run_all:6–8](../../sim/run_all.sh#L6) 用 PATH 的 python3 跑 GE on/off，再 plot_compare | 离线对比，不是录片或 MuJoCo 指标。 |
| 两臂 | [build_atmo:82–83](../../mujoco_sim/build_atmo.py#L82) 写 atmo.xml 与 25° atmo_slope.xml | 非四独立臂。 |
| 四臂 | [build_split:139–147](../../mujoco_sim/build_split.py#L139) 写 atmo_split.xml 和默认 25° 的 atmo_split_slope.xml；`--slopes` 指定多坡 | [run_all:9–16](../../mujoco_sim/run_all.sh#L9) 只串 takeoff、landing both、slope、split 与绘图，不含完整飞行或录片。 |
| 展示 | `demo_flight_split.py --save-qpos` 与 `demo_split.py` 分别写 `mujoco_sim/out/demo_flight.npz`、`demo_split.npz`；[record_showcase:509–578](../../mujoco_sim/record_showcase.py#L509) 读轨迹和 atmo_showcase_slope.xml，加入片头、章节卡和片尾 | 重采样回放，不是物理重算。完整分支固定输出、使用 `-y`，`--out` 不能保护旧片；预览和单章也写旧树。 |
| PX4 | [run_m4_sitl](../../px4_sitl/run_m4_sitl.sh) 与 [offboard_hold](../../px4_sitl/offboard_hold.py) 对应固定臂；[位置表](../../px4_sitl/out/offboard_hold.csv) 177 点，t≈0.00027–5.99974 s，z≈1.49728–1.55688 m | 只有 t,x,y,z，不能证明构型、轮驱、变形、着陆后解除武装或与录像同次。 |

两个 run_all 均切到脚本目录、写 out，只设 `set -e` 而未自行启用 pipefail。MuJoCo 还抑制 stderr、绘图允许失败；末尾 OK 不能作验收。不要用硬链接副本试跑。

## 只读复验

在项目根用 Bash 执行。旧绝对根和当前根在原机同为 `66317:1862443`；[根片](../../ATMO_behavior_demo_1080p.mp4) 和 [目录片](../../mujoco_sim/out/videos/atmo_behavior_demo.mp4) 同为 `66317:2797140`，是硬链接而非两份备份，改写任一处会影响另一处。搬机后编号可能变化，分别比较设备和 inode，不凭摘要相同判硬链接。

```bash
set -euo pipefail
d=docs/forge/evidence/C-verify
sha256sum --strict -c "$d/seal.sha256"
sha256sum --quiet --strict -c "$d/originals.sha256" "$d/reference.sha256" "$d/documents.sha256"
stat -Lc '%d:%i %n' . /home/zy/学校/课设 ATMO_behavior_demo_1080p.mp4 mujoco_sim/out/videos/atmo_behavior_demo.mp4
test . -ef /home/zy/学校/课设
test ATMO_behavior_demo_1080p.mp4 -ef mujoco_sim/out/videos/atmo_behavior_demo.mp4
awk -F '\t' '$1~/\.mp4$/{print $1,$6}' "$d/index.tsv"
```

非零即停，区分文件差异与原机别名缺失，不刷新清单消除失败。[seal](../forge/evidence/C-verify/seal.sha256) 覆盖精选索引（392 项，第六列首视频流，17 个 MP4 路径含一对别名）及三表：[旧源与交付](../forge/evidence/C-verify/originals.sha256) 16416、[ref](../forge/evidence/C-verify/reference.sha256) 520、[文档](../forge/evidence/C-verify/documents.sha256) 8，共 16944 条路径、12727 类内容。文档表校验旧中枢快照而非更新后的中枢。不是签名、备份或新增文件检测；不保证软链目标、外部构建、虚拟环境、Git 元数据及新成果。流头与位置表复算方法见[核实包:21](../forge/evidence/C-verify/2026-12-19-archive.md#L21)。
