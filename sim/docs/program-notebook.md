# 1215 陆空变形机器人｜项目笔记本

> **2026-12-29 归档更新（R35–R39 阶段成果已并入 `feature/sim-host-archive` 分支）**
> 本目录总览与硬件↔仿真对齐说明见 [sim/README.md](../README.md)。R33 及更早记录保留于下方历史正文。

- **R39 公平对照闭环（`PASS 9/9`、`oracle=False`、62 算例 1200 Hz）**：[总览报告](../deliverables/r39/README.md) · [独立审计](../deliverables/r39/audit/audit_report.json) · [文献综述](../deliverables/r39/research/literature_review.md) · [场景对比视频](../deliverables/r39/videos/r39_amphib_vs_quad_scenes_2x2.mp4) · [驻留/侧风视频](../deliverables/r39/videos/r39_perch_wind_2x2.mp4) · [图表 1–5](../deliverables/r39/physics/)。核心发现：R9/HW2 实机 `nu=16` 高于原版 ATMO（`7`）；减重 32% 四旋翼回本临界 `D* = 18.15 m`（18 m `+2.1%`，30 m 省 **35.3%**）；平地滚行舵机保持功耗占 **54.1%**；非对称倾转消融在单侧凸起+强侧风中成功通关而低自由度代理倾覆。
- **R38 纯机载无真值估计 + Residual PPO（`PASS`、`oracle=False`、38 算例）**：[总览报告](../deliverables/r38/README.md) · [独立审计](../deliverables/r38/audit/audit_report.json) · [2×2 视频](../deliverables/r38/videos/r38_onboard_rl_2x2.mp4)。`35°/40°/41.5°` 稳爬 `16.84 / 18.01 / 19.02 s`（超越 R37 `oracle=True`），终端定位误差 `5–12 mm`。
- **R37 原装单向正推横贴连续上墙（`PASS 7/7`、`oracle=True` 标定）**：[总览报告](../deliverables/r37/README.md) · [独立审计](../deliverables/r37/audit/audit_report.json) · [2×2 视频](../deliverables/r37/videos/r37_stock_broadside_2x2.mp4)。连续 6 阶段单次仿真，`30°/35°/40°/41.5°` 稳爬 `17.09 / 13.18 / 12.12 / 11.71 s`（全 `nw=0`）。
- **R36 动态避障 + 恶劣扰动 RL（`PASS 13P/1W/0F`、`oracle=False`）**：[总览报告](../deliverables/r36/README.md) · [43 项调研](../deliverables/r36/research/research_report.md) · [Track A 视频](../deliverables/r36/videos/r36_track_a_dyn_avoid_2x2.mp4) · [Track B 视频](../deliverables/r36/videos/r36_track_b_rl_harsh_2x2.mp4)。修复 12.8 V 断崖 + 残差 PPO 使 `heldout_harsh_12` 从 `3/12` 升至 `11/12`（`nw: 341→1`）。
- **R35 物理边界突破与复合地形越障（`PASS 16/16`）**：[总览报告](../deliverables/r35_plan_e/README.md) · [爬墙视频](../deliverables/r35_plan_e/videos/r35_wall_climb_2x2.mp4) · [越障视频](../deliverables/r35_plan_e/videos/r35_obstacle_2x2.mp4)。发现 `ψ=-90°` 横贴使 `stock` 正推理论上限达 `41.94°`，标称越障 `14/14（100%）`。

---

## 0. 历史记录（截至 2026-12-24，R33 及更早）

更新于 2026-12-24。**R33 联合学习未实现转墙**：[控制器](../atmo_r33/run.py) · [冻结权重](../deliverables/r33/weights.json) · [学习组](../deliverables/r33/learned/summary.json) · [同起点原控制](../deliverables/r33/control/summary.json)。地面接近距离、左右配速、起桨时序、前后桨速和倾转分段共同调整。冻结学习组仍是右前轮 136 最先受载，首触法向载荷从 214.40 降至 136.71 N，但首触扭角从 33.01° 增至 36.97°。两后轮均未压墙，没有解锁主动反推，无地撑四轮严格上升仍为 0 步。

**R32 实际冲量匹配通过，进墙仍未改善。** [实测与复现](../deliverables/r32/README.md) · [匹配数据](../deliverables/r32/match.json) · [独审](forge/evidence/R32-audit/report.json)。第 1,441–1,464 步两前桨实际标量冲量三组极差为 7.91×10⁻⁸ N·s，随后 120 步恢复冲量仍相差 0.01861 N·s。左侧与双侧降令均无轮墙正载；右侧组第 2,285 步后轮 245 抢先压墙并触地。三组均未四轮同载或主动反转，不能将整局差异只归因于滚转矩。

**R31 单侧降令改变了实际力矩，却没有改善进墙。** [控制与试验](../atmo_r31/run.py) · [脱饱和界](forge/evidence/R31-bound/threshold.py)。单侧降令和错峰起桨各做左右镜像与双侧同请求量对照。左前桨短降后第 2,325 步由后轮 245 抢先压墙，相对墙面的纵轴扭角增至 45.05°；右前短降及两种单侧错峰均没有轮墙正载。双侧对照实际力矩与推力未变，仍是第 2,214 步前轮 136 先触。六局四轮共同正载和主动反转均为零。

**R30 首触时机头接近竖直，车体相对墙面仍扭转 33.01°。** [实测及复跑](../deliverables/r30/README.md) · [首触几何](../deliverables/r30/final/base/summary.json)。第 2,214 步，机头三维偏离上坡线 1.93°，两后轮墙隙差 411.69 mm，其中 369.08 mm 来自轮心深度差，42.61 mm 来自轮缘投影差，支撑点均在墙面边界内。正反两组滚转反馈都从第 1,057 步改变前桨命令，实际力矩与推力却未改变，后轮均未接墙。不能由此推断实际施加滚转力矩也无效。

**R29 地面距离和对正仍未建立四轮同载**：[四组实测](../deliverables/r29/README.md) · [独审](forge/evidence/R29-audit/results.json)。保留原抬头控制逻辑，仅改变接近阶段的轮速差和前进量；左右差动、反号、前移、组合四局均没有四轮同墙正载或主动反转。前移组最佳同步后轮墙隙为 88.09 / 311.70 mm，但后轮先撞墙、前轮未接，不满足序列。原 88.62° 是基线实际首触角，不能当作各干预局仍具有的实际角度。

**R28 地面事件触发未建立四轮同载**：[冻结结果](../deliverables/r28/learned/summary.json) · [基线](../deliverables/r28/baseline/summary.json) · [报告](../deliverables/r28/README.md)。R17 event 顺序的地面重跑中，前轮先触而后轮间隙仍为 129.60 / 352.27 mm；冻结事件 RL 未触发四轮同载，最大轮数为 1，负推力出现但没有主动四轮触发。严格窗口为 0，未拍新片。

**R27 最长短窗逐步实录**：[100 倍慢放](../deliverables/r27/micro.mp4) · [逐步复核表](../deliverables/r27/window.csv) · [同轨证据](../deliverables/r27/parity.json) · [接触点原始数据](../deliverables/r27/contact.npz)。从地面完整复现 R25 minus，12,000 步、132 列和四路桨矩均相同。第 2,838–2,861 步仅连续 20 ms，质心升 2.770 mm；第 2,862 步 14 号轮失载，质心竖速随后于第 2,870 步转负，不是持续上爬。

**R26 离线角动量缺口复核**：[R22 实际接触力臂及 R25 冲量](../deliverables/r26/README.md) · [10 秒必要条件](forge/evidence/R26-bound/README.md) · [独立审核](forge/evidence/R26-audit/results.json)。离线计算限定端点、姿态和支撑条件，明确保留变轴及耦合项为未封闭，不能据此证明所有步态不可能。

**R25 前后桨差动未推迟 14 号轮失载。** [三组实测与复现](../deliverables/r25/README.md) · [独立复算](forge/evidence/R25-audit/report.json)。从同一地面起点连续运行，原控制、正向和反向的最长严格双升分别为 16、22、24 步，但 14 号轮分别在第 2,863、2,863、2,862 步失载。最长窗口变长是因为更早进入，不是出口延后。正向组在原 16 步窗内的质心竖向净冲量为 −0.70470 N·s，略低于原组 −0.70369 N·s；反向组最后一步已经失载。未实现持续直爬，不重拍。

**R24 同环逐物理步实录**：[100 倍慢放](../deliverables/r24/micro.mp4) · [逐步复核表](../deliverables/r24/window.csv) · [轨迹一致性](../deliverables/r24/parity.json)。从地面重跑 R23 轮速匹配局，第 2,840–2,872 步连续取 33 帧。第 2,846 步 245 号轮短暂失载；第 2,847–2,862 步是独立的最长 16 步合格窗。第 2,863 步 14 号轮失载时质心竖速仍为 +34.48 mm/s，至第 2,869 步才转负。不是持续直爬。

**R23 接墙前配速延长了短时上升，仍未持续直爬。** [现场实录](../deliverables/r23/short/live.mp4) · [同窗数据](../deliverables/r23/wheel/summary.json) · [独审](forge/evidence/R23-audit/final.json)。轮速匹配将无地撑四轮正载、机头与滚向各 ≤5°、基座与质心同步严格上升的最长窗口由 7 步增至 16 步（第 2,847–2,862 步，13.33 ms）。质心升 1.217 mm，竖速仍从 153.0 降至 41.0 mm/s，轮端净功 −7.051 mJ。另设的横向差动桨组只有 1 步通过。

**R22 补测真实轮墙接触点**：[采集入口](../atmo_r22/run.py) · [接触数据](../deliverables/r22/contact.npz) · [复现摘要](../deliverables/r22/summary.json)。同一地面起点重跑冻结 R20 学习局，原 12,000 步、132 列逐值一致。第 2,853–2,859 步，14、136 前轮接触点沿上滚方向的平均相对速度分别为 −0.615、−0.265 m/s；245、354 后轮为 +0.0067、+0.101 m/s。前轮明显向下滑，245 号轮相对低滑但仍有侧滑。重跑仅补测，不改变 R20 未能持续上爬的结论。

**R21 离线复核**：[逐轮与时序](../deliverables/r21/README.md) · [十秒冲量条件](forge/evidence/R21-bound/README.md)。R20 学习局第 2,853–2,859 步四轮净机械功 −4.085 mJ；第 2,860 步质心开始下降，第 2,864 步 14 轮卸载。原轨迹没有逐接触点坐标和完整广义速度，不能把自旋分量或基座速度当作真实滑移。未新增物理实验、重训或改变硬件。

**R20 从地面重现了早换向短窗，未实现持续直爬。** [实录](../deliverables/r20/film/live.mp4) · [逐步数据](../deliverables/r20/learned/native.npz) · [历史窗核算](forge/evidence/R20-bound/window.json)。从相同地面起点积分，基线 12,000 步与 R16 early 的 55 个共同字段逐值一致；第 2,845–2,864 步基座升 2.6655 mm、质心升 2.8533 mm，但方向超出 5°。因果反馈和冻结残差策略各取得 7 步合格短窗；不应归因于学习延长了持续时间。

**R19 近直爬首步未通过**。[同均值台架](../atmo_r19/run.py)保持四轮上行目标均为 6.04 rad/s，墙面内朝向偏 ±4.5°，分别比较基线、差动桨闭环、差动桨加倾转微调。每组 576 步四轮有载、无地面及非轮接触，机头及滚向均在 5° 内，但基座与质心每步下降。首步质心下降 5.211–5.218 µm，无净升，未进入长训。[验收口径](forge/45-handoffs/R19-wall.md) · [受力推导](forge/evidence/R19-bound/README.md) · [正偏闭环数据](../deliverables/r19/plus_feedback/summary.json)。

**R18 周期控制短台架**：[周期指令](../atmo_r18/run.py) · [固定组](../deliverables/r18/fixed/summary.json) · [联合周期组](../deliverables/r18/cycle/summary.json) · [历史冲量复算](forge/evidence/R18-bound/impulse.json)。从相同的四轮预贴初态开始，六组各 480 ms、六周期，均无上升步。固定组质心下降 891.27 mm，联合周期组下降 907.15 mm，未见能补足重力的周期运动。不是地面转墙或 10 s 验收，未启动后续学习和制片。

**R17 未实现 90° 持续直爬**：[四轮触发实录](../deliverables/r17/films/event/live.mp4) · [提前反转实录](../deliverables/r17/films/early/live.mp4) · [硬件上界](forge/44-reports/R17-hw2.md) · [原始数据和复现](../deliverables/r17/README.md) · [独审](forge/evidence/R17-audit/results.json)。同墙四轮、无地撑、全程向上 10 s 的条件未满足，不迁移倒悬。

**R16 强化学习及历史短升复核**：[历史逐轮复算](forge/evidence/R16-history/summary.json) · [学习记录与复跑](../deliverables/r16/README.md) · [正推直爬实录](../deliverables/r16/wall/eval/90/live.mp4) · [正推转墙实录](../deliverables/r16/wall/eval/transition/live.mp4)。R12 标称确曾在前后轴无地共载的 13.33 ms 窗内上升 1.150 mm；其中一轮全窗零载，速度持续降低，且反转在首触之前。不能据此声称四轮持续直爬。

**R15 直爬及地面过渡未通过**。[六局证据与复现](../deliverables/r15/wall/README.md) · [优化后的转墙实录](../deliverables/r15/wall/live/transition/live.mp4) · [地面实录](../deliverables/r15/wall/live/ground/live.mp4) · [验收要求](forge/45-handoffs/R15-wall.md)。90°、105°、120°、135° 四轮按最大坡线起步，均在第一步下滑；地面首局发生飞跃和地墙混载，不等于完整转墙。

**R14 四轮同时上墙**：[V2 实录](../deliverables/r14/wall/v2/90/live.mp4) · [原生步数据](../deliverables/r14/wall/v2/90/raw.csv) · [独审](forge/evidence/R14-strict-audit/verified-v2.json) · [复现入口](../deliverables/r14/wall/README.md)。90° 墙面斜向走行 10 s，基座升高 75.683 mm、横移 2.811 m；四轮每步同时受载，未回落。不是垂直直爬或地面自主转墙。

**R13 连续上攀**从机体静止、前轮贴墙的初始帧起检验每一个物理步，不再用首末位置差代替全程表现。[验收口径](forge/45-handoffs/R13-wall.md) · [现场录像和逐步测量](architecture/08-r11-r12-workflow.md#71-角度基线与上攀新口径)。

**历史对照：墙角 Track A 的 12 组离线仿真。** 从前轮贴墙起步，持续轮驱时仅 90° 沿墙净升 83.72 mm；该局相邻 4,799 对步末位置中仍有 653 对不升。三个倒悬角均下滑，120° 下滑最少（34.04 mm）。[分组数据](../deliverables/r12/wall/angle_study/track_a_summary.json) · [汇总表](../deliverables/r12/wall/angle_study/track_a_table.md) · [原始轨迹目录](../deliverables/r12/wall/angle_study/track_a/)。

**第四轮爬墙实录**：[慢放](../deliverables/r12/wall/phase4/movie/slow.mp4) · [原速](../deliverables/r12/wall/phase4/movie/side.mp4) · [结果](forge/44-reports/R12-wall-phase4.md) · [独审](forge/44-reports/R12-wall-phase4-audit.md)。四格为基线 B、仅改轮驱 W、仅改桨推力 P、联合 J；控制已实际改变力矩，四臂无非轮碰撞，但联合方案未改善持续离地支撑，止于开发。

第三轮：[慢放](../deliverables/r12/wall/phase3/movie/slow.mp4) · [原速](../deliverables/r12/wall/phase3/movie/side.mp4) · [结果](forge/44-reports/R12-wall-phase3.md) · [独审](forge/44-reports/R12-wall-phase3-audit.md)。第二轮：[慢放](../deliverables/r12/wall/phase2/movie/slow.mp4) · [原速](../deliverables/r12/wall/phase2/movie/side.mp4) · [报告](forge/44-reports/R12-wall-phase2.md) · [独审](forge/44-reports/R12-wall-phase2-audit.md)。

[上午交接](HANDOVER-R12-20261220.md)是道路第四轮以前快照；当前研发流见[运行与取证工作流](architecture/08-r11-r12-workflow.md)，分工见[团队记录](forge/43-team.md)。

## 1. 当前状态

### R20｜准备段调整与短窗中断

[地面复现](../atmo_r20/world.py)连续积分、采集整机质心；[学习](../atmo_r20/learn.py)在 2.24–2.44 s 依据已完成的观测调整前后倾转及桨速，训练 12 局共 60 次 Q 更新。第 2,853–2,859 步四轮无地共同承载、机头与滚向均在 5° 内、基座和质心每步上升，分别升 0.8494 / 0.1453 mm。第 2,860 步质心不再上升，但基座仍在上升，不能把基座 11 步算成 11 步整机上行。[无学习反馈](../deliverables/r20/feedback/summary.json)同样 7 步，[切驱](../deliverables/r20/cut/summary.json)仍有 5 步。详见[验收口径](forge/45-handoffs/R20-wall.md)。

### R17｜稳态承重和地面贯通

[预贴台架](../deliverables/r17/upright_30/summary.json)在 30° 倾转首 698 步持续四轮正载但下降 1.319 m；45°、90° 也未上行。[残差控制](../atmo_r17/run.py)14 局、168 次 Q 更新，冻结后每局 13 s。等待四轮时仅前轮压墙；分批提前反转后无地撑四轮共同受载最长 14 步，下降 0.419 mm。满电 5° 直行准稳态上托放松界约 26.96 N，重力 61.61 N，详见[可复核计算](forge/evidence/R17-hw2/bound.py)及[验收口径](forge/45-handoffs/R17-wall.md)。

### R16｜短窗与学习

[可逆桨事件实录](../deliverables/r16/films/event/live.mp4)与[提前反转实录](../deliverables/r16/films/early/live.mp4)分开判定。[独立可逆实验](../atmo_r16/reverse.py)使用历史可逆电调假设和分段控制训练 10 个短局、90 次更新。等待四轮时最多一轮压墙，未发负转速命令；提前反转时第 1,801 步已发负命令，至第 2,833 步才首次四轮共同压墙。提前反转局[独算短窗](forge/evidence/R16-audit/crossings.json)第 2,845–2,864 步无地四轮共载升 2.6655 mm，16.67 ms 内竖速由 234.25 降至 93.93 mm/s，不能排除惯性；两者都未实现四轮贴墙后反转再持续直爬。

[正推残差训练](../atmo_r16/wall.py)完成 18 局预贴、12 局地面过渡，共 210 次更新、16 个表状态；[冻结评估](../atmo_r16/evaluate.py)以相同初态和 R15 对照。四个墙角均下滑，转墙的无地撑四轮共载最长从 249.17 ms 变为 242.50 ms；五局合格四轮上升均为零步。训练窗口和完整 10 s 评估不同，不能把动作改变当作运动成功。[正推独审](forge/evidence/R16-audit/positive.json) · [口径及约束](forge/45-handoffs/R16-wall.md)。

### R15｜沿最大坡线直爬与地面转墙

[直爬台架](../atmo_r12/wall/angle_study/wall_r15.py)四角沿墙净位移按角度递增分别为 −1.241 / −1.217 / −1.190 / −1.171 m，四轮无地撑共同承载且严格上升均为 0 步。和保留制动的零轮速指令相比，[首 250 ms](../deliverables/r15/wall/prefix.json)少下滑 5.60–7.74 mm，未形成上爬。[地面控制](../atmo_r12/wall/angle_study/wall_r15_ground.py)在同一局由纯轮驱动接近，首秒前进 0.398 m；[独审](forge/evidence/R15-audit/ground.json)发现触墙前有 487 步无轮地和轮墙载荷，四轮同时压墙时仍有地撑或非轮接触。[提前转体版本](../atmo_r12/wall/angle_study/wall_r15_transition.py)将无地撑四轮同载最长时长提高到 249.17 ms，但该窗下降 268.38 mm，仍未上攀。历史任务详见[地面过渡报告](forge/44-reports/R15-ground.md)。

### R14｜四轮同时承载

[首版](forge/evidence/R14-strict-audit/verified.json)四轮连续受载 10 s，但前 512 步回落 2.330 mm。[V2](../atmo_r12/wall/angle_study/wall_r14_v2.py)用预定倾转补偿和轮速参考消除起步下滑；机体与轮轴从静止、桨预旋、四轮预贴墙开始。全部 12,000 步同墙四轮正载且双轴上升，求解步最弱为 136 轮 13.025 N，最小上升 0.105 µm，无触地或非轮接触。左机位水平跟随，世界 Z 刻度固定。仅单种子仿真；上层不做机身姿态反馈，零轮速指令对照仍有制动。见[四轮判据](forge/45-handoffs/R14-wall.md)与[几何筛选](forge/44-reports/R14-geometry.md)。

### R13｜严格上升与轮载分开验

**优先查看 [90° 低横偏实录](../deliverables/r13/wall/centered/90/live.mp4) 与 [105° 实录](../deliverables/r13/wall/105/live.mp4)。** [第二版控制器](../atmo_r12/wall/angle_study/wall_r13_v2.py)在 90° 缩短横扫周期并增加横速阻尼。10 s 上升 0.541295 m，最大横偏由 1.160 m 降至 0.168 m，累计横移 1.219 m；105° 沿墙 / 世界 Z 升 0.605154 / 0.586946 m，但单向横移 2.273 m。两局均 12,000 步双轴严格递增、前轮合载始终为正，最低分别 5.574 / 3.648 N；仅桨托举的贴墙上升，不是轮驱直线爬行。开关录像的逐步数据各自相同，[独审](forge/evidence/R13-strict-audit/stage3.json)通过。另两局[未录像失败对照](forge/evidence/R13-strict-audit/failed-controls.json)：120° 虽逐步上升，最长连续完全卸载 7.5 ms；135° 世界 Z 下降 0.590 m，最长完全卸载 2.73 s。全部仅验证单一种子、静止贴墙起步。

[90° 首版视频](../deliverables/r13/wall/90/live.mp4) · [逐步数据](../deliverables/r13/wall/90/raw.csv) · [同期核片](../deliverables/r13/wall/review-90.png) · [独立复算](forge/evidence/R13-strict-audit/stage2.json)。静止机体、前轮初触，原规则预旋；10 s 上行 0.546091 m，沿墙和 Z 的 12,000 步均严格为正，最小 2.072 µm。前轮合载最低 5.521 N，无完全卸载、无触地或非轮接触，后轮未承载。前轮横扫后折返，最大横偏 1.160 m，平均沿墙反力 −13.737 N，因此是桨托举下的贴墙上升，不能声称轮驱上牵引或直线上升。见[同组证据、控制器和复现说明](../deliverables/r13/wall/README.md)。

### 墙角 Track A：轮驱改变了多少沿墙运动？

本次采用 R9 原装配、HW2（6.2808 kg）及独立飞行/地面 4S 电池（10/4 Ah）。基座沿墙初始坐标 1.7 m，初始俯仰 2°，四桨预旋，只有左前轮 `14` 初触墙（接触距离约 −0.020 mm）。[控制器](../atmo_r12/wall/angle_study/policy.py)固定倾转指令 11°、摆动 0°，以正推四桨差动调姿，俯仰参考限 −2° 至 14°。三种模式都保留 2 N 轮牵引前馈、6 N 贴墙目标及 0.25 m/s 上行目标。实验从空中贴墙状态开始，未测试从地面转移上墙。

**全程 4 s。** 各三元组按 `full` 持续轮驱 / `noWheels` 从起点关驱 / `cutWall` 1 s 后关驱排列。Δs 取基座首末原生步位置差在向上墙切向 T 上的投影；Fn 为墙对机体的外法向合力，均值包含零载步。轮功取各轮正机械功之和，未筛受载；桨推力是四桨标量和，不是沿墙分量。

|墙角|Δs（mm）|平均 Fn（N）|轮功（J）|平均桨推力（N）|持续轮驱比起点关驱多走（mm）|
|---:|---:|---:|---:|---:|---:|
|90°|+83.72 / +15.37 / +12.23|6.20 / 6.27 / 6.27|0.693 / 0 / 0.037|64.02 / 64.19 / 64.20|68.35|
|105°|−81.51 / −174.62 / −172.45|6.71 / 6.81 / 6.81|1.030 / 0 / 0.031|65.86 / 66.08 / 66.08|93.11|
|120°|−34.04 / −139.75 / −49.97|6.89 / 6.98 / 6.92|0.461 / 0 / 0.023|67.01 / 67.23 / 67.04|105.71|
|135°|−131.98 / −250.77 / −240.54|6.99 / 7.07 / 7.07|0.727 / 0 / 0.028|68.17 / 68.37 / 68.36|118.78|

**切驱对照。** 同角 `full` 与 `cutWall` 前 1,200 步的 27 个轨迹字段逐值相同。第 1,201 步起四轮执行器增益和偏置归零，切后 3,600 步实测轮矩全零，`noWheels` 全程轮矩为零。下表箭头为切驱组前 1 s → 后 3 s 均值；后窗位移从共同的 1.000 s 位置算至 4.000 s，差值用未舍入数据计算。

|墙角|切驱组沿墙速度（mm/s）|切驱组 Fn（N）|切驱组切向力 Ft（N）|后窗 Δs：持续 / 切驱（mm）|持续轮驱增量（mm）|
|---:|---:|---:|---:|---:|---:|
|90°|+17.68 → −1.82|5.50 → 6.53|−0.20 → −1.53|+66.04 / −5.45|71.50|
|105°|+9.03 → −60.49|5.85 → 7.13|−0.09 → −1.95|−90.53 / −181.48|90.95|
|120°|+3.11 → −17.69|6.22 → 7.16|+0.16 → −1.18|−37.15 / −53.08|15.92|
|135°|+1.68 → −80.74|6.50 → 7.26|+0.65 → −1.35|−133.66 / −242.22|108.55|

- **90°：** 后窗持续轮驱均速 +22.01 mm/s，切驱后转为下滑。同期平均桨推力分别为 64.34 / 64.58 N，墙切向力为 −1.27 / −1.53 N。轮驱组靠较小的向下墙反力和桨托升获得净升，未达到 250 mm/s 目标。
- **倒悬：** 105°、120°、135° 后窗持续轮驱的平均 Ft 分别为 −1.61、−1.07、−0.95 N，均比切驱时少向下；平均桨推力分别比切驱时低 0.29、0.04、0.25 N。三组都只减缓下滑。120° 起点关驱和延时关驱相差 89.78 mm，不能把全程 105.71 mm 的优势都归给 1 s 后的轮驱。
- **姿态与接触：** 按角度递增，`full` 平均俯仰 5.65° / 5.46° / 4.88° / 3.94°，世界 Z 位移 +83.72 / −77.13 / −25.11 / −89.60 mm。墙面越倒悬，重力离墙分量越大；本组提高桨推力和 Fn 仍未换来倒悬净升。桨与轮都闭环调节，同窗差值反映联合响应。
- **稳定性：** 12 组各 4,800 步均有限、无触地或非轮碰撞。`stable_duration_s` 全为 4 s，只检查非轮碰撞、相对外移超过 0.25 m、滚转或偏航绝对值超过 45°。各组均无后轮接触，`full` 的 Fn > 0 步占比分别为 96.27% / 89.40% / 95.33% / 95.44%。`touch` 在每 24 步控制拍内累积，不能据其计算逐步连续承载。下一步优先核验 90° 的前轮卸载和 120° 的初段差异，再比较不同姿态下的连续轮载与净升。

### 道路与早期墙面实验

- R11 已归档。主基线为 [clearance_v1](../deliverables/r11/hw2/clearance_v1/README.md)，权重 `d5575a41…`，不能和更早的 `final`、`landing` 或 R6 等效机混用。
- [第四轮综合结果](forge/44-reports/R12-phase4-comparison.md)与[主运行报告](forge/44-reports/R12-phase4-run.md)记录了在未重训历史权重的情况下增加返地进度滞回的实验。
- 第四轮修正组单/双障四轮同刻峰为 423.93/550.32 N，均清尾后下降并返地，关驱增程为 2.473/1.840 m。但起步回触使原判均为 `order`，且新障碍与失效视觉下的返地撤销有已验证缺陷。
- [第五轮道路结果](forge/44-reports/R12-phase5-comparison.md)在纯策略上拦截上述撤销反例，但三场新策略均未返地；留出对照组返地合峰 420.46 / 377.64 N，轮驱同前缀增程 3.132 / 1.720 m。六局均为 `order`，不可推广新策略。[闭环及动力独审](forge/50-acceptance-r12-phase5-loop.md)保留暂停后的实际下沉。
- 墙面[首轮标称](forge/44-reports/R12-wall-audit.md)最长连续无地撑共载 3.33 ms。[第二轮](forge/44-reports/R12-wall-phase2-register.md)交换前后墙面倾转角并加入姿态差动，完成十局仿真。标称为 13.33 ms、净升 1.150 mm；两留出为 45.83 / 28.33 ms，净升 −13.560 / +0.305 mm。[三组均未通过爬墙判据](../deliverables/r12/wall/phase2/summary.json)。
- [墙面第三轮](forge/44-reports/R12-wall-phase3-register.md)针对[开发组初碰超速与后轮墙地双触](forge/evidence/R12-wall-phase3-force/diagnosis.md)，分开检验轮速预降、四桨反向后的提前姿态差动及联合控制。Goal `goal-bec4ce2b-921a-49f9-b0a2-aa68c3b8a43c`。
- 第三轮完成 24 条物理采集，开发组 96 步内 384 个桨电机样本都达到 65 A，提前差动只改变指令，未改变实际力矩。以原 B 首触对齐，J 在 200 / 500 ms 的净升比 B 少 49.13 / 28.04 mm。两条旧投影检查失败保留，按[独立世界 Z 复算](../deliverables/r12/wall/phase3/recovery/summary.json)和[同窗读回](forge/evidence/product/r12/wall-phase3-check.json)判断，不推广 J。
- [第四轮开发](forge/44-reports/R12-wall-phase4-register.md)采用后轴就近实速保持，P/J 后电机连续 192 步处于约 30 A 且实际矩改变；轮因素改为前轮触后缓冲。W 墙载峰降低 13.88%、总电耗减少约 0.02422 Wh，但最长无地撑共载从 16 步减至 12 步。J 为 15 步、窗内下降 1.781 mm，开发门未过，未运行留出或关驱，不推广。见[独立读回](forge/evidence/product/r12/wall-phase4-check.json)。
- [第六轮偏航观察](forge/44-reports/R12-phase6-design.md)仅完成轻量自测；角速率指令清零不清除内环已积累的航向误差，未做独审或闭环。
- 12 月 20 日道路与墙面阶段记录：[上午暂停](forge/evidence/handoff-20261220/pause-state.json) · [墙面交接](HANDOVER-R12-WALL-20261220.md)。

## 2. 全局数据流

```mermaid
graph LR
    Task[中文任务] --> Planner[本地模型和语言头]
    Camera[本次机载单目图像历史] --> Planner
    Planner --> Hint[异步提示与时间戳]
    Hint --> Actor[50 Hz 历史策略]
    Obs[机载观测] --> Actor
    Actor --> Inner[传统内环与16路执行器]
    Inner --> Plant[1200 Hz 自由基座物理]
    Plant --> Obs
    Plant --> Camera
    Plant --> Audit[评分真值与原生日志]
    Actor --> Audit
    Audit --> Film[同次视图和决策录像]
```

评分真值只进入评估和记录。单目模型输出、控制器采纳和实际下降分开统计。离线替换旧轨迹提示不能计为新闭环。

## 3. 架构与模块

```mermaid
graph TD
    Entry[atmo_r12/run/phase5] --> Proxy[Planner与模型子进程]
    Entry --> Policy[actor.py 返地状态]
    Entry --> Native[native.py 控制和原生测量]
    Native --> Physics[atmo_r11/hw2/physics]
    Physics --> Asset[R9原装配和HW2参数]
    Entry --> Judge[原评分器]
    Logs[deliverables/r12/phase5] --> Serial[landing/phase5 关驱复验]
    Entry --> Logs
    Logs --> Vision[vision/phase5 录像核验]
    Wall[atmo_r12/wall] --> Physics
```

|模块|职责和边界|
|---|---|
|[R11 物理](../atmo_r11/hw2/physics/__init__.py)|冻结装配、接触、执行器限流、双电池和观测。基础桨推力是平方模型，反推研究用独立分支。|
|[第四轮入口](../atmo_r12/run/phase4/__main__.py)与[循环](../atmo_r12/run/phase4/loop.py)|开发三臂、留出六臂，各 1000 控制拍，排他创建产物，管理模型退出。|
|[第五轮入口](../atmo_r12/run/phase5/run.py)、[监督器](../atmo_r12/run/phase5/actor.py)与[循环](../atmo_r12/run/phase5/loop.py)|开发及两留出各两臂，连续单目与真实消费，记录提议、最终覆盖和暂停/恢复状态。|
|[原生复验](../atmo_r12/landing/phase5/serial.py)与[核片](../atmo_r12/vision/phase5/film.py)|四条留出原动作复验，已返地才追加首载后关驱。核对提示归属、像素及原判，编码候选同期影片。|
|[策略](../atmo_r12/run/phase4/actor.py)|仅接收观测和提示，带视觉历史与返地状态。新增滞回有反例，未推广。|
|[控制与测量](../atmo_r12/run/phase4/native.py)|观测估计轮臂闭合速度，原生步记录载荷、滑移和轮功。真接触量只作评价。|
|[模型代理](../atmo_r12/run/phase4/proxy.py)|持久本地模型、进程隔离和会话日志，失败返回无效提示。|
|[R12 墙面](forge/44-reports/R12-wall.md)|假设可逆电调及反推效率，单独训练、留出和轮驱对照，不外推实机。|
|[墙面第二轮](../atmo_r12/wall/phase2/batch.py)与[策略](../atmo_r12/wall/phase2/policy.py)|开发 A/B 按预注册选 B，标称和两组留出均核同起点关驱及首触后断驱。|
|[墙角场景](../atmo_r12/wall/angle_study/scene.py)、[动力与切驱](../atmo_r12/wall/angle_study/plant.py)、[统计](../atmo_r12/wall/angle_study/metrics.py)|独立于道路视觉链；已知墙角和传感观测 → 50 Hz 直接指令 → 1,200 Hz 自由基座与双包记录。切驱按时间触发。|
|[R13 同环录像](../atmo_r12/wall/angle_study/wall_r13_video.py)、[核片](../atmo_r12/wall/angle_study/wall_r13_video_check.py)、[独立审计](forge/evidence/R13-strict-audit/check.py)|现场步号及状态 → 30 fps 定机位和跟拍同屏 → 逐帧核对步码、时间和读数；位置单调性另用 1,200 Hz 原数据计算。|
|[取证专题](architecture/08-r11-r12-workflow.md)|版本隔离、运行生命周期、统计口径与复现检查。|
|[R14 初态与逐轮测量](../atmo_r12/wall/angle_study/wall_r14.py)、[V2 取景](../atmo_r12/wall/angle_study/wall_r14_video_v2.py)、[审计入口](forge/evidence/R14-strict-audit/final_v2.py)|四轮共面初态 → 原生接触与逐轮载荷 → 同环双机位；开关录像轨迹逐字节一致。|

## 4. 配置加载与运行流

**R13 独立入口。** [wall_r13.py](../atmo_r12/wall/angle_study/wall_r13.py)复用未改的 `AnglePlant.step_direct`；每个控制拍后续的 24 次原生求解均由接触读取回调采集，含起点每局共 12,001 行。`--video` 开启同次捕获，每 40 步一帧，含首尾 301 帧。首版开关录像两次 `raw.csv` 逐字节一致。串行启动和运行期间可用内存 ≥16 GiB、输出盘余量 ≥26 GiB。复现命令与核片分见[交付入口](../deliverables/r13/wall/README.md)和[验收口径](forge/45-handoffs/R13-wall.md)。

1. 物理从[原装配 ZIP](../deliverables/r9/props/1215_R9_1170-3.zip)读取结构，使用 [HW2](../deliverables/r11/hw2/physics/HW2.json)覆盖动力与双包质量预算。
2. `Sim` 合并默认项和运行 `params`，未知键拒绝。每局的质量、惯量、推力、摩擦、延迟及电池条件写入快照。
3. 第四轮使用 R11 权重、第三轮锁定的内环参数及 R12 新视觉头。`base / phase3 / fixed` 分别隔离，每臂独立生成当前图像。
4. 在每个新工作目录先检查内存和磁盘，再开启模型、物理、记录，随后依次关驱复验、核片；上一阶段进程退出后才能移交。
5. 注意 [phase4 入口](../atmo_r12/run/phase4/__main__.py)固定输出结构，[模型代理](../atmo_r12/run/phase4/proxy.py)也有固定会话路径。不能只换 shell 工作目录就假定完全隔离，复跑前需检查两者。

**墙角复现。** 首次未设包路径时导入失败，物理步数为 0；其后两次[单局冒烟](../atmo_r12/wall/angle_study/run.py)与[正式串行批次](../atmo_r12/wall/angle_study/batch.py)分开统计。项目根设 `R="$PWD"`，沿用 `PYTHONPATH="$R:$R/atmo_repro/.venv/lib/python3.10/site-packages" /usr/bin/python3 -B -m atmo_r12.wall.angle_study.batch --duration 4.0 --seed 1200 --out "$NEW_OUT"`，`NEW_OUT` 须指定新的独立目录。每局启动可用内存 ≥16 GiB、余盘 ≥26 GiB，逐拍余盘 ≥25 GiB。正式批次核对了各组 `manifest.json`、`contacts.json`、`summary.json` 和 `trajectory.npz`，与总表 12 行及切驱分表 4 行一致。

## 5. 已验证限制

- [返地撤销反例](forge/44-reports/R12-phase4-run.md#L32-L36)显示，进度达到 0.98 后，强阻挡、低置信、过期或失效提示均不能保证暂停下降。较早进度下，低置信强阻挡也无法撤销。
- 第五轮[候选策略](../atmo_r12/run/phase5/actor.py)及[纯输入测试](../deliverables/r12/phase5/pure/check-03/summary.json)对上述反例实行撤销和禁止下降参考。[独立复核](forge/50-acceptance-r12-phase5.md)另涵盖接触、误断推和重新起飞边界，候选允许进入诊断闭环；纯输入不能证明物理响应。策略依时间戳区分视觉帧，同像素改时间戳无法识别。
- [道路第四轮](forge/44-reports/R12-phase4-comparison.md)开发第三轮/修正组未清尾，留出虽返地仍有起步回触；不能宣布普遍学习优势。
- [第三轮](forge/44-reports/R12-phase3-comparison.md)单障降峰 7.9% 且无完全卸载，连障候选 20 s 未返地。缺测不是零冲击。
- [中文和视觉](forge/50-acceptance-r12.md)仅在固定卡和少量场景中改善，语言 12/14，同义仍有误拒。视觉头主要学习已清尾标签，不能等价为通用安全落点理解。
- 第四轮物理复验保留早期断言及最终打印失败，六份 `retry1` 审计内容已交叉核对，尚无独立总审签收第四轮。
- 工具曾出现跨项目活动根漂移，疑似在另一项目生成副本。外部文件未核实、未清理，详见[交接事件](HANDOVER-R12-20261220.md#7-工具漂移事件)。

## 6. 资料索引

- [墙角运行前交接](HANDOVER-R12-WALL-20261223.md) · [Track A 汇总](../deliverables/r12/wall/angle_study/track_a_summary.json) · [对照表](../deliverables/r12/wall/angle_study/track_a_table.md) · [工作流](architecture/08-r11-r12-workflow.md)。运行模式名以本次产物为准。
- [R11 清障与接地复核](forge/50-acceptance-r11-signoff.md)、[R12 前两轮独审](forge/50-acceptance-r12.md)、[第三轮独算](forge/evidence/Q12-review/phase3.log)。
- 第五轮：[单障](../deliverables/r12/phase5/vision/main/single-safe.mp4)、[连障](../deliverables/r12/phase5/vision/main/double-safe.mp4)、[视觉核片](forge/44-reports/R12-phase5-vision.md)、[关驱复验](forge/44-reports/R12-phase5-landing.md)。第四轮：[单障](../deliverables/r12/phase4/vision/single.mp4)、[连障](../deliverables/r12/phase4/vision/double.mp4)。墙面：[首轮三屏](../deliverables/r12/wall/audit/check/nominal/side.mp4)。
- [硬件确认](forge/45-handoffs/R11-HW2.md)、[实验口径](forge/45-handoffs/R12-run-protocol.md)、[402 项历史清单](../deliverables/r11/SHA256SUMS)、[交接输入指纹](forge/evidence/handoff-20261220/inputs.sha256)。
- [历史笔记](program-notebook-history-20261219.md)保存更新前正文与原相对链接。早期专题：[01 变形控制](architecture/01-split-model-and-control.md)、[02 飞行演示](architecture/02-full-flight-demo.md)、[03 PX4 与 Gazebo](architecture/03-px4-gazebo-baseline.md)、[04 模型一致性](architecture/04-model-consistency.md)、[05 旧件档案](architecture/05-archive.md)、[06 双机位](architecture/06-replay.md)、[07 R6](architecture/07-r6.md)。这些专题与[根 README](../README.md)不能作为当前重跑入口。
