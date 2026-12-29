# 06｜双机位复现与独立 AI 闭环

[项目中枢](../program-notebook.md) · [定版复核入口与同次日志](../../deliverables/README.md) · [历史双基线](../forge/evidence/C2-verify/hold.md)

## 从物理步查到画面

[动力学](../../atmo_repro/dynamics/)的 airplant.py、flight.py、check_air.py 对应联动飞行，slope.py、slope_tests.py 对应独立臂坡道。每项任务保存场景、状态、原生动力学与清单。[视觉模块](../../atmo_repro/visual/)的 flight.py、slope.py 分别读固定 sim，生成同次全机和细节；对应的 _check.py 核对来源。重跑物理不会自动换掉渲染输入。

**定版不等于验收通过。** 独审总判 FAIL，用户终签未核实；契约和阈值不变。

原机飞行 22 秒（每路 660 帧）：[全机](../../deliverables/atmo/flight/media/release/main.mp4) · [轮桨细节](../../deliverables/atmo/flight/media/release/detail.mp4)；四臂研究改型坡道 17 秒（每路 510 帧）：[全机](../../deliverables/atmo/slope-v5/media/release/main.mp4) · [细节](../../deliverables/atmo/slope-v5/media/release/detail.mp4)。

[定版核实](../forge/evidence/C2-verify/pair.md)：两任务各自双机位同跑，1200 Hz 供片，2400 Hz 仅复测。时序已核，不能替代完整人工审片或物理验收。

飞行预倾、首触后一秒内四轮合载为零分别累计 524、312 步（436.7、260 ms），不是连续时长。[轮缘 v3](../forge/44-reports/AD-rim-final.md)预倾零载 495/1440、963/2880 步，严格双频失败，停止该反馈试验，不替换原机。

最后一组 [flight-v4 C01 接触试验](../forge/evidence/C2-verify/contact.md)在 1200、2400 Hz 下均未通过严格正载要求。[产品复算 JSON](../forge/evidence/product/flight-contact-C01-independent.json)显示，按上述频率顺序，全轮失载（四轮合载 ≤ 0 N）在预倾阶段累计 63/1440、118/2880 步，首触后 1 秒累计 15/1200、24/2400 步。[执行报告](../forge/44-reports/AD-contact-final.md)另记启桨至离地累计 5、17 步；触地至结束累计 16、26 步，已包含首秒。此后未再调参。C01 失败，不供片；飞行保留首版录像，物理验收未签。坡道 slope-v5 及定版媒体不变。

**F5 仅候审，未签收，不替换原 flight 或 slope-v5。** [合片](../forge/evidence/product/f5-final-view-AmG1uXkm/ATMO-F5-release.mp4) · [主片](../../deliverables/atmo/flight-v5/media/release/main.mp4) · [同步近景](../../deliverables/atmo/flight-v5/media/release/detail.mp4)（各 22 秒、660 帧）。主片远侧左后桨有自遮挡，由同步近景补足。仅配本版日志（[动力学](../../deliverables/atmo/flight-v5/sim/dynamics.csv)、[状态](../../deliverables/atmo/flight-v5/sim/state.csv)、[帧步对照](../../deliverables/atmo/flight-v5/media/release/sync.csv)），不混用旧数据或旧 153 MB 审阅包。1200 Hz 日志记录离地约 2.991 s、首次触地 18.855 s。两侧联动的派生接触模型并非原 XML，四个轮地接触对未经实胎标定。初始未预压、零载；此后离地前及触地后四轮法向总载连续为正，不等于各轮恒正，横擦积分较原版上升。[测量报告](../forge/44-reports/F5-measure.md) · [画面报告](../forge/44-reports/F5-visual.md) · [pair.sha256](../forge/evidence/product/f5-final-view-AmG1uXkm/pair.sha256)。

坡道 slope-v5 在 1200/2400 Hz 的 `2 ≤ x < 5 m` 区间分别 6512、13023 步双前轮均正载；全程至少一前轮非正载分别 1/20400、2/40800 步，不能宣称全程双正载。[坡道 v3 仅历史候审](../forge/evidence/C2-verify/hold.md)，含坡顶区间至少一前轮非正载 51/5291 步。

flight-v2 触地冲击从 587.57 升至 612.96 N，不替换；slope-v4 在 1200/2400 Hz 的 [up,down) 均全程双正载，但最低前速分别为 0.180244、0.180293 m/s，均未达 >0.2 m/s，通行失败，不替换。

[坡道 slope-v5](../forge/evidence/C2-verify/v5.md)的另一项统计以 1 N 而非 0 N 为界。项目根执行 `sh atmo_repro/dynamics/slope_v5/verify.sh`。两档在 `[up,crest)` 和 `[up,down)` 内左右前轮各步均 >1 N；质心越过 1 m 后最低前速分别为 0.238325、0.238451 m/s。窗外分别有 6、9 步至少一前轮 ≤1 N，不能称全程双正载。

- 飞行（22 s，每路 660 帧）：预倾 [1.5,2.7) s、首触 18.5425 s 起一秒，零载分别累计 436.7、260 ms，并非连续时长。
- 历史坡道 v3（17 s，每路 510 帧）：[up,crest) 左、右前轮非正载分别 22、24 步；[up,down) 统计至少一轮非正载，不是两轮同时失载。1200 Hz 影片源和 2400 Hz 复测的双正载率分别为 99.0361%、99.0644%（复测非正载 99/10581 步）。5–7 s 稳段不能代表含坡顶的全区间。坡道 v1 为步长反例，v2 因穿地撤回。

每 40 步采一帧可能漏掉短时失载。1920×1080，帧 i 从 0 起，步号 40i，时间戳 3000i，时基 1/90000。以原生步判接触，不从遮挡或桨叶混叠推断停转。飞行轮/桨半径 125/112 mm，胎软压入约 0.47 mm，有短时滑移；不声称复刻论文控制器或验证自碰、柔性、桨流、地效。

## 重跑与失配处理

Linux、Python 3.10，按[物理锁](../../atmo_repro/dynamics/requirements.lock)与[渲染依赖](../../atmo_repro/visual/requirements.txt)隔离环境。核实包记录两环境 MuJoCo 分别为 3.3.7、3.17.0，NumPy 2.2.6；视觉还用 EGL、Pillow、ffmpeg、ffprobe。以下从项目根使用已有环境，不开启优化；输出名须未占用。出现差异即停，保留新目录，不覆盖基线。

```bash
set -eu
p=atmo_repro/.venv/bin/python; d=atmo_repro/dynamics; v=atmo_repro/visual
$p -B "$d/check_air.py" run replay-air-new 1200
for f in scene.xml dynamics.csv state.csv; do
  cmp replay-air-new/$f deliverables/atmo/flight/sim/$f
done
"$v/.venv/bin/python" -B "$v/flight_check.py" release
```

上文 `release` 仅指复核目录，不代表放行。[飞行复跑](../forge/evidence/AD-flight/repeat.log)。

## 坡道失败证据（不发布）

坡道 v1：以质心位置剔除坡段两端各 0.25 m，上、下坡稳段后桨合切向力约 9.19、1.73 N；末秒两后轮载荷始终零，末样本前臂约 1.571、后臂约 −0.00171 rad，后桨各 12.296 N，前速 0.769 m/s。

[补充核实](../forge/evidence/C2-verify/final.md)：坡道 v1 若改按实际坡块双轮承载筛选，上、下坡分别约 9.215、1.691 N，统计窗口不同。

v1 [半步表](../forge/evidence/AD-slope/half/dynamics.csv)与1200 Hz 原表分别按连续满足 `min(load_FL,load_FR) ≤ 1 N` 的最大行数除以采样率。两档全程最长段不在同一位置：1200 Hz 自 7.74917 s 起为 12 步（10 ms）；2400 Hz 的 454 步在坡脚 3.34625 s、质心 x≈1.824 m 起持续 189.167 ms，超过 100 ms。该窗口前轮合载最低仍有 22.741 N，是交替卸载。若改查两轮同时零载，两档最长均 2.5 ms。不能换指标宣布步长收敛。

## B-I 与 I2：+Y 降阶原型，不控制影片

[旧版留存模块](../forge/evidence/audit/bcheck/atmo_ai/)：run.py 训练和统计，run_tests.py 检查反例，run_loop.py 串联 vision.py、policy.py、plant.py。每 20 ms 更新带噪 IMU 与气压，每五拍采 80×80 RGB；文本限红蓝目标、保持和降落等指令。308 参数任务分类器与状态估计经安全门送传统控制，可叠加 PPO 调臂残差。每拍推进四子步，再取观测；裁判事后评分。[干预](../../deliverables/ai/run/intervention.json)在同估计下改变颜色、词或输出头可改变下一拍推力。

Linux x86_64，核实环境 Python 3.10.12、NumPy 2.2.6、cv2 5.0.0，全量预留 21 GiB。旧 B-I 源码和现行 I2 结果不可混跑。项目根执行 `bash docs/forge/evidence/C2-check/check.sh` 比对当前 +Y 代码、独审 I2 快照与四份结果，不启动训练。

- [权重](../../deliverables/ai/models/)与[重载](../../deliverables/ai/run/reload.json)：PPO 种子 11、23、37、53、71，各 8×4 回合。共用 100 个健康场景，传统与 PPO 均全完成，稳定性未胜，代理能耗差 +0.00029265，非 Wh。任务模型 INT8 存储、加载反量化，不是整数加速。
- [传感对照](../../deliverables/ai/vision/metrics.json)：固定轨迹遮挡 150 帧，单目失锁 150、四目 0；闭环遮主图地标 1 s，每精度单/四目正常完成 0/10、10/10。下视加三倾斜视角，非真实鱼眼标定。桌面正常传感至动作 p95 约 196/513 μs，四目遮挡有超 20 ms；父进程峰值 107164 KiB。8 GB、64 GB、6 TOPS 只是预算，近名产品不证明同型。
- [输入反例](../../deliverables/ai/run/negative.json)含黑图、错时、丢帧、未知指令；主图全黑仍失效。旧版地面拒飞，空中持续 15 拍失效锁定迫降；不推广至所有阶段。健康报告是延迟 100 ms 的模拟真效率，不是故障辨识。
- [故障矩阵](../../deliverables/ai/run/faults.json)与[重计](../forge/evidence/C2-verify/results.log)：传统控制下 15 组合 × 两效率 × 地空 × 两臂策略 × 3 场景。地面 180 拒飞；空中锁臂 45 迫降、39 撞击、6 超时，独立臂 48 迫降、42 撞击，续飞 0。额外三次仅 FL+RR 同停，无诊断可撞，不是断叶振动试验。

## B-R 与 I2：限定原型通过

[分版核实](../forge/evidence/C2-verify/withdraw.md)：旧 B-R 异步许可过期，冻结版 9885fde8 迟报错放 6/32，I2 84cebffa 同测 0/32，正常均 8/8。当前 evaluation、differences、faults、launch 对应 I2，不是旧版档案，也不证明通用安全。

## B-X 与 V：独立证据，不并入旧 B-I

- [B-X 入口](../../atmo_ai/xaxis/__main__.py) · [汇总](../../deliverables/ai/xaxis/summary.json) · [清单](../forge/evidence/B-X.sha256)。732 条压缩轨迹来自镜像 ±X 降阶模型，平地展开起步，不是影片的多体求解。旧 X 独审不继承 I2。空中延迟真标签下独立臂、锁臂各 33/90 迫降；未知故障下各 11/90 续飞，含零效站的案例均失败。完全失推子集各 0/45。B-X2 与 R2 已复算，非再训练。±X 空中救回 88/360，矩阵失败 452/732；+Y 空中续飞 0，不能混轴。[R2 对照](../forge/44-reports/B-R2.md)：排除指定元数据后，X、Y 模型和 Y 运行结果分别 736、12、1256 件逐字节相同。两轴各 240 条门控中，当拍无推力无离地 72、正常起飞 24、+1/+2 各 48 有推力未离地应急、+3 已离地应急 48，不能统称拒飞。
- [V 运行模块](../../atmo_vlm/runtime.py) · [依赖锁](../../deliverables/vlm/requirements.lock) · [单图实测](../../deliverables/vlm/smoke1/result.json)：回答 `Left.`，load_s 为 1.744，startup_s 为 5.794。方向任务独审失败：英文全答左，完成 2/4，中文拒绝 4/4，合计放行 2/8。[迟报门控](../../deliverables/vlm/late/run1.json)复用一次回答，16 拒、4 放，20/20 判定符合预期，不是新增推理或板端验证。π1、Skydive 仅作参考。
- [Portable-B 原型包](../forge/evidence/portable-B/Portable-B.tar.gz)（59,957 字节）解包后可复跑，需预装 Python、NumPy、OpenCV 及配套系统库。约 153 MiB 的审阅包无代码。原型仅做桌面仿真，非实机验证；+Y 含 PPO，±X 无 PPO，包内不含 SmolVLM。[复跑说明](../forge/44-reports/Portable-B.md) · [跨环境独立复验](../forge/evidence/product/portable-product-tFwBItU5/independent-review.md)：±X 的 732 条结局一致，部分数值有微小浮点差异。

## 为什么旧片不能作对照真值

[旧片观察](../forge/evidence/product/old-visual-review.md) · [三帧独审](../forge/evidence/audit/cold-pose.md) · [三联图](../forge/evidence/product/old-pose-triad.jpg)。旧根片从 0 计，第 373、467、935 帧看似竖起。同机位重投影中，位置混入四元数切片时上轴倾角依次约 77.834°、101.436°、81.604°，正确取值约 0.071°、3.025°、1.758°。这能解释异常，不证明唯一生成版本或真实翻滚。旧 Gazebo 合辑 35.75 s 仅 128 帧，有遮挡、切场、时戳回退，最大间隔 8.6875 s。装饰轮桨、接触标记和分段采样不能证明连续受力。查档只用[专题 05](05-archive.md)的只读校验。
