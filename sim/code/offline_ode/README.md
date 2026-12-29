# ATMO 陆空两模态无人机 —— 论文方法的离线闭环仿真

按论文 *"ATMO: an aerially transforming morphobot for dynamic ground-aerial transition"*
(Commun. Eng. 4:74, 2025) 的 **dynamic wheel landing** 流程，复用官方仓库
[mandralis/ATMO](https://github.com/mandralis/ATMO) 的动力学与 MPC 公式，
做一个**不依赖 ROS2 / PX4 / 真机**、可以一键跑通的闭环仿真。

## 一键运行

```bash
bash sim/run_all.sh
```

产物（`sim/out/`）：

| 文件 | 内容 |
|---|---|
| `landing_ge.png` | 完整动轮着陆仿真（4 联图：x-z 路径、倾角与代价混合、速度与地面效应、四推力） |
| `landing_noge.png` | 同一任务、关闭地面效应的对照组 |
| `compare_ge.png` | 两组对比（高度、路径、倾角、着陆前垂直速度） |
| `*.npz` / `summary_*.txt` | 全状态/控制量时间序列与着陆指标 |

单步：

```bash
python3 sim/run_landing.py --ge on   --verbose   # 含地面效应
python3 sim/run_landing.py --ge off  --verbose   # 对照组
python3 sim/plot_compare.py                      # 对比图
```

## 与论文的对应关系

| 论文 | 本仿真 |
|---|---|
| 7 刚体模型，proNEu 生成，12 状态 `x=(p,θ,v,ω)`，φ 为运动学参数 | 直接 exec 官方 `atmo/mpc/dynamics.py`（仅把 SX 换成 MX/SX 适配 NLP），`atmo_model.py` |
| NMPC：`min ∫ αL1+(1-α)L2`，`0≤u≤1`，RK4 多重打靶，`N=10, tf=1.2 s` | `nmpc2.py`：同一 OCP，α 为参数，CasADi+IPOPT(`expand` 代码生成 + 热启动) |
| `Q1=diag(1,1,1,10,10,18,.1,.1,.8,1.5,2.7,2.0)`，`Q2` 只保留角速度项 | 直接取官方 `parameters.py` 的 `Q_mat / Q_mat_near_ground` |
| 代价混合 `α=f_z(z)·cosφ`，`f_z` 在 z*=0.40 m 到地面之间线性过渡 | `mission.py`（复刻 `MPCBase` 的 `z_schedule`/`timer_callback`） |
| 状态机：1.2 m 开始变形、z* 进入近地、u_ref 以 0.15/s 递减、落地转驱动 | `mission.py` + `plant.py`（着陆后单轨驱动模型） |
| 近地气动：φ=50° 推力 +20%，60° +10%，70° 吸力 −15%（Fig.3c） | `ge.py`：`T_eff/T = 1+A(φ)·exp(-h/0.15)`，A 由论文数据点插值 |
| 触地 | 弹簧-阻尼接触 + 轮胎摩擦（`plant.py`） |

## 复现结果（本机实测）

| 工况 | 着陆时刻 | 触地垂直速度 |
|---|---|---|
| 地面效应 ON | 10.05 s | **0.378 m/s** |
| 地面效应 OFF | 10.05 s | **0.495 m/s** |

- 地面效应使触地速度降低约 24%，与论文"近地增推让着陆更柔和"一致。
- 变形在 1.2 m 触发，倾角 0→46° 同时 x 前飞、z 保持 0.45 m/s 下降；`α` 从 1 平滑降到 0，
  近地代价只惩罚角速度（对应论文 Q2）。
- 触地后切驱动模式，倾角继续到 85°，以 0.8 m/s 前驶。
- 附注：把近地下降速度降到 0.25 m/s（触地倾角 ~64°）时，两种工况触地速度分别升到
  0.699 / 0.648 m/s——即论文 Fig.3c 警告的"70° 附近吸力"，此时大倾角着陆反而更硬。

## 已知限制

- 官方 `*_sim.py` 只是 PX4 SITL + Gazebo 的 ROS2 消息管道，且仓库未附带 ATMO 的 SDF 模型；
  本机没有 ROS2 Foxy/PX4，故按论文公式做了等价的离线闭环仿真，而非跑官方 SITL。
- 求解器用 IPOPT（`expand`，30–200 ms/次）替代机上 acados SQP_RTI（论文 143 Hz）。
- 地面效应与接触模型是论文数据的近似；无风扰、无传感器噪声、无电机/姿态内环延迟。
- 官方 `parameters.py` 有一处顺序 bug（`T_max` 在 `kT` 之前使用），`atmo_model.py` 在加载时
  延迟该行求值，未改动仓库文件。

## 文件

```
sim/
  atmo_model.py   论文动力学加载（官方 dynamics.py -> CasADi 函数）+ 几何
  dyn_sx.py       SX 版动力学（用于代码生成的 OCP/求解）
  ge.py           地面效应推力模型
  plant.py        被控对象：12 状态动力学 + 地面效应 + 触地接触 + 驱动模式
  nmpc2.py        论文 NMPC（α 混合代价、RK4、u∈[0,1]），IPOPT + expand
  mission.py      参考轨迹/状态机（复刻 MPCBase）
  run_landing.py  闭环主程序（着陆 + 驱动，出图、存 npz）
  plot_compare.py 地面效应开/关对比图
  run_all.sh      一键跑通
```
