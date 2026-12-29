# 模型一致性：Gazebo m4 与 MuJoCo ATMO

> 证据来源：`gazebo_sim/check_model_consistency.py`、`gazebo_sim/out/model_consistency.txt`、
> `gazebo_sim/out/wheel_contact_evidence.txt`、`px4_sitl/out/m4_verification.txt`。
> 2026-10-27：MuJoCo **未运行**；以下 MuJoCo 结论仅来自 XML/源码静态检查。

## 1. 角色划分

| 模型 | 用途 | 动力学边界 |
|---|---|---|
| 官方 `m4.sdf` | 几何/质量/旋翼参数来源 | 原始轮盘为水平盘，不能直接作为滚动轮证据 |
| `gazebo_sim/px4_models/m4/m4.sdf` | PX4 悬停/Offboard 验证 | 两臂固定零位；四轮只做静态接触；无变形/轮驱 |
| `mujoco_sim/atmo.xml` | 两臂 ATMO 物理模型 | 臂可动、轮可驱；本轮未重跑 |
| `mujoco_sim/atmo_split.xml` | 四臂 split 扩展模型 | 非官方拓扑；本轮未重跑 |

## 2. 已对齐的物理量

| 项 | Gazebo m4 hover | MuJoCo ATMO | 结果 |
|---|---:|---:|---|
| 总质量（不含 IMU） | 5.488 kg | 5.488 kg | PASS |
| 含 IMU 质量 | 5.503 kg | 未建模 IMU | 差异已解释 |
| 机体质量 / 质心 z | 2.33 kg / 0.073 m | 2.33 kg / 0.073 m | PASS |
| 两臂模型单臂质量 | 0.841 kg | 0.841 kg | PASS |
| split 单臂质量（1 轮 1 桨） | 0.4205 kg | 0.4205 kg | PASS |
| 轮质量 | 0.348 kg | 0.348 kg | PASS |
| 轮半径 / 半宽 | 0.127 / 0.0285 m | 0.127 / 0.0285 m | PASS |
| 轮轴 | Y | Y | PASS |
| 旋翼站位 | (0.165, ±0.2047) 等 4 点 | 同左，误差 0.2 mm | PASS |
| 最大总推力 | 112.27 N | 112.60 N（4×28.15） | PASS（0.3%） |

## 3. 接触证据

纯刚体 `m4_chassis.sdf`（去插件）在纯地面世界：

- `base_link` 世界 z=0；
- 四轮中心 z≈0.1285 m，轮半径 0.127 m；
- 四个 `wheel*_collision` 均与 `ground_plane` 接触，深度 4.5–5.8×10⁻⁷ m；
- 没有机架/臂接触。

原始证据：`gazebo_sim/out/wheel_contact_evidence.txt`。

轮驱开环测试（`m4_ground.sdf`，0.3 N·m/轮，无位姿/速度写入）：四轮持续接触，机体 z≈-0.00145 m，roll/pitch <2.1e-4 rad；x 前进 45.539 m，四轮平均 R·Δθ=45.438 m，滑移比 0.9999。证据：`gazebo_sim/out/wheel_drive_evidence.txt`。边界：无速度闭环、无转向、无 PX4 轮驱通道。

**不要用 `gz model -p` 判断着地**：它返回模型顶层坐标，存在偏移；应使用 `pose/info` 中的 link 位姿和 `physics/contacts`。

## 4. 旋翼受力

- Gazebo：4×`libgazebo_motor_model.so`，`maxRotVelocity=1401`，`motorConstant=1.43e-5`；单桨 Tmax=28.07 N。
- MuJoCo：`KT=28.15 N/unit`；四桨合计 112.60 N。
- 方向：Gazebo 0/1=CCW、2/3=CW；PX4 CA 的 `KM` 按 CCW 正、CW 负配置。
- **差异**：MuJoCo `flight_ctrl.py` 用“四桨等推力 + 机体等效力矩”近似，不模拟单桨饱和、反扭分配和电机时间常数；因此只能算等效合力/合力矩一致，不是完整执行机构一致。

## 5. 控制链路

| 环节 | Gazebo/PX4 | MuJoCo |
|---|---|---|
| 外环 | PX4 位置/速度控制器 | 几何位置/速度控制器 |
| 分配 | PX4 CA_ROTOR0..3（FRD，KM ±0.018） | 四桨等推力 + 等效力矩 |
| 姿态 | PX4 角速率环 | 旋转矩阵误差 PD |
| 轮/臂 | 悬停模型禁用辅助通道、臂 fixed | 控制器保持零位，轮 ctrl=0 |

## 6. 刻意差异（不能消除）

1. **悬停模型固定臂**：避免未驱动的臂塌落、机架撑地；变形行为必须另建模型。
2. **split 是四臂扩展**：官方只有两臂，split 不能作为 ATMO 原始机构证据。
3. **MuJoCo 未重跑**：旧视频/数字是修正前模型，禁止引用。

## 7. 复现

```bash
/usr/bin/python3 gazebo_sim/check_model_consistency.py
# 期望 RESULT: PASS
```

接触证据采集（需要运行 Gazebo 静态世界）：`gz topic -e /gazebo/default/pose/info` 与
`/gazebo/default/physics/contacts`，解析脚本与输出见 `gazebo_sim/out/wheel_contact_evidence.txt`。
