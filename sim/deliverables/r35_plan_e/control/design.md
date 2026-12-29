# 方案 E（R35）放宽门禁混合控制设计规范：四轮贴墙爬升、90° 竖墙冲刺与地面上墙过渡

> **定位与只读声明**：本文档面向**方案 E**，保持现行硬件（R9 装配 `deliverables/r9/props/1215_R9_1170-3.zip`、HW2 物理参数 `deliverables/r11/hw2/physics/HW2.json`、双 4S 电池与执行器限幅）及真实 **MuJoCo 1200 Hz 自由基座物理**完全不变。全部门禁分析与符号推导严格核自只读历史源码与遥测，未修改 `atmo_r34/`、`deliverables/r34/` 或任何 R17 文件。本文档作为 `atmo_r35/` 的控制实现蓝图。

---

## 1. `atmo_r34` 控制接口、符号契约与场景限制核查

### 1.1 `ClimbPlant` 关键控制与观测接口

核查自 [atmo_r34/plant.py](../../../code/atmo_r34/plant.py)（1200 Hz 原生子步 `DT_SUB = 1/1200 s`，每 24 子步 50 Hz 控制更新 `DT_CTRL = 0.02 s`）：

- **输入命令字典**（`plant.step_direct(cmd)` → `_control(cmd)`，[plant.py](../../../code/atmo_r34/plant.py#L964-L980)）：
  - `tilt_deg`（len 4，`FL, FR, RR, RL` 对应站点 `('14','136','245','354')`）：映射为 `d.ctrl[::4] = -SIDE * deg2rad(tilt_deg)`，其中 `SIDE = [+1, -1, -1, +1]`。物理关节限位 `[-1°, 91°]`，推荐指令域 `[0°, 90°]`，`kp=180, kv=7.5, |τ_tilt| <= 6.0 N·m`。
  - `swing_deg`（len 4，默认全 0）：映射为 `d.ctrl[1::4] = deg2rad(swing_deg)`。物理限位 `±6°`，推荐 `[-5°, +5°]`，`kp=65, kv=4, |τ_swing| <= 1.56 N·m`。**几何不变量**：`swing` 轴与 `wheel`/`prop` 旋转轴严格平行，无法改变推力轴或轮轴方向（沿机头 `X_b` 的推力分量在 `δ=0°` 时恒为 0）。
  - `wheel_rad_s`（len 4）：映射为 `d.ctrl[2::4] = clip(SIDE * wheel_rad_s, -6.042, +6.042)`。**正号含义**：在 `belly` 朝向下，`wheel_rad_s > 0` 驱动车辆沿墙面切向 `+T` 向上；在 `back` 朝向下，`wheel_rad_s < 0` 才沿 `+T` 向上（见 [controllers.py](../../../code/atmo_r34/controllers.py#L40-L46)）。单轮额定力矩 `0.278581 N·m`（恒转矩平台 `|ω_w| <= 4.4305 rad/s`，对应单轮牵引上限 `F_{w,max} = 1.7521 N`），空载速度上限 `6.042 rad/s`。
  - `prop_rad_s`（len 4）：映射为 `d.ctrl[3::4] = SPIN * clip(prop_rad_s, ...)`，其中 `SPIN = [+1, -1, +1, -1]`。
    - `prop_mode == "wheel_only"`：强制清零。
    - `prop_mode == "pos_prop"`：限幅 `[0, 1600]` rad/s；反演公式见 `thrust_to_prop_cmd`（[plant.py](../../../code/atmo_r34/plant.py#L86-L97)）：`w = sqrt(F / KF)`，`cmd = w + (KQ * F) / 0.009`。
    - `prop_mode == "rev_prop"`：限幅 `[-1600, +1600]` rad/s；反向效率 `eta_rev`（如 `0.70` / `1.00`），负推力反演 `w = -sqrt(|F| / (KF * eta_rev))`。
- **常用硬件与电气物理常数**（核自 [atmo_r11/hw2/physics/\_\_init\_\_.py](../../../code/atmo_r11/hw2/physics/__init__.py#L17-L32) 与 `deliverables/r34/theory_design.md`（未入库：`deliverables/r34/theory_design.md`））：
  - 总质量 `m = 6.2808 kg`，总重 `W = 61.6146 N`，轮半径 `R_w = 0.159 m`，半宽 `0.019 m`，前后轮轴距 `x_F = +0.3241 m, x_R = -0.3242 m`。
  - `KF = 1.98e-5 N/(rad/s)^2`，`KQ = 0.019 m`，`KT = 0.0108516 N·m/A`，`RM = 0.015 Ω`，`GEAR = 208/24`。
  - **4S 满电（SOC=1.0, 16.8 V）稳态上限**（受母线压降 + 反电动势自然限制，非 65 A/80 A 限流）：
    - 四桨正推：`28.531 N/桨`（合 `114.124 N`，整机推重比 **`1.852`**），电机电流 `51.96 A`；
    - 四桨反推（`η_rev=0.70`）：`-22.133 N/桨`（合 `-88.534 N`），电机电流 `40.75 A`；
    - 四桨反推（`η_rev=1.00`）：`-28.531 N/桨`（合 `-114.124 N`），电机电流 `51.96 A`；
    - 仅双桨正推 / 反推(`0.70`)：`32.720 N/桨` / `-24.698 N/桨`。
- **可读实时状态**：`plant.wall_load`（len 4，仅对 `wall_0` 的法向反力，N）、`plant.load`（len 4，对任意表面的法向反力）、`plant.attitude_errors()` → `(head_err_deg, max_roll_err_deg)`、`plant.obs`（`t, pos, vel, gyro, rpy, s_T, v_T, v_N, wheel_rad_s, prop_rad_s, tilt_deg, wall_loads, touch`）、`plant.data.contact`（含 `floor_id` 接地检测）、`plant.power["flight"]` / `plant.motor_A` / `plant.esc_A`。

### 1.2 `belly` vs `back` 朝向与倾转/推力符号速查表（防踩坑铁律）

在 `base` 系中，`α` 越大，轮子向机身腹侧（`-Z_b`）伸出越远（`α=0°` 时轮心 `w_z=+0.0862 m`；`α=45°` 时 `-0.1185 m`；`α=90°` 时 `-0.2626 m`）。定义俯仰角偏差 `δ` 为机身 `+X_b` 相对墙切向 `+T` 绕 `+S`（世界 `+Y` 左向）的旋转（`δ > 0` = 机头扎向墙内，`δ < 0` = 机头翘离墙面）。

| 朝向 (`orientation`) | `q0`（无偏航、`δ=0`） | 腿长差与 `δ` 符号 | 推力方向与 `F_j > 0` 效应 | 产生 `+T` 沿坡向上推力的组合 | **无非轮碰撞 `α` 硬域** | 几何最大 `\|δ\|` |
|---|---|---|---|---|---|---|
| **`belly`（正扣）** | `ry = -θ + δ` | `α_f < α_r` ⇒ **`δ > 0`**（低头）<br>`α_f > α_r` ⇒ **`δ < 0`**（抬头） | `F_j > 0` 沿 `+Z_b ≈ +N`（**减载离墙**）<br>`F_j < 0` 沿 `-Z_b ≈ -N`（**压墙加载**） | 正推 + `δ > 0`（`α_f < α_r`）<br>反推 + `δ < 0`（`α_f > α_r`） | **`[24.7°, 90.0°]`** | **`±24.4°`** |
| **`back`（背贴）** | `_quat_back(θ, δ)` | `α_f > α_r` ⇒ **`δ > 0`**（抬机腹离墙）<br>`α_f < α_r` ⇒ **`δ < 0`**（机头扎向墙） | `F_j > 0` 沿 `+Z_b ≈ -N`（**压墙加载**）<br>`F_j < 0` 沿 `-Z_b ≈ +N`（**减载离墙**） | 正推 + `δ < 0`（`α_f < α_r`）<br>反推 + `δ > 0`（`α_f > α_r`） | **`[0.0°, 24.9°]`** | **`[-4.8°, +3.4°]`** |

**关键力矩符号（`belly` 朝向下）**：
- **俯仰**（`r × F`，前 `x_F = +0.324 m`、后 `x_R = -0.324 m`）：
  - 正推（`F > 0`）：**后桨增推 ⇒ 压机头（`δ` 增大）**；前桨增推 ⇒ 抬机头（`δ` 减小）。
  - 反推（`F < 0`）：**前桨加反推 ⇒ 压机头（`δ` 增大，前轮加载）**；后桨加反推 ⇒ 抬机头（`δ` 减小，后轮加载）。
- **偏航**（继承自 [controllers.py](../../../code/atmo_r34/controllers.py#L140-L143)）：在倾转角 `α` 下，`+x*sin(α)*SPIN*ΔF` 远大于气动反扭 `-KQ*ΔF`，因此 `head_y > 0`（机头偏左）时需 **负 `dy * SPIN`** 使其右转（FL/RR 减、FR/RL 加）；同时配合轮端差速 `steer = kp_yaw * head_y + kd_yaw * omega_N`，左轮减、右轮加。
- **滚转**：`n_l = L_FL + L_RL`, `n_ri = L_FR + L_RR`；左侧重时减小左侧正推（或增加左侧反推压载）符号相反，需在控制器里按推力符号分支处理。

### 1.3 `scene.py` 与 `plant.py` 支持 90° 竖墙及大 `δ` 的必要放开项

1. **`atmo_r34/scene.py` 第 84–85 行硬限制**：
   ```python
   if not (0.0 < th_deg < 90.0):
       raise ValueError(f"theta_deg must be in (0, 90), got {theta_deg}")
   ```
   **验证**：`wall_frame(90.0)` 的数学公式本身**完全良定无除零**：`T = [0, 0, 1]`, `N = [-1, 0, 0]`, `ry = -π/2`, `center = [4.05, 0, 12.0]`（即竖直墙面 `x = 4.0`），`rotated_gravity(90.0) = [-9.81, 0, 0]`，`plant.py` 中 `z_com_phys` 在 `gravity_proxy=True` 下也正确退化为 `s_com`。
   **`atmo_r35/` 修改建议**：
   - 将 `wall_frame` 校验放开为 `0.0 < th_deg <= 90.0`（或显式提供 `build_wall90_model()`，把墙高 `WALL_HALF_LEN` 维持 `12 m` 或扩展到 `16 m`）；
   - 对于**地面起步→90° 竖墙过渡**，默认 `x = 4.0, z = 0.0` 是纯 90° 直角内折痕，轮半径 `0.159 m` 在 `x = 3.841` 撞墙。建议保留**纯直角竖墙基线**（主场景），另可选 `corner_radius_m` 参数建立带圆弧过渡裙边对照场景（用于区分“控制器抬头能力不足”与“直角棱面几何卡死”）。
2. **`atmo_r34/plant.py` 第 527 行隐藏限幅（极易遗漏！）**：
   `_solve_wall_pose` 中俯仰角 `gamma` 被硬裁剪在 `[-0.35, 0.35] rad = ±20.05°`。若方案 E 探索正扣极限大倾角 `|δ| ∈ (20°, 24.4°]`，**必须在 `atmo_r35/plant.py` 中放宽至 `[-0.45, 0.45] rad`（`±25.8°`）**；`trim` 裁剪 `[5.0, 90.0]` 已足够覆盖低 `α`。
3. **`ground_start` 初始化与 `reset()` 断言**（[plant.py](../../../code/atmo_r34/plant.py#L642-L647)）：
   - `ground_start=True` 时从 `z_init` 静止放于 `floor`、`x = ground_x0_m < 4.0`、`α = 90°`、桨速为 0。
   - **注意**：`ground_start=False` 时 `reset()` 仍断言 `np.all(self.wall_load > 0.0)`——对于 `α_f=25°, α_r=65°` 这类大差动初始贴墙，该断言本身依然合理（保证起点四轮贴墙）；但对于动态冲刺/飞行贴墙试验，若需从 `θ=90°` 贴墙起跑，必须配合 `rev_prop` 预旋或给予初速/脉冲，否则纯 `pos_prop` 无法满足 `t=0` 静止正载或会在第一步立即离墙。
   - 在 `atmo_r35/plant.py` 中应把 `early_stop` 默认彻底设为 `False`，并把 `OnlineStats` 替换为第 4 节的「观测记录器（Observer）」，不再在物理循环内拦截失败。

---

## 2. 为什么 R34 控制器被锁死在 8.6° / 6.4° / 10.0°–10.1°？（根因与实测证据）

基于 `deliverables/r34/scan_summary.json`、`runs/*/summary.json` 与 `raw.csv.gz` 实测统计，逐项剖析旧门禁与控制器硬编码的锁死机制：

### 2.1 R34 关键失败边界复盘（真实遥测证据）

| 工况 | R34 最高通过 / 首个失败 | 实测 `ds_base_m` | 实测 `min_wheel_N` | `peak_head / roll` | `mean_fn / ft_wall` | R34 旧门禁判 FAIL 原因 |
|---|---|---:|---:|---:|---:|---|
| `wheel_only` | **6.4°** / `6.5°` | `0.387 m` | `11.97 N` | `0.06° / 0.03°` | `61.2 / — N` | `insufficient_climb`（理论极值 `6.53°`，`6.5°` 净正力仅 ~`0.03 N`，10 s 爬升 `< 0.5 m`） |
| `pos_prop` | **8.6°** / `8.7°` | **`0.486 m`** | **`6.00 N`** | `4.83° / 3.47°` | `26.93 / 6.50 N` | `insufficient_climb`（**仅差 1.4 cm**，`v_early=0.045 < 0.05`，`rollback=0.0`！） |
| `pos_prop` (松弛尝试) | `10.0°`（46/56, `Fn=48`） | **`0.443 m`** | `0.00 N` | `4.92° / 6.45°` | `11.49 / 6.81 N` | `roll_err > 5.0°` + `wheel_unload_w0`（单帧 0 N 即判死，左前轮 `41.4%` 帧 `<0.2 N`） |
| `rev_prop` (`η=0.70`) | **9.0°** / `9.25°` | **`0.469 m`** | **`23.97 N`** | `4.92° / 4.06°` | `~104 / — N` | `insufficient_climb`（四轮稳贴 `24 N+`，`rollback=0.0`，仅差 3.1 cm！） |
| `rev_prop` (`η=1.00`) | **10.1°** / `10.25°` | **`0.505 m`** | **`26.82 N`** | `4.92° / 4.08°` | `~123 / — N` | `low_speed`（已过 `0.5 m`！仅 `v_early=0.0474 < 0.05 m/s`） |

### 2.2 五大锁死根因

1. **`head_cap_deg` + `kp_head_tilt` 强行把 `α` 拉回高角度、扼杀 `|δ|`**
   - `PosPropController`（[controllers.py](../../../code/atmo_r34/controllers.py#L69-L70) / [L123-L130](../../../code/atmo_r34/controllers.py#L123-L130)）：默认 `head_cap_deg = 4.75°`（`finalize.py` 调至 `4.85°`），一旦 `lpf_head > head_cap_deg`，`kp_head_tilt` 强行给 `af_c` 加 `0.5 * _d_alpha`（上限 `+4.0°`）、给 `ar_c` 减 `0.5 * _d_alpha`，且硬限幅 **`af_c >= 40.0°, ar_c >= 42.0°`**！
   - 这导致 Powell 优化出来的 `pos_prop`“最优角”`(59.05°, 72.24°)` 实际上只是贴着 `5°` 天花板（`init_gamma_deg = 4.917°`）的妥协解，**远未打开 `α_f ∈ [25°, 45°]`、`δ ∈ [10°, 24°]` 的真正推力区间**（理论显示正扣纯正推减载在 `δ = 19°–24°` 下沿坡推力可从 **`4.5 N` 暴增至 `18–24 N`**，可稳态爬上 **`21°+`**！）。
   - `RevPropController`（[controllers.py](../../../code/atmo_r34/controllers.py#L218-L219) / [L267-L273](../../../code/atmo_r34/controllers.py#L267-L273)）：更激进地使用 `kp_head_tilt = 5.0`（`finalize.py` 为 `4.0`）和 `head_cap_deg = 4.72°/4.85°/4.92°`，一旦弹性挠曲导致 `head_err` 越界，立刻压低 `af_c`、抬高 `ar_c` 收窄 `af - ar`，且 `max_pos_N = 10.0` 基本禁用了正负差动组合。
2. **`cf / cr` 下限与保守的 `target_fn_N` 浪费推力潜力**
   - `PosPropController` 用 `target_fn_N = 32.0 N` 仅卸掉约一半重力法向（`60.9 N`），`mean_thrust_per_N = [15.4, 15.6, 26.2, 26.5]`，前桨远未打满 4S 潜力，平均轮载高达 `~6.8 N/轮`（远高于零搓胎临界点 `1.752 N/轮`）。
3. **旧评估器与 `OnlineStats` 的一票否决硬门禁**（[plant.py](../../../code/atmo_r34/plant.py#L199-L318)、[metrics.py](../../../code/atmo_r34/metrics.py#L11-L157)）：
   - `min_load_N = 0.2 N` 零容忍（任一 0.83 ms 子步 `< 0.2 N` 即判 FAIL；连续 20 ms 触发 `early_stop`），直接封杀了低轮载减载控制（`0.5–2.0 N/轮` 微弹跳在 `solref=0.008` 下非常常见）。
   - `max_head_err_deg = 5.0°` / `max_roll_err_deg = 5.0°`（`> 5.05°` 早停）直接堵死大倾角推进路线。
   - `ds_base >= 0.5 m`、`v_early/v_mid/v_late >= 0.05 m/s`、`late_mid_ratio = 0.5`、`max_rollback_m < 0.02 m` 把临界慢爬、加速过渡期以及脉冲式攀爬全部误杀（如上表 4 个 fail 算例其实全部都在持续贴墙上爬且零回滑！）。
   - `has_ground` / `has_nonwheel` 一帧即早停，使得接近过渡与极端姿态探索根本无法观测后续恢复过程。
4. **`TransitionController` 无主动上墙能力**（[controllers.py](../../../code/atmo_r34/controllers.py#L317-L377)）：
   - 接近阶段硬编码 `tilt_deg = [90.0]*4, prop_rad_s = [0.0]*4`，且必须同时满足 `all_wall and not on_floor` 连续 3 帧才切换爬墙控制器。面对 `> 10°` 斜墙和 `90°` 竖墙，它既没有抬头力矩也没有助推，无法跨越折痕上墙（在 R34 的 `8.5°`/`9.0°` 过渡测试中甚至在刚切换后就因推力阶跃导致 `peak_head=10.6°~20.7°, roll=12.3°~47.1°` 并单轮卸载失败）。
5. **实测发现的隐藏物理机制：MuJoCo 低速粘着正则化 vs 高速库仑搓胎**
   - 核查 `deliverables/r34/runs/*/raw.csv.gz` 发现：
     - `rev_prop_e70_pass_9p00`：`v=0.054 m/s, fn=104.64 N, ft=6.025 N`；
     - `rev_prop_e100_pass_10p00`：`v=0.060 m/s, fn=123.06 N, ft=5.463 N`；
     - `pos_prop_powell_pass_8p60`：`v=0.064 m/s, fn=27.07 N, ft=6.405 N`；
     - `pos_prop_relaxed_10p00`：`v=0.044 m/s, fn=11.49 N, ft=6.814 N`。
   - **重要推论**：在硬库仑搓胎模型中，`fn=123 N`、`γ=3°–4°` 时 `ft` 应跌至 `~0 N` 甚至负值；但真实 MuJoCo 在低速爬行（`v ≈ 0.05–0.06 m/s`，侧向滑移速度仅 `~3 mm/s`）时仍处于软滑移正则化区，因此 **`rev_prop` 实测保留了 `5.46–6.03 N` 的正牵引力**！这意味着 R35 控制器中**必须把轮速 `rate` 作为一等调参变量**（对比低速稳态与高速冲刺），并如实记录 `ft_wall_N`、`fn_wall_N` 与 `wheel_slip_est_mps` 以区分真实粘着区与库仑滑移区。

---

## 3. 用于 `atmo_r35/` 的四套放宽门禁控制器设计

统一设计原则：
- **彻底移除** `head_cap_deg`、`kp_head_tilt` 强拉限制、`min_load_N` 早停钳位与非核心饱和锁；
- 仅保留**真实物理执行器限幅**（`WHEEL_MAX_RAD_S=6.042`, `PROP_MAX_RAD_S=1600`, `tilt ∈ [0°, 90°]`, `swing ∈ [-5°, +5°]`）与防止数值爆炸的**温和斜率限幅**；
- 所有控制器均暴露统一签名 `command(self, plant) -> dict` 并支持可选 `reset()` 与 `phase` 属性（供观测日志记录阶段切换）。

---

### 3.1 (a) `FreeTiltPosPropController`（正扣自由倾转纯正推减载控制器）

#### 设计目标与预期物理行为
- 面向斜墙 `θ ∈ [10°, 90°]`（主力甜点区 **`10°–25°`**），取消 `|δ| ≤ 5°` 与 `α ≥ 40°` 人为锁死，允许 `α_f / α_r` 独立扫参到 **`15°–75°`**（注：`24.7°` 以下会记录 `nonwheel_contact`，方案 E 中**不拦截、如实记录**）。
- 利用**大 `δ > 0`（`α_f < α_r`）+ 高利用率正推减载**，将单轮法向载荷压向低搓胎窗口 `[0.5, 3.0] N/轮`，同时把沿坡正推分量从 R34 的 `~4.5 N` 提升到 **`15–24 N`**。
- **物理边界预判**：
  - `10°–21°`：预计可实现**持续四轮同墙正载 + 明显加速上爬**（无扰动理论极限在 `δ≈19.4°` 时为 `21.17°`；若允许 `n ≈ 0.5–1.5 N` 微弹跳及 `δ → 24°`，短时/稳态上界可望推至 **`22°–25°`**）；
  - `25°–60°`：静态 `W·sinθ` 超过 `24°` 倾角最大纯正推沿坡分量（~`24 N`），若再强加 `F_N > W·cosθ` 会推离墙面，仅可能通过 `DynamicSurgeWallController` 延长瞬态四轮正载窗口；
  - `90°`：`W_N = 0`，任何持续正推必产生 `+N` 推离力，纯稳态 `pos_prop` 无法保持四轮贴墙。

#### 类签名与可执行伪代码

```python
class FreeTiltPosPropController:
    """R35 unconstrained belly-down positive-thrust climb controller."""

    def __init__(
        self,
        alpha_f_deg: float = 28.0,        # 独立前倾转角，无 40 deg 下限锁死
        alpha_r_deg: float = 62.0,        # 独立后倾转角，alpha_f < alpha_r => delta > 0
        f_f_N: float | None = None,       # 可选直接指定前单桨目标推力 (N)
        f_r_N: float | None = None,       # 可选直接指定后单桨目标推力 (N)
        target_fn_N: float = 48.0,        # 若 f_f/f_r 为 None，按法向合推力目标分配
        bias_fn_f_N: float = 0.0,         # 前后法向推力偏置 (N)
        rate: float = 5.8,                # 目标轮速 (rad/s)，扫参涵盖 1.5..6.042
        use_max_thrust: bool = False,     # True 时忽略 target_fn_N，直接推向 4S 可用上限
        max_per_rotor_N: float = 40.0,    # 放宽软件钳位，由 4S 反电动势/80A 自然限幅
        use_load_balance: bool = True,    # 温和四轮均载反馈（防单轮先离墙）
        kp_pitch_load: float = 0.08,
        ki_pitch_load: float = 0.06,
        kp_roll_load: float = 0.08,
        ki_roll_load: float = 0.06,
        min_wheel_guard_N: float = 0.4,   # 仅温和减推防离墙，不设硬性截断
        kp_guard: float = 0.8,
        kp_yaw: float = 3.5,
        kd_yaw: float = 0.9,
        prop_slew_N_per_tick: float = 3.0,
        alpha_min_deg: float = 15.0,
        alpha_max_deg: float = 89.0,
        # 可选在线 v_N 阻尼（离墙趋势时短暂降推拉回墙面）
        kd_vN: float = 8.0,
    ):
        ...
        self.phase = "FREE_CLIMB"

    def command(self, plant: ClimbPlant) -> dict:
        loads = lpf(plant.wall_load, alpha=0.25)
        n_f, n_r = loads[0] + loads[1], loads[2] + loads[3]
        n_l, n_ri = loads[0] + loads[3], loads[1] + loads[2]
        n_min = float(np.min(loads))

        # 1) 不再有 head_cap_deg / kp_head_tilt 强拉！保持设定最优 (af, ar)
        af = float(np.clip(self.alpha_f_deg, self.alpha_min_deg, self.alpha_max_deg))
        ar = float(np.clip(self.alpha_r_deg, self.alpha_min_deg, self.alpha_max_deg))
        cf = max(0.08, math.cos(math.radians(af)))  # 允许低 cos，不强制截在 0.25
        cr = max(0.08, math.cos(math.radians(ar)))

        # 2) 前馈推力：支持满推 / 直给 (f_f_N, f_r_N) / 法向总量分配
        if self.use_max_thrust:
            f_base = np.array([self.max_per_rotor_N]*2 + [self.max_per_rotor_N]*2)
        elif self.f_f_N is not None and self.f_r_N is not None:
            f_base = np.array([self.f_f_N, self.f_f_N, self.f_r_N, self.f_r_N], dtype=float)
        else:
            # 离墙速度阻尼仅在 v_N > 0 (向外离开墙面) 时生效
            v_N = max(0.0, float(np.dot(plant.data.qvel[:3], plant.N)))
            eg = max(0.0, self.min_wheel_guard_N - n_min)
            self._trim_fn = np.clip(self._trim_fn + self.kp_guard * eg * 0.02 - 0.5 * (eg == 0.0) * 0.02, 0.0, 20.0)
            fn_tot = max(0.0, self.target_fn_N - self._trim_fn - self.kd_vN * v_N)
            fn_f = 0.25 * (fn_tot + self.bias_fn_f_N)
            fn_r = 0.25 * (fn_tot - self.bias_fn_f_N)
            f_base = np.array([fn_f/cf, fn_f/cf, fn_r/cr, fn_r/cr], dtype=float)

        # 3) 温和俯仰/滚转均载 + 偏航混控（符号与 R34 一致）
        dp = dr = 0.0
        if self.use_load_balance:
            self._trim_p = np.clip(self._trim_p + self.ki_pitch_load * (n_f - n_r) * 0.02, -10.0, 10.0)
            self._trim_r = np.clip(self._trim_r + self.ki_roll_load * (n_l - n_ri) * 0.02, -8.0, 8.0)
            dp = 0.25 * (self.kp_pitch_load * (n_f - n_r) + self._trim_p)
            dr = 0.25 * (self.kp_roll_load * (n_l - n_ri) + self._trim_r)

        head_y, omega_N = heading_yaw_terms(plant)
        dy = np.clip(-4.0 * head_y - 1.0 * omega_N, -5.0, 5.0)
        f_tgt = np.clip(
            f_base + np.array([dp + dr + 0.25*dy, dp - dr - 0.25*dy, -dp - dr + 0.25*dy, -dp + dr - 0.25*dy]),
            0.0, self.max_per_rotor_N,
        )
        f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
        prop_cmd = thrust_to_prop_cmd(f_cmd, allow_reverse=False)

        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -2.0, 2.0))
        w_cmd = np.clip([self.rate - steer, self.rate + steer, self.rate + steer, self.rate - steer], -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(tilt_deg=[af, af, ar, ar], swing_deg=[0.0]*4, wheel_rad_s=w_cmd.tolist(), prop_rad_s=prop_cmd.tolist())
```

#### 参数初值与调参范围

| 参数 | 推荐初值（15° 墙） | 推荐初值（20° 极限） | 扫参范围 | 作用 |
|---|---:|---:|---|---|
| `alpha_f_deg` | `35.0` | `25.0` | `[15.0, 65.0]`（步长 5°） | 越低越增大 `δ` 与 `cos(α_f)`（`<24.7°` 观测非轮碰撞） |
| `alpha_r_deg` | `58.0` | `65.0` | `[45.0, 82.0]`（步长 5°） | 与 `alpha_f` 拉开差值决定几何 `δ`（`±24.4°` 上限） |
| `target_fn_N` | `50.0` | `52.0` | `[35.0, 62.0]` 或 `use_max_thrust=True` | 贴近 `W·cosθ - 4·n_tgt` 实现低搓胎减载 |
| `f_f_N / f_r_N` | `(18.0, 28.0)` | `(14.0, 30.0)` | `[0.0, 35.0]` | 绕过 `cos` 换算直接扫最优力矩配平（后桨略大稳 `δ>0`） |
| `rate` | `4.0` | `4.4` | `[1.5, 6.042]` | `≤4.43` 保恒转矩拐点；对照 `6.042` 检验高速空转 |
| `kd_vN` | `8.0` | `12.0` | `[0.0, 20.0]` | 抑制离墙微弹跳，延长 4 轮同时正载时长 |

---

### 3.2 (b) `FreeTiltRevPropController`（自由倾转可逆桨控制器：压墙 / 差动 / 背贴减载三模）

#### 设计目标与预期物理行为
- 针对研究型可逆桨（`η_rev = 0.70` 与 `1.00`），彻底取消 `head_cap_deg`、`kp_head_tilt` 与 `max_pos_N=10.0` 限制，统一支持三种物理机制迥异的模式：
  1. **`belly_press`（正扣全负推压墙，默认主模）**：`α_f > α_r`（`δ < 0`），允许 `α_f ∈ [55°, 89°]`、`α_r ∈ [25°, 70°]`、`δ` 放开至 `-24°`。**关键调参发现**：优先配合**低速爬行 `rate ∈ [1.0, 3.5] rad/s`** 以利用 MuJoCo 低侧向滑移粘着区（实测 R34 在 `fn=123 N` 下仍保留 `ft=5.46 N`！），同时测试**“高前低后” `α_f=80°–88°, α_r=35°–55°`** 减小前轮压载与搓胎角。
  2. **`belly_diff`（正扣差动/正负混推探索）**：`f_f_N` 与 `f_r_N` 完全解耦（域 `[-45, +35] N`），支持“前轻后重反推”（把压墙集中到高倾转/短臂侧）、“前正拉后负压”（探索动态抬头冲击，注：在 `δ < 0` 时前正推沿坡为 `-T`，适合瞬态翻转或 `DynamicSurgeWall` 借势，不适合稳态直爬）以及“动态切换 `α_f/α_r`”。
  3. **`back_unload`（背贴反推减载）**：切换 `plant.orientation="back"`，取 `α_f > α_r`（`α ∈ [0°, 24.9°]`, `δ ∈ [0°, +3.4°]`），施加负推（`F < 0` 沿 `-Z_b = +N` 减载消搓胎），对标 `theory_design.md` 预测的 **`9.0°–9.5°`（甚至放开碰撞后更大 `α` 探索）**。

#### 类签名与可执行伪代码

```python
class FreeTiltRevPropController:
    """R35 unconstrained reversible-prop controller (belly_press / belly_diff / back_unload)."""

    def __init__(
        self,
        mode: str = "belly_press",        # "belly_press" | "belly_diff" | "back_unload"
        alpha_f_deg: float = 80.0,        # belly: af > ar (delta<0); back_unload: af > ar (delta>0, <=24.9)
        alpha_r_deg: float = 48.0,
        f_f_N: float = -35.0,             # 支持 [-50, +35] N 解耦（allow_reverse=True）
        f_r_N: float = -35.0,
        eta_rev: float = 0.70,            # 0.70 或 1.00
        rate: float = 2.8,                # 重点覆盖低速粘着区 [1.0..4.0] 与满速 [5.8..6.042]
        use_load_balance: bool = True,
        kp_pitch_load: float = 0.10,
        kp_roll_load: float = 0.08,
        kp_yaw: float = 4.0,
        kd_yaw: float = 1.0,
        max_pos_N: float = 35.0,          # 取消旧 10 N 封顶，允许差动混推
        max_neg_N: float = -50.0,         # 由 4S 反电动势/65A 自然限幅
        min_wheel_guard_N: float = 0.8,   # 低载时仅温和加反推(belly)或减反推(back)
        kp_guard: float = 1.0,
        prop_slew_N_per_tick: float = 3.0,
        # 可选：周期性差动倾转/推力微扰（探索脱困或高角蠕动）
        osc_amp_alpha_deg: float = 0.0,
        osc_freq_hz: float = 0.0,
    ):
        ...
        self.phase = f"REV_{mode.upper()}"

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        loads = lpf(plant.wall_load, alpha=0.20)
        n_f, n_r = loads[0] + loads[1], loads[2] + loads[3]
        n_l, n_ri = loads[0] + loads[3], loads[1] + loads[2]
        n_min = float(np.min(loads))

        # 1) 不再有 head_cap_deg 压制；可选低频微摆
        da_osc = self.osc_amp_alpha_deg * math.sin(2.0 * math.pi * self.osc_freq_hz * t) if self.osc_freq_hz > 0 else 0.0
        af = float(np.clip(self.alpha_f_deg + da_osc, 0.0, 90.0))
        ar = float(np.clip(self.alpha_r_deg - da_osc, 0.0, 90.0))

        # 2) 按朝向确定压墙/减载方向符号 s_press (+1 表示负推压墙，-1 表示负推减载)
        s_press = 1.0 if plant.orientation == "belly" else -1.0
        eg = max(0.0, self.min_wheel_guard_N - n_min)
        self._guard = np.clip(self._guard + self.kp_guard * eg * 0.02 - 0.3 * (eg == 0.0) * 0.02, 0.0, 12.0)

        # 均载符号：压墙侧(s_press=+1)轮轻时加负推(减小 F)；减载侧(s_press=-1)轮轻时减负推(增大 F)
        dp = dr = 0.0
        if self.use_load_balance:
            dp = np.clip(s_press * self.kp_pitch_load * (n_f - n_r), -8.0, 8.0)
            dr = np.clip(s_press * self.kp_roll_load * (n_l - n_ri), -6.0, 6.0)

        head_y, omega_N = heading_yaw_terms(plant)
        dy = np.clip(-4.0 * head_y - 1.0 * omega_N, -5.0, 5.0)
        f_base = np.array([self.f_f_N, self.f_f_N, self.f_r_N, self.f_r_N], dtype=float) - s_press * self._guard
        f_tgt = np.clip(
            f_base + np.array([dp + dr + dy, dp - dr - dy, -dp - dr + dy, -dp + dr - dy]),
            self.max_neg_N, self.max_pos_N,
        )
        f_cmd = slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick)
        prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=self.eta_rev, allow_reverse=True)

        # 轮速方向随 belly(+)/back(-) 切换
        w_sign = 1.0 if plant.orientation == "belly" else -1.0
        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -2.0, 2.0))
        w_cmd = np.clip(w_sign * np.array([self.rate - steer, self.rate + steer, self.rate + steer, self.rate - steer]), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(tilt_deg=[af, af, ar, ar], swing_deg=[0.0]*4, wheel_rad_s=w_cmd.tolist(), prop_rad_s=prop_cmd.tolist())
```

#### 参数初值与调参范围

| 模式 | `alpha_f / alpha_r` 初值 | `f_f_N / f_r_N` 初值 | `rate` (rad/s) | 扫参重点与预期行为 |
|---|---|---|---:|---|
| **`belly_press`**（低速粘着） | `82° / 50°`（亦测 `65°/40°`, `78°/62°`） | `-35 / -35`（4S 自然上限） | `1.5–3.5` | 拉大 `|δ|` 到 `10°–20°`，验证 R35 突破 R34 `9.0°/10.1°` 到底能爬到 `12°–16°` 还是受限于 `v_slip` 搓胎 |
| **`belly_diff`**（前后差动） | `85° / 42°` | `-15 / -35` 及 `0 / -35` | `2.0–4.5` | 探索前桨降载避搓胎 + 后桨主推；对比 `max_pos_N=35` 混推对抬头力矩的副作用 |
| **`back_unload`**（背贴减载） | `23.5° / 5.5°` | `-14 / -14`（`≤-22` 扫参） | `4.0–5.8` | 理论 `9.0°–9.5°`；放开碰撞后可测 `30°/10°` 查看 `δ` 上探能力 |

---

### 3.3 (c) `DynamicSurgeWallController`（临界墙角 / 90° 竖墙动态脉冲冲刺控制器）

#### 设计目标与预期物理行为
- **直面物理现实**：在 `θ = 90°` 竖墙上，`W_T = 61.61 N`、`W_N = 0`；在四轮同时贴墙（`|δ| ≤ 24.4°`）的静态几何下，即便用满 4S 反推（`η=1.0`，合 `114.1 N`），沿 `+T` 分量最高也仅 `~25–33 N < 61.61 N`！因此 **90° 竖墙无法静态匀速四轮贴墙爬升**，方案 E 的核心目标是：**最大化单次连续「四轮同墙正载且 `v_T > 0`」的持续时长、步数与爬升高度 `Δz`**。
- **核心思路：四轮满速 + 倾斜推进脉冲状态机**（支持 `rev_prop` 压墙冲刺与 `pos_prop` 动量冲顶双后端）：
  1. **`PRELOAD_CHARGE`（蓄能/贴墙预加速，`t < t_preload`）**：四轮拉满 `WHEEL_MAX_RAD_S = 6.042 rad/s`，桨速预旋到目标推力、`α` 设为高 `α` 低搓胎角（如 `85°/85°`），尽快压稳四轮正载并积攒初速度/动能（在斜墙 `θ ∈ [20°, 60°]` 上或带初始沿墙速度 `v_T0` 的试验中效果尤佳）。
  2. **`SURGE_PULSE`（脉冲倾斜推进，`duration = pulse_on_s`）**：快速将 `α_f / α_r` 切至大 `|δ|` 推进构型（`rev_prop`: `af=82°~88°, ar=35°~50°` 满反推；`pos_prop`: `af=25°~32°, ar=60°~72°` 满正推），叠加四轮满速冲刺，把整机沿 `+T` 加速到峰值速度。
  3. **`STICK_HOLD`（贴墙滑行保持，`duration = pulse_off_s`）**：在速度下降到 `v_hold_min` 前或脉冲周期到达后，收窄 `|af - ar|` 减小搓胎角、`rev_prop` 切到低压力贴墙值（如 `-12 ~ -20 N`，仅抵消 `W_T` 引起的倾覆力矩维持前轮正载！），利用上冲动量尽量延长「四轮同墙正载且向上」的连续帧数！
  4. **`RECOVERY`（失稳/离墙挽回）**：若 `rev_prop` 下任一轮卸载（`n_min < 0.2 N`），立刻短暂加负推力矩压回该轴；若 `pos_prop` 下出现整体离墙（`max(load) < 0.1 N`），立刻降推或切低推力等待重贴（注：若 `prop_mode == "rev_prop"` 则可瞬时反推把离墙机体吸回竖墙，形成**“飞跃脉冲 → 吸附贴墙”**混合循环！）。

#### 类签名与可执行伪代码

```python
class DynamicSurgeWallController:
    """R35 dynamic pulse-and-surge controller for critical angles and 90 deg vertical walls."""

    def __init__(
        self,
        prop_mode: str = "rev_prop",       # "rev_prop" (主推用于 90° 竖墙) | "pos_prop"
        eta_rev: float = 0.70,
        # 阶段 1/2/3 倾转角 (deg)
        preload_alpha_deg: tuple[float, float] = (86.0, 86.0),
        surge_alpha_deg: tuple[float, float] = (84.0, 42.0),   # rev: af>ar; pos 改为 (26.0, 68.0)
        hold_alpha_deg: tuple[float, float] = (82.0, 72.0),
        # 各阶段推力 (N/rotor)
        preload_f_N: tuple[float, float] = (-18.0, -18.0),
        surge_f_N: tuple[float, float] = (-40.0, -40.0),       # 冲向 4S 极限
        hold_f_N: tuple[float, float] = (-14.0, -10.0),        # 前略大于后抵消倾覆力矩
        # 脉冲时序 (s)
        t_preload_s: float = 0.25,
        pulse_on_s: float = 0.60,
        pulse_off_s: float = 0.40,
        v_retrigger_mps: float = 0.05,     # v_T 回落低于阈值时重触发冲刺脉冲
        wheel_rate_rad_s: float = WHEEL_MAX_RAD_S,  # 四轮满速 6.042 rad/s
        # 离墙挽回
        n_recover_N: float = 0.2,
        recover_boost_N: float = -15.0,    # rev 下给卸载轴额外压墙负推；pos 下给 -10 N 降正推
        kp_yaw: float = 4.5,
        kd_yaw: float = 1.2,
        prop_slew_N_per_tick: float = 8.0, # 动态模式允许更激进推力斜率
    ):
        ...
        self.phase = "PRELOAD_CHARGE"
        self._phase_t0 = 0.0

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        v_T = float(np.dot(plant.data.qvel[:3], plant.T))
        loads = np.asarray(plant.wall_load, dtype=float)
        n_min = float(np.min(loads))
        dt_in_phase = t - self._phase_t0

        # 状态机切换
        if self.phase == "PRELOAD_CHARGE":
            if dt_in_phase >= self.t_preload_s:
                self._enter("SURGE_PULSE", t)
        elif self.phase == "SURGE_PULSE":
            if dt_in_phase >= self.pulse_on_s:
                self._enter("STICK_HOLD", t)
        elif self.phase == "STICK_HOLD":
            if n_min < self.n_recover_N and self.prop_mode == "rev_prop":
                self._enter("RECOVERY", t)
            elif dt_in_phase >= self.pulse_off_s or v_T < self.v_retrigger_mps:
                self._enter("SURGE_PULSE", t)
        elif self.phase == "RECOVERY":
            if n_min >= 1.5 or dt_in_phase >= 0.25:
                self._enter("SURGE_PULSE", t)

        # 按阶段选取 (af, ar, ff, fr)
        if self.phase == "PRELOAD_CHARGE":
            (af, ar), (ff, fr) = self.preload_alpha_deg, self.preload_f_N
        elif self.phase == "SURGE_PULSE":
            (af, ar), (ff, fr) = self.surge_alpha_deg, self.surge_f_N
        elif self.phase == "STICK_HOLD":
            (af, ar), (ff, fr) = self.hold_alpha_deg, self.hold_f_N
        else:  # RECOVERY
            (af, ar) = self.hold_alpha_deg
            ff = self.hold_f_N[0] + (self.recover_boost_N if loads[0] + loads[1] < loads[2] + loads[3] else 0.0)
            fr = self.hold_f_N[1] + (self.recover_boost_N if loads[2] + loads[3] < loads[0] + loads[1] else 0.0)

        head_y, omega_N = heading_yaw_terms(plant)
        dy = np.clip(-4.5 * head_y - 1.2 * omega_N, -6.0, 6.0)
        f_tgt = np.array([ff + dy, ff - dy, fr + dy, fr - dy], dtype=float)
        if self.prop_mode == "pos_prop":
            f_tgt = np.clip(f_tgt, 0.0, 40.0)
            prop_cmd = thrust_to_prop_cmd(slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick), allow_reverse=False)
        else:
            f_tgt = np.clip(f_tgt, -50.0, 35.0)
            prop_cmd = thrust_to_prop_cmd(slew(self._prev_f, f_tgt, self.prop_slew_N_per_tick), eta_rev=self.eta_rev, allow_reverse=True)

        steer = float(np.clip(self.kp_yaw * head_y + self.kd_yaw * omega_N, -2.5, 2.5))
        w_sign = 1.0 if plant.orientation == "belly" else -1.0
        # 严格索引顺序 [FL, FR, RR, RL] = [rate-steer, rate+steer, rate+steer, rate-steer]
        w_cmd = np.clip(w_sign * np.array([self.wheel_rate_rad_s - steer, self.wheel_rate_rad_s + steer, self.wheel_rate_rad_s + steer, self.wheel_rate_rad_s - steer]), -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S)
        return dict(tilt_deg=[af, af, ar, ar], swing_deg=[0.0]*4, wheel_rad_s=w_cmd.tolist(), prop_rad_s=prop_cmd.tolist())
```

> **备注（`pos_prop` 飞跃贴墙变体）**：在 90° 竖墙上也可专门测试一次「初始 `α=0°` 满正推垂直起飞爬高（`T/W=1.85` 轻松垂直上升！）→ 墙前偏转贴墙」，该模式属于**飞行为主、短暂擦墙**，应在日志中通过 `4w_on_wall_ratio` 与 `longest_4w_up_s` 如实与纯四轮贴墙模式区分开。

#### 参数初值与调参范围

| 场景 | 后端 | `surge_alpha_deg` | `surge_f_N` | `pulse_on / off` | 扫参重点 |
|---|---|---|---|---|---|
| **`θ=25°–45°` 临界失稳墙** | `pos_prop` | `(26°, 68°)` | `(32, 36)` | `0.8 s / 0.3 s` | `t_preload` 积攒动能 + 脉冲推进，对比连续稳态 `FreeTiltPosProp` |
| **`θ=30°–60°` 陡墙** | `rev_prop` | `(84°, 42°)` | `(-40, -40)` | `0.6 s / 0.4 s` | 压墙冲刺；扫 `hold_f_N ∈ [-10, -25]`, `wheel_rate ∈ [3.0, 6.042]` |
| **`θ=90°` 竖墙** | `rev_prop` | `(86°, 40°)` | `(-45, -45)` | `0.5 s / 0.3 s` | 目标：最大化 `longest_4w_up_s` 与峰值 `Δz`；另加 `init_v_T ∈ [0, 2.0] m/s` 对照 |

---

### 3.4 (d) `WallApproachController`（地面起步接近斜墙/90°竖墙连续上墙控制器，可选评估）

#### 设计目标与几何约束剖析
- 替代 R34 中硬编码 `alpha=90°, prop=0` 的 `TransitionController`，解决从 `ground_start=True`（`floor` 平面 `x = ground_x0_m < 4.0`）驶向 `wall_0`（`WALL_ORIGIN=[4.0, 0, 0]`）并在 `10°–90°` 连续上墙的问题。
- **关键几何障碍**：
  - 对于 **`θ ∈ [10°, 30°]`** 斜墙：前轮在 `x ≈ 4.0 - R_w·tan(θ/2)` 触墙，借助四轮满速 + 轻度前桨正推（抬起机头对齐 `θ`）即可顺滑滚上斜墙；
  - 对于 **`θ = 90°` 纯直角竖墙**：前轮在 `x = 3.841 m` 正撞竖直墙面，纯轮端 `0.278 N·m` 绝无可能翻上墙面！必须依靠 **前桨正推（甚至四桨起飞/抬头跃升）** 将车身俯仰角从 `0°` 主动拉到接近 `90°`，再切换到 `rev_prop` 反推吸附或 `FreeTilt` 爬墙控制器。

#### 五阶段状态机伪代码

```python
class WallApproachController:
    """R35 5-phase ground-to-wall approach controller (10 deg..90 deg)."""

    def __init__(
        self,
        climb_ctrl,                        # FreeTiltPosProp / FreeTiltRevProp / DynamicSurgeWall
        target_theta_deg: float = 15.0,
        approach_rate: float = 5.5,        # 地面助跑速度，积攒上墙动量
        pitch_trigger_dist_m: float = 0.65,# 距 WALL_ORIGIN_X=4.0 的抬头触发距离
        use_prop_pitch_up: bool = True,    # 斜墙>12°或90°建议 True
        pitch_up_f_f_N: float = 20.0,      # 前桨正推抬机头
        pitch_up_f_r_N: float = 4.0,       # 后桨小正推保持推力连续
        climb_blend_s: float = 0.6,        # 平滑过渡时长，避免 R34 式阶跃翻滚
        settle_min_load_N: float = 0.1,
        attach_confirm_ticks: int = 3,
        wall_origin_x: float = 4.0,
    ):
        ...
        self.phase = "APPROACH"
        self._phase_t0 = 0.0
        self._attach_streak = 0

    def command(self, plant: ClimbPlant) -> dict:
        t = float(plant.data.time)
        x_base = float(plant.data.qpos[0])
        loads = np.asarray(plant.wall_load, dtype=float)
        on_floor = any((int(c.geom1) == plant.floor_id or int(c.geom2) == plant.floor_id) for c in plant.data.contact)
        front_wall = bool(loads[0] > 0.05 or loads[1] > 0.05)
        all_wall = bool(np.all(loads > self.settle_min_load_N))

        head_y, omega_N = heading_yaw_terms(plant)
        steer = float(np.clip(3.5 * head_y + 0.8 * omega_N, -1.5, 1.5))

        if self.phase == "APPROACH":
            if (self.wall_origin_x - x_base) <= self.pitch_trigger_dist_m or front_wall:
                self._enter("NOSE_PITCH_UP", t)
            return _cmd(90.0, 90.0, self.approach_rate, steer, [0.0]*4)

        if self.phase == "NOSE_PITCH_UP":
            # 利用前桨正推产生抬头力矩；若为 90° 竖墙且 allow_reverse=True 可同时配合倾斜冲升
            f_cmd = np.array([self.pitch_up_f_f_N, self.pitch_up_f_f_N, self.pitch_up_f_r_N, self.pitch_up_f_r_N]) if self.use_prop_pitch_up else np.zeros(4)
            # 检测后轮离地或前轮已稳固贴墙 -> 进入过渡
            if front_wall and (not on_floor or self.target_theta_deg <= 30.0):
                self._enter("CLIMB_TRANSITION", t)
            alpha_p = 75.0 if self.use_prop_pitch_up else 90.0
            prop_cmd = thrust_to_prop_cmd(f_cmd, eta_rev=plant.eta_rev or 0.70, allow_reverse=plant.research_reversible)
            return _cmd(alpha_p, 90.0, WHEEL_MAX_RAD_S, steer, prop_cmd)

        if self.phase == "CLIMB_TRANSITION":
            # 四轮满速推过折痕；等待全部 4 轮贴墙且脱离地面
            if all_wall and not on_floor:
                self._attach_streak += 1
                if self._attach_streak >= self.attach_confirm_ticks:
                    self._enter("ATTACH_SETTLE", t)
            else:
                self._attach_streak = 0
            c_cmd = self.climb_ctrl.command(plant)
            u = smoothstep((t - self._phase_t0) / max(0.05, self.climb_blend_s))
            tilt = (1 - u) * np.array([80.0, 80.0, 90.0, 90.0]) + u * np.asarray(c_cmd["tilt_deg"])
            prop = u * np.asarray(c_cmd["prop_rad_s"])
            wheel = (1 - u) * WHEEL_MAX_RAD_S + u * np.asarray(c_cmd["wheel_rad_s"])
            return dict(tilt_deg=tilt.tolist(), swing_deg=[0.0]*4, wheel_rad_s=np.clip(wheel, -WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S).tolist(), prop_rad_s=prop.tolist())

        # ATTACH_SETTLE -> HANDOFF
        if self.phase == "ATTACH_SETTLE" and (t - self._phase_t0) >= 0.4:
            self._enter("HANDOFF", t)
        return self.climb_ctrl.command(plant)
```

#### 参数初值与调参建议
- **斜墙 `10°–20°`**：`ground_x0_m = 2.6`, `approach_rate = 5.5`, `pitch_trigger_dist_m = 0.55`, `pitch_up_f_f_N = 12.0`, `pitch_up_f_r_N = 4.0`, `climb_blend_s = 0.8`。
- **90° 竖墙**：`ground_x0_m = 2.2`, `approach_rate = 6.042`, `pitch_trigger_dist_m = 0.85`, `pitch_up_f_f_N = 28.0`, `pitch_up_f_r_N = 0.0`（或配合 `rev_prop` 反推吸附切换）；建议同步在 `wall90` 圆弧过渡对照场景验证。

---

## 4. 方案 E 观测日志与核心/放宽指标规范（不拦截、只如实记录）

在 `atmo_r35/` 中，**关闭一切物理循环内早停**（`early_stop=False`；仅在 `NaN/Inf` 或真实 MuJoCo `bus_collapse` 异常时捕获记录 `error`），每子步 1200 Hz 在内存中累计以下指标并写入 `summary.json`（可选压缩 `raw.csv.gz` 供复核视频与曲线）。

### 4.1 方案 E 核心指标（Core Metrics — 决定四轮贴墙爬墙成效）

| 字段名 | 数学定义（全仿真窗或指定评估窗，1200 Hz 原生） | 物理意义 |
|---|---|---|
| `four_wheel_wall_substeps` | `sum(all(wall_loads >= eps_N, axis=1))`（建议同时记录 `eps_N = 0.01 N` 与 `0.2 N` 两档） | 四轮同墙正载总子步数 |
| `four_wheel_wall_s` / `four_wheel_wall_ratio` | `substeps / 1200.0` 与占总时长比例 | 四轮同墙正载累计时间与占比 |
| `four_wheel_up_substeps` | `sum(all(wall_loads >= eps_N) & (v_T > 0))` | 四轮同墙正载**且正在向上**总子步数 |
| `longest_4w_wall_s` / `longest_4w_wall_steps` | 连续满足 `all(wall_loads >= eps_N)` 的最长区间 | **最长连续四轮贴墙时间/步数** |
| `longest_4w_up_s` / `longest_4w_up_steps` | 连续满足 `all(wall_loads >= eps_N) & (v_T > 0)` 的最长区间 | **核心排序指标：单次最长连续四轮贴墙上爬时间/步数** |
| `ds_longest_4w_up_m` / `dz_longest_4w_up_m` | 在上述最长连续区间内的 `s_T(end)-s_T(start)` 与 `z_com(end)-z_com(start)` | 最长连续有效段内的沿坡位移与垂直爬高 |
| `ds_base_m` / `ds_com_m` / `dz_com_m` | 全窗净沿坡位移与质心垂直爬升高度 | 总体爬升成效 |
| `max_s_T_m` / `max_z_com_m` / `peak_v_T_mps` | 全程最高沿坡位置、最高质心高度、峰值沿坡速度 | 评估冲刺与竖墙最高点 |
| `theta_deg` / `controller_phase_trace` | 墙角与控制器状态切换时间戳序列 | 区分过渡/蓄能/冲刺/保持阶段表现 |

### 4.2 放宽观测指标（Observe-Only — 绝不拦截，全程透明披露）

| 类别 | 必录字段 | 说明 |
|---|---|---|
| **轮载分布** | `min_wheel_N`, `min_per_wheel_N[4]`, `mean_per_wheel_N[4]`, `pct_lt_0p2N[4]`, `pct_gt_0N[4]`, `unload_events` | 如实暴露微弹跳、单轮短暂卸载或重压偏载 |
| **接触洁净度** | `nonwheel_events`, `first_nonwheel_geom_t`, `ground_events`, `first_ground_t`, `floor_wall_overlap_s` | 特别监测 `α < 24.7°`（正扣）/`> 24.9°`（背贴）非轮刮墙与地面借力 |
| **姿态与航迹** | `peak_head_err_deg`, `mean_head_err_deg`, `peak_roll_err_deg`, `signed_delta_deg_min_max`, `peak_lateral_m`, `yaw_drift_deg` | 记录真实 `δ` 区间与偏航/滚转漂移，不设 `5°` 截断 |
| **速度与回滑** | `v_early_mps`, `v_mid_mps`, `v_late_mps`, `late_mid_ratio`, `max_rollback_m`, `rollback_events` | 允许慢爬、变速或脉冲回滑，但必须全部如实写明 |
| **摩擦与搓胎诊断** | `mean_fn_wall_N`, `mean_ft_wall_N`, `mean_wheel_rad_s[4]`, `mean_wheel_tau_Nm[4]`, `mean_wheel_slip_est_mps` | **关键**：区分 MuJoCo 低速粘着正则化区与高速库仑搓胎区 |
| **气动与执行器** | `mean_thrust_per_N[4]`, `peak_thrust_per_N[4]`, `mean_tilt_deg[4]`, `tilt_tau_sat_pct[4]`, `swing_deg_peak` | 监控 `tilt` `6.0 N·m` 饱和率与前/后实际输出 |
| **双 4S 电气与数值** | `peak_motor_A`, `peak_esc_A`, `min_flight_V`, `min_ground_V`, `flight_Wh`, `ground_Wh`, `bus_collapse`, `esc_overcurrent`, `motor_overcurrent`, `nan_or_inf`, `wall_s` | 验证严格遵守现行双 4S 硬件模型与物理真实性 |

---

## 5. `atmo_r35/` 实施落地清单与首轮扫参建议

### 5.1 最小新增代码清单（不触碰任何历史目录）

1. **`atmo_r35/scene.py`**：从 `atmo_r34/scene.py` 复制后，将 `wall_frame` 改为支持 `0.0 < th_deg <= 90.0`（支持 `wall90`），可选增加 `corner_radius_m` 圆弧裙边对照几何。
2. **`atmo_r35/plant.py`**：复制后 ① `_solve_wall_pose` 的 `gamma` 裁剪从 `[-0.35, 0.35]` 放宽到 `[-0.45, 0.45]` rad；② 默认 `early_stop=False`；③ 用 `ObserverStats` 替换 `OnlineStats`，逐子步记录第 4 节全部核心与放宽观测指标。
3. **`atmo_r35/controllers.py`**：实现 `FreeTiltPosPropController`、`FreeTiltRevPropController`、`DynamicSurgeWallController`、`WallApproachController` 四套控制器与 `heading_yaw_terms` / `slew` / `lpf` 工具函数。
4. **`atmo_r35/metrics.py`**：实现纯观察式 `summarize_plan_e(traj, meta)`（计算连续 `longest_4w_up_s` 等区间指标，不返回阻塞性 `strict_pass`）。

### 5.2 推荐首轮扫参矩阵（先 `gravity_proxy=True` 粗筛，再真实墙精验）

1. **正扣 `FreeTiltPosPropController`（主线冲坡角）**：
   - `θ ∈ {10, 12, 15, 18, 20, 22, 25}°`；`α_f ∈ {25, 30, 35, 42}°` × `α_r ∈ {55, 62, 68, 75}°`；`target_fn_N ∈ {48, 54}` 及 `use_max_thrust=True`；`rate ∈ {4.0, 5.8}`。
   - **预期突破**：有望把 R34 的 `8.6°` 显著推进至 **`18°–22°+`** 持续四轮同墙正载上爬！
2. **可逆桨 `FreeTiltRevPropController`（对比压墙粘着 vs 差动 vs 背贴减载）**：
   - `η_rev ∈ {0.70, 1.00}`；`θ ∈ {10, 12, 15, 20, 30, 90}°`；重点对照 `rate = 1.5`（低滑移粘着）vs `rate = 5.8`（滑移搓胎），以及 `belly_press (82°/50°)` vs `belly_diff (-15/-35)` vs `back_unload (23.5°/5.5°)`。
3. **动态脉冲 `DynamicSurgeWallController`（`θ=30°, 60°, 90°`）**：
   - `rev_prop` 满速脉冲压墙冲刺，扫描 `pulse_on_s ∈ {0.3, 0.5, 0.8}`、`pulse_off_s ∈ {0.2, 0.4}`、`hold_f_N ∈ {-10, -18}`，并对比 `init_v_T ∈ {0.0, 1.0, 2.0} m/s`；同时做一组 `pos_prop` 飞跃擦墙对照。
4. **地面接近 `WallApproachController`**：
   - 在 `θ ∈ {10°, 15°, 20°, 90°}` 上测试 `ground_start=True`，并记录 `90°` 直角墙 vs 可选圆弧过渡墙的对比证据。
