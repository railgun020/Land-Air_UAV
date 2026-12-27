# Land-Air_UAV

四轴陆空飞行器嵌入式固件，主控为 STM32H723ZGTx。项目同时包含地面轮驱动、
关节位置舵机驱动及 CubeMX/FreeRTOS 工程框架；当前仓库侧重底层 BSP 与可供 APP
调用的通用电机、关节舵机接口。

## 硬件与功能

- 地面驱动：MG310 霍尔编码器减速电机，前轮两路带硬件四倍频编码器回传，
  使用 PWM + DIR 与硬件 TIM 编码器接口。
- 关节舵机：飞特 STS3250，共 8 路；左右开合 4 路挂 USART2（ID 1～4），
  前后俯仰 4 路挂 USART3（ID 5～8），两路均为 1 Mbps、8N1、HDSEL 单线半双工。
- 遥控与飞控通信：接收机接 Pixhawk 6C，STM32 经 UART4（115200）用 MAVLink 读取遥控、
  解锁、落地和电池数据，见 `BSP/README_RC.md`。
- 飞行时翼轮作为桨叶保护，地面时翼轮转为车轮；俯仰关节用于坡道车身调平。
  模式状态机、IMU 采样与姿态闭环由 APP/LIB 实现，当前目录仍为空，待后续开发。

## 工程结构

```text
APP/                 应用层（待开发），已有遥控通信任务 app_rc
LIB/                 算法库（待开发）
  mavlink/           MAVLink v2 官方库（第三方，不要手改）
BSP/
  Inc/               电机、舵机及板级接口头文件
  Src/               驱动与板级映射实现
  README.md          MG310 电机接口与接线说明
  README_STS3250.md  STS3250 寄存器/协议层说明
  README_SERVO.md    八舵机关节接口、标定及使用说明
  README_RC.md       遥控与飞控通信的接线、接口及注意事项
Core/                CubeMX 生成的外设初始化与 FreeRTOS 任务框架
Drivers/             STM32H7 HAL/CMSIS
Middlewares/         FreeRTOS / CMSIS-RTOS2
MDK-ARM/             Keil 工程、启动文件与链接配置
Land-Air_UAV.ioc     CubeMX 工程配置
```

## 开发环境

- STM32CubeMX 6.18.1，STM32Cube FW_H7 V1.13.0
- Keil MDK-ARM，ARMCC V5.06 update 5 (build 528)
- 目标器件：STM32H723ZGTx
- 主机端测试使用 C99 编译器与 HAL 替身；测试桩不在本仓库内。

## 获取与编译

```powershell
git clone https://github.com/railgun020/Land-Air_UAV.git
cd Land-Air_UAV
```

使用 Keil MDK-ARM 打开 `MDK-ARM/Land-Air_UAV.uvprojx`，执行 **Rebuild**。
首次打开时 Keil 会重新生成被忽略的 `.uvoptx`、`.uvguix.*` 等个人界面/调试配置。
Keil 的编译产物（`MDK-ARM/Land-Air_UAV/` 下的 `.o/.d/.axf/.hex/.map` 等）不会提交。

如需从 CubeMX 重新生成外设配置，用 CubeMX 打开 `Land-Air_UAV.ioc`。BSP 代码位于
CubeMX 生成目录之外，不应被覆盖；生成后检查 `Core/` 的差异再提交。

## 协作流程

1. `main` 保持可编译；协作者从最新 `main` 创建功能分支，不直接向 `main` 强推。
2. 修改代码后先在自己的分支提交并推送，再在 GitHub 提 Pull Request。
3. 维护者审阅并 Rebuild 验证后合并；合并前处理冲突，不能直接覆盖他人提交。
4. 不要提交 Keil 构建产物、个人 `.uvguix`/`.uvoptx`、账号令牌或本地商家资料包。
5. 命令速查：

```powershell
git switch main
git pull --ff-only origin main               # 拉取最新版本
git switch -c feature/my-change              # 新建功能分支
git add BSP/Src BSP/Inc                      # 只暂存自己的改动
git commit -m "feat: describe your change"
git push -u origin feature/my-change         # 首次推送并建立跟踪分支
```

之后在本地提交可直接 `git push`；要更新 `main`，切回 `main` 后
`git pull --ff-only origin main`，不要把实验性修改直接推到 `main`。

## 说明

- 飞特 STS3250 说明书、例程与安装包等本地参考材料未纳入公开仓库。
- 当前未添加开源许可证文件；公开可见不等于自动授予复制、修改或再分发许可。
- 电机/舵机机械参数与零点、软限位多为待实测标定值，首次上电前必须按 BSP 文档确认。
