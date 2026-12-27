# MG310 前轮双电机 BSP

本目录是 `Land-Air_UAV` 的两路前轮 MG310 驱动，主控 STM32H723ZGTx。
只使用有两路有效编码器回传的硬件定时器，不再包含软件编码器。

## 1. 文件与分层

`BSP` 下按类型存放：头文件在 `BSP/Inc`，源文件在 `BSP/Src`，说明文档保留在 `BSP` 根目录。

| 文件 | 作用 |
| --- | --- |
| `motor.h` | APP 调用的通用接口：`Mot_Set()`、`Mot_Stop()`、`Mot_Update()`、`Mot_GetRpm()`、`Mot_GetRev()`、`Mot_Reset()` |
| `mg310.h/.c` | MG310 驱动：PWM+DIR 输出、编码器测速、位置积分 |
| `motor_port.h/.c` | 两路前轮实例及引脚映射；换接线只改 `motor_port.c` |

APP 只需要包含 `motor.h`、`motor_port.h`，不直接调用 HAL。以后换其他电机
型号时，新驱动实现同一张 `mot_ops_t` 操作表，再改 `motor_port.c` 的实例
类型和获取函数，APP 的调用不用变。

驱动不包含速度 PID、电流环或制动，这些应放在 APP/LIB 或由外部驱动芯片完成。

## 2. 当前分配（两路前轮）

| 通用句柄 | PWM | 方向 DIR（低=正转） | 编码器回传 |
| --- | --- | --- | --- |
| `MOT_FL` | `TIM4_CH1` / `PD12` | `IN1B` / `PF4` | `TIM2_CH1/CH2`：`PA0=EC1B`、`PA1=EC1A` |
| `MOT_FR` | `TIM4_CH3` / `PD14` | `IN3B` / `PE4` | `TIM23_CH1/CH2`：`PG12=EC3A`、`PG13=EC3B` |

这两路分别沿用原先编号 1、3 的硬件回传通道，暂定作为前左、前右。若实车
左右相反，只需调整 `motor_port.c` 的映射或交换枚举名称，APP 算法不用改。

**没有编码器回传的两路不参与控制**：`TIM4_CH2/PD13 + IN2B/PF5` 和
`TIM4_CH4/PD15 + IN4B/PE3` 不创建 MG310 实例，驱动不会启动这两个 PWM 通道；
`PB0/PB1(EC2)`、`PB8/PB9(EC4)` 也不读取。驱动不占用任何 EXTI 中断，不定义
`HAL_GPIO_EXTI_Callback()`。CubeMX 仍然会生成这些未使用脚的初始化代码，
这是正常现象。

## 3. 编码器和 PWM 约定

- 最新的 CubeMX 已把 `TIM2`、`TIM23` 设为编码器模式 `TI1 and TI2`，即 A、B
  两相都计数（四倍频），两个定时器都是 32 位。
- `MG_Init()` **不会再次配置编码器模式**，只调用
  `HAL_TIM_Encoder_Start()` 启动 `TIM2/TIM23`，随后读取计数寄存器。
  因此不要把它们改回只计单相的 TI1/TI2 模式，否则测速会少计。
- PWM 使用高有效 PWM1、单路 DIR。`DIR` 默认低电平为正转，可用
`.dir_inv` 翻转；编码器计数方向可用 `.enc_inv` 翻转。
- 输出范围 `-1000～+1000`，`0` 停止；驱动按定时器实际 `ARR` 归一化占空比。
- `Mot_Stop()` 只是清零 PWM，实际是滑行还是刹车取决于硬件驱动芯片，不是
  电气抱闸。
- 当前 `TIM4` 约为 `275 MHz / 65536 = 4.196 kHz`。以后改 CubeMX 的 `TIM4`
  时基即可改变 PWM 频率，驱动和 APP 无需修改；四路共用该时基。

## 4. MG310 参数要按实物确认

`motor_port.c` 暂按常见 MG310 霍尔款填写：

- 霍尔每相每转 `13` 个脉冲；
- 减速比 `20.409`；
- 编码器 `TI1 and TI2` 四倍频；
- 输出轴每转计数 `4 × 13 × 20.409 = 1061.268 counts/rev`。

不同 MG310 批次可能是 11 线或 1:20 等规格，**预设值必须以实物或实测校准为准**。
只需改 `MG_HALL_PPR`、`MG_GEAR_RATIO` 两个宏。标定方法：

1. 用 `Mot_Reset()` 清零，手动把输出轴同方向精确转 `N` 整圈。
2. 读取 `Mot_GetRev()` 得到 `rev`。
3. 实际每圈计数 `= rev × 当前预设 MG_CPR ÷ N`，按实测结果调整 `MG_HALL_PPR`
   和 `MG_GEAR_RATIO`。

方向标定：给 `+300` 的小输出，若 `Mot_GetRpm()` 为负，把该电机的
`.enc_inv` 设为 `1`；若实际旋转方向与机构定义的正转相反，交换电机线或把
`.dir_inv` 设为 `1`。首次上电建议架空车轮、低占空比并确认急停。

## 5. 接入方法

Keil 的 `BSP` 分组已包含 `Src/mg310.c`、`Src/motor_port.c`，`../BSP/Inc` 已加入包含路径。
现有 `main.c` 和任务代码没有自动调用驱动，请加入：

在 `Core/Src/main.c` 的 `USER CODE BEGIN Includes`：

```c
#include "motor.h"
#include "motor_port.h"
```

在所有 `MX_*_Init()` 之后、启动调度器之前：

```c
/* USER CODE BEGIN 2 */
if (Mot_Init() != MOT_OK)
{
    Error_Handler();
}
/* USER CODE END 2 */
```

控制任务通过通用句柄读取两路反馈。下面只是接口示例，不是整车控制器：

```c
mot_t *fl = Mot_Get(MOT_FL);
mot_t *fr = Mot_Get(MOT_FR);

for (;;)
{
    uint32_t now = osKernelGetTickCount(); /* FreeRTOS 配置为 1 kHz */
    float rpm_l;
    float rpm_r;

    (void)Mot_Update(fl, now);
    (void)Mot_Update(fr, now);

    /* 示例：两路正转 30%。正式代码用 APP/LIB 的速度环输出代替 300。 */
    (void)Mot_Set(fl, 300);
    (void)Mot_Set(fr, 300);

    if (Mot_GetRpm(fl, &rpm_l) == MOT_OK)
    {
        /* 把 rpm_l 送入速度环。 */
    }
    if (Mot_GetRpm(fr, &rpm_r) == MOT_OK)
    {
        /* 把 rpm_r 送入速度环。 */
    }

    osDelay(10U);
}
```

`Mot_Update()` 的两次调用时间差就是本次测速窗口，建议两路都用同一个
`now` 按速度环周期调用，本工程推荐约 10 ms。当前 1061.268 counts/rev 下，
10 ms 窗口每 1 个计数约对应 5.65 RPM，1 ms 窗口会明显更粗糙。位置积分每次
调用都会更新；第一次调用（或复位后的第一次调用）只建立基准，不产生速度。
`now` 必须来自同一个单调毫秒时基。停止用 `Mot_Stop(fl)`，
重新标定用 `Mot_Reset(fl)`。请检查各接口的 `mot_status_t`
返回值；每个电机的设置、更新、复位只在同一个任务中调用。

## 6. 验证范围

- 主机端 HAL 替身测试通过：两路初始化、PWM/DIR 换向、范围检查、32/16 位计数
  回绕、编码器取反、速度与位置计算、重复时间戳、位置复位、PWM 启动失败回滚；
- 使用 Keil ARMCC5 与工程实际的 STM32H7 HAL/CMSIS 头文件编译通过，并用
  ARM 链接器与工程其余目标文件链接通过，驱动符号保留时无未解析引用；
- 未做实板验证，接线和参数仍需按第 2～4 节确认。

预设参数参考了常见的 13 PPR、减速比 1:20.409 的 MG310 霍尔款说明：
<https://docs.sifli.com/projects/sdk/v2.5.1/sf32lb52x/example/rt_device/motor/README.html>。
