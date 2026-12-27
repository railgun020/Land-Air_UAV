# 八舵机关节接口（STS3250）

本接口位于 APP 与 STS3250 底层驱动之间，服务四轴陆空飞行器的 8 个关节舵机。
每个轴有两个独立舵机，全部为飞特 STS3250：

| 关节类型 | 数量 | 机构作用 |
| --- | --- | --- |
| `SRV_WING` | 4 个，`axis=0～3` | 左右开合：飞行时使翼轮水平形成护桨；地面时转至竖直、与车身平行作为车轮 |
| `SRV_PITCH` | 4 个，`axis=0～3` | 前后开合：按 APP 调平结果改变对应轴的俯仰，例如补偿前高后低 |

同一轴号的 `SRV_WING` 与 `SRV_PITCH` 建议对应同一个机臂；轴号只是装配约定，
驱动不会自动识别物理方位，按实际接线建立 `axis → 舵机 ID` 对应即可。两个关节由两个独立
`srv_t` 对象控制，互不联动。接口只负责执行目标位置和回读；IMU、俯仰角解算、自稳 PID、
飞行/地面模式切换条件属于 APP/LIB。

## 1. 分层

```text
APP：模式切换、俯仰自稳、状态机
  │ Srv_Init / Srv_Get / Srv_Enable / Srv_Move / Srv_GetFb
  ▼
servo.h / servo_port.c      通用位置舵机接口 + 2 类关节 × 4 轴板级映射
  │ STS_xxx()
  ▼
sts3250.h / .c              STS3250 寄存器、位置和反馈
  │ STS_BusSend / STS_BusRecv
  ▼
sts3250_port.c              每路独立的 UART 端口，共两个实例
```

| 文件 | 作用 |
| --- | --- |
| `servo.h` | 通用位置舵机接口，APP 只包含它和 `servo_port.h` |
| `servo_port.h/.c` | 两路总线、八个 STS3250 的 ID、零点、方向、软限位映射 |
| `sts3250_port.c` | 底层字节收发；每个 `sts_bus_t` 对应一个 USART，两路互不共享状态 |

命名延续 `Mot_ / MG_ / STS_`，本层使用 `Srv_ / SRV_ / srv_`。

## 2. 接线与 ID 分配

USART2、USART3 均已在 CubeMX 配成 **1000000 bps、8N1、Single Wire (Half-Duplex)**。
两个舵机总线各自独立：

| 关节类型 | STM32 单线信号脚 | 舵机与 ID |
| --- | --- | --- |
| `SRV_WING` | `USART2_TX / PD5` | axis0=ID1、axis1=ID2、axis2=ID3、axis3=ID4 |
| `SRV_PITCH` | `USART3_TX / PB10` | axis0=ID5、axis1=ID6、axis2=ID7、axis3=ID8 |

```text
USART2_TX PD5 ─┬─ WING 轴0  Signal，ID=1
               ├─ WING 轴1  Signal，ID=2
               ├─ WING 轴2  Signal，ID=3
               └─ WING 轴3  Signal，ID=4

USART3_TX PB10 ─┬─ PITCH 轴0 Signal，ID=5
                ├─ PITCH 轴1 Signal，ID=6
                ├─ PITCH 轴2 Signal，ID=7
                └─ PITCH 轴3 Signal，ID=8
```

- 每个舵机的 VCC 接独立 6～12 V 电源，所有地与 STM32 共地；只有 Signal 并到对应的 TX 单线总线。
- 每路总线的四个 ID 必须唯一。出厂舵机通常都是 ID1，必须先逐个单独改成上面的 ID，
  再并到总线；改 ID 前先关闭舵机 EPROM 写锁。
- USART2/3 的 RX 脚 PD6、PB11 不连接 Signal，单线 HDSEL 使用 TX 引脚收发。
- 两路可以分别在不同任务中控制，但**同一个 `sts_bus_t` 上的事务必须串行**，不能两个任务同时操作
  同一路四个舵机。跨总线可并行，但 APP 仍要管理 8 个舵机的电源和机械互锁。

## 3. 接口

位置单位为**关节步**，4096 步对应输出轴 360°（约 0.088°/步），2048 为 180°。
逻辑位置相对安装零点并按 `.inv` 规定方向，APP 不需要关心舵机原始计数。

| 接口 | 作用 |
| --- | --- |
| `Srv_Init()` | 绑定 USART2、USART3 两路并创建 8 个舵机对象；不使能扭矩、不移动舵机 |
| `Srv_Get(kind, axis)` | 取得通用句柄：`kind=SRV_WING/SRV_PITCH`，`axis=0～3`；非法参数返回 `NULL` |
| `Srv_Ready(srv)` | 判断句柄是否已就绪 |
| `Srv_Enable(srv, on)` | 写扭矩开关；`0` 释放关节，机构可能在重力下掉落 |
| `Srv_Move(srv, pos, spd, acc)` | 下发目标逻辑位置；`spd` 步/秒，`acc` 档位 0～254 |
| `Srv_GetFb(srv, &fb)` | 读取位置、速度、负载、电流、电压、温度和状态 |

```c
srv_t *wing0  = Srv_Get(SRV_WING, 0U);   /* USART2，ID=1 */
srv_t *wing3  = Srv_Get(SRV_WING, 3U);   /* USART2，ID=4 */
srv_t *pitch0 = Srv_Get(SRV_PITCH, 0U);  /* USART3，ID=5 */
srv_t *pitch3 = Srv_Get(SRV_PITCH, 3U);  /* USART3，ID=8 */
```

`srv_fb_t` 的 `pos`、`spd` 已换算为与 `Srv_Move()` 一致的逻辑坐标；`load`、`curr` 保留
STS3250 原始值；`volt` 为 mV、`temp` 为 °C。状态位为 `STS_STAT_VOLT/MAG/TEMP/CURR/LOAD`。
返回码 `SRV_*` 与 `STS_*` 同义，`SRV_E_STAT` 表示通信成功但舵机自身告警，此时反馈仍有效；
`SRV_E_TIMEOUT/SUM/FRAME/ID` 指向对应总线的通信问题。

## 4. 板级映射与标定

`servo_port.c` 的 `g_uart[]` 把 `SRV_WING` 绑定到 `huart2`、`SRV_PITCH` 绑定到 `huart3`；
`g_map[2][4]` 保存八个舵机的 `.sts_id / .zero / .pos_min / .pos_max / .inv`。
底层端口初始化只读取 CubeMX 配置的 UART/HDSEL，不修改波特率或模式。

`g_map` 初始值只是占位，**未经标定不能直接带机构运行**：

```c
/* 当前每个轴都是：ID 见上表，zero=0、inv=0、pos_min=0、pos_max=4095。 */
```

- `.sts_id`：该舵机在所属总线上的 ID，必须是装配时实际设置的 ID。
- `.zero`：逻辑位置 0 对应的舵机原始步数。
- `.inv`：安装方向相反时置 1；目标位置和反馈位置/速度都按同一方向换算。
- `.pos_min/.pos_max`：该关节允许的逻辑范围，必须在机械硬限位以内；越界返回 `SRV_E_PARAM`
  且不向总线发送。八个舵机不要共用同一个限位，必须逐轴按实际机构填写。

换算关系：`raw = zero + (inv ? -pos : pos)`，并检查 raw 在 STS3250 的 `-32766～+32766`。
例如 `.zero=1000、.inv=1、pos=300` 对应 raw=700；读回 raw=700 时反馈逻辑位置为 `+300`、
速度取反。8 个轴各自独立保存自己的映射，互不影响。

## 5. 使用示例

### 5.1 安全上电

`Srv_Init()` 后所有扭矩都是关闭状态。建议先读取每个舵机当前位置并下发当前位置作为第一条目标，
再打开扭矩，避免朝未知目标跳动。

```c
#include "servo_port.h"
#include "servo.h"

void Joints_Init(void)
{
    srv_fb_t fb;

    if (Srv_Init() != SRV_OK)
    {
        Error_Handler();
    }
    for (uint8_t kind = 0U; kind < (uint8_t)SRV_CNT; ++kind)
    {
        for (uint8_t axis = 0U; axis < SRV_AXES; ++axis)
        {
            srv_t *srv = Srv_Get((srv_kind_t)kind, axis);
            /* 初次上电：先确认反馈正常，用当前位置作为目标，再打开扭矩。 */
            if ((Srv_GetFb(srv, &fb) != SRV_OK) ||
                (Srv_Move(srv, fb.pos, 100U, 20U) != SRV_OK) ||
                (Srv_Enable(srv, 1U) != SRV_OK))
            {
                Error_Handler(); /* 实际项目请换成安全停机策略 */
            }
        }
    }
}
```

`Error_Handler()` 在真正机构上未必适合直接停下，需要按姿态和安全性处理。上电前确认机构无干涉，
收放动作前确认翼轮已停转。

### 5.2 左右开合：每轴独立控制

APP 为每个 WING 舵机保存两个标定好的机械端点：`WING_GUARD`（水平护桨）和
`WING_WHEEL`（竖直贴车身）。四轴可以各自处于不同开合状态，互不联动：

```c
srv_t *wing = Srv_Get(SRV_WING, axis);
srv_status_t st = Srv_Move(wing, target_pos, speed, acc);
if (st != SRV_OK)
{
    /* SRV_E_PARAM=超软限位/参数；SRV_E_TIMEOUT/SUM=USART2 通信；SRV_E_STAT=舵机告警 */
}
```

翼轮飞行时水平护桨，地面时竖直贴车身作为车轮。翼轮驱动仍由 MG310 接口控制。
保持力矩时不要随意 `Srv_Enable(wing, 0U)`，否则翼轮可能在重力下掉落。
四个桨叶/翼轮应全部到达护桨位置后才允许起飞；地面切换前先保证翼轮停转并处在安全高度。

### 5.3 前后俯仰：每轴独立调平

四个 PITCH 舵机每个控制一个轴的俯仰。APP 从 IMU 得到实际俯仰误差，经自稳控制器为每个轴算出目标
关节位置 `pos_cmd`，再按控制周期下发：

```c
srv_t *pitch = Srv_Get(SRV_PITCH, axis);
if (Srv_Move(pitch, pos_cmd, 200U, 20U) != SRV_OK)
{
    /* USART3 通信失败或舵机告警，按 APP 姿态安全策略处理。 */
}
```

接口本身不做 IMU 采样或俯仰 PID；它只执行目标位置和回读反馈。前高后低时，控制器可以分别改变
四个 PITCH 舵机的位置，使机身恢复到目标姿态。俯仰关节承受车身重力，应逐轴设置合理软限位、速度、
加速度和扭矩限幅，持续监控 `temp/curr/stat`。

## 6. 使用限制

- 这些接口为阻塞式 HAL 收发，需在任务上下文调用；一路总线同一时刻只允许一个事务。
  同一总线多任务访问由 APP 加互斥；USART2 和 USART3 是两路独立资源。
- `Srv_Init()` 只绑定/创建对象，不发送 PING、不自动使能、不校准。首次联调先单轴 `Srv_GetFb`
  和低速小幅 `Srv_Move`，然后再接齐八个舵机。
- 接口只负责位置模式；改舵机运行模式、EPROM ID/波特率仍用底层 `STS_Read/STS_Write`，并先关扭矩/写锁。
- 机械硬限位、电源保险、急停和防夹不由本层替代。

## 7. 验证范围

- 主机端 HAL/STS3250 替身测试通过：两路总线（USART2/3）独立收发、8 个 ID 分别寻址、
  四轴使能、正反向位置映射、零点偏移、逻辑软限位、逻辑反馈转换和 `SRV_E_STAT` 故障反馈；
- 使用工程实际 ARMCC5 配置编译通过，并已链接完整工程镜像；
- 尚未在实舵机/机械机构上验证。使用前必须标定八个舵机的 ID、零点、方向和软限位。
