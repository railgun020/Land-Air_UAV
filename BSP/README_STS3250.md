# STS3250 飞特舵机 BSP

本目录是飞特 STS3250（C001/C002 通用）TTL 串口舵机的底层驱动，依据为项目内商家资料：

- `SMS&STS通信协议和内存表/舵机协议手册-磁编码版本(220403).pdf`
- `SMS&STS通信协议和内存表/磁编码SMS&STS-内存表解析_220328.xlsx`
- `STS系列舵机规格书/STS3250-C001规格书--20240116.pdf`
- `飞特协议-单片机例程/.../FTServo_stm32HAL-main` 的寄存器与符号位约定

## 1. 分层与命名

```text
APP
 └─ STS_xxx()          sts3250.h/.c          设备层：寄存器语义、位置/反馈解析
     └─ STS_Busxxx()   sts3250_port.h/.c     端口层：HAL 收发、方向切换、统计
         └─ STS_xxx()  sts3250_protocol.h/.c 协议层：组包、解包、校验，不含 HAL
```

- 电机接口前缀统一为 `Mot_`，MG310 为 `MG_`，舵机为 `STS_`；类型用小写 `mot_t / mg_t / sts_t`。
- 所有公共接口在头文件中用一行中文注释说明作用，具体用法、量程和注意事项集中在本说明。
- 端口对象 `sts_bus_t` 和设备对象 `sts_t` 由调用方静态分配，不使用 `malloc`。
- 一层只做一件事：协议错查 `STS_Parse()`/`STS_Sum()`；串口超时或收发方向查端口层；
  舵机告警查 `STS_LastStat()` 或反馈的 `stat`。

## 2. 片内资源配置由 CubeMX 完成

**驱动不再修改 `huart->Init`，不调用 `HAL_UART_Init()` / `HAL_HalfDuplex_Init()`，
也不改 HDSEL、波特率、引脚复用、NVIC 或 DMA。** `STS_BusInit()` 只保存端口指针、
超时和可选方向脚；运行期只按方向调用 HAL 收发函数并统计。

在 CubeMX 中配置目标 USART：

- 波特率按舵机实际值设置，出厂默认 `1000000`；数据格式 8N1、无流控。
- **舵机 Signal/TTL 单线直接接 MCU 时**：将对应 USART 设为单线半双工/`HDSEL`，
  可把 TX 脚作为双向信号线，RX 脚释放。`STS_BusInit()` 会读取 CubeMX 已配置的
  HDSEL 位；发送前仅调用 `HAL_HalfDuplex_EnableTransmitter()`，发送完成后调用
  `HAL_HalfDuplex_EnableReceiver()` 切回接收，这是运行时方向切换，不改外设配置。
- 使用外部全双工 TTL 转接板时：CubeMX 不选 HDSEL，保持普通异步收发；
  `dir_port` 填 `NULL`。若该转接板需要方向脚，在 CubeMX 把该 GPIO 配成输出，
  再填 `dir_port/dir_pin/dir_act`，驱动仅在发送前后写电平，不初始化引脚。
  已设 HDSEL 又配置方向脚会返回 `STS_E_PARAM`。
- 舵机需 6～12 V 独立供电（典型 12 V），逻辑高 2～5 V，必须与 MCU 共地。

本驱动不绑定具体串口，下面用 CubeMX 已配置好的 `huart2` 举例：

```c
#include <string.h>
#include "usart.h"
#include "sts3250.h"

static sts_bus_t g_bus;
static sts_t g_j1;
static sts_t g_j2;

static void Servo_Init(void)
{
    sts_bus_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.uart = &huart2;   /* CubeMX 已配置：1 Mbps、8N1、HDSEL 单线半双工 */
    cfg.timeout = 5U;    /* 单次收发超时，单位 ms，范围 1～1000 */

    if (STS_BusInit(&g_bus, &cfg) != STS_OK)
    {
        Error_Handler();
    }
    /* 舵机上电稳定后再绑定；总线内每个舵机 ID 必须唯一，出厂 ID=1。 */
    if ((STS_Init(&g_j1, &g_bus, 1U) != STS_OK) ||
        (STS_Init(&g_j2, &g_bus, 2U) != STS_OK))
    {
        Error_Handler();
    }
}
```

在 `main.c` 的 `MX_USART2_UART_Init()` 之后、调度器启动前调用 `Servo_Init()` 即可，
当前工程未自动调用。`cfg.timeout` 是驱动软件等待上限，不是片内外设配置。

## 3. 公共接口

| 接口 | 作用 |
| --- | --- |
| `STS_Init(&dev, &bus, id)` | 绑定舵机对象和 ID，不访问总线；在线检查用 `STS_Ping` |
| `STS_Ping(&dev)` | PING，应答合法、ID 正确且状态字节为 0 才返回 `STS_OK` |
| `STS_Read(&dev, reg, buf, n)` | 连续读取 1～32 字节寄存器 |
| `STS_Write(&dev, reg, buf, n)` | 连续写入 1～32 字节并等待应答 |
| `STS_Torque(&dev, on)` | 写 `STS_REG_TORQUE`，1 打开扭矩、0 关闭 |
| `STS_Limit(&dev, lim)` | 写 `STS_REG_TLIM`，范围 0～1000，1000=100% |
| `STS_Pos(&dev, pos, spd, acc)` | 位置模式立即写加速度、目标位置、时间 0、速度 |
| `STS_SyncPos(&bus, tgt, n)` | 广播同步写 1～8 路位置，无应答，同一帧同时启动 |
| `STS_ReadFb(&dev, &fb)` | 一次连续读回位置、速度、负载、电压、温度、运动、电流和状态 |
| `STS_LastStat(&dev)` | 最近一次合法应答的状态字节；通信错误不覆盖上次值 |

端口层另有 `STS_BusInit()`、`STS_BusSend()`、`STS_BusRecv()`；协议层有
`STS_Sum()`、`STS_Pack()`、`STS_Parse()`，分别用于校验和、组包和解析，便于单独调试。

### 3.1 返回码与调试

| 返回码 | 含义 / 排查方向 |
| --- | --- |
| `STS_E_PARAM` | 空指针、ID、长度、位置/速度/加速度/超时超范围 |
| `STS_E_INIT` | 端口或舵机对象未初始化 |
| `STS_E_BUSY` | HAL 忙：同一 huart 正在被其他代码使用 |
| `STS_E_TIMEOUT` | 没等到完整应答：查 ID、波特率、供电、TX 信号、CubeMX 的 HDSEL 配置 |
| `STS_E_UART` | HAL 传输错误或方向切换失败 |
| `STS_E_FRAME` | 应答帧头不是 FF FF：查回声、共地、干扰或总线冲突 |
| `STS_E_ID` | 应答 ID 不符：总线有重复 ID 或接了其他设备 |
| `STS_E_LEN` | 长度或返回数据字节数不符 |
| `STS_E_SUM` | 校验和错误：查半双工回声、TX/RX 接法、干扰 |
| `STS_E_STAT` | 通信正常，但舵机状态字节非零 |
| `STS_E_OVF` | 应答长度超过本地接收缓冲 |

- 端口统计：`bus.tx_n`、`bus.rx_n`、`bus.tx_err`、`bus.rx_err`、`bus.hal_last`。
- 舵机状态：`STS_LastStat(&dev)` 或 `fb.stat`，位定义 `STS_STAT_VOLT`(bit0)、
  `STS_STAT_MAG`(bit1)、`STS_STAT_TEMP`(bit2)、`STS_STAT_CURR`(bit3)、`STS_STAT_LOAD`(bit5)。
- `STS_Read()` 在状态字节非零时仍会把已通过校验的数据写入 `buf`，再返回 `STS_E_STAT`；
  `STS_ReadFb()` 此时同样已填充 `fb`。通信失败时不要使用缓冲旧值。

### 3.2 原始寄存器读写

```c
uint8_t id = 0U;

/* 读 ID 寄存器 0x05，成功后 id 应为 1。 */
if (STS_Read(&g_j1, STS_REG_ID, &id, 1U) != STS_OK)
{
    /* 查看返回码、g_bus.hal_last、g_j1.last_stat。 */
}

/* 写寄存器前关闭 EPROM 写锁的例子，勿在普通控制循环里执行。 */
uint8_t unlock = 0U;
(void)STS_Write(&g_j1, STS_REG_LOCK, &unlock, 1U);
```

寄存器常量集中在 `sts3250.h` 的 `sts_reg_t`：`STS_REG_ID`、`STS_REG_BAUD`、
`STS_REG_MODE`、`STS_REG_TORQUE`、`STS_REG_ACC`、`STS_REG_POS`、`STS_REG_SPD`、
`STS_REG_TLIM`、`STS_REG_STAT`、`STS_REG_CURR_FB` 等。1 Mbps 默认、ID=1 只是出厂值，
需以实际舵机为准；修改 ID、波特率等 EPROM 参数后要分别重新初始化端口/舵机对象。

### 3.3 位置控制

```c
/* 首次上电：先限扭矩，再开扭矩；之后给目标位置 2048、速度 1000 步/s、加速度 50。 */
if ((STS_Limit(&g_j1, 300U) == STS_OK) &&
    (STS_Torque(&g_j1, 1U) == STS_OK))
{
    (void)STS_Pos(&g_j1, 2048, 1000U, 50U);
}
```

- `pos`：目标步数 `-32766～+32766`，360° 对应 4096 步，负值用于多圈负方向，
  驱动按飞特符号-幅值格式编码，不是二进制补码。
- `spd`：`0～32766` 步/s，`0` 表示不限速；`acc`：`0～254`，每级约 100 步/s²。
- **`STS_Pos()` 不自动开扭矩**，需先 `STS_Torque(&dev, 1U)`；切换模式前先关扭矩。
- `STS_MODE_POS / VEL / PWM / STEP` 对应 0～3；反馈和控制周期以任务调度为准，
  不建议无间隔重复刷位置。
- `STS_Limit()` 写 SRAM 当前限幅；EPROM 最大扭矩是 `STS_REG_TMAX`，两者不同。

### 3.4 多轴同步

```c
sts_tgt_t tgt[2] =
{
    { .id = 1U, .pos =  2048, .spd = 1000U, .acc = 50U },
    { .id = 2U, .pos = -1024, .spd =  800U, .acc = 50U }
};

(void)STS_SyncPos(&g_bus, tgt, 2U); /* 广播无 ACK，只表示发送完成 */
```

最多 8 路，同一总线、位置模式、已开扭矩；重复 ID 或越界返回 `STS_E_PARAM`。
同步写没有应答，通信结果需另用 `STS_Ping()` 或 `STS_ReadFb()` 判断。

### 3.5 反馈读取

```c
sts_fb_t fb;

if (STS_ReadFb(&g_j1, &fb) == STS_OK)
{
    /* fb.pos、fb.spd、fb.volt、fb.temp、fb.move 等可直接使用。 */
}
else if (STS_LastStat(&g_j1) != 0U)
{
    /* 状态非零时 fb 仍已填充，检查 fb.stat。 */
}
```

`sts_fb_t` 字段：位置 `pos`（步）、速度 `spd`（步/s）、负载 `load`（原始值，bit10 方向）、
电流 `curr`（原始值，bit15 方向，6.5 mA/LSB）、电压 `volt`（mV）、温度 `temp`（°C）、
运动 `move`（0/1）、状态 `stat`。一次读取 `0x38` 起 15 字节，包含中间保留字节。
原始电流换算成 mA 由 APP 完成。不同固件批次量程可能不同，以商家规格和实测为准。

## 4. 使用约束

- 这些接口是阻塞式 HAL 收发，需在任务上下文调用；每条总线由一个任务串行访问，
  多任务必须由 APP 加互斥锁。调用任务建议栈不少于 1024 字节。
- `STS_BusInit()` 只能在该 UART 已由 CubeMX 初始化、且未被其他模块使用时调用；
  驱动不会替你修改任何片内配置。
- 写入 EPROM 前先关闭写锁（`STS_REG_LOCK=0`），写入后可按需恢复；校准中位、恢复出厂、
  改 ID/波特率等操作应单独确认，不能放在普通控制循环里。
- 首次上板：单个舵机、空载、低扭矩，先 `STS_Ping()` 再 `STS_ReadFb()`，最后才发位置。

## 5. 验证范围

- 主机端 HAL 串口替身测试通过：手册 PING/READ/WRITE 报文、校验和、ACK、超时及错误帧、
  位置和反馈符号位、故障状态、两轴同步写以及“端口初始化不修改 CubeMX 配置”的检查。
- 用 Keil ARMCC5（工程同版本、`-O0`）和实际 STM32H7 HAL/CMSIS 头文件编译通过；
- 尚未在实舵机上验证；上板前确认 CubeMX 的 USART 模式、HDSEL、波特率和接线。
