# 遥控与飞控通信 BSP

遥控器数据不直接进 STM32，而是经过飞控转一道：

```text
遥控器 → 接收机 → 飞控 Pixhawk 6C → TELEM2 → UART4 → STM32
```

本模块只提供数据：遥控指令、是否解锁、是否在地面、电池电量。**不控制电机和舵机，也不会让飞控解锁、上锁。**

> 状态：Keil 编译通过，电脑端测试通过，**未在硬件上验证**。

## 1. 文件

| 文件 | 作用 |
| --- | --- |
| `APP/app_rc` | 通信任务 `rcTask`，以及给其他任务用的 `App_RcGet()`、`App_FcGet()` |
| `BSP/rc` | 把通道值翻译成前进、转向、模式、急停。通道分配在 `rc.h` 开头 |
| `BSP/fc_link` | MAVLink 收发和失联判断 |
| `BSP/fc_port` | UART4 中断接收、环形缓冲。换串口只改 `fc_port.c` 开头的宏 |
| `LIB/mavlink` | MAVLink v2 官方库（common 方言），第三方代码，不要手改 |

## 2. 接线（U4 插座，115200 8N1）

| STM32 | 飞控 TELEM2 |
| --- | --- |
| PC10（TX） | 3 脚 RX |
| PC11（RX） | 2 脚 TX |
| GND | 6 脚 GND |

5V 不接。**不要接到 U2、U3，那是舵机总线。**

飞控参数：`MAV_1_CONFIG = TELEM 2`，`MAV_1_MODE = Minimal`，`SER_TEL2_BAUD = 115200`，`UXRCE_DDS_CFG = Disabled`。

## 3. 用法

`freertos.c` 已经调用了 `App_RcInit()`。在控制任务里：

```c
#include "app_rc.h"

rc_cmd_t rc;

App_RcGet(&rc);
if ((rc.ok == 0U) || (rc.estop != 0U))
{
    Mot_Stop(...);                 /* 失联或急停：必须先判断这一条 */
}
else
{
    /* rc.fwd、rc.turn 都是 -1000～+1000，和 Mot_Set() 的范围一致 */
}
```

- 遥控 0.5 s 没数据，或飞控心跳 1.5 s 没数据，`ok` 变 0，摇杆值全部清零。
- 通信任务卡死时，数据会自动过期，`ok` 同样变 0。
- `estop_n` 每收到一帧急停加 1。按得再短，和上次的值比较也能发现。
- `App_FcGet()` 取飞控数据，再用 `Fc_Land()`、`Fc_Batt()` 判断。返回 `FC_LAND_UNKNOWN` 时按可能在空中处理。

**停车、变形条件、摇杆回中才起步等安全逻辑，要由 APP 的状态机实现，本模块没有。**

## 4. 通道（临时分配，待定）

| 通道 | 作用 |
| --- | --- |
| CH1 | 转向，正 = 右转 |
| CH2 | 前进后退，正 = 前进 |
| CH5 | 模式：低 = 轮行，中 = 不变，高 = 飞行 |
| CH6 | 急停：高 = 按下 |

CH5 不要同时设成飞控的飞行模式开关，否则切飞行模式会触发变形请求。

## 5. 合并时注意

- `HAL_UART_RxCpltCallback()`、`HAL_UART_ErrorCallback()` 写在 `fc_port.c`，全工程只能各有一份。别的串口要用中断时，在这两个函数里按 `huart` 分开处理。
- UART4 的中断在 `fc_port.c` 里打开，没有改 `.ioc`。以后若在 CubeMX 里打开 UART4 中断，会提示 `UART4_IRQHandler` 重复定义，删掉 `fc_port.c` 里的那个即可。
- `rcTask` 栈 3072 字节（静态分析最深 848 字节），优先级 `osPriorityBelowNormal`。控制任务的优先级要比它高。

## 6. 首次上板

1. **拆掉螺旋桨，轮子架空。**
2. 在 Watch 窗口看 `g_pub`（`app_rc.c`）：`hb_t.seen` 变 1，`ch[]` 随摇杆变化。
3. 关掉遥控器，确认约 0.5 s 后 `App_RcGet()` 得到 `ok = 0`。
4. `Fc_PortErr()`、`Fc_PortOvf()` 应基本不增长；一直增长就检查接线和波特率。
