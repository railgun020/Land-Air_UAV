# 遥控模块

遥控数据经飞控（Pixhawk 6C）从 UART4 读进来。未在硬件上验证。

## 接线（U4 插座，115200）

| STM32 | 飞控 TELEM2 |
| --- | --- |
| PC10（TX） | 3 脚 |
| PC11（RX） | 2 脚 |
| GND | 6 脚 |

5V 不接。

## 用法

`freertos.c` 里已经调用 `App_RcInit()`，直接读即可：

```c
#include "app_rc.h"

rc_cmd_t rc;

App_RcGet(&rc);
if ((rc.ok == 0U) || (rc.estop != 0U))
{
    /* 失联或急停：停车。本模块不会自动停车，必须自己判断 */
}
else
{
    /* 用 rc.fwd、rc.turn、rc.mode 控制 */
}
```

| 字段 | 通道 | 含义 |
| --- | --- | --- |
| `ok` | — | 1 = 遥控在线 |
| `turn` | CH1 | -1000～+1000，正 = 右转 |
| `fwd` | CH2 | -1000～+1000，正 = 前进 |
| `mode` | CH5 | `RC_MODE_DRIVE` 轮行 / `RC_MODE_HOLD` 不变 / `RC_MODE_FLY` 飞行 |
| `estop` | CH6 | 1 = 急停 |

需要解锁、落地、电池数据时用 `App_FcGet()`，见 `fc_link.h`。

## 修改

- 换通道：`rc.h` 开头的 `RC_CH_*`
- 换串口：`fc_port.c` 开头的宏
- 别的串口也要用接收中断时，在 `fc_port.c` 的 `HAL_UART_RxCpltCallback()` 里加，不要另写一个
