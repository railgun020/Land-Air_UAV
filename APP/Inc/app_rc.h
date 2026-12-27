/**
 * @file    app_rc.h
 * @brief   遥控通信任务，以及给其他任务用的读取接口。未在硬件上验证
 *
 * 用法（在控制任务里）：
 *     rc_cmd_t rc;
 *     App_RcGet(&rc);
 *     if ((rc.ok == 0U) || (rc.estop != 0U)) { 停车; }  // 必须先判断失联和急停
 *     else { 用 rc.fwd、rc.turn 控制轮子; }
 */
#ifndef APP_RC_H
#define APP_RC_H

#include "fc_link.h"
#include "rc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** 打开串口并创建通信任务。在 MX_FREERTOS_Init() 里调用一次。 */
void App_RcInit(void);

/** 读取最新遥控指令。任何任务都能调用，不能在中断里用。 */
void App_RcGet(rc_cmd_t *cmd);

/** 读取飞控数据（解锁、落地、电池）。任何任务都能调用，不能在中断里用。 */
void App_FcGet(fc_state_t *fc);

#ifdef __cplusplus
}
#endif

#endif /* APP_RC_H */
