/**
 * @file    servo_port.h
 * @brief   两类关节舵机的板级入口，APP 只包含 servo.h 和 servo_port.h。
 */
#ifndef BSP_SERVO_PORT_H
#define BSP_SERVO_PORT_H

#include "servo.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SRV_AXES 4U /**< 每种关节的轴数 */

typedef enum
{
    SRV_WING = 0, /**< 左右开合：四个翼轮收放舵机 */
    SRV_PITCH,    /**< 前后开合：四个俯仰调平舵机 */
    SRV_CNT       /**< 关节类型数量 */
} srv_kind_t;

/** 初始化两路总线和全部八个舵机。 */
srv_status_t Srv_Init(void);

/** 取得指定关节类型和轴号的通用舵机句柄。 */
srv_t *Srv_Get(srv_kind_t kind, uint8_t axis);

#ifdef __cplusplus
}
#endif

#endif /* BSP_SERVO_PORT_H */
