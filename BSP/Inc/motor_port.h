/**
 * @file    motor_port.h
 * @brief   两路前轮 MG310 的板级入口，APP 只包含本文件和 motor.h。
 */
#ifndef BSP_MOTOR_PORT_H
#define BSP_MOTOR_PORT_H

#include "motor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    MOT_FL = 0, /**< 左前轮 */
    MOT_FR,     /**< 右前轮 */
    MOT_CNT     /**< 电机数量 */
} mot_id_t;

/** 初始化两路前轮 MG310。 */
mot_status_t Mot_Init(void);

/** 取得指定电机的通用句柄。 */
mot_t *Mot_Get(mot_id_t id);

#ifdef __cplusplus
}
#endif

#endif /* BSP_MOTOR_PORT_H */
