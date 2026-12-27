/**
 * @file    mg310.h
 * @brief   MG310 减速电机驱动：PWM+DIR 输出、硬件编码器测速和位置累计。
 */
#ifndef BSP_MG310_H
#define BSP_MG310_H

#include "main.h"
#include "motor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MG_OUT_MAX 1000 /**< 输出千分比上限 */

/** MG310 板级配置，外设均由 CubeMX 初始化。 */
typedef struct
{
    TIM_HandleTypeDef *pwm; /**< PWM 定时器 */
    uint32_t ch;            /**< PWM 通道 */
    GPIO_TypeDef *dir_port; /**< 方向端口 */
    uint16_t dir_pin;       /**< 方向引脚 */
    uint8_t dir_inv;        /**< 方向取反 */
    TIM_HandleTypeDef *enc; /**< 编码器定时器，CubeMX 选 TI1 and TI2 */
    uint8_t enc_inv;        /**< 计数取反 */
    float cpr;              /**< 输出轴每转计数 */
} mg_cfg_t;

/** MG310 实例，使用前清零。 */
typedef struct
{
    mot_t mot;          /**< 通用电机句柄 */
    mg_cfg_t cfg;       /**< 配置副本 */
    uint32_t raw_last;  /**< 上次计数值 */
    uint32_t ms_last;   /**< 上次采样时刻 */
    int64_t raw_sum;    /**< 累计计数 */
    float rpm;          /**< 输出轴转速 */
    float rev;          /**< 累计圈数 */
    uint8_t fwd_last;   /**< 上次方向 */
    uint8_t first;      /**< 首次采样标志 */
} mg_t;

/** 初始化一路 MG310。 */
mot_status_t MG_Init(mg_t *mg, const mg_cfg_t *cfg);

/** 设置 MG310 输出，out 范围 -1000～+1000。 */
mot_status_t MG_Set(mg_t *mg, int16_t out);

/** 停止 MG310 输出。 */
mot_status_t MG_Stop(mg_t *mg);

/** 读取编码器并更新 MG310 转速和位置。 */
mot_status_t MG_Update(mg_t *mg, uint32_t now);

/** 读取 MG310 输出轴转速。 */
mot_status_t MG_GetRpm(const mg_t *mg, float *rpm);

/** 读取 MG310 输出轴累计圈数。 */
mot_status_t MG_GetRev(const mg_t *mg, float *rev);

/** 清零 MG310 转速和位置累计。 */
mot_status_t MG_Reset(mg_t *mg);

#ifdef __cplusplus
}
#endif

#endif /* BSP_MG310_H */
