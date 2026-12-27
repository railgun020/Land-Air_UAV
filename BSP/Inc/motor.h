/**
 * @file    motor.h
 * @brief   通用电机接口，APP 只依赖本文件，不直接访问 HAL 或具体电机。
 */
#ifndef BSP_MOTOR_H
#define BSP_MOTOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    MOT_OK = 0,          /**< 成功 */
    MOT_E_PARAM = -1,    /**< 参数或配置非法 */
    MOT_E_INIT = -2,     /**< 驱动未初始化 */
    MOT_E_RANGE = -3,    /**< 输出超出 -1000～+1000 */
    MOT_E_HAL = -4       /**< HAL 启动外设失败 */
} mot_status_t;

typedef struct mot mot_t;

/** 各电机驱动统一实现的操作表。 */
typedef struct
{
    mot_status_t (*set)(mot_t *mot, int16_t out);
    mot_status_t (*stop)(mot_t *mot);
    mot_status_t (*update)(mot_t *mot, uint32_t now);
    mot_status_t (*get_rpm)(const mot_t *mot, float *rpm);
    mot_status_t (*get_rev)(const mot_t *mot, float *rev);
    mot_status_t (*reset)(mot_t *mot);
} mot_ops_t;

struct mot
{
    const mot_ops_t *ops; /**< 驱动操作表 */
    void *ctx;            /**< 驱动私有对象 */
    uint8_t ready;        /**< 初始化成功后置 1 */
};

/** 判断电机句柄是否可用。 */
static inline uint8_t Mot_Ready(const mot_t *mot)
{
    return ((mot != NULL) && (mot->ready != 0U) &&
            (mot->ops != NULL) && (mot->ops->set != NULL)) ? 1U : 0U;
}

/** 设置带方向输出，out 范围 -1000～+1000，0 为停止。 */
static inline mot_status_t Mot_Set(mot_t *mot, int16_t out)
{
    if (mot == NULL)
    {
        return MOT_E_PARAM;
    }
    if (Mot_Ready(mot) == 0U)
    {
        return MOT_E_INIT;
    }
    return mot->ops->set(mot, out);
}

/** 停止电机输出。 */
static inline mot_status_t Mot_Stop(mot_t *mot)
{
    if (mot == NULL)
    {
        return MOT_E_PARAM;
    }
    if (Mot_Ready(mot) == 0U)
    {
        return MOT_E_INIT;
    }
    return mot->ops->stop(mot);
}

/** 按 now 毫秒时间更新转速和位置。 */
static inline mot_status_t Mot_Update(mot_t *mot, uint32_t now)
{
    if (mot == NULL)
    {
        return MOT_E_PARAM;
    }
    if (Mot_Ready(mot) == 0U)
    {
        return MOT_E_INIT;
    }
    return mot->ops->update(mot, now);
}

/** 读取输出轴转速，单位 RPM。 */
static inline mot_status_t Mot_GetRpm(const mot_t *mot, float *rpm)
{
    if ((mot == NULL) || (rpm == NULL))
    {
        return MOT_E_PARAM;
    }
    if (Mot_Ready(mot) == 0U)
    {
        return MOT_E_INIT;
    }
    return mot->ops->get_rpm(mot, rpm);
}

/** 读取输出轴累计圈数。 */
static inline mot_status_t Mot_GetRev(const mot_t *mot, float *rev)
{
    if ((mot == NULL) || (rev == NULL))
    {
        return MOT_E_PARAM;
    }
    if (Mot_Ready(mot) == 0U)
    {
        return MOT_E_INIT;
    }
    return mot->ops->get_rev(mot, rev);
}

/** 清零转速和位置累计。 */
static inline mot_status_t Mot_Reset(mot_t *mot)
{
    if (mot == NULL)
    {
        return MOT_E_PARAM;
    }
    if (Mot_Ready(mot) == 0U)
    {
        return MOT_E_INIT;
    }
    return mot->ops->reset(mot);
}

#ifdef __cplusplus
}
#endif

#endif /* BSP_MOTOR_H */
