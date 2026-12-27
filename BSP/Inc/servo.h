/**
 * @file    servo.h
 * @brief   位置舵机通用接口，APP 不直接访问 STS3250 寄存器或 HAL。
 *
 * 位置单位为“关节步”：4096 步对应输出轴 360°，数值为相对安装零点的有符号值。
 * 速度单位为步/秒，加速度档位沿用舵机驱动的 0～254。
 */
#ifndef BSP_SERVO_H
#define BSP_SERVO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum
{
    SRV_OK = 0,         /**< 成功 */
    SRV_E_PARAM = -1,   /**< 参数或限位非法 */
    SRV_E_INIT = -2,    /**< 未初始化 */
    SRV_E_BUSY = -3,    /**< 总线忙 */
    SRV_E_TIMEOUT = -4, /**< 应答超时 */
    SRV_E_UART = -5,    /**< UART 错误 */
    SRV_E_FRAME = -6,   /**< 帧头错误 */
    SRV_E_ID = -7,      /**< 应答 ID 错误 */
    SRV_E_LEN = -8,     /**< 长度错误 */
    SRV_E_SUM = -9,     /**< 校验错误 */
    SRV_E_STAT = -10,   /**< 舵机状态告警 */
    SRV_E_OVF = -11     /**< 应答溢出 */
} srv_status_t;

typedef struct srv srv_t;
typedef struct srv_fb srv_fb_t;

/** 各舵机驱动统一实现的操作表。 */
typedef struct
{
    srv_status_t (*enable)(srv_t *srv, uint8_t on);
    srv_status_t (*move)(srv_t *srv, int16_t pos, uint16_t spd, uint8_t acc);
    srv_status_t (*get_fb)(srv_t *srv, srv_fb_t *fb);
} srv_ops_t;

struct srv
{
    const srv_ops_t *ops; /**< 驱动操作表 */
    void *ctx;            /**< 驱动私有对象 */
    uint8_t ready;        /**< 初始化成功后置 1 */
};

/** 舵机运行反馈，位置单位步、速度单位步/秒、电压单位 mV、温度单位 °C。 */
struct srv_fb
{
    int16_t pos;   /**< 当前逻辑位置 */
    int16_t spd;   /**< 当前逻辑速度 */
    int16_t load;  /**< 负载原始值 */
    int16_t curr;  /**< 电流原始值 */
    uint16_t volt; /**< 供电电压 */
    uint8_t temp;  /**< 内部温度 */
    uint8_t move;  /**< 运动标志 */
    uint8_t stat;  /**< 状态位 */
};

/** 判断舵机句柄是否可用。 */
static inline uint8_t Srv_Ready(const srv_t *srv)
{
    return ((srv != NULL) && (srv->ready != 0U) &&
            (srv->ops != NULL) && (srv->ops->enable != NULL)) ? 1U : 0U;
}

/** 打开或关闭舵机扭矩输出。 */
static inline srv_status_t Srv_Enable(srv_t *srv, uint8_t on)
{
    if (srv == NULL)
    {
        return SRV_E_PARAM;
    }
    if (Srv_Ready(srv) == 0U)
    {
        return SRV_E_INIT;
    }
    return srv->ops->enable(srv, on);
}

/** 指令舵机转到目标位置，spd 为步/秒，acc 为加速度档位。 */
static inline srv_status_t Srv_Move(srv_t *srv, int16_t pos, uint16_t spd, uint8_t acc)
{
    if (srv == NULL)
    {
        return SRV_E_PARAM;
    }
    if (Srv_Ready(srv) == 0U)
    {
        return SRV_E_INIT;
    }
    return srv->ops->move(srv, pos, spd, acc);
}

/** 读取舵机当前位置、速度、电压、温度和状态。 */
static inline srv_status_t Srv_GetFb(srv_t *srv, srv_fb_t *fb)
{
    if ((srv == NULL) || (fb == NULL))
    {
        return SRV_E_PARAM;
    }
    if (Srv_Ready(srv) == 0U)
    {
        return SRV_E_INIT;
    }
    return srv->ops->get_fb(srv, fb);
}

#ifdef __cplusplus
}
#endif

#endif /* BSP_SERVO_H */
