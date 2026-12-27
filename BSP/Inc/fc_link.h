/**
 * @file    fc_link.h
 * @brief   和飞控(Pixhawk 6C / PX4)的 MAVLink 通信：收遥控、解锁、落地、电池数据。未在硬件上验证
 *
 * 本层只收数据、发心跳和数据请求，不会让飞控解锁、上锁或改模式。
 * 只能由一个任务调用；其他任务请用 APP 层的 App_FcGet() / App_RcGet()。
 */
#ifndef BSP_FC_LINK_H
#define BSP_FC_LINK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FC_CH_N 6U /**< 读取遥控 CH1～CH6 */

/** 落地状态，数值与 MAVLink 的 MAV_LANDED_STATE 一致。 */
typedef enum
{
    FC_LAND_UNKNOWN = 0, /**< 不知道，按可能在空中处理 */
    FC_LAND_GROUND = 1,  /**< 在地面 */
    FC_LAND_AIR = 2,     /**< 在空中 */
    FC_LAND_TAKEOFF = 3, /**< 正在起飞 */
    FC_LAND_LANDING = 4  /**< 正在降落 */
} fc_land_t;

/** 时间戳。seen 区分"从没收到"和"刚刚收到"，避免刚上电就误判为在线。 */
typedef struct
{
    uint32_t ms;
    uint8_t seen;
} fc_stamp_t;

/** 飞控最近一次发来的数据。判断是否有效请用下面的函数，不要直接读。 */
typedef struct
{
    fc_stamp_t hb_t;    /**< 心跳时间 */
    fc_stamp_t rc_t;    /**< 遥控时间 */
    fc_stamp_t land_t;  /**< 落地状态时间 */
    fc_stamp_t batt_t;  /**< 电池时间 */
    uint32_t estop_n;   /**< 收到"急停按下"的帧数；变大就说明按过，再短也不会漏 */
    uint32_t tx_err;    /**< 发送失败次数，调试用 */
    uint16_t ch[FC_CH_N]; /**< 通道原始值，一般 1000～2000 */
    uint16_t batt_mv;   /**< 电池电压 mV，0=未知 */
    int8_t batt_pct;    /**< 电量 %，-1=未知 */
    uint8_t ch_n;       /**< 飞控报告的通道数 */
    uint8_t armed;      /**< 1=飞控已解锁，旋翼可能会转 */
    uint8_t land;       /**< 落地状态，见 fc_land_t */
} fc_state_t;

/** 初始化串口和内部状态，返回 1 成功。 */
uint8_t Fc_Init(void);

/** 处理收到的全部字节，更新状态。 */
void Fc_Poll(uint32_t now);

/** 按时发送心跳，并请求还没收到的数据。 */
void Fc_Update(uint32_t now);

/** 当前数据，只能在调用 Fc_Poll() 的任务里读。 */
const fc_state_t *Fc_State(void);

/** 飞控在线：1.5 s 内收到过心跳。 */
uint8_t Fc_LinkOk(const fc_state_t *fc, uint32_t now);

/** 遥控在线：0.5 s 内收到过、通道数够、数值都在合理范围内。 */
uint8_t Fc_RcOk(const fc_state_t *fc, uint32_t now);

/** 落地状态；断线或超过 1 s 没更新时返回 FC_LAND_UNKNOWN。 */
fc_land_t Fc_Land(const fc_state_t *fc, uint32_t now);

/** 电量 %；超过 3 s 没更新时返回 -1。 */
int8_t Fc_Batt(const fc_state_t *fc, uint32_t now);

#ifdef __cplusplus
}
#endif

#endif /* BSP_FC_LINK_H */
