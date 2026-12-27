/**
 * @file    rc.h
 * @brief   把遥控通道值翻译成操作指令。未在硬件上验证
 *
 * 通道分配是临时的，还没最后定，要改就改下面的 RC_CH_*。
 */
#ifndef BSP_RC_H
#define BSP_RC_H

#include <stdint.h>

#include "fc_link.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 通道下标，从 0 开始：0 就是 CH1。 */
#define RC_CH_TURN  0U /**< CH1 右摇杆左右：转向 */
#define RC_CH_FWD   1U /**< CH2 右摇杆上下：前进后退 */
#define RC_CH_MODE  4U /**< CH5 三段开关：低=轮行，中=不变，高=飞行 */
#define RC_CH_ESTOP 5U /**< CH6 两段开关：高=急停 */

#define RC_ESTOP_ON 1500U /**< 急停通道高于这个值算按下 */

/** 模式拨杆请求。 */
typedef enum
{
    RC_MODE_HOLD = 0, /**< 中位，保持不变 */
    RC_MODE_DRIVE,    /**< 请求轮行 */
    RC_MODE_FLY       /**< 请求飞行 */
} rc_mode_t;

/** 遥控指令。用之前必须先判断 ok 和 estop。 */
typedef struct
{
    uint8_t ok;       /**< 1=遥控在线；0 时下面各项都是 0 */
    uint8_t estop;    /**< 1=急停按下 */
    int16_t fwd;      /**< -1000～+1000，正=前进，范围和 Mot_Set() 一致 */
    int16_t turn;     /**< -1000～+1000，正=右转 */
    rc_mode_t mode;   /**< 模式拨杆 */
    uint32_t estop_n; /**< 急停帧累计数，变大说明按过急停，再短也不会漏 */
} rc_cmd_t;

/** 根据飞控数据得到遥控指令。飞控断线或遥控失联时 ok=0。 */
void Rc_Decode(const fc_state_t *fc, uint32_t now, rc_cmd_t *cmd);

#ifdef __cplusplus
}
#endif

#endif /* BSP_RC_H */
