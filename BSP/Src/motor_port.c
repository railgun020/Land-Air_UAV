/**
 * @file    motor_port.c
 * @brief   两路前轮 MG310 的板级配置。
 */
#include "motor_port.h"
#include "mg310.h"
#include "tim.h"

#define MG_HALL_PPR   13.0f   /* 每相每转脉冲数 */
#define MG_GEAR_RATIO 20.409f /* 减速比 */
#define MG_CPR        (4.0f * MG_HALL_PPR * MG_GEAR_RATIO)

static mg_t g_mg[MOT_CNT];

static const mg_cfg_t g_mg_cfg[MOT_CNT] =
{
    [MOT_FL] =
    {
        .pwm = &htim4,
        .ch = TIM_CHANNEL_1,      /* PD12 */
        .dir_port = GPIOF,
        .dir_pin = IN1B_Pin,      /* PF4 */
        .dir_inv = 0U,
        .enc = &htim2,            /* PA0/PA1 */
        .enc_inv = 0U,
        .cpr = MG_CPR
    },
    [MOT_FR] =
    {
        .pwm = &htim4,
        .ch = TIM_CHANNEL_3,      /* PD14 */
        .dir_port = GPIOE,
        .dir_pin = IN3B_Pin,      /* PE4 */
        .dir_inv = 0U,
        .enc = &htim23,           /* PG12/PG13 */
        .enc_inv = 0U,
        .cpr = MG_CPR
    }
};

mot_status_t Mot_Init(void)
{
    uint32_t i;

    for (i = 0U; i < (uint32_t)MOT_CNT; ++i)
    {
        mot_status_t st = MG_Init(&g_mg[i], &g_mg_cfg[i]);
        if (st != MOT_OK)
        {
            return st;
        }
    }
    return MOT_OK;
}

mot_t *Mot_Get(mot_id_t id)
{
    if ((uint32_t)id >= (uint32_t)MOT_CNT)
    {
        return NULL;
    }
    return &g_mg[id].mot;
}
