/**
 * @file    mg310.c
 * @brief   MG310 驱动：PWM+DIR 输出、编码器测速和位置累计。
 */
#include "mg310.h"

#include <string.h>

/* 判断对象是否已初始化。 */
static uint8_t mg_ok(const mg_t *mg)
{
    return ((mg != NULL) && (mg->mot.ready != 0U)) ? 1U : 0U;
}

/* 判断是否为单一引脚。 */
static uint8_t mg_pin_ok(uint16_t pin)
{
    return ((pin != 0U) && ((pin & (uint16_t)(pin - 1U)) == 0U)) ? 1U : 0U;
}

/* 写方向引脚。 */
static void mg_dir(mg_t *mg, uint8_t fwd)
{
    GPIO_PinState lvl = (fwd != 0U) ? GPIO_PIN_RESET : GPIO_PIN_SET;

    if (mg->cfg.dir_inv != 0U)
    {
        lvl = (lvl == GPIO_PIN_SET) ? GPIO_PIN_RESET : GPIO_PIN_SET;
    }
    HAL_GPIO_WritePin(mg->cfg.dir_port, mg->cfg.dir_pin, lvl);
}

/* 计算计数增量，支持 16/32 位定时器回绕。 */
static int32_t mg_delta(const mg_t *mg, uint32_t raw)
{
    uint32_t last = mg->raw_last;
    uint32_t arr = __HAL_TIM_GET_AUTORELOAD(mg->cfg.enc);
    uint64_t mod, dist;

    if (arr == UINT32_MAX)
    {
        return (int32_t)(raw - last);
    }
    mod = (uint64_t)arr + 1ULL;
    dist = (raw >= last) ? ((uint64_t)raw - last) : (mod - ((uint64_t)last - raw));
    return (dist > (mod >> 1)) ? -(int32_t)(mod - dist) : (int32_t)dist;
}

/* 通用电机接口适配。 */
static mot_status_t mg_op_set(mot_t *mot, int16_t out)
{
    return MG_Set((mg_t *)mot->ctx, out);
}

static mot_status_t mg_op_stop(mot_t *mot)
{
    return MG_Stop((mg_t *)mot->ctx);
}

static mot_status_t mg_op_update(mot_t *mot, uint32_t now)
{
    return MG_Update((mg_t *)mot->ctx, now);
}

static mot_status_t mg_op_rpm(const mot_t *mot, float *rpm)
{
    return MG_GetRpm((const mg_t *)mot->ctx, rpm);
}

static mot_status_t mg_op_rev(const mot_t *mot, float *rev)
{
    return MG_GetRev((const mg_t *)mot->ctx, rev);
}

static mot_status_t mg_op_reset(mot_t *mot)
{
    return MG_Reset((mg_t *)mot->ctx);
}

static const mot_ops_t g_mg_ops =
{
    mg_op_set, mg_op_stop, mg_op_update, mg_op_rpm, mg_op_rev, mg_op_reset
};

mot_status_t MG_Init(mg_t *mg, const mg_cfg_t *cfg)
{
    if ((mg == NULL) || (cfg == NULL))
    {
        return MOT_E_PARAM;
    }
    if (mg->mot.ready != 0U)
    {
        return MOT_OK;
    }
    if ((cfg->pwm == NULL) || (cfg->pwm->Instance == NULL) ||
        (cfg->dir_port == NULL) || (mg_pin_ok(cfg->dir_pin) == 0U) ||
        (cfg->enc == NULL) || (cfg->enc->Instance == NULL) ||
        !(cfg->cpr > 0.0f) || (cfg->cpr > 1.0e9f) ||
        (__HAL_TIM_GET_AUTORELOAD(cfg->pwm) == 0U) ||
        (__HAL_TIM_GET_AUTORELOAD(cfg->enc) == 0U))
    {
        return MOT_E_PARAM;
    }

    (void)memset(mg, 0, sizeof(*mg));
    mg->cfg = *cfg;
    mg->mot.ops = &g_mg_ops;
    mg->mot.ctx = (void *)mg;
    mg->fwd_last = 1U;

    (void)__HAL_TIM_SET_COMPARE(cfg->pwm, cfg->ch, 0U);
    mg_dir(mg, 1U);
    if (HAL_TIM_Encoder_Start(cfg->enc, TIM_CHANNEL_ALL) != HAL_OK)
    {
        return MOT_E_HAL;
    }
    if (HAL_TIM_PWM_Start(cfg->pwm, cfg->ch) != HAL_OK)
    {
        (void)HAL_TIM_Encoder_Stop(cfg->enc, TIM_CHANNEL_ALL);
        return MOT_E_HAL;
    }
    mg->mot.ready = 1U;
    return MOT_OK;
}

mot_status_t MG_Set(mg_t *mg, int16_t out)
{
    uint32_t mag, arr;
    uint64_t cmp;
    uint8_t fwd;

    if (mg_ok(mg) == 0U)
    {
        return MOT_E_INIT;
    }
    if ((out < -MG_OUT_MAX) || (out > MG_OUT_MAX))
    {
        return MOT_E_RANGE;
    }

    fwd = (out >= 0) ? 1U : 0U;
    mag = (out >= 0) ? (uint32_t)out : (uint32_t)(-(int32_t)out);
    if (fwd != mg->fwd_last)
    {
        /* 换向前先撤掉占空比。 */
        (void)__HAL_TIM_SET_COMPARE(mg->cfg.pwm, mg->cfg.ch, 0U);
        mg_dir(mg, fwd);
        mg->fwd_last = fwd;
    }

    /* 按实际 ARR 归一化并四舍五入。 */
    arr = __HAL_TIM_GET_AUTORELOAD(mg->cfg.pwm);
    cmp = ((uint64_t)mag * ((uint64_t)arr + 1ULL) + 500ULL) / 1000ULL;
    if (cmp > UINT32_MAX)
    {
        cmp = UINT32_MAX;
    }
    (void)__HAL_TIM_SET_COMPARE(mg->cfg.pwm, mg->cfg.ch, (uint32_t)cmp);
    return MOT_OK;
}

mot_status_t MG_Stop(mg_t *mg)
{
    return MG_Set(mg, 0);
}

mot_status_t MG_Update(mg_t *mg, uint32_t now)
{
    uint32_t raw, dt;
    int32_t delta;

    if (mg_ok(mg) == 0U)
    {
        return MOT_E_INIT;
    }
    raw = __HAL_TIM_GET_COUNTER(mg->cfg.enc);
    if (mg->first == 0U)
    {
        /* 首次只记基准。 */
        mg->raw_last = raw;
        mg->ms_last = now;
        mg->first = 1U;
        return MOT_OK;
    }

    delta = mg_delta(mg, raw);
    mg->raw_last = raw;
    if (mg->cfg.enc_inv != 0U)
    {
        delta = -delta;
    }
    mg->raw_sum += (int64_t)delta;
    mg->rev = (float)mg->raw_sum / mg->cfg.cpr;

    dt = now - mg->ms_last;
    if (dt != 0U)
    {
        /* 圈/毫秒换算为转/分钟。 */
        mg->rpm = ((float)delta * 60000.0f) / (mg->cfg.cpr * (float)dt);
        mg->ms_last = now;
    }
    return MOT_OK;
}

mot_status_t MG_GetRpm(const mg_t *mg, float *rpm)
{
    if (rpm == NULL)
    {
        return MOT_E_PARAM;
    }
    if (mg_ok(mg) == 0U)
    {
        return MOT_E_INIT;
    }
    *rpm = mg->rpm;
    return MOT_OK;
}

mot_status_t MG_GetRev(const mg_t *mg, float *rev)
{
    if (rev == NULL)
    {
        return MOT_E_PARAM;
    }
    if (mg_ok(mg) == 0U)
    {
        return MOT_E_INIT;
    }
    *rev = mg->rev;
    return MOT_OK;
}

mot_status_t MG_Reset(mg_t *mg)
{
    if (mg_ok(mg) == 0U)
    {
        return MOT_E_INIT;
    }
    mg->raw_last = __HAL_TIM_GET_COUNTER(mg->cfg.enc);
    mg->raw_sum = 0;
    mg->rpm = 0.0f;
    mg->rev = 0.0f;
    mg->first = 0U;
    return MOT_OK;
}
