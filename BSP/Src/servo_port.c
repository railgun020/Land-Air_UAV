/**
 * @file    servo_port.c
 * @brief   两类关节、两路总线的 STM32 舵机映射与位置校准。
 */
#include "servo_port.h"
#include "sts3250.h"
#include "usart.h"

#include <string.h>

#define SRV_TIMEOUT 5U

/* 逻辑关节位置到舵机步的映射。 */
typedef struct
{
    uint8_t sts_id;   /**< 舵机总线 ID */
    int16_t zero;     /**< 逻辑 0 对应的舵机步 */
    int16_t pos_min;  /**< 逻辑最小位置 */
    int16_t pos_max;  /**< 逻辑最大位置 */
    uint8_t inv;      /**< 1 表示逻辑方向与舵机方向相反 */
} srv_map_t;

/* 对象把通用句柄、STS 设备和标定参数绑定在一起。 */
typedef struct
{
    srv_t srv;
    sts_t dev;
    const srv_map_t *map;
} srv_obj_t;

static sts_bus_t g_bus[SRV_CNT];
static srv_obj_t g_obj[SRV_CNT][SRV_AXES];
static uint8_t g_ready;

/* WING 用 USART2/PD5，PITCH 用 USART3/PB10，均由 CubeMX 配成单线半双工。 */
static UART_HandleTypeDef *const g_uart[SRV_CNT] =
{
    [SRV_WING] = &huart2,
    [SRV_PITCH] = &huart3
};

/*
 * 下面的 ID、零点、方向和限位为待标定值。
 * 每类四个舵机的 ID 必须不同；axis 0～3 在装配前与四个轴的接线一一对应。
 */
static const srv_map_t g_map[SRV_CNT][SRV_AXES] =
{
    [SRV_WING] =
    {
        { .sts_id = 1U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U },
        { .sts_id = 2U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U },
        { .sts_id = 3U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U },
        { .sts_id = 4U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U }
    },
    [SRV_PITCH] =
    {
        { .sts_id = 5U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U },
        { .sts_id = 6U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U },
        { .sts_id = 7U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U },
        { .sts_id = 8U, .zero = 0, .pos_min = 0, .pos_max = 4095, .inv = 0U }
    }
};

/* STS 返回码与通用返回码数值一致。 */
static srv_status_t srv_rc(sts_status_t st)
{
    return (srv_status_t)st;
}

/* 适配扭矩开关。 */
static srv_status_t srv_en(srv_t *srv, uint8_t on)
{
    srv_obj_t *obj = (srv_obj_t *)srv->ctx;

    return srv_rc(STS_Torque(&obj->dev, on));
}

/* 转换逻辑位置、检查限位后下发。 */
static srv_status_t srv_move(srv_t *srv, int16_t pos, uint16_t spd, uint8_t acc)
{
    srv_obj_t *obj = (srv_obj_t *)srv->ctx;
    const srv_map_t *map = obj->map;
    int32_t raw;

    if ((pos < map->pos_min) || (pos > map->pos_max))
    {
        return SRV_E_PARAM;
    }
    raw = (int32_t)map->zero + ((map->inv != 0U) ? -(int32_t)pos : (int32_t)pos);
    if ((raw < -STS_POS_MAX) || (raw > STS_POS_MAX))
    {
        return SRV_E_PARAM;
    }
    return srv_rc(STS_Pos(&obj->dev, (int16_t)raw, spd, acc));
}

/* 读取 STS3250 反馈并转换为通用反馈。 */
static srv_status_t srv_fb(srv_t *srv, srv_fb_t *fb)
{
    srv_obj_t *obj = (srv_obj_t *)srv->ctx;
    const srv_map_t *map = obj->map;
    sts_fb_t raw;
    sts_status_t st = STS_ReadFb(&obj->dev, &raw);
    int32_t pos;

    if ((st == STS_OK) || (st == STS_E_STAT))
    {
        /* 位置、速度换回逻辑关节方向，和 Srv_Move() 使用同一坐标系。 */
        pos = (int32_t)raw.pos - (int32_t)map->zero;
        if (map->inv != 0U)
        {
            pos = -pos;
        }
        if (pos > INT16_MAX)
        {
            pos = INT16_MAX;
        }
        else if (pos < INT16_MIN)
        {
            pos = INT16_MIN;
        }
        fb->pos = (int16_t)pos;
        fb->spd = (map->inv != 0U) ? (int16_t)(-raw.spd) : raw.spd;
        fb->load = raw.load;
        fb->curr = raw.curr;
        fb->volt = raw.volt;
        fb->temp = raw.temp;
        fb->move = raw.move;
        fb->stat = raw.stat;
    }
    return srv_rc(st);
}

static const srv_ops_t g_ops = { srv_en, srv_move, srv_fb };

srv_status_t Srv_Init(void)
{
    sts_bus_cfg_t cfg;
    sts_status_t st;
    uint32_t kind, axis;

    if (g_ready != 0U)
    {
        return SRV_OK;
    }
    for (kind = 0U; kind < (uint32_t)SRV_CNT; ++kind)
    {
        (void)memset(&cfg, 0, sizeof(cfg));
        cfg.uart = g_uart[kind];
        cfg.timeout = SRV_TIMEOUT;
        st = STS_BusInit(&g_bus[kind], &cfg);
        if (st != STS_OK)
        {
            return srv_rc(st);
        }
    }
    for (kind = 0U; kind < (uint32_t)SRV_CNT; ++kind)
    {
        for (axis = 0U; axis < SRV_AXES; ++axis)
        {
            st = STS_Init(&g_obj[kind][axis].dev, &g_bus[kind], g_map[kind][axis].sts_id);
            if (st != STS_OK)
            {
                return srv_rc(st);
            }
        }
    }
    for (kind = 0U; kind < (uint32_t)SRV_CNT; ++kind)
    {
        for (axis = 0U; axis < SRV_AXES; ++axis)
        {
            srv_obj_t *obj = &g_obj[kind][axis];

            (void)memset(&obj->srv, 0, sizeof(obj->srv));
            obj->srv.ops = &g_ops;
            obj->srv.ctx = obj;
            obj->srv.ready = 1U;
            obj->map = &g_map[kind][axis];
        }
    }
    g_ready = 1U;
    return SRV_OK;
}

srv_t *Srv_Get(srv_kind_t kind, uint8_t axis)
{
    if (((uint32_t)kind >= (uint32_t)SRV_CNT) || (axis >= SRV_AXES))
    {
        return NULL;
    }
    return &g_obj[kind][axis].srv;
}
