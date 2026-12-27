/**
 * @file    fc_link.c
 * @brief   MAVLink 收发，见 fc_link.h。未在硬件上验证
 */
#include "fc_link.h"

#include <string.h>

#include "fc_port.h"
#include "rc.h"

/* MAVLink 是自动生成的第三方头文件，很大，只在本文件包含。 */
#define MAVLINK_COMM_NUM_BUFFERS 1
#if defined(__CC_ARM)
#pragma push
#pragma diag_suppress 66,2803 /* 库里有 AC5 不认识的 GCC 写法和超大枚举值，只在这里屏蔽 */
#endif
#include "common/mavlink.h"
#if defined(__CC_ARM)
#pragma pop
#endif

/* MAVLink 身份：同一架飞机 sysid 相同，compid 区分设备。 */
#define FC_SYS  1U   /* 飞控 sysid，即 PX4 参数 MAV_SYS_ID 的默认值 */
#define FC_COMP 1U   /* 飞控 compid */
#define MY_SYS  1U
#define MY_COMP 191U /* MAV_COMP_ID_ONBOARD_COMPUTER */

/* 超时，单位 ms。 */
#define FC_T_LINK 1500U
#define FC_T_RC   500U
#define FC_T_LAND 1000U
#define FC_T_BATT 3000U

/* 合理的通道值范围，超出视为无效。 */
#define FC_CH_MIN 800U
#define FC_CH_MAX 2200U

/* 需要飞控定时发来的消息。太久没收到就重新请求，飞控重启后也能自动恢复。 */
typedef struct
{
    uint32_t id;       /* 消息编号 */
    float itv_us;      /* 希望的间隔，微秒 */
    uint32_t stale_ms; /* 多久没收到就重新请求 */
} fc_req_t;

#define FC_REQ_N 3U

static const fc_req_t g_req[FC_REQ_N] =
{
    { MAVLINK_MSG_ID_RC_CHANNELS,        20000.0f,  300U  }, /* 50 Hz */
    { MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 200000.0f, 800U  }, /*  5 Hz */
    { MAVLINK_MSG_ID_SYS_STATUS,         500000.0f, 2000U }  /*  2 Hz，含电池 */
};

static fc_state_t g_fc;
static uint32_t g_req_ms[FC_REQ_N]; /* 上次请求的时刻 */
static uint32_t g_hb_ms;            /* 上次发心跳的时刻 */
static mavlink_message_t g_msg;     /* 正在拼接的消息 */
static mavlink_status_t g_stat;

static void fc_mark(fc_stamp_t *t, uint32_t now)
{
    t->ms = now;
    t->seen = 1U;
}

/* 收到过，并且距现在不到 limit 毫秒。无符号相减，毫秒计数回绕时也正确。 */
static uint8_t fc_fresh(const fc_stamp_t *t, uint32_t now, uint32_t limit)
{
    return ((t->seen != 0U) && ((now - t->ms) < limit)) ? 1U : 0U;
}

static void fc_send(const mavlink_message_t *msg)
{
    uint8_t buf[MAVLINK_MAX_PACKET_LEN];
    uint16_t n = mavlink_msg_to_send_buffer(buf, msg);

    if (Fc_PortSend(buf, n) == 0U)
    {
        ++g_fc.tx_err;
    }
}

/* 把一条消息的内容存进 g_fc。 */
static void fc_handle(const mavlink_message_t *msg, uint32_t now)
{
    uint8_t land;
    uint16_t mv;
    int8_t pct;

    /* 只认飞控本身。接了数传后，地面站的心跳也可能出现在这条线上。 */
    if ((msg->sysid != FC_SYS) || (msg->compid != FC_COMP))
    {
        return;
    }

    switch (msg->msgid)
    {
    case MAVLINK_MSG_ID_HEARTBEAT:
        g_fc.armed = ((mavlink_msg_heartbeat_get_base_mode(msg) & MAV_MODE_FLAG_SAFETY_ARMED) != 0U) ? 1U : 0U;
        fc_mark(&g_fc.hb_t, now);
        break;

    case MAVLINK_MSG_ID_RC_CHANNELS:
        g_fc.ch[0] = mavlink_msg_rc_channels_get_chan1_raw(msg);
        g_fc.ch[1] = mavlink_msg_rc_channels_get_chan2_raw(msg);
        g_fc.ch[2] = mavlink_msg_rc_channels_get_chan3_raw(msg);
        g_fc.ch[3] = mavlink_msg_rc_channels_get_chan4_raw(msg);
        g_fc.ch[4] = mavlink_msg_rc_channels_get_chan5_raw(msg);
        g_fc.ch[5] = mavlink_msg_rc_channels_get_chan6_raw(msg);
        g_fc.ch_n = mavlink_msg_rc_channels_get_chancount(msg);
        fc_mark(&g_fc.rc_t, now);
        if ((Fc_RcOk(&g_fc, now) != 0U) && (g_fc.ch[RC_CH_ESTOP] > RC_ESTOP_ON))
        {
            ++g_fc.estop_n;
        }
        break;

    case MAVLINK_MSG_ID_EXTENDED_SYS_STATE:
        land = mavlink_msg_extended_sys_state_get_landed_state(msg);
        g_fc.land = (land <= (uint8_t)FC_LAND_LANDING) ? land : (uint8_t)FC_LAND_UNKNOWN;
        fc_mark(&g_fc.land_t, now);
        break;

    case MAVLINK_MSG_ID_SYS_STATUS:
        mv = mavlink_msg_sys_status_get_voltage_battery(msg);
        pct = mavlink_msg_sys_status_get_battery_remaining(msg);
        g_fc.batt_mv = (mv == UINT16_MAX) ? 0U : mv; /* 65535 表示飞控也不知道 */
        g_fc.batt_pct = ((pct >= 0) && (pct <= 100)) ? pct : (int8_t)-1;
        fc_mark(&g_fc.batt_t, now);
        break;

    default:
        break;
    }
}

uint8_t Fc_Init(void)
{
    (void)memset(&g_fc, 0, sizeof(g_fc));
    (void)memset(g_req_ms, 0, sizeof(g_req_ms));
    g_hb_ms = 0U;
    g_fc.batt_pct = -1;
    return Fc_PortInit();
}

void Fc_Poll(uint32_t now)
{
    uint8_t b;

    while (Fc_PortRead(&b) != 0U)
    {
        /* 每次吃进 1 个字节，刚好拼完一条校验正确的消息时返回非 0。 */
        if (mavlink_parse_char(MAVLINK_COMM_0, b, &g_msg, &g_stat) != 0U)
        {
            fc_handle(&g_msg, now);
        }
    }
}

void Fc_Update(uint32_t now)
{
    mavlink_message_t msg;
    const fc_stamp_t *got[FC_REQ_N];
    uint32_t i;

    /* 每秒一次心跳，告诉飞控主控在线。 */
    if ((now - g_hb_ms) >= 1000U)
    {
        g_hb_ms = now;
        (void)mavlink_msg_heartbeat_pack(MY_SYS, MY_COMP, &msg, MAV_TYPE_ONBOARD_CONTROLLER,
                                         MAV_AUTOPILOT_INVALID, 0U, 0U, MAV_STATE_ACTIVE);
        fc_send(&msg);
    }

    if (Fc_LinkOk(&g_fc, now) == 0U)
    {
        return;
    }
    got[0] = &g_fc.rc_t; /* 顺序与 g_req[] 一致 */
    got[1] = &g_fc.land_t;
    got[2] = &g_fc.batt_t;
    for (i = 0U; i < FC_REQ_N; ++i)
    {
        /* 还在正常收到，或 1 秒内刚请求过，就跳过。 */
        if ((fc_fresh(got[i], now, g_req[i].stale_ms) != 0U) || ((now - g_req_ms[i]) < 1000U))
        {
            continue;
        }
        g_req_ms[i] = now;
        (void)mavlink_msg_command_long_pack(MY_SYS, MY_COMP, &msg, FC_SYS, FC_COMP,
                                            MAV_CMD_SET_MESSAGE_INTERVAL, 0U,
                                            (float)g_req[i].id, g_req[i].itv_us,
                                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        fc_send(&msg);
    }
}

const fc_state_t *Fc_State(void)
{
    return &g_fc;
}

uint8_t Fc_LinkOk(const fc_state_t *fc, uint32_t now)
{
    return fc_fresh(&fc->hb_t, now, FC_T_LINK);
}

uint8_t Fc_RcOk(const fc_state_t *fc, uint32_t now)
{
    uint32_t i;

    if ((fc_fresh(&fc->rc_t, now, FC_T_RC) == 0U) || (fc->ch_n < FC_CH_N))
    {
        return 0U;
    }
    for (i = 0U; i < FC_CH_N; ++i)
    {
        if ((fc->ch[i] < FC_CH_MIN) || (fc->ch[i] > FC_CH_MAX))
        {
            return 0U;
        }
    }
    return 1U;
}

fc_land_t Fc_Land(const fc_state_t *fc, uint32_t now)
{
    if ((Fc_LinkOk(fc, now) == 0U) || (fc_fresh(&fc->land_t, now, FC_T_LAND) == 0U))
    {
        return FC_LAND_UNKNOWN;
    }
    return (fc_land_t)fc->land;
}

int8_t Fc_Batt(const fc_state_t *fc, uint32_t now)
{
    return (fc_fresh(&fc->batt_t, now, FC_T_BATT) != 0U) ? fc->batt_pct : (int8_t)-1;
}
