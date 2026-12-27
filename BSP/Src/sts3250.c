/**
 * @file    sts3250.c
 * @brief   STS3250 寄存器读写、位置控制、同步写和反馈解析。
 */
#include "sts3250.h"

#include <string.h>

#define STS_REP_MAX  (STS_BUF_MAX + 6U)
#define STS_FB_N     15U /* 0x38～0x45 */

/* 判断对象是否已初始化。 */
static uint8_t sts_ok(const sts_t *dev)
{
    return ((dev != NULL) && (dev->inited != 0U) &&
            (dev->bus != NULL) && (dev->bus->inited != 0U)) ? 1U : 0U;
}

/* 解析符号-幅值格式。 */
static int16_t sts_smag(uint16_t raw, uint8_t bit)
{
    uint16_t mask = (uint16_t)(1U << bit);

    return ((raw & mask) != 0U) ? -(int16_t)(raw & (uint16_t)(~mask)) : (int16_t)raw;
}

/* 编码目标位置为符号-幅值格式。 */
static uint16_t sts_enc(int16_t pos)
{
    return (pos < 0) ? (uint16_t)((uint16_t)(-pos) | 0x8000U) : (uint16_t)pos;
}

/* 读取小端 16 位数。 */
static uint16_t sts_le16(const uint8_t *buf)
{
    return (uint16_t)((uint16_t)buf[0] | ((uint16_t)buf[1] << 8));
}

/* 发送单播请求并接收完整应答。 */
static sts_status_t sts_req(sts_t *dev, uint8_t cmd, const uint8_t *arg, uint8_t n,
                            uint8_t *buf, uint16_t cap, sts_reply_t *rep)
{
    uint8_t tx[STS_FRAME_MAX];
    uint8_t head[4];
    uint16_t tx_n, total;
    uint8_t len;
    sts_status_t st;

    tx_n = STS_Pack(tx, (uint16_t)sizeof(tx), dev->id, cmd, arg, n);
    if (tx_n == 0U)
    {
        return STS_E_PARAM;
    }
    st = STS_BusSend(dev->bus, tx, tx_n);
    if (st != STS_OK)
    {
        return st;
    }
    st = STS_BusRecv(dev->bus, head, (uint16_t)sizeof(head));
    if (st != STS_OK)
    {
        return st;
    }
    if ((head[0] != STS_HDR) || (head[1] != STS_HDR))
    {
        return STS_E_FRAME;
    }
    if (head[2] != dev->id)
    {
        return STS_E_ID;
    }
    len = head[3];
    if (len < 2U)
    {
        return STS_E_LEN;
    }
    total = (uint16_t)len + 4U;
    if (total > cap)
    {
        return STS_E_OVF;
    }
    (void)memcpy(buf, head, sizeof(head));
    st = STS_BusRecv(dev->bus, &buf[4], len);
    if (st != STS_OK)
    {
        return st;
    }
    st = STS_Parse(buf, total, dev->id, rep);
    if (st == STS_OK)
    {
        dev->last_stat = rep->stat;
    }
    return st;
}

sts_status_t STS_Init(sts_t *dev, sts_bus_t *bus, uint8_t id)
{
    if ((dev == NULL) || (bus == NULL) || (bus->inited == 0U) || (id > 253U))
    {
        return STS_E_PARAM;
    }
    (void)memset(dev, 0, sizeof(*dev));
    dev->bus = bus;
    dev->id = id;
    dev->inited = 1U;
    return STS_OK;
}

sts_status_t STS_Ping(sts_t *dev)
{
    uint8_t buf[STS_REP_MAX];
    sts_reply_t rep;
    sts_status_t st;

    if (sts_ok(dev) == 0U)
    {
        return STS_E_INIT;
    }
    st = sts_req(dev, STS_CMD_PING, NULL, 0U, buf, (uint16_t)sizeof(buf), &rep);
    if (st != STS_OK)
    {
        return st;
    }
    if (rep.n != 0U)
    {
        return STS_E_LEN;
    }
    return (rep.stat != 0U) ? STS_E_STAT : STS_OK;
}

sts_status_t STS_Read(sts_t *dev, uint8_t reg, uint8_t *buf, uint8_t n)
{
    uint8_t arg[2];
    uint8_t rep_buf[STS_REP_MAX];
    sts_reply_t rep;
    sts_status_t st;

    if ((dev == NULL) || (sts_ok(dev) == 0U))
    {
        return (dev == NULL) ? STS_E_PARAM : STS_E_INIT;
    }
    if ((buf == NULL) || (n == 0U) || (n > STS_BUF_MAX) || (((uint16_t)reg + n) > 256U))
    {
        return STS_E_PARAM;
    }
    arg[0] = reg;
    arg[1] = n;
    st = sts_req(dev, STS_CMD_READ, arg, 2U, rep_buf, (uint16_t)sizeof(rep_buf), &rep);
    if (st != STS_OK)
    {
        return st;
    }
    if (rep.n != n)
    {
        return STS_E_LEN;
    }
    (void)memcpy(buf, rep.data, n);
    return (rep.stat != 0U) ? STS_E_STAT : STS_OK;
}

sts_status_t STS_Write(sts_t *dev, uint8_t reg, const uint8_t *buf, uint8_t n)
{
    uint8_t arg[1U + STS_BUF_MAX];
    uint8_t rep_buf[STS_REP_MAX];
    sts_reply_t rep;
    sts_status_t st;

    if ((dev == NULL) || (sts_ok(dev) == 0U))
    {
        return (dev == NULL) ? STS_E_PARAM : STS_E_INIT;
    }
    if ((buf == NULL) || (n == 0U) || (n > STS_BUF_MAX) || (((uint16_t)reg + n) > 256U))
    {
        return STS_E_PARAM;
    }
    arg[0] = reg;
    (void)memcpy(&arg[1], buf, n);
    st = sts_req(dev, STS_CMD_WRITE, arg, (uint8_t)(n + 1U),
                 rep_buf, (uint16_t)sizeof(rep_buf), &rep);
    if (st != STS_OK)
    {
        return st;
    }
    if (rep.n != 0U)
    {
        return STS_E_LEN;
    }
    return (rep.stat != 0U) ? STS_E_STAT : STS_OK;
}

sts_status_t STS_Torque(sts_t *dev, uint8_t on)
{
    uint8_t val = (on != 0U) ? 1U : 0U;

    if (dev == NULL)
    {
        return STS_E_PARAM;
    }
    if (sts_ok(dev) == 0U)
    {
        return STS_E_INIT;
    }
    return STS_Write(dev, STS_REG_TORQUE, &val, 1U);
}

sts_status_t STS_Limit(sts_t *dev, uint16_t lim)
{
    uint8_t val[2];

    if (dev == NULL)
    {
        return STS_E_PARAM;
    }
    if (sts_ok(dev) == 0U)
    {
        return STS_E_INIT;
    }
    if (lim > 1000U)
    {
        return STS_E_PARAM;
    }
    val[0] = (uint8_t)(lim & 0xFFU);
    val[1] = (uint8_t)(lim >> 8);
    return STS_Write(dev, STS_REG_TLIM, val, 2U);
}

sts_status_t STS_Pos(sts_t *dev, int16_t pos, uint16_t spd, uint8_t acc)
{
    uint8_t data[7];
    uint16_t raw;

    if (dev == NULL)
    {
        return STS_E_PARAM;
    }
    if (sts_ok(dev) == 0U)
    {
        return STS_E_INIT;
    }
    if ((pos < -STS_POS_MAX) || (pos > STS_POS_MAX) ||
        (spd > STS_SPD_MAX) || (acc > STS_ACC_MAX))
    {
        return STS_E_PARAM;
    }

    raw = sts_enc(pos);
    data[0] = acc;
    data[1] = (uint8_t)(raw & 0xFFU);
    data[2] = (uint8_t)(raw >> 8);
    data[3] = 0U;
    data[4] = 0U;
    data[5] = (uint8_t)(spd & 0xFFU);
    data[6] = (uint8_t)(spd >> 8);
    return STS_Write(dev, STS_REG_ACC, data, (uint8_t)sizeof(data));
}

sts_status_t STS_SyncPos(sts_bus_t *bus, const sts_tgt_t *tgt, uint8_t n)
{
    uint8_t arg[2U + (STS_SYNC_MAX * 8U)];
    uint8_t frame[STS_FRAME_MAX];
    uint16_t used = 2U, frame_n;
    uint8_t i, j;

    if ((bus == NULL) || (bus->inited == 0U) || (tgt == NULL) ||
        (n == 0U) || (n > STS_SYNC_MAX))
    {
        return STS_E_PARAM;
    }

    arg[0] = STS_REG_ACC;
    arg[1] = 7U;
    for (i = 0U; i < n; ++i)
    {
        uint16_t raw;

        if ((tgt[i].id > 253U) || (tgt[i].pos < -STS_POS_MAX) ||
            (tgt[i].pos > STS_POS_MAX) || (tgt[i].spd > STS_SPD_MAX) ||
            (tgt[i].acc > STS_ACC_MAX))
        {
            return STS_E_PARAM;
        }
        for (j = 0U; j < i; ++j)
        {
            if (tgt[j].id == tgt[i].id)
            {
                return STS_E_PARAM;
            }
        }
        raw = sts_enc(tgt[i].pos);
        arg[used++] = tgt[i].id;
        arg[used++] = tgt[i].acc;
        arg[used++] = (uint8_t)(raw & 0xFFU);
        arg[used++] = (uint8_t)(raw >> 8);
        arg[used++] = 0U;
        arg[used++] = 0U;
        arg[used++] = (uint8_t)(tgt[i].spd & 0xFFU);
        arg[used++] = (uint8_t)(tgt[i].spd >> 8);
    }

    frame_n = STS_Pack(frame, (uint16_t)sizeof(frame), STS_BCID,
                       STS_CMD_SWRITE, arg, (uint8_t)used);
    return (frame_n == 0U) ? STS_E_PARAM : STS_BusSend(bus, frame, frame_n);
}

sts_status_t STS_ReadFb(sts_t *dev, sts_fb_t *fb)
{
    uint8_t raw[STS_FB_N];
    sts_status_t st;

    if ((dev == NULL) || (fb == NULL))
    {
        return STS_E_PARAM;
    }
    if (sts_ok(dev) == 0U)
    {
        return STS_E_INIT;
    }
    st = STS_Read(dev, STS_REG_POS_FB, raw, (uint8_t)sizeof(raw));
    if ((st != STS_OK) && (st != STS_E_STAT))
    {
        return st;
    }

    fb->pos = sts_smag(sts_le16(&raw[0]), 15U);
    fb->spd = sts_smag(sts_le16(&raw[2]), 15U);
    fb->load = sts_smag(sts_le16(&raw[4]), 10U);
    fb->curr = sts_smag(sts_le16(&raw[13]), 15U);
    fb->volt = (uint16_t)((uint16_t)raw[6] * 100U);
    fb->temp = raw[7];
    fb->stat = raw[9];
    fb->move = raw[10];
    return st;
}

uint8_t STS_LastStat(const sts_t *dev)
{
    return (dev != NULL) ? dev->last_stat : 0U;
}
