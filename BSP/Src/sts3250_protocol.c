/**
 * @file    sts3250_protocol.c
 * @brief   飞特协议纯字节编解码。
 */
#include "sts3250_protocol.h"

uint8_t STS_Sum(const uint8_t *buf, uint16_t len)
{
    uint8_t sum = 0U;
    uint16_t i;

    if (buf == NULL)
    {
        return 0U;
    }
    for (i = 0U; i < len; ++i)
    {
        sum = (uint8_t)(sum + buf[i]);
    }
    return (uint8_t)(~sum);
}

uint16_t STS_Pack(uint8_t *buf, uint16_t cap, uint8_t id, uint8_t cmd,
                  const uint8_t *arg, uint8_t n)
{
    uint16_t total, i;

    if ((buf == NULL) || ((arg == NULL) && (n != 0U)) || (n > 253U))
    {
        return 0U;
    }
    total = (uint16_t)n + 6U;
    if (total > cap)
    {
        return 0U;
    }

    buf[0] = STS_HDR;
    buf[1] = STS_HDR;
    buf[2] = id;
    buf[3] = (uint8_t)(n + 2U);
    buf[4] = cmd;
    for (i = 0U; i < n; ++i)
    {
        buf[5U + i] = arg[i];
    }
    buf[total - 1U] = STS_Sum(&buf[2], (uint16_t)(total - 3U));
    return total;
}

sts_status_t STS_Parse(const uint8_t *buf, uint16_t len, uint8_t id, sts_reply_t *rep)
{
    uint16_t total;
    uint8_t n;

    if ((buf == NULL) || (rep == NULL))
    {
        return STS_E_PARAM;
    }
    if (len < 6U)
    {
        return STS_E_LEN;
    }
    if ((buf[0] != STS_HDR) || (buf[1] != STS_HDR))
    {
        return STS_E_FRAME;
    }
    if (buf[2] != id)
    {
        return STS_E_ID;
    }
    n = buf[3];
    if (n < 2U)
    {
        return STS_E_LEN;
    }
    total = (uint16_t)n + 4U;
    if ((total != len) || (STS_Sum(&buf[2], (uint16_t)(len - 3U)) != buf[len - 1U]))
    {
        return (total != len) ? STS_E_LEN : STS_E_SUM;
    }

    rep->id = buf[2];
    rep->len = n;
    rep->stat = buf[4];
    rep->n = (uint8_t)(n - 2U);
    rep->data = &buf[5];
    return STS_OK;
}
