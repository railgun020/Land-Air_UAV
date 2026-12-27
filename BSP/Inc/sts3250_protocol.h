/**
 * @file    sts3250_protocol.h
 * @brief   飞特协议编解码：FF FF | ID | Len | Cmd | Data | Sum，不含 HAL。
 */
#ifndef BSP_STS3250_PROTOCOL_H
#define BSP_STS3250_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#define STS_HDR        0xFFU /**< 帧头字节 */
#define STS_BCID       0xFEU /**< 广播 ID */
#define STS_CMD_PING   0x01U
#define STS_CMD_READ   0x02U
#define STS_CMD_WRITE  0x03U
#define STS_CMD_REG    0x04U
#define STS_CMD_ACT    0x05U
#define STS_CMD_RECOV  0x06U
#define STS_CMD_RESET  0x0AU
#define STS_CMD_SREAD  0x82U
#define STS_CMD_SWRITE 0x83U
#define STS_FRAME_MAX  72U   /**< 内部收发缓冲上限 */

/** 各层共用返回码。 */
typedef enum
{
    STS_OK = 0,         /**< 成功 */
    STS_E_PARAM = -1,   /**< 参数非法 */
    STS_E_INIT = -2,    /**< 未初始化 */
    STS_E_BUSY = -3,    /**< HAL 忙 */
    STS_E_TIMEOUT = -4, /**< 收发超时 */
    STS_E_UART = -5,    /**< UART 错误 */
    STS_E_FRAME = -6,   /**< 帧头错误 */
    STS_E_ID = -7,      /**< 应答 ID 错误 */
    STS_E_LEN = -8,     /**< 长度错误 */
    STS_E_SUM = -9,     /**< 校验错误 */
    STS_E_STAT = -10,   /**< 舵机状态非零 */
    STS_E_OVF = -11     /**< 应答超出缓冲 */
} sts_status_t;

/** 应答字段视图，data 指向原帧内部。 */
typedef struct
{
    uint8_t id;       /**< 舵机 ID */
    uint8_t len;      /**< 长度字段 */
    uint8_t stat;     /**< 状态字节 */
    uint8_t n;        /**< 数据字节数 */
    const uint8_t *data; /**< 数据首地址 */
} sts_reply_t;

/** 计算飞特协议校验和。 */
uint8_t STS_Sum(const uint8_t *buf, uint16_t len);

/** 组装一条请求帧，返回总长度，0 表示失败。 */
uint16_t STS_Pack(uint8_t *buf, uint16_t cap, uint8_t id, uint8_t cmd,
                  const uint8_t *arg, uint8_t n);

/** 校验并解析一条完整应答帧。 */
sts_status_t STS_Parse(const uint8_t *buf, uint16_t len, uint8_t id, sts_reply_t *rep);

#endif /* BSP_STS3250_PROTOCOL_H */
