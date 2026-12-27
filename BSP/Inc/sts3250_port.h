/**
 * @file    sts3250_port.h
 * @brief   STS3250 串口端口：只收发和统计，不修改 CubeMX 的外设配置。
 */
#ifndef BSP_STS3250_PORT_H
#define BSP_STS3250_PORT_H

#include "main.h"
#include "sts3250_protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

/** 串口端口配置，波特率、HDSEL 等由 CubeMX 决定。 */
typedef struct
{
    UART_HandleTypeDef *uart; /**< CubeMX 已初始化的串口 */
    GPIO_TypeDef *dir_port;   /**< 外部收发器方向脚，NULL 表示不用 */
    uint16_t dir_pin;         /**< 方向引脚，dir_port 为 NULL 时填 0 */
    uint8_t dir_act;          /**< 发送时方向脚电平 */
    uint32_t timeout;         /**< 单次收发超时，1～1000 ms */
} sts_bus_cfg_t;

/** 串口端口状态，计数可在调试器中观察。 */
typedef struct
{
    UART_HandleTypeDef *uart;
    GPIO_TypeDef *dir_port;
    uint16_t dir_pin;
    uint32_t timeout;
    uint32_t tx_n;
    uint32_t rx_n;
    uint32_t tx_err;
    uint32_t rx_err;
    HAL_StatusTypeDef hal_last;
    uint8_t dir_act;
    uint8_t half;
    uint8_t inited;
} sts_bus_t;

/** 绑定 CubeMX 已配置的串口。 */
sts_status_t STS_BusInit(sts_bus_t *bus, const sts_bus_cfg_t *cfg);

/** 发送原始字节并切回接收。 */
sts_status_t STS_BusSend(sts_bus_t *bus, const uint8_t *buf, uint16_t n);

/** 接收指定长度的原始字节。 */
sts_status_t STS_BusRecv(sts_bus_t *bus, uint8_t *buf, uint16_t n);

#ifdef __cplusplus
}
#endif

#endif /* BSP_STS3250_PORT_H */
