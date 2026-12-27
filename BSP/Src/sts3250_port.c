/**
 * @file    sts3250_port.c
 * @brief   STS3250 HAL 串口收发，仅做运行时方向切换和错误统计。（通信端口层）
 */
#include "sts3250_port.h"

#include <string.h>

/* 判断是否为单一引脚。 */
static uint8_t sts_pin_ok(uint16_t pin)
{
    return ((pin != 0U) && ((pin & (uint16_t)(pin - 1U)) == 0U)) ? 1U : 0U;
}

/* 转换 HAL 返回码。 */
static sts_status_t sts_hal(HAL_StatusTypeDef st)
{
    if (st == HAL_OK)
    {
        return STS_OK;
    }
    if (st == HAL_TIMEOUT)
    {
        return STS_E_TIMEOUT;
    }
    return (st == HAL_BUSY) ? STS_E_BUSY : STS_E_UART;
}

/* 切换外部收发器方向。 */
static void sts_dir(sts_bus_t *bus, uint8_t tx)
{
    GPIO_PinState on, off;

    if (bus->dir_port == NULL)
    {
        return;
    }
    on = (bus->dir_act != 0U) ? GPIO_PIN_SET : GPIO_PIN_RESET;
    off = (on == GPIO_PIN_SET) ? GPIO_PIN_RESET : GPIO_PIN_SET;
    HAL_GPIO_WritePin(bus->dir_port, bus->dir_pin, (tx != 0U) ? on : off);
}

sts_status_t STS_BusInit(sts_bus_t *bus, const sts_bus_cfg_t *cfg)
{
    UART_HandleTypeDef *uart;

    if ((bus == NULL) || (cfg == NULL) || (cfg->uart == NULL) ||
        (cfg->uart->Instance == NULL) ||
        (cfg->timeout == 0U) || (cfg->timeout > 1000U))
    {
        return STS_E_PARAM;
    }
    if (((cfg->dir_port != NULL) && (sts_pin_ok(cfg->dir_pin) == 0U)) ||
        ((cfg->dir_port == NULL) && (cfg->dir_pin != 0U)))
    {
        return STS_E_PARAM;
    }

    uart = cfg->uart;
    /* 只读取 CubeMX 已写入的 HDSEL 状态，不修改串口寄存器配置。 */
    if (((uart->Instance->CR3 & USART_CR3_HDSEL) != 0U) && (cfg->dir_port != NULL))
    {
        return STS_E_PARAM;
    }

    (void)memset(bus, 0, sizeof(*bus));
    bus->uart = uart;
    bus->dir_port = cfg->dir_port;
    bus->dir_pin = cfg->dir_pin;
    bus->timeout = cfg->timeout;
    bus->dir_act = (cfg->dir_act != 0U) ? 1U : 0U;
    bus->half = ((uart->Instance->CR3 & USART_CR3_HDSEL) != 0U) ? 1U : 0U;
    bus->hal_last = HAL_OK;
    bus->inited = 1U;
    sts_dir(bus, 0U);
    return STS_OK;
}

sts_status_t STS_BusSend(sts_bus_t *bus, const uint8_t *buf, uint16_t n)
{
    HAL_StatusTypeDef st;

    if ((bus == NULL) || (bus->inited == 0U) || (buf == NULL) || (n == 0U))
    {
        return STS_E_PARAM;
    }

    /* 清除上次超时可能遗留的数据。 */
    __HAL_UART_CLEAR_OREFLAG(bus->uart);
    __HAL_UART_FLUSH_DRREGISTER(bus->uart);
    if (bus->half != 0U)
    {
        st = HAL_HalfDuplex_EnableTransmitter(bus->uart);
        if (st != HAL_OK)
        {
            bus->hal_last = st;
            ++bus->tx_err;
            return sts_hal(st);
        }
    }
    else
    {
        sts_dir(bus, 1U);
    }

    st = HAL_UART_Transmit(bus->uart, (uint8_t *)buf, n, bus->timeout);
    if (bus->half != 0U)
    {
        HAL_StatusTypeDef rx_st = HAL_HalfDuplex_EnableReceiver(bus->uart);
        st = (st == HAL_OK) ? rx_st : st;
    }
    else
    {
        sts_dir(bus, 0U);
    }

    bus->hal_last = st;
    if (st == HAL_OK)
    {
        bus->tx_n += n;
    }
    else
    {
        ++bus->tx_err;
    }
    return sts_hal(st);
}

sts_status_t STS_BusRecv(sts_bus_t *bus, uint8_t *buf, uint16_t n)
{
    HAL_StatusTypeDef st;

    if ((bus == NULL) || (bus->inited == 0U) || (buf == NULL) || (n == 0U))
    {
        return STS_E_PARAM;
    }
    st = HAL_UART_Receive(bus->uart, buf, n, bus->timeout);
    bus->hal_last = st;
    if (st == HAL_OK)
    {
        bus->rx_n += n;
    }
    else
    {
        ++bus->rx_err;
    }
    return sts_hal(st);
}

//保存 CubeMX 已配置好的 UART_HandleTypeDef；
//单线半双工发送前后的方向切换；
//调用 HAL_UART_Transmit() / HAL_UART_Receive()；
//设置超时、统计收发字节数和错误数。
