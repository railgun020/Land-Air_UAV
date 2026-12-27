/**
 * @file    fc_port.h
 * @brief   飞控串口端口：中断接收 + 环形缓冲，阻塞发送。未在硬件上验证
 *
 * 占用 UART4（PC10=TX，PC11=RX，115200 8N1），接 Pixhawk 的 TELEM2。
 * 引脚和波特率由 CubeMX 决定；换串口只改 fc_port.c 开头的几个宏。
 */
#ifndef BSP_FC_PORT_H
#define BSP_FC_PORT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** 打开串口中断并开始接收，返回 1 成功。MX_UART4_Init() 之后调用一次。 */
uint8_t Fc_PortInit(void);

/** 取出 1 个字节，返回 1 成功，0 表示没有数据。只能由一个任务调用。 */
uint8_t Fc_PortRead(uint8_t *b);

/** 发送 n 个字节，发完才返回。返回 1 成功。 */
uint8_t Fc_PortSend(const uint8_t *buf, uint16_t n);

/** 缓冲区满而丢掉的字节数，调试用。 */
uint32_t Fc_PortOvf(void);

/** 串口出错次数，调试用。 */
uint32_t Fc_PortErr(void);

#ifdef __cplusplus
}
#endif

#endif /* BSP_FC_PORT_H */
