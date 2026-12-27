/**
 * @file    fc_port.c
 * @brief   飞控串口收发，见 fc_port.h。未在硬件上验证
 *
 * 接收流程：来 1 个字节 -> 触发中断 -> HAL_UART_RxCpltCallback() 放进环形缓冲
 *           -> 通信任务用 Fc_PortRead() 取走。
 */
#include "fc_port.h"

#include "main.h"
#include "usart.h"

/* 换串口时改这一段：句柄、中断号、中断函数名、RX 引脚。 */
#define FC_UART            huart4
#define FC_UART_IRQn       UART4_IRQn
#define FC_UART_IRQHandler UART4_IRQHandler
#define FC_RX_PORT         GPIOC
#define FC_RX_PUPD_MSK     GPIO_PUPDR_PUPD11
#define FC_RX_PUPD_UP      GPIO_PUPDR_PUPD11_0

#define FC_IRQ_PRIO   5U   /* 抢占优先级 */
#define FC_TX_TIMEOUT 30U  /* ms，最长的一包约 45 字节，115200 下约 4 ms */
#define FC_RX_SIZE    512U /* 必须是 2 的幂；115200 下约能存 44 ms 的数据 */

/* 环形缓冲：中断只改 g_head，任务只改 g_tail，因此不需要关中断。
 * volatile 保证先写数据、后更新下标的顺序不被编译器打乱。 */
static volatile uint8_t g_buf[FC_RX_SIZE];
static volatile uint32_t g_head; /* 下一个写入位置 */
static volatile uint32_t g_tail; /* 下一个读取位置 */
static volatile uint32_t g_ovf;
static volatile uint32_t g_err;
static uint8_t g_byte;           /* HAL 把收到的字节放在这里 */

uint8_t Fc_PortInit(void)
{
    if (FC_UART.Instance == NULL)
    {
        return 0U;
    }
    /* RX 上拉：飞控没插时引脚悬空，会不停产生假数据和错误中断。 */
    MODIFY_REG(FC_RX_PORT->PUPDR, FC_RX_PUPD_MSK, FC_RX_PUPD_UP);

    HAL_NVIC_SetPriority(FC_UART_IRQn, FC_IRQ_PRIO, 0U);
    HAL_NVIC_EnableIRQ(FC_UART_IRQn);
    return (HAL_UART_Receive_IT(&FC_UART, &g_byte, 1U) == HAL_OK) ? 1U : 0U;
}

uint8_t Fc_PortRead(uint8_t *b)
{
    uint32_t tail = g_tail;

    if (tail == g_head)
    {
        return 0U;
    }
    *b = g_buf[tail];
    g_tail = (tail + 1U) & (FC_RX_SIZE - 1U);
    return 1U;
}

uint8_t Fc_PortSend(const uint8_t *buf, uint16_t n)
{
    return (HAL_UART_Transmit(&FC_UART, (uint8_t *)buf, n, FC_TX_TIMEOUT) == HAL_OK) ? 1U : 0U;
}

uint32_t Fc_PortOvf(void)
{
    return g_ovf;
}

uint32_t Fc_PortErr(void)
{
    return g_err;
}

/* CubeMX 没有打开 UART4 中断，所以中断函数写在这里，重新生成代码也不会丢。
 * 以后若在 CubeMX 里打开了 UART4 中断，会提示重复定义，删掉这个函数即可。 */
void FC_UART_IRQHandler(void)
{
    HAL_UART_IRQHandler(&FC_UART);
}

/* 下面两个 HAL 回调全工程只能各有一份。别的串口也要用中断时，在这里按 huart 分开处理。 */
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    uint32_t next;

    if (huart != &FC_UART)
    {
        return;
    }
    next = (g_head + 1U) & (FC_RX_SIZE - 1U);
    if (next == g_tail)
    {
        ++g_ovf; /* 满了，丢掉这个字节 */
    }
    else
    {
        g_buf[g_head] = g_byte;
        g_head = next;
    }
    (void)HAL_UART_Receive_IT(&FC_UART, &g_byte, 1U); /* HAL 每次只收 1 个，要重新启动 */
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    if (huart != &FC_UART)
    {
        return;
    }
    ++g_err;
    /* 溢出错误后 HAL 会停止接收，必须重启；其他错误下接收仍在进行，这次调用没有副作用。 */
    (void)HAL_UART_Receive_IT(&FC_UART, &g_byte, 1U);
}
