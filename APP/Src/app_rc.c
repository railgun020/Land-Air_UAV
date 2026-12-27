/**
 * @file    app_rc.c
 * @brief   遥控通信任务，见 app_rc.h。未在硬件上验证
 */
#include "app_rc.h"

#include "cmsis_os2.h"
#include "FreeRTOS.h"
#include "main.h"
#include "task.h"

#define RC_TASK_MS 2U /* 任务周期 */

/* 其他任务读的那一份。读写都在临界区里整体拷贝，不会读到写了一半的数据。
 * batt_pct 不能是 0，否则通信任务第一次运行前会被当成"没电"。 */
static fc_state_t g_pub = { .batt_pct = -1 };

/* 优先级低于控制任务：发送是阻塞的，一次最多约 15 ms，不能拖慢控制。 */
static const osThreadAttr_t g_attr =
{
    .name = "rcTask",
    .stack_size = 3072U, /* 字节。MAVLink 单条消息的缓冲就有约 300 字节 */
    .priority = osPriorityBelowNormal
};

static void rc_task(void *arg)
{
    uint32_t now;

    (void)arg;
    for (;;)
    {
        now = HAL_GetTick();
        Fc_Poll(now);
        taskENTER_CRITICAL();
        g_pub = *Fc_State();
        taskEXIT_CRITICAL();
        Fc_Update(now);
        (void)osDelay(RC_TASK_MS);
    }
}

void App_RcInit(void)
{
    if (Fc_Init() == 0U)
    {
        Error_Handler();
    }
    if (osThreadNew(rc_task, NULL, &g_attr) == NULL)
    {
        Error_Handler(); /* 堆不够，增大 configTOTAL_HEAP_SIZE */
    }
}

void App_FcGet(fc_state_t *fc)
{
    taskENTER_CRITICAL();
    *fc = g_pub;
    taskEXIT_CRITICAL();
}

void App_RcGet(rc_cmd_t *cmd)
{
    fc_state_t fc;

    App_FcGet(&fc); /* 先取数据再取时间，顺序不能反，否则时间差会变成负数 */
    Rc_Decode(&fc, HAL_GetTick(), cmd);
}
