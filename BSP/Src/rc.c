/**
 * @file    rc.c
 * @brief   遥控指令换算，见 rc.h。未在硬件上验证
 */
#include "rc.h"

#include <string.h>

#define RC_DEAD    50    /* 死区：离中位 5% 以内当作没推 */
#define RC_MODE_LO 1300U /* 低于它 = 轮行 */
#define RC_MODE_HI 1700U /* 高于它 = 飞行 */

/* 1000～2000 换算成 -1000～+1000。例：1500 得 0，2000 得 1000，1800 得 579。 */
static int16_t rc_stick(uint16_t raw)
{
    int32_t v = ((int32_t)raw - 1500) * 2;
    int32_t mag;

    if (v > 1000)
    {
        v = 1000;
    }
    if (v < -1000)
    {
        v = -1000;
    }
    mag = (v < 0) ? -v : v;
    if (mag < RC_DEAD)
    {
        return 0;
    }
    /* 出死区时从 0 平滑开始，推到底仍是 1000。加一半再除是四舍五入。 */
    mag = ((mag - RC_DEAD) * 1000 + (1000 - RC_DEAD) / 2) / (1000 - RC_DEAD);
    return (int16_t)((v < 0) ? -mag : mag);
}

void Rc_Decode(const fc_state_t *fc, uint32_t now, rc_cmd_t *cmd)
{
    uint16_t sw;

    (void)memset(cmd, 0, sizeof(*cmd)); /* 默认：失联，全部为 0 */
    cmd->mode = RC_MODE_HOLD;
    cmd->estop_n = fc->estop_n;
    if ((Fc_LinkOk(fc, now) == 0U) || (Fc_RcOk(fc, now) == 0U))
    {
        return;
    }

    cmd->ok = 1U;
    cmd->fwd = rc_stick(fc->ch[RC_CH_FWD]);
    cmd->turn = rc_stick(fc->ch[RC_CH_TURN]);
    cmd->estop = (fc->ch[RC_CH_ESTOP] > RC_ESTOP_ON) ? 1U : 0U;
    sw = fc->ch[RC_CH_MODE];
    if (sw < RC_MODE_LO)
    {
        cmd->mode = RC_MODE_DRIVE;
    }
    else if (sw > RC_MODE_HI)
    {
        cmd->mode = RC_MODE_FLY;
    }
}
