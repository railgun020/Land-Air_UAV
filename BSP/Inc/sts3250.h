/**
 * @file    sts3250.h
 * @brief   飞特 STS3250 舵机驱动：寄存器读写、位置控制和运行反馈。
 */
#ifndef BSP_STS3250_H
#define BSP_STS3250_H

#include "sts3250_port.h"

#ifdef __cplusplus
extern "C" {
#endif

#define STS_BUF_MAX  32U /**< 单次寄存器读写最大字节数 */
#define STS_SYNC_MAX 8U  /**< 同步写最大舵机数 */
#define STS_POS_MAX  32766
#define STS_SPD_MAX  32766U
#define STS_ACC_MAX  254U

/** 内存表地址。 */
typedef enum
{
    STS_REG_FW_MAJ  = 0x00, /**< 固件主版本 */
    STS_REG_FW_MIN  = 0x01, /**< 固件次版本 */
    STS_REG_ID      = 0x05, /**< 舵机 ID */
    STS_REG_BAUD    = 0x06, /**< 波特率档位 */
    STS_REG_RESP    = 0x08, /**< 应答级别 */
    STS_REG_ANG_MIN = 0x09, /**< 最小角度 */
    STS_REG_ANG_MAX = 0x0B, /**< 最大角度 */
    STS_REG_TMAX    = 0x10, /**< 最大扭矩 */
    STS_REG_PHASE   = 0x12, /**< 相位配置 */
    STS_REG_MODE    = 0x21, /**< 运行模式 */
    STS_REG_TORQUE  = 0x28, /**< 扭矩开关 */
    STS_REG_ACC     = 0x29, /**< 加速度 */
    STS_REG_POS     = 0x2A, /**< 目标位置 */
    STS_REG_TIME    = 0x2C, /**< 运行时间 */
    STS_REG_SPD     = 0x2E, /**< 目标速度 */
    STS_REG_TLIM    = 0x30, /**< 扭矩限幅 */
    STS_REG_LOCK    = 0x37, /**< 写入锁 */
    STS_REG_POS_FB  = 0x38, /**< 当前位置 */
    STS_REG_SPD_FB  = 0x3A, /**< 当前速度 */
    STS_REG_LOAD_FB = 0x3C, /**< 当前负载 */
    STS_REG_VOLT_FB = 0x3E, /**< 当前电压 */
    STS_REG_TEMP_FB = 0x3F, /**< 当前温度 */
    STS_REG_REGED   = 0x40, /**< 异步写标志 */
    STS_REG_STAT    = 0x41, /**< 舵机状态 */
    STS_REG_MOVE    = 0x42, /**< 运动标志 */
    STS_REG_CURR_FB = 0x45  /**< 当前电流 */
} sts_reg_t;

/** 运行模式。 */
typedef enum
{
    STS_MODE_POS  = 0U, /**< 位置伺服 */
    STS_MODE_VEL  = 1U, /**< 恒速闭环 */
    STS_MODE_PWM  = 2U, /**< PWM 开环 */
    STS_MODE_STEP = 3U  /**< 步进伺服 */
} sts_mode_t;

#define STS_STAT_VOLT (1U << 0) /**< 电压告警 */
#define STS_STAT_MAG  (1U << 1) /**< 磁编码告警 */
#define STS_STAT_TEMP (1U << 2) /**< 温度告警 */
#define STS_STAT_CURR (1U << 3) /**< 电流告警 */
#define STS_STAT_LOAD (1U << 5) /**< 过载告警 */

/** 舵机对象。 */
typedef struct
{
    sts_bus_t *bus; /**< 所属总线 */
    uint8_t id;     /**< 舵机 ID */
    uint8_t inited; /**< 初始化标志 */
    uint8_t last_stat; /**< 最近应答状态 */
} sts_t;

/** 运行反馈，电压单位 mV、温度单位 °C。 */
typedef struct
{
    int16_t pos;  /**< 当前位置，步 */
    int16_t spd;  /**< 当前速度，步/秒 */
    int16_t load; /**< 负载原始值 */
    int16_t curr; /**< 电流原始值 */
    uint16_t volt; /**< 供电电压，mV */
    uint8_t temp; /**< 内部温度，°C */
    uint8_t move; /**< 运动标志 */
    uint8_t stat; /**< 状态位 */
} sts_fb_t;

/** 同步位置目标。 */
typedef struct
{
    uint8_t id;  /**< 舵机 ID */
    int16_t pos; /**< 目标位置，步 */
    uint16_t spd; /**< 目标速度，步/秒 */
    uint8_t acc;  /**< 加速度 */
} sts_tgt_t;

/** 绑定舵机总线和 ID。 */
sts_status_t STS_Init(sts_t *dev, sts_bus_t *bus, uint8_t id);

/** 查询舵机是否在线。 */
sts_status_t STS_Ping(sts_t *dev);

/** 连续读取寄存器数据。 */
sts_status_t STS_Read(sts_t *dev, uint8_t reg, uint8_t *buf, uint8_t n);

/** 连续写入寄存器数据。 */
sts_status_t STS_Write(sts_t *dev, uint8_t reg, const uint8_t *buf, uint8_t n);

/** 打开或关闭扭矩输出。 */
sts_status_t STS_Torque(sts_t *dev, uint8_t on);

/** 设置最大输出扭矩，范围 0～1000。 */
sts_status_t STS_Limit(sts_t *dev, uint16_t lim);

/** 立即写入位置、速度和加速度。 */
sts_status_t STS_Pos(sts_t *dev, int16_t pos, uint16_t spd, uint8_t acc);

/** 广播同步写入多路位置，无应答。 */
sts_status_t STS_SyncPos(sts_bus_t *bus, const sts_tgt_t *tgt, uint8_t n);

/** 一次读取全部运行反馈。 */
sts_status_t STS_ReadFb(sts_t *dev, sts_fb_t *fb);

/** 读取最近一次应答的舵机状态字节。 */
uint8_t STS_LastStat(const sts_t *dev);

#ifdef __cplusplus
}
#endif

#endif /* BSP_STS3250_H */
