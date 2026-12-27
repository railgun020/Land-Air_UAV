/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.h
  * @brief          : Header for main.c file.
  *                   This file contains the common defines of the application.
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */

/* Define to prevent recursive inclusion -------------------------------------*/
#ifndef __MAIN_H
#define __MAIN_H

#ifdef __cplusplus
extern "C" {
#endif

/* Includes ------------------------------------------------------------------*/
#include "stm32h7xx_hal.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Exported types ------------------------------------------------------------*/
/* USER CODE BEGIN ET */

/* USER CODE END ET */

/* Exported constants --------------------------------------------------------*/
/* USER CODE BEGIN EC */

/* USER CODE END EC */

/* Exported macro ------------------------------------------------------------*/
/* USER CODE BEGIN EM */

/* USER CODE END EM */

/* Exported functions prototypes ---------------------------------------------*/
void Error_Handler(void);

/* USER CODE BEGIN EFP */

/* USER CODE END EFP */

/* Private defines -----------------------------------------------------------*/
#define IN4B_Pin GPIO_PIN_3
#define IN4B_GPIO_Port GPIOE
#define IN3B_Pin GPIO_PIN_4
#define IN3B_GPIO_Port GPIOE
#define TIM15_CH1_Pin GPIO_PIN_5
#define TIM15_CH1_GPIO_Port GPIOE
#define TIM15_CH2_Pin GPIO_PIN_6
#define TIM15_CH2_GPIO_Port GPIOE
#define TIM23_CH3_Pin GPIO_PIN_2
#define TIM23_CH3_GPIO_Port GPIOF
#define TIM23_CH4_Pin GPIO_PIN_3
#define TIM23_CH4_GPIO_Port GPIOF
#define IN1B_Pin GPIO_PIN_4
#define IN1B_GPIO_Port GPIOF
#define IN2B_Pin GPIO_PIN_5
#define IN2B_GPIO_Port GPIOF
#define TIM13_CH1_Pin GPIO_PIN_8
#define TIM13_CH1_GPIO_Port GPIOF
#define TIM14_CH1_Pin GPIO_PIN_9
#define TIM14_CH1_GPIO_Port GPIOF
#define TIM2_CH1_Pin GPIO_PIN_0
#define TIM2_CH1_GPIO_Port GPIOA
#define TIM2_CH2_Pin GPIO_PIN_1
#define TIM2_CH2_GPIO_Port GPIOA
#define TIM3_CH3_Pin GPIO_PIN_0
#define TIM3_CH3_GPIO_Port GPIOB
#define TIM3_CH3B1_Pin GPIO_PIN_1
#define TIM3_CH3B1_GPIO_Port GPIOB
#define TIM24_CH1_Pin GPIO_PIN_11
#define TIM24_CH1_GPIO_Port GPIOF
#define TIM4_CH1_Pin GPIO_PIN_12
#define TIM4_CH1_GPIO_Port GPIOD
#define TIM4_CH2_Pin GPIO_PIN_13
#define TIM4_CH2_GPIO_Port GPIOD
#define TIM4_CH3_Pin GPIO_PIN_14
#define TIM4_CH3_GPIO_Port GPIOD
#define TIM4_CH4_Pin GPIO_PIN_15
#define TIM4_CH4_GPIO_Port GPIOD
#define TIM1_CH2_Pin GPIO_PIN_9
#define TIM1_CH2_GPIO_Port GPIOA
#define TIM23_CH1_Pin GPIO_PIN_12
#define TIM23_CH1_GPIO_Port GPIOG
#define TIM23_CH2_Pin GPIO_PIN_13
#define TIM23_CH2_GPIO_Port GPIOG
#define TIM17_CH1_Pin GPIO_PIN_8
#define TIM17_CH1_GPIO_Port GPIOB
#define TIM17_CH1B9_Pin GPIO_PIN_9
#define TIM17_CH1B9_GPIO_Port GPIOB

/* USER CODE BEGIN Private defines */

/* USER CODE END Private defines */

#ifdef __cplusplus
}
#endif

#endif /* __MAIN_H */
