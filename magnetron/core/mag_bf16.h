/*
** +---------------------------------------------------------------------+
** | (c) 2026 Mario Sieg <mario.sieg.64@gmail.com>                       |
** | Licensed under the Apache License, Version 2.0                      |
** |                                                                     |
** | Website : https://mariosieg.com                                     |
** | GitHub  : https://github.com/MarioSieg                              |
** | License : https://www.apache.org/licenses/LICENSE-2.0               |
** +---------------------------------------------------------------------+
*/

#ifndef MAG_BF16_H
#define MAG_BF16_H

#include "mag_def.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Google Brain Float 16 */
typedef struct mag_bf16_t { mag_u16_t bits; } mag_bf16_t;
mag_static_assert(sizeof(mag_bf16_t) == 2);

#define mag_bf16c(x) (mag_bf16_t){(x)&0xffffu}

#define MAG_BF16_EPS mag_bf16c(0x3c00)
#define MAG_BF16_INF mag_bf16c(0x7f80)
#define MAG_BF16_MAX mag_bf16c(0x7f7f)
#define MAG_BF16_MAX_SUBNORMAL mag_bf16c(0x007f)
#define MAG_BF16_MIN mag_bf16c(0xff7f)
#define MAG_BF16_MIN_POS mag_bf16c(0x0080)
#define MAG_BF16_MIN_POS_SUBNORMAL mag_bf16c(0x0001)
#define MAG_BF16_NAN mag_bf16c(0x7fc0)
#define MAG_BF16_NEG_INF mag_bf16c(0xff80)
#define MAG_BF16_NEG_ONE mag_bf16c(0xbf80)
#define MAG_BF16_NEG_ZERO mag_bf16c(0x8000)
#define MAG_BF16_ONE mag_bf16c(0x3f80)
#define MAG_BF16_ZERO mag_bf16c(0x0000)

/*
** Slow (non-hardware accelerated) conversion routines between float32 and bfloat16.
** These routines do not use any special CPU instructions and work on any platform.
** They are provided as a fallback in case hardware support is not available.
** Magnetron's CPU backend contains optimized versions of these functions using SIMD instructions.
*/
static MAG_AINLINE mag_bf16_t mag_f32_to_bf16_soft_fp(mag_f32_t x) {
  union { mag_f32_t f32; mag_u32_t u32; } f32u32 = {.f32=x};
  if ((f32u32.u32 & 0x7fffffffu) > 0x7f800000u)
    return MAG_BF16_NAN;
  mag_u32_t bias = 0x7fffu + ((f32u32.u32>>16) & 1u);
  return (mag_bf16_t){(mag_u16_t)((f32u32.u32+bias)>>16)};
}

/*
** Slow (non-hardware accelerated) conversion routines between float32 and bfloat16.
** These routines do not use any special CPU instructions and work on any platform.
** They are provided as a fallback in case hardware support is not available.
** Magnetron's CPU backend contains optimized versions of these functions using SIMD instructions.
*/
static MAG_AINLINE mag_f32_t mag_bf16_to_f32_soft_fp(mag_bf16_t x) {
  union { mag_f32_t f32; mag_u32_t u32; } f32u32 = {.u32=x.bits};
  f32u32.u32 <<= 16;
  return f32u32.f32;
}

#ifdef __cplusplus
}
#endif

#endif
