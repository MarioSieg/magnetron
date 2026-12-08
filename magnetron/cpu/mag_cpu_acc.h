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

#ifndef MAG_CPU_ACCELERATE_H
#define MAG_CPU_ACCELERATE_H

#include <core/mag_tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

extern bool mag_accel_matmul_supported(const mag_tensor_t *x, const mag_tensor_t *y, const mag_tensor_t *r);
extern bool mag_accel_matmul(mag_tensor_t *r, const mag_tensor_t *x, const mag_tensor_t *y);
extern bool mag_accel_sgemm_available(void);
extern void mag_accel_sgemm_ex(bool ta, bool tb, mag_i64_t M, mag_i64_t N, mag_i64_t K, mag_f32_t alpha, const mag_f32_t *a, mag_i64_t lda, const mag_f32_t *b, mag_i64_t ldb, mag_f32_t beta, mag_f32_t *c, mag_i64_t ldc);

#ifdef __cplusplus
}
#endif

#endif
