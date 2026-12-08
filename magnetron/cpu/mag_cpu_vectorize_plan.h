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

#ifndef MAGNETRON_CPU_VECTORIZE_PLAN_H
#define MAGNETRON_CPU_VECTORIZE_PLAN_H

#include <core/mag_def.h>
#include <core/mag_tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mag_vectorize_flags_t {
  MAG_VAX_CX = 1<<0, /* const x */
  MAG_VAX_CY = 1<<1, /* const y */
  MAG_VAX_FX = 1<<2, /* flat x */
  MAG_VAX_FY = 1<<3, /* flat y */
  MAG_VAX_CZ = 1<<4, /* const z */
  MAG_VAX_FZ = 1<<5  /* flat z */
} mag_vectorize_flags_t;

typedef struct mag_unary_vectorization_plan_t {
  mag_i64_t inner;
  mag_i64_t outer_rank;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t rstr[MAG_MAX_DIMS];
  mag_i64_t xstr[MAG_MAX_DIMS];
  mag_vectorize_flags_t flags;
} mag_unary_vectorization_plan_t;
extern bool mag_unary_vectorization_plan_init(mag_unary_vectorization_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x);
extern void mag_unary_vectorization_plan_step(const mag_unary_vectorization_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *xb);
typedef struct mag_binary_vectorization_plan_t {
  mag_i64_t inner;
  mag_i64_t outer_rank;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t rstr[MAG_MAX_DIMS];
  mag_i64_t xstr[MAG_MAX_DIMS];
  mag_i64_t ystr[MAG_MAX_DIMS];
  mag_vectorize_flags_t flags;
} mag_binary_vectorization_plan_t;

extern bool mag_binary_vectorization_plan_init(mag_binary_vectorization_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x, const mag_tensor_t *y);
extern void mag_binary_vectorization_plan_step(const mag_binary_vectorization_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *xb, mag_i64_t *yb);

typedef struct mag_ternary_vectorization_plan_t {
  mag_i64_t inner;
  mag_i64_t outer_rank;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t rstr[MAG_MAX_DIMS];
  mag_i64_t xstr[MAG_MAX_DIMS];
  mag_i64_t ystr[MAG_MAX_DIMS];
  mag_i64_t zstr[MAG_MAX_DIMS];
  mag_vectorize_flags_t flags;
} mag_ternary_vectorization_plan_t;

extern bool mag_ternary_vectorization_plan_init(mag_ternary_vectorization_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x, const mag_tensor_t *y, const mag_tensor_t *z);
extern void mag_ternary_vectorization_plan_step(const mag_ternary_vectorization_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *xb, mag_i64_t *yb, mag_i64_t *zb);

typedef struct mag_tile_plan_t {
  mag_i64_t rank;
  mag_i64_t a;
  mag_i64_t b;
  mag_i64_t tile;
  mag_i64_t ntiles;
  mag_i64_t grid[MAG_MAX_DIMS];
  mag_i64_t cstr[MAG_MAX_DIMS];
} mag_tile_plan_t;
extern bool mag_tile_plan_init(mag_tile_plan_t *p, const mag_tensor_t *r, const mag_i64_t *rt, const mag_i64_t *xt, const mag_i64_t *yt, mag_i64_t tile);
extern void mag_tile_plan_origin(const mag_tile_plan_t *p, mag_i64_t i, mag_i64_t *o);

#define MAG_STRIDED_PLAN_MAX_IN 3
#define MAG_STRIDED_BUF 256
typedef struct mag_strided_plan_t {
  mag_i64_t inner;
  mag_i64_t outer_rank;
  mag_i32_t nin;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t rstr[MAG_MAX_DIMS];
  mag_i64_t istr[MAG_STRIDED_PLAN_MAX_IN][MAG_MAX_DIMS];
  mag_i64_t step[MAG_STRIDED_PLAN_MAX_IN];
} mag_strided_plan_t;
extern bool mag_strided_plan_init(mag_strided_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *const *ins, mag_i32_t nin);
extern void mag_strided_plan_step(const mag_strided_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *ib);

#define mag_strided_gather(T, dst, src, s, n) do { \
    const T *src__ = (src); mag_i64_t s__ = (s); mag_i64_t n__ = (n); \
    if (s__ == 0) { T v__ = *src__; for (mag_i64_t t__=0; t__ < n__; ++t__) (dst)[t__] = v__; } \
    else for (mag_i64_t t__=0; t__ < n__; ++t__) (dst)[t__] = src__[t__*s__]; \
  } while (0)

#ifdef __cplusplus
}
#endif
#endif
