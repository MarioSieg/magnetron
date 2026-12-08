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

#ifndef MAG_REDUCE_PLAN_H
#define MAG_REDUCE_PLAN_H

#include "mag_coords.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mag_reduce_plan_t {
  mag_i64_t nd;
  mag_i64_t in_shape[MAG_MAX_DIMS];
  mag_i64_t in_strides[MAG_MAX_DIMS];
  mag_i64_t rank;
  mag_i64_t axes[MAG_MAX_DIMS]; /* Sorted unique reduction axes */
  bool keepdim;
  mag_i64_t out_rank;
  mag_i64_t out_shape[MAG_MAX_DIMS];
  mag_i64_t nk;
  mag_i64_t keep_axes[MAG_MAX_DIMS];
  mag_i64_t red_rank;
  mag_i64_t red_sizes[MAG_MAX_DIMS];
  mag_i64_t red_strides[MAG_MAX_DIMS];
  mag_i64_t red_prod;
} mag_reduce_plan_t;

extern MAG_EXPORT mag_status_t mag_reduce_plan_init(
  mag_error_t *err,
  mag_reduce_plan_t *plan,
  const mag_coords_t *coords,
  const mag_i64_t *dims_in,
  mag_i64_t rank_in,
  bool keepdim
);

static MAG_CUDA_DEVICE inline mag_i64_t mag_reduce_plan_to_offset(const mag_reduce_plan_t *plan, mag_i64_t i) {
  mag_i64_t rem = i;
  mag_i64_t off = 0;
  for (mag_i64_t k=plan->nk-1; k >= 0; --k) {
    mag_i64_t ax = plan->keep_axes[k];
    mag_i64_t sz = plan->in_shape[ax];
    mag_i64_t idx = sz > 1 ? rem % sz : 0;
    if (sz > 1) rem /= sz;
    off += idx*plan->in_strides[ax];
  }
  return off;
}

static MAG_CUDA_DEVICE inline mag_i64_t mag_reduce_plan_red_offset(const mag_reduce_plan_t *plan, mag_i64_t base, mag_i64_t ri, mag_i64_t nd) {
  mag_i64_t off = base;
  for (mag_i64_t k=nd-1; k >= 0; --k) {
    mag_i64_t sz = plan->red_sizes[k];
    mag_i64_t idx = ri % sz;
    ri /= sz;
    off += idx*plan->red_strides[k];
  }
  return off;
}

static MAG_CUDA_DEVICE inline mag_i64_t mag_reduce_plan_row_len(const mag_reduce_plan_t *plan) {
  if (plan->nk <= 0) return 0;
  mag_i64_t ax = plan->keep_axes[plan->nk-1];
  return plan->in_strides[ax] == 1 ? plan->in_shape[ax] : 0;
}

#ifdef __cplusplus
}
#endif

#endif
