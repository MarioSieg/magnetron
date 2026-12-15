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

#ifndef MAG_TENSOR_COORDS_H
#define MAG_TENSOR_COORDS_H

#include "mag_def.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mag_coords_t {
  mag_i64_t rank;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t strides[MAG_MAX_DIMS];
} mag_coords_t;

#define MAG_FMT_DIM_BUF_SIZE (8 + MAG_MAX_DIMS*sizeof("-9223372036854775808, "))

extern bool mag_coords_broadcast_shape(const mag_coords_t *x, const mag_coords_t *y, mag_i64_t *dims, mag_i64_t *rank);
extern bool mag_coords_broadcast_multi_shape(const mag_coords_t **x, size_t n, mag_i64_t *dims, mag_i64_t *rank);
extern bool mag_coords_shape_cmp(const mag_coords_t *x, const mag_coords_t *y);
extern bool mag_coords_strides_cmp(const mag_coords_t *x, const mag_coords_t *y);
extern bool mag_coords_can_broadcast(const mag_coords_t *x, const mag_coords_t *y);
extern bool mag_coords_transposed(const mag_coords_t *x);
extern bool mag_coords_permuted(const mag_coords_t *x);
extern bool mag_coords_contiguous(const mag_coords_t *x);
extern mag_i64_t mag_coords_offset(const mag_coords_t *co, const mag_i64_t *idx);
extern MAG_EXPORT void mag_fmt_shape(char (*buf)[MAG_FMT_DIM_BUF_SIZE], const mag_i64_t (*dims)[MAG_MAX_DIMS], mag_i64_t rank);

extern MAG_EXPORT mag_status_t mag_solve_view_strides(
  mag_error_t *err,
  mag_i64_t (*out_new_strides)[MAG_MAX_DIMS],
  const mag_i64_t *old_shape,
  const mag_i64_t *old_strides,
  mag_i64_t old_rank,
  const mag_i64_t *new_shape,
  mag_i64_t new_rank
);

extern MAG_EXPORT mag_status_t mag_infer_missing_dim(
  mag_error_t *err,
  mag_i64_t (*out)[MAG_MAX_DIMS],
  const mag_i64_t *dims,
  mag_i64_t rank,
  mag_i64_t numel
);

typedef enum mag_mat_layout_type_t {
  MAG_MAT_LAYOUT_TYPE_PACKED,
  MAG_MAT_LAYOUT_TYPE_TRANSPOSED,
  MAG_MAT_LAYOUT_TYPE_OTHER
} mag_mat_layout_type_t;
extern MAG_EXPORT mag_mat_layout_type_t mag_mat_layout_detect(const mag_coords_t *coords, bool *out_batch_packed);

typedef enum mag_matmul_type_t {
  MAG_MATMUL_TYPE_INVALID,
  MAG_MATMUL_TYPE_DOT,
  MAG_MATMUL_TYPE_GEMV_VEC_MAT,
  MAG_MATMUL_TYPE_GEMV_MAT_VEC,
  MAG_MATMUL_TYPE_GEMM,
  MAG_MATMUL_TYPE_BMM_DOT,
  MAG_MATMUL_TYPE_BMM_GEMV_VEC_MAT,
  MAG_MATMUL_TYPE_BMM_GEMV_MAT_VEC,
  MAG_MATMUL_TYPE_BMM_GEMM
} mag_matmul_type_t;
extern MAG_EXPORT mag_matmul_type_t mag_matmul_type_detect(const mag_tensor_t *x, const mag_tensor_t *y);
extern MAG_EXPORT bool mag_matmul_type_is_micro_kernel_contig(mag_matmul_type_t type, const mag_tensor_t *x, const mag_tensor_t *y);
extern MAG_EXPORT const char *mag_matmul_type_name(mag_matmul_type_t type);

#ifdef __cplusplus
}
#endif

#endif
