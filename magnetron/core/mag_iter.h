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

#ifndef MAG_ITER_H
#define MAG_ITER_H

#include "mag_coords.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAG_ITER_MAX_OPS 4 /* 1 out + 3 in */

typedef struct mag_iter_t {
  mag_i32_t nops;
  mag_i32_t rank;
  mag_i64_t numel;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t strides[MAG_ITER_MAX_OPS][MAG_MAX_DIMS];
} mag_iter_t;

extern MAG_EXPORT bool mag_iter_init(mag_iter_t *it, const mag_coords_t *out, const mag_coords_t *const *ins, mag_i32_t nin);
extern MAG_EXPORT void mag_iter_reorder_dims(mag_iter_t *it);
extern MAG_EXPORT bool mag_iter_fits_i32(const mag_iter_t *it);

static MAG_CUDA_DEVICE inline mag_i64_t mag_iter_inner_len(const mag_iter_t *it) {
  return it->shape[it->rank-1];
}

static MAG_CUDA_DEVICE inline mag_i64_t mag_iter_inner_step(const mag_iter_t *it, mag_i32_t op) {
  return it->strides[op][it->rank-1];
}

static MAG_CUDA_DEVICE inline bool mag_iter_is_flat(const mag_iter_t *it) {
  if (it->rank != 1) return false;
  for (mag_i32_t op=0; op < it->nops; ++op) {
    mag_i64_t s = it->strides[op][0];
    if (s != 0 && s != 1) return false;
  }
  return true;
}

static MAG_CUDA_DEVICE inline bool mag_iter_is_contiguous(const mag_iter_t *it) {
  if (it->rank != 1) return false;
  if (it->shape[0] <= 1) return true;
  for (mag_i32_t op=0; op < it->nops; ++op)
    if (it->strides[op][0] != 1) return false;
  return true;
}

static MAG_CUDA_DEVICE inline void mag_iter_offsets(const mag_iter_t *it, mag_i32_t nops, mag_i64_t i, mag_i64_t *off) {
  for (mag_i32_t op=0; op < nops; ++op) off[op] = 0;
  for (mag_i32_t k=it->rank-1; k >= 0; --k) {
    mag_i64_t dim = it->shape[k];
    mag_i64_t ax = i % dim;
    i /= dim;
    for (mag_i32_t op=0; op < nops; ++op)
      off[op] += ax*it->strides[op][k];
  }
}

static MAG_CUDA_DEVICE inline void mag_iter_offsets_i32(const mag_iter_t *it, mag_i32_t nops, mag_i32_t i, mag_i32_t *off) {
  for (mag_i32_t op=0; op < nops; ++op) off[op] = 0;
  for (mag_i32_t k=it->rank-1; k >= 0; --k) {
    mag_i32_t dim = (mag_i32_t)it->shape[k];
    mag_i32_t ax = i % dim;
    i /= dim;
    for (mag_i32_t op=0; op < nops; ++op)
      off[op] += ax*(mag_i32_t)it->strides[op][k];
  }
}

typedef struct mag_iter_rows_t {
  mag_i64_t i;
  mag_i64_t end;
  mag_i64_t start;
  mag_i64_t len;
  mag_i64_t off[MAG_ITER_MAX_OPS];
  mag_i64_t next[MAG_ITER_MAX_OPS];
  mag_i64_t coord[MAG_MAX_DIMS];
} mag_iter_rows_t;

static MAG_CUDA_DEVICE inline void mag_iter_rows_begin(const mag_iter_t *it, mag_iter_rows_t *rows, mag_i64_t begin, mag_i64_t end) {
  if (end > it->numel) end = it->numel;
  if (begin > end) begin = end;
  rows->i = begin;
  rows->end = end;
  rows->start = begin;
  rows->len = 0;
  for (mag_i32_t op=0; op < it->nops; ++op) rows->next[op] = 0;
  mag_i64_t i = begin;
  for (mag_i32_t k=it->rank-1; k >= 0; --k) {
    mag_i64_t dim = it->shape[k];
    mag_i64_t ax = dim > 0 ? i % dim : 0;
    i = dim > 0 ? i / dim : 0;
    rows->coord[k] = ax;
    for (mag_i32_t op=0; op < it->nops; ++op)
      rows->next[op] += ax*it->strides[op][k];
  }
}

static MAG_CUDA_DEVICE inline bool mag_iter_rows_next(const mag_iter_t *it, mag_iter_rows_t *rows) {
  if (rows->i >= rows->end) return false;
  mag_i32_t nops = it->nops;
  mag_i32_t in = it->rank-1;
  mag_i64_t inner = it->shape[in];
  mag_i64_t len = inner - rows->coord[in];
  if (len > rows->end - rows->i) len = rows->end - rows->i;
  rows->start = rows->i;
  rows->len = len;
  for (mag_i32_t op=0; op < nops; ++op) {
    rows->off[op] = rows->next[op];
    rows->next[op] += len*it->strides[op][in];
  }
  rows->i += len;
  rows->coord[in] += len;
  for (mag_i32_t k=in; k > 0 && rows->coord[k] == it->shape[k]; --k) {
    rows->coord[k] = 0;
    ++rows->coord[k-1];
    for (mag_i32_t op=0; op < nops; ++op)
      rows->next[op] += it->strides[op][k-1] - it->shape[k]*it->strides[op][k];
  }
  return true;
}

#ifdef __cplusplus
}
#endif

#endif
