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

#include "mag_iter.h"

static void mag_iter_coalesce(mag_iter_t *it) { /*  Drop size-1 dims and merge adjacent dims that are contiguous in all operands inplace */
  mag_i32_t nops = it->nops;
  mag_i32_t r = 0;
  for (mag_i32_t d=0; d < it->rank; ++d) {
    mag_i64_t dim = it->shape[d];
    if (dim == 1) continue;
    bool merge = r > 0;
    for (mag_i32_t op=0; merge && op < nops; ++op)
      merge = it->strides[op][r-1] == dim*it->strides[op][d];
    if (merge) {
      it->shape[r-1] *= dim;
      for (mag_i32_t op=0; op < nops; ++op)
        it->strides[op][r-1] = it->strides[op][d];
    } else {
      it->shape[r] = dim;
      for (mag_i32_t op=0; op < nops; ++op)
        it->strides[op][r] = it->strides[op][d];
      ++r;
    }
  }
  for (mag_i32_t d=r; d < it->rank; ++d) {
    it->shape[d] = 0;
    for (mag_i32_t op=0; op < nops; ++op) it->strides[op][d] = 0;
  }
  if (r == 0) {
    it->shape[0] = 1;
    for (mag_i32_t op=0; op < nops; ++op) it->strides[op][0] = 0;
    r = 1;
  }
  it->rank = r;
}

static bool mag_iter_should_swap(const mag_iter_t *it, mag_i32_t a, mag_i32_t b) {
  for (mag_i32_t op=0; op < it->nops; ++op) {
    mag_i64_t sa = it->strides[op][a], sb = it->strides[op][b];
    if (sa == 0 || sb == 0) continue;
    sa = sa < 0 ? -sa : sa;
    sb = sb < 0 ? -sb : sb;
    if (sa != sb) return sa < sb;
  }
  return false;
}

bool mag_iter_init(mag_iter_t *it, const mag_coords_t *out, const mag_coords_t *const *ins, mag_i32_t nin) {
  memset(it, 0, sizeof(*it));
  if (mag_unlikely(nin < 0 || nin >= MAG_ITER_MAX_OPS)) return false;
  if (mag_unlikely(nin > 0 && !ins)) return false;
  mag_i32_t nops = nin+1;
  mag_i64_t rank = out->rank;
  if (mag_unlikely(rank < 0 || rank > MAG_MAX_DIMS)) return false;
  it->nops = nops;
  mag_i64_t numel = 1;
  for (mag_i64_t d=0; d < rank; ++d) {
    it->shape[d] = out->shape[d];
    it->strides[0][d] = out->strides[d];
    numel *= out->shape[d];
  }
  for (mag_i32_t k=0; k < nin; ++k) {
    const mag_coords_t *x = ins[k];
    mag_i64_t delta = rank - x->rank;
    if (mag_unlikely(delta < 0)) return false;
    for (mag_i64_t d=0; d < rank; ++d) {
      mag_i64_t xs = d < delta ? 1 : x->shape[d-delta];
      if (mag_unlikely(xs != it->shape[d] && xs != 1)) return false;
      it->strides[k+1][d] = xs == 1 ? 0 : x->strides[d-delta];
    }
  }
  it->numel = numel;
  it->rank = (mag_i32_t)rank;
  if (numel == 0) {
    memset(it->shape, 0, sizeof(it->shape));
    memset(it->strides, 0, sizeof(it->strides));
    it->rank = 1;
    return true;
  }
  mag_iter_coalesce(it);
  return true;
}

void mag_iter_reorder_dims(mag_iter_t *it) {
  if (it->numel == 0 || it->rank < 2) return;
  for (mag_i32_t i=1; i < it->rank; ++i) {
    for (mag_i32_t j=i; j > 0 && mag_iter_should_swap(it, j-1, j); --j) {
      mag_i64_t t = it->shape[j-1];
      it->shape[j-1] = it->shape[j];
      it->shape[j] = t;
      for (mag_i32_t op=0; op < it->nops; ++op) {
        t = it->strides[op][j-1];
        it->strides[op][j-1] = it->strides[op][j];
        it->strides[op][j] = t;
      }
    }
  }
  mag_iter_coalesce(it);
}

bool mag_iter_fits_i32(const mag_iter_t *it) {
  if (it->numel > INT32_MAX) return false;
  for (mag_i32_t op=0; op < it->nops; ++op) {
    mag_i64_t lo = 0, hi = 0;
    for (mag_i32_t k=0; k < it->rank; ++k) {
      mag_i64_t ext = (it->shape[k]-1)*it->strides[op][k];
      if (ext < 0) lo += ext;
      else hi += ext;
    }
    if (lo < INT32_MIN || hi > INT32_MAX) return false;
  }
  return true;
}
