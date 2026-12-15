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

#ifndef MAG_CPU_DENSE_ITER_H
#define MAG_CPU_DENSE_ITER_H

#include "mag_cpu_kernel_data.h"

#include <core/mag_iter.h>
#include <core/mag_tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAG_DENSE_ITER_TILE 32
#define MAG_DENSE_ITER_BUF (MAG_DENSE_ITER_TILE*MAG_DENSE_ITER_TILE)
#define MAG_DENSE_ITER_MAX_ESZ 8
#define MAG_DENSE_ITER_MAX_STEP 16

typedef bool (mag_dense_iter_transpose_fn_t)(void *dst, mag_i64_t ds, const void *src, mag_i64_t ss, mag_i64_t nr, mag_i64_t nc, mag_i64_t esz);

#ifdef MAG_SIMD_H

static MAG_AINLINE void mag_dense_iter_transpose_block(void *dst, mag_i64_t ds, const void *src, mag_i64_t ss, mag_i64_t nr, mag_i64_t nc, mag_i64_t es, void (*transpose)(mag_vi32_t *)) {
  mag_i64_t L = (mag_i64_t)sizeof(mag_vi32_t)>>es;
  const mag_u8_t *s = (const mag_u8_t *)src;
  mag_u8_t *d = (mag_u8_t *)dst;
  mag_vi32_t v[sizeof(mag_vi32_t)>>1];
  MAG_UNROLL(32)
  for (mag_i64_t i=0; i < L; ++i) {
    const mag_u8_t *p = s + ((i*ss)<<es);
    v[i] = i >= nr ? mag_vi32_zero() : nc == L ? mag_vi32_loadu((const mag_i32_t *)p) : mag_vi32_loadu_masked_bytes(p, nc<<es);
  }
  (*transpose)(v);
  MAG_UNROLL(32)
  for (mag_i64_t i=0; i < nc; ++i) {
    mag_u8_t *p = d + ((i*ds)<<es);
    if (nr == L) mag_vi32_storeu((mag_i32_t *)p, v[i]);
    else mag_vi32_storeu_masked_bytes(p, v[i], nr<<es);
  }
}

static inline bool mag_dense_iter_transpose_simd(void *dst, mag_i64_t ds, const void *src, mag_i64_t ss, mag_i64_t nr, mag_i64_t nc, mag_i64_t esz) {
  if (sizeof(mag_vi32_t) < 16) return false;
  mag_u8_t *d = (mag_u8_t *)dst;
  const mag_u8_t *s = (const mag_u8_t *)src;
#define mag_dense_iter_transpose_simd_(ES, fn) { \
    mag_i64_t L = (mag_i64_t)sizeof(mag_vi32_t)>>(ES); \
    for (mag_i64_t r0=0; r0 < nr; r0 += L) \
      for (mag_i64_t c0=0; c0 < nc; c0 += L) \
        mag_dense_iter_transpose_block(d + ((c0*ds + r0)<<(ES)), ds, s + ((r0*ss + c0)<<(ES)), ss, mag_vmin(L, nr-r0), mag_vmin(L, nc-c0), (ES), &fn); \
    return true; \
  }
  switch (esz) {
    case 2: mag_dense_iter_transpose_simd_(1, mag_vi32_transpose_u16)
    case 4: mag_dense_iter_transpose_simd_(2, mag_vi32_transpose_u32)
    case 8: mag_dense_iter_transpose_simd_(3, mag_vi32_transpose_u64)
    default: return false;
  }
#undef mag_dense_iter_transpose_simd_
}

#endif

typedef enum mag_dense_iter_mode_t {
  MAG_DENSE_ITER_AUTO,
  MAG_DENSE_ITER_ROWS_ONLY
} mag_dense_iter_mode_t;

typedef struct mag_dense_iter_t {
  void *ptr[MAG_ITER_MAX_OPS];
  mag_i64_t n;
  mag_i64_t start;

  mag_iter_t it;
  mag_u8_t *base[MAG_ITER_MAX_OPS];
  mag_i64_t esz[MAG_ITER_MAX_OPS];
  mag_i64_t ra, rb;
  mag_dense_iter_transpose_fn_t *transpose;
  bool tiles;
  bool logical;
  mag_iter_rows_t rows;
  bool row_valid;
  mag_i64_t row_pos;
  mag_i64_t block_max;
  const mag_u8_t *bcast_src[MAG_ITER_MAX_OPS];
  mag_i64_t bcast_n[MAG_ITER_MAX_OPS];
  mag_u8_t *out_dst;
  mag_i64_t out_step, out_n;
  mag_i32_t ta, tb;
  mag_i64_t grid[MAG_MAX_DIMS];
  mag_i64_t cstr[MAG_MAX_DIMS];
  mag_i64_t ntiles, tile_i;
  mag_i64_t tile_off[MAG_ITER_MAX_OPS];
  mag_i64_t tile_an, tile_bn;
  mag_i64_t tile_row;
  bool tile_active;
  mag_alignas(64) mag_u8_t buf[MAG_ITER_MAX_OPS][MAG_DENSE_ITER_BUF*MAG_DENSE_ITER_MAX_ESZ];
} mag_dense_iter_t;

extern mag_status_t mag_dense_iter_init_impl(
  mag_error_t *err,
  mag_dense_iter_t *di,
  const char *op,
  mag_tensor_t *r,
  const mag_tensor_t *const *ins,
  mag_i32_t nin,
  mag_dense_iter_mode_t mode,
  mag_i64_t ra,
  mag_i64_t rb,
  mag_dense_iter_transpose_fn_t *transpose
);

#ifdef MAG_SIMD_H
static inline mag_status_t mag_dense_iter_init(
  mag_error_t *err,
  mag_dense_iter_t *di,
  const char *op,
  mag_tensor_t *r,
  const mag_tensor_t *const *ins,
  mag_i32_t nin,
  mag_dense_iter_mode_t mode,
  mag_i64_t ra,
  mag_i64_t rb
) {
  return mag_dense_iter_init_impl(err, di, op, r, ins, nin, mode, ra, rb, &mag_dense_iter_transpose_simd);
}
#endif
extern bool mag_dense_iter_next(mag_dense_iter_t *di);

static MAG_AINLINE bool mag_cpu_thread_range(const mag_kernel_payload_t *payload, mag_i64_t total, mag_i64_t *ra, mag_i64_t *rb) {
  mag_i64_t tc = payload->thread_num;
  mag_i64_t chunk = (total+tc-1)/tc;
  *ra = payload->thread_idx*chunk;
  *rb = mag_vmin(*ra+chunk, total);
  return *rb > *ra;
}

static MAG_AINLINE mag_coords_t mag_coords_outer(const mag_coords_t *c) {
  mag_coords_t o = *c;
  if (o.rank > 0) --o.rank;
  return o;
}

#ifdef __cplusplus
}
#endif

#endif
