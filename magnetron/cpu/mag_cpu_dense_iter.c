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

#include "mag_cpu_dense_iter.h"

static void mag_dense_iter_gather(void *dst, const void *src, mag_i64_t step, mag_i64_t n, mag_i64_t esz) {
#define mag_dense_iter_gather_(T) { \
    T *d = (T *)dst; const T *s = (const T *)src; \
    if (step == 0) { T v = *s; for (mag_i64_t t=0; t < n; ++t) d[t] = v; } \
    else for (mag_i64_t t=0; t < n; ++t) d[t] = s[t*step]; \
  } break;
  switch (esz) {
    case 1: mag_dense_iter_gather_(mag_u8_t)
    case 2: mag_dense_iter_gather_(mag_u16_t)
    case 4: mag_dense_iter_gather_(mag_u32_t)
    case 8: mag_dense_iter_gather_(mag_u64_t)
    default: mag_panic("dense_iter: unsupported element size %" PRIi64, esz);
  }
#undef mag_dense_iter_gather_
}

static void mag_dense_iter_scatter(void *dst, mag_i64_t step, const void *src, mag_i64_t n, mag_i64_t esz) {
#define mag_dense_iter_scatter_(T) { \
    T *d = (T *)dst; const T *s = (const T *)src; \
    for (mag_i64_t t=0; t < n; ++t) d[t*step] = s[t]; \
  } break;
  switch (esz) {
    case 1: mag_dense_iter_scatter_(mag_u8_t)
    case 2: mag_dense_iter_scatter_(mag_u16_t)
    case 4: mag_dense_iter_scatter_(mag_u32_t)
    case 8: mag_dense_iter_scatter_(mag_u64_t)
    default: mag_panic("dense_iter: unsupported element size %" PRIi64, esz);
  }
#undef mag_dense_iter_scatter_
}

static void mag_dense_iter_tile_load(mag_dense_iter_transpose_fn_t *transpose, void *tile, const void *mem, mag_i64_t sa, mag_i64_t sb, mag_i64_t an, mag_i64_t bn, mag_i64_t esz) {
  if (transpose && sb == 1 && sa != 1 && (*transpose)(tile, MAG_DENSE_ITER_TILE, mem, sa, an, bn, esz)) return;
#define mag_dense_iter_tile_load_(T) { \
    T *d = (T *)tile; const T *s = (const T *)mem; \
    if (sa == 1 || sb != 1) { for (mag_i64_t b=0; b < bn; ++b) for (mag_i64_t a=0; a < an; ++a) d[b*MAG_DENSE_ITER_TILE+a] = s[a*sa + b*sb]; } \
    else { for (mag_i64_t a=0; a < an; ++a) for (mag_i64_t b=0; b < bn; ++b) d[b*MAG_DENSE_ITER_TILE+a] = s[a*sa + b]; } \
  } break;
  switch (esz) {
    case 1: mag_dense_iter_tile_load_(mag_u8_t)
    case 2: mag_dense_iter_tile_load_(mag_u16_t)
    case 4: mag_dense_iter_tile_load_(mag_u32_t)
    case 8: mag_dense_iter_tile_load_(mag_u64_t)
    default: mag_panic("dense_iter: unsupported element size %" PRIi64, esz);
  }
#undef mag_dense_iter_tile_load_
}

static void mag_dense_iter_tile_store(mag_dense_iter_transpose_fn_t *transpose, void *mem, const void *tile, mag_i64_t sa, mag_i64_t sb, mag_i64_t an, mag_i64_t bn, mag_i64_t esz) {
  if (transpose && sb == 1 && sa != 1 && (*transpose)(mem, sa, tile, MAG_DENSE_ITER_TILE, bn, an, esz)) return;
#define mag_dense_iter_tile_store_(T) { \
    T *d = (T *)mem; const T *s = (const T *)tile; \
    if (sa == 1 || sb != 1) { for (mag_i64_t b=0; b < bn; ++b) for (mag_i64_t a=0; a < an; ++a) d[a*sa + b*sb] = s[b*MAG_DENSE_ITER_TILE+a]; } \
    else { for (mag_i64_t a=0; a < an; ++a) for (mag_i64_t b=0; b < bn; ++b) d[a*sa + b] = s[b*MAG_DENSE_ITER_TILE+a]; } \
  } break;
  switch (esz) {
    case 1: mag_dense_iter_tile_store_(mag_u8_t)
    case 2: mag_dense_iter_tile_store_(mag_u16_t)
    case 4: mag_dense_iter_tile_store_(mag_u32_t)
    case 8: mag_dense_iter_tile_store_(mag_u64_t)
    default: mag_panic("dense_iter: unsupported element size %" PRIi64, esz);
  }
#undef mag_dense_iter_tile_store_
}

static bool mag_dense_iter_tiles_init(mag_dense_iter_t *di) {
  const mag_iter_t *it = &di->it;
  if (it->rank < 2) return false;
  mag_i32_t a = 0;
  for (mag_i32_t d=1; d < it->rank; ++d)
    if (llabs(it->strides[0][d]) < llabs(it->strides[0][a])) a = d;
  mag_i32_t b = -1;
  for (mag_i32_t d=0; d < it->rank && b < 0; ++d) {
    if (d == a) continue;
    for (mag_i32_t op=1; op < it->nops; ++op)
      if (llabs(it->strides[op][d]) == 1) { b = d; break; }
  }
  if (b < 0) {
    for (mag_i32_t d=0; d < it->rank; ++d) {
      if (d == a) continue;
      if (b < 0 || llabs(it->strides[0][d]) < llabs(it->strides[0][b])) b = d;
    }
  }
  di->ta = a;
  di->tb = b;
  mag_i64_t c = 1, n = 1;
  for (mag_i32_t d=it->rank-1; d >= 0; --d) {
    di->cstr[d] = c;
    c *= it->shape[d];
  }
  for (mag_i32_t d=0; d < it->rank; ++d) {
    di->grid[d] = d == a || d == b ? (it->shape[d]+MAG_DENSE_ITER_TILE-1)/MAG_DENSE_ITER_TILE : it->shape[d];
    n *= di->grid[d];
  }
  di->ntiles = n;
  di->tile_i = 0;
  di->tile_active = false;
  return true;
}

static void mag_dense_iter_bounds_check(const mag_dense_iter_t *di, const mag_tensor_t *const *ops) {
#ifdef MAG_DEBUG
  if (!di->it.numel) return;
  for (mag_i32_t op=0; op < di->it.nops; ++op) {
    mag_i64_t lo = 0, hi = 0;
    for (mag_i32_t k=0; k < di->it.rank; ++k) {
      mag_i64_t ext = (di->it.shape[k]-1)*di->it.strides[op][k];
      if (ext < 0) lo += ext;
      else hi += ext;
    }
    mag_bnd_chk(di->base[op] + lo*di->esz[op], ops[op]->storage->base, ops[op]->storage->size);
    mag_bnd_chk(di->base[op] + hi*di->esz[op], ops[op]->storage->base, ops[op]->storage->size);
  }
#else
  (void)di; (void)ops;
#endif
}

mag_status_t mag_dense_iter_init_impl(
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
) {
  if (mag_unlikely(nin < 0 || nin >= MAG_ITER_MAX_OPS))
    return mag_set_error(err, MAG_ERR_KERNEL, "%s: dense iterator supports at most %d inputs, got %d.", op, MAG_ITER_MAX_OPS-1, (int)nin);
  const mag_coords_t *coords[MAG_ITER_MAX_OPS];
  const mag_tensor_t *ops[MAG_ITER_MAX_OPS];
  ops[0] = r;
  for (mag_i32_t k=0; k < nin; ++k) {
    ops[k+1] = ins[k];
    coords[k] = &ins[k]->meta.coords;
  }
  if (mag_unlikely(!mag_iter_init(&di->it, &r->meta.coords, coords, nin)))
    return mag_set_error(err, MAG_ERR_BROADCAST, "%s: inputs can't be broadcast to the output shape.", op);
  if (mode == MAG_DENSE_ITER_AUTO)
    mag_iter_reorder_dims(&di->it);
  for (mag_i32_t k=0; k <= nin; ++k) {
    di->base[k] = k == 0 ? (mag_u8_t *)mag_tensor_data_ptr_mut(r) : (mag_u8_t *)mag_tensor_data_ptr(ops[k]);
    di->esz[k] = (mag_i64_t)mag_type_trait(ops[k]->meta.dtype)->size;
    if (mag_unlikely(di->esz[k] > MAG_DENSE_ITER_MAX_ESZ))
      return mag_set_error(err, MAG_ERR_KERNEL, "%s: element size %" PRIi64 " is not supported by the dense iterator.", op, di->esz[k]);
    di->ptr[k] = NULL;
    di->bcast_src[k] = NULL;
    di->bcast_n[k] = 0;
  }
  mag_dense_iter_bounds_check(di, ops);
  di->ra = ra < 0 ? 0 : ra;
  di->rb = rb > di->it.numel ? di->it.numel : rb;
  di->n = 0;
  di->start = -1;
  di->out_dst = NULL;
  di->out_n = 0;
  di->transpose = transpose;
  di->tiles = false;
  di->logical = mode == MAG_DENSE_ITER_ROWS_ONLY;
  if (mode == MAG_DENSE_ITER_AUTO) {
    for (mag_i32_t iop=0; iop < di->it.nops; ++iop)
      if (llabs(mag_iter_inner_step(&di->it, iop)) > MAG_DENSE_ITER_MAX_STEP) di->tiles = true;
    if (di->tiles) di->tiles = mag_dense_iter_tiles_init(di);
  }
  if (!di->tiles) {
    bool dense = true;
    for (mag_i32_t iop=0; iop < di->it.nops; ++iop)
      dense&=mag_iter_inner_step(&di->it, iop) == 1;
    di->block_max = dense ? MAG_I64_MAX : MAG_DENSE_ITER_BUF;
    di->row_valid = false;
    di->row_pos = 0;
    mag_iter_rows_begin(&di->it, &di->rows, di->ra, di->rb);
  }
  return MAG_OK;
}

static bool mag_dense_iter_next_row_block(mag_dense_iter_t *di) {
  if (di->out_dst) {
    mag_dense_iter_scatter(di->out_dst, di->out_step, di->buf[0], di->out_n, di->esz[0]);
    di->out_dst = NULL;
  }
  if (!di->row_valid || di->row_pos == di->rows.len) {
    if (!mag_iter_rows_next(&di->it, &di->rows)) return false;
    di->row_valid = true;
    di->row_pos = 0;
  }
  mag_i64_t n = di->rows.len - di->row_pos;
  if (n > di->block_max) n = di->block_max;
  for (mag_i32_t op=0; op < di->it.nops; ++op) {
    mag_i64_t step = mag_iter_inner_step(&di->it, op);
    mag_u8_t *src = di->base[op] + (di->rows.off[op] + di->row_pos*step)*di->esz[op];
    if (step == 1) {
      di->ptr[op] = src;
    } else if (op == 0) {
      di->ptr[0] = di->buf[0];
      di->out_dst = src;
      di->out_step = step;
      di->out_n = n;
    } else {
      if (step != 0 || di->bcast_src[op] != src || di->bcast_n[op] < n) {
        mag_dense_iter_gather(di->buf[op], src, step, n, di->esz[op]);
        di->bcast_src[op] = step == 0 ? src : NULL;
        di->bcast_n[op] = n;
      }
      di->ptr[op] = di->buf[op];
    }
  }
  di->n = n;
  di->start = di->logical ? di->rows.start + di->row_pos : -1;
  di->row_pos += n;
  return true;
}

static bool mag_dense_iter_next_tile_block(mag_dense_iter_t *di) {
  const mag_iter_t *it = &di->it;
  mag_i32_t a = di->ta, b = di->tb;
  if (di->tile_active && di->tile_row == di->tile_bn) {
    mag_dense_iter_tile_store(di->transpose, di->base[0] + di->tile_off[0]*di->esz[0], di->buf[0], it->strides[0][a], it->strides[0][b], di->tile_an, di->tile_bn, di->esz[0]);
    di->tile_active = false;
  }
  while (!di->tile_active) {
    if (di->tile_i >= di->ntiles) return false;
    mag_i64_t org[MAG_MAX_DIMS];
    mag_i64_t i = di->tile_i++;
    for (mag_i32_t d=it->rank-1; d >= 0; --d) {
      mag_i64_t c = i%di->grid[d];
      i /= di->grid[d];
      org[d] = d == a || d == b ? c*MAG_DENSE_ITER_TILE : c;
    }
    mag_i64_t first = 0;
    for (mag_i32_t d=0; d < it->rank; ++d)
      first += org[d]*di->cstr[d];
    if (first >= di->rb) {
      di->tile_i = di->ntiles;
      return false;
    }
    if (first < di->ra) continue;
    for (mag_i32_t op=0; op < it->nops; ++op) {
      mag_i64_t o = 0;
      for (mag_i32_t d=0; d < it->rank; ++d)
        o += org[d]*it->strides[op][d];
      di->tile_off[op] = o;
    }
    di->tile_an = mag_vmin((mag_i64_t)MAG_DENSE_ITER_TILE, it->shape[a]-org[a]);
    di->tile_bn = mag_vmin((mag_i64_t)MAG_DENSE_ITER_TILE, it->shape[b]-org[b]);
    for (mag_i32_t op=1; op < it->nops; ++op)
      mag_dense_iter_tile_load(di->transpose, di->buf[op], di->base[op] + di->tile_off[op]*di->esz[op], it->strides[op][a], it->strides[op][b], di->tile_an, di->tile_bn, di->esz[op]);
    di->tile_row = 0;
    di->tile_active = true;
  }
  for (mag_i32_t op=0; op < it->nops; ++op)
    di->ptr[op] = di->buf[op] + di->tile_row*MAG_DENSE_ITER_TILE*di->esz[op];
  di->n = di->tile_an;
  di->start = -1;
  ++di->tile_row;
  return true;
}

bool mag_dense_iter_next(mag_dense_iter_t *di) {
  return di->tiles ? mag_dense_iter_next_tile_block(di) : mag_dense_iter_next_row_block(di);
}
