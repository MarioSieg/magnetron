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

#define mag_gen_stub_fill(TF, CVT) \
  static MAG_HOTPROC mag_status_t mag_fill_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_T(TF) val = (mag_T(TF))CVT(mag_dt_scalar_as(TF, payload->cmd->params->fill.value)); \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      for (mag_i64_t ri=ra; ri < rb; ++ri) { \
        mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
        br[ri] = val; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = val; \
    } \
    return MAG_OK; \
  }

#define mag_gen_stub_fill_f_(TF) mag_gen_stub_fill(TF, mag_dt(from_f32, TF))
MAG_DTYPES_FLOAT(mag_gen_stub_fill_f_)
MAG_DTYPES_INT(mag_gen_stub_fill, mag_cvt_nop)
#undef mag_gen_stub_fill_f_

#undef mag_gen_stub_fill

#define mag_gen_stub_masked_fill(TF, CVT) \
  static MAG_HOTPROC mag_status_t mag_masked_fill_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mask = payload->cmd->in[1]; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_T(TF) val = (mag_T(TF))CVT(mag_dt_scalar_as(TF, payload->cmd->params->fill.value)); \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_u8_t *bm = (const mag_u8_t *)mag_tensor_data_ptr(mask); \
    mag_coords_iter_t cr, cx, cm; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cm, &mask->meta.coords); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(x)) { \
      bool repeats = mag_tensor_is_contiguous(mask); \
      if (repeats) { \
        mag_i64_t k = cr.rank-1; \
        while (k >= 0 && k < cm.rank && cm.shape[k] == cr.shape[k]) --k; \
        for (mag_i64_t j=k; j >= 0; --j) if (j < cm.rank && cm.shape[j] != 1) { repeats = false; break; } \
        if (cm.rank != cr.rank) repeats = false; \
      } \
      if (repeats) { \
        mag_i64_t mn = mask->meta.numel; \
        for (mag_i64_t base=ra; base < rb; ) { \
          mag_i64_t mi0 = base%mn; \
          mag_i64_t run = mag_vmin(mn-mi0, rb-base); \
          for (mag_i64_t j=0; j < run; ++j) br[base+j] = bm[mi0+j] ? val : bx[base+j]; \
          base += run; \
        } \
        return MAG_OK; \
      } \
      for (mag_i64_t ri=ra; ri < rb; ++ri) { \
        mag_i64_t mi = mag_coords_iter_broadcast(&cr, &cm, ri); \
        mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
        mag_bnd_chk(bx+ri, x->storage->base, x->storage->size); \
        mag_bnd_chk(bm+mi, mask->storage->base, mask->storage->size); \
        br[ri] = bm[mi] ? val : bx[ri]; \
      } \
      return MAG_OK; \
    } \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri, xi, mi; \
      mag_coords_iter_offset3(&cr, &cx, &cm, i, &ri, &xi, &mi); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      mag_bnd_chk(bm+mi, mask->storage->base, mask->storage->size); \
      br[ri] = bm[mi] ? val : bx[xi]; \
    } \
    return MAG_OK; \
  }

#define mag_gen_stub_masked_fill_f_(TF) mag_gen_stub_masked_fill(TF, mag_dt(from_f32, TF))
MAG_DTYPES_FLOAT(mag_gen_stub_masked_fill_f_)
#undef mag_gen_stub_masked_fill_f_
mag_gen_stub_masked_fill(uint8, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(int8, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(uint16, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(int16, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(uint32, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(int32, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(uint64, mag_cvt_nop)
mag_gen_stub_masked_fill(int64, mag_cvt_nop)

#undef mag_gen_stub_masked_fill

static MAG_AINLINE mag_f32_t mag_arange_f64_to_f32_rto(mag_f64_t x) {
  mag_f32_t f = (mag_f32_t)x;
  if ((mag_f64_t)f == x || mag_unlikely(f != f)) return f;
  union { mag_f32_t f; mag_u32_t u; } c = {.f = f};
  if (fabs((mag_f64_t)f) > fabs(x)) --c.u;
  c.u|=1u;
  return c.f;
}

#define mag_arange_cvt_float16(x) mag_float32_to_float16(mag_arange_f64_to_f32_rto(x))
#define mag_arange_cvt_bfloat16(x) mag_float32_to_bfloat16(mag_arange_f64_to_f32_rto(x))
#define mag_arange_cvt_float8_e4m3fn(x) mag_float32_to_float8_e4m3fn(mag_arange_f64_to_f32_rto(x))

#define mag_gen_stub_arange(TF, PT, UNWRAP, AT, CVT) \
  static MAG_HOTPROC mag_status_t mag_arange_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    PT start = UNWRAP(payload->cmd->params->arange.start); \
    PT step = UNWRAP(payload->cmd->params->arange.step); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      for (mag_i64_t ri=ra; ri < rb; ++ri) { \
        mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
        br[ri] = CVT((AT)start + (AT)ri*(AT)step); \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = CVT((AT)start + (AT)i*(AT)step); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_arange(float32, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_cvt_nop)
mag_gen_stub_arange(float16, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_arange_cvt_float16)
mag_gen_stub_arange(bfloat16, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_arange_cvt_bfloat16)
mag_gen_stub_arange(float8_e4m3fn, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_arange_cvt_float8_e4m3fn)
mag_gen_stub_arange(uint8, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(int8, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(uint16, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(int16, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(uint32, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(int32, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(uint64, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(int64, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)

#undef mag_gen_stub_arange

#define mag_gen_stub_eye(TF) \
  static MAG_HOTPROC mag_status_t mag_eye_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    mag_assert2(r->meta.coords.rank == 2); \
    mag_i64_t cols = r->meta.coords.shape[1]; \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      for (mag_i64_t i=ra; i < rb; ++i) { \
        mag_i64_t row = i / cols; \
        mag_i64_t col = i - row*cols; \
        mag_bnd_chk(br+i, r->storage->base, r->storage->size); \
        br[i] = row == col ? (mag_dt(one, TF)) : (mag_dt(zero, TF)); \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_i64_t row = i / cols; \
      mag_i64_t col = i - row*cols; \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = row == col ? (mag_dt(one, TF)) : (mag_dt(zero, TF)); \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_eye)

#undef mag_gen_stub_eye

static MAG_HOTPROC mag_status_t mag_one_hot_int64(mag_error_t *err, const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  mag_tensor_t *idx = payload->cmd->in[0];
  mag_i64_t *restrict pr = (mag_i64_t *)mag_tensor_data_ptr_mut(r);
  const mag_i64_t *restrict pidx = (const mag_i64_t *)mag_tensor_data_ptr(idx);
  mag_i64_t nc = payload->cmd->params->one_hot.num_classes;
  mag_i64_t total = idx->meta.numel;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t ti = payload->thread_idx;
  mag_i64_t chunk = (total + tc - 1)/tc;
  mag_i64_t ra = ti*chunk;
  mag_i64_t rb = mag_vmin(ra + chunk, total);
  if (mag_unlikely(rb <= ra)) return MAG_OK;
  if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, idx}, 2)) {
    for (mag_i64_t i=ra; i < rb; ++i) {
      mag_i64_t cls = pidx[i];
      if (mag_unlikely((mag_u64_t)cls >= (mag_u64_t)nc))
        return mag_set_error(err, MAG_ERR_BOUNDS, "one_hot: class %" PRIi64 " is out of bounds for %" PRIi64 " classes.", cls, nc);
      mag_i64_t off = i*nc + cls;
      mag_bnd_chk(pr+off, r->storage->base, r->storage->size);
      pr[off] = 1;
    }
    return MAG_OK;
  }
  mag_coords_iter_t it;
  mag_coords_iter_init(&it, &idx->meta.coords);
  for (mag_i64_t i=ra; i < rb; ++i) {
    mag_i64_t ridx = mag_coords_iter_to_offset(&it, i);
    mag_bnd_chk(pidx+ridx, idx->storage->base, idx->storage->size);
    mag_i64_t cls = pidx[ridx];
    if (mag_unlikely((mag_u64_t)cls >= (mag_u64_t)nc))
      return mag_set_error(err, MAG_ERR_BOUNDS, "one_hot: class %" PRIi64 " is out of bounds for %" PRIi64 " classes.", cls, nc);
    mag_i64_t off = i*nc + cls;
    mag_bnd_chk(pr+off, r->storage->base, r->storage->size);
    pr[off] = 1;
  }
  return MAG_OK;
}

