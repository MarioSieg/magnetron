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

#define mag_G(x) (x)                    /* Get scalar value */
#define mag_G_underlying(x) (x.bits)    /* Get underlying storage scalar */

#define mag_gen_stub_fill(T, TF, G, UT, CVT) \
  static MAG_HOTPROC mag_status_t mag_fill_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    T val = (T)CVT(mag_scalar_as_##UT(payload->cmd->params->fill.value)); \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      for (int64_t ri=ra; ri < rb; ++ri) { \
        mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
        br[ri] = val; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = val; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_fill(float, float32, mag_G, float64, mag_cvt_nop)
mag_gen_stub_fill(mag_float16_t, float16, mag_G_underlying, float64, mag_float32_to_float16)
mag_gen_stub_fill(mag_bfloat16_t, bfloat16, mag_G_underlying, float64, mag_float32_to_bfloat16)
mag_gen_stub_fill(mag_float8_e4m3fn_t, float8_e4m3fn, mag_G_underlying, float64, mag_float32_to_float8_e4m3fn)
mag_gen_stub_fill(uint8_t, uint8, mag_G, uint64, mag_cvt_nop)
mag_gen_stub_fill(int8_t, int8, mag_G, int64, mag_cvt_nop)
mag_gen_stub_fill(uint16_t, uint16, mag_G, uint64, mag_cvt_nop)
mag_gen_stub_fill(int16_t, int16, mag_G, int64, mag_cvt_nop)
mag_gen_stub_fill(uint32_t, uint32, mag_G, uint64, mag_cvt_nop)
mag_gen_stub_fill(int32_t, int32, mag_G, int64, mag_cvt_nop)
mag_gen_stub_fill(uint64_t, uint64, mag_G, uint64, mag_cvt_nop)
mag_gen_stub_fill(int64_t, int64, mag_G, int64, mag_cvt_nop)

#undef mag_gen_stub_fill

#define mag_gen_stub_masked_fill(T, TF, G, UT, CVT) \
  static MAG_HOTPROC mag_status_t mag_masked_fill_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mask = payload->cmd->in[1]; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    T val = (T)CVT(mag_scalar_as_##UT(payload->cmd->params->fill.value)); \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const uint8_t *bm = (const uint8_t *)mag_tensor_data_ptr(mask); \
    mag_coords_iter_t cr, cx, cm; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cm, &mask->meta.coords); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(x)) { \
      bool repeats = mag_tensor_is_contiguous(mask); \
      if (repeats) { \
        int64_t k = cr.rank-1; \
        while (k >= 0 && k < cm.rank && cm.shape[k] == cr.shape[k]) --k; \
        for (int64_t j=k; j >= 0; --j) if (j < cm.rank && cm.shape[j] != 1) { repeats = false; break; } \
        if (cm.rank != cr.rank) repeats = false; \
      } \
      if (repeats) { \
        int64_t mn = mask->meta.numel; \
        for (int64_t base=ra; base < rb; ) { \
          int64_t mi0 = base%mn; \
          int64_t run = mag_vmin(mn-mi0, rb-base); \
          for (int64_t j=0; j < run; ++j) br[base+j] = bm[mi0+j] ? val : bx[base+j]; \
          base += run; \
        } \
        return MAG_OK; \
      } \
      for (int64_t ri=ra; ri < rb; ++ri) { \
        int64_t mi = mag_coords_iter_broadcast(&cr, &cm, ri); \
        mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
        mag_bnd_chk(bx+ri, x->storage->base, x->storage->size); \
        mag_bnd_chk(bm+mi, mask->storage->base, mask->storage->size); \
        br[ri] = bm[mi] ? val : bx[ri]; \
      } \
      return MAG_OK; \
    } \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, xi, mi; \
      mag_coords_iter_offset3(&cr, &cx, &cm, i, &ri, &xi, &mi); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      mag_bnd_chk(bm+mi, mask->storage->base, mask->storage->size); \
      br[ri] = bm[mi] ? val : bx[xi]; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_masked_fill(float, float32, mag_G, float64, mag_cvt_nop)
mag_gen_stub_masked_fill(mag_float16_t, float16, mag_G_underlying, float64, mag_float32_to_float16)
mag_gen_stub_masked_fill(mag_bfloat16_t, bfloat16, mag_G_underlying, float64, mag_float32_to_bfloat16)
mag_gen_stub_masked_fill(mag_float8_e4m3fn_t, float8_e4m3fn, mag_G_underlying, float64, mag_float32_to_float8_e4m3fn)
mag_gen_stub_masked_fill(uint8_t, uint8, mag_G, uint64, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(int8_t, int8, mag_G, int64, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(uint16_t, uint16, mag_G, uint64, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(int16_t, int16, mag_G, int64, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(uint32_t, uint32, mag_G, uint64, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(int32_t, int32, mag_G, int64, mag_cvt_int32_to_int64)
mag_gen_stub_masked_fill(uint64_t, uint64, mag_G, uint64, mag_cvt_nop)
mag_gen_stub_masked_fill(int64_t, int64, mag_G, int64, mag_cvt_nop)

#undef mag_gen_stub_masked_fill

static MAG_AINLINE float mag_arange_f64_to_f32_rto(double x) {
  float f = (float)x;
  if ((double)f == x || mag_unlikely(f != f)) return f;
  union { float f; uint32_t u; } c = {.f = f};
  if (fabs((double)f) > fabs(x)) --c.u;
  c.u|=1u;
  return c.f;
}

#define mag_arange_cvt_float16(x) mag_float32_to_float16(mag_arange_f64_to_f32_rto(x))
#define mag_arange_cvt_bfloat16(x) mag_float32_to_bfloat16(mag_arange_f64_to_f32_rto(x))
#define mag_arange_cvt_float8_e4m3fn(x) mag_float32_to_float8_e4m3fn(mag_arange_f64_to_f32_rto(x))

#define mag_gen_stub_arange(T, TF, PT, UNWRAP, AT, CVT) \
  static MAG_HOTPROC mag_status_t mag_arange_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    PT start = UNWRAP(payload->cmd->params->arange.start); \
    PT step = UNWRAP(payload->cmd->params->arange.step); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      for (int64_t ri=ra; ri < rb; ++ri) { \
        mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
        br[ri] = CVT((AT)start + (AT)ri*(AT)step); \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = CVT((AT)start + (AT)i*(AT)step); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_arange(float, float32, double, mag_scalar_as_float64, double, mag_cvt_nop)
mag_gen_stub_arange(mag_float16_t, float16, double, mag_scalar_as_float64, double, mag_arange_cvt_float16)
mag_gen_stub_arange(mag_bfloat16_t, bfloat16, double, mag_scalar_as_float64, double, mag_arange_cvt_bfloat16)
mag_gen_stub_arange(mag_float8_e4m3fn_t, float8_e4m3fn, double, mag_scalar_as_float64, double, mag_arange_cvt_float8_e4m3fn)
mag_gen_stub_arange(uint8_t, uint8, uint64_t, mag_scalar_as_uint64, uint64_t, mag_cvt_nop)
mag_gen_stub_arange(int8_t, int8, int64_t, mag_scalar_as_int64, uint64_t, mag_cvt_nop)
mag_gen_stub_arange(uint16_t, uint16, uint64_t, mag_scalar_as_uint64, uint64_t, mag_cvt_nop)
mag_gen_stub_arange(int16_t, int16, int64_t, mag_scalar_as_int64, uint64_t, mag_cvt_nop)
mag_gen_stub_arange(uint32_t, uint32, uint64_t, mag_scalar_as_uint64, uint64_t, mag_cvt_nop)
mag_gen_stub_arange(int32_t, int32, int64_t, mag_scalar_as_int64, uint64_t, mag_cvt_nop)
mag_gen_stub_arange(uint64_t, uint64, uint64_t, mag_scalar_as_uint64, uint64_t, mag_cvt_nop)
mag_gen_stub_arange(int64_t, int64, int64_t, mag_scalar_as_int64, uint64_t, mag_cvt_nop)

#undef mag_gen_stub_arange

#define mag_gen_stub_eye(T, TF, ONE, ZERO) \
  static MAG_HOTPROC mag_status_t mag_eye_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    mag_assert2(r->meta.coords.rank == 2); \
    int64_t cols = r->meta.coords.shape[1]; \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      for (int64_t i=ra; i < rb; ++i) { \
        int64_t row = i / cols; \
        int64_t col = i - row*cols; \
        mag_bnd_chk(br+i, r->storage->base, r->storage->size); \
        br[i] = row == col ? (ONE) : (ZERO); \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri = mag_coords_iter_to_offset(&cr, i); \
      int64_t row = i / cols; \
      int64_t col = i - row*cols; \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = row == col ? (ONE) : (ZERO); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_eye(float, float32, 1.f, 0.f)
mag_gen_stub_eye(mag_float16_t, float16, MAG_FLOAT16_ONE, MAG_FLOAT16_ZERO)
mag_gen_stub_eye(mag_bfloat16_t, bfloat16, MAG_BFLOAT16_ONE, MAG_BFLOAT16_ZERO)
mag_gen_stub_eye(mag_float8_e4m3fn_t, float8_e4m3fn, MAG_FLOAT8_E4M3FN_ONE, MAG_FLOAT8_E4M3FN_ZERO)
mag_gen_stub_eye(uint8_t, uint8, 1, 0)
mag_gen_stub_eye(int8_t, int8, 1, 0)
mag_gen_stub_eye(uint16_t, uint16, 1, 0)
mag_gen_stub_eye(int16_t, int16, 1, 0)
mag_gen_stub_eye(uint32_t, uint32, 1, 0)
mag_gen_stub_eye(int32_t, int32, 1, 0)
mag_gen_stub_eye(uint64_t, uint64, 1, 0)
mag_gen_stub_eye(int64_t, int64, 1, 0)

#undef mag_gen_stub_eye

static MAG_HOTPROC mag_status_t mag_one_hot_int64(mag_error_t *err, const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  mag_tensor_t *idx = payload->cmd->in[0];
  int64_t *restrict pr = (int64_t *)mag_tensor_data_ptr_mut(r);
  const int64_t *restrict pidx = (const int64_t *)mag_tensor_data_ptr(idx);
  int64_t nc = payload->cmd->params->one_hot.num_classes;
  int64_t total = idx->meta.numel;
  int64_t tc = payload->thread_num;
  int64_t ti = payload->thread_idx;
  int64_t chunk = (total + tc - 1)/tc;
  int64_t ra = ti*chunk;
  int64_t rb = mag_vmin(ra + chunk, total);
  if (mag_unlikely(rb <= ra)) return MAG_OK;
  if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, idx}, 2)) {
    for (int64_t i=ra; i < rb; ++i) {
      int64_t cls = pidx[i];
      if (mag_unlikely((uint64_t)cls >= (uint64_t)nc))
        return mag_set_error(err, MAG_ERR_BOUNDS, "one_hot: class %" PRIi64 " is out of bounds for %" PRIi64 " classes.", cls, nc);
      int64_t off = i*nc + cls;
      mag_bnd_chk(pr+off, r->storage->base, r->storage->size);
      pr[off] = 1;
    }
    return MAG_OK;
  }
  mag_coords_iter_t it;
  mag_coords_iter_init(&it, &idx->meta.coords);
  for (int64_t i=ra; i < rb; ++i) {
    int64_t ridx = mag_coords_iter_to_offset(&it, i);
    mag_bnd_chk(pidx+ridx, idx->storage->base, idx->storage->size);
    int64_t cls = pidx[ridx];
    if (mag_unlikely((uint64_t)cls >= (uint64_t)nc))
      return mag_set_error(err, MAG_ERR_BOUNDS, "one_hot: class %" PRIi64 " is out of bounds for %" PRIi64 " classes.", cls, nc);
    int64_t off = i*nc + cls;
    mag_bnd_chk(pr+off, r->storage->base, r->storage->size);
    pr[off] = 1;
  }
  return MAG_OK;
}

#undef mag_G
#undef mag_G_underlying
