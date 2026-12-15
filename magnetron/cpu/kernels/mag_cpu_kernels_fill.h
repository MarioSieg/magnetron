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
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_T(TF) val = (mag_T(TF))CVT(mag_dt(scalar, TF)(payload->cmd->params->fill.value)); \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, "fill", r, NULL, 0, MAG_DENSE_ITER_AUTO, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      mag_T(TF) *pr = (mag_T(TF) *)di.ptr[0]; \
      for (mag_i64_t t=0; t < di.n; ++t) pr[t] = val; \
    } \
    return MAG_OK; \
  }

#define mag_gen_stub_fill_f_(TF) mag_gen_stub_fill(TF, mag_f32_to_##TF)
MAG_DTYPES_FLOAT(mag_gen_stub_fill_f_)
MAG_DTYPES_INT(mag_gen_stub_fill, mag_cvt_nop)
#undef mag_gen_stub_fill_f_

#undef mag_gen_stub_fill

#define mag_gen_stub_masked_fill(TF, CVT) \
  static MAG_HOTPROC mag_status_t mag_masked_fill_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *ins[2] = {payload->cmd->in[0], payload->cmd->in[1]}; /* x, mask */ \
    mag_T(TF) val = (mag_T(TF))CVT(mag_dt(scalar, TF)(payload->cmd->params->fill.value)); \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, "masked_fill", r, ins, 2, MAG_DENSE_ITER_AUTO, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      mag_T(TF) *pr = (mag_T(TF) *)di.ptr[0]; \
      const mag_T(TF) *px = (const mag_T(TF) *)di.ptr[1]; \
      const mag_u8_t *pm = (const mag_u8_t *)di.ptr[2]; \
      for (mag_i64_t t=0; t < di.n; ++t) pr[t] = pm[t] ? val : px[t]; \
    } \
    return MAG_OK; \
  }

#define mag_gen_stub_masked_fill_f_(TF) mag_gen_stub_masked_fill(TF, mag_f32_to_##TF)
MAG_DTYPES_FLOAT(mag_gen_stub_masked_fill_f_)
#undef mag_gen_stub_masked_fill_f_
mag_gen_stub_masked_fill(u8, mag_cvt_i32_to_i64)
mag_gen_stub_masked_fill(i8, mag_cvt_i32_to_i64)
mag_gen_stub_masked_fill(u16, mag_cvt_i32_to_i64)
mag_gen_stub_masked_fill(i16, mag_cvt_i32_to_i64)
mag_gen_stub_masked_fill(u32, mag_cvt_i32_to_i64)
mag_gen_stub_masked_fill(i32, mag_cvt_i32_to_i64)
mag_gen_stub_masked_fill(u64, mag_cvt_nop)
mag_gen_stub_masked_fill(i64, mag_cvt_nop)

#undef mag_gen_stub_masked_fill

static MAG_AINLINE mag_f32_t mag_arange_f64_to_f32_rto(mag_f64_t x) {
  mag_f32_t f = (mag_f32_t)x;
  if ((mag_f64_t)f == x || mag_unlikely(f != f)) return f;
  union { mag_f32_t f; mag_u32_t u; } c = {.f = f};
  if (fabs((mag_f64_t)f) > fabs(x)) --c.u;
  c.u|=1u;
  return c.f;
}

#define mag_arange_cvt_f16(x) mag_f32_to_f16(mag_arange_f64_to_f32_rto(x))
#define mag_arange_cvt_bf16(x) mag_f32_to_bf16(mag_arange_f64_to_f32_rto(x))
#define mag_arange_cvt_f8e4m3fn(x) mag_f32_to_f8e4m3fn(mag_arange_f64_to_f32_rto(x))

#define mag_gen_stub_arange(TF, PT, UNWRAP, AT, CVT) \
  static MAG_HOTPROC mag_status_t mag_arange_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    PT start = UNWRAP(payload->cmd->params->arange.start); \
    PT step = UNWRAP(payload->cmd->params->arange.step); \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, "arange", r, NULL, 0, MAG_DENSE_ITER_ROWS_ONLY, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      mag_T(TF) *pr = (mag_T(TF) *)di.ptr[0]; \
      for (mag_i64_t t=0; t < di.n; ++t) pr[t] = CVT((AT)start + (AT)(di.start+t)*(AT)step); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_arange(f32, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_cvt_nop)
mag_gen_stub_arange(f16, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_arange_cvt_f16)
mag_gen_stub_arange(bf16, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_arange_cvt_bf16)
mag_gen_stub_arange(f8e4m3fn, mag_f64_t, mag_scalar_as_float64, mag_f64_t, mag_arange_cvt_f8e4m3fn)
mag_gen_stub_arange(u8, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(i8, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(u16, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(i16, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(u32, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(i32, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(u64, mag_u64_t, mag_scalar_as_uint64, mag_u64_t, mag_cvt_nop)
mag_gen_stub_arange(i64, mag_i64_t, mag_scalar_as_int64, mag_u64_t, mag_cvt_nop)

#undef mag_gen_stub_arange

#define mag_gen_stub_eye(TF) \
  static MAG_HOTPROC mag_status_t mag_eye_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_assert2(r->meta.coords.rank == 2); \
    mag_i64_t cols = r->meta.coords.shape[1]; \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, "eye", r, NULL, 0, MAG_DENSE_ITER_ROWS_ONLY, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      mag_T(TF) *pr = (mag_T(TF) *)di.ptr[0]; \
      for (mag_i64_t t=0; t < di.n; ++t) { \
        mag_i64_t i = di.start+t; \
        mag_i64_t row = i/cols; \
        pr[t] = row == i - row*cols ? (mag_dt(one, TF)) : (mag_dt(zero, TF)); \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_eye)

#undef mag_gen_stub_eye

static MAG_HOTPROC mag_status_t mag_one_hot_i64(mag_error_t *err, const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  mag_tensor_t *idx = payload->cmd->in[0];
  mag_i64_t *restrict pr = (mag_i64_t *)mag_tensor_data_ptr_mut(r);
  const mag_i64_t *restrict pidx = (const mag_i64_t *)mag_tensor_data_ptr(idx);
  mag_i64_t nc = payload->cmd->params->one_hot.num_classes;
  mag_i64_t ra, rb;
  if (!mag_cpu_thread_range(payload, idx->meta.numel, &ra, &rb)) return MAG_OK;
  mag_iter_t it;
  mag_iter_init(&it, &idx->meta.coords, NULL, 0);
  mag_i64_t step = mag_iter_inner_step(&it, 0);
  mag_iter_rows_t rows;
  mag_iter_rows_begin(&it, &rows, ra, rb);
  while (mag_iter_rows_next(&it, &rows)) {
    for (mag_i64_t t=0; t < rows.len; ++t) {
      const mag_i64_t *pcls = pidx + rows.off[0] + t*step;
      mag_bnd_chk(pcls, idx->storage->base, idx->storage->size);
      mag_i64_t cls = *pcls;
      if (mag_unlikely((mag_u64_t)cls >= (mag_u64_t)nc))
        return mag_set_error(err, MAG_ERR_BOUNDS, "one_hot: class %" PRIi64 " is out of bounds for %" PRIi64 " classes.", cls, nc);
      mag_i64_t off = (rows.start+t)*nc + cls;
      mag_bnd_chk(pr+off, r->storage->base, r->storage->size);
      pr[off] = 1;
    }
  }
  return MAG_OK;
}

