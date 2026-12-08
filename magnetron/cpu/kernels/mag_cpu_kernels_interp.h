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

#include <core/mag_interp_plan.h>

static void *mag_interp_arena_alloc(void *ud, size_t nb) {
  (void)ud;
  return mag_scratch_arena_alloc(&mag_tls_arena, nb);
}

#define mag_interp_cvt_i2f(x) ((mag_f32_t)(x))
#define mag_interp_cvt_f2u8(x) ((mag_u8_t)(x))
#define mag_interp_cvt_f2i8(x) ((mag_i8_t)(x))
#define mag_interp_cvt_f2u16(x) ((mag_u16_t)(x))
#define mag_interp_cvt_f2i16(x) ((mag_i16_t)(x))
#define mag_interp_cvt_f2u32(x) ((mag_u32_t)(x))
#define mag_interp_cvt_f2i32(x) ((mag_i32_t)(x))
#define mag_interp_cvt_f2u64(x) ((mag_u64_t)(x))
#define mag_interp_cvt_f2i64(x) ((mag_i64_t)(x))

#define mag_gen_stub_interp(TF, CVT, RCVT, NAME, TRANSPOSED) \
  static MAG_HOTPROC mag_status_t NAME##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    if (mag_unlikely(r->meta.numel == 0)) return MAG_OK; \
    const mag_tensor_t *small = TRANSPOSED ? r : x; \
    const mag_tensor_t *big = TRANSPOSED ? x : r; \
    size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
    mag_interp_plan_t plan; \
    if (mag_unlikely(!mag_interp_plan_build(&plan, payload->cmd->params, small->meta.coords.shape, big->meta.coords.shape, small->meta.coords.rank, TRANSPOSED, &mag_interp_arena_alloc, NULL))) { \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return mag_set_error(err, MAG_ERR_OOM, "interpolate: failed to allocate resampling plan."); \
    } \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_interp_axis_t *a0 = plan.axes; \
    const mag_interp_axis_t *a1 = plan.axes+1; \
    const mag_interp_axis_t *a2 = plan.axes+2; \
    mag_i64_t I1 = a1->in, I2 = a2->in, I0 = a0->in; \
    mag_i64_t O1 = a1->out, O2 = a2->out, O0 = a0->out; \
    mag_i64_t rows = plan.planes*O0*O1; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (rows + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, rows); \
    bool copy = !TRANSPOSED && mag_interp_mode_is_nearest((mag_interp_mode_t)payload->cmd->params->interp.mode); \
    mag_f32_t *vrow = !TRANSPOSED && !copy && ra < rb ? (mag_f32_t *)mag_scratch_arena_alloc(&mag_tls_arena, (size_t)I2*sizeof(mag_f32_t)) : NULL; \
    bool uni2 = true; \
    for (mag_i64_t o2=0; o2 < O2 && uni2; ++o2) uni2 = a2->ntaps[o2] == a2->max_taps; \
    for (mag_i64_t row=ra; row < rb; ++row) { \
      mag_i64_t tmp = row; \
      mag_i64_t o1 = tmp % O1; tmp /= O1; \
      mag_i64_t o0 = tmp % O0; tmp /= O0; \
      mag_i64_t plane = tmp; \
      mag_T(TF) *rrow = br + row*O2; \
      if (copy) { \
        const mag_T(TF) *xrow = bx + ((plane*I0 + a0->idx[o0])*I1 + a1->idx[o1])*I2; \
        const mag_i64_t *i2 = a2->idx; \
        if (I2 == O2 && a2->max_taps == 1 && i2[0] == 0 && i2[O2-1] == O2-1) memcpy(rrow, xrow, (size_t)O2*sizeof(mag_T(TF))); \
        else for (mag_i64_t o2=0; o2 < O2; ++o2) rrow[o2] = xrow[i2[o2*a2->max_taps]]; \
        continue; \
      } \
      mag_i64_t n0 = a0->ntaps[o0], n1 = a1->ntaps[o1]; \
      const mag_i64_t *i0 = a0->idx + o0*a0->max_taps; \
      const mag_i64_t *i1 = a1->idx + o1*a1->max_taps; \
      const mag_f32_t *w0 = a0->w + o0*a0->max_taps; \
      const mag_f32_t *w1 = a1->w + o1*a1->max_taps; \
      if (vrow) { \
        bool first = true; \
        for (mag_i64_t k0=0; k0 < n0; ++k0) { \
          for (mag_i64_t k1=0; k1 < n1; ++k1) { \
            mag_f32_t ww = w0[k0]*w1[k1]; \
            const mag_T(TF) *xrow = bx + ((plane*I0 + i0[k0])*I1 + i1[k1])*I2; \
            if (first) { for (mag_i64_t i=0; i < I2; ++i) vrow[i] = ww*CVT(xrow[i]); first = false; } \
            else for (mag_i64_t i=0; i < I2; ++i) vrow[i] += ww*CVT(xrow[i]); \
          } \
        } \
        if (first) memset(vrow, 0, (size_t)I2*sizeof(mag_f32_t)); \
        mag_i64_t mt = a2->max_taps; \
        if (uni2 && mt == 2) { \
          const mag_i64_t *ix = a2->idx; const mag_f32_t *wx = a2->w; \
          for (mag_i64_t o2=0; o2 < O2; ++o2) rrow[o2] = RCVT(wx[2*o2]*vrow[ix[2*o2]] + wx[2*o2+1]*vrow[ix[2*o2+1]]); \
          continue; \
        } \
        if (uni2 && mt == 4) { \
          const mag_i64_t *ix = a2->idx; const mag_f32_t *wx = a2->w; \
          for (mag_i64_t o2=0; o2 < O2; ++o2) { \
            const mag_i64_t *q = ix + 4*o2; const mag_f32_t *u = wx + 4*o2; \
            rrow[o2] = RCVT(u[0]*vrow[q[0]] + u[1]*vrow[q[1]] + u[2]*vrow[q[2]] + u[3]*vrow[q[3]]); \
          } \
          continue; \
        } \
        for (mag_i64_t o2=0; o2 < O2; ++o2) { \
          mag_i64_t n2 = a2->ntaps[o2]; \
          const mag_i64_t *i2 = a2->idx + o2*mt; \
          const mag_f32_t *w2 = a2->w + o2*mt; \
          mag_f32_t acc = .0f; \
          for (mag_i64_t k2=0; k2 < n2; ++k2) acc += w2[k2]*vrow[i2[k2]]; \
          rrow[o2] = RCVT(acc); \
        } \
        continue; \
      } \
      for (mag_i64_t o2=0; o2 < O2; ++o2) { \
        mag_i64_t n2 = a2->ntaps[o2]; \
        const mag_i64_t *i2 = a2->idx + o2*a2->max_taps; \
        const mag_f32_t *w2 = a2->w + o2*a2->max_taps; \
        mag_f32_t acc = .0f; \
        for (mag_i64_t k0=0; k0 < n0; ++k0) { \
          for (mag_i64_t k1=0; k1 < n1; ++k1) { \
            mag_f32_t ww = w0[k0]*w1[k1]; \
            const mag_T(TF) *xrow = bx + ((plane*I0 + i0[k0])*I1 + i1[k1])*I2; \
            for (mag_i64_t k2=0; k2 < n2; ++k2) acc += ww*w2[k2]*CVT(xrow[i2[k2]]); \
          } \
        } \
        rrow[o2] = RCVT(acc); \
      } \
    } \
    mag_scratch_arena_reset(&mag_tls_arena, mark); \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT_CVT(mag_gen_stub_interp, mag_interpolate, false)
mag_gen_stub_interp(uint8, mag_interp_cvt_i2f, mag_interp_cvt_f2u8, mag_interpolate, false)
mag_gen_stub_interp(int8, mag_interp_cvt_i2f, mag_interp_cvt_f2i8, mag_interpolate, false)
mag_gen_stub_interp(uint16, mag_interp_cvt_i2f, mag_interp_cvt_f2u16, mag_interpolate, false)
mag_gen_stub_interp(int16, mag_interp_cvt_i2f, mag_interp_cvt_f2i16, mag_interpolate, false)
mag_gen_stub_interp(uint32, mag_interp_cvt_i2f, mag_interp_cvt_f2u32, mag_interpolate, false)
mag_gen_stub_interp(int32, mag_interp_cvt_i2f, mag_interp_cvt_f2i32, mag_interpolate, false)
mag_gen_stub_interp(uint64, mag_interp_cvt_i2f, mag_interp_cvt_f2u64, mag_interpolate, false)
mag_gen_stub_interp(int64, mag_interp_cvt_i2f, mag_interp_cvt_f2i64, mag_interpolate, false)

MAG_DTYPES_FLOAT_CVT(mag_gen_stub_interp, mag_interpolate_back, true)

#undef mag_gen_stub_interp
