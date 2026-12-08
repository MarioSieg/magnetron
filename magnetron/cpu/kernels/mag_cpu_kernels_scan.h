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

#define mag_scan_dim_setup(x, dim_var, dim_size_var, outer_count_var, stride_x_dim_var, outer_rank_var, shape_outer_var, mult_outer_var, outer_to_full_var) \
  mag_i64_t dim_var = payload->cmd->params->cumu.dim; \
  if (dim_var < 0) dim_var += (x)->meta.coords.rank; \
  mag_assert2(dim_var >= 0 && dim_var < (x)->meta.coords.rank); \
  const mag_i64_t dim_size_var = (x)->meta.coords.shape[dim_var]; \
  if (dim_size_var <= 0) return MAG_OK; \
  mag_i64_t outer_count_var = (x)->meta.numel / dim_size_var; \
  mag_i64_t stride_x_dim_var = (x)->meta.coords.strides[dim_var]; \
  mag_i64_t outer_rank_var = (x)->meta.coords.rank - 1; \
  mag_i64_t shape_outer_var[MAG_MAX_DIMS]; \
  mag_i64_t mult_outer_var[MAG_MAX_DIMS]; \
  mag_i64_t outer_to_full_var[MAG_MAX_DIMS]; \
  { \
    mag_i64_t t = 0; \
    for (mag_i64_t d=0; d < (x)->meta.coords.rank; ++d) { \
      if (d == dim_var) continue; \
      shape_outer_var[t] = (x)->meta.coords.shape[d]; \
      outer_to_full_var[t] = d; \
      ++t; \
    } \
    for (mag_i64_t t2=0; t2 < outer_rank_var; ++t2) { \
      mag_i64_t m = 1; \
      for (mag_i64_t k2=t2+1; k2 < outer_rank_var; ++k2) m *= shape_outer_var[k2]; \
      mult_outer_var[t2] = m; \
    } \
  }

#define mag_scan_outer_offsets(row, x, r, dim, outer_rank, mult_outer, outer_to_full, off_x0, off_r0) \
  mag_i64_t base_idx[MAG_MAX_DIMS]; \
  for (mag_i64_t d=0; d < (x)->meta.coords.rank; ++d) base_idx[d] = 0; \
  mag_i64_t rtmp = row; \
  for (mag_i64_t t=0; t < outer_rank; ++t) { \
    const mag_i64_t q = (mult_outer[t] == 0) ? 0 : (rtmp / mult_outer[t]); \
    if (mult_outer[t] != 0) rtmp %= mult_outer[t]; \
    base_idx[outer_to_full[t]] = q; \
  } \
  base_idx[dim] = 0; \
  mag_i64_t off_x0 = 0; \
  mag_i64_t off_r0 = 0; \
  for (mag_i64_t d=0; d < (x)->meta.coords.rank; ++d) { \
    off_x0 += base_idx[d]*(x)->meta.coords.strides[d]; \
    off_r0 += base_idx[d]*(r)->meta.coords.strides[d]; \
  }

#define mag_scan_outer_offsets2(row, x, v, i, dim, outer_rank, mult_outer, outer_to_full, off_x0, off_v0, off_i0) \
  mag_i64_t base_idx[MAG_MAX_DIMS]; \
  for (mag_i64_t d=0; d < (x)->meta.coords.rank; ++d) base_idx[d] = 0; \
  mag_i64_t rtmp = row; \
  for (mag_i64_t t=0; t < outer_rank; ++t) { \
    const mag_i64_t q = (mult_outer[t] == 0) ? 0 : (rtmp / mult_outer[t]); \
    if (mult_outer[t] != 0) rtmp %= mult_outer[t]; \
    base_idx[outer_to_full[t]] = q; \
  } \
  base_idx[dim] = 0; \
  mag_i64_t off_x0 = 0; \
  mag_i64_t off_v0 = 0; \
  mag_i64_t off_i0 = 0; \
  for (mag_i64_t d=0; d < (x)->meta.coords.rank; ++d) { \
    off_x0 += base_idx[d]*(x)->meta.coords.strides[d]; \
    off_v0 += base_idx[d]*(v)->meta.coords.strides[d]; \
    off_i0 += base_idx[d]*(i)->meta.coords.strides[d]; \
  }

#define mag_scan_colblock_path(T, OT, ACC_T, INIT, UPD, CVT, FROM_ACC) \
    if (dim < x->meta.coords.rank-1 && mag_tensor_is_contiguous(x) && mag_tensor_is_contiguous(r)) { \
      mag_i64_t inner = 1, outer = 1; \
      for (mag_i64_t d=dim+1; d < x->meta.coords.rank; ++d) inner *= x->meta.coords.shape[d]; \
      for (mag_i64_t d=0; d < dim; ++d) outer *= x->meta.coords.shape[d]; \
      mag_i64_t work = outer*inner; \
      mag_i64_t tc_ = payload->thread_num, ti_ = payload->thread_idx; \
      mag_i64_t ch_ = (work + tc_ - 1)/tc_; \
      ch_ = (ch_ + 15)&~(mag_i64_t)15; \
      mag_i64_t wa = mag_vmin(ti_*ch_, work), wb = mag_vmin(wa + ch_, work); \
      ACC_T acc[256]; \
      for (mag_i64_t w=wa; w < wb; ) { \
        mag_i64_t o = w/inner, c0 = w - o*inner; \
        mag_i64_t cn = mag_vmin((mag_i64_t)256, mag_vmin(inner - c0, wb - w)); \
        const T *px = bx + o*dim_size*inner + c0; \
        OT *pr = br + o*dim_size*inner + c0; \
        for (mag_i64_t c=0; c < cn; ++c) acc[c] = INIT; \
        for (mag_i64_t p=0; p < dim_size; ++p) { \
          const T *xp = px + p*inner; \
          OT *rp = pr + p*inner; \
          for (mag_i64_t c=0; c < cn; ++c) { ACC_T v = CVT(xp[c]); acc[c] = UPD(acc[c], v); rp[c] = FROM_ACC(acc[c]); } \
        } \
        w += cn; \
      } \
      return MAG_OK; \
    }
#define mag_scan_rows_path(T, OT, ACC_T, INIT, UPD, CVT, FROM_ACC) \
    if (dim == x->meta.coords.rank-1 && mag_tensor_is_contiguous(x) && mag_tensor_is_contiguous(r)) { \
      mag_i64_t tc_ = payload->thread_num, ti_ = payload->thread_idx; \
      mag_i64_t ch_ = (outer_count + tc_ - 1)/tc_; \
      mag_i64_t ra_ = mag_vmin(ti_*ch_, outer_count), rb_ = mag_vmin(ra_ + ch_, outer_count); \
      mag_i64_t row = ra_; \
      for (; row+4 <= rb_; row += 4) { \
        const T *x0 = bx + row*dim_size, *x1 = x0 + dim_size, *x2 = x1 + dim_size, *x3 = x2 + dim_size; \
        OT *r0 = br + row*dim_size, *r1 = r0 + dim_size, *r2 = r1 + dim_size, *r3 = r2 + dim_size; \
        ACC_T a0 = INIT, a1 = INIT, a2 = INIT, a3 = INIT; \
        for (mag_i64_t p=0; p < dim_size; ++p) { \
          a0 = UPD(a0, (ACC_T)CVT(x0[p])); a1 = UPD(a1, (ACC_T)CVT(x1[p])); \
          a2 = UPD(a2, (ACC_T)CVT(x2[p])); a3 = UPD(a3, (ACC_T)CVT(x3[p])); \
          r0[p] = FROM_ACC(a0); r1[p] = FROM_ACC(a1); r2[p] = FROM_ACC(a2); r3[p] = FROM_ACC(a3); \
        } \
      } \
      for (; row < rb_; ++row) { \
        const T *x0 = bx + row*dim_size; \
        OT *r0 = br + row*dim_size; \
        ACC_T a0 = INIT; \
        for (mag_i64_t p=0; p < dim_size; ++p) { a0 = UPD(a0, (ACC_T)CVT(x0[p])); r0[p] = FROM_ACC(a0); } \
      } \
      return MAG_OK; \
    }
#define mag_scan_upd_add(a, v) ((a) + (v))
#define mag_scan_upd_mul(a, v) ((a) * (v))

#define mag_gen_stub_cusum(OT, TF, CVT, ACC_T, ZERO, FROM_ACC) \
  static MAG_HOTPROC mag_status_t mag_cusum_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    OT *br = (OT *)mag_tensor_data_ptr_mut(r); \
    mag_scan_dim_setup(x, dim, dim_size, outer_count, stride_x_dim, outer_rank, shape_outer, mult_outer, outer_to_full); \
    mag_scan_colblock_path(mag_T(TF), OT, ACC_T, ZERO, mag_scan_upd_add, CVT, FROM_ACC) \
    mag_scan_rows_path(mag_T(TF), OT, ACC_T, ZERO, mag_scan_upd_add, CVT, FROM_ACC) \
    mag_i64_t stride_r_dim = r->meta.coords.strides[dim]; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (outer_count + tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, outer_count); \
    for (mag_i64_t row=oa; row < ob; ++row) { \
      mag_scan_outer_offsets(row, x, r, dim, outer_rank, mult_outer, outer_to_full, off_x0, off_r0); \
      ACC_T acc = ZERO; \
      for (mag_i64_t p=0; p < dim_size; ++p) { \
        mag_i64_t off_x = off_x0 + p * stride_x_dim; \
        mag_i64_t off_r = off_r0 + p * stride_r_dim; \
        mag_bnd_chk(bx + off_x, x->storage->base, x->storage->size); \
        acc += CVT(bx[off_x]); \
        mag_bnd_chk(br + off_r, r->storage->base, r->storage->size); \
        br[off_r] = FROM_ACC(acc); \
      } \
    } \
    return MAG_OK; \
  }

mag_gen_stub_cusum(mag_f32_t, float32, mag_cvt_nop, mag_f64_t, 0.0, mag_cvt_nop)
mag_gen_stub_cusum(mag_float16_t, float16, mag_float16_to_float32, mag_f32_t, 0.0f, mag_float32_to_float16)
mag_gen_stub_cusum(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_f32_t, 0.0f, mag_float32_to_bfloat16)
mag_gen_stub_cusum(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_f32_t, 0.0f, mag_float32_to_float8_e4m3fn)
#define mag_gen_stub_cusum_int_(TF) mag_gen_stub_cusum(mag_i64_t, TF, mag_cvt_nop, mag_dt(wide, TF), 0, mag_cvt_nop)
MAG_DTYPES_INT(mag_gen_stub_cusum_int_)

#undef mag_gen_stub_cusum
#undef mag_gen_stub_cusum_int_

#define mag_gen_stub_cuprod(OT, TF, CVT, ACC_T, ONE, FROM_ACC) \
  static MAG_HOTPROC mag_status_t mag_cuprod_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    OT *br = (OT *)mag_tensor_data_ptr_mut(r); \
    mag_scan_dim_setup(x, dim, dim_size, outer_count, stride_x_dim, outer_rank, shape_outer, mult_outer, outer_to_full); \
    mag_scan_colblock_path(mag_T(TF), OT, ACC_T, ONE, mag_scan_upd_mul, CVT, FROM_ACC) \
    mag_scan_rows_path(mag_T(TF), OT, ACC_T, ONE, mag_scan_upd_mul, CVT, FROM_ACC) \
    mag_i64_t stride_r_dim = r->meta.coords.strides[dim]; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (outer_count + tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, outer_count); \
    for (mag_i64_t row=oa; row < ob; ++row) { \
      mag_scan_outer_offsets(row, x, r, dim, outer_rank, mult_outer, outer_to_full, off_x0, off_r0); \
      ACC_T acc = ONE; \
      for (mag_i64_t p=0; p < dim_size; ++p) { \
        mag_i64_t off_x = off_x0 + p * stride_x_dim; \
        mag_i64_t off_r = off_r0 + p * stride_r_dim; \
        mag_bnd_chk(bx + off_x, x->storage->base, x->storage->size); \
        acc *= CVT(bx[off_x]); \
        mag_bnd_chk(br + off_r, r->storage->base, r->storage->size); \
        br[off_r] = FROM_ACC(acc); \
      } \
    } \
    return MAG_OK; \
  }

mag_gen_stub_cuprod(mag_f32_t, float32, mag_cvt_nop, mag_f64_t, 1.0, mag_cvt_nop)
mag_gen_stub_cuprod(mag_float16_t, float16, mag_float16_to_float32, mag_f32_t, 1.0f, mag_float32_to_float16)
mag_gen_stub_cuprod(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_f32_t, 1.0f, mag_float32_to_bfloat16)
mag_gen_stub_cuprod(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_f32_t, 1.0f, mag_float32_to_float8_e4m3fn)
#define mag_gen_stub_cuprod_int_(TF) mag_gen_stub_cuprod(mag_i64_t, TF, mag_cvt_nop, mag_dt(wide, TF), 1, mag_cvt_nop)
MAG_DTYPES_INT(mag_gen_stub_cuprod_int_)

#undef mag_gen_stub_cuprod
#undef mag_gen_stub_cuprod_int_

#define mag_gen_stub_cuext(TF, CVT, NAME, IS_MAX) \
  static MAG_HOTPROC mag_status_t mag_##NAME##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_tensor_t *v = payload->cmd->out[0]; \
    mag_tensor_t *idx = payload->cmd->out[1]; \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_T(TF) *bv = (mag_T(TF) *)mag_tensor_data_ptr_mut(v); \
    mag_i64_t *bi = (mag_i64_t *)mag_tensor_data_ptr_mut(idx); \
    mag_scan_dim_setup(x, dim, dim_size, outer_count, stride_x_dim, outer_rank, shape_outer, mult_outer, outer_to_full); \
    mag_i64_t stride_v_dim = v->meta.coords.strides[dim]; \
    mag_i64_t stride_i_dim = idx->meta.coords.strides[dim]; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (outer_count + tc - 1) / tc; \
    mag_i64_t oa = ti * chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, outer_count); \
    for (mag_i64_t row=oa; row < ob; ++row) { \
      mag_scan_outer_offsets2(row, x, v, idx, dim, outer_rank, mult_outer, outer_to_full, off_x0, off_v0, off_i0); \
      mag_T(TF) best = (mag_T(TF)){0}; \
      mag_i64_t best_idx = 0; \
      for (mag_i64_t p=0; p < dim_size; ++p) { \
        const mag_i64_t off_x = off_x0 + p * stride_x_dim; \
        const mag_i64_t off_v = off_v0 + p * stride_v_dim; \
        const mag_i64_t off_i = off_i0 + p * stride_i_dim; \
        mag_bnd_chk(bx + off_x, x->storage->base, x->storage->size); \
        mag_T(TF) xv = bx[off_x]; \
        if (p == 0) { \
          best = xv; \
          best_idx = 0; \
        } else { \
          bool xnan = CVT(xv) != CVT(xv), bnan = CVT(best) != CVT(best); \
          bool better = xnan || (!bnan && (IS_MAX ? CVT(xv) >= CVT(best) : CVT(xv) <= CVT(best))); \
          if (better) { best = xv; best_idx = p; } \
        } \
        mag_bnd_chk(bv + off_v, v->storage->base, v->storage->size); \
        mag_bnd_chk(bi + off_i, idx->storage->base, idx->storage->size); \
        bv[off_v] = best; \
        bi[off_i] = best_idx; \
      } \
    } \
    return MAG_OK; \
  }

#define mag_gen_stub_cuext_f_(TF, NAME, IS_MAX) mag_gen_stub_cuext(TF, mag_dt(to_f32, TF), NAME, IS_MAX)
MAG_DTYPES_FLOAT(mag_gen_stub_cuext_f_, cumax, true)
MAG_DTYPES_INT(mag_gen_stub_cuext, mag_cvt_nop, cumax, true)

MAG_DTYPES_FLOAT(mag_gen_stub_cuext_f_, cumin, false)
MAG_DTYPES_INT(mag_gen_stub_cuext, mag_cvt_nop, cumin, false)

#undef mag_gen_stub_cuext
#undef mag_gen_stub_cuext_f_
#undef mag_scan_outer_offsets2
#undef mag_scan_outer_offsets
#undef mag_scan_dim_setup
