/*
** +---------------------------------------------------------------------+
** | (c) 2026 Mario Sieg <mario.sieg.64@gmail.com>                       |
** | Licensed under the Apache License, Version 2.0                      |
** |                                                                     |
** | Website : https://mariosieg.com                                     |
** | GitHub : https://github.com/MarioSieg                              |
** | License : https://www.apache.org/licenses/LICENSE-2.0               |
** +---------------------------------------------------------------------+
*/

#include "../mag_cpu_vectorize_plan.h"

#define mag_un_run_walk(T, ...) \
    mag_unary_vectorization_plan_t plan; \
    if (mag_unary_vectorization_plan_init(&plan, r, x)) { \
      for (mag_i64_t i=ra; i < rb; ) { \
        mag_i64_t o = i/plan.inner; \
        mag_i64_t j = i - o*plan.inner; \
        mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
        mag_i64_t rbo, xbo; \
        mag_unary_vectorization_plan_step(&plan, o, &rbo, &xbo); \
        const T *px = bx + xbo + ((plan.flags&MAG_VAX_CX) ? 0 : j); \
        T *pr = br + rbo + j; \
        __VA_ARGS__ \
        i += run; \
      } \
      return MAG_OK; \
    }

#define mag_un_strided_walk(T, ...) \
    { \
      mag_strided_plan_t sp_; \
      if (mag_strided_plan_init(&sp_, r, (const mag_tensor_t *const[1]){x}, 1)) { \
        T sbuf_[MAG_STRIDED_BUF]; \
        mag_i64_t s0_ = sp_.step[0]; \
        for (mag_i64_t i=ra; i < rb; ) { \
          mag_i64_t o = i/sp_.inner; \
          mag_i64_t j = i - o*sp_.inner; \
          mag_i64_t run = mag_vmin(sp_.inner-j, rb-i); \
          mag_i64_t rbo, ib_[3]; \
          mag_strided_plan_step(&sp_, o, &rbo, ib_); \
          const T *sx_ = bx + ib_[0] + j*s0_; \
          T *pr0_ = br + rbo + j; \
          for (mag_i64_t c=0; c < run; c += MAG_STRIDED_BUF) { \
            mag_i64_t n = mag_vmin((mag_i64_t)MAG_STRIDED_BUF, run-c); \
            T *pr = pr0_ + c; \
            const T *sxc_ = sx_ + c*s0_; \
            __VA_ARGS__ \
          } \
          i += run; \
        } \
        return MAG_OK; \
      } \
    }

#define mag_un_exec_impl_copy(T) \
    mag_un_run_walk(T, \
      if (plan.flags&MAG_VAX_CX) { T v = *px; for (mag_i64_t t=0; t < run; ++t) pr[t] = v; } \
      else memcpy(pr, px, (size_t)run*sizeof(T)); \
    ) \
    mag_un_strided_walk(T, (void)sbuf_; mag_strided_gather(T, pr, sxc_, s0_, n);)

#define mag_un_exec_impl(T, F) \
    mag_un_run_walk(T, \
      if (plan.flags&MAG_VAX_CX) { T v = F(*px); for (mag_i64_t t=0; t < run; ++t) pr[t] = v; } \
      else for (mag_i64_t t=0; t < run; ++t) pr[t] = F(px[t]); \
    ) \
    mag_un_strided_walk(T, mag_strided_gather(T, sbuf_, sxc_, s0_, n); for (mag_i64_t t=0; t < n; ++t) pr[t] = F(sbuf_[t]);)

#define mag_un_exec_impl_simd(T, LOAD, STORE, VF, F) \
    mag_un_run_walk(T, \
      if (plan.flags&MAG_VAX_CX) { T v = F(*px); for (mag_i64_t t=0; t < run; ++t) pr[t] = v; } \
      else { \
        mag_i64_t t = 0; \
        for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(px+t))); \
        if (t < run) STORE##_tail(pr+t, VF(LOAD##_tail(px+t, run-t)), run-t); \
      } \
    ) \
    mag_un_strided_walk(T, \
      mag_strided_gather(T, sbuf_, sxc_, s0_, n); \
      mag_i64_t t = 0; \
      for (; t+MAG_VF32_LANES <= n; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(sbuf_+t))); \
      if (t < n) STORE##_tail(pr+t, VF(LOAD##_tail(sbuf_+t, n-t)), n-t); \
    )


#define MAG_UN_TILE 32

#define mag_tile_gather(T, dst, base, sA, sB, an, bn, TILE) \
    if ((sA) == 1 || (sB) != 1) { for (mag_i64_t tb=0; tb < (bn); ++tb) { const T *c = (base) + tb*(sB); for (mag_i64_t ta=0; ta < (an); ++ta) (dst)[tb*(TILE)+ta] = c[ta*(sA)]; } } \
    else { for (mag_i64_t ta=0; ta < (an); ++ta) { const T *c = (base) + ta*(sA); for (mag_i64_t tb=0; tb < (bn); ++tb) (dst)[tb*(TILE)+ta] = c[tb]; } }

#define mag_tile_scatter(RT, src, base, sA, sB, an, bn, TILE) \
    if ((sA) == 1 || (sB) != 1) { for (mag_i64_t tb=0; tb < (bn); ++tb) { RT *o = (base) + tb*(sB); const RT *c = (src) + tb*(TILE); for (mag_i64_t ta=0; ta < (an); ++ta) o[ta*(sA)] = c[ta]; } } \
    else { for (mag_i64_t ta=0; ta < (an); ++ta) { RT *o = (base) + ta*(sA); for (mag_i64_t tb=0; tb < (bn); ++tb) o[tb] = (src)[tb*(TILE)+ta]; } }

#define mag_un_tiled_impl(T, ...) \
    if (r->meta.coords.rank >= 2 && x->meta.coords.rank <= r->meta.coords.rank) { \
      mag_i64_t rank = r->meta.coords.rank; \
      mag_i64_t dx = rank - x->meta.coords.rank; \
      const mag_i64_t *rs = r->meta.coords.shape; \
      mag_i64_t rt[MAG_MAX_DIMS], xt[MAG_MAX_DIMS]; \
      bool ok = true; \
      for (mag_i64_t d=0; d < rank; ++d) { \
        mag_i64_t xsd = d < dx ? 1 : x->meta.coords.shape[d-dx]; \
        rt[d] = rs[d] == 1 ? 0 : r->meta.coords.strides[d]; \
        xt[d] = d < dx || xsd == 1 ? 0 : x->meta.coords.strides[d-dx]; \
        if (xsd != 1 && xsd != rs[d]) ok = false; \
      } \
      mag_tile_plan_t tp; \
      if (ok && mag_tile_plan_init(&tp, r, rt, xt, NULL, MAG_UN_TILE)) { \
        T tile[MAG_UN_TILE*MAG_UN_TILE]; \
        mag_i64_t org[MAG_MAX_DIMS]; \
        for (mag_i64_t tile_i=0; tile_i < tp.ntiles; ++tile_i) { \
          mag_tile_plan_origin(&tp, tile_i, org); \
          mag_i64_t first = 0, ro = 0, xo = 0; \
          for (mag_i64_t k=0; k < rank; ++k) { first += org[k]*tp.cstr[k]; ro += org[k]*rt[k]; xo += org[k]*xt[k]; } \
          if (first >= rb) break; \
          if (first < ra) continue; \
          mag_i64_t an = mag_vmin(MAG_UN_TILE, rs[tp.a]-org[tp.a]), bn = mag_vmin(MAG_UN_TILE, rs[tp.b]-org[tp.b]); \
          mag_tile_gather(T, tile, bx + xo, xt[tp.a], xt[tp.b], an, bn, MAG_UN_TILE) \
          __VA_ARGS__ \
          mag_tile_scatter(T, tile, br + ro, rt[tp.a], rt[tp.b], an, bn, MAG_UN_TILE) \
        } \
        return MAG_OK; \
      } \
    }

#define mag_un_tiled(T, F) \
    mag_un_tiled_impl(T, \
      for (mag_i64_t tb=0; tb < bn; ++tb) { T *tr = tile + tb*MAG_UN_TILE; for (mag_i64_t ta=0; ta < an; ++ta) tr[ta] = F(tr[ta]); } \
    )
#define mag_un_tiled_simd(T, ld, st, VF, F) \
    mag_un_tiled_impl(T, \
      for (mag_i64_t tb=0; tb < bn; ++tb) { \
        T *tr = tile + tb*MAG_UN_TILE; \
        mag_i64_t ta = 0; \
        for (; ta+MAG_VF32_LANES <= an; ta += MAG_VF32_LANES) st(tr+ta, VF(ld(tr+ta))); \
        if (ta < an) st##_tail(tr+ta, VF(ld##_tail(tr+ta, an-ta)), an-ta); \
      } \
    )

#define mag_gen_stub_clone(TF) \
  static MAG_HOTPROC mag_status_t mag_clone_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { \
      memcpy(br+ra, bx+ra, (rb-ra)*sizeof(mag_T(TF))); \
      return MAG_OK; \
    } \
    mag_un_exec_impl_copy(mag_T(TF)) \
    mag_un_tiled_impl(mag_T(TF), ;) \
    mag_coords_iter_t cr, cx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri, xi; \
      mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = bx[xi]; \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_clone)

#undef mag_gen_stub_clone


#define mag_unary_libm_ops(X) \
  X(log, log, mag_vf32_log) \
  X(log10, log10, mag_vf32_log10) \
  X(log1p, log1p, mag_vf32_log1p) \
  X(log2, log2, mag_vf32_log2) \
  X(sqrt, sqrt, mag_vf32_sqrt) \
  X(sin, sin, mag_vf32_sin) \
  X(cos, cos, mag_vf32_cos) \
  X(tan, tan, mag_vf32_tan) \
  X(sinh, sinh, mag_vf32_sinh) \
  X(cosh, cosh, mag_vf32_cosh) \
  X(tanh, tanh, mag_vf32_tanh) \
  X(asin, asin, mag_vf32_asin) \
  X(acos, acos, mag_vf32_acos) \
  X(atan, atan, mag_vf32_atan) \
  X(asinh, asinh, mag_vf32_asinh) \
  X(acosh, acosh, mag_vf32_acosh) \
  X(atanh, atanh, mag_vf32_atanh) \
  X(erf, erf, mag_vf32_erf) \
  X(erfc, erfc, mag_vf32_erfc) \
  X(exp, exp, mag_vf32_exp) \
  X(exp2, exp2, mag_vf32_exp2) \
  X(expm1, expm1, mag_vf32_expm1) \
  X(floor, floor, mag_vf32_floor) \
  X(ceil, ceil, mag_vf32_ceil) \
  X(round, rint, mag_vf32_rint) \
  X(trunc, trunc, mag_vf32_trunc)

#define mag_unary_custom_ops(X) \
  X(sgn, mag_vf32_sgn) \
  X(sqr, mag_vf32_sqr) \
  X(rcp, mag_vf32_rcp_exact) \
  X(rsqrt, mag_vf32_rsqrt_exact) \
  X(step, mag_vf32_step) \
  X(sigmoid, mag_vf32_sigmoid) \
  X(hard_sigmoid, mag_vf32_hard_sigmoid) \
  X(silu, mag_vf32_silu) \
  X(softplus, mag_vf32_softplus) \
  X(relu, mag_vf32_relu) \
  X(gelu, mag_vf32_gelu) \
  X(gelu_approx, mag_vf32_gelu_approx)

#define mag_def_libm_f32(name, fn, VF) static MAG_AINLINE mag_f32_t mag_fn_##name##_f32(mag_f32_t x) { return fn##f(x); }
mag_unary_libm_ops(mag_def_libm_f32)
#undef mag_def_libm_f32

static MAG_AINLINE mag_f32_t mag_fn_abs_f32(mag_f32_t x) { return fabsf(x); }
static MAG_AINLINE mag_f32_t mag_fn_sgn_f32(mag_f32_t x) { return x > 0.f ? 1.f : x < 0.f ? -1.f : 0.f; }
static MAG_AINLINE mag_f32_t mag_fn_neg_f32(mag_f32_t x) { return -x; }
static MAG_AINLINE mag_f32_t mag_fn_sqr_f32(mag_f32_t x) { return x*x; }
static MAG_AINLINE mag_f32_t mag_fn_rcp_f32(mag_f32_t x) { return 1.f/x; }
static MAG_AINLINE mag_f32_t mag_fn_rsqrt_f32(mag_f32_t x) { return 1.f/sqrtf(x); }
static MAG_AINLINE mag_f32_t mag_fn_step_f32(mag_f32_t x) { return x > 0.f ? 1.f : 0.f; }
static MAG_AINLINE mag_f32_t mag_fn_sigmoid_f32(mag_f32_t x) { mag_f32_t e = expf(-fabsf(x)), r = 1.f/(1.f+e); return x < 0.f ? e*r : r; }
static MAG_AINLINE mag_f32_t mag_fn_hard_sigmoid_f32(mag_f32_t x) { mag_f32_t y = (x+3.f)*(1.f/6.f); return y < 0.f ? 0.f : y > 1.f ? 1.f : y; }
static MAG_AINLINE mag_f32_t mag_fn_silu_f32(mag_f32_t x) { return x*mag_fn_sigmoid_f32(x); }
static MAG_AINLINE mag_f32_t mag_fn_softplus_f32(mag_f32_t x) { return (x > 0.f ? x : 0.f) + log1pf(expf(-fabsf(x))); }
static MAG_AINLINE mag_f32_t mag_fn_relu_f32(mag_f32_t x) { return x < 0.f ? 0.f : x; }
static MAG_AINLINE mag_f32_t mag_fn_gelu_f32(mag_f32_t x) { return .5f*x*(1.f+erff(x*MAG_INVSQRT2)); }
static MAG_AINLINE mag_f32_t mag_fn_gelu_approx_f32(mag_f32_t x) { return .5f*x*(1.f+tanhf(MAG_SQRT2OVERPI*(x+MAG_GELU_COEFF*x*x*x))); }

#define mag_def_lp_libm_(name, fn, VF) MAG_DEF_FLOAT_LP_FN1(name)
#define mag_def_lp_custom_(name, VF) MAG_DEF_FLOAT_LP_FN1(name)
mag_unary_libm_ops(mag_def_lp_libm_)
mag_unary_custom_ops(mag_def_lp_custom_)
#undef mag_def_lp_libm_
#undef mag_def_lp_custom_
static MAG_AINLINE mag_float16_t mag_fn_abs_f16(mag_float16_t x) { x.bits &= 0x7fff; return x; }
static MAG_AINLINE mag_bfloat16_t mag_fn_abs_bf16(mag_bfloat16_t x) { x.bits &= 0x7fff; return x; }
static MAG_AINLINE mag_float8_e4m3fn_t mag_fn_abs_f8_e4m3fn(mag_float8_e4m3fn_t x) { x.bits &= 0x7f; return x; }
static MAG_AINLINE mag_float16_t mag_fn_neg_f16(mag_float16_t x) { x.bits ^= 0x8000; return x; }
static MAG_AINLINE mag_bfloat16_t mag_fn_neg_bf16(mag_bfloat16_t x) { x.bits ^= 0x8000; return x; }
static MAG_AINLINE mag_float8_e4m3fn_t mag_fn_neg_f8_e4m3fn(mag_float8_e4m3fn_t x) { x.bits ^= 0x80; return x; }

#define mag_fn_abs_int(x) ((x) < 0 ? -(x) : (x))
#define mag_fn_sgn_int(x) ((x) > 0 ? 1 : (x) < 0 ? -1 : 0)
#define mag_fn_neg_int(x) (-(x))
#define mag_fn_not_int(x) (~(x))
#define mag_fn_not_bool(x) (!(x))
#define mag_fn_sqr_int(x) ((x)*(x))

#define mag_ivdep_int MAG_IVDEP
#define mag_ivdep_bool MAG_IVDEP
#define mag_ivdep_i
#define mag_ivdep_u
#define mag_ivdep_f32
#define mag_ivdep_f16
#define mag_ivdep_bf16
#define mag_ivdep_f8_e4m3fn
#define mag_gen_unary_scalar(TF, name, suffix) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { \
      mag_ivdep_##suffix for (mag_i64_t i=ra; i < rb; ++i) \
        br[i] = mag_fn_##name##_##suffix(bx[i]); \
      return MAG_OK; \
    } \
    mag_un_exec_impl(mag_T(TF), mag_fn_##name##_##suffix) \
    mag_un_tiled(mag_T(TF), mag_fn_##name##_##suffix) \
    mag_coords_iter_t cr, cx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri, xi; \
      mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi]); \
    } \
    return MAG_OK; \
  }

#define mag_gen_unary_simd(TF, suffix, ld, st, name, VF) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { \
      mag_i64_t i = ra; \
      for (; i+2*MAG_VF32_LANES <= rb; i += 2*MAG_VF32_LANES) { \
        mag_vf32_t v0 = ld(bx+i), v1 = ld(bx+i+MAG_VF32_LANES); \
        v0 = VF(v0); \
        v1 = VF(v1); \
        st(br+i, v0); \
        st(br+i+MAG_VF32_LANES, v1); \
      } \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) { \
        mag_vf32_t v = ld(bx+i); \
        v = VF(v); \
        st(br+i, v); \
      } \
      if (i < rb) st##_tail(br+i, VF(ld##_tail(bx+i, rb-i)), rb-i); \
      return MAG_OK; \
    } \
    mag_un_exec_impl_simd(mag_T(TF), ld, st, VF, mag_fn_##name##_##suffix) \
    mag_un_tiled_simd(mag_T(TF), ld, st, VF, mag_fn_##name##_##suffix) \
    mag_coords_iter_t cr, cx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri, xi; \
      mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi]); \
    } \
    return MAG_OK; \
  }

static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f32(const mag_f32_t *p) { return mag_vf32_loadu(p); }
static MAG_AINLINE void mag_vf32_storeu_f32(mag_f32_t *p, mag_vf32_t v) { mag_vf32_storeu(p, v);}

static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f32_tail(const mag_f32_t *p, mag_i64_t n) { return mag_vf32_loadu_masked(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_f32_tail(mag_f32_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked(p, v, (mag_i32_t)n); }
static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f16_tail(const mag_float16_t *p, mag_i64_t n) { return mag_vf32_loadu_masked_f16(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_f16_tail(mag_float16_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked_f16(p, v, (mag_i32_t)n); }
static MAG_AINLINE mag_vf32_t mag_vf32_loadu_bf16_tail(const mag_bfloat16_t *p, mag_i64_t n) { return mag_vf32_loadu_masked_bf16(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_bf16_tail(mag_bfloat16_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked_bf16(p, v, (mag_i32_t)n); }
static MAG_AINLINE mag_vf32_t mag_vf32_loadu_float8_e4m3fn_tail(const mag_float8_e4m3fn_t *p, mag_i64_t n) { return mag_vf32_loadu_masked_float8_e4m3fn(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_float8_e4m3fn_tail(mag_float8_e4m3fn_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked_float8_e4m3fn(p, v, (mag_i32_t)n); }


#define mag_gen_unary_lp_(TF, name) mag_dt_call(mag_gen_unary_scalar, TF, name, mag_dt(sfx, TF))
#define mag_gen_unary_simd_dt_(TF, name, VF) mag_dt_call(mag_gen_unary_simd, TF, mag_dt(sfx, TF), mag_dt(vld, TF), mag_dt(vst, TF), name, VF)
#define mag_gen_unary_libm_(name, fn, VF) MAG_DTYPES_FLOAT(mag_gen_unary_simd_dt_, name, VF)
#define mag_gen_unary_custom_(name, VF) MAG_DTYPES_FLOAT(mag_gen_unary_simd_dt_, name, VF)

mag_unary_libm_ops(mag_gen_unary_libm_)
mag_unary_custom_ops(mag_gen_unary_custom_)
mag_gen_unary_simd_dt_(float32, abs, mag_vf32_abs)
MAG_DTYPES_FLOAT_LP(mag_gen_unary_lp_, abs)
mag_gen_unary_simd_dt_(float32, neg, mag_vf32_neg)
MAG_DTYPES_FLOAT_LP(mag_gen_unary_lp_, neg)

#define mag_gen_int_unary(name) MAG_DTYPES_INT(mag_gen_unary_scalar, name, int)

mag_gen_int_unary(abs)
mag_gen_int_unary(sgn)
mag_gen_int_unary(neg)
mag_gen_int_unary(not)
mag_gen_unary_scalar(bool, not, bool)
mag_gen_int_unary(sqr)

#undef mag_gen_int_unary
#undef mag_gen_unary_simd_dt_
#undef mag_gen_unary_libm_
#undef mag_gen_unary_custom_
#undef mag_gen_unary_lp_
#undef mag_unary_libm_ops
#undef mag_unary_custom_ops
#undef mag_gen_unary_scalar
#undef mag_gen_unary_simd
#undef mag_un_run_walk
#undef mag_un_exec_impl_copy
#undef mag_un_strided_walk
#undef mag_un_tiled
#undef mag_un_tiled_simd
#undef mag_un_tiled_impl
#undef mag_tile_gather
#undef mag_tile_scatter
#undef MAG_UN_TILE
#undef mag_un_exec_impl
#undef mag_un_exec_impl_simd
#undef mag_fn_abs_int
#undef mag_fn_sgn_int
#undef mag_fn_neg_int
#undef mag_fn_not_int
#undef mag_fn_not_bool
#undef mag_fn_sqr_int
