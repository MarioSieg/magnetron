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
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, xbo; \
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
        int64_t s0_ = sp_.step[0]; \
        for (int64_t i=ra; i < rb; ) { \
          int64_t o = i/sp_.inner; \
          int64_t j = i - o*sp_.inner; \
          int64_t run = mag_vmin(sp_.inner-j, rb-i); \
          int64_t rbo, ib_[3]; \
          mag_strided_plan_step(&sp_, o, &rbo, ib_); \
          const T *sx_ = bx + ib_[0] + j*s0_; \
          T *pr0_ = br + rbo + j; \
          for (int64_t c=0; c < run; c += MAG_STRIDED_BUF) { \
            int64_t n = mag_vmin((int64_t)MAG_STRIDED_BUF, run-c); \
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
      if (plan.flags&MAG_VAX_CX) { T v = *px; for (int64_t t=0; t < run; ++t) pr[t] = v; } \
      else memcpy(pr, px, (size_t)run*sizeof(T)); \
    ) \
    mag_un_strided_walk(T, (void)sbuf_; mag_strided_gather(T, pr, sxc_, s0_, n);)
#define mag_un_exec_impl(T, F) \
    mag_un_run_walk(T, \
      if (plan.flags&MAG_VAX_CX) { T v = F(*px); for (int64_t t=0; t < run; ++t) pr[t] = v; } \
      else for (int64_t t=0; t < run; ++t) pr[t] = F(px[t]); \
    ) \
    mag_un_strided_walk(T, mag_strided_gather(T, sbuf_, sxc_, s0_, n); for (int64_t t=0; t < n; ++t) pr[t] = F(sbuf_[t]);)

#define mag_un_exec_impl_simd(T, LOAD, STORE, VF, F) \
    mag_un_run_walk(T, \
      if (plan.flags&MAG_VAX_CX) { T v = F(*px); for (int64_t t=0; t < run; ++t) pr[t] = v; } \
      else { \
        int64_t t = 0; \
        for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(px+t))); \
        for (; t < run; ++t) pr[t] = F(px[t]); \
      } \
    ) \
    mag_un_strided_walk(T, \
      mag_strided_gather(T, sbuf_, sxc_, s0_, n); \
      int64_t t = 0; \
      for (; t+MAG_VF32_LANES <= n; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(sbuf_+t))); \
      for (; t < n; ++t) pr[t] = F(sbuf_[t]); \
    )


#define MAG_UN_TILE 32
#define mag_un_id(x) (x)

#define mag_tile_gather(T, dst, base, sA, sB, an, bn, TILE) \
    if ((sA) == 1 || (sB) != 1) { for (int64_t tb=0; tb < (bn); ++tb) { const T *c = (base) + tb*(sB); for (int64_t ta=0; ta < (an); ++ta) (dst)[tb*(TILE)+ta] = c[ta*(sA)]; } } \
    else { for (int64_t ta=0; ta < (an); ++ta) { const T *c = (base) + ta*(sA); for (int64_t tb=0; tb < (bn); ++tb) (dst)[tb*(TILE)+ta] = c[tb]; } }

#define mag_tile_scatter(RT, src, base, sA, sB, an, bn, TILE) \
    if ((sA) == 1 || (sB) != 1) { for (int64_t tb=0; tb < (bn); ++tb) { RT *o = (base) + tb*(sB); const RT *c = (src) + tb*(TILE); for (int64_t ta=0; ta < (an); ++ta) o[ta*(sA)] = c[ta]; } } \
    else { for (int64_t ta=0; ta < (an); ++ta) { RT *o = (base) + ta*(sA); for (int64_t tb=0; tb < (bn); ++tb) o[tb] = (src)[tb*(TILE)+ta]; } }

#define mag_un_tiled_impl(T, ...) \
    if (r->meta.coords.rank >= 2 && x->meta.coords.rank <= r->meta.coords.rank) { \
      int64_t rank = r->meta.coords.rank; \
      int64_t dx = rank - x->meta.coords.rank; \
      const int64_t *rs = r->meta.coords.shape; \
      int64_t rt[MAG_MAX_DIMS], xt[MAG_MAX_DIMS]; \
      bool ok = true; \
      for (int64_t d=0; d < rank; ++d) { \
        int64_t xsd = d < dx ? 1 : x->meta.coords.shape[d-dx]; \
        rt[d] = rs[d] == 1 ? 0 : r->meta.coords.strides[d]; \
        xt[d] = d < dx || xsd == 1 ? 0 : x->meta.coords.strides[d-dx]; \
        if (xsd != 1 && xsd != rs[d]) ok = false; \
      } \
      mag_tile_plan_t tp; \
      if (ok && mag_tile_plan_init(&tp, r, rt, xt, NULL, MAG_UN_TILE)) { \
        T tile[MAG_UN_TILE*MAG_UN_TILE]; \
        int64_t org[MAG_MAX_DIMS]; \
        for (int64_t tile_i=0; tile_i < tp.ntiles; ++tile_i) { \
          mag_tile_plan_origin(&tp, tile_i, org); \
          int64_t first = 0, ro = 0, xo = 0; \
          for (int64_t k=0; k < rank; ++k) { first += org[k]*tp.cstr[k]; ro += org[k]*rt[k]; xo += org[k]*xt[k]; } \
          if (first >= rb) break; \
          if (first < ra) continue; \
          int64_t an = mag_vmin(MAG_UN_TILE, rs[tp.a]-org[tp.a]), bn = mag_vmin(MAG_UN_TILE, rs[tp.b]-org[tp.b]); \
          mag_tile_gather(T, tile, bx + xo, xt[tp.a], xt[tp.b], an, bn, MAG_UN_TILE) \
          __VA_ARGS__ \
          mag_tile_scatter(T, tile, br + ro, rt[tp.a], rt[tp.b], an, bn, MAG_UN_TILE) \
        } \
        return MAG_OK; \
      } \
    }

#define mag_un_tiled(T, F) \
    mag_un_tiled_impl(T, \
      for (int64_t tb=0; tb < bn; ++tb) { T *tr = tile + tb*MAG_UN_TILE; for (int64_t ta=0; ta < an; ++ta) tr[ta] = F(tr[ta]); } \
    )
#define mag_un_tiled_simd(T, ld, st, VF, F) \
    mag_un_tiled_impl(T, \
      for (int64_t tb=0; tb < bn; ++tb) { \
        T *tr = tile + tb*MAG_UN_TILE; \
        int64_t ta = 0; \
        for (; ta+MAG_VF32_LANES <= an; ta += MAG_VF32_LANES) st(tr+ta, VF(ld(tr+ta))); \
        for (; ta < an; ++ta) tr[ta] = F(tr[ta]); \
      } \
    )

#define mag_gen_stub_clone(T, TF) \
  static MAG_HOTPROC mag_status_t mag_clone_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { \
      memcpy(br+ra, bx+ra, (rb-ra)*sizeof(T)); \
      return MAG_OK; \
    } \
    mag_un_exec_impl_copy(T) \
    mag_un_tiled_impl(T, ;) \
    mag_coords_iter_t cr, cx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, xi; \
      mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = bx[xi]; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_clone(float, float32)
mag_gen_stub_clone(mag_float16_t, float16)
mag_gen_stub_clone(mag_bfloat16_t, bfloat16)
mag_gen_stub_clone(mag_float8_e4m3fn_t, float8_e4m3fn)
mag_gen_stub_clone(uint8_t, uint8)
mag_gen_stub_clone(int8_t, int8)
mag_gen_stub_clone(uint16_t, uint16)
mag_gen_stub_clone(int16_t, int16)
mag_gen_stub_clone(uint32_t, uint32)
mag_gen_stub_clone(int32_t, int32)
mag_gen_stub_clone(uint64_t, uint64)
mag_gen_stub_clone(int64_t, int64)

#undef mag_gen_stub_clone

#define mag_def_libm_f32(name, fn) static MAG_AINLINE float mag_fn_##name##_f32(float x) { return fn##f(x); }

mag_def_libm_f32(log, log)
mag_def_libm_f32(log10, log10)
mag_def_libm_f32(log1p, log1p)
mag_def_libm_f32(log2, log2)
mag_def_libm_f32(sqrt, sqrt)
mag_def_libm_f32(sin, sin)
mag_def_libm_f32(cos, cos)
mag_def_libm_f32(tan, tan)
mag_def_libm_f32(sinh, sinh)
mag_def_libm_f32(cosh, cosh)
mag_def_libm_f32(tanh, tanh)
mag_def_libm_f32(asin, asin)
mag_def_libm_f32(acos, acos)
mag_def_libm_f32(atan, atan)
mag_def_libm_f32(asinh, asinh)
mag_def_libm_f32(acosh, acosh)
mag_def_libm_f32(atanh, atanh)
mag_def_libm_f32(erf, erf)
mag_def_libm_f32(erfc, erfc)
mag_def_libm_f32(exp, exp)
mag_def_libm_f32(exp2, exp2)
mag_def_libm_f32(expm1, expm1)
mag_def_libm_f32(floor, floor)
mag_def_libm_f32(ceil, ceil)
mag_def_libm_f32(round, rint)
mag_def_libm_f32(trunc, trunc)

#undef mag_def_libm_f32

static MAG_AINLINE float mag_fn_abs_f32(float x) { return fabsf(x); }
static MAG_AINLINE float mag_fn_sgn_f32(float x) { return x > 0.f ? 1.f : x < 0.f ? -1.f : 0.f; }
static MAG_AINLINE float mag_fn_neg_f32(float x) { return -x; }
static MAG_AINLINE float mag_fn_sqr_f32(float x) { return x*x; }
static MAG_AINLINE float mag_fn_rcp_f32(float x) { return 1.f/x; }
static MAG_AINLINE float mag_fn_rsqrt_f32(float x) { return 1.f/sqrtf(x); }
static MAG_AINLINE float mag_fn_step_f32(float x) { return x > 0.f ? 1.f : 0.f; }
static MAG_AINLINE float mag_fn_sigmoid_f32(float x) { return 1.f/(1.f+expf(-x)); }
static MAG_AINLINE float mag_fn_hard_sigmoid_f32(float x) { float y = (x+3.f)*(1.f/6.f); return y < 0.f ? 0.f : y > 1.f ? 1.f : y; }
static MAG_AINLINE float mag_fn_silu_f32(float x) { return x*mag_fn_sigmoid_f32(x); }
static MAG_AINLINE float mag_fn_softplus_f32(float x) { return (x > 0.f ? x : 0.f) + log1pf(expf(-fabsf(x))); }
static MAG_AINLINE float mag_fn_relu_f32(float x) { return x < 0.f ? 0.f : x; }
static MAG_AINLINE float mag_fn_gelu_f32(float x) { return .5f*x*(1.f+erff(x*MAG_INVSQRT2)); }
static MAG_AINLINE float mag_fn_gelu_approx_f32(float x) { return .5f*x*(1.f+tanhf(MAG_SQRT2OVERPI*(x+MAG_GELU_COEFF*x*x*x))); }

#define mag_def_float_wrappers(name) \
  static MAG_AINLINE mag_float16_t mag_fn_##name##_f16(mag_float16_t x) { return mag_float32_to_float16(mag_fn_##name##_f32(mag_float16_to_float32(x))); } \
  static MAG_AINLINE mag_bfloat16_t mag_fn_##name##_bf16(mag_bfloat16_t x) { return mag_float32_to_bfloat16(mag_fn_##name##_f32(mag_bfloat16_to_float32(x))); } \
  static MAG_AINLINE mag_float8_e4m3fn_t mag_fn_##name##_f8_e4m3fn(mag_float8_e4m3fn_t x) { return mag_float32_to_float8_e4m3fn(mag_fn_##name##_f32(mag_float8_e4m3fn_to_float32(x))); }

mag_def_float_wrappers(log)
mag_def_float_wrappers(log10)
mag_def_float_wrappers(log1p)
mag_def_float_wrappers(log2)
mag_def_float_wrappers(sqrt)
mag_def_float_wrappers(sin)
mag_def_float_wrappers(cos)
mag_def_float_wrappers(tan)
mag_def_float_wrappers(sinh)
mag_def_float_wrappers(cosh)
mag_def_float_wrappers(tanh)
mag_def_float_wrappers(asin)
mag_def_float_wrappers(acos)
mag_def_float_wrappers(atan)
mag_def_float_wrappers(asinh)
mag_def_float_wrappers(acosh)
mag_def_float_wrappers(atanh)
mag_def_float_wrappers(erf)
mag_def_float_wrappers(erfc)
mag_def_float_wrappers(exp)
mag_def_float_wrappers(exp2)
mag_def_float_wrappers(expm1)
mag_def_float_wrappers(floor)
mag_def_float_wrappers(ceil)
mag_def_float_wrappers(round)
mag_def_float_wrappers(trunc)
mag_def_float_wrappers(sgn)
static MAG_AINLINE mag_float16_t mag_fn_abs_f16(mag_float16_t x) { x.bits &= 0x7fff; return x; }
static MAG_AINLINE mag_bfloat16_t mag_fn_abs_bf16(mag_bfloat16_t x) { x.bits &= 0x7fff; return x; }
static MAG_AINLINE mag_float8_e4m3fn_t mag_fn_abs_f8_e4m3fn(mag_float8_e4m3fn_t x) { x.bits &= 0x7f; return x; }
static MAG_AINLINE mag_float16_t mag_fn_neg_f16(mag_float16_t x) { x.bits ^= 0x8000; return x; }
static MAG_AINLINE mag_bfloat16_t mag_fn_neg_bf16(mag_bfloat16_t x) { x.bits ^= 0x8000; return x; }
static MAG_AINLINE mag_float8_e4m3fn_t mag_fn_neg_f8_e4m3fn(mag_float8_e4m3fn_t x) { x.bits ^= 0x80; return x; }
mag_def_float_wrappers(sqr)
mag_def_float_wrappers(rcp)
mag_def_float_wrappers(rsqrt)
mag_def_float_wrappers(step)
mag_def_float_wrappers(sigmoid)
mag_def_float_wrappers(hard_sigmoid)
mag_def_float_wrappers(silu)
mag_def_float_wrappers(softplus)
mag_def_float_wrappers(relu)
mag_def_float_wrappers(gelu)
mag_def_float_wrappers(gelu_approx)

#undef mag_def_float_wrappers

#define mag_fn_abs_int(x) ((x) < 0 ? -(x) : (x))
#define mag_fn_sgn_int(x) ((x) > 0 ? 1 : (x) < 0 ? -1 : 0)
#define mag_fn_neg_int(x) (-(x))
#define mag_fn_not_int(x) (~(x))
#define mag_fn_not_bool(x) (!(x))
#define mag_fn_sqr_int(x) ((x)*(x))

static MAG_AINLINE mag_vf32_t mag_vec_exp_f32(mag_vf32_t x) { return mag_vf32_exp(x); }
static MAG_AINLINE mag_vf32_t mag_vec_asin_f32(mag_vf32_t x) { return mag_vf32_asin(x); }
static MAG_AINLINE mag_vf32_t mag_vec_acos_f32(mag_vf32_t x) { return mag_vf32_acos(x); }
static MAG_AINLINE mag_vf32_t mag_vec_atan_f32(mag_vf32_t x) { return mag_vf32_atan(x); }
static MAG_AINLINE mag_vf32_t mag_vec_asinh_f32(mag_vf32_t x) { return mag_vf32_asinh(x); }
static MAG_AINLINE mag_vf32_t mag_vec_acosh_f32(mag_vf32_t x) { return mag_vf32_acosh(x); }
static MAG_AINLINE mag_vf32_t mag_vec_atanh_f32(mag_vf32_t x) { return mag_vf32_atanh(x); }
static MAG_AINLINE mag_vf32_t mag_vec_erfc_f32(mag_vf32_t x) { return mag_vf32_erfc(x); }
static MAG_AINLINE mag_vf32_t mag_vec_tanh_f32(mag_vf32_t x) { return mag_vf32_tanh(x); }
static MAG_AINLINE mag_vf32_t mag_vec_sin_f32(mag_vf32_t x) { return mag_vf32_sin(x); }
static MAG_AINLINE mag_vf32_t mag_vec_cos_f32(mag_vf32_t x) { return mag_vf32_cos(x); }
static MAG_AINLINE mag_vf32_t mag_vec_tan_f32(mag_vf32_t x) { return mag_vf32_tan(x); }
static MAG_AINLINE mag_vf32_t mag_vec_sigmoid_f32(mag_vf32_t x) { return mag_vf32_sigmoid(x); }
static MAG_AINLINE mag_vf32_t mag_vec_silu_f32(mag_vf32_t x) { return mag_vf32_silu(x); }
static MAG_AINLINE mag_vf32_t mag_vec_softplus_f32(mag_vf32_t x) { return mag_vf32_softplus(x); }
static MAG_AINLINE mag_vf32_t mag_vec_gelu_approx_f32(mag_vf32_t x) { return mag_vf32_gelu_approx(x); }
static MAG_AINLINE mag_vf32_t mag_vec_gelu_f32(mag_vf32_t x) { return mag_vf32_gelu(x); }
static MAG_AINLINE mag_vf32_t mag_vec_erf_f32(mag_vf32_t x) { return mag_vf32_erf(x); }
static MAG_AINLINE mag_vf32_t mag_vec_relu_f32(mag_vf32_t x) { return mag_vf32_relu(x); }
static MAG_AINLINE mag_vf32_t mag_vec_step_f32(mag_vf32_t x) { return mag_vf32_step(x); }
static MAG_AINLINE mag_vf32_t mag_vec_hard_sigmoid_f32(mag_vf32_t x) { return mag_vf32_hard_sigmoid(x); }
static MAG_AINLINE mag_vf32_t mag_vec_rcp_f32(mag_vf32_t x) { return mag_vf32_div(mag_vf32_splat(1.f), x); }
static MAG_AINLINE mag_vf32_t mag_vec_log_f32(mag_vf32_t x) { return mag_vf32_log(x); }
static MAG_AINLINE mag_vf32_t mag_vec_abs_f32(mag_vf32_t x) { return mag_vf32_abs(x); }
static MAG_AINLINE mag_vf32_t mag_vec_neg_f32(mag_vf32_t x) { return mag_vf32_sub(mag_vf32_zero(), x); }
static MAG_AINLINE mag_vf32_t mag_vec_sqr_f32(mag_vf32_t x) { return mag_vf32_mul(x, x); }
static MAG_AINLINE mag_vf32_t mag_vec_sqrt_f32(mag_vf32_t x) { return mag_vf32_sqrt(x); }
static MAG_AINLINE mag_vf32_t mag_vec_rsqrt_f32(mag_vf32_t x) { return mag_vf32_div(mag_vf32_splat(1.f), mag_vf32_sqrt(x)); }
static MAG_AINLINE mag_vf32_t mag_vec_log1p_f32(mag_vf32_t x) { return mag_vf32_log1p(x); }
static MAG_AINLINE mag_vf32_t mag_vec_log2_f32(mag_vf32_t x) { return mag_vf32_log2(x); }
static MAG_AINLINE mag_vf32_t mag_vec_log10_f32(mag_vf32_t x) { return mag_vf32_log10(x); }
static MAG_AINLINE mag_vf32_t mag_vec_exp2_f32(mag_vf32_t x) { return mag_vf32_exp2(x); }
static MAG_AINLINE mag_vf32_t mag_vec_expm1_f32(mag_vf32_t x) { return mag_vf32_expm1(x); }
static MAG_AINLINE mag_vf32_t mag_vec_sinh_f32(mag_vf32_t x) { return mag_vf32_sinh(x); }
static MAG_AINLINE mag_vf32_t mag_vec_cosh_f32(mag_vf32_t x) { return mag_vf32_cosh(x); }
static MAG_AINLINE mag_vf32_t mag_vec_floor_f32(mag_vf32_t x) { return mag_vf32_floor(x); }
static MAG_AINLINE mag_vf32_t mag_vec_ceil_f32(mag_vf32_t x) { return mag_vf32_ceil(x); }
static MAG_AINLINE mag_vf32_t mag_vec_round_f32(mag_vf32_t x) { return mag_vf32_rint(x); }
static MAG_AINLINE mag_vf32_t mag_vec_trunc_f32(mag_vf32_t x) { return mag_vf32_trunc(x); }
static MAG_AINLINE mag_vf32_t mag_vec_sgn_f32(mag_vf32_t x) {
  return mag_vf32_sub(
    mag_vf32_blend(mag_vf32_cmpgt(x, mag_vf32_zero()), mag_vf32_splat(1.f), mag_vf32_zero()),
    mag_vf32_blend(mag_vf32_cmplt(x, mag_vf32_zero()), mag_vf32_splat(1.f), mag_vf32_zero())
  );
}

#define mag_gen_unary_scalar(T, TF, name, suffix) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { \
      for (int64_t i=ra; i < rb; ++i) \
        br[i] = mag_fn_##name##_##suffix(bx[i]); \
      return MAG_OK; \
    } \
    mag_un_exec_impl(T, mag_fn_##name##_##suffix) \
    mag_un_tiled(T, mag_fn_##name##_##suffix) \
    mag_coords_iter_t cr, cx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, xi; \
      mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi]); \
    } \
    return MAG_OK; \
  }

#define mag_gen_unary_simd(T, TF, suffix, ld, st, name) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { \
      int64_t i = ra; \
      for (; i+2*MAG_VF32_LANES <= rb; i += 2*MAG_VF32_LANES) { /* two independent chains per iteration for ILP */ \
        mag_vf32_t v0 = ld(bx+i), v1 = ld(bx+i+MAG_VF32_LANES); \
        v0 = mag_vec_##name##_f32(v0); \
        v1 = mag_vec_##name##_f32(v1); \
        st(br+i, v0); \
        st(br+i+MAG_VF32_LANES, v1); \
      } \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) { \
        mag_vf32_t v = ld(bx+i); \
        v = mag_vec_##name##_f32(v); \
        st(br+i, v); \
      } \
      for (; i < rb; ++i) br[i] = mag_fn_##name##_##suffix(bx[i]); \
      return MAG_OK; \
    } \
    mag_un_exec_impl_simd(T, ld, st, mag_vec_##name##_f32, mag_fn_##name##_##suffix) \
    mag_un_tiled_simd(T, ld, st, mag_vec_##name##_f32, mag_fn_##name##_##suffix) \
    mag_coords_iter_t cr, cx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, xi; \
      mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi]); \
    } \
    return MAG_OK; \
  }

static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f32(const float *p) { return mag_vf32_loadu(p); }
static MAG_AINLINE void mag_vf32_storeu_f32(float *p, mag_vf32_t v) { mag_vf32_storeu(p, v);}

#define mag_gen_float_unary_scalar(name) \
  mag_gen_unary_scalar(float, float32, name, f32) \
  mag_gen_unary_scalar(mag_float16_t, float16, name, f16) \
  mag_gen_unary_scalar(mag_bfloat16_t, bfloat16, name, bf16) \
  mag_gen_unary_scalar(mag_float8_e4m3fn_t, float8_e4m3fn, name, f8_e4m3fn)

#define mag_gen_float_unary_simd(name) \
  mag_gen_unary_simd(float, float32, f32, mag_vf32_loadu_f32, mag_vf32_storeu_f32, name) \
  mag_gen_unary_simd(mag_float16_t, float16, f16, mag_vf32_loadu_f16, mag_vf32_storeu_f16, name) \
  mag_gen_unary_simd(mag_bfloat16_t, bfloat16, bf16, mag_vf32_loadu_bf16, mag_vf32_storeu_bf16, name) \
  mag_gen_unary_simd(mag_float8_e4m3fn_t, float8_e4m3fn, f8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_float8_e4m3fn, name)

mag_gen_float_unary_simd(log)
mag_gen_float_unary_simd(log10)
mag_gen_float_unary_simd(log1p)
mag_gen_float_unary_simd(log2)
mag_gen_float_unary_simd(sqrt)
mag_gen_float_unary_simd(sin)
mag_gen_float_unary_simd(cos)
mag_gen_float_unary_simd(tan)
mag_gen_float_unary_simd(sinh)
mag_gen_float_unary_simd(cosh)
mag_gen_float_unary_simd(tanh)
mag_gen_float_unary_simd(asin)
mag_gen_float_unary_simd(acos)
mag_gen_float_unary_simd(atan)
mag_gen_float_unary_simd(asinh)
mag_gen_float_unary_simd(acosh)
mag_gen_float_unary_simd(atanh)
mag_gen_float_unary_simd(erf)
mag_gen_float_unary_simd(erfc)
mag_gen_float_unary_simd(exp)
mag_gen_float_unary_simd(exp2)
mag_gen_float_unary_simd(expm1)
mag_gen_float_unary_simd(floor)
mag_gen_float_unary_simd(ceil)
mag_gen_float_unary_simd(round)
mag_gen_float_unary_simd(trunc)
mag_gen_unary_simd(float, float32, f32, mag_vf32_loadu_f32, mag_vf32_storeu_f32, abs)
mag_gen_unary_scalar(mag_float16_t, float16, abs, f16)
mag_gen_unary_scalar(mag_bfloat16_t, bfloat16, abs, bf16)
mag_gen_unary_scalar(mag_float8_e4m3fn_t, float8_e4m3fn, abs, f8_e4m3fn)
mag_gen_float_unary_simd(sgn)
mag_gen_unary_simd(float, float32, f32, mag_vf32_loadu_f32, mag_vf32_storeu_f32, neg)
mag_gen_unary_scalar(mag_float16_t, float16, neg, f16)
mag_gen_unary_scalar(mag_bfloat16_t, bfloat16, neg, bf16)
mag_gen_unary_scalar(mag_float8_e4m3fn_t, float8_e4m3fn, neg, f8_e4m3fn)
mag_gen_float_unary_simd(sqr)
mag_gen_float_unary_simd(rcp)
mag_gen_float_unary_simd(rsqrt)
mag_gen_float_unary_simd(step)
mag_gen_float_unary_simd(sigmoid)
mag_gen_float_unary_simd(hard_sigmoid)
mag_gen_float_unary_simd(silu)
mag_gen_float_unary_simd(softplus)
mag_gen_float_unary_simd(relu)
mag_gen_float_unary_simd(gelu)
mag_gen_float_unary_simd(gelu_approx)

#define mag_gen_int_unary(name) \
  mag_gen_unary_scalar(uint8_t, uint8, name, int) \
  mag_gen_unary_scalar(int8_t, int8, name, int) \
  mag_gen_unary_scalar(uint16_t, uint16, name, int) \
  mag_gen_unary_scalar(int16_t, int16, name, int) \
  mag_gen_unary_scalar(uint32_t, uint32, name, int) \
  mag_gen_unary_scalar(int32_t, int32, name, int) \
  mag_gen_unary_scalar(uint64_t, uint64, name, int) \
  mag_gen_unary_scalar(int64_t, int64, name, int)

mag_gen_int_unary(abs)
mag_gen_int_unary(sgn)
mag_gen_int_unary(neg)
mag_gen_int_unary(not)
mag_gen_unary_scalar(uint8_t, bool, not, bool)
mag_gen_int_unary(sqr)

#undef mag_gen_int_unary
#undef mag_gen_float_unary_scalar
#undef mag_gen_float_unary_simd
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
#undef mag_un_id
#undef MAG_UN_TILE
#undef mag_un_exec_impl
#undef mag_un_exec_impl_simd
#undef mag_fn_abs_int
#undef mag_fn_sgn_int
#undef mag_fn_neg_int
#undef mag_fn_not_int
#undef mag_fn_not_bool
#undef mag_fn_sqr_int

#define mag_gen_softmax_simd(T, TF, ONE, LOAD, STORE, TO_F32, FROM_F32) \
  static mag_status_t MAG_HOTPROC mag_softmax_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    if (mag_unlikely(!(mag_tensor_is_contiguous(x)))) { \
      return mag_set_error(err, MAG_ERR_KERNEL, "softmax: input tensor must be contiguous."); \
    } \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t rank = r->meta.coords.rank; \
    int64_t numel = r->meta.numel; \
    if (mag_unlikely(!numel)) return MAG_OK; \
    int64_t sdim1 = payload->cmd->params ? payload->cmd->params->softmax.dim1 : 0; \
    if (sdim1 > 0 && sdim1-1 < rank-1) { \
      int64_t d = sdim1-1, D = r->meta.coords.shape[d], inner = 1, outer = 1; \
      for (int64_t k=d+1; k < rank; ++k) inner *= r->meta.coords.shape[k]; \
      for (int64_t k=0; k < d; ++k) outer *= r->meta.coords.shape[k]; \
      int64_t work = outer*inner; \
      int64_t ch = (work + payload->thread_num - 1)/payload->thread_num; \
      ch = (ch + 15)&~(int64_t)15; \
      int64_t wa = mag_vmin(payload->thread_idx*ch, work), wb = mag_vmin(wa + ch, work); \
      float mx[256], sm[256]; \
      int64_t bw = mag_vmax((int64_t)16, mag_vmin((int64_t)256, ((int64_t)(256<<10)/(D*(int64_t)sizeof(float)))&~(int64_t)15)); \
      for (int64_t w=wa; w < wb; ) { \
        int64_t o = w/inner, c0 = w - o*inner; \
        int64_t cn = mag_vmin(bw, mag_vmin(inner - c0, wb - w)); \
        int64_t cv = cn - cn%MAG_VF32_LANES; \
        const T *px = bx + o*D*inner + c0; \
        T *pr = br + o*D*inner + c0; \
        for (int64_t c=0; c < cn; ++c) { mx[c] = -INFINITY; sm[c] = 0.f; } \
        for (int64_t p=0; p < D; ++p) { \
          const T *row = px + p*inner; \
          int64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) mag_vf32_storeu(mx+c, mag_vf32_max(mag_vf32_loadu(mx+c), LOAD(row+c))); \
          for (; c < cn; ++c) mx[c] = mag_vmax(mx[c], TO_F32(row[c])); \
        } \
        for (int64_t p=0; p < D; ++p) { \
          const T *row = px + p*inner; \
          T *orow = pr + p*inner; \
          int64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) { \
            mag_vf32_t e = mag_vf32_exp(mag_vf32_sub(LOAD(row+c), mag_vf32_loadu(mx+c))); \
            STORE(orow+c, e); \
            mag_vf32_storeu(sm+c, mag_vf32_add(mag_vf32_loadu(sm+c), e)); \
          } \
          for (; c < cn; ++c) { float e = expf(TO_F32(row[c]) - mx[c]); orow[c] = FROM_F32(e); sm[c] += e; } \
        } \
        for (int64_t c=0; c < cn; ++c) sm[c] = 1.f/sm[c]; \
        for (int64_t p=0; p < D; ++p) { \
          T *orow = pr + p*inner; \
          int64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) STORE(orow+c, mag_vf32_mul(LOAD(orow+c), mag_vf32_loadu(sm+c))); \
          for (; c < cn; ++c) orow[c] = FROM_F32(TO_F32(orow[c])*sm[c]); \
        } \
        w += cn; \
      } \
      return MAG_OK; \
    } \
    if (rank == 0) { \
      if (payload->thread_idx == 0) *br = ONE; \
      return MAG_OK; \
    } \
    int64_t last_dim = r->meta.coords.shape[rank - 1]; \
    int64_t rows = numel / last_dim; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t rpt = (rows + tc - 1) / tc; \
    int64_t ra = ti * rpt; \
    int64_t rb = mag_vmin(ra + rpt, rows); \
    for (int64_t ri = ra; ri < rb; ++ri) { \
      const T *row_in = bx + ri * last_dim; \
      T *row_out = br + ri * last_dim; \
      int64_t i=0; \
      mag_vf32_t vmax = mag_vf32_splat(-INFINITY); \
      for (; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        vmax = mag_vf32_max(vmax, LOAD(row_in + i)); \
      } \
      float max_val = mag_vf32_reduce_max(vmax); \
      for (; i < last_dim; ++i) { \
        max_val = mag_vmax(max_val, TO_F32(row_in[i])); \
      } \
      i=0; \
      mag_vf32_t vsum = mag_vf32_zero(); \
      mag_vf32_t vm = mag_vf32_splat(max_val); \
      for (; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = LOAD(row_in + i); \
        v = mag_vf32_exp(mag_vf32_sub(v, vm)); \
        STORE(row_out + i, v); \
        vsum = mag_vf32_add(vsum, v); \
      } \
      float sum = mag_vf32_reduce_add(vsum); \
      for (; i < last_dim; ++i) { \
        float v = expf(TO_F32(row_in[i]) - max_val); \
        row_out[i] = FROM_F32(v); \
        sum += v; \
      } \
      float inv = 1.0f / sum; \
      mag_vf32_t vinv = mag_vf32_splat(inv); \
      for (i=0; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = LOAD(row_out + i); \
        STORE(row_out + i, mag_vf32_mul(v, vinv)); \
      } \
      for (; i < last_dim; ++i) { \
        row_out[i] = FROM_F32(TO_F32(row_out[i]) * inv); \
      } \
    } \
    return MAG_OK; \
  }

#define mag_f32_id(x) (x)

mag_gen_softmax_simd(
  float,
  float32,
  1.0f,
  mag_vf32_loadu_f32,
  mag_vf32_storeu_f32,
  mag_f32_id,
  mag_f32_id
)

mag_gen_softmax_simd(
  mag_float16_t,
  float16,
  MAG_FLOAT16_ONE,
  mag_vf32_loadu_f16,
  mag_vf32_storeu_f16,
  mag_float16_to_float32,
  mag_float32_to_float16
)

mag_gen_softmax_simd(
  mag_bfloat16_t,
  bfloat16,
  MAG_BFLOAT16_ONE,
  mag_vf32_loadu_bf16,
  mag_vf32_storeu_bf16,
  mag_bfloat16_to_float32,
  mag_float32_to_bfloat16
)

mag_gen_softmax_simd(
  mag_float8_e4m3fn_t,
  float8_e4m3fn,
  MAG_FLOAT8_E4M3FN_ONE,
  mag_vf32_loadu_float8_e4m3fn,
  mag_vf32_storeu_float8_e4m3fn,
  mag_float8_e4m3fn_to_float32,
  mag_float32_to_float8_e4m3fn
)

#undef mag_f32_id
#undef mag_gen_softmax_simd
