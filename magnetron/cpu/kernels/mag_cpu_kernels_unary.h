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

#include "../mag_cpu_dense_iter.h"

#define mag_unary_vmap(TF, VF, pr, px, n) { \
    mag_i64_t t_ = 0; \
    for (; t_+2*MAG_VF32_LANES <= (n); t_ += 2*MAG_VF32_LANES) { \
      mag_vf32_t v0_ = VF(mag_vf32_loadu_##TF((px)+t_)); \
      mag_vf32_t v1_ = VF(mag_vf32_loadu_##TF((px)+t_+MAG_VF32_LANES)); \
      mag_vf32_storeu_##TF((pr)+t_, v0_); \
      mag_vf32_storeu_##TF((pr)+t_+MAG_VF32_LANES, v1_); \
    } \
    for (; t_+MAG_VF32_LANES <= (n); t_ += MAG_VF32_LANES) mag_vf32_storeu_##TF((pr)+t_, VF(mag_vf32_loadu_##TF((px)+t_))); \
    if (t_ < (n)) mag_vf32_storeu_##TF##_tail((pr)+t_, VF(mag_vf32_loadu_##TF##_tail((px)+t_, (n)-t_)), (n)-t_); \
  }

#define mag_gen_stub_clone(TF) \
  static MAG_HOTPROC mag_status_t mag_clone_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, "clone", r, &x, 1, MAG_DENSE_ITER_AUTO, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) \
      if (di.ptr[0] != di.ptr[1]) memcpy(di.ptr[0], di.ptr[1], (size_t)di.n*sizeof(mag_T(TF))); \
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
static MAG_AINLINE mag_f16_t mag_fn_abs_f16(mag_f16_t x) { x.bits &= 0x7fff; return x; }
static MAG_AINLINE mag_bf16_t mag_fn_abs_bf16(mag_bf16_t x) { x.bits &= 0x7fff; return x; }
static MAG_AINLINE mag_f8e4m3fn_t mag_fn_abs_f8e4m3fn(mag_f8e4m3fn_t x) { x.bits &= 0x7f; return x; }
static MAG_AINLINE mag_f16_t mag_fn_neg_f16(mag_f16_t x) { x.bits ^= 0x8000; return x; }
static MAG_AINLINE mag_bf16_t mag_fn_neg_bf16(mag_bf16_t x) { x.bits ^= 0x8000; return x; }
static MAG_AINLINE mag_f8e4m3fn_t mag_fn_neg_f8e4m3fn(mag_f8e4m3fn_t x) { x.bits ^= 0x80; return x; }

#define mag_fn_abs_int(x) ((x) < 0 ? -(x) : (x))
#define mag_fn_sgn_int(x) ((x) > 0 ? 1 : (x) < 0 ? -1 : 0)
#define mag_fn_neg_int(x) (-(x))
#define mag_fn_not_int(x) (~(x))
#define mag_fn_lnot_int(x) (!(x))
#define mag_fn_sqr_int(x) ((x)*(x))

#define mag_ivdep_int MAG_IVDEP
#define mag_ivdep_i
#define mag_ivdep_u
#define mag_ivdep_f32
#define mag_ivdep_f16
#define mag_ivdep_bf16
#define mag_ivdep_f8e4m3fn

#define mag_gen_unary_scalar(TF, name, suffix) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, #name, r, &x, 1, MAG_DENSE_ITER_AUTO, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      mag_T(TF) *pr = (mag_T(TF) *)di.ptr[0]; \
      const mag_T(TF) *px = (const mag_T(TF) *)di.ptr[1]; \
      mag_ivdep_##suffix for (mag_i64_t t=0; t < di.n; ++t) \
        pr[t] = mag_fn_##name##_##suffix(px[t]); \
    } \
    return MAG_OK; \
  }

#define mag_gen_unary_simd(TF, name, VF) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, #name, r, &x, 1, MAG_DENSE_ITER_AUTO, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      mag_T(TF) *pr = (mag_T(TF) *)di.ptr[0]; \
      const mag_T(TF) *px = (const mag_T(TF) *)di.ptr[1]; \
      mag_unary_vmap(TF, VF, pr, px, di.n) \
    } \
    return MAG_OK; \
  }

#define mag_gen_unary_lp_(TF, name) mag_gen_unary_scalar(TF, name, TF)
#define mag_gen_unary_libm_(name, fn, VF) MAG_DTYPES_FLOAT(mag_gen_unary_simd, name, VF)
#define mag_gen_unary_custom_(name, VF) MAG_DTYPES_FLOAT(mag_gen_unary_simd, name, VF)

mag_unary_libm_ops(mag_gen_unary_libm_)
mag_unary_custom_ops(mag_gen_unary_custom_)
mag_gen_unary_simd(f32, abs, mag_vf32_abs)
MAG_DTYPES_FLOAT_LP(mag_gen_unary_lp_, abs)
mag_gen_unary_simd(f32, neg, mag_vf32_neg)
MAG_DTYPES_FLOAT_LP(mag_gen_unary_lp_, neg)

#define mag_gen_int_unary(name) MAG_DTYPES_INT(mag_gen_unary_scalar, name, int)

mag_gen_int_unary(abs)
mag_gen_int_unary(sgn)
mag_gen_int_unary(neg)
mag_gen_int_unary(not)
mag_gen_unary_scalar(u8, lnot, int)
mag_gen_int_unary(sqr)

#undef mag_gen_int_unary
#undef mag_gen_unary_libm_
#undef mag_gen_unary_custom_
#undef mag_gen_unary_lp_
#undef mag_unary_libm_ops
#undef mag_unary_custom_ops
#undef mag_gen_unary_scalar
#undef mag_gen_unary_simd
#undef mag_unary_vmap
#undef mag_fn_abs_int
#undef mag_fn_sgn_int
#undef mag_fn_neg_int
#undef mag_fn_not_int
#undef mag_fn_lnot_int
#undef mag_fn_sqr_int
