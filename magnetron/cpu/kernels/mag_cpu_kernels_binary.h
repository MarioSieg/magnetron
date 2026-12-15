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

static MAG_AINLINE mag_f32_t mag_fn_add_f32(mag_f32_t x, mag_f32_t y) { return x+y; }
static MAG_AINLINE mag_f32_t mag_fn_sub_f32(mag_f32_t x, mag_f32_t y) { return x-y; }
static MAG_AINLINE mag_f32_t mag_fn_mul_f32(mag_f32_t x, mag_f32_t y) { return x*y; }
static MAG_AINLINE mag_f32_t mag_fn_div_f32(mag_f32_t x, mag_f32_t y) { return x/y; }
#define mag_fn_floordiv_f32 mag_floordivf
static MAG_AINLINE mag_f32_t mag_fn_mod_f32(mag_f32_t x, mag_f32_t y) { return mag_remf(x,y); }
static MAG_AINLINE mag_f32_t mag_fn_pow_f32(mag_f32_t x, mag_f32_t y) { return powf(x,y); }
#define mag_fn_min_f32 mag_fminf_nan
#define mag_fn_max_f32 mag_fmaxf_nan
static MAG_AINLINE mag_f32_t mag_fn_swiglu_f32(mag_f32_t x, mag_f32_t y) { return mag_fn_silu_f32(x)*y; }

#define mag_binary_float_ops(X) \
  X(add, mag_vf32_add) \
  X(sub, mag_vf32_sub) \
  X(mul, mag_vf32_mul) \
  X(div, mag_vf32_div) \
  X(pow, mag_vf32_pow) \
  X(min, mag_vf32_min_nan) \
  X(max, mag_vf32_max_nan) \
  X(swiglu, mag_vf32_swiglu)

#define mag_def_lp_bin_(name, VF) MAG_DEF_FLOAT_LP_FN2(name)
mag_binary_float_ops(mag_def_lp_bin_)
MAG_DEF_FLOAT_LP_FN2(floordiv)
MAG_DEF_FLOAT_LP_FN2(mod)
#undef mag_def_lp_bin_

#define mag_fn_add_int(x,y) ((mag_u64_t)(x)+(mag_u64_t)(y))
#define mag_fn_sub_int(x,y) ((mag_u64_t)(x)-(mag_u64_t)(y))
#define mag_fn_mul_int(x,y) ((mag_u64_t)(x)*(mag_u64_t)(y))
#define mag_fn_div_i(x,y) mag_divi((x),(y))
#define mag_fn_div_u(x,y) ((y) ? (x)/(y) : -1)
#define mag_fn_and_int(x,y) ((x)&(y))
#define mag_fn_or_int(x,y) ((x)|(y))
#define mag_fn_xor_int(x,y) ((x)^(y))
#define mag_fn_floordiv_i(x,y) (sizeof(x)<=4 ? mag_floordiv_s32((x),(y)) : mag_floordiv_s64((x),(y)))
#define mag_fn_floordiv_u(x,y) (sizeof(x)<=4 ? (mag_i64_t)mag_udiv32((x),(y)) : (mag_i64_t)mag_fn_div_u((x),(y)))
#define mag_fn_mod_i(x,y) (sizeof(x)<=4 ? mag_rem_s32((x),(y)) : mag_rem_s64((x),(y)))
#define mag_fn_mod_u(x,y) (sizeof(x)<=4 ? (mag_u64_t)mag_urem32((x),(y)) : (mag_u64_t)((y) ? (x)%(y) : (x)))
#define mag_fn_pow_i(x,y) mag_powi((x),(y))
#define mag_fn_pow_u(x,y) mag_powu((x),(y))
#define mag_fn_shl_i(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (T)((mag_u64_t)(x)<<(y)))
#define mag_fn_shl_u(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (T)((mag_u64_t)(x)<<(y)))
#define mag_fn_shr_i(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (x)>>(y))
#define mag_fn_shr_u(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (x)>>(y))
#define mag_fn_min_int(x,y) ((x)<(y)?(x):(y))
#define mag_fn_max_int(x,y) ((x)>(y)?(x):(y))

#define mag_gen_bin_kernel(fname, opname, T, RT, ...) \
  static mag_status_t MAG_HOTPROC fname(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *ins[2] = {payload->cmd->in[0], payload->cmd->in[1]}; \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, opname, r, ins, 2, MAG_DENSE_ITER_AUTO, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      RT *pr = (RT *)di.ptr[0]; \
      const T *px = (const T *)di.ptr[1]; \
      const T *py = (const T *)di.ptr[2]; \
      mag_i64_t n = di.n; \
      __VA_ARGS__ \
    } \
    return MAG_OK; \
  }

#define mag_gen_bin_scalar(TF, name, suffix) \
  mag_gen_bin_kernel(mag_##name##_##TF, #name, mag_T(TF), mag_T(TF), \
    mag_ivdep_##suffix for (mag_i64_t t=0; t < n; ++t) pr[t] = mag_fn_##name##_##suffix(px[t], py[t]); \
  )

#define mag_gen_bin_simd(TF, name, VF) \
  mag_gen_bin_kernel(mag_##name##_##TF, #name, mag_T(TF), mag_T(TF), \
    mag_i64_t t = 0; \
    for (; t+MAG_VF32_LANES <= n; t += MAG_VF32_LANES) \
      mag_vf32_storeu_##TF(pr+t, VF(mag_vf32_loadu_##TF(px+t), mag_vf32_loadu_##TF(py+t))); \
    if (t < n) \
      mag_vf32_storeu_##TF##_tail(pr+t, VF(mag_vf32_loadu_##TF##_tail(px+t, n-t), mag_vf32_loadu_##TF##_tail(py+t, n-t)), n-t); \
  )

#define mag_gen_bin_scalar_dt_(TF, name) mag_gen_bin_scalar(TF, name, TF)
#define mag_gen_float_bin_scalar(name) MAG_DTYPES_FLOAT(mag_gen_bin_scalar_dt_, name)

#define mag_gen_float_bin_simd(name, VF) MAG_DTYPES_FLOAT(mag_gen_bin_simd, name, VF)

mag_binary_float_ops(mag_gen_float_bin_simd)
#if MAG_VF32_FUSED_FMA
mag_gen_float_bin_simd(floordiv, mag_vf32_floordiv)
mag_gen_float_bin_simd(mod, mag_vf32_mod)
#else
mag_gen_float_bin_scalar(floordiv)
mag_gen_float_bin_scalar(mod)
#endif

#define mag_gen_int_bin_common(name) MAG_DTYPES_INT(mag_gen_bin_scalar, name, int)

mag_gen_int_bin_common(add)
mag_gen_int_bin_common(sub)
mag_gen_int_bin_common(mul)
mag_gen_int_bin_common(and)
mag_gen_int_bin_common(or)
mag_gen_int_bin_common(xor)
mag_gen_int_bin_common(min)
mag_gen_int_bin_common(max)

#define mag_gen_bin_scalar_sign_(TF, name) mag_dt_call(mag_gen_bin_scalar, TF, name, mag_dt(sign, TF))
#define mag_gen_int_signed_unsigned(name) MAG_DTYPES_INT(mag_gen_bin_scalar_sign_, name)

mag_gen_int_signed_unsigned(div)
mag_gen_int_signed_unsigned(floordiv)
mag_gen_int_signed_unsigned(mod)
mag_gen_int_signed_unsigned(pow)

#define mag_gen_shift(TF, name, sign) \
  mag_gen_bin_kernel(mag_##name##_##TF, #name, mag_T(TF), mag_T(TF), \
    for (mag_i64_t t=0; t < n; ++t) pr[t] = mag_fn_##name##_##sign(px[t], py[t], mag_T(TF)); \
  )

#define mag_gen_shift_sign_(TF, name) mag_dt_call(mag_gen_shift, TF, name, mag_dt(sign, TF))
#define mag_gen_shift_all(name) MAG_DTYPES_INT(mag_gen_shift_sign_, name)

mag_gen_shift_all(shl)
mag_gen_shift_all(shr)

#define mag_gen_cmp(TF, name, OP, CVT) \
  mag_gen_bin_kernel(mag_##name##_##TF, #name, mag_T(TF), mag_u8_t, \
    for (mag_i64_t t=0; t < n; ++t) pr[t] = CVT(px[t]) OP CVT(py[t]); \
  )

#define mag_gen_cmp_f_(TF, name, OP) mag_gen_cmp(TF, name, OP, mag_##TF##_to_f32)
#define mag_gen_cmp_all(name, OP) MAG_DTYPES_FLOAT(mag_gen_cmp_f_, name, OP) MAG_DTYPES_INT(mag_gen_cmp, name, OP, mag_cvt_nop)

mag_gen_cmp_all(eq, ==)
mag_gen_cmp_all(ne, !=)
mag_gen_cmp_all(lt, <)
mag_gen_cmp_all(gt, >)
mag_gen_cmp_all(le, <=)
mag_gen_cmp_all(ge, >=)

#undef mag_gen_cmp_all
#undef mag_gen_cmp_f_
#undef mag_gen_cmp
#undef mag_gen_shift_all
#undef mag_gen_shift_sign_
#undef mag_gen_shift
#undef mag_gen_int_signed_unsigned
#undef mag_gen_bin_scalar_sign_
#undef mag_gen_int_bin_common
#undef mag_gen_float_bin_simd
#undef mag_binary_float_ops
#undef mag_fn_min_f32
#undef mag_fn_max_f32
#undef mag_fn_floordiv_f32
#undef mag_gen_float_bin_scalar
#undef mag_gen_bin_scalar_dt_
#undef mag_gen_bin_simd
#undef mag_gen_bin_scalar
#undef mag_gen_bin_kernel

#undef mag_fn_add_int
#undef mag_fn_sub_int
#undef mag_fn_mul_int
#undef mag_fn_div_i
#undef mag_fn_div_u
#undef mag_fn_and_int
#undef mag_fn_or_int
#undef mag_fn_xor_int
#undef mag_fn_floordiv_i
#undef mag_fn_floordiv_u
#undef mag_fn_mod_i
#undef mag_fn_mod_u
#undef mag_fn_pow_i
#undef mag_fn_pow_u
#undef mag_fn_shl_i
#undef mag_fn_shl_u
#undef mag_fn_shr_i
#undef mag_fn_shr_u
