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

#ifndef MAGNETRON_CPU_DTYPE_GEN_H
#define MAGNETRON_CPU_DTYPE_GEN_H

#define MAG_DTYPES_FLOAT_LP(X, ...) \
  X(f16, ## __VA_ARGS__) \
  X(bf16, ## __VA_ARGS__) \
  X(f8e4m3fn, ## __VA_ARGS__)

#define MAG_DTYPES_FLOAT(X, ...) \
  X(f32, ## __VA_ARGS__) \
  MAG_DTYPES_FLOAT_LP(X, ## __VA_ARGS__)

#define MAG_DTYPES_INT(X, ...) \
  X(u8, ## __VA_ARGS__) \
  X(i8, ## __VA_ARGS__) \
  X(u16, ## __VA_ARGS__) \
  X(i16, ## __VA_ARGS__) \
  X(u32, ## __VA_ARGS__) \
  X(i32, ## __VA_ARGS__) \
  X(u64, ## __VA_ARGS__) \
  X(i64, ## __VA_ARGS__)

#define MAG_DTYPES_NUMERIC(X, ...) \
  MAG_DTYPES_FLOAT(X, ## __VA_ARGS__) \
  MAG_DTYPES_INT(X, ## __VA_ARGS__)

#define MAG_DTYPES_FLOAT_2(X, ...) X(f32, ## __VA_ARGS__) X(f16, ## __VA_ARGS__) X(bf16, ## __VA_ARGS__) X(f8e4m3fn, ## __VA_ARGS__)
#define MAG_DTYPES_INT_2(X, ...) X(u8, ## __VA_ARGS__) X(i8, ## __VA_ARGS__) X(u16, ## __VA_ARGS__) X(i16, ## __VA_ARGS__) X(u32, ## __VA_ARGS__) X(i32, ## __VA_ARGS__) X(u64, ## __VA_ARGS__) X(i64, ## __VA_ARGS__)

#define mag_dt(field, TF) mag_dt_##field##_##TF
#define mag_T(TF) mag_##TF##_t
#define mag__Bool_t mag_bool_t
#define mag_f32_to_f32(x) (x)
#define mag_dt_call(GEN, ...) GEN(__VA_ARGS__)

#define mag_dt_cvt_call_(TF, GEN, ...) GEN(TF, mag_##TF##_to_f32, mag_f32_to_##TF, ## __VA_ARGS__)
#define MAG_DTYPES_FLOAT_CVT(GEN, ...) MAG_DTYPES_FLOAT(mag_dt_cvt_call_, GEN, ## __VA_ARGS__)

#define mag_lp_fn1_(TF, name) static MAG_AINLINE mag_T(TF) mag_fn_##name##_##TF(mag_T(TF) x) { return mag_f32_to_##TF(mag_fn_##name##_f32(mag_##TF##_to_f32(x))); }
#define mag_lp_fn2_(TF, name) static MAG_AINLINE mag_T(TF) mag_fn_##name##_##TF(mag_T(TF) x, mag_T(TF) y) { return mag_f32_to_##TF(mag_fn_##name##_f32(mag_##TF##_to_f32(x), mag_##TF##_to_f32(y))); }
#define MAG_DEF_FLOAT_LP_FN1(name) MAG_DTYPES_FLOAT_LP(mag_lp_fn1_, name)
#define MAG_DEF_FLOAT_LP_FN2(name) MAG_DTYPES_FLOAT_LP(mag_lp_fn2_, name)

#define mag_dt_enum_f32 MAG_DTYPE_FLOAT32
#define mag_dt_enum_f16 MAG_DTYPE_FLOAT16
#define mag_dt_enum_bf16 MAG_DTYPE_BFLOAT16
#define mag_dt_enum_f8e4m3fn MAG_DTYPE_FLOAT8_E4M3FN
#define mag_dt_enum_bool MAG_DTYPE_BOOLEAN
#define mag_dt_enum_u8 MAG_DTYPE_UINT8
#define mag_dt_enum_i8 MAG_DTYPE_INT8
#define mag_dt_enum_u16 MAG_DTYPE_UINT16
#define mag_dt_enum_i16 MAG_DTYPE_INT16
#define mag_dt_enum_u32 MAG_DTYPE_UINT32
#define mag_dt_enum_i32 MAG_DTYPE_INT32
#define mag_dt_enum_u64 MAG_DTYPE_UINT64
#define mag_dt_enum_i64 MAG_DTYPE_INT64

#define mag_dt_zero_f32 0.f
#define mag_dt_zero_f16 MAG_F16_ZERO
#define mag_dt_zero_bf16 MAG_BF16_ZERO
#define mag_dt_zero_f8e4m3fn MAG_F8E4M3FN_ZERO
#define mag_dt_one_f32 1.f
#define mag_dt_one_f16 MAG_F16_ONE
#define mag_dt_one_bf16 MAG_BF16_ONE
#define mag_dt_one_f8e4m3fn MAG_F8E4M3FN_ONE
#define mag_dt_zero_u8 0
#define mag_dt_zero_i8 0
#define mag_dt_zero_u16 0
#define mag_dt_zero_i16 0
#define mag_dt_zero_u32 0
#define mag_dt_zero_i32 0
#define mag_dt_zero_u64 0
#define mag_dt_zero_i64 0
#define mag_dt_one_u8 1
#define mag_dt_one_i8 1
#define mag_dt_one_u16 1
#define mag_dt_one_i16 1
#define mag_dt_one_u32 1
#define mag_dt_one_i32 1
#define mag_dt_one_u64 1
#define mag_dt_one_i64 1

#define mag_dt_sign_u8 u
#define mag_dt_sign_i8 i
#define mag_dt_sign_u16 u
#define mag_dt_sign_i16 i
#define mag_dt_sign_u32 u
#define mag_dt_sign_i32 i
#define mag_dt_sign_u64 u
#define mag_dt_sign_i64 i
#define mag_dt_wide_u8 mag_u64_t
#define mag_dt_wide_i8 mag_i64_t
#define mag_dt_wide_u16 mag_u64_t
#define mag_dt_wide_i16 mag_i64_t
#define mag_dt_wide_u32 mag_u64_t
#define mag_dt_wide_i32 mag_i64_t
#define mag_dt_wide_u64 mag_u64_t
#define mag_dt_wide_i64 mag_i64_t
#define mag_dt_min_u8 0
#define mag_dt_min_i8 INT8_MIN
#define mag_dt_min_u16 0
#define mag_dt_min_i16 INT16_MIN
#define mag_dt_min_u32 0
#define mag_dt_min_i32 INT32_MIN
#define mag_dt_min_u64 0
#define mag_dt_min_i64 INT64_MIN
#define mag_dt_max_u8 MAG_U8_MAX
#define mag_dt_max_i8 MAG_I8_MAX
#define mag_dt_max_u16 MAG_U16_MAX
#define mag_dt_max_i16 MAG_I16_MAX
#define mag_dt_max_u32 MAG_U32_MAX
#define mag_dt_max_i32 MAG_I32_MAX
#define mag_dt_max_u64 MAG_U64_MAX
#define mag_dt_max_i64 MAG_I64_MAX


#define mag_dt_uint_f32 mag_u32_t
#define mag_dt_uint_f16 mag_u16_t
#define mag_dt_uint_bf16 mag_u16_t
#define mag_dt_uint_f8e4m3fn mag_u8_t
#define mag_dt_uint_u8 mag_u8_t
#define mag_dt_uint_i8 mag_u8_t
#define mag_dt_uint_u16 mag_u16_t
#define mag_dt_uint_i16 mag_u16_t
#define mag_dt_uint_u32 mag_u32_t
#define mag_dt_uint_i32 mag_u32_t
#define mag_dt_uint_u64 mag_u64_t
#define mag_dt_uint_i64 mag_u64_t
#define mag_dt_scalar_f32 mag_scalar_as_float64
#define mag_dt_scalar_f16 mag_scalar_as_float64
#define mag_dt_scalar_bf16 mag_scalar_as_float64
#define mag_dt_scalar_f8e4m3fn mag_scalar_as_float64
#define mag_dt_scalar_u8 mag_scalar_as_uint64
#define mag_dt_scalar_i8 mag_scalar_as_int64
#define mag_dt_scalar_u16 mag_scalar_as_uint64
#define mag_dt_scalar_i16 mag_scalar_as_int64
#define mag_dt_scalar_u32 mag_scalar_as_uint64
#define mag_dt_scalar_i32 mag_scalar_as_int64
#define mag_dt_scalar_u64 mag_scalar_as_uint64
#define mag_dt_scalar_i64 mag_scalar_as_int64

#define mag_lut_entry_(TF, fn) [mag_dt(enum, TF)] = &fn##_##TF,
#define mag_lut_same_(TF, fn) [mag_dt(enum, TF)] = &fn,
#define MAG_LUT_FLOAT(fn) MAG_DTYPES_FLOAT(mag_lut_entry_, fn)
#define MAG_LUT_INT(fn) MAG_DTYPES_INT(mag_lut_entry_, fn)
#define MAG_LUT_BOOL(fn) [MAG_DTYPE_BOOLEAN] = &fn##_bool,
#define MAG_LUT_BOOL_AS_UINT8(fn) [MAG_DTYPE_BOOLEAN] = &fn##_u8, /* bool is stored as u8 */
#define MAG_LUT_NUMERIC(fn) MAG_LUT_FLOAT(fn) MAG_LUT_INT(fn) /* every dtype but bool */
#define MAG_LUT_ALL(fn) MAG_LUT_FLOAT(fn) MAG_LUT_BOOL_AS_UINT8(fn) MAG_LUT_INT(fn)
#define MAG_LUT_FLOAT_SAME(fn) MAG_DTYPES_FLOAT(mag_lut_same_, fn) /* one kernel for every float dtype */
#define MAG_LUT_ALL_SAME(fn) MAG_DTYPES_FLOAT(mag_lut_same_, fn) [MAG_DTYPE_BOOLEAN] = &fn, MAG_DTYPES_INT(mag_lut_same_, fn)

#endif
