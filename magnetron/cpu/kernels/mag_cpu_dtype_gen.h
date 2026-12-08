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
  X(float16, ## __VA_ARGS__) \
  X(bfloat16, ## __VA_ARGS__) \
  X(float8_e4m3fn, ## __VA_ARGS__)

#define MAG_DTYPES_FLOAT(X, ...) \
  X(float32, ## __VA_ARGS__) \
  MAG_DTYPES_FLOAT_LP(X, ## __VA_ARGS__)

#define MAG_DTYPES_INT(X, ...) \
  X(uint8, ## __VA_ARGS__) \
  X(int8, ## __VA_ARGS__) \
  X(uint16, ## __VA_ARGS__) \
  X(int16, ## __VA_ARGS__) \
  X(uint32, ## __VA_ARGS__) \
  X(int32, ## __VA_ARGS__) \
  X(uint64, ## __VA_ARGS__) \
  X(int64, ## __VA_ARGS__)

#define MAG_DTYPES_NUMERIC(X, ...) \
  MAG_DTYPES_FLOAT(X, ## __VA_ARGS__) \
  MAG_DTYPES_INT(X, ## __VA_ARGS__)

#define mag_dt(field, TF) mag_dt_##field##_##TF
#define mag_T(TF) mag_dt_type_##TF /* C type of dtype TF */
#define mag_dt_call(GEN, ...) GEN(__VA_ARGS__)
#define mag_dt_io(TF) mag_dt(to_f32, TF), mag_dt(from_f32, TF), mag_dt(vld, TF), mag_dt(vst, TF)

#define mag_dt_io_call_(TF, GEN, ...) mag_dt_call(GEN, TF, mag_dt_io(TF), ## __VA_ARGS__)
#define mag_dt_cvt_call_(TF, GEN, ...) mag_dt_call(GEN, TF, mag_dt(to_f32, TF), mag_dt(from_f32, TF), ## __VA_ARGS__)
#define MAG_DTYPES_FLOAT_IO(GEN, ...) MAG_DTYPES_FLOAT(mag_dt_io_call_, GEN, ## __VA_ARGS__)
#define MAG_DTYPES_FLOAT_CVT(GEN, ...) MAG_DTYPES_FLOAT(mag_dt_cvt_call_, GEN, ## __VA_ARGS__)

#define mag_lp_fn1_impl_(T, SFX, TO, FROM, name) static MAG_AINLINE T mag_fn_##name##_##SFX(T x) { return FROM(mag_fn_##name##_f32(TO(x))); }
#define mag_lp_fn2_impl_(T, SFX, TO, FROM, name) static MAG_AINLINE T mag_fn_##name##_##SFX(T x, T y) { return FROM(mag_fn_##name##_f32(TO(x), TO(y))); }
#define mag_lp_fn1_(TF, name) mag_dt_call(mag_lp_fn1_impl_, mag_T(TF), mag_dt(sfx, TF), mag_dt(to_f32, TF), mag_dt(from_f32, TF), name)
#define mag_lp_fn2_(TF, name) mag_dt_call(mag_lp_fn2_impl_, mag_T(TF), mag_dt(sfx, TF), mag_dt(to_f32, TF), mag_dt(from_f32, TF), name)
#define MAG_DEF_FLOAT_LP_FN1(name) MAG_DTYPES_FLOAT_LP(mag_lp_fn1_, name)
#define MAG_DEF_FLOAT_LP_FN2(name) MAG_DTYPES_FLOAT_LP(mag_lp_fn2_, name)

#define mag_dt_type_float32 mag_f32_t
#define mag_dt_type_float16 mag_float16_t
#define mag_dt_type_bfloat16 mag_bfloat16_t
#define mag_dt_type_float8_e4m3fn mag_float8_e4m3fn_t
#define mag_dt_type_bool mag_bool_t
#define mag_dt_type_uint8 mag_u8_t
#define mag_dt_type_int8 mag_i8_t
#define mag_dt_type_uint16 mag_u16_t
#define mag_dt_type_int16 mag_i16_t
#define mag_dt_type_uint32 mag_u32_t
#define mag_dt_type_int32 mag_i32_t
#define mag_dt_type_uint64 mag_u64_t
#define mag_dt_type_int64 mag_i64_t
#define mag_dt_type__Bool mag_bool_t /* bool is a macro for _Bool and may expand before pasting */

#define mag_dt_enum_float32 MAG_DTYPE_FLOAT32
#define mag_dt_enum_float16 MAG_DTYPE_FLOAT16
#define mag_dt_enum_bfloat16 MAG_DTYPE_BFLOAT16
#define mag_dt_enum_float8_e4m3fn MAG_DTYPE_FLOAT8_E4M3FN
#define mag_dt_enum_bool MAG_DTYPE_BOOLEAN
#define mag_dt_enum_uint8 MAG_DTYPE_UINT8
#define mag_dt_enum_int8 MAG_DTYPE_INT8
#define mag_dt_enum_uint16 MAG_DTYPE_UINT16
#define mag_dt_enum_int16 MAG_DTYPE_INT16
#define mag_dt_enum_uint32 MAG_DTYPE_UINT32
#define mag_dt_enum_int32 MAG_DTYPE_INT32
#define mag_dt_enum_uint64 MAG_DTYPE_UINT64
#define mag_dt_enum_int64 MAG_DTYPE_INT64

#define mag_dt_zero_float32 0.f
#define mag_dt_zero_float16 MAG_FLOAT16_ZERO
#define mag_dt_zero_bfloat16 MAG_BFLOAT16_ZERO
#define mag_dt_zero_float8_e4m3fn MAG_FLOAT8_E4M3FN_ZERO
#define mag_dt_one_float32 1.f
#define mag_dt_one_float16 MAG_FLOAT16_ONE
#define mag_dt_one_bfloat16 MAG_BFLOAT16_ONE
#define mag_dt_one_float8_e4m3fn MAG_FLOAT8_E4M3FN_ONE
#define mag_dt_zero_uint8 0
#define mag_dt_zero_int8 0
#define mag_dt_zero_uint16 0
#define mag_dt_zero_int16 0
#define mag_dt_zero_uint32 0
#define mag_dt_zero_int32 0
#define mag_dt_zero_uint64 0
#define mag_dt_zero_int64 0
#define mag_dt_one_uint8 1
#define mag_dt_one_int8 1
#define mag_dt_one_uint16 1
#define mag_dt_one_int16 1
#define mag_dt_one_uint32 1
#define mag_dt_one_int32 1
#define mag_dt_one_uint64 1
#define mag_dt_one_int64 1

#define mag_dt_sfx_float32 f32
#define mag_dt_sfx_float16 f16
#define mag_dt_sfx_bfloat16 bf16
#define mag_dt_sfx_float8_e4m3fn f8_e4m3fn
#define mag_dt_to_f32_float32 mag_cvt_nop
#define mag_dt_to_f32_float16 mag_float16_to_float32
#define mag_dt_to_f32_bfloat16 mag_bfloat16_to_float32
#define mag_dt_to_f32_float8_e4m3fn mag_float8_e4m3fn_to_float32
#define mag_dt_from_f32_float32 mag_cvt_nop
#define mag_dt_from_f32_float16 mag_float32_to_float16
#define mag_dt_from_f32_bfloat16 mag_float32_to_bfloat16
#define mag_dt_from_f32_float8_e4m3fn mag_float32_to_float8_e4m3fn
#define mag_dt_vld_float32 mag_vf32_loadu_f32
#define mag_dt_vld_float16 mag_vf32_loadu_f16
#define mag_dt_vld_bfloat16 mag_vf32_loadu_bf16
#define mag_dt_vld_float8_e4m3fn mag_vf32_loadu_float8_e4m3fn
#define mag_dt_vst_float32 mag_vf32_storeu_f32
#define mag_dt_vst_float16 mag_vf32_storeu_f16
#define mag_dt_vst_bfloat16 mag_vf32_storeu_bf16
#define mag_dt_vst_float8_e4m3fn mag_vf32_storeu_float8_e4m3fn

/* int: sign, wide, min, max */
#define mag_dt_sign_uint8 u
#define mag_dt_sign_int8 i
#define mag_dt_sign_uint16 u
#define mag_dt_sign_int16 i
#define mag_dt_sign_uint32 u
#define mag_dt_sign_int32 i
#define mag_dt_sign_uint64 u
#define mag_dt_sign_int64 i
#define mag_dt_wide_uint8 mag_u64_t
#define mag_dt_wide_int8 mag_i64_t
#define mag_dt_wide_uint16 mag_u64_t
#define mag_dt_wide_int16 mag_i64_t
#define mag_dt_wide_uint32 mag_u64_t
#define mag_dt_wide_int32 mag_i64_t
#define mag_dt_wide_uint64 mag_u64_t
#define mag_dt_wide_int64 mag_i64_t
#define mag_dt_min_uint8 0
#define mag_dt_min_int8 INT8_MIN
#define mag_dt_min_uint16 0
#define mag_dt_min_int16 INT16_MIN
#define mag_dt_min_uint32 0
#define mag_dt_min_int32 INT32_MIN
#define mag_dt_min_uint64 0
#define mag_dt_min_int64 INT64_MIN
#define mag_dt_max_uint8 MAG_U8_MAX
#define mag_dt_max_int8 MAG_I8_MAX
#define mag_dt_max_uint16 MAG_U16_MAX
#define mag_dt_max_int16 MAG_I16_MAX
#define mag_dt_max_uint32 MAG_U32_MAX
#define mag_dt_max_int32 MAG_I32_MAX
#define mag_dt_max_uint64 MAG_U64_MAX
#define mag_dt_max_int64 MAG_I64_MAX


/* uint: unsigned type of the same width; scalar: mag_scalar_as_<scalar> accessor for op parameters */
#define mag_dt_uint_float32 mag_u32_t
#define mag_dt_uint_float16 mag_u16_t
#define mag_dt_uint_bfloat16 mag_u16_t
#define mag_dt_uint_float8_e4m3fn mag_u8_t
#define mag_dt_uint_uint8 mag_u8_t
#define mag_dt_uint_int8 mag_u8_t
#define mag_dt_uint_uint16 mag_u16_t
#define mag_dt_uint_int16 mag_u16_t
#define mag_dt_uint_uint32 mag_u32_t
#define mag_dt_uint_int32 mag_u32_t
#define mag_dt_uint_uint64 mag_u64_t
#define mag_dt_uint_int64 mag_u64_t
#define mag_dt_scalar_float32 float64
#define mag_dt_scalar_float16 float64
#define mag_dt_scalar_bfloat16 float64
#define mag_dt_scalar_float8_e4m3fn float64
#define mag_dt_scalar_uint8 uint64
#define mag_dt_scalar_int8 int64
#define mag_dt_scalar_uint16 uint64
#define mag_dt_scalar_int16 int64
#define mag_dt_scalar_uint32 uint64
#define mag_dt_scalar_int32 int64
#define mag_dt_scalar_uint64 uint64
#define mag_dt_scalar_int64 int64
#define mag_scalar_as_dt_(S, v) mag_scalar_as_##S(v)
#define mag_dt_scalar_as(TF, v) mag_dt_call(mag_scalar_as_dt_, mag_dt(scalar, TF), v)

#define mag_lut_entry_(TF, fn) [mag_dt(enum, TF)] = &fn##_##TF,
#define mag_lut_same_(TF, fn) [mag_dt(enum, TF)] = &fn,
#define MAG_LUT_FLOAT(fn) MAG_DTYPES_FLOAT(mag_lut_entry_, fn)
#define MAG_LUT_INT(fn) MAG_DTYPES_INT(mag_lut_entry_, fn)
#define MAG_LUT_BOOL(fn) [MAG_DTYPE_BOOLEAN] = &fn##_bool,
#define MAG_LUT_BOOL_AS_UINT8(fn) [MAG_DTYPE_BOOLEAN] = &fn##_uint8, /* bool is stored as uint8 */
#define MAG_LUT_NUMERIC(fn) MAG_LUT_FLOAT(fn) MAG_LUT_INT(fn) /* every dtype but bool */
#define MAG_LUT_ALL(fn) MAG_LUT_FLOAT(fn) MAG_LUT_BOOL_AS_UINT8(fn) MAG_LUT_INT(fn)
#define MAG_LUT_FLOAT_SAME(fn) MAG_DTYPES_FLOAT(mag_lut_same_, fn) /* one kernel for every float dtype */
#define MAG_LUT_ALL_SAME(fn) MAG_DTYPES_FLOAT(mag_lut_same_, fn) [MAG_DTYPE_BOOLEAN] = &fn, MAG_DTYPES_INT(mag_lut_same_, fn)

#endif
