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

typedef void (mag_vcast_fn_t)(int64_t numel, void *restrict dst, const void *restrict src);

#define mag_cast_fn_builtin(TDst, x) ((TDst)x)

#define mag_gen_sat_cast_f32_integral(T, LO, HI, LOF, HIF) \
  static MAG_AINLINE T mag_cast_f32_to_##T(float x) { \
    if (mag_unlikely(x != x)) return 0; \
    if (mag_unlikely(x <= LOF)) return LO; \
    if (mag_unlikely(x >= HIF)) return HI; \
    return (T)x; \
  }

mag_gen_sat_cast_f32_integral(uint8_t, 0, UINT8_MAX, 0x0p+0f, 0x1.fep+7f)
mag_gen_sat_cast_f32_integral(int8_t, INT8_MIN, INT8_MAX, -0x1p+7f, 0x1.fcp+6f)
mag_gen_sat_cast_f32_integral(uint16_t, 0, UINT16_MAX, 0x0p+0f, 0x1.fffep+15f)
mag_gen_sat_cast_f32_integral(int16_t, INT16_MIN, INT16_MAX, -0x1p+15f, 0x1.fffcp+14f)
mag_gen_sat_cast_f32_integral(uint32_t, 0, UINT32_MAX, 0x0p+0f, 0x1p+32f)
mag_gen_sat_cast_f32_integral(int32_t, INT32_MIN, INT32_MAX, -0x1p+31f, 0x1p+31f)
mag_gen_sat_cast_f32_integral(uint64_t, 0, UINT64_MAX, 0x0p+0f, 0x1p+64f)
mag_gen_sat_cast_f32_integral(int64_t, INT64_MIN, INT64_MAX, -0x1p+63f, 0x1p+63f)

#undef mag_gen_sat_cast_f32_integral

#define mag_cast_fn_float32_to_int(TDst, x) (mag_cast_f32_to_##TDst(x))
#define mag_cast_fn_float16_to_int(TDst, x) (mag_cast_f32_to_##TDst(mag_float16_to_float32(x)))
#define mag_cast_fn_bfloat16_to_int(TDst, x) (mag_cast_f32_to_##TDst(mag_bfloat16_to_float32(x)))
#define mag_cast_fn_float8_e4m3fn_to_int(TDst, x) (mag_cast_f32_to_##TDst(mag_float8_e4m3fn_to_float32(x)))
#define mag_cast_fn_float32_to_float16(TDst, x) (mag_float32_to_float16(x))
#define mag_cast_fn_float16_to_float32_upcast(TDst, x) ((TDst)mag_float16_to_float32(x))
#define mag_cast_fn_float32_to_bfloat16(TDst, x) (mag_float32_to_bfloat16(x))
#define mag_cast_fn_bfloat16_to_float32_upcast(TDst, x) ((TDst)mag_bfloat16_to_float32(x))
#define mag_cast_fn_float16_to_bfloat16(TDst, x) (mag_float32_to_bfloat16(mag_float16_to_float32(x)))
#define mag_cast_fn_bfloat16_to_float16(TDst, x) (mag_float32_to_float16(mag_bfloat16_to_float32(x)))
#define mag_cast_fn_float32_to_float8_e4m3fn(TDst, x) (mag_float32_to_float8_e4m3fn(x))
#define mag_cast_fn_float8_e4m3fn_to_float32_upcast(TDst, x) ((TDst)mag_float8_e4m3fn_to_float32(x))
#define mag_cast_fn_float16_to_float8_e4m3fn(TDst, x) (mag_float32_to_float8_e4m3fn(mag_float16_to_float32(x)))
#define mag_cast_fn_float8_e4m3fn_to_float16(TDst, x) (mag_float32_to_float16(mag_float8_e4m3fn_to_float32(x)))
#define mag_cast_fn_bfloat16_to_float8_e4m3fn(TDst, x) (mag_float32_to_float8_e4m3fn(mag_bfloat16_to_float32(x)))
#define mag_cast_fn_float8_e4m3fn_to_bfloat16(TDst, x) (mag_float32_to_bfloat16(mag_float8_e4m3fn_to_float32(x)))

#define mag_gen_vcast(TSrc, TDst, F) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_##TDst(int64_t numel, void *restrict dst, const void *restrict src) { \
    TDst *restrict o = (TDst *)dst; \
    const TSrc *restrict x = (const TSrc *)src; \
    for (int64_t i=0; i < numel; ++i) \
      o[i] = F(TDst, x[i]); \
  }

#define mag_gen_vcast_to_bool_arith(TSrc) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_boolean(int64_t numel, void *restrict dst, const void *restrict src) { \
    uint8_t *restrict o = (uint8_t *)dst; \
    const TSrc *restrict x = (const TSrc *)src; \
    for (int64_t i=0; i < numel; ++i) \
      o[i] = (uint8_t)(x[i]!=(TSrc)0); \
  }

mag_gen_vcast_to_bool_arith(float);

static void MAG_HOTPROC mag_vcast_mag_float16_t_to_boolean(int64_t numel, void *restrict dst, const void *restrict src) {
  uint8_t *restrict o = dst;
  const mag_float16_t *restrict x = src;
  for (int64_t i=0; i < numel; ++i)
    o[i] = (uint8_t)(mag_float16_to_float32(x[i]) != 0.0f);
}

static void MAG_HOTPROC mag_vcast_mag_bfloat16_t_to_boolean(int64_t numel, void *restrict dst, const void *restrict src) {
  uint8_t *restrict o = dst;
  const mag_bfloat16_t *restrict x = src;
  for (int64_t i=0; i < numel; ++i)
    o[i] = (uint8_t)(mag_bfloat16_to_float32(x[i]) != 0.0f);
}

static void MAG_HOTPROC mag_vcast_mag_float8_e4m3fn_t_to_boolean(int64_t numel, void *restrict dst, const void *restrict src) {
  uint8_t *restrict o = dst;
  const mag_float8_e4m3fn_t *restrict x = src;
  for (int64_t i=0; i < numel; ++i)
    o[i] = (uint8_t)(mag_float8_e4m3fn_to_float32(x[i]) != 0.0f);
}


mag_gen_vcast_to_bool_arith(uint8_t);
mag_gen_vcast_to_bool_arith(int8_t);
mag_gen_vcast_to_bool_arith(uint16_t);
mag_gen_vcast_to_bool_arith(int16_t);
mag_gen_vcast_to_bool_arith(uint32_t);
mag_gen_vcast_to_bool_arith(int32_t);
mag_gen_vcast_to_bool_arith(uint64_t);
mag_gen_vcast_to_bool_arith(int64_t);

#undef mag_gen_vcast_to_bool_arith

mag_gen_vcast(float, float, mag_cast_fn_builtin)
mag_gen_vcast(float, uint8_t, mag_cast_fn_float32_to_int)
mag_gen_vcast(float, int8_t, mag_cast_fn_float32_to_int)
mag_gen_vcast(float, uint16_t, mag_cast_fn_float32_to_int)
mag_gen_vcast(float, int16_t, mag_cast_fn_float32_to_int)
mag_gen_vcast(float, uint32_t, mag_cast_fn_float32_to_int)
mag_gen_vcast(float, int32_t, mag_cast_fn_float32_to_int)
mag_gen_vcast(float, uint64_t, mag_cast_fn_float32_to_int)
mag_gen_vcast(float, int64_t, mag_cast_fn_float32_to_int)

mag_gen_vcast(mag_float16_t, mag_float16_t, mag_cast_fn_builtin)

mag_gen_vcast(mag_bfloat16_t, mag_bfloat16_t, mag_cast_fn_builtin)

mag_gen_vcast(mag_float8_e4m3fn_t, mag_float8_e4m3fn_t, mag_cast_fn_builtin)

mag_gen_vcast(uint8_t, float, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(uint8_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(uint8_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(uint8_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(uint8_t, int64_t, mag_cast_fn_builtin)

mag_gen_vcast(int8_t, float, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(int8_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(int8_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(int8_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(int8_t, int64_t, mag_cast_fn_builtin)

mag_gen_vcast(uint16_t, float, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(uint16_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(uint16_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(uint16_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(uint16_t, int64_t, mag_cast_fn_builtin)

mag_gen_vcast(int16_t, float, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(int16_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(int16_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(int16_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(int16_t, int64_t, mag_cast_fn_builtin)

mag_gen_vcast(uint32_t, float, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(uint32_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(uint32_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(uint32_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(uint32_t, int64_t, mag_cast_fn_builtin)

mag_gen_vcast(int32_t, float, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(int32_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(int32_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(int32_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(int32_t, int64_t, mag_cast_fn_builtin)

mag_gen_vcast(uint64_t, float, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(uint64_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(uint64_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(uint64_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(uint64_t, int64_t, mag_cast_fn_builtin)

mag_gen_vcast(int64_t, float, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, mag_float16_t, mag_cast_fn_float32_to_float16)
mag_gen_vcast(int64_t, mag_bfloat16_t, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast(int64_t, mag_float8_e4m3fn_t, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast(int64_t, uint8_t, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, int8_t, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, uint16_t, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, int16_t, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, uint32_t, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, int32_t, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, uint64_t, mag_cast_fn_builtin)
mag_gen_vcast(int64_t, int64_t, mag_cast_fn_builtin)

#undef mag_gen_vcast

static MAG_AINLINE mag_vf32_t mag_vcast_ld_f32(const float *p) { return mag_vf32_loadu(p); }
static MAG_AINLINE void mag_vcast_st_f32(float *p, mag_vf32_t v) { mag_vf32_storeu(p, v); }

static MAG_AINLINE void mag_vcast_st_bf16(mag_bfloat16_t *p, mag_vf32_t v) { mag_vf32_storeu_bf16(p, v); }

#define mag_gen_vcast_simd(TSrc, TDst, LOAD, STORE, F) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_##TDst(int64_t numel, void *restrict dst, const void *restrict src) { \
    TDst *restrict o = (TDst *)dst; \
    const TSrc *restrict x = (const TSrc *)src; \
    int64_t i=0; \
    for (; i+MAG_VF32_LANES <= numel; i += MAG_VF32_LANES) \
      STORE(o+i, LOAD(x+i)); \
    for (; i < numel; ++i) \
      o[i] = F(TDst, x[i]); \
  }

mag_gen_vcast_simd(float, mag_float16_t, mag_vcast_ld_f32, mag_vf32_storeu_f16, mag_cast_fn_float32_to_float16)
mag_gen_vcast_simd(float, mag_bfloat16_t, mag_vcast_ld_f32, mag_vcast_st_bf16, mag_cast_fn_float32_to_bfloat16)
mag_gen_vcast_simd(float, mag_float8_e4m3fn_t, mag_vcast_ld_f32, mag_vf32_storeu_float8_e4m3fn, mag_cast_fn_float32_to_float8_e4m3fn)
mag_gen_vcast_simd(mag_float16_t, float, mag_vf32_loadu_f16, mag_vcast_st_f32, mag_cast_fn_float16_to_float32_upcast)
mag_gen_vcast_simd(mag_float16_t, mag_bfloat16_t, mag_vf32_loadu_f16, mag_vcast_st_bf16, mag_cast_fn_float16_to_bfloat16)
mag_gen_vcast_simd(mag_float16_t, mag_float8_e4m3fn_t, mag_vf32_loadu_f16, mag_vf32_storeu_float8_e4m3fn, mag_cast_fn_float16_to_float8_e4m3fn)
mag_gen_vcast_simd(mag_bfloat16_t, float, mag_vf32_loadu_bf16, mag_vcast_st_f32, mag_cast_fn_bfloat16_to_float32_upcast)
mag_gen_vcast_simd(mag_bfloat16_t, mag_float16_t, mag_vf32_loadu_bf16, mag_vf32_storeu_f16, mag_cast_fn_bfloat16_to_float16)
mag_gen_vcast_simd(mag_bfloat16_t, mag_float8_e4m3fn_t, mag_vf32_loadu_bf16, mag_vf32_storeu_float8_e4m3fn, mag_cast_fn_bfloat16_to_float8_e4m3fn)
mag_gen_vcast_simd(mag_float8_e4m3fn_t, float, mag_vf32_loadu_float8_e4m3fn, mag_vcast_st_f32, mag_cast_fn_float8_e4m3fn_to_float32_upcast)
mag_gen_vcast_simd(mag_float8_e4m3fn_t, mag_float16_t, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_f16, mag_cast_fn_float8_e4m3fn_to_float16)
mag_gen_vcast_simd(mag_float8_e4m3fn_t, mag_bfloat16_t, mag_vf32_loadu_float8_e4m3fn, mag_vcast_st_bf16, mag_cast_fn_float8_e4m3fn_to_bfloat16)

#undef mag_gen_vcast_simd

#define mag_gen_vcast_via_f32(TSrc, TDst, LOAD) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_##TDst(int64_t numel, void *restrict dst, const void *restrict src) { \
    TDst *restrict o = (TDst *)dst; \
    const TSrc *restrict x = (const TSrc *)src; \
    mag_alignas(64) float buf[512]; \
    for (int64_t i=0; i < numel; i += 512) { \
      int64_t n = mag_vmin(numel-i, 512), j=0; \
      for (; j+MAG_VF32_LANES <= n; j += MAG_VF32_LANES) \
        mag_vf32_storeu(buf+j, LOAD(x+i+j)); \
      for (; j < n; ++j) \
        buf[j] = mag_cast_fn_##TSrc##_to_f32(x[i+j]); \
      mag_vcast_float_to_##TDst(n, o+i, buf); \
    } \
  }

#define mag_cast_fn_mag_float16_t_to_f32(x) mag_float16_to_float32(x)
#define mag_cast_fn_mag_bfloat16_t_to_f32(x) mag_bfloat16_to_float32(x)
#define mag_cast_fn_mag_float8_e4m3fn_t_to_f32(x) mag_float8_e4m3fn_to_float32(x)

#define mag_gen_vcast_via_f32_all(TSrc, LOAD) \
  mag_gen_vcast_via_f32(TSrc, uint8_t, LOAD) \
  mag_gen_vcast_via_f32(TSrc, int8_t, LOAD) \
  mag_gen_vcast_via_f32(TSrc, uint16_t, LOAD) \
  mag_gen_vcast_via_f32(TSrc, int16_t, LOAD) \
  mag_gen_vcast_via_f32(TSrc, uint32_t, LOAD) \
  mag_gen_vcast_via_f32(TSrc, int32_t, LOAD) \
  mag_gen_vcast_via_f32(TSrc, uint64_t, LOAD) \
  mag_gen_vcast_via_f32(TSrc, int64_t, LOAD)

mag_gen_vcast_via_f32_all(mag_float16_t, mag_vf32_loadu_f16)
mag_gen_vcast_via_f32_all(mag_bfloat16_t, mag_vf32_loadu_bf16)
mag_gen_vcast_via_f32_all(mag_float8_e4m3fn_t, mag_vf32_loadu_float8_e4m3fn)

#undef mag_gen_vcast_via_f32_all
#undef mag_cast_fn_mag_float16_t_to_f32
#undef mag_cast_fn_mag_bfloat16_t_to_f32
#undef mag_cast_fn_mag_float8_e4m3fn_t_to_f32
#undef mag_gen_vcast_via_f32

static mag_vcast_fn_t *const mag_cast_table_2D[MAG_DTYPE__NUM][MAG_DTYPE__NUM] = {
  [MAG_DTYPE_FLOAT32] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_float_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_float_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_float_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_float_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_float_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_float_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_float_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_float_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_float_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_float_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_float_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_float_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_float_to_int64_t,
  },
  [MAG_DTYPE_FLOAT16] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_mag_float16_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_mag_float16_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_mag_float16_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_mag_float16_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_mag_float16_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_mag_float16_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_mag_float16_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_mag_float16_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_mag_float16_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_mag_float16_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_mag_float16_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_mag_float16_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_mag_float16_t_to_int64_t,
  },
  [MAG_DTYPE_BFLOAT16] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_mag_bfloat16_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_mag_bfloat16_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_mag_bfloat16_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_mag_bfloat16_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_mag_bfloat16_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_mag_bfloat16_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_mag_bfloat16_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_mag_bfloat16_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_mag_bfloat16_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_mag_bfloat16_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_mag_bfloat16_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_mag_bfloat16_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_mag_bfloat16_t_to_int64_t,
  },
  [MAG_DTYPE_FLOAT8_E4M3FN] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_mag_float8_e4m3fn_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_mag_float8_e4m3fn_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_mag_float8_e4m3fn_t_to_mag_bfloat16_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_mag_float8_e4m3fn_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_mag_float8_e4m3fn_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_mag_float8_e4m3fn_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_mag_float8_e4m3fn_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_mag_float8_e4m3fn_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_mag_float8_e4m3fn_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_mag_float8_e4m3fn_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_mag_float8_e4m3fn_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_mag_float8_e4m3fn_t_to_int64_t,
  },
  [MAG_DTYPE_BOOLEAN] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_uint8_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_uint8_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_uint8_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_uint8_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_uint8_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_uint8_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_uint8_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_uint8_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_uint8_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_uint8_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_uint8_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_uint8_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_uint8_t_to_int64_t,
  },
  [MAG_DTYPE_UINT8] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_uint8_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_uint8_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_uint8_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_uint8_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_uint8_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_uint8_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_uint8_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_uint8_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_uint8_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_uint8_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_uint8_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_uint8_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_uint8_t_to_int64_t,
  },
  [MAG_DTYPE_INT8] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_int8_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_int8_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_int8_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_int8_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_int8_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_int8_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_int8_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_int8_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_int8_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_int8_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_int8_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_int8_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_int8_t_to_int64_t,
  },
  [MAG_DTYPE_UINT16] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_uint16_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_uint16_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_uint16_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_uint16_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_uint16_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_uint16_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_uint16_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_uint16_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_uint16_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_uint16_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_uint16_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_uint16_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_uint16_t_to_int64_t,
  },
  [MAG_DTYPE_INT16] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_int16_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_int16_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_int16_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_int16_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_int16_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_int16_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_int16_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_int16_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_int16_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_int16_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_int16_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_int16_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_int16_t_to_int64_t,
  },
  [MAG_DTYPE_UINT32] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_uint32_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_uint32_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_uint32_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_uint32_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_uint32_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_uint32_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_uint32_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_uint32_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_uint32_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_uint32_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_uint32_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_uint32_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_uint32_t_to_int64_t,
  },
  [MAG_DTYPE_INT32] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_int32_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_int32_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_int32_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_int32_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_int32_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_int32_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_int32_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_int32_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_int32_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_int32_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_int32_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_int32_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_int32_t_to_int64_t,
  },
  [MAG_DTYPE_UINT64] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_uint64_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_uint64_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_uint64_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_uint64_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_uint64_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_uint64_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_uint64_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_uint64_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_uint64_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_uint64_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_uint64_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_uint64_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_uint64_t_to_int64_t,
  },
  [MAG_DTYPE_INT64] = {
    [MAG_DTYPE_FLOAT32] = mag_vcast_int64_t_to_float,
    [MAG_DTYPE_FLOAT16] = mag_vcast_int64_t_to_mag_float16_t,
    [MAG_DTYPE_BFLOAT16] = mag_vcast_int64_t_to_mag_bfloat16_t,
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_int64_t_to_mag_float8_e4m3fn_t,
    [MAG_DTYPE_BOOLEAN] = mag_vcast_int64_t_to_boolean,
    [MAG_DTYPE_UINT8] = mag_vcast_int64_t_to_uint8_t,
    [MAG_DTYPE_INT8] = mag_vcast_int64_t_to_int8_t,
    [MAG_DTYPE_UINT16] = mag_vcast_int64_t_to_uint16_t,
    [MAG_DTYPE_INT16] = mag_vcast_int64_t_to_int16_t,
    [MAG_DTYPE_UINT32] = mag_vcast_int64_t_to_uint32_t,
    [MAG_DTYPE_INT32] = mag_vcast_int64_t_to_int32_t,
    [MAG_DTYPE_UINT64] = mag_vcast_int64_t_to_uint64_t,
    [MAG_DTYPE_INT64] = mag_vcast_int64_t_to_int64_t,
  },
};

static MAG_HOTPROC mag_status_t mag_cast_generic(mag_error_t *err, const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  mag_dtype_t src = x->meta.dtype;
  mag_dtype_t dst = r->meta.dtype;
  const mag_type_traits_t *msrc = mag_type_trait(src);
  const mag_type_traits_t *mdst = mag_type_trait(dst);
  mag_vcast_fn_t *kernel = mag_cast_table_2D[src][dst];
  if (mag_unlikely(!(kernel != NULL))) {
    return mag_set_error(err, MAG_ERR_KERNEL, "cast: no kernel found for type cast from '%s' to '%s'.", msrc->name, mdst->name);
  }
  uint8_t *br = (uint8_t *)mag_tensor_data_ptr_mut(r);
  const uint8_t *bx = (const uint8_t *)mag_tensor_data_ptr(x);
  int64_t nbs = (int64_t)msrc->size;
  int64_t nbd = (int64_t)mdst->size;
  int64_t total = r->meta.numel;
  int64_t tc = payload->thread_num;
  int64_t ti = payload->thread_idx;
  int64_t chunk = (total + tc - 1)/tc;
  int64_t ra = ti*chunk;
  int64_t rb = mag_vmin(ra + chunk, total);
  if (mag_unlikely(rb <= ra)) return MAG_OK;
  if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { /* TODO: can be relaxed to non-shape equality */
    void *pr = br + ra*nbd;
    const void *px = bx + ra*nbs;
    mag_bnd_chk(px, x->storage->base, x->storage->size);
    mag_bnd_chk(pr, r->storage->base, r->storage->size);
    (*kernel)(rb-ra, pr, px);
    return MAG_OK;
  }
  /* We work in byte granularity and compute pointer offsets manually to avoid a generic for this stub function */
  mag_coords_iter_t cr, cx;
  mag_coords_iter_init(&cr, &r->meta.coords);
  mag_coords_iter_init(&cx, &x->meta.coords);
  for (int64_t i=ra; i < rb; ++i) { /* TODO: Optimize - Slow with the single indirect call for each element */
    int64_t ri, xi;
    mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi);
    void *pr = br + ri*nbd;
    const void *px = bx + xi*nbs;
    mag_bnd_chk(px, x->storage->base, x->storage->size);
    mag_bnd_chk(pr, r->storage->base, r->storage->size);
    (*kernel)(1, pr, px);
  }
  return MAG_OK;
}
