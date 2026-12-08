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

#define MAG_MM_T(S) mag_mm_T_##S
#define MAG_MM_LD(S) mag_mm_ld_##S
#define MAG_MM_ST(S) mag_mm_st_##S
#define MAG_MM_S2F(S) mag_mm_s2f_##S
#define MAG_MM_F2S(S) mag_mm_f2s_##S
#define MAG_MM_KV(S) mag_mm_kv_##S
#define MAG_MM_KL(S) mag_mm_kl_##S
#define MAG_MM_KLD(S) mag_mm_kld_##S
#define MAG_MM_KDOT(S) mag_mm_kdot_##S

#define mag_mm_kdot_fma(acc, a, b) mag_vf32_fmadd(a, b, acc)

#define mag_mm_T_f32 mag_f32_t
#define mag_mm_ld_f32 mag_vf32_loadu
#define mag_mm_st_f32 mag_vf32_storeu
#define mag_mm_s2f_f32 mag_cvt_nop
#define mag_mm_f2s_f32 mag_cvt_nop
#define mag_mm_kv_f32 mag_vf32_t
#define mag_mm_kl_f32 MAG_VF32_LANES
#define mag_mm_kld_f32 mag_vf32_loadu
#define mag_mm_kdot_f32 mag_mm_kdot_fma

#define mag_mm_T_f16 mag_float16_t
#define mag_mm_ld_f16 mag_vf32_loadu_f16
#define mag_mm_st_f16 mag_vf32_storeu_f16
#define mag_mm_s2f_f16 mag_float16_to_float32
#define mag_mm_f2s_f16 mag_float32_to_float16
#define mag_mm_kv_f16 mag_vf32_t
#define mag_mm_kl_f16 MAG_VF32_LANES
#define mag_mm_kld_f16 mag_vf32_loadu_f16
#define mag_mm_kdot_f16 mag_mm_kdot_fma

#define mag_mm_T_bf16w mag_bfloat16_t
#define mag_mm_ld_bf16w mag_vf32_loadu_bf16
#define mag_mm_st_bf16w mag_vf32_storeu_bf16
#define mag_mm_s2f_bf16w mag_bfloat16_to_float32
#define mag_mm_f2s_bf16w mag_float32_to_bfloat16
#define mag_mm_kv_bf16w mag_vf32_t
#define mag_mm_kl_bf16w MAG_VF32_LANES
#define mag_mm_kld_bf16w mag_vf32_loadu_bf16
#define mag_mm_kdot_bf16w mag_mm_kdot_fma

#define mag_mm_T_bf16 mag_bfloat16_t
#define mag_mm_ld_bf16 mag_vf32_loadu_bf16
#define mag_mm_st_bf16 mag_vf32_storeu_bf16
#define mag_mm_s2f_bf16 mag_bfloat16_to_float32
#define mag_mm_f2s_bf16 mag_float32_to_bfloat16
#if MAG_HAS_NATIVE_DPBF16
  #define mag_mm_kv_bf16 mag_vbf16_t
  #define mag_mm_kl_bf16 MAG_VBF16_LANES
  #define mag_mm_kld_bf16 mag_vbf16_loadu
  #define mag_mm_kdot_bf16 mag_vf32_dpbf16
#else
  #define mag_mm_kv_bf16 mag_vf32_t
  #define mag_mm_kl_bf16 MAG_VF32_LANES
  #define mag_mm_kld_bf16 mag_vf32_loadu_bf16
  #define mag_mm_kdot_bf16 mag_mm_kdot_fma
#endif

#define mag_mm_T_e4m3 mag_float8_e4m3fn_t
#define mag_mm_ld_e4m3 mag_vf32_loadu_float8_e4m3fn
#define mag_mm_st_e4m3 mag_vf32_storeu_float8_e4m3fn
#define mag_mm_s2f_e4m3 mag_float8_e4m3fn_to_float32
#define mag_mm_f2s_e4m3 mag_float32_to_float8_e4m3fn
#define mag_mm_kv_e4m3 mag_vf32_t
#define mag_mm_kl_e4m3 MAG_VF32_LANES
#define mag_mm_kld_e4m3 mag_vf32_loadu_float8_e4m3fn
#define mag_mm_kdot_e4m3 mag_mm_kdot_fma

#define mag_mm_instantiate_storage(GEN) GEN(f32) GEN(f16) GEN(bf16) GEN(e4m3)
#define mag_mm_instantiate(GEN) mag_mm_instantiate_storage(GEN) GEN(bf16w)
#define mag_mm_lut(PREFIX, BF) { \
    [MAG_DTYPE_FLOAT32] = &PREFIX##f32, \
    [MAG_DTYPE_FLOAT16] = &PREFIX##f16, \
    [MAG_DTYPE_BFLOAT16] = &PREFIX##BF, \
    [MAG_DTYPE_FLOAT8_E4M3FN] = &PREFIX##e4m3 \
  }

typedef void (mag_mm_rowdot_t)(mag_i64_t R, mag_i64_t K, void *pr, const void *prows, mag_i64_t rs, const void *pvec);
#define mag_mm_rowdot_impl(S) \
  static MAG_HOTPROC void mag_mm_rowdot_##S(mag_i64_t R, mag_i64_t K, void *pr, const void *prows, mag_i64_t rs, const void *pvec) { \
    MAG_MM_T(S) *restrict r = (MAG_MM_T(S) *)pr; \
    const MAG_MM_T(S) *x = (const MAG_MM_T(S) *)prows; \
    const MAG_MM_T(S) *v = (const MAG_MM_T(S) *)pvec; \
    const mag_i64_t L = MAG_MM_KL(S); \
    mag_i64_t i = 0; \
    for (; i+3 < R; i += 4) { \
      const MAG_MM_T(S) *x0 = x + (i+0)*rs, *x1 = x + (i+1)*rs, *x2 = x + (i+2)*rs, *x3 = x + (i+3)*rs; \
      mag_vf32_t a0 = mag_vf32_zero(), a1 = mag_vf32_zero(), a2 = mag_vf32_zero(), a3 = mag_vf32_zero(); \
      mag_i64_t k = 0; \
      for (; k+L-1 < K; k += L) { \
        MAG_MM_KV(S) vv = MAG_MM_KLD(S)(v + k); \
        a0 = MAG_MM_KDOT(S)(a0, MAG_MM_KLD(S)(x0 + k), vv); \
        a1 = MAG_MM_KDOT(S)(a1, MAG_MM_KLD(S)(x1 + k), vv); \
        a2 = MAG_MM_KDOT(S)(a2, MAG_MM_KLD(S)(x2 + k), vv); \
        a3 = MAG_MM_KDOT(S)(a3, MAG_MM_KLD(S)(x3 + k), vv); \
      } \
      mag_f32_t s0 = mag_vf32_reduce_add(a0), s1 = mag_vf32_reduce_add(a1), s2 = mag_vf32_reduce_add(a2), s3 = mag_vf32_reduce_add(a3); \
      for (; k < K; ++k) { \
        mag_f32_t vk = MAG_MM_S2F(S)(v[k]); \
        s0 += MAG_MM_S2F(S)(x0[k])*vk; \
        s1 += MAG_MM_S2F(S)(x1[k])*vk; \
        s2 += MAG_MM_S2F(S)(x2[k])*vk; \
        s3 += MAG_MM_S2F(S)(x3[k])*vk; \
      } \
      r[i+0] = MAG_MM_F2S(S)(s0); \
      r[i+1] = MAG_MM_F2S(S)(s1); \
      r[i+2] = MAG_MM_F2S(S)(s2); \
      r[i+3] = MAG_MM_F2S(S)(s3); \
    } \
    for (; i < R; ++i) { \
      const MAG_MM_T(S) *x0 = x + i*rs; \
      mag_vf32_t a0 = mag_vf32_zero(), a1 = mag_vf32_zero(); \
      mag_i64_t k = 0; \
      for (; k+2*L-1 < K; k += 2*L) { \
        a0 = MAG_MM_KDOT(S)(a0, MAG_MM_KLD(S)(x0 + k), MAG_MM_KLD(S)(v + k)); \
        a1 = MAG_MM_KDOT(S)(a1, MAG_MM_KLD(S)(x0 + k + L), MAG_MM_KLD(S)(v + k + L)); \
      } \
      for (; k+L-1 < K; k += L) \
        a0 = MAG_MM_KDOT(S)(a0, MAG_MM_KLD(S)(x0 + k), MAG_MM_KLD(S)(v + k)); \
      mag_f32_t s0 = mag_vf32_reduce_add(mag_vf32_add(a0, a1)); \
      for (; k < K; ++k) s0 += MAG_MM_S2F(S)(x0[k])*MAG_MM_S2F(S)(v[k]); \
      r[i] = MAG_MM_F2S(S)(s0); \
    } \
  }
mag_mm_instantiate(mag_mm_rowdot_impl)
#undef mag_mm_rowdot_impl

typedef void (mag_mm_rowdot_strided_t)(mag_i64_t R, mag_i64_t K, void *pr, const void *prows, mag_i64_t rs, mag_i64_t ks, const void *pvec, mag_i64_t vs);
#define mag_mm_rowdot_strided_impl(S) \
  static MAG_HOTPROC void mag_mm_rowdot_strided_##S(mag_i64_t R, mag_i64_t K, void *pr, const void *prows, mag_i64_t rs, mag_i64_t ks, const void *pvec, mag_i64_t vs) { \
    MAG_MM_T(S) *restrict r = (MAG_MM_T(S) *)pr; \
    const MAG_MM_T(S) *x = (const MAG_MM_T(S) *)prows; \
    const MAG_MM_T(S) *v = (const MAG_MM_T(S) *)pvec; \
    for (mag_i64_t i=0; i < R; ++i) { \
      mag_f32_t acc = 0.f; \
      for (mag_i64_t k=0; k < K; ++k) acc += MAG_MM_S2F(S)(x[i*rs + k*ks])*MAG_MM_S2F(S)(v[k*vs]); \
      r[i] = MAG_MM_F2S(S)(acc); \
    } \
  }
mag_mm_instantiate_storage(mag_mm_rowdot_strided_impl)
#undef mag_mm_rowdot_strided_impl

static mag_mm_rowdot_t *const mag_mm_lut_rowdot[4] = mag_mm_lut(mag_mm_rowdot_, bf16);
static mag_mm_rowdot_strided_t *const mag_mm_lut_rowdot_strided[4] = mag_mm_lut(mag_mm_rowdot_strided_, bf16);
