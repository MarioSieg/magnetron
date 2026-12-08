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

#define mag_gemm_align_up(x) mag_align_up(x, MAG_MM_SCRATCH_ALIGN)

#if defined(__AVX512F__)
  #define MAG_GEMM_MR 8
  #define MAG_GEMM_NRV 2
#elif defined(__AVX2__)
  #define MAG_GEMM_MR 6
  #define MAG_GEMM_NRV 2
#elif (defined(__aarch64__) && defined(__ARM_NEON)) || defined(_M_ARM64)
  #define MAG_GEMM_MR 8
  #define MAG_GEMM_NRV 3
#elif defined(__loongarch_asx)
  #define MAG_GEMM_MR 6
  #define MAG_GEMM_NRV 2
#elif defined(__SSE2__) || defined(__loongarch_sx)
  #define MAG_GEMM_MR 6
  #define MAG_GEMM_NRV 2
#else
  #define MAG_GEMM_MR 4
  #define MAG_GEMM_NRV 1
#endif
#define MAG_GEMM_NR (MAG_GEMM_NRV*MAG_VF32_LANES)

#ifndef MAG_GEMM_KC
  #define MAG_GEMM_KC 256
#endif
#ifndef MAG_GEMM_MC
  #define MAG_GEMM_MC 192
#endif
#ifndef MAG_GEMM_NC
  #define MAG_GEMM_NC 256
#endif
#ifndef MAG_GEMM_TILES_PER_THREAD
  #define MAG_GEMM_TILES_PER_THREAD 4
#endif
#ifndef MAG_GEMM_MIN_TILE_FLOPS
  #define MAG_GEMM_MIN_TILE_FLOPS (1<<20)
#endif
#ifndef MAG_GEMM_THIN_MIN_TILE_BYTES
  #define MAG_GEMM_THIN_MIN_TILE_BYTES (256<<10)
#endif
#define MAG_GEMM_MIN_MT (MAG_GEMM_MR*4)
#define MAG_GEMM_MIN_NT (MAG_GEMM_NR*2)
#define mag_gemm_round_up(x, m) (((x)+(m)-1)/(m)*(m))

#if MAG_GEMM_MR == 4
  #define mag_gemm_unroll_mr(X) X(0) X(1) X(2) X(3)
#elif MAG_GEMM_MR == 6
  #define mag_gemm_unroll_mr(X) X(0) X(1) X(2) X(3) X(4) X(5)
#elif MAG_GEMM_MR == 8
  #define mag_gemm_unroll_mr(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#else
  #error "unsupported MAG_GEMM_MR"
#endif

#if MAG_GEMM_NRV == 1
  #define mag_gemm_unroll_nrv(X, i) X(i, 0)
#elif MAG_GEMM_NRV == 2
  #define mag_gemm_unroll_nrv(X, i) X(i, 0) X(i, 1)
#elif MAG_GEMM_NRV == 3
  #define mag_gemm_unroll_nrv(X, i) X(i, 0) X(i, 1) X(i, 2)
#else
  #error "unsupported MAG_GEMM_NRV"
#endif


static MAG_NOINLINE void mag_gemm_out_edge(const mag_f32_t *tmp, const mag_f32_t *cin, mag_i64_t ldcin, void *out, mag_i64_t ldo, mag_i64_t mv, mag_i64_t nv, mag_dtype_t odt) {
  for (mag_i64_t i=0; i < mv; ++i) {
    for (mag_i64_t j=0; j < nv; ++j) {
      mag_f32_t v = tmp[i*MAG_GEMM_NR + j] + (cin ? cin[i*ldcin + j] : 0.f);
      mag_i64_t o = i*ldo + j;
      switch (odt) {
        case MAG_DTYPE_FLOAT32: ((mag_f32_t *)out)[o] = v; break;
        case MAG_DTYPE_FLOAT16: ((mag_float16_t *)out)[o] = mag_float32_to_float16(v); break;
        case MAG_DTYPE_BFLOAT16: ((mag_bfloat16_t *)out)[o] = mag_float32_to_bfloat16(v); break;
        default: ((mag_float8_e4m3fn_t *)out)[o] = mag_float32_to_float8_e4m3fn(v); break;
      }
    }
  }
}

#define mag_gemm_ep_cin(i, j) acc[i][j] = mag_vf32_add(acc[i][j], mag_vf32_loadu(cin + (i)*ldcin + (j)*MAG_VF32_LANES));
#define mag_gemm_ep_cin_row(i) mag_gemm_unroll_nrv(mag_gemm_ep_cin, i)
#define mag_gemm_ep_f32(i, j) mag_vf32_storeu((mag_f32_t *)out + (i)*ldo + (j)*MAG_VF32_LANES, acc[i][j]);
#define mag_gemm_ep_f32_row(i) mag_gemm_unroll_nrv(mag_gemm_ep_f32, i)
#define mag_gemm_ep_f16(i, j) mag_vf32_storeu_f16((mag_float16_t *)out + (i)*ldo + (j)*MAG_VF32_LANES, acc[i][j]);
#define mag_gemm_ep_f16_row(i) mag_gemm_unroll_nrv(mag_gemm_ep_f16, i)
#define mag_gemm_ep_bf16(i, j) mag_vf32_storeu_bf16((mag_bfloat16_t *)out + (i)*ldo + (j)*MAG_VF32_LANES, acc[i][j]);
#define mag_gemm_ep_bf16_row(i) mag_gemm_unroll_nrv(mag_gemm_ep_bf16, i)
#define mag_gemm_ep_e4m3(i, j) mag_vf32_storeu_float8_e4m3fn((mag_float8_e4m3fn_t *)out + (i)*ldo + (j)*MAG_VF32_LANES, acc[i][j]);
#define mag_gemm_ep_e4m3_row(i) mag_gemm_unroll_nrv(mag_gemm_ep_e4m3, i)
#define mag_gemm_ep_tmp(i, j) mag_vf32_storeu(tmp_ + (i)*MAG_GEMM_NR + (j)*MAG_VF32_LANES, acc[i][j]);
#define mag_gemm_ep_tmp_row(i) mag_gemm_unroll_nrv(mag_gemm_ep_tmp, i)
#define mag_gemm_uk_epilogue(acc) \
  if (mag_likely(mv == MAG_GEMM_MR && nv == MAG_GEMM_NR)) { \
    if (cin) { mag_gemm_unroll_mr(mag_gemm_ep_cin_row) } \
    switch (odt) { \
      case MAG_DTYPE_FLOAT32: mag_gemm_unroll_mr(mag_gemm_ep_f32_row) break; \
      case MAG_DTYPE_FLOAT16: mag_gemm_unroll_mr(mag_gemm_ep_f16_row) break; \
      case MAG_DTYPE_BFLOAT16: mag_gemm_unroll_mr(mag_gemm_ep_bf16_row) break; \
      default: mag_gemm_unroll_mr(mag_gemm_ep_e4m3_row) break; \
    } \
  } else { \
    mag_f32_t tmp_[MAG_GEMM_MR*MAG_GEMM_NR]; \
    mag_gemm_unroll_mr(mag_gemm_ep_tmp_row) \
    mag_gemm_out_edge(tmp_, cin, ldcin, out, ldo, mv, nv, odt); \
  }

typedef void (mag_gemm_ukernel_t)(mag_i64_t kc, const void *ap, const void *bp, const mag_f32_t *cin, mag_i64_t ldcin, void *out, mag_i64_t ldo, mag_i64_t mv, mag_i64_t nv, mag_dtype_t odt);

static MAG_HOTPROC void mag_gemm_ukernel_f32(mag_i64_t kc, const void *pap, const void *pbp, const mag_f32_t *cin, mag_i64_t ldcin, void *out, mag_i64_t ldo, mag_i64_t mv, mag_i64_t nv, mag_dtype_t odt) {
  const mag_f32_t *restrict ap = (const mag_f32_t *)pap;
  const mag_f32_t *restrict bp = (const mag_f32_t *)pbp;
  mag_vf32_t acc[MAG_GEMM_MR][MAG_GEMM_NRV];
  #define mag_gemm_uk_zero(i, j) acc[i][j] = mag_vf32_zero();
  #define mag_gemm_uk_zero_row(i) mag_gemm_unroll_nrv(mag_gemm_uk_zero, i)
  mag_gemm_unroll_mr(mag_gemm_uk_zero_row)
  for (mag_i64_t k=0; k < kc; ++k) {
    mag_vf32_t b[MAG_GEMM_NRV];
    #define mag_gemm_uk_loadb(i, j) b[j] = mag_vf32_loadu(bp + (j)*MAG_VF32_LANES);
    mag_gemm_unroll_nrv(mag_gemm_uk_loadb, 0)
    #define mag_gemm_uk_fma(i, j) acc[i][j] = mag_vf32_fmadd(a, b[j], acc[i][j]);
    #define mag_gemm_uk_fma_row(i) { \
      mag_vf32_t a = mag_vf32_broadcast(ap + (i)); \
      mag_gemm_unroll_nrv(mag_gemm_uk_fma, i) \
    }
    mag_gemm_unroll_mr(mag_gemm_uk_fma_row)
    ap += MAG_GEMM_MR;
    bp += MAG_GEMM_NR;
  }
  mag_gemm_uk_epilogue(acc)
  #undef mag_gemm_uk_zero
  #undef mag_gemm_uk_zero_row
  #undef mag_gemm_uk_loadb
  #undef mag_gemm_uk_fma
  #undef mag_gemm_uk_fma_row
}

static MAG_AINLINE void mag_gemm_ukernel(mag_i64_t kc, const mag_f32_t *restrict ap, const mag_f32_t *restrict bp, mag_f32_t *restrict cc, mag_i64_t ldc) {
  mag_gemm_ukernel_f32(kc, ap, bp, cc, ldc, cc, ldc, MAG_GEMM_MR, MAG_GEMM_NR, MAG_DTYPE_FLOAT32);
}

typedef void (mag_gemm_panel_t)(void *restrict dst, const void *src, mag_i64_t R, mag_i64_t RP, mag_i64_t kc, mag_i64_t rs, mag_i64_t ks);
#define mag_gemm_panel_impl(S) \
  static MAG_HOTPROC void mag_gemm_panel_##S(void *restrict pdst, const void *psrc, mag_i64_t R, mag_i64_t RP, mag_i64_t kc, mag_i64_t rs, mag_i64_t ks) { \
    mag_f32_t *restrict dst = (mag_f32_t *)pdst; \
    const MAG_MM_T(S) *src = (const MAG_MM_T(S) *)psrc; \
    const mag_i64_t L = MAG_VF32_LANES; \
    if (rs == 1) { \
      for (mag_i64_t k=0; k < kc; ++k, dst += RP) { \
        const MAG_MM_T(S) *row = src + k*ks; \
        mag_i64_t r = 0; \
        for (; r+L-1 < R; r += L) mag_vf32_storeu(dst + r, MAG_MM_LD(S)(row + r)); \
        for (; r < R; ++r) dst[r] = MAG_MM_S2F(S)(row[r]); \
        for (; r < RP; ++r) dst[r] = 0.f; \
      } \
    } else if (ks == 1) { \
      mag_i64_t k = 0; \
      for (; k+L-1 < kc; k += L) { \
        for (mag_i64_t r0=0; r0 < RP; r0 += L) { \
          mag_i64_t nr = mag_vmax((mag_i64_t)0, mag_vmin(L, R-r0)); \
          mag_i32_t nw = (mag_i32_t)mag_vmin(L, RP-r0); \
          mag_vf32_t v[MAG_VF32_LANES]; \
          for (mag_i64_t i=0; i < L; ++i) v[i] = i < nr ? MAG_MM_LD(S)(src + (r0+i)*rs + k) : mag_vf32_zero(); \
          mag_vf32_transpose(v); \
          mag_f32_t *d = dst + k*RP + r0; \
          if (nw == L) for (mag_i64_t l=0; l < L; ++l) mag_vf32_storeu(d + l*RP, v[l]); \
          else for (mag_i64_t l=0; l < L; ++l) mag_vf32_storeu_masked(d + l*RP, v[l], nw); \
        } \
      } \
      for (; k < kc; ++k) { \
        mag_f32_t *d = dst + k*RP; \
        mag_i64_t r = 0; \
        for (; r < R; ++r) d[r] = MAG_MM_S2F(S)(src[r*rs + k]); \
        for (; r < RP; ++r) d[r] = 0.f; \
      } \
    } else { \
      for (mag_i64_t k=0; k < kc; ++k, dst += RP) { \
        mag_i64_t r = 0; \
        for (; r < R; ++r) dst[r] = MAG_MM_S2F(S)(src[r*rs + k*ks]); \
        for (; r < RP; ++r) dst[r] = 0.f; \
      } \
    } \
  }

mag_mm_instantiate_storage(mag_gemm_panel_impl)
#undef mag_gemm_panel_impl

#if MAG_HAS_NATIVE_DPBF16
  static MAG_HOTPROC void mag_gemm_pairs_kcontig(void *restrict pdst, const mag_bfloat16_t *src, mag_i64_t R, mag_i64_t RP, mag_i64_t np, mag_i64_t rs) {
    mag_f32_t *restrict dst = (mag_f32_t *)pdst;
    const mag_i64_t L = MAG_VF32_LANES;
    mag_i64_t kp = 0;
    for (; kp+L-1 < np; kp += L) {
      for (mag_i64_t r0=0; r0 < RP; r0 += L) {
        mag_i64_t nr = mag_vmax((mag_i64_t)0, mag_vmin(L, R-r0));
        mag_i32_t nw = (mag_i32_t)mag_vmin(L, RP-r0);
        mag_vf32_t v[MAG_VF32_LANES];
        for (mag_i64_t i=0; i < L; ++i) v[i] = i < nr ? mag_vf32_loadu((const mag_f32_t *)(const void *)(src + (r0+i)*rs + (kp<<1))) : mag_vf32_zero();
        mag_vf32_transpose(v);
        mag_f32_t *d = dst + kp*RP + r0;
        if (nw == L) for (mag_i64_t l=0; l < L; ++l) mag_vf32_storeu(d + l*RP, v[l]);
        else for (mag_i64_t l=0; l < L; ++l) mag_vf32_storeu_masked(d + l*RP, v[l], nw);
      }
    }
    for (; kp < np; ++kp) {
      for (mag_i64_t r=0; r < RP; ++r) {
        mag_u32_t w = 0;
        if (r < R) memcpy(&w, src + r*rs + (kp<<1), sizeof(w));
        memcpy(dst + kp*RP + r, &w, sizeof(w));
      }
    }
  }

  static MAG_HOTPROC void mag_gemm_panel_bf16dp(void *restrict pdst, const void *psrc, mag_i64_t R, mag_i64_t RP, mag_i64_t kc, mag_i64_t rs, mag_i64_t ks) {
    mag_bfloat16_t *restrict dst = (mag_bfloat16_t *)pdst;
    const mag_bfloat16_t *src = (const mag_bfloat16_t *)psrc;
    mag_bfloat16_t zero = {0};
    mag_i64_t np = (kc+1)>>1;
    mag_i64_t kp = 0;
    if (ks == 1) {
      kp = kc>>1;
      mag_gemm_pairs_kcontig(dst, src, R, RP, kp, rs);
    }
    if (rs == 1 && R == RP) {
      for (; kp < (kc>>1); ++kp) {
        const mag_u16_t *s0 = (const mag_u16_t *)(src + (kp<<1)*ks);
        const mag_u16_t *s1 = s0 + ks;
        mag_u32_t *d32 = (mag_u32_t *)(dst + kp*RP*2);
        for (mag_i64_t r=0; r < RP; ++r) d32[r] = (mag_u32_t)s0[r] | (mag_u32_t)s1[r]<<16;
      }
    }
    {
      const mag_u16_t *s16 = (const mag_u16_t *)src;
      for (; kp < (kc>>1); ++kp) {
        mag_u32_t *d32 = (mag_u32_t *)(dst + kp*RP*2);
        const mag_u16_t *p0 = s16 + (kp<<1)*ks;
        for (mag_i64_t r=0; r < R; ++r) d32[r] = (mag_u32_t)p0[r*rs] | (mag_u32_t)p0[r*rs + ks]<<16;
        for (mag_i64_t r=R; r < RP; ++r) d32[r] = 0;
      }
    }
    for (; kp < np; ++kp) {
      mag_i64_t k0 = kp<<1, k1 = k0+1;
      mag_bfloat16_t *d = dst + kp*RP*2;
      for (mag_i64_t r=0; r < RP; ++r) {
        d[r*2+0] = r < R ? src[r*rs + k0*ks] : zero;
        d[r*2+1] = r < R && k1 < kc ? src[r*rs + k1*ks] : zero;
      }
    }
  }

  static MAG_HOTPROC void mag_gemm_ukernel_bf16dp(mag_i64_t kc, const void *pap, const void *pbp, const mag_f32_t *cin, mag_i64_t ldcin, void *out, mag_i64_t ldo, mag_i64_t mv, mag_i64_t nv, mag_dtype_t odt) {
    const mag_bfloat16_t *restrict ap = (const mag_bfloat16_t *)pap;
    const mag_bfloat16_t *restrict bp = (const mag_bfloat16_t *)pbp;
    mag_i64_t npairs = (kc+1)>>1;
    mag_vf32_t acc[MAG_GEMM_MR][MAG_GEMM_NRV];
    #define mag_gemm_bdp_zero(i, j) acc[i][j] = mag_vf32_zero();
    #define mag_gemm_bdp_zero_row(i) mag_gemm_unroll_nrv(mag_gemm_bdp_zero, i)
    mag_gemm_unroll_mr(mag_gemm_bdp_zero_row)
    for (mag_i64_t kp=0; kp < npairs; ++kp) {
      mag_vbf16_t b[MAG_GEMM_NRV];
      #define mag_gemm_bdp_loadb(i, j) b[j] = mag_vbf16_loadu(bp + (j)*MAG_VBF16_LANES);
      mag_gemm_unroll_nrv(mag_gemm_bdp_loadb, 0)
      #define mag_gemm_bdp_dp(i, j) acc[i][j] = mag_vf32_dpbf16(acc[i][j], a, b[j]);
      #define mag_gemm_bdp_dp_row(i) { \
        mag_vbf16_t a = mag_vbf16_broadcast_pair(ap + (i)*2); \
        mag_gemm_unroll_nrv(mag_gemm_bdp_dp, i) \
      }
      mag_gemm_unroll_mr(mag_gemm_bdp_dp_row)
      ap += MAG_GEMM_MR<<1;
      bp += MAG_GEMM_NR<<1;
    }
    mag_gemm_uk_epilogue(acc)
    #undef mag_gemm_bdp_zero
    #undef mag_gemm_bdp_zero_row
    #undef mag_gemm_bdp_loadb
    #undef mag_gemm_bdp_dp
    #undef mag_gemm_bdp_dp_row
  }

  static MAG_HOTPROC void mag_gemm_ukernel_bf16dp_da(mag_i64_t kc, const mag_bfloat16_t *restrict a, mag_i64_t lda, const void *pbp, const mag_f32_t *cin, mag_i64_t ldcin, void *out, mag_i64_t ldo, mag_i64_t nv, mag_dtype_t odt) {
    const mag_bfloat16_t *restrict bp = (const mag_bfloat16_t *)pbp;
    const mag_bfloat16_t *restrict a4 = a + 4*lda;
    mag_i64_t lda3 = 3*lda;
    mag_i64_t npairs = kc>>1;
    mag_i64_t mv = MAG_GEMM_MR;
    mag_vf32_t acc[MAG_GEMM_MR][MAG_GEMM_NRV];
    #define mag_gemm_bda_zero(i, j) acc[i][j] = mag_vf32_zero();
    #define mag_gemm_bda_zero_row(i) mag_gemm_unroll_nrv(mag_gemm_bda_zero, i)
    mag_gemm_unroll_mr(mag_gemm_bda_zero_row)
    #if MAG_GEMM_MR == 8
      #define mag_gemm_bda_row(i) ((i) == 0 ? a : (i) == 1 ? a+lda : (i) == 2 ? a+2*lda : (i) == 3 ? a+lda3 : (i) == 4 ? a4 : (i) == 5 ? a4+lda : (i) == 6 ? a4+2*lda : a4+lda3)
    #else
      #define mag_gemm_bda_row(i) (a + (i)*lda)
    #endif
    for (mag_i64_t kp=0; kp < npairs; ++kp) {
      mag_vbf16_t b[MAG_GEMM_NRV];
      #define mag_gemm_bda_loadb(i, j) b[j] = mag_vbf16_loadu(bp + (j)*MAG_VBF16_LANES);
      mag_gemm_unroll_nrv(mag_gemm_bda_loadb, 0)
      #define mag_gemm_bda_dp(i, j) acc[i][j] = mag_vf32_dpbf16(acc[i][j], av, b[j]);
      #define mag_gemm_bda_dp_row(i) { \
        mag_vbf16_t av = mag_vbf16_broadcast_pair(mag_gemm_bda_row(i) + 2*kp); \
        mag_gemm_unroll_nrv(mag_gemm_bda_dp, i) \
      }
      mag_gemm_unroll_mr(mag_gemm_bda_dp_row)
      bp += MAG_GEMM_NR<<1;
    }
    mag_gemm_uk_epilogue(acc)
    #undef mag_gemm_bda_zero
    #undef mag_gemm_bda_zero_row
    #undef mag_gemm_bda_row
    #undef mag_gemm_bda_loadb
    #undef mag_gemm_bda_dp
    #undef mag_gemm_bda_dp_row
  }
#endif

typedef void (mag_gemm_pack_a_t)(mag_f32_t *restrict ap, const void *px, mag_i64_t mc, mag_i64_t kc, mag_i64_t sx0, mag_i64_t sx1);
typedef void (mag_gemm_pack_b_t)(mag_f32_t *restrict bp, const void *py, mag_i64_t kc, mag_i64_t nc, mag_i64_t sy0, mag_i64_t sy1);
#define mag_gemm_pack_impl(S) \
  static MAG_HOTPROC void mag_gemm_pack_a_##S(mag_f32_t *restrict ap, const void *px, mag_i64_t mc, mag_i64_t kc, mag_i64_t sx0, mag_i64_t sx1) { \
    const MAG_MM_T(S) *x = (const MAG_MM_T(S) *)px; \
    for (mag_i64_t q=0; q < mc; q += MAG_GEMM_MR, ap += kc*MAG_GEMM_MR) \
      mag_gemm_panel_##S(ap, x + q*sx0, mag_vmin((mag_i64_t)MAG_GEMM_MR, mc-q), MAG_GEMM_MR, kc, sx0, sx1); \
  } \
  static MAG_HOTPROC void mag_gemm_pack_b_##S(mag_f32_t *restrict bp, const void *py, mag_i64_t kc, mag_i64_t nc, mag_i64_t sy0, mag_i64_t sy1) { \
    const MAG_MM_T(S) *y = (const MAG_MM_T(S) *)py; \
    for (mag_i64_t p=0; p < nc; p += MAG_GEMM_NR, bp += kc*MAG_GEMM_NR) \
      mag_gemm_panel_##S(bp, y + p*sy1, mag_vmin((mag_i64_t)MAG_GEMM_NR, nc-p), MAG_GEMM_NR, kc, sy1, sy0); \
  }
mag_mm_instantiate_storage(mag_gemm_pack_impl)
#undef mag_gemm_pack_impl

typedef void (mag_gemm_store_c_t)(void *pr, mag_i64_t ldr, const mag_f32_t *cc, mag_i64_t ldc, mag_i64_t m, mag_i64_t n);
#define mag_gemm_store_c_impl(S) \
  static MAG_HOTPROC void mag_gemm_store_c_##S(void *pr, mag_i64_t ldr, const mag_f32_t *cc, mag_i64_t ldc, mag_i64_t m, mag_i64_t n) { \
    MAG_MM_T(S) *r = (MAG_MM_T(S) *)pr; \
    for (mag_i64_t i=0; i < m; ++i) { \
      MAG_MM_T(S) *restrict dst = r + i*ldr; \
      const mag_f32_t *src = cc + i*ldc; \
      mag_i64_t j = 0; \
      for (; j+MAG_VF32_LANES-1 < n; j += MAG_VF32_LANES) MAG_MM_ST(S)(dst + j, mag_vf32_loadu(src + j)); \
      for (; j < n; ++j) dst[j] = MAG_MM_F2S(S)(src[j]); \
    } \
  }
mag_mm_instantiate_storage(mag_gemm_store_c_impl)
#undef mag_gemm_store_c_impl

static mag_gemm_pack_a_t *const mag_gemm_lut_pack_a[4] = mag_mm_lut(mag_gemm_pack_a_, bf16);
static mag_gemm_pack_b_t *const mag_gemm_lut_pack_b[4] = mag_mm_lut(mag_gemm_pack_b_, bf16);
static mag_gemm_store_c_t *const mag_gemm_lut_store_c[4] = mag_mm_lut(mag_gemm_store_c_, bf16);

#ifndef MAG_GEMM_THIN_MAX_M
  #define MAG_GEMM_THIN_MAX_M 32
#endif
#define MAG_GEMM_THIN_MR 4
#define MAG_GEMM_THIN_NRD 4
#define MAG_GEMM_THIN_NRV 2

typedef void (mag_gemm_thin_nt_t)(mag_i64_t K, void *pr, mag_i64_t ldr, const void *pa, mag_i64_t lda, const void *pb, mag_i64_t ldb);
#define mag_gemm_thin_nt_impl(S, MD, KU) \
  static MAG_HOTPROC void mag_gemm_thin_nt_##S##_md##MD(mag_i64_t K, void *pr, mag_i64_t ldr, const void *pa, mag_i64_t lda, const void *pb, mag_i64_t ldb) { \
    MAG_MM_T(S) *restrict r = (MAG_MM_T(S) *)pr; \
    const MAG_MM_T(S) *a = (const MAG_MM_T(S) *)pa; \
    const MAG_MM_T(S) *b = (const MAG_MM_T(S) *)pb; \
    const mag_i64_t L = MAG_MM_KL(S); \
    mag_vf32_t acc[KU][MD][MAG_GEMM_THIN_NRD]; \
    for (mag_i32_t u=0; u < KU; ++u) for (mag_i32_t i=0; i < MD; ++i) for (mag_i32_t j=0; j < MAG_GEMM_THIN_NRD; ++j) acc[u][i][j] = mag_vf32_zero(); \
    mag_i64_t k = 0; \
    for (; k+KU*L-1 < K; k += KU*L) { \
      MAG_MM_KV(S) bv[KU][MAG_GEMM_THIN_NRD]; \
      for (mag_i32_t u=0; u < KU; ++u) for (mag_i32_t j=0; j < MAG_GEMM_THIN_NRD; ++j) bv[u][j] = MAG_MM_KLD(S)(b + j*ldb + k + u*L); \
      for (mag_i32_t i=0; i < MD; ++i) { \
        for (mag_i32_t u=0; u < KU; ++u) { \
          MAG_MM_KV(S) av = MAG_MM_KLD(S)(a + i*lda + k + u*L); \
          for (mag_i32_t j=0; j < MAG_GEMM_THIN_NRD; ++j) acc[u][i][j] = MAG_MM_KDOT(S)(acc[u][i][j], av, bv[u][j]); \
        } \
      } \
    } \
    for (; k+L-1 < K; k += L) { \
      MAG_MM_KV(S) bv[MAG_GEMM_THIN_NRD]; \
      for (mag_i32_t j=0; j < MAG_GEMM_THIN_NRD; ++j) bv[j] = MAG_MM_KLD(S)(b + j*ldb + k); \
      for (mag_i32_t i=0; i < MD; ++i) { \
        MAG_MM_KV(S) av = MAG_MM_KLD(S)(a + i*lda + k); \
        for (mag_i32_t j=0; j < MAG_GEMM_THIN_NRD; ++j) acc[0][i][j] = MAG_MM_KDOT(S)(acc[0][i][j], av, bv[j]); \
      } \
    } \
    for (mag_i32_t i=0; i < MD; ++i) { \
      for (mag_i32_t j=0; j < MAG_GEMM_THIN_NRD; ++j) { \
        mag_vf32_t v = acc[0][i][j]; \
        for (mag_i32_t u=1; u < KU; ++u) v = mag_vf32_add(v, acc[u][i][j]); \
        mag_f32_t s = mag_vf32_reduce_add(v); \
        for (mag_i64_t kk=k; kk < K; ++kk) s += MAG_MM_S2F(S)(a[i*lda + kk])*MAG_MM_S2F(S)(b[j*ldb + kk]); \
        r[i*ldr + j] = MAG_MM_F2S(S)(s); \
      } \
    } \
  }
#define mag_gemm_thin_nt_impl_all(S) \
  mag_gemm_thin_nt_impl(S, 1, 2) \
  mag_gemm_thin_nt_impl(S, 2, 2) \
  mag_gemm_thin_nt_impl(S, 3, 1) \
  mag_gemm_thin_nt_impl(S, 4, 1)
mag_gemm_thin_nt_impl_all(f32)
mag_gemm_thin_nt_impl_all(f16)
mag_gemm_thin_nt_impl_all(bf16w)
mag_gemm_thin_nt_impl_all(e4m3)
#if MAG_HAS_NATIVE_DPBF16
  mag_gemm_thin_nt_impl_all(bf16)
#endif
#undef mag_gemm_thin_nt_impl_all
#undef mag_gemm_thin_nt_impl
#define mag_gemm_thin_nt_lut_row(S) { NULL, &mag_gemm_thin_nt_##S##_md1, &mag_gemm_thin_nt_##S##_md2, &mag_gemm_thin_nt_##S##_md3, &mag_gemm_thin_nt_##S##_md4 }

typedef void (mag_gemm_thin_nn_t)(mag_i64_t md, mag_i64_t nv, mag_i64_t K, void *pr, mag_i64_t ldr, const void *pa, mag_i64_t lda, const void *pb, mag_i64_t ldb);
#define mag_gemm_thin_nn_impl(S) \
  static MAG_HOTPROC void mag_gemm_thin_nn_##S(mag_i64_t md, mag_i64_t nv, mag_i64_t K, void *pr, mag_i64_t ldr, const void *pa, mag_i64_t lda, const void *pb, mag_i64_t ldb) { \
    MAG_MM_T(S) *restrict r = (MAG_MM_T(S) *)pr; \
    const MAG_MM_T(S) *a = (const MAG_MM_T(S) *)pa; \
    const MAG_MM_T(S) *b = (const MAG_MM_T(S) *)pb; \
    mag_vf32_t vacc[MAG_GEMM_THIN_MR][MAG_GEMM_THIN_NRV]; \
    for (mag_i64_t i=0; i < md; ++i) for (mag_i64_t j=0; j < nv; ++j) vacc[i][j] = mag_vf32_zero(); \
    for (mag_i64_t k=0; k < K; ++k) { \
      mag_vf32_t bv[MAG_GEMM_THIN_NRV]; \
      for (mag_i64_t j=0; j < nv; ++j) bv[j] = MAG_MM_LD(S)(b + k*ldb + j*MAG_VF32_LANES); \
      for (mag_i64_t i=0; i < md; ++i) { \
        mag_vf32_t av = mag_vf32_splat(MAG_MM_S2F(S)(a[i*lda + k])); \
        for (mag_i64_t j=0; j < nv; ++j) vacc[i][j] = mag_vf32_fmadd(av, bv[j], vacc[i][j]); \
      } \
    } \
    for (mag_i64_t i=0; i < md; ++i) \
      for (mag_i64_t j=0; j < nv; ++j) MAG_MM_ST(S)(r + i*ldr + j*MAG_VF32_LANES, vacc[i][j]); \
  }
mag_mm_instantiate_storage(mag_gemm_thin_nn_impl)
#undef mag_gemm_thin_nn_impl

#define MAG_GEMM_THIN_W_MR 8
#define MAG_GEMM_THIN_W_NRV 4
typedef void (mag_gemm_thin_nnw_t)(mag_i64_t K, void *pr, mag_i64_t ldr, const mag_f32_t *af, const void *pb, mag_i64_t ldb);
#define mag_gemm_thin_nnw_impl(S, MD) \
  static MAG_HOTPROC void mag_gemm_thin_nnw_##S##_md##MD(mag_i64_t K, void *pr, mag_i64_t ldr, const mag_f32_t *af, const void *pb, mag_i64_t ldb) { \
    MAG_MM_T(S) *restrict r = (MAG_MM_T(S) *)pr; \
    const MAG_MM_T(S) *b = (const MAG_MM_T(S) *)pb; \
    mag_vf32_t vacc[MD][MAG_GEMM_THIN_W_NRV]; \
    for (mag_i32_t i=0; i < MD; ++i) for (mag_i32_t j=0; j < MAG_GEMM_THIN_W_NRV; ++j) vacc[i][j] = mag_vf32_zero(); \
    for (mag_i64_t k=0; k < K; ++k) { \
      const MAG_MM_T(S) *bk = b + k*ldb; \
      mag_vf32_t b0 = MAG_MM_LD(S)(bk), b1 = MAG_MM_LD(S)(bk + MAG_VF32_LANES), b2 = MAG_MM_LD(S)(bk + 2*MAG_VF32_LANES), b3 = MAG_MM_LD(S)(bk + 3*MAG_VF32_LANES); \
      for (mag_i32_t i=0; i < MD; ++i) { \
        mag_vf32_t av = mag_vf32_splat(af[i*K + k]); \
        vacc[i][0] = mag_vf32_fmadd(av, b0, vacc[i][0]); \
        vacc[i][1] = mag_vf32_fmadd(av, b1, vacc[i][1]); \
        vacc[i][2] = mag_vf32_fmadd(av, b2, vacc[i][2]); \
        vacc[i][3] = mag_vf32_fmadd(av, b3, vacc[i][3]); \
      } \
    } \
    for (mag_i32_t i=0; i < MD; ++i) \
      for (mag_i32_t j=0; j < MAG_GEMM_THIN_W_NRV; ++j) MAG_MM_ST(S)(r + i*ldr + j*MAG_VF32_LANES, vacc[i][j]); \
  }
#define mag_gemm_thin_nnw_impl_all(S) \
  mag_gemm_thin_nnw_impl(S, 1) mag_gemm_thin_nnw_impl(S, 2) mag_gemm_thin_nnw_impl(S, 3) mag_gemm_thin_nnw_impl(S, 4) \
  mag_gemm_thin_nnw_impl(S, 5) mag_gemm_thin_nnw_impl(S, 6) mag_gemm_thin_nnw_impl(S, 7) mag_gemm_thin_nnw_impl(S, 8)
mag_gemm_thin_nnw_impl_all(f32)
mag_gemm_thin_nnw_impl_all(f16)
mag_gemm_thin_nnw_impl_all(bf16)
#undef mag_gemm_thin_nnw_impl_all
#undef mag_gemm_thin_nnw_impl
#define mag_gemm_thin_nnw_lut_row(S) { NULL, &mag_gemm_thin_nnw_##S##_md1, &mag_gemm_thin_nnw_##S##_md2, &mag_gemm_thin_nnw_##S##_md3, &mag_gemm_thin_nnw_##S##_md4, \
  &mag_gemm_thin_nnw_##S##_md5, &mag_gemm_thin_nnw_##S##_md6, &mag_gemm_thin_nnw_##S##_md7, &mag_gemm_thin_nnw_##S##_md8 }

#if defined(__AVX512F__) && defined(__AVX512BF16__)
  #define MAG_GEMM_THIN_DP_MR 6
  #define MAG_GEMM_THIN_DP_MAX_LDB_BYTES 4096
  #define mag_gemm_thin_nn_dp_impl(MD) \
    static MAG_HOTPROC void mag_gemm_thin_nn_dp_md##MD(mag_i64_t K, mag_bfloat16_t *restrict r, mag_i64_t ldr, const mag_bfloat16_t *a, mag_i64_t lda, const mag_bfloat16_t *b, mag_i64_t ldb) { \
      __m512 acc[MD][4]; \
      for (mag_i32_t i=0; i < MD; ++i) for (mag_i32_t j=0; j < 4; ++j) acc[i][j] = _mm512_setzero_ps(); \
      mag_i64_t k = 0; \
      for (; k+1 < K; k += 2) { \
        const mag_bfloat16_t *b0 = b + k*ldb, *b1 = b0 + ldb; \
        __m512i x0 = _mm512_loadu_si512((const void *)b0), x1 = _mm512_loadu_si512((const void *)(b0 + 32)); \
        __m512i y0 = _mm512_loadu_si512((const void *)b1), y1 = _mm512_loadu_si512((const void *)(b1 + 32)); \
        __m512bh p0 = (__m512bh)_mm512_unpacklo_epi16(x0, y0), p1 = (__m512bh)_mm512_unpackhi_epi16(x0, y0); \
        __m512bh p2 = (__m512bh)_mm512_unpacklo_epi16(x1, y1), p3 = (__m512bh)_mm512_unpackhi_epi16(x1, y1); \
        for (mag_i32_t i=0; i < MD; ++i) { \
          mag_u32_t ap; \
          memcpy(&ap, a + i*lda + k, sizeof(ap)); \
          __m512bh av = (__m512bh)_mm512_set1_epi32((mag_i32_t)ap); \
          acc[i][0] = _mm512_dpbf16_ps(acc[i][0], av, p0); \
          acc[i][1] = _mm512_dpbf16_ps(acc[i][1], av, p1); \
          acc[i][2] = _mm512_dpbf16_ps(acc[i][2], av, p2); \
          acc[i][3] = _mm512_dpbf16_ps(acc[i][3], av, p3); \
        } \
      } \
      if (k < K) { \
        const mag_bfloat16_t *b0 = b + k*ldb; \
        __m512i x0 = _mm512_loadu_si512((const void *)b0), x1 = _mm512_loadu_si512((const void *)(b0 + 32)), z = _mm512_setzero_si512(); \
        __m512bh p0 = (__m512bh)_mm512_unpacklo_epi16(x0, z), p1 = (__m512bh)_mm512_unpackhi_epi16(x0, z); \
        __m512bh p2 = (__m512bh)_mm512_unpacklo_epi16(x1, z), p3 = (__m512bh)_mm512_unpackhi_epi16(x1, z); \
        for (mag_i32_t i=0; i < MD; ++i) { \
          mag_u16_t a0; \
          memcpy(&a0, a + i*lda + k, sizeof(a0)); \
          __m512bh av = (__m512bh)_mm512_set1_epi32((mag_i32_t)a0); \
          acc[i][0] = _mm512_dpbf16_ps(acc[i][0], av, p0); \
          acc[i][1] = _mm512_dpbf16_ps(acc[i][1], av, p1); \
          acc[i][2] = _mm512_dpbf16_ps(acc[i][2], av, p2); \
          acc[i][3] = _mm512_dpbf16_ps(acc[i][3], av, p3); \
        } \
      } \
      for (mag_i32_t i=0; i < MD; ++i) { \
        mag_bfloat16_t *ri = r + i*ldr; \
        __m512 lo01 = _mm512_shuffle_f32x4(acc[i][0], acc[i][1], 0x44), lo23 = _mm512_shuffle_f32x4(acc[i][0], acc[i][1], 0xee); \
        __m512 hi01 = _mm512_shuffle_f32x4(acc[i][2], acc[i][3], 0x44), hi23 = _mm512_shuffle_f32x4(acc[i][2], acc[i][3], 0xee); \
        mag_vf32_storeu_bf16(ri, _mm512_shuffle_f32x4(lo01, lo01, 0xd8)); \
        mag_vf32_storeu_bf16(ri + 16, _mm512_shuffle_f32x4(lo23, lo23, 0xd8)); \
        mag_vf32_storeu_bf16(ri + 32, _mm512_shuffle_f32x4(hi01, hi01, 0xd8)); \
        mag_vf32_storeu_bf16(ri + 48, _mm512_shuffle_f32x4(hi23, hi23, 0xd8)); \
      } \
    }
  mag_gemm_thin_nn_dp_impl(1) mag_gemm_thin_nn_dp_impl(2) mag_gemm_thin_nn_dp_impl(3)
  mag_gemm_thin_nn_dp_impl(4) mag_gemm_thin_nn_dp_impl(5) mag_gemm_thin_nn_dp_impl(6)
  #undef mag_gemm_thin_nn_dp_impl
  typedef void (mag_gemm_thin_nn_dp_t)(mag_i64_t K, mag_bfloat16_t *restrict r, mag_i64_t ldr, const mag_bfloat16_t *a, mag_i64_t lda, const mag_bfloat16_t *b, mag_i64_t ldb);
  static mag_gemm_thin_nn_dp_t *const mag_gemm_thin_nn_dp_lut[MAG_GEMM_THIN_DP_MR+1] = {
    NULL, &mag_gemm_thin_nn_dp_md1, &mag_gemm_thin_nn_dp_md2, &mag_gemm_thin_nn_dp_md3, &mag_gemm_thin_nn_dp_md4, &mag_gemm_thin_nn_dp_md5, &mag_gemm_thin_nn_dp_md6
  };
#endif

typedef void (mag_gemm_thin_nn_tail_t)(mag_i64_t md, mag_i64_t n, mag_i64_t K, void *pr, mag_i64_t ldr, const void *pa, mag_i64_t lda, const void *pb, mag_i64_t ldb);
#define mag_gemm_thin_nn_tail_impl(S) \
  static MAG_HOTPROC void mag_gemm_thin_nn_tail_##S(mag_i64_t md, mag_i64_t n, mag_i64_t K, void *pr, mag_i64_t ldr, const void *pa, mag_i64_t lda, const void *pb, mag_i64_t ldb) { \
    MAG_MM_T(S) *restrict r = (MAG_MM_T(S) *)pr; \
    const MAG_MM_T(S) *a = (const MAG_MM_T(S) *)pa; \
    const MAG_MM_T(S) *b = (const MAG_MM_T(S) *)pb; \
    for (mag_i64_t i=0; i < md; ++i) { \
      for (mag_i64_t j=0; j < n; ++j) { \
        mag_f32_t acc = 0.f; \
        for (mag_i64_t k=0; k < K; ++k) acc += MAG_MM_S2F(S)(a[i*lda + k])*MAG_MM_S2F(S)(b[k*ldb + j]); \
        r[i*ldr + j] = MAG_MM_F2S(S)(acc); \
      } \
    } \
  }
mag_mm_instantiate_storage(mag_gemm_thin_nn_tail_impl)
#undef mag_gemm_thin_nn_tail_impl

static MAG_HOTPROC void mag_gemm_thin(
  mag_dtype_t dtype,
  bool nt,
  bool bf16_dp,
  mag_i64_t m0, mag_i64_t m1, mag_i64_t n0, mag_i64_t n1,
  mag_i64_t N, mag_i64_t K,
  void *pr,
  const void *px, mag_i64_t sx0,
  const void *py, mag_i64_t sy0, mag_i64_t sy1
) {
  static mag_gemm_thin_nt_t *const lut_nt[4][MAG_GEMM_THIN_MR+1] = {
    [MAG_DTYPE_FLOAT32] = mag_gemm_thin_nt_lut_row(f32),
    [MAG_DTYPE_FLOAT16] = mag_gemm_thin_nt_lut_row(f16),
    [MAG_DTYPE_BFLOAT16] = mag_gemm_thin_nt_lut_row(bf16w),
    [MAG_DTYPE_FLOAT8_E4M3FN] = mag_gemm_thin_nt_lut_row(e4m3)
  };
  static mag_mm_rowdot_t *const lut_nt_tail[4] = mag_mm_lut(mag_mm_rowdot_, bf16w);
  #if MAG_HAS_NATIVE_DPBF16
    static mag_gemm_thin_nt_t *const lut_nt_bf16dp[MAG_GEMM_THIN_MR+1] = mag_gemm_thin_nt_lut_row(bf16);
  #endif
  static mag_gemm_thin_nn_t *const lut_nn[4] = mag_mm_lut(mag_gemm_thin_nn_, bf16);
  static mag_gemm_thin_nn_tail_t *const lut_nn_tail[4] = mag_mm_lut(mag_gemm_thin_nn_tail_, bf16);
  mag_i64_t el = (mag_i64_t)mag_type_trait(dtype)->size;
  const mag_u8_t *xb = px;
  const mag_u8_t *yb = py;
  mag_u8_t *rb = pr;
  #define mag_gemm_thin_rows(call) \
    for (mag_i64_t i=m0; i < m1; i += MAG_GEMM_THIN_MR) { \
      mag_i64_t md = mag_vmin((mag_i64_t)MAG_GEMM_THIN_MR, m1-i); \
      const mag_u8_t *arow = xb + i*sx0*el; \
      mag_u8_t *rrow = rb + i*N*el; \
      call; \
    }
  if (nt) {
    mag_gemm_thin_nt_t *const *kern = lut_nt[dtype];
    mag_mm_rowdot_t *tail = lut_nt_tail[dtype];
    #if MAG_HAS_NATIVE_DPBF16
      if (bf16_dp && dtype == MAG_DTYPE_BFLOAT16) {
        kern = lut_nt_bf16dp;
        tail = &mag_mm_rowdot_bf16;
      }
    #else
      (void)bf16_dp;
    #endif
    mag_i64_t j = n0;
    for (; j+MAG_GEMM_THIN_NRD-1 < n1; j += MAG_GEMM_THIN_NRD)
      mag_gemm_thin_rows((*kern[md])(K, rrow + j*el, N, arow, sx0, yb + j*sy1*el, sy1))
    if (j < n1)
      mag_gemm_thin_rows(for (mag_i64_t ii=0; ii < md; ++ii) (*tail)(n1-j, K, rrow + (ii*N + j)*el, yb + j*sy1*el, sy1, arow + ii*sx0*el))
  } else {
    mag_i64_t j = n0;
    #if defined(__AVX512F__) && defined(__AVX512BF16__)
      if (bf16_dp && dtype == MAG_DTYPE_BFLOAT16 && sy0*el < MAG_GEMM_THIN_DP_MAX_LDB_BYTES) {
        for (; j+63 < n1; j += 64) {
          for (mag_i64_t i=m0; i < m1; i += MAG_GEMM_THIN_DP_MR) {
            mag_i64_t md = mag_vmin((mag_i64_t)MAG_GEMM_THIN_DP_MR, m1-i);
            (*mag_gemm_thin_nn_dp_lut[md])(K, (mag_bfloat16_t *)(rb + (i*N + j)*el), N, (const mag_bfloat16_t *)(xb + i*sx0*el), sx0, (const mag_bfloat16_t *)(yb + j*el), sy0);
          }
        }
      }
    #endif
    if (dtype <= MAG_DTYPE_BFLOAT16 && n1-j >= MAG_GEMM_THIN_W_NRV*MAG_VF32_LANES) {
      static mag_gemm_thin_nnw_t *const lut_w[3][MAG_GEMM_THIN_W_MR+1] = {
        [MAG_DTYPE_FLOAT32] = mag_gemm_thin_nnw_lut_row(f32),
        [MAG_DTYPE_FLOAT16] = mag_gemm_thin_nnw_lut_row(f16),
        [MAG_DTYPE_BFLOAT16] = mag_gemm_thin_nnw_lut_row(bf16),
      };
      mag_i64_t mrows = m1-m0;
      size_t amark = mag_scratch_arena_mark(&mag_tls_arena);
      mag_f32_t *af = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)(mrows*K)*sizeof(mag_f32_t));
      if (af) {
        for (mag_i64_t i=0; i < mrows; ++i) {
          const mag_u8_t *arow = xb + (m0+i)*sx0*el;
          mag_f32_t *dst = af + i*K;
          switch (dtype) {
            case MAG_DTYPE_FLOAT32: memcpy(dst, arow, (size_t)K*sizeof(mag_f32_t)); break;
            case MAG_DTYPE_FLOAT16: for (mag_i64_t k=0; k < K; ++k) dst[k] = mag_float16_to_float32(((const mag_float16_t *)arow)[k]); break;
            default: for (mag_i64_t k=0; k < K; ++k) dst[k] = mag_bfloat16_to_float32(((const mag_bfloat16_t *)arow)[k]); break;
          }
        }
        const mag_i64_t W = MAG_GEMM_THIN_W_NRV*MAG_VF32_LANES;
        mag_i64_t jw = j;
        for (; jw+W-1 < n1; jw += W) {
          for (mag_i64_t i=0; i < mrows; i += MAG_GEMM_THIN_W_MR) {
            mag_i64_t mdw = mag_vmin((mag_i64_t)MAG_GEMM_THIN_W_MR, mrows-i);
            (*lut_w[dtype][mdw])(K, rb + ((m0+i)*N + jw)*el, N, af + i*K, yb + jw*el, sy0);
          }
        }
        j = jw;
        mag_scratch_arena_reset(&mag_tls_arena, amark);
      }
    }
    for (; j+MAG_GEMM_THIN_NRV*MAG_VF32_LANES-1 < n1; j += MAG_GEMM_THIN_NRV*MAG_VF32_LANES)
      mag_gemm_thin_rows((*lut_nn[dtype])(md, (mag_i64_t)MAG_GEMM_THIN_NRV, K, rrow + j*el, N, arow, sx0, yb + j*el, sy0))
    for (; j+MAG_VF32_LANES-1 < n1; j += MAG_VF32_LANES)
      mag_gemm_thin_rows((*lut_nn[dtype])(md, 1, K, rrow + j*el, N, arow, sx0, yb + j*el, sy0))
    if (j < n1)
      mag_gemm_thin_rows((*lut_nn_tail[dtype])(md, n1-j, K, rrow + j*el, N, arow, sx0, yb + j*el, sy0))
  }
  #undef mag_gemm_thin_rows
}

typedef struct mag_gemm_fmt_t {
  mag_gemm_panel_t *panel;
  mag_gemm_ukernel_t *ukernel;
  size_t pel;
  bool pairs;
} mag_gemm_fmt_t;

static const mag_gemm_fmt_t mag_gemm_fmt_f32[4] = {
  [MAG_DTYPE_FLOAT32] = {&mag_gemm_panel_f32, &mag_gemm_ukernel_f32, sizeof(mag_f32_t), false},
  [MAG_DTYPE_FLOAT16] = {&mag_gemm_panel_f16, &mag_gemm_ukernel_f32, sizeof(mag_f32_t), false},
  [MAG_DTYPE_BFLOAT16] = {&mag_gemm_panel_bf16, &mag_gemm_ukernel_f32, sizeof(mag_f32_t), false},
  [MAG_DTYPE_FLOAT8_E4M3FN] = {&mag_gemm_panel_e4m3, &mag_gemm_ukernel_f32, sizeof(mag_f32_t), false},
};
#if MAG_HAS_NATIVE_DPBF16
  static const mag_gemm_fmt_t mag_gemm_fmt_bf16dp = {&mag_gemm_panel_bf16dp, &mag_gemm_ukernel_bf16dp, sizeof(mag_bfloat16_t), true};
#endif

static MAG_AINLINE mag_i64_t mag_gemm_kc(mag_i64_t K) {
  if (K <= MAG_GEMM_KC) return K;
  mag_i64_t nb = (K + MAG_GEMM_KC - 1)/MAG_GEMM_KC;
  return mag_vmin((mag_i64_t)MAG_GEMM_KC, mag_gemm_round_up((K + nb - 1)/nb, 2));
}

static MAG_AINLINE mag_i64_t mag_gemm_kdepth(const mag_gemm_fmt_t *f, mag_i64_t kc) {
  return f->pairs ? (kc+1) & ~(mag_i64_t)1 : kc;
}

typedef void (mag_gemm_resolve_batch_t)(const void *user, mag_i64_t batch, void **pr, const void **px, const void **py);

static void mag_gemm_pick_tiles(mag_i64_t tc, mag_i64_t batch, mag_i64_t M, mag_i64_t N, mag_i64_t K, mag_i64_t el, bool split_m, mag_i64_t *pmt, mag_i64_t *pnt) {
  mag_i64_t mt = split_m ? mag_vmin((mag_i64_t)MAG_GEMM_MC, mag_gemm_round_up(M, MAG_GEMM_MR)) : M;
  mag_i64_t nt = mag_vmin((mag_i64_t)MAG_GEMM_NC, mag_gemm_round_up(N, MAG_GEMM_NR));
  if (tc > 1) {
    mag_i64_t want = MAG_GEMM_TILES_PER_THREAD*tc;
    for (;;) {
      mag_i64_t tiles = batch*((M + mt-1)/mt)*((N + nt-1)/nt);
      if (tiles >= want) break;
      bool can_m = split_m && mt > MAG_GEMM_MIN_MT;
      bool can_n = nt > MAG_GEMM_MIN_NT;
      if (!can_m && !can_n) break;
      mag_i64_t nmt = mt, nnt = nt;
      if (can_m && (!can_n || mt >= nt)) nmt = mag_vmax((mag_i64_t)MAG_GEMM_MIN_MT, mag_gemm_round_up((mt+1)/2, MAG_GEMM_MR));
      else nnt = mag_vmax((mag_i64_t)MAG_GEMM_MIN_NT, mag_gemm_round_up((nt+1)/2, MAG_GEMM_NR));
      if (split_m ? 2*mag_vmin(nmt, M)*mag_vmin(nnt, N)*K < MAG_GEMM_MIN_TILE_FLOPS : mag_vmin(nnt, N)*K*el < MAG_GEMM_THIN_MIN_TILE_BYTES) break;
      mt = nmt;
      nt = nnt;
    }
  }
  *pmt = mt;
  *pnt = nt;
}

#ifndef MAG_GEMM_MC_DA
  #define MAG_GEMM_MC_DA 512
#endif

static void mag_gemm_pick_tiles_da(mag_i64_t tc, mag_i64_t M, mag_i64_t N, mag_i64_t K, mag_i64_t *pmt, mag_i64_t *pnt) {
  mag_i64_t mt = mag_vmin((mag_i64_t)MAG_GEMM_MC_DA, mag_gemm_round_up(M, MAG_GEMM_MR));
  mag_i64_t nt = mag_vmin((mag_i64_t)MAG_GEMM_NC, mag_gemm_round_up(N, MAG_GEMM_NR));
  mag_i64_t want = MAG_GEMM_TILES_PER_THREAD*tc;
  while (tc > 1 && ((M + mt-1)/mt)*((N + nt-1)/nt) < want) {
    mag_i64_t nmt = mt, nnt = nt;
    if (nt > MAG_GEMM_MIN_NT) nnt = mag_vmax((mag_i64_t)MAG_GEMM_MIN_NT, mag_gemm_round_up((nt+1)/2, MAG_GEMM_NR));
    else if (mt > MAG_GEMM_MIN_MT) nmt = mag_vmax((mag_i64_t)MAG_GEMM_MIN_MT, mag_gemm_round_up((mt+1)/2, MAG_GEMM_MR));
    else break;
    if (2*mag_vmin(nmt, M)*mag_vmin(nnt, N)*K < MAG_GEMM_MIN_TILE_FLOPS) break;
    mt = nmt;
    nt = nnt;
  }
  *pmt = mt;
  *pnt = nt;
}

static bool mag_gemm_pick_tiles_pk(mag_i64_t tc, mag_i64_t M, mag_i64_t N, mag_i64_t K, mag_i64_t *pmt, mag_i64_t *pnt) {
  mag_i64_t want = MAG_GEMM_TILES_PER_THREAD*tc;
  mag_i64_t best_par = 0, best_cost = MAG_I64_MAX, bmt = 0, bnt = 0;
  for (mag_i64_t mt=MAG_GEMM_MIN_MT; mt <= MAG_GEMM_MC; mt += MAG_GEMM_MR) {
    mag_i64_t tm = (M + mt-1)/mt;
    for (mag_i64_t nt=MAG_GEMM_MIN_NT; nt <= MAG_GEMM_NC; nt += MAG_GEMM_NR) {
      mag_i64_t tn = (N + nt-1)/nt;
      if (2*mag_vmin(mt, M)*mag_vmin(nt, N)*K >= MAG_GEMM_MIN_TILE_FLOPS) {
        mag_i64_t par = mag_vmin(tm*tn, want);
        mag_i64_t cost = tn*M + tm*N;
        if (par > best_par || (par == best_par && cost < best_cost)) { best_par = par; best_cost = cost; bmt = mt; bnt = nt; }
      }
      if (nt >= N) break;
    }
    if (mt >= M) break;
  }
  if (!best_par) return false;
  *pmt = bmt;
  *pnt = bnt;
  return true;
}

static MAG_HOTPROC void mag_gemm_tile(
  const mag_gemm_fmt_t *f,
  mag_dtype_t odt,
  mag_i64_t el,
  mag_i64_t m0, mag_i64_t m1, mag_i64_t n0, mag_i64_t n1,
  mag_i64_t N, mag_i64_t K, bool pack_b,
  void *pr,
  const void *px, mag_i64_t sx0, mag_i64_t sx1,
  const void *py, mag_i64_t sy0, mag_i64_t sy1,
  mag_u8_t *ap, mag_u8_t *bp, mag_f32_t *cc
) {
  const mag_u8_t *xb = px;
  const mag_u8_t *yb = py;
  mag_i64_t oel = (mag_i64_t)mag_type_trait(odt)->size;
  mag_u8_t *rt = (mag_u8_t *)pr + (m0*N + n0)*oel;
  mag_i64_t KC = mag_gemm_kc(K);
  mag_i64_t mbt = m1-m0;
  mag_i64_t nct = n1-n0;
  mag_i64_t ldc = mag_gemm_round_up(nct, MAG_GEMM_NR);
  bool direct_a = false;
  #if MAG_HAS_NATIVE_DPBF16
    direct_a = f->pairs && sx1 == 1 && !(K & 1) && !(KC & 1);
  #endif
  for (mag_i64_t pc=0; pc < K; pc += KC) {
    mag_i64_t kct = mag_vmin(KC, K-pc);
    mag_i64_t kd = mag_gemm_kdepth(f, kct);
    size_t a_panel = (size_t)(kd*MAG_GEMM_MR)*f->pel;
    size_t b_panel = (size_t)(kd*MAG_GEMM_NR)*f->pel;
    bool first = pc == 0;
    bool last = pc+kct >= K;
    if (pack_b || pc)
      for (mag_i64_t jr=0; jr < nct; jr += MAG_GEMM_NR)
        (*f->panel)(bp + jr/MAG_GEMM_NR*b_panel, yb + (pc*sy0 + (n0+jr)*sy1)*el, mag_vmin((mag_i64_t)MAG_GEMM_NR, nct-jr), MAG_GEMM_NR, kct, sy1, sy0);
    for (mag_i64_t ir=direct_a ? mbt/MAG_GEMM_MR*MAG_GEMM_MR : 0; ir < mbt; ir += MAG_GEMM_MR)
      (*f->panel)(ap + ir/MAG_GEMM_MR*a_panel, xb + ((m0+ir)*sx0 + pc*sx1)*el, mag_vmin((mag_i64_t)MAG_GEMM_MR, mbt-ir), MAG_GEMM_MR, kct, sx0, sx1);
    for (mag_i64_t jr=0; jr < nct; jr += MAG_GEMM_NR) {
      const mag_u8_t *bpp = bp + jr/MAG_GEMM_NR*b_panel;
      mag_i64_t nv = mag_vmin((mag_i64_t)MAG_GEMM_NR, nct-jr);
      for (mag_i64_t ir=0; ir < mbt; ir += MAG_GEMM_MR) {
        mag_f32_t *c = cc + ir*ldc + jr;
        const mag_f32_t *cin = first ? NULL : c;
        #if MAG_HAS_NATIVE_DPBF16
          if (direct_a && ir+MAG_GEMM_MR <= mbt) {
            const mag_bfloat16_t *arow = (const mag_bfloat16_t *)xb + (m0+ir)*sx0 + pc;
            if (last) mag_gemm_ukernel_bf16dp_da(kct, arow, sx0, bpp, cin, ldc, rt + (ir*N + jr)*oel, N, nv, odt);
            else mag_gemm_ukernel_bf16dp_da(kct, arow, sx0, bpp, cin, ldc, c, ldc, MAG_GEMM_NR, MAG_DTYPE_FLOAT32);
            continue;
          }
        #endif
        if (last) (*f->ukernel)(kct, ap + ir/MAG_GEMM_MR*a_panel, bpp, cin, ldc, rt + (ir*N + jr)*oel, N, mag_vmin((mag_i64_t)MAG_GEMM_MR, mbt-ir), nv, odt);
        else (*f->ukernel)(kct, ap + ir/MAG_GEMM_MR*a_panel, bpp, cin, ldc, c, ldc, MAG_GEMM_MR, MAG_GEMM_NR, MAG_DTYPE_FLOAT32);
      }
    }
  }
}

static MAG_HOTPROC void mag_matmul_gemm_impl(
  const mag_kernel_payload_t *payload,
  mag_dtype_t dtype,
  mag_i64_t M,
  mag_i64_t N,
  mag_i64_t K,
  mag_i64_t batch,
  mag_gemm_resolve_batch_t *resolve,
  const void *user,
  void *restrict pr,
  const void *px, mag_i64_t sx0, mag_i64_t sx1,
  const void *py, mag_i64_t sy0, mag_i64_t sy1
) {
  mag_i64_t tc = payload->thread_num;
  bool thin = M <= MAG_GEMM_THIN_MAX_M && sx1 == 1 && (sy1 == K ? sy0 == 1 : (sy0 == N && sy1 == 1));
  bool bf16_dp = false;
  #if MAG_HAS_NATIVE_DPBF16
    bf16_dp = dtype == MAG_DTYPE_BFLOAT16;
    #if defined(__aarch64__) || defined(_M_ARM64)
      bf16_dp = bf16_dp && !payload->cmd->out[0]->ctx->machine.arm64_bf16_dot_slow;
    #endif
  #endif
  const mag_gemm_fmt_t *fmt = &mag_gemm_fmt_f32[dtype];
  #if MAG_HAS_NATIVE_DPBF16
    if (bf16_dp) fmt = &mag_gemm_fmt_bf16dp;
  #endif
  mag_i64_t el = (mag_i64_t)mag_type_trait(dtype)->size;
  if (!thin && batch == 1 && !resolve && tc >= 4 && dtype <= MAG_DTYPE_BFLOAT16
      && M <= MAG_GEMM_MC && N <= MAG_GEMM_NC && K >= 1024
      && 2*((M + MAG_GEMM_MIN_MT - 1)/MAG_GEMM_MIN_MT)*((N + MAG_GEMM_MIN_NT - 1)/MAG_GEMM_MIN_NT) <= tc
      && (size_t)tc*sizeof(mag_f32_t *) <= MAG_CPU_OP_SCRATCH_SIZE) {
    mag_i64_t ti = payload->thread_idx;
    mag_i64_t nk = mag_vmin(tc, K/256);
    mag_i64_t kch = (((K + nk - 1)/nk) + 7) & ~(mag_i64_t)7;
    size_t smark = mag_scratch_arena_mark(&mag_tls_arena);
    mag_i64_t kd = mag_gemm_kdepth(fmt, mag_vmin((mag_i64_t)MAG_GEMM_KC, K));
    mag_i64_t apad = mag_gemm_round_up(M, MAG_GEMM_MR);
    mag_i64_t ldc_max = mag_gemm_round_up(N, MAG_GEMM_NR);
    size_t a_nb = mag_gemm_align_up((size_t)(apad*kd)*fmt->pel);
    size_t b_nb = mag_gemm_align_up((size_t)(ldc_max*kd)*fmt->pel);
    size_t c_nb = mag_gemm_align_up((size_t)(apad*ldc_max)*sizeof(mag_f32_t));
    size_t p_nb = mag_gemm_align_up((size_t)(M*N)*sizeof(mag_f32_t));
    mag_u8_t *sblk = mag_scratch_arena_alloc(&mag_tls_arena, a_nb + b_nb + c_nb + p_nb);
    mag_u8_t *sown = NULL;
    if (mag_unlikely(!sblk)) sblk = sown = (*mag_alloc)(NULL, a_nb + b_nb + c_nb + p_nb, MAG_MM_SCRATCH_ALIGN);
    mag_f32_t **parts = (mag_f32_t **)payload->tile_sched->scratch;
    mag_i64_t k0 = ti*kch, k1 = mag_vmin(K, k0 + kch);
    parts[ti] = NULL;
    if (sblk && k0 < k1) {
      mag_f32_t *part = (mag_f32_t *)(sblk + a_nb + b_nb + c_nb);
      mag_gemm_tile(fmt, MAG_DTYPE_FLOAT32, el, 0, M, 0, N, N, k1-k0, true, part,
        (const mag_u8_t *)px + k0*sx1*el, sx0, sx1, (const mag_u8_t *)py + k0*sy0*el, sy0, sy1, sblk, sblk + a_nb, (mag_f32_t *)(sblk + a_nb + b_nb));
      parts[ti] = part;
    }
    mag_tile_sched_barrier_n(payload->tile_sched, tc, 1);
    mag_i64_t rch = (M + tc - 1)/tc;
    mag_i64_t r0 = mag_vmin(ti*rch, M), r1 = mag_vmin(r0 + rch, M);
    for (mag_i64_t i=r0; i < r1; ++i) {
      for (mag_i64_t n=0; n < N; ++n) {
        mag_f32_t acc = 0.f;
        for (mag_i64_t t=0; t < tc; ++t) if (parts[t]) acc += parts[t][i*N + n];
        switch (dtype) {
          case MAG_DTYPE_FLOAT32: ((mag_f32_t *)pr)[i*N + n] = acc; break;
          case MAG_DTYPE_FLOAT16: ((mag_float16_t *)pr)[i*N + n] = mag_float32_to_float16(acc); break;
          default: ((mag_bfloat16_t *)pr)[i*N + n] = mag_float32_to_bfloat16(acc); break;
        }
      }
    }
    mag_tile_sched_barrier_n(payload->tile_sched, tc, 2);
    if (sown) (*mag_alloc)(sown, 0, MAG_MM_SCRATCH_ALIGN);
    mag_scratch_arena_reset(&mag_tls_arena, smark);
    return;
  }
  mag_i64_t mt, nt;
  if (!thin && batch == 1 && fmt->pairs && sx1 == 1 && !(K & 1)) mag_gemm_pick_tiles_da(tc, M, N, K, &mt, &nt);
  else if (thin || batch != 1 || tc <= 1 || !fmt->pairs || !mag_gemm_pick_tiles_pk(tc, M, N, K, &mt, &nt)) /* f32 kernels: generic picker measured faster */
    mag_gemm_pick_tiles(tc, batch, M, N, K, el, !thin, &mt, &nt);
  mag_i64_t tiles_m = (M + mt-1)/mt;
  mag_i64_t tiles_n = (N + nt-1)/nt;
  mag_i64_t tiles_per_batch = tiles_m*tiles_n;
  mag_i64_t total = batch*tiles_per_batch;
  size_t mark = mag_scratch_arena_mark(&mag_tls_arena);
  mag_u8_t *blk = NULL;
  size_t ap_nb = 0, bp_nb = 0;
  if (!thin) {
    mag_i64_t kd = mag_gemm_kdepth(fmt, mag_vmin((mag_i64_t)MAG_GEMM_KC, K));
    mag_i64_t apad = mag_gemm_round_up(mt, MAG_GEMM_MR);
    mag_i64_t ldc_max = mag_gemm_round_up(nt, MAG_GEMM_NR);
    ap_nb = mag_gemm_align_up((size_t)(apad*kd)*fmt->pel);
    bp_nb = mag_gemm_align_up((size_t)(ldc_max*kd)*fmt->pel);
    size_t cc_nb = mag_gemm_align_up((size_t)(apad*ldc_max)*sizeof(mag_f32_t));
    blk = mag_scratch_arena_alloc(&mag_tls_arena, ap_nb + bp_nb + cc_nb);
  }
  bool b_reusable = !thin && K <= MAG_GEMM_KC;
  mag_i64_t packed_batch = -1;
  mag_i64_t packed_jc = -1;

  bool affine = batch > 1;
  mag_tile_sched_t *sched = payload->tile_sched;
  mag_tile_iter_t it = mag_tile_iter_init(payload->thread_idx, tc, total);
  for (mag_i64_t t = affine ? mag_tile_iter_next(sched, &it) : payload->thread_idx; t >= 0 && t < total;
       t = affine ? mag_tile_iter_next(sched, &it) : tc + mag_tile_sched_acquire_next(sched)) {
    mag_i64_t b = t/tiles_per_batch;
    mag_i64_t rem = t%tiles_per_batch;
    mag_i64_t jc = affine ? rem%tiles_n : rem/tiles_m;
    mag_i64_t ic = affine ? rem/tiles_n : rem%tiles_m;
    void *tpr = pr;
    const void *tpx = px;
    const void *tpy = py;
    if (resolve) (*resolve)(user, b, &tpr, &tpx, &tpy);
    mag_i64_t m0 = ic*mt;
    mag_i64_t m1 = mag_vmin(M, m0+mt);
    mag_i64_t n0 = jc*nt;
    mag_i64_t n1 = mag_vmin(N, n0+nt);
    if (thin) {
      mag_gemm_thin(dtype, sy1 == K, bf16_dp, m0, m1, n0, n1, N, K, tpr, tpx, sx0, tpy, sy0, sy1);
      continue;
    }
    bool pack_b = !(b_reusable && packed_batch == b && packed_jc == jc);
    mag_gemm_tile(fmt, dtype, el, m0, m1, n0, n1, N, K, pack_b, tpr, tpx, sx0, sx1, tpy, sy0, sy1, blk, blk + ap_nb, (mag_f32_t *)(blk + ap_nb + bp_nb));
    packed_batch = b;
    packed_jc = jc;
  }
  mag_scratch_arena_reset(&mag_tls_arena, mark);
}

static MAG_HOTPROC void mag_matmul_gemm(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  mag_i64_t M = x->meta.coords.shape[0];
  mag_i64_t K = x->meta.coords.shape[1];
  mag_i64_t N = y->meta.coords.shape[1];
  mag_i64_t sx0 = x->meta.coords.strides[0];
  mag_i64_t sx1 = x->meta.coords.strides[1];
  mag_i64_t sy0 = y->meta.coords.strides[0];
  mag_i64_t sy1 = y->meta.coords.strides[1];
  void *restrict pr = (void *)mag_tensor_data_ptr_mut(r);
  const void *px = (const void *)mag_tensor_data_ptr(x);
  const void *py = (const void *)mag_tensor_data_ptr(y);
  mag_matmul_gemm_impl(payload, r->meta.dtype, M, N, K, 1, NULL, NULL, pr, px, sx0, sx1, py, sy0, sy1);
}
