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

#ifndef MAG_MATH_H
#define MAG_MATH_H

#include "mag_def.h"

#ifdef __cplusplus
extern "C" {
#endif

static bool MAG_AINLINE mag_addov64(mag_i64_t a, mag_i64_t b, mag_i64_t *c) {
  #if defined(__GNUC__) || defined(__clang__)
    return __builtin_add_overflow(a, b, c);
  #else
    mag_u64_t r = (mag_u64_t)a+(mag_u64_t)b;
    *c = (mag_i64_t)r;
    return ((a^(mag_i64_t)r)&(b^(mag_i64_t)r)) < 0;
  #endif
}

static bool MAG_AINLINE mag_mulov64(mag_i64_t a, mag_i64_t b, mag_i64_t *c) {
  #ifdef _MSC_VER
    #ifdef _M_ARM64
      mag_u64_t high = __umulh(a, b);
      *c = a*b;
      return high != (*c>>63);
    #else
      mag_i64_t high;
      mag_i64_t low = _mul128(a, b, &high);
      mag_i64_t sign = low>>63;
      *c = low;
      return high != sign;
    #endif
  #else
    return __builtin_mul_overflow(a, b, c);
  #endif
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_u32_t mag_next_pow2_u32(mag_u32_t x) {
  if (mag_unlikely(x <= 1)) return 1;
  --x;
  x |= x>>1;
  x |= x>>2;
  x |= x>>4;
  x |= x>>8;
  x |= x>>16;
  return x+1;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_u64_t mag_powu(mag_u64_t x, mag_u64_t k) {
  if (!k) return 1;
  for (; !(k&1); k >>= 1) x *= x;
  mag_u64_t y = x;
  if (k>>=1) {
    for (;;) {
      x *= x;
      if (k == 1) break;
      if (k&1) y *= x;
      k >>= 1;
    }
    y *= x;
  }
  return y;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_i64_t mag_powi(mag_i64_t x, mag_i64_t k) {
  if (!k) return 1;
  if (k < 0) {
    switch (x) {
      case 0: return 0;
      case 1: return 1;
      case -1: return (k&1) ? -1 : 1;
      default: return 0;
    }
  }
  return (mag_i64_t)mag_powu((mag_u64_t)x, (mag_u64_t)k);
}

/* Remainder functions that adjust for sign, as in Python and MATLAB. C's % operator does not do this 😿 */
static MAG_CUDA_DEVICE MAG_AINLINE mag_f32_t mag_remf(mag_f32_t x, mag_f32_t y) {
  mag_f32_t r = fmodf(x, y);
  if (r != 0.0f && (r < 0.0f) != (y < 0.0f)) r += y;
  return r;
}

/* Trap free signed integral div */
static MAG_CUDA_DEVICE MAG_AINLINE mag_i64_t mag_remi(mag_i64_t x, mag_i64_t y) {
  if (y == 0) return x;
  if (y == -1) return 0;
  mag_i64_t r = x % y;
  if (r != 0 && (r < 0) != (y < 0)) r += y;
  return r;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_i64_t mag_divi(mag_i64_t x, mag_i64_t y) { /* Truncating division. */
  if (y == 0) return -1;
  if (y == -1) return (mag_i64_t)(UINT64_C(0)-(mag_u64_t)x); /* Wrapping */
  return x/y;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_i64_t mag_floordivi(mag_i64_t x, mag_i64_t y) {
  if (y == 0) return -1;
  if (y == -1) return (mag_i64_t)(UINT64_C(0)-(mag_u64_t)x);
  mag_i64_t q = x/y;
  if (x%y != 0 && (x < 0) != (y < 0)) --q;
  return q;
}

static MAG_AINLINE mag_i64_t mag_floordiv_s32(mag_i64_t x, mag_i64_t y) {
  mag_i64_t ys = y == 0 ? 1 : y;
  mag_i64_t q = (mag_i64_t)floor((mag_f64_t)x/(mag_f64_t)ys);
  mag_i64_t r = x - q*ys;
  q -= (ys > 0 && r < 0)|(ys < 0 && r > 0);
  return y == 0 ? -1 : q;
}

static MAG_AINLINE mag_i64_t mag_rem_s32(mag_i64_t x, mag_i64_t y) {
  mag_i64_t ys = y == 0 ? 1 : y;
  mag_i64_t q = (mag_i64_t)floor((mag_f64_t)x/(mag_f64_t)ys);
  mag_i64_t r = x - q*ys;
  r += ((ys > 0 && r < 0)|(ys < 0 && r > 0)) ? ys : 0;
  return y == 0 ? x : r;
}

static MAG_AINLINE mag_u64_t mag_div_u32(mag_u64_t x, mag_u64_t y) {
  mag_u64_t ys = y == 0 ? 1 : y;
  mag_u64_t q = (mag_u64_t)((mag_f64_t)x/(mag_f64_t)ys);
  q -= q*ys > x;
  return y == 0 ? (mag_u64_t)-1 : q;
}

static MAG_AINLINE mag_u64_t mag_rem_u32(mag_u64_t x, mag_u64_t y) {
  mag_u64_t ys = y == 0 ? 1 : y;
  mag_u64_t q = (mag_u64_t)((mag_f64_t)x/(mag_f64_t)ys);
  q -= q*ys > x;
  return y == 0 ? x : x - q*ys;
}

static MAG_AINLINE bool mag_fits_f64_exact(mag_i64_t x, mag_i64_t y) {
  return !((mag_u64_t)(x + (INT64_C(1)<<52))>>53) && !((mag_u64_t)(y + (INT64_C(1)<<52))>>53);
}

static MAG_AINLINE mag_i64_t mag_floordiv_s64(mag_i64_t x, mag_i64_t y) {
  return mag_likely(mag_fits_f64_exact(x, y)) ? mag_floordiv_s32(x, y) : mag_floordivi(x, y);
}

static MAG_AINLINE mag_i64_t mag_rem_s64(mag_i64_t x, mag_i64_t y) {
  return mag_likely(mag_fits_f64_exact(x, y)) ? mag_rem_s32(x, y) : mag_remi(x, y);
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_i64_t mag_sat_cvt_f642i64(mag_f64_t x) {
  if (x!=x) return 0;
  if (x >= 9223372036854775808.0) return MAG_I64_MAX;
  if (x <= -9223372036854775808.0) return INT64_MIN;
  return (mag_i64_t)x;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_u64_t mag_sat_cvt_f642u64(mag_f64_t x) {
  if (x < 0.0) return (mag_u64_t)mag_sat_cvt_f642i64(x);
  if (x!=x) return 0;
  if (x >= 18446744073709551616.0) return MAG_U64_MAX;
  return (mag_u64_t)x;
}

#define mag_swap(T, a, b) do { T tmp = (a); (a) = (b); (b) = tmp; } while (0)
#define mag_vmax(x, y) (((x)>(y))?(x):(y))
#define mag_vmin(x, y) (((x)<(y))?(x):(y))
#define mag_vclamp(v, lo, hi) ((v)<(lo)?(lo):(v)>(hi)?(hi):(v))
#define mag_align_up(x, al) (((x)+(al)-1)&-(al))
#define mag_align_down(x, al) ((x)&-(al))
#define MAG_PI 3.14159265358979323846264338327950288
#define MAG_TAU 6.283185307179586476925286766559005768394338798f /* τ=2π */
#define MAG_INVSQRT2 0.707106781186547524400844362104849039284835937f /* 1/√2 */
#define MAG_SQRT2OVERPI 0.797884560802865355879892119868763736951717263f
#define MAG_GELU_COEFF 0.044715f /* Coefficient for GELU approximation. */
#define MAG_BESSEL_I0_TERMS 32 /* Taylor terms of the tensor i0 */

static mag_f64_t mag_bessel_i0(mag_f64_t x, mag_i32_t terms) { /* Using Taylor series */
  mag_f64_t y=0.25*x*x;
  mag_f64_t t=1.0,r=1.0;
  for (mag_i32_t k=1; k < terms; ++k) {
    t*=y/((mag_f64_t)k*(mag_f64_t)k);
    r+=t;
  }
  return r;
}

static mag_i64_t mag_gcd(mag_i64_t a, mag_i64_t b) {
  while (b) {
    mag_i64_t t = a%b;
    a = b;
    b = t;
  }
  return a;
}

static mag_u16_t MAG_AINLINE mag_bswap16(mag_u16_t x) {
#if (defined(__GNUC__) && ((__GNUC__ > 4) || (__GNUC__ == 4 && __GNUC_MINOR__ >= 3))) || defined(__clang__)
  x = __builtin_bswap16(x);
#else
  x = (x&0xff00)>>8 | x&0xff<<8;
#endif
  return x;
}
static mag_u32_t MAG_AINLINE mag_bswap32(mag_u32_t x) {
#if (defined(__GNUC__) && ((__GNUC__ > 4) || (__GNUC__ == 4 && __GNUC_MINOR__ >= 3))) || defined(__clang__)
  x = __builtin_bswap32(x);
#else
  x = (x&0xff000000)>>24 |
    (x&0xff0000)>>8 |
    (x&0xff00)<<8 |
    (x&0xff)<<24;
#endif
  return x;
}
static mag_u64_t MAG_AINLINE mag_bswap64(mag_u64_t x) {
#if (defined(__GNUC__) && ((__GNUC__ > 4) || (__GNUC__ == 4 && __GNUC_MINOR__ >= 3))) || defined(__clang__)
  x = __builtin_bswap64(x);
#else
  x = (x&0xff00000000000000)>>56 |
    (x&0xff000000000000)>>40 |
    (x&0xff0000000000)>>24 |
    (x&0xff00000000)>>8 |
    (x&0xff000000)<<8 |
    (x&0xff0000)<<24 |
    (x&0xff00)<<40 |
    (x&0xff)<<56;
#endif
  return x;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_u32_t mag_mulhilo32(mag_u32_t x, mag_u32_t y, mag_u32_t *hi) {
  #ifdef __CUDA_ARCH__
    *hi = __umulhi(x, y);
    return x*y;
  #else
    mag_u64_t p = (mag_u64_t)x*(mag_u64_t)y;
    *hi = p>>32;
    return (mag_u32_t)p;
  #endif
}

static MAG_AINLINE mag_u64_t mag_mulhilo64(mag_u64_t x, mag_u64_t y) {
#if defined(_MSC_VER) && (!defined(__clang__) || _MSC_VER > 1930) && (defined(_M_X64) || defined(_M_ARM64))
  return __umulh(x, y);
#elif defined(__SIZEOF_INT128__)
  unsigned __int128 xl = x, yl = y;
  unsigned __int128 rl = xl*yl;
  return (mag_u64_t)(rl>>64);
#else
  /* Fastdivmod is slow with this (IPC raise a lot), because we have NO fast compiler intrinsics */
  mag_u32_t x0 = (mag_u32_t)(x&~0u);
  mag_u32_t x1 = (mag_u32_t)(x>>32);
  mag_u32_t y0 = (mag_u32_t)(y&~0u);
  mag_u32_t y1 = (mag_u32_t)(y>>32);
  mag_u32_t x0y0_hi;
  mag_mulhilo32(x0, y0, &x0y0_hi);
  mag_u64_t x0y1 = x0*(mag_u64_t)y1;
  mag_u64_t x1y0 = x1*(mag_u64_t)y0;
  mag_u64_t x1y1 = x1*(mag_u64_t)y1;
  mag_u64_t temp = x1y0 + x0y0_hi;
  mag_u64_t tlo = temp&~0u;
  mag_u64_t thi = temp>>32;
  return x1y1 + thi + ((tlo + x0y1)>>32);
#endif
}

static MAG_AINLINE mag_i32_t mag_popcnt64(mag_u64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcountll((unsigned long long)x);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM 64))
  return __popcnt64(x);
#else
  x -= (x>>1)&0x5555555555555555ull;
  x = (x&0x3333333333333333ull)+((x>>2)&0x3333333333333333ull);
  x = (x+(x>>4))&0x0f0f0f0f0f0f0f0full;
  return (x*0x0101010101010101ull)>>56;
#endif
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_f32_t mag_fminf_nan(mag_f32_t a, mag_f32_t b) { return a != a || b != b ? a+b : fminf(a, b); }
static MAG_CUDA_DEVICE MAG_AINLINE mag_f32_t mag_fmaxf_nan(mag_f32_t a, mag_f32_t b) { return a != a || b != b ? a+b : fmaxf(a, b); }

static MAG_CUDA_DEVICE MAG_AINLINE mag_f32_t mag_clampf(mag_f32_t v, mag_f32_t lo, mag_f32_t hi) {
  mag_f32_t o = (v < lo ? lo : v) > hi ? hi : (v < lo ? lo : v);
  if (lo != lo || hi != hi) o = lo != lo ? lo : hi;
  return o;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_f32_t mag_lerpf(mag_f32_t s, mag_f32_t e, mag_f32_t w) {
  mag_f32_t d = e - s;
  return fabsf(w) < .5f ? s + w*d : e - d*(1.f - w);
}

/* Order preserving keys (native width, NaN -> max key, ignore +-0) */

static MAG_CUDA_DEVICE MAG_AINLINE mag_u32_t mag_ordkey_f32(mag_f32_t f) {
  union { mag_f32_t f; mag_u32_t u; } castor = {.f=f};
  mag_u32_t u=castor.u;
  mag_u32_t a = 0x7fffffffu&u;
  u = a ? u : 0;
  mag_u32_t m = (mag_u32_t)((mag_i32_t)u>>31);
  mag_u32_t key = u^(m|0x80000000u);
  return a > 0x7f800000u ? 0xffffffffu : key;
}

static MAG_CUDA_DEVICE MAG_AINLINE mag_u32_t mag_ordkey_h16(mag_u16_t b, mag_u16_t inf_bits) {
  mag_u32_t a = b & 0x7fffu;
  mag_u32_t u = a ? b : 0;
  mag_u32_t m = (0x8000u&u)?0xffffu : 0;
  mag_u32_t key = (u^(m|0x8000u))&0xffffu;
  return a > inf_bits ? 0xffffu : key;
}

#define mag_ordkey_f16(x) mag_ordkey_h16((x).bits, 0x7c00)
#define mag_ordkey_bf16(x) mag_ordkey_h16((x).bits, 0x7f80)
#define mag_ordkey_u(x) (x)
#define mag_ordkey_s8(x) ((mag_u32_t)(mag_u8_t)((mag_u8_t)(x)^0x80u))
#define mag_ordkey_s16(x) ((mag_u32_t)(mag_u16_t)((mag_u16_t)(x)^0x8000u))
#define mag_ordkey_s32(x) ((mag_u32_t)(x)^0x80000000u)
#define mag_ordkey_s64(x) ((mag_u64_t)(x)^UINT64_C(0x8000000000000000))
#define mag_topk_better(ka, ia, kb, ib) ((ka) > (kb) || ((ka) == (kb) && (ia) < (ib)))

#ifdef __cplusplus
}
#endif

#endif
