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

#include "mag_fastdivmod.h"

static mag_u64_t mag_u128_div_64(mag_u64_t hi, mag_u64_t lo, mag_u64_t d, mag_u64_t *r) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  mag_u64_t rr;
  __asm__ __volatile__("div %[v]" : "=a"(rr), "=d"(*r) : [v] "r"(d), "a"(lo), "d"(hi));
  return rr;
#else
  mag_u64_t b = (mag_u64_t)1<<32;
  if (hi >= d) {
    if (r) *r = ~0ull;
    return ~0ull;
  }
  mag_i32_t s = 63 - (mag_i32_t)mag_fls64(d);
  d <<= s;
  hi <<= s;
  hi |= (lo >> (-s&63)) & (mag_u64_t)(-(mag_i64_t)s>>63);
  lo <<= s;
  mag_u32_t n0 = (mag_u32_t)(lo>>32);
  mag_u32_t n1 = (mag_u32_t)(lo&~0u);
  mag_u32_t d0 = (mag_u32_t)(d>>32);
  mag_u32_t d1 = (mag_u32_t)(d&~0u);
  mag_u64_t qh = hi / d0;
  mag_u64_t rh = hi % d0;
  mag_u64_t c1 = qh*d1;
  mag_u64_t c2 = rh*b + n0;
  if (c1 > c2) qh -= c1 - c2 > d ? 2 : 1;
  mag_u32_t q1 = (mag_u32_t) qh;
  mag_u64_t rem = hi * b + n0 - q1 * d;
  qh = rem / d0;
  rh = rem % d0;
  c1 = qh*d1;
  c2 = rh*b + n1;
  if (c1 > c2) qh -= c1 - c2 > d ? 2 : 1;
  mag_u32_t q0 = (mag_u32_t) qh;
  if (r) *r = (rem*b + n1 - q0*d)>>s;
  return (mag_u64_t)q1<<32 | q0;
#endif
}

mag_fastdiv_t mag_fastdiv_init(mag_u64_t d) {
  mag_assert(d != 0, "fastdivmod: division by zero in precompute.");
  mag_fastdiv_t result;
  mag_u32_t fl2d = mag_fls64(d);
  if (!(d & (d-1))) {
    result.magic = 0;
    result.flags = (mag_u8_t)(fl2d-1);
  } else {
    mag_u64_t m, rem;
    m = mag_u128_div_64(1ull<<fl2d, 0, d, &rem);
    mag_assert2(rem > 0 && rem < d);
    m += m;
    if (rem+rem >= d || rem+rem < rem) ++m;
    result.magic = 1+m;
    result.flags = (mag_u8_t) (fl2d|0x40);
  }
  result.flags &= 0x3f;
  return result;
}
