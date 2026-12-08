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

static MAG_AINLINE mag_vf32_t mag_vf32_exp(mag_vf32_t x) {
  #if MAG_VF32_NATIVE_SCALEF
    x = mag_vf32_min(mag_vf32_splat(89.f), mag_vf32_max(mag_vf32_splat(-104.f), x));
  #endif
  mag_vf32_t r = mag_vf32_splat(0x1.8p23f);
  mag_vf32_t z = mag_vf32_fmadd(x, mag_vf32_splat(0x1.715476p+0f), r);
  mag_vf32_t n = mag_vf32_sub(z, r);
  mag_vf32_t b = mag_vf32_fnmadd(n, mag_vf32_splat(0x1.7f7d1cp-20f), mag_vf32_fnmadd(n, mag_vf32_splat(0x1.62e4p-1f), x));
  mag_vf32_t u = mag_vf32_mul(b, b);
  mag_vf32_t p = mag_vf32_fmadd(mag_vf32_splat(0x1.555e66p-3f), b, mag_vf32_splat(0x1.fffdb6p-2f)); /* Eval Poly by Estrin Scheme */
  mag_vf32_t q = mag_vf32_fmadd(mag_vf32_splat(0x1.0e4020p-7f), b, mag_vf32_splat(0x1.573e2ep-5f));
  q = mag_vf32_fmadd(q, u, p);
  mag_vf32_t j = mag_vf32_fmadd(q, u, mag_vf32_mul(mag_vf32_splat(0x1.ffffecp-1f), b));
  #if MAG_VF32_NATIVE_SCALEF
    return mag_vf32_scalef(mag_vf32_add(j, mag_vf32_splat(1.0f)), n);
  #else
  mag_vi32_t e = mag_vi32_slli(mag_vi32_reinterpret_from_vf32(z), 23);
  mag_vf32_t k = mag_vf32_reinterpret_from_vi32(mag_vi32_add(e, mag_vi32_reinterpret_from_vf32(mag_vf32_splat(1.0f))));
  mag_vmask32_t c = mag_vf32_cmpgt(mag_vf32_abs(n), mag_vf32_splat(126.0f));
  mag_vf32_t fast = mag_vf32_fmadd(k, j, k);
  if (!mag_vmask32_any(c)) return fast;
  mag_vi32_t d = mag_vi32_and(mag_vi32_from_vmask32(mag_vf32_cmple(n, mag_vf32_zero())), mag_vi32_splat((mag_i32_t)0x82000000u));
  mag_vf32_t s1 = mag_vf32_reinterpret_from_vi32(mag_vi32_add(d, mag_vi32_splat((mag_i32_t)0x7f000000u)));
  mag_vf32_t s2 = mag_vf32_reinterpret_from_vi32(mag_vi32_sub(e, d));
  mag_vmask32_t extreme = mag_vf32_cmpgt(mag_vf32_abs(n), mag_vf32_splat(192.0f));
  mag_vf32_t medium = mag_vf32_mul(mag_vf32_fmadd(s2, j, s2), s1);
  mag_vf32_t huge = mag_vf32_mul(s1, s1);
  return mag_vf32_blend(extreme, huge, mag_vf32_blend(c, medium, fast));
  #endif
}

static MAG_AINLINE mag_vf32_t mag_vf32_tanh(mag_vf32_t x) {
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vf32_t s = mag_vf32_mul(a, a);
  mag_vf32_t p = mag_vf32_splat(-5.70498872745e-3f);
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(2.06390887954e-2f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(-5.37397155531e-2f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(1.33314422036e-1f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(-3.33332819422e-1f));
  mag_vf32_t small = mag_vf32_fmadd(mag_vf32_mul(p, s), a, a);
  mag_vf32_t t = mag_vf32_exp(mag_vf32_mul(mag_vf32_splat(-2.f), a));
  mag_vf32_t big = mag_vf32_fnmadd(mag_vf32_add(t, t), mag_vf32_rcp(mag_vf32_add(mag_vf32_splat(1.f), t)), mag_vf32_splat(1.f));
  mag_vf32_t r = mag_vf32_blend(mag_vf32_cmplt(a, mag_vf32_splat(0.625f)), small, big);
  return mag_vf32_or(r, mag_vf32_and(x, mag_vf32_signmask()));
}

static MAG_AINLINE mag_vf32_t mag_vf32_erf(mag_vf32_t x) {
  mag_vf32_t s = mag_vf32_mul(x, x);
  mag_vf32_t p = mag_vf32_splat(-5.96761703e-4f);
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(4.99119423e-3f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(-2.67681349e-2f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(1.12819925e-1f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(-3.76125336e-1f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(1.28379166e-1f));
  mag_vf32_t small = mag_vf32_fmadd(p, x, x);
  mag_vf32_t t = mag_vf32_abs(x);
  mag_vmask32_t big = mag_vf32_cmpgt(t, mag_vf32_splat(0.927734375f));
  if (!mag_vmask32_any(big)) return small;
  mag_vf32_t r = mag_vf32_fmadd(mag_vf32_splat(-1.72853470e-5f), t, mag_vf32_splat(3.83197126e-4f));
  mag_vf32_t u = mag_vf32_fmadd(mag_vf32_splat(-3.88396438e-3f), t, mag_vf32_splat(2.42546219e-2f));
  r = mag_vf32_fmadd(r, s, u);
  r = mag_vf32_fmadd(r, t, mag_vf32_splat(-1.06777877e-1f));
  r = mag_vf32_fmadd(r, t, mag_vf32_splat(-6.34846687e-1f));
  r = mag_vf32_fmadd(r, t, mag_vf32_splat(-1.28717512e-1f));
  r = mag_vf32_fmadd(r, t, mag_vf32_sub(mag_vf32_zero(), t));
  r = mag_vf32_sub(mag_vf32_splat(1.0f), mag_vf32_exp(r));
  mag_vf32_t sign = mag_vf32_and(x, mag_vf32_reinterpret_from_vi32(mag_vi32_splat((mag_i32_t)0x80000000u)));
  return mag_vf32_blend(big, mag_vf32_or(r, sign), small);
}

static MAG_AINLINE mag_vf32_t mag_vf32_gelu(mag_vf32_t x) {
  mag_vf32_t xc = mag_vf32_min(mag_vf32_max(x, mag_vf32_splat(-5.5f)), mag_vf32_splat(5.5f));
  mag_vf32_t u = mag_vf32_mul(xc, xc);
  mag_vf32_t p = mag_vf32_fmadd(mag_vf32_splat(4.549812467e-08f), u, mag_vf32_splat(1.270420396e-05f));
  mag_vf32_t q = mag_vf32_fmadd(mag_vf32_splat(1.197493932e-06f), u, mag_vf32_splat(7.364793201e-05f));
  p = mag_vf32_fmadd(p, u, mag_vf32_splat(3.376549196e-04f));
  q = mag_vf32_fmadd(q, u, mag_vf32_splat(1.884454878e-03f));
  p = mag_vf32_fmadd(p, u, mag_vf32_splat(9.354541472e-03f));
  q = mag_vf32_fmadd(q, u, mag_vf32_splat(2.864598269e-02f));
  p = mag_vf32_fmadd(p, u, mag_vf32_splat(6.770570331e-02f));
  q = mag_vf32_fmadd(q, u, mag_vf32_splat(2.515224335e-01f));
  p = mag_vf32_fmadd(p, u, mag_vf32_splat(7.978844692e-01f));
  q = mag_vf32_fmadd(q, u, mag_vf32_splat(1.0f));
  mag_vf32_t erf = mag_vf32_div(mag_vf32_mul(xc, p), q);
  mag_vf32_t hx = mag_vf32_mul(mag_vf32_splat(0.5f), x);
  return mag_vf32_fmadd(hx, erf, hx);
}

static MAG_AINLINE void mag_vf32_sincos(mag_vf32_t x, mag_vf32_t *s, mag_vf32_t *c) {
  mag_vf32_t x0 = x;
  mag_vi32_t v2 = mag_vi32_splat(2), v4 = mag_vi32_splat(4);
  mag_vf32_t sign_bit_sin = x;
  x = mag_vf32_and(x, mag_vf32_reinterpret_from_vi32(mag_vi32_splat((mag_i32_t)~0x80000000u)));
  sign_bit_sin = mag_vf32_and(sign_bit_sin, mag_vf32_reinterpret_from_vi32(mag_vi32_splat((mag_i32_t)0x80000000u)));
  mag_vf32_t y = mag_vf32_mul(x, mag_vf32_splat(1.27323954473516f));
  mag_vi32_t imm2 = mag_vf32_trunc_to_vi32(y);
  imm2 = mag_vi32_add(imm2, mag_vi32_splat(1));
  imm2 = mag_vi32_and(imm2, mag_vi32_splat(~1));
  y = mag_vi32_to_f32(imm2);
  mag_vi32_t imm4 = imm2;
  mag_vi32_t imm0 = mag_vi32_slli(mag_vi32_and(imm2, v4), 29);
  imm2 = mag_vi32_and(imm2, v2);
  mag_vmask32_t poly_mask = mag_vi32_cmpeq(imm2, mag_vi32_zero());
  mag_vf32_t swap_sign_bit_sin = mag_vf32_reinterpret_from_vi32(imm0);
  x = mag_vf32_fmadd(y, mag_vf32_splat(-0.78515625f), x);
  x = mag_vf32_fmadd(y, mag_vf32_splat(-2.4187564849853515625e-4f), x);
  x = mag_vf32_fmadd(y, mag_vf32_splat(-3.77489497744594108e-8f), x);
  imm4 = mag_vi32_slli(mag_vi32_andnot(mag_vi32_sub(imm4, v2), v4), 29);
  mag_vf32_t sign_bit_cos = mag_vf32_reinterpret_from_vi32(imm4);
  sign_bit_sin = mag_vf32_xor(sign_bit_sin, swap_sign_bit_sin);
  mag_vf32_t z = mag_vf32_mul(x, x);
  y = mag_vf32_splat(2.443315711809948e-005f);
  y = mag_vf32_fmadd(y, z, mag_vf32_splat(-1.388731625493765e-003f));
  y = mag_vf32_fmadd(y, z, mag_vf32_splat(4.166664568298827e-002f));
  mag_vf32_t t = mag_vf32_mul(y, mag_vf32_mul(z, z));
  y = mag_vf32_add(mag_vf32_fnmadd(mag_vf32_splat(0.5f), z, t), mag_vf32_splat(1.0f));
  mag_vf32_t y2 = mag_vf32_splat(-1.9515295891e-4f);
  y2 = mag_vf32_fmadd(y2, z, mag_vf32_splat(8.3321608736e-3f));
  y2 = mag_vf32_fmadd(y2, z, mag_vf32_splat(-1.6666654611e-1f));
  y2 = mag_vf32_mul(y2, z);
  y2 = mag_vf32_fmadd(y2, x, x);
  mag_vf32_t ss = mag_vf32_blend(poly_mask, y2, y);
  mag_vf32_t cc = mag_vf32_blend(poly_mask, y, y2);
  *s = mag_vf32_xor(ss, sign_bit_sin);
  *c = mag_vf32_xor(cc, sign_bit_cos);
  mag_vmask32_t big = mag_vf32_cmpge(mag_vf32_abs(x0), mag_vf32_splat(8192.0f)); /* 3 term Cody-Waite reduction */
  if (mag_unlikely(mag_vmask32_any(big))) {
    mag_f32_t xs[MAG_VF32_LANES], sv[MAG_VF32_LANES], cv[MAG_VF32_LANES];
    mag_vf32_storeu(xs, x0);
    mag_vf32_storeu(sv, *s);
    mag_vf32_storeu(cv, *c);
    for (mag_i64_t i=0; i < MAG_VF32_LANES; ++i) {
      if (fabsf(xs[i]) >= 8192.0f) {
        sv[i] = sinf(xs[i]);
        cv[i] = cosf(xs[i]);
      }
    }
    *s = mag_vf32_loadu(sv);
    *c = mag_vf32_loadu(cv);
  }
}

static MAG_AINLINE mag_vf32_t mag_vf32_log(mag_vf32_t x) {
  mag_vf32_t x0 = x;
  mag_vf32_t ef;
  x = mag_vf32_frexp_pos(x, &ef);
  mag_vmask32_t m = mag_vf32_cmplt(x, mag_vf32_splat(0.707106781186547524f));
  mag_vf32_t mf = mag_vf32_reinterpret_from_vi32(mag_vi32_from_vmask32(m));
  mag_vf32_t tmp = mag_vf32_and(x, mf);
  x = mag_vf32_sub(x, mag_vf32_splat(1.0f));
  ef = mag_vf32_sub(ef, mag_vf32_and(mag_vf32_splat(1.0f), mf));
  x = mag_vf32_add(x, tmp);
  mag_vf32_t z = mag_vf32_mul(x, x);
  mag_vf32_t y = mag_vf32_splat(7.0376836292e-2f);
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-1.1514610310e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 1.1676998740e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-1.2420140846e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 1.4249322787e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-1.6668057665e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 2.0000714765e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-2.4999993993e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 3.3333331174e-1f));
  y = mag_vf32_mul(mag_vf32_mul(y, x), z);
  y = mag_vf32_fmadd(ef, mag_vf32_splat(-2.12194440e-4f), y);
  y = mag_vf32_sub(y, mag_vf32_mul(z, mag_vf32_splat(0.5f)));
  x = mag_vf32_add(x, y);
  x = mag_vf32_fmadd(ef, mag_vf32_splat(0.693359375f), x);
  return mag_vf32_fixup_log(x0, x);
}

static MAG_AINLINE mag_vf32_t mag_vf32_sigmoid(mag_vf32_t x) {
  mag_vf32_t e = mag_vf32_exp(mag_vf32_sub(mag_vf32_zero(), mag_vf32_abs(x)));
  mag_vf32_t r = mag_vf32_rcp(mag_vf32_add(mag_vf32_splat(1.f), e));
  return mag_vf32_blend(mag_vf32_cmplt(x, mag_vf32_zero()), mag_vf32_mul(e, r), r);
}

static MAG_AINLINE mag_vf32_t mag_vf32_silu(mag_vf32_t x) {
  return mag_vf32_mul(x, mag_vf32_sigmoid(x));
}

static MAG_AINLINE mag_vf32_t mag_vf32_gelu_approx(mag_vf32_t x) {
  mag_vf32_t half = mag_vf32_splat(0.5f);
  mag_vf32_t one = mag_vf32_splat(1.0f);
  mag_vf32_t k = mag_vf32_splat(MAG_SQRT2OVERPI);
  mag_vf32_t c = mag_vf32_splat(MAG_GELU_COEFF);
  mag_vf32_t x2 = mag_vf32_mul(x, x);
  mag_vf32_t x3 = mag_vf32_mul(x2, x);
  mag_vf32_t inner = mag_vf32_mul(k, mag_vf32_fmadd(c, x3, x));
  mag_vf32_t th = mag_vf32_tanh(inner);
  return mag_vf32_mul(mag_vf32_mul(half, x), mag_vf32_add(one, th));
}

static MAG_AINLINE mag_vf32_t mag_vf32_relu(mag_vf32_t x) {
  return mag_vf32_blend(mag_vf32_cmplt(x, mag_vf32_zero()), mag_vf32_zero(), x);
}

static MAG_AINLINE mag_vf32_t mag_vf32_softplus(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f);
  mag_vf32_t e = mag_vf32_exp(mag_vf32_sub(mag_vf32_zero(), mag_vf32_abs(x)));
  mag_vf32_t u = mag_vf32_add(one, e);
  mag_vf32_t d = mag_vf32_sub(u, one);
  mag_vf32_t l1p = mag_vf32_blend(mag_vf32_cmpeq(d, mag_vf32_zero()), e, mag_vf32_mul(mag_vf32_log(u), mag_vf32_div(e, d)));
  return mag_vf32_add(mag_vf32_relu(x), l1p);
}

static MAG_AINLINE mag_vf32_t mag_vf32_step(mag_vf32_t x) {
  return mag_vf32_blend(mag_vf32_cmpgt(x, mag_vf32_zero()), mag_vf32_splat(1.0f), mag_vf32_zero());
}

static MAG_AINLINE mag_vf32_t mag_vf32_hard_sigmoid(mag_vf32_t x) {
  mag_vf32_t y = mag_vf32_mul(mag_vf32_add(x, mag_vf32_splat(3.0f)), mag_vf32_splat(1.0f / 6.0f));
  y = mag_vf32_blend(mag_vf32_cmplt(y, mag_vf32_zero()), mag_vf32_zero(), y);
  return mag_vf32_blend(mag_vf32_cmpgt(y, mag_vf32_splat(1.0f)), mag_vf32_splat(1.0f), y);
}

static MAG_AINLINE mag_vf32_t mag_vf32_tan(mag_vf32_t x) {
  mag_vf32_t s, c;
  mag_vf32_sincos(x, &s, &c);
  return mag_vf32_div(s, c);
}

static MAG_AINLINE mag_vf32_t mag_vf32_sin(mag_vf32_t x) {
  mag_vf32_t s, c;
  mag_vf32_sincos(x, &s, &c);
  return s;
}
static MAG_AINLINE mag_vf32_t mag_vf32_cos(mag_vf32_t x) {
  mag_vf32_t s, c;
  mag_vf32_sincos(x, &s, &c);
  return c;
}

static MAG_AINLINE mag_vf32_t mag_vf32_exp2(mag_vf32_t x) {
  #if MAG_VF32_NATIVE_SCALEF
    x = mag_vf32_min(mag_vf32_splat(129.f), mag_vf32_max(mag_vf32_splat(-151.f), x)); /* see mag_vf32_exp */
  #endif
  mag_vf32_t r = mag_vf32_splat(0x1.8p23f);
  mag_vf32_t z = mag_vf32_add(x, r);
  mag_vf32_t n = mag_vf32_sub(z, r);
  mag_vf32_t b = mag_vf32_mul(mag_vf32_sub(x, n), mag_vf32_splat(0x1.62e430p-1f));
  mag_vf32_t u = mag_vf32_mul(b, b);
  mag_vf32_t p = mag_vf32_fmadd(mag_vf32_splat(0x1.555e66p-3f), b, mag_vf32_splat(0x1.fffdb6p-2f));
  mag_vf32_t q = mag_vf32_fmadd(mag_vf32_splat(0x1.0e4020p-7f), b, mag_vf32_splat(0x1.573e2ep-5f));
  q = mag_vf32_fmadd(q, u, p);
  mag_vf32_t j = mag_vf32_fmadd(q, u, mag_vf32_mul(mag_vf32_splat(0x1.ffffecp-1f), b));
  #if MAG_VF32_NATIVE_SCALEF
    return mag_vf32_scalef(mag_vf32_add(j, mag_vf32_splat(1.0f)), n);
  #else
  mag_vi32_t e = mag_vi32_slli(mag_vi32_reinterpret_from_vf32(z), 23);
  mag_vf32_t k = mag_vf32_reinterpret_from_vi32(mag_vi32_add(e, mag_vi32_reinterpret_from_vf32(mag_vf32_splat(1.0f))));
  mag_vmask32_t c = mag_vf32_cmpgt(mag_vf32_abs(n), mag_vf32_splat(126.0f));
  mag_vf32_t fast = mag_vf32_fmadd(k, j, k);
  if (!mag_vmask32_any(c)) return fast;
  mag_vi32_t d = mag_vi32_and(mag_vi32_from_vmask32(mag_vf32_cmple(n, mag_vf32_zero())), mag_vi32_splat((mag_i32_t)0x82000000u));
  mag_vf32_t s1 = mag_vf32_reinterpret_from_vi32(mag_vi32_add(d, mag_vi32_splat((mag_i32_t)0x7f000000u)));
  mag_vf32_t s2 = mag_vf32_reinterpret_from_vi32(mag_vi32_sub(e, d));
  mag_vmask32_t extreme = mag_vf32_cmpgt(mag_vf32_abs(n), mag_vf32_splat(192.0f));
  mag_vf32_t medium = mag_vf32_mul(mag_vf32_fmadd(s2, j, s2), s1);
  mag_vf32_t huge = mag_vf32_mul(s1, s1);
  return mag_vf32_blend(extreme, huge, mag_vf32_blend(c, medium, fast));
  #endif
}

static MAG_AINLINE void mag_vf32_log_split(mag_vf32_t x, mag_vf32_t *pef, mag_vf32_t *pr) {
  mag_vf32_t ef;
  x = mag_vf32_frexp_pos(x, &ef);
  mag_vmask32_t m = mag_vf32_cmplt(x, mag_vf32_splat(0.707106781186547524f));
  mag_vf32_t mf = mag_vf32_reinterpret_from_vi32(mag_vi32_from_vmask32(m));
  mag_vf32_t tmp = mag_vf32_and(x, mf);
  x = mag_vf32_sub(x, mag_vf32_splat(1.0f));
  ef = mag_vf32_sub(ef, mag_vf32_and(mag_vf32_splat(1.0f), mf));
  x = mag_vf32_add(x, tmp);
  mag_vf32_t z = mag_vf32_mul(x, x);
  mag_vf32_t y = mag_vf32_splat(7.0376836292e-2f);
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-1.1514610310e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 1.1676998740e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-1.2420140846e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 1.4249322787e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-1.6668057665e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 2.0000714765e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat(-2.4999993993e-1f));
  y = mag_vf32_fmadd(y, x, mag_vf32_splat( 3.3333331174e-1f));
  y = mag_vf32_mul(mag_vf32_mul(y, x), z);
  y = mag_vf32_sub(y, mag_vf32_mul(z, mag_vf32_splat(0.5f)));
  *pef = ef;
  *pr = mag_vf32_add(x, y);
}

static MAG_AINLINE mag_vf32_t mag_vf32_log2(mag_vf32_t x) {
  mag_vf32_t ef, r;
  mag_vf32_log_split(x, &ef, &r);
  return mag_vf32_fixup_log(x, mag_vf32_fmadd(r, mag_vf32_splat(1.44269504088896341f), ef));
}

static MAG_AINLINE mag_vf32_t mag_vf32_log10(mag_vf32_t x) {
  mag_vf32_t ef, r;
  mag_vf32_log_split(x, &ef, &r);
  mag_vf32_t y = mag_vf32_fmadd(ef, mag_vf32_splat(2.48745663981195213739e-4f), mag_vf32_mul(r, mag_vf32_splat(0.434294481903251828f)));
  return mag_vf32_fixup_log(x, mag_vf32_fmadd(ef, mag_vf32_splat(3.0078125e-1f), y));
}

static MAG_AINLINE mag_vf32_t mag_vf32_log1p(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f);
  mag_vf32_t u = mag_vf32_add(one, x);
  mag_vf32_t d = mag_vf32_sub(u, one);
  mag_vf32_t r = mag_vf32_blend(mag_vf32_cmpeq(d, mag_vf32_zero()), x, mag_vf32_mul(mag_vf32_log(u), mag_vf32_div(x, d)));
  return mag_vf32_blend(mag_vf32_cmpeq(x, mag_vf32_splat(INFINITY)), x, r);
}

static MAG_AINLINE mag_vf32_t mag_vf32_expm1(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f);
  mag_vf32_t u = mag_vf32_exp(x);
  mag_vf32_t um1 = mag_vf32_sub(u, one);
  mag_vf32_t r = mag_vf32_div(mag_vf32_mul(um1, x), mag_vf32_log(u));
  r = mag_vf32_blend(mag_vf32_cmpeq(u, one), x, r);
  r = mag_vf32_blend(mag_vf32_cmpeq(um1, mag_vf32_splat(-1.0f)), um1, r);
  return mag_vf32_blend(mag_vf32_cmpgt(x, mag_vf32_splat(80.0f)), um1, r);
}

static MAG_AINLINE mag_vf32_t mag_vf32_exp_half(mag_vf32_t a) {
  mag_vf32_t lo = mag_vf32_mul(mag_vf32_exp(a), mag_vf32_splat(0.5f));
  mag_vmask32_t big = mag_vf32_cmpge(a, mag_vf32_splat(88.0f));
  if (!mag_vmask32_any(big)) return lo;
  mag_vf32_t hi = mag_vf32_mul(mag_vf32_exp(mag_vf32_sub(a, mag_vf32_splat(1.0f))), mag_vf32_splat(1.35914091422952261f));
  return mag_vf32_blend(big, hi, lo);
}

static MAG_AINLINE mag_vf32_t mag_vf32_sinh(mag_vf32_t x) {
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vf32_t em = mag_vf32_expm1(a);
  mag_vf32_t small = mag_vf32_mul(mag_vf32_splat(0.5f), mag_vf32_add(em, mag_vf32_div(em, mag_vf32_add(em, mag_vf32_splat(1.0f)))));
  mag_vf32_t e2 = mag_vf32_exp_half(a);
  mag_vf32_t big = mag_vf32_sub(e2, mag_vf32_div(mag_vf32_splat(0.25f), e2));
  mag_vf32_t r = mag_vf32_blend(mag_vf32_cmplt(a, mag_vf32_splat(16.0f)), small, big);
  return mag_vf32_or(r, mag_vf32_and(x, mag_vf32_signmask()));
}

static MAG_AINLINE mag_vf32_t mag_vf32_cosh(mag_vf32_t x) {
  mag_vf32_t e2 = mag_vf32_exp_half(mag_vf32_abs(x));
  return mag_vf32_add(e2, mag_vf32_div(mag_vf32_splat(0.25f), e2));
}

static MAG_AINLINE mag_vf32_t mag_vf32_asin_kernel(mag_vf32_t z, mag_vf32_t s) {
  mag_vf32_t p = mag_vf32_splat(4.2163199048e-2f);
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(2.4181311049e-2f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(4.5470025998e-2f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(7.4953002686e-2f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(1.6666752422e-1f));
  return mag_vf32_fmadd(mag_vf32_mul(p, z), s, s);
}

static MAG_AINLINE mag_vf32_t mag_vf32_asin(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f), half = mag_vf32_splat(0.5f);
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vmask32_t big = mag_vf32_cmpgt(a, half);
  mag_vf32_t zb = mag_vf32_mul(half, mag_vf32_sub(one, a));
  mag_vf32_t z = mag_vf32_blend(big, zb, mag_vf32_mul(a, a));
  mag_vf32_t s = mag_vf32_blend(big, mag_vf32_sqrt(zb), a);
  mag_vf32_t p = mag_vf32_asin_kernel(z, s);
  mag_vf32_t rb = mag_vf32_sub(mag_vf32_splat(1.57079637e+0f), mag_vf32_sub(mag_vf32_add(p, p), mag_vf32_splat(-4.37113883e-8f))); /* pi/2 - 2p */
  mag_vf32_t r = mag_vf32_or(mag_vf32_blend(big, rb, p), mag_vf32_and(x, mag_vf32_signmask()));
  return mag_vf32_blend(mag_vf32_cmpgt(a, one), mag_vf32_splat(NAN), r);
}

static MAG_AINLINE mag_vf32_t mag_vf32_acos(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f), half = mag_vf32_splat(0.5f);
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vmask32_t big = mag_vf32_cmpgt(a, half);
  mag_vf32_t zb = mag_vf32_mul(half, mag_vf32_sub(one, a));
  mag_vf32_t z = mag_vf32_blend(big, zb, mag_vf32_mul(x, x));
  mag_vf32_t s = mag_vf32_blend(big, mag_vf32_sqrt(zb), x);
  mag_vf32_t p = mag_vf32_asin_kernel(z, s);
  mag_vf32_t p2 = mag_vf32_add(p, p);
  mag_vf32_t rn = mag_vf32_sub(mag_vf32_splat(3.14159274e+0f), mag_vf32_sub(p2, mag_vf32_splat(-8.74227766e-8f)));
  mag_vf32_t rs = mag_vf32_sub(mag_vf32_splat(1.57079637e+0f), mag_vf32_sub(p, mag_vf32_splat(-4.37113883e-8f)));
  mag_vf32_t r = mag_vf32_blend(big, mag_vf32_blend(mag_vf32_cmplt(x, mag_vf32_zero()), rn, p2), rs);
  return mag_vf32_blend(mag_vf32_cmpgt(a, one), mag_vf32_splat(NAN), r);
}

static MAG_AINLINE mag_vf32_t mag_vf32_atan(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f), zero = mag_vf32_zero();
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vmask32_t m2 = mag_vf32_cmpgt(a, mag_vf32_splat(2.414213562373095f));
  mag_vmask32_t m1 = mag_vf32_cmpgt(a, mag_vf32_splat(0.4142135623730950f));
  mag_vf32_t num = mag_vf32_blend(m2, mag_vf32_splat(-1.0f), mag_vf32_blend(m1, mag_vf32_sub(a, one), a));
  mag_vf32_t den = mag_vf32_blend(m2, a, mag_vf32_blend(m1, mag_vf32_add(a, one), one));
  mag_vf32_t t = mag_vf32_div(num, den);
  mag_vf32_t yh = mag_vf32_blend(m2, mag_vf32_splat(1.57079637e+0f), mag_vf32_blend(m1, mag_vf32_splat(7.85398185e-1f), zero));
  mag_vf32_t yl = mag_vf32_blend(m2, mag_vf32_splat(-4.37113883e-8f), mag_vf32_blend(m1, mag_vf32_splat(-2.18556941e-8f), zero));
  mag_vf32_t z = mag_vf32_mul(t, t);
  mag_vf32_t p = mag_vf32_splat(8.05374449538e-2f);
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(-1.38776856032e-1f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(1.99777106478e-1f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(-3.33329491539e-1f));
  mag_vf32_t r = mag_vf32_add(yh, mag_vf32_add(mag_vf32_fmadd(mag_vf32_mul(p, z), t, yl), t));
  return mag_vf32_or(r, mag_vf32_and(x, mag_vf32_signmask()));
}

static MAG_AINLINE mag_vf32_t mag_vf32_log_plus(mag_vf32_t u, mag_vf32_t c) {
  mag_vf32_t ef, r;
  mag_vf32_log_split(u, &ef, &r);
  return mag_vf32_fmadd(ef, mag_vf32_splat(0.693359375f), mag_vf32_add(mag_vf32_fmadd(ef, mag_vf32_splat(-2.12194440e-4f), r), c));
}

static MAG_AINLINE mag_vf32_t mag_vf32_log1p_corr(mag_vf32_t w, mag_vf32_t u) {
  return mag_vf32_mul(mag_vf32_sub(w, mag_vf32_sub(u, mag_vf32_splat(1.0f))), mag_vf32_rcp_approx(u));
}

static MAG_AINLINE mag_vf32_t mag_vf32_asinh(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f);
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vf32_t z = mag_vf32_mul(a, a);
  mag_vf32_t p = mag_vf32_splat(9.167728014e-03f);
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(-1.997999661e-02f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(3.001295589e-02f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(-4.461324960e-02f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(7.499889284e-02f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(-1.666666567e-01f));
  mag_vf32_t rs = mag_vf32_fmadd(mag_vf32_mul(a, z), p, a);
  mag_vmask32_t small = mag_vf32_cmplt(a, mag_vf32_splat(0.5f));
  mag_vf32_t r = rs;
  if (!mag_vmask32_all(small)) {
    mag_vmask32_t big = mag_vf32_cmpge(a, mag_vf32_splat(4096.0f));
    mag_vf32_t as = mag_vf32_blend(big, one, a);
    mag_vf32_t a2 = mag_vf32_mul(as, as);
    mag_vf32_t w = mag_vf32_add(as, mag_vf32_div(a2, mag_vf32_add(one, mag_vf32_sqrt(mag_vf32_add(one, a2)))));
    mag_vf32_t u = mag_vf32_add(one, w);
    mag_vf32_t c = mag_vf32_blend(big, mag_vf32_splat(0.693147180559945309f), mag_vf32_log1p_corr(w, u));
    mag_vf32_t rl = mag_vf32_log_plus(mag_vf32_blend(big, a, u), c);
    rl = mag_vf32_blend(mag_vf32_cmpeq(a, mag_vf32_splat(INFINITY)), a, rl);
    r = mag_vf32_blend(small, rs, rl);
  }
  r = mag_vf32_or(r, mag_vf32_and(x, mag_vf32_signmask()));
  return mag_vf32_blend(mag_vf32_cmpeq(x, x), r, x);
}

static MAG_AINLINE mag_vf32_t mag_vf32_acosh(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f);
  mag_vmask32_t big = mag_vf32_cmpge(x, mag_vf32_splat(4096.0f));
  mag_vf32_t t = mag_vf32_sub(mag_vf32_blend(big, one, x), one);
  mag_vf32_t w = mag_vf32_add(t, mag_vf32_sqrt(mag_vf32_mul(t, mag_vf32_add(t, mag_vf32_splat(2.0f)))));
  mag_vf32_t u = mag_vf32_add(one, w);
  mag_vf32_t c = mag_vf32_blend(big, mag_vf32_splat(0.693147180559945309f), mag_vf32_log1p_corr(w, u));
  mag_vf32_t uu = mag_vf32_blend(big, x, u);
  uu = mag_vf32_blend(mag_vf32_cmpge(uu, one), uu, one);
  mag_vf32_t r = mag_vf32_log_plus(uu, c);
  r = mag_vf32_blend(mag_vf32_cmpeq(x, mag_vf32_splat(INFINITY)), x, r);
  r = mag_vf32_blend(mag_vf32_cmplt(x, one), mag_vf32_splat(NAN), r);
  return mag_vf32_blend(mag_vf32_cmpeq(x, x), r, x);
}

static MAG_AINLINE mag_vf32_t mag_vf32_atanh(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f);
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vf32_t z = mag_vf32_mul(a, a);
  mag_vf32_t p = mag_vf32_splat(1.766894460e-01f);
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(5.135954916e-02f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(1.182369292e-01f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(1.422276646e-01f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(2.000251859e-01f));
  p = mag_vf32_fmadd(p, z, mag_vf32_splat(3.333330154e-01f));
  mag_vf32_t rs = mag_vf32_fmadd(mag_vf32_mul(a, z), p, a);
  mag_vmask32_t small = mag_vf32_cmplt(a, mag_vf32_splat(0.5f));
  mag_vf32_t r = rs;
  if (!mag_vmask32_all(small)) {
    mag_vf32_t ab = mag_vf32_blend(mag_vmask32_and(mag_vf32_cmplt(a, one), mag_vmask32_not(small)), a, mag_vf32_splat(0.5f));
    mag_vf32_t w = mag_vf32_div(mag_vf32_add(ab, ab), mag_vf32_sub(one, ab));
    mag_vf32_t u = mag_vf32_add(one, w);
    mag_vf32_t rl = mag_vf32_mul(mag_vf32_splat(0.5f), mag_vf32_log_plus(u, mag_vf32_log1p_corr(w, u)));
    rl = mag_vf32_blend(mag_vf32_cmpeq(a, one), mag_vf32_splat(INFINITY), rl);
    rl = mag_vf32_blend(mag_vf32_cmpgt(a, one), mag_vf32_splat(NAN), rl);
    r = mag_vf32_blend(small, rs, rl);
  }
  r = mag_vf32_or(r, mag_vf32_and(x, mag_vf32_signmask()));
  return mag_vf32_blend(mag_vf32_cmpeq(x, x), r, x);
}

static MAG_AINLINE mag_vf32_t mag_vf32_erfc(mag_vf32_t x) {
  mag_vf32_t one = mag_vf32_splat(1.0f), two = mag_vf32_splat(2.0f);
  mag_vf32_t a = mag_vf32_abs(x);
  mag_vmask32_t neg = mag_vf32_cmplt(x, mag_vf32_zero());
  mag_vf32_t s = mag_vf32_mul(a, a);
  mag_vf32_t p = mag_vf32_splat(4.719996359e-03f);
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(-2.675819397e-02f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(1.128283888e-01f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(-3.761260808e-01f));
  p = mag_vf32_fmadd(p, s, mag_vf32_splat(1.283791661e-01f));
  mag_vf32_t erf = mag_vf32_fmadd(a, p, a);
  mag_vf32_t r0 = mag_vf32_blend(neg, mag_vf32_add(one, erf), mag_vf32_sub(one, erf));
  mag_vmask32_t mid = mag_vf32_cmpge(a, mag_vf32_splat(0.5f));
  if (!mag_vmask32_any(mid)) return r0;
  mag_vf32_t ac = mag_vf32_blend(mag_vf32_cmplt(a, mag_vf32_splat(10.5f)), a, mag_vf32_splat(10.5f));
  ac = mag_vf32_blend(mid, ac, one);
  mag_vmask32_t lo2 = mag_vf32_cmplt(ac, two);
  mag_vf32_t v = mag_vf32_sub(ac, mag_vf32_splat(1.25f));
  mag_vf32_t g1 = mag_vf32_splat(6.076165300e-05f);
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(-1.921115763e-04f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(4.720583966e-04f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(-1.309123239e-03f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(3.552790033e-03f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(-9.085712023e-03f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(2.201155387e-02f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(-5.021787062e-02f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(1.067955568e-01f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(-2.088218927e-01f));
  g1 = mag_vf32_fmadd(g1, v, mag_vf32_splat(3.678229153e-01f));
  mag_vf32_t ri = mag_vf32_div(one, ac);
  mag_vf32_t y = mag_vf32_mul(ri, ri);
  mag_vf32_t g2 = mag_vf32_splat(3.108792877e+01f);
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(-4.179855728e+01f));
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(2.583916473e+01f));
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(-1.026060581e+01f));
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(3.253403425e+00f));
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(-1.037347674e+00f));
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(4.225947857e-01f));
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(-2.820874751e-01f));
  g2 = mag_vf32_fmadd(g2, y, mag_vf32_splat(5.641895533e-01f));
  g2 = mag_vf32_mul(g2, ri);
  mag_vf32_t g = mag_vf32_blend(lo2, g1, g2);
  mag_vf32_t ah = mag_vf32_and(ac, mag_vf32_reinterpret_from_vi32(mag_vi32_splat((mag_i32_t)0xfffff000u)));
  mag_vf32_t hi = mag_vf32_mul(ah, ah);
  mag_vf32_t lo = mag_vf32_mul(mag_vf32_sub(ac, ah), mag_vf32_add(ac, ah));
  mag_vf32_t magic = mag_vf32_splat(0x1.8p23f);
  mag_vf32_t z = mag_vf32_fnmadd(hi, mag_vf32_splat(1.44269504088896341f), magic);
  mag_vf32_t n = mag_vf32_sub(z, magic);
  mag_vf32_t r = mag_vf32_fnmadd(n, mag_vf32_splat(0x1.62e4p-1f), mag_vf32_sub(mag_vf32_zero(), hi));
  r = mag_vf32_sub(mag_vf32_fnmadd(n, mag_vf32_splat(0x1.7f7d1cp-20f), r), lo);
  mag_vf32_t q = mag_vf32_splat(1.985336567e-04f);
  q = mag_vf32_fmadd(q, r, mag_vf32_splat(1.395453000e-03f));
  q = mag_vf32_fmadd(q, r, mag_vf32_splat(8.333419450e-03f));
  q = mag_vf32_fmadd(q, r, mag_vf32_splat(4.166623205e-02f));
  q = mag_vf32_fmadd(q, r, mag_vf32_splat(1.666666567e-01f));
  q = mag_vf32_fmadd(q, r, mag_vf32_splat(0.5f));
  mag_vf32_t e = mag_vf32_fmadd(mag_vf32_mul(q, r), r, r);
  mag_vf32_t m = mag_vf32_fmadd(g, e, g);
  mag_vi32_t ni = mag_vi32_sub(mag_vi32_reinterpret_from_vf32(z), mag_vi32_reinterpret_from_vf32(magic));
  mag_vi32_t n1 = mag_vi32_srai(ni, 1);
  mag_vi32_t n2 = mag_vi32_sub(ni, n1);
  mag_vi32_t bias = mag_vi32_splat(127);
  m = mag_vf32_mul(m, mag_vf32_reinterpret_from_vi32(mag_vi32_slli(mag_vi32_add(n1, bias), 23)));
  m = mag_vf32_mul(m, mag_vf32_reinterpret_from_vi32(mag_vi32_slli(mag_vi32_add(n2, bias), 23)));
  m = mag_vf32_blend(mag_vf32_cmplt(a, mag_vf32_splat(10.5f)), m, mag_vf32_zero());
  mag_vf32_t r1 = mag_vf32_blend(neg, mag_vf32_sub(two, m), m);
  r1 = mag_vf32_blend(mid, r1, r0);
  return mag_vf32_blend(mag_vf32_cmpeq(x, x), r1, x);
}

static MAG_AINLINE mag_vf32_t mag_vf32_clamp(mag_vf32_t v, mag_vf32_t lo, mag_vf32_t hi) {
  mag_vf32_t a = mag_vf32_blend(mag_vf32_cmplt(v, lo), lo, v);
  mag_vf32_t o = mag_vf32_blend(mag_vf32_cmpgt(a, hi), hi, a);
  o = mag_vf32_blend(mag_vf32_cmpne(hi, hi), hi, o);
  return mag_vf32_blend(mag_vf32_cmpne(lo, lo), lo, o);
}

static MAG_AINLINE mag_vf32_t mag_vf32_lerp(mag_vf32_t s, mag_vf32_t e, mag_vf32_t w) {
  mag_vf32_t d = mag_vf32_sub(e, s);
  mag_vf32_t lo = mag_vf32_fmadd(w, d, s);
  mag_vf32_t hi = mag_vf32_fnmadd(d, mag_vf32_sub(mag_vf32_splat(1.f), w), e);
  return mag_vf32_blend(mag_vf32_cmplt(mag_vf32_abs(w), mag_vf32_splat(.5f)), lo, hi);
}

static MAG_AINLINE mag_vf32_t mag_vf32_lerp_uniform(mag_vf32_t s, mag_vf32_t e, mag_vf32_t w, mag_vf32_t omw, bool small) {
  mag_vf32_t d = mag_vf32_sub(e, s);
  return small ? mag_vf32_fmadd(w, d, s) : mag_vf32_fnmadd(d, omw, e);
}

static MAG_AINLINE mag_vf32_t mag_vf32_min_nan(mag_vf32_t a, mag_vf32_t b) {
  return mag_vf32_blend(mag_vf32_cmpunord(a, b), mag_vf32_add(a, b), mag_vf32_min(a, b));
}

static MAG_AINLINE mag_vf32_t mag_vf32_max_nan(mag_vf32_t a, mag_vf32_t b) {
  return mag_vf32_blend(mag_vf32_cmpunord(a, b), mag_vf32_add(a, b), mag_vf32_max(a, b));
}

static MAG_AINLINE mag_f32_t mag_vf32_reduce_min_nan(mag_vf32_t v) {
  if (mag_likely(!mag_vmask32_any(mag_vf32_cmpunord(v, v)))) return mag_vf32_reduce_min(v);
  mag_f32_t lanes[MAG_VF32_LANES];
  mag_vf32_storeu(lanes, v);
  mag_f32_t r = lanes[0];
  for (mag_i64_t l=1; l < MAG_VF32_LANES; ++l) r = mag_fminf_nan(r, lanes[l]);
  return r;
}

static MAG_AINLINE mag_f32_t mag_vf32_reduce_max_nan(mag_vf32_t v) {
  if (mag_likely(!mag_vmask32_any(mag_vf32_cmpunord(v, v)))) return mag_vf32_reduce_max(v);
  mag_f32_t lanes[MAG_VF32_LANES];
  mag_vf32_storeu(lanes, v);
  mag_f32_t r = lanes[0];
  for (mag_i64_t l=1; l < MAG_VF32_LANES; ++l) r = mag_fmaxf_nan(r, lanes[l]);
  return r;
}

static MAG_AINLINE mag_vmask32_t mag_vf32_nan_beats(mag_vf32_t a, mag_vf32_t b) {
  return mag_vmask32_and(mag_vmask32_not(mag_vf32_cmpeq(a, a)), mag_vf32_cmpeq(b, b));
}

static MAG_AINLINE mag_vmask32_t mag_vf32_cmpgt_nan(mag_vf32_t a, mag_vf32_t b) { return mag_vmask32_or(mag_vf32_cmpgt(a, b), mag_vf32_nan_beats(a, b)); }
static MAG_AINLINE mag_vmask32_t mag_vf32_cmplt_nan(mag_vf32_t a, mag_vf32_t b) { return mag_vmask32_or(mag_vf32_cmplt(a, b), mag_vf32_nan_beats(a, b)); }

static MAG_AINLINE mag_vf32_t mag_vf32_renorm(mag_vf32_t v, mag_vi32_t *ve, mag_vmask32_t *special) {
  mag_vi32_t e = mag_vf32_getexp(v);
  *special = mag_vf32_getexp_special(e);
  mag_vi32_t ne = mag_vi32_add(*ve, e);
  *ve = mag_vi32_max(mag_vi32_min(ne, mag_vi32_splat(1<<24)), mag_vi32_splat(-(1<<24)));
  return mag_vf32_getmant(v);
}

static MAG_AINLINE mag_vf32_t mag_vf32_rcp_exact(mag_vf32_t x) { return mag_vf32_div(mag_vf32_splat(1.f), x); }
static MAG_AINLINE mag_vf32_t mag_vf32_neg(mag_vf32_t x) { return mag_vf32_sub(mag_vf32_zero(), x); }
static MAG_AINLINE mag_vf32_t mag_vf32_sqr(mag_vf32_t x) { return mag_vf32_mul(x, x); }
static MAG_AINLINE mag_vf32_t mag_vf32_rsqrt_exact(mag_vf32_t x) { return mag_vf32_div(mag_vf32_splat(1.f), mag_vf32_sqrt(x)); }
static MAG_AINLINE mag_vf32_t mag_vf32_sgn(mag_vf32_t x) {
  return mag_vf32_sub(
    mag_vf32_blend(mag_vf32_cmpgt(x, mag_vf32_zero()), mag_vf32_splat(1.f), mag_vf32_zero()),
    mag_vf32_blend(mag_vf32_cmplt(x, mag_vf32_zero()), mag_vf32_splat(1.f), mag_vf32_zero())
  );
}

static MAG_AINLINE mag_vf32_t mag_vf32_swiglu(mag_vf32_t x, mag_vf32_t y) { return mag_vf32_mul(mag_vf32_silu(x), y); }

static MAG_AINLINE mag_f32_t mag_floordivf(mag_f32_t x, mag_f32_t y) {
  if (y == 0.f) return x/y;
  mag_f32_t mod = fmodf(x, y);
  mag_f32_t div = (x - mod)/y;
  if (mod != 0.f && (y < 0.f) != (mod < 0.f)) div -= 1.f;
  if (div == 0.f) return copysignf(0.f, x/y);
  mag_f32_t fl = floorf(div);
  if (div - fl > .5f) fl += 1.f;
  return fl;
}

#define mag_vf32_scalar_fallback2(F, x, y) ({ \
  mag_f32_t xsto[MAG_VF32_LANES]; \
  mag_f32_t ysto[MAG_VF32_LANES]; \
  mag_f32_t rsto[MAG_VF32_LANES]; \
  mag_vf32_storeu(xsto, (x)); \
  mag_vf32_storeu(ysto, (y)); \
  for (mag_i32_t l=0; l < MAG_VF32_LANES; ++l) rsto[l] = F(xsto[l], ysto[l]); \
  mag_vf32_loadu(rsto); \
})

static MAG_AINLINE mag_vf32_t mag_vf32_pow(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ok = mag_vmask32_and(mag_vf32_cmpgt(x, mag_vf32_zero()), mag_vmask32_and(mag_vf32_isfinite(x), mag_vf32_isfinite(y)));
  if (!mag_vmask32_all(ok)) return mag_vf32_scalar_fallback2(powf, x, y);
  mag_vf32_t r = mag_vf32_exp(mag_vf32_mul(y, mag_vf32_log(x)));
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(2.f)), mag_vf32_mul(x, x), r);
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(.5f)), mag_vf32_sqrt(x), r);
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(1.f)), x, r);
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(-1.f)), mag_vf32_div(mag_vf32_splat(1.f), x), r);
  return mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_zero()), mag_vf32_splat(1.f), r);
}

#if MAG_VF32_FUSED_FMA

static MAG_AINLINE mag_vf32_t mag_vf32_fmod_checked(mag_vf32_t x, mag_vf32_t y, mag_vmask32_t *ok) {
  mag_vf32_t sm = mag_vf32_signmask();
  mag_vf32_t one = mag_vf32_splat(1.f);
  mag_vf32_t qf = mag_vf32_div(x, y);
  *ok = mag_vmask32_and(mag_vmask32_and(mag_vf32_isfinite(x), mag_vf32_isfinite(y)), mag_vmask32_and(mag_vf32_cmpne(y, mag_vf32_zero()), mag_vf32_cmplt(mag_vf32_abs(qf), mag_vf32_splat(0x1p22f))));
  mag_vf32_t q = mag_vf32_trunc(qf);
  mag_vf32_t r = mag_vf32_fnmadd(q, y, x);
  mag_vf32_t sq = mag_vf32_or(one, mag_vf32_and(qf, sm));
  mag_vmask32_t over = mag_vmask32_and(mag_vf32_cmpne(r, mag_vf32_zero()), mag_vf32_cmplt(mag_vf32_mul(r, x), mag_vf32_zero()));
  mag_vmask32_t under = mag_vf32_cmpge(mag_vf32_abs(r), mag_vf32_abs(y));
  q = mag_vf32_blend(over, mag_vf32_sub(q, sq), mag_vf32_blend(under, mag_vf32_add(q, sq), q));
  r = mag_vf32_fnmadd(q, y, x);
  return mag_vf32_blend(mag_vf32_cmpeq(r, mag_vf32_zero()), mag_vf32_and(x, sm), r);
}

static MAG_AINLINE mag_vf32_t mag_vf32_mod(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ok;
  mag_vf32_t r = mag_vf32_fmod_checked(x, y, &ok);
  if (!mag_vmask32_all(ok)) return mag_vf32_scalar_fallback2(mag_remf, x, y);
  mag_vmask32_t fix = mag_vmask32_and(mag_vf32_cmpne(r, mag_vf32_zero()), mag_vmask32_xor(mag_vf32_cmplt(r, mag_vf32_zero()), mag_vf32_cmplt(y, mag_vf32_zero())));
  return mag_vf32_blend(fix, mag_vf32_add(r, y), r);
}

static MAG_AINLINE mag_vf32_t mag_vf32_floordiv(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ok;
  mag_vf32_t mod = mag_vf32_fmod_checked(x, y, &ok);
  if (!mag_vmask32_all(ok)) return mag_vf32_scalar_fallback2(mag_floordivf, x, y);
  mag_vf32_t one = mag_vf32_splat(1.f);
  mag_vf32_t div = mag_vf32_div(mag_vf32_sub(x, mod), y);
  mag_vmask32_t fix = mag_vmask32_and(mag_vf32_cmpne(mod, mag_vf32_zero()), mag_vmask32_xor(mag_vf32_cmplt(y, mag_vf32_zero()), mag_vf32_cmplt(mod, mag_vf32_zero())));
  div = mag_vf32_blend(fix, mag_vf32_sub(div, one), div);
  mag_vf32_t fl = mag_vf32_floor(div);
  fl = mag_vf32_blend(mag_vf32_cmpgt(mag_vf32_sub(div, fl), mag_vf32_splat(.5f)), mag_vf32_add(fl, one), fl);
  mag_vf32_t zero = mag_vf32_and(mag_vf32_div(x, y), mag_vf32_signmask());
  return mag_vf32_blend(mag_vf32_cmpeq(div, mag_vf32_zero()), zero, fl);
}
#endif

#define mag_vf32_fold4(VOP, VLOAD, p, i, n, a0, a1, a2, a3) do { \
  for (; (i)+(MAG_VF32_LANES<<2) <= (n); (i) += (MAG_VF32_LANES<<2)) { \
    a0 = VOP(a0, VLOAD((p)+(i))); \
    a1 = VOP(a1, VLOAD((p)+(i)+MAG_VF32_LANES)); \
    a2 = VOP(a2, VLOAD((p)+(i)+2*MAG_VF32_LANES)); \
    a3 = VOP(a3, VLOAD((p)+(i)+3*MAG_VF32_LANES)); \
  } \
  for (; (i)+MAG_VF32_LANES <= (n); (i) += MAG_VF32_LANES) a0 = VOP(a0, VLOAD((p)+(i))); \
} while (0)
#define mag_vf32_tree4(VOP, a0, a1, a2, a3) VOP(VOP(a0, a1), VOP(a2, a3))

/* per-dtype load/store names: mag_vf32_loadu_<dtype>, mag_vf32_storeu_<dtype> and their masked _tail forms */
static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f32(const mag_f32_t *p) { return mag_vf32_loadu(p); }
static MAG_AINLINE void mag_vf32_storeu_f32(mag_f32_t *p, mag_vf32_t v) { mag_vf32_storeu(p, v);}

static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f32_tail(const mag_f32_t *p, mag_i64_t n) { return mag_vf32_loadu_masked(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_f32_tail(mag_f32_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked(p, v, (mag_i32_t)n); }
static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f16_tail(const mag_f16_t *p, mag_i64_t n) { return mag_vf32_loadu_masked_f16(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_f16_tail(mag_f16_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked_f16(p, v, (mag_i32_t)n); }
static MAG_AINLINE mag_vf32_t mag_vf32_loadu_bf16_tail(const mag_bf16_t *p, mag_i64_t n) { return mag_vf32_loadu_masked_bf16(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_bf16_tail(mag_bf16_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked_bf16(p, v, (mag_i32_t)n); }
static MAG_AINLINE mag_vf32_t mag_vf32_loadu_f8e4m3fn_tail(const mag_f8e4m3fn_t *p, mag_i64_t n) { return mag_vf32_loadu_masked_f8e4m3fn(p, (mag_i32_t)n); }
static MAG_AINLINE void mag_vf32_storeu_f8e4m3fn_tail(mag_f8e4m3fn_t *p, mag_vf32_t v, mag_i64_t n) { mag_vf32_storeu_masked_f8e4m3fn(p, v, (mag_i32_t)n); }
