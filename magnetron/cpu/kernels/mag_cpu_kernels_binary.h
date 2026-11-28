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

#include "../mag_cpu_vectorize_plan.h"

static MAG_AINLINE float mag_fn_add_f32(float x, float y) { return x+y; }
static MAG_AINLINE float mag_fn_sub_f32(float x, float y) { return x-y; }
static MAG_AINLINE float mag_fn_mul_f32(float x, float y) { return x*y; }
static MAG_AINLINE float mag_fn_div_f32(float x, float y) { return x/y; }
static MAG_AINLINE float mag_fn_floordiv_f32(float x, float y) {
  if (y == 0.f) return x/y;
  float mod = fmodf(x, y);
  float div = (x - mod)/y;
  if (mod != 0.f && (y < 0.f) != (mod < 0.f)) div -= 1.f;
  if (div == 0.f) return copysignf(0.f, x/y);
  float fl = floorf(div);
  if (div - fl > .5f) fl += 1.f;
  return fl;
}
static MAG_AINLINE float mag_fn_mod_f32(float x, float y) { return mag_remf(x,y); }
static MAG_AINLINE float mag_fn_pow_f32(float x, float y) { return powf(x,y); }
static MAG_AINLINE float mag_fn_min_f32(float x, float y) { return (x != x || y != y) ? x+y : fminf(x,y); }
static MAG_AINLINE float mag_fn_max_f32(float x, float y) { return (x != x || y != y) ? x+y : fmaxf(x,y); }
static MAG_AINLINE float mag_fn_swiglu_f32(float x, float y) { return mag_fn_silu_f32(x)*y; }

#define mag_def_float_bin_wrappers(name) \
  static MAG_AINLINE mag_float16_t mag_fn_##name##_f16(mag_float16_t x, mag_float16_t y) { return mag_float32_to_float16(mag_fn_##name##_f32(mag_float16_to_float32(x), mag_float16_to_float32(y))); } \
  static MAG_AINLINE mag_bfloat16_t mag_fn_##name##_bf16(mag_bfloat16_t x, mag_bfloat16_t y) { return mag_float32_to_bfloat16(mag_fn_##name##_f32(mag_bfloat16_to_float32(x), mag_bfloat16_to_float32(y))); } \
  static MAG_AINLINE mag_float8_e4m3fn_t mag_fn_##name##_f8_e4m3fn(mag_float8_e4m3fn_t x, mag_float8_e4m3fn_t y) { return mag_float32_to_float8_e4m3fn(mag_fn_##name##_f32(mag_float8_e4m3fn_to_float32(x), mag_float8_e4m3fn_to_float32(y))); }

mag_def_float_bin_wrappers(add)
mag_def_float_bin_wrappers(sub)
mag_def_float_bin_wrappers(mul)
mag_def_float_bin_wrappers(div)
mag_def_float_bin_wrappers(floordiv)
mag_def_float_bin_wrappers(mod)
mag_def_float_bin_wrappers(pow)
mag_def_float_bin_wrappers(min)
mag_def_float_bin_wrappers(max)
mag_def_float_bin_wrappers(swiglu)

#undef mag_def_float_bin_wrappers

static MAG_AINLINE mag_vf32_t mag_vec_add_f32(mag_vf32_t x, mag_vf32_t y) { return mag_vf32_add(x,y); }
static MAG_AINLINE mag_vf32_t mag_vec_sub_f32(mag_vf32_t x, mag_vf32_t y) { return mag_vf32_sub(x,y); }
static MAG_AINLINE mag_vf32_t mag_vec_mul_f32(mag_vf32_t x, mag_vf32_t y) { return mag_vf32_mul(x,y); }
static MAG_AINLINE mag_vf32_t mag_vec_div_f32(mag_vf32_t x, mag_vf32_t y) { return mag_vf32_div(x,y); }
static MAG_AINLINE mag_vf32_t mag_vec_swiglu_f32(mag_vf32_t x, mag_vf32_t y) { return mag_vf32_mul(mag_vf32_silu(x), y); }

static MAG_AINLINE mag_vf32_t mag_vec_min_f32(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ord = mag_vmask32_and(mag_vf32_cmpeq(x, x), mag_vf32_cmpeq(y, y));
  return mag_vf32_blend(ord, mag_vf32_min(x, y), mag_vf32_add(x, y));
}
static MAG_AINLINE mag_vf32_t mag_vec_max_f32(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ord = mag_vmask32_and(mag_vf32_cmpeq(x, x), mag_vf32_cmpeq(y, y));
  return mag_vf32_blend(ord, mag_vf32_max(x, y), mag_vf32_add(x, y));
}

#define mag_vec_scalar_fallback(F, x, y) ({ \
  float xs_[MAG_VF32_LANES], ys_[MAG_VF32_LANES], rs_[MAG_VF32_LANES]; \
  mag_vf32_storeu(xs_, (x)); mag_vf32_storeu(ys_, (y)); \
  for (int l_=0; l_ < MAG_VF32_LANES; ++l_) rs_[l_] = F(xs_[l_], ys_[l_]); \
  mag_vf32_loadu(rs_); \
})

static MAG_AINLINE mag_vf32_t mag_vec_pow_f32(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ok = mag_vmask32_and(mag_vf32_cmpgt(x, mag_vf32_zero()), mag_vmask32_and(mag_vf32_isfinite(x), mag_vf32_isfinite(y)));
  if (!mag_vmask32_all(ok)) return mag_vec_scalar_fallback(mag_fn_pow_f32, x, y);
  mag_vf32_t r = mag_vf32_exp(mag_vf32_mul(y, mag_vf32_log(x)));
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(2.f)), mag_vf32_mul(x, x), r);
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(.5f)), mag_vf32_sqrt(x), r);
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(1.f)), x, r);
  r = mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_splat(-1.f)), mag_vf32_div(mag_vf32_splat(1.f), x), r);
  return mag_vf32_blend(mag_vf32_cmpeq(y, mag_vf32_zero()), mag_vf32_splat(1.f), r);
}

#if MAG_VF32_FUSED_FMA

static MAG_AINLINE mag_vf32_t mag_vec_fmod_f32(mag_vf32_t x, mag_vf32_t y, mag_vmask32_t *ok) {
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

static MAG_AINLINE mag_vf32_t mag_vec_mod_f32(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ok;
  mag_vf32_t r = mag_vec_fmod_f32(x, y, &ok);
  if (!mag_vmask32_all(ok)) return mag_vec_scalar_fallback(mag_fn_mod_f32, x, y);
  mag_vmask32_t fix = mag_vmask32_and(mag_vf32_cmpne(r, mag_vf32_zero()), mag_vmask32_xor(mag_vf32_cmplt(r, mag_vf32_zero()), mag_vf32_cmplt(y, mag_vf32_zero())));
  return mag_vf32_blend(fix, mag_vf32_add(r, y), r);
}

static MAG_AINLINE mag_vf32_t mag_vec_floordiv_f32(mag_vf32_t x, mag_vf32_t y) {
  mag_vmask32_t ok;
  mag_vf32_t mod = mag_vec_fmod_f32(x, y, &ok);
  if (!mag_vmask32_all(ok)) return mag_vec_scalar_fallback(mag_fn_floordiv_f32, x, y);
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


#define mag_fn_add_int(x,y) ((uint64_t)(x)+(uint64_t)(y))
#define mag_fn_sub_int(x,y) ((uint64_t)(x)-(uint64_t)(y))
#define mag_fn_mul_int(x,y) ((uint64_t)(x)*(uint64_t)(y))
#define mag_fn_div_i(x,y) mag_divi((x),(y))
#define mag_fn_div_u(x,y) ((y) ? (x)/(y) : -1)
#define mag_fn_and_int(x,y) ((x)&(y))
#define mag_fn_or_int(x,y) ((x)|(y))
#define mag_fn_xor_int(x,y) ((x)^(y))
#define mag_fn_floordiv_i(x,y) (sizeof(x)<=4 ? mag_floordiv_s32((x),(y)) : mag_floordiv_s64((x),(y)))
#define mag_fn_floordiv_u(x,y) (sizeof(x)<=4 ? (int64_t)mag_div_u32((x),(y)) : (int64_t)mag_fn_div_u((x),(y)))
#define mag_fn_mod_i(x,y) (sizeof(x)<=4 ? mag_rem_s32((x),(y)) : mag_rem_s64((x),(y)))
#define mag_fn_mod_u(x,y) (sizeof(x)<=4 ? (uint64_t)mag_rem_u32((x),(y)) : (uint64_t)((y) ? (x)%(y) : (x)))
#define mag_fn_pow_i(x,y) mag_powi((x),(y))
#define mag_fn_pow_u(x,y) mag_powu((x),(y))
#define mag_fn_shl_i(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (T)((uint64_t)(x)<<(y)))
#define mag_fn_shl_u(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (T)((uint64_t)(x)<<(y)))
#define mag_fn_shr_i(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (x)>>(y))
#define mag_fn_shr_u(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (x)>>(y))
#define mag_fn_min_int(x,y) ((x)<(y)?(x):(y))
#define mag_fn_max_int(x,y) ((x)>(y)?(x):(y))

#define mag_bin_stride_iter(T, RT, ...) \
    { \
      mag_strided_plan_t plan; \
      if (mag_strided_plan_init(&plan, r, (const mag_tensor_t *const[2]){x, y}, 2)) { \
        T sbx_[MAG_STRIDED_BUF], sby_[MAG_STRIDED_BUF]; \
        int64_t s0_ = plan.step[0], s1_ = plan.step[1]; \
        for (int64_t i=ra; i < rb; ) { \
          int64_t o = i/plan.inner; \
          int64_t j = i - o*plan.inner; \
          int64_t run = mag_vmin(plan.inner-j, rb-i); \
          int64_t rbo, ib_[3]; \
          mag_strided_plan_step(&plan, o, &rbo, ib_); \
          const T *sx_ = bx + ib_[0] + j*s0_; \
          const T *sy_ = by + ib_[1] + j*s1_; \
          RT *pr0_ = br + rbo + j; \
          for (int64_t c=0; c < run; c += MAG_STRIDED_BUF) { \
            int64_t n = mag_vmin((int64_t)MAG_STRIDED_BUF, run-c); \
            RT *pr = pr0_ + c; \
            const T *px = sx_ + c*s0_; \
            const T *py = sy_ + c*s1_; \
            if (s0_ != 1) { mag_strided_gather(T, sbx_, px, s0_, n); px = sbx_; } \
            if (s1_ != 1) { mag_strided_gather(T, sby_, py, s1_, n); py = sby_; } \
            __VA_ARGS__ \
          } \
          i += run; \
        } \
        return MAG_OK; \
      } \
    }

#define mag_bin_exec_impl(T, RT, EXPR) \
    mag_binary_vectorization_plan_t plan; \
    if (mag_binary_vectorization_plan_init(&plan, r, x, y)) { \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, xb, yb; \
        mag_binary_vectorization_plan_step(&plan, o, &rbo, &xb, &yb); \
        const T *px = bx + xb + ((plan.flags&MAG_VAX_CX) ? 0 : j); \
        const T *py = by + yb + ((plan.flags&MAG_VAX_CY) ? 0 : j); \
        RT *pr = br + rbo + j; \
        if ((plan.flags&MAG_VAX_CX) && (plan.flags&MAG_VAX_CY)) { T xa = *px; T ya = *py; RT v = EXPR; for (int64_t t=0; t < run; ++t) pr[t] = v; } \
        else if (plan.flags&MAG_VAX_CX) { T xa = *px; for (int64_t t=0; t < run; ++t) { T ya = py[t]; pr[t] = EXPR; } } \
        else if (plan.flags&MAG_VAX_CY) { T ya = *py; for (int64_t t=0; t < run; ++t) { T xa = px[t]; pr[t] = EXPR; } } \
        else { for (int64_t t=0; t < run; ++t) { T xa = px[t]; T ya = py[t]; pr[t] = EXPR; } } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_bin_stride_iter(T, RT, for (int64_t t=0; t < n; ++t) { T xa = px[t]; T ya = py[t]; pr[t] = EXPR; })

#define mag_splat_f32(x) mag_vf32_splat(x)
#define mag_splat_f16(x) mag_vf32_splat(mag_float16_to_float32(x))
#define mag_splat_bf16(x) mag_vf32_splat(mag_bfloat16_to_float32(x))
#define mag_splat_f8_e4m3fn(x) mag_vf32_splat(mag_float8_e4m3fn_to_float32(x))

#define mag_bin_exec_impl_simd(T, LOAD, STORE, SPLAT, VF, F) \
    mag_binary_vectorization_plan_t plan; \
    if (mag_binary_vectorization_plan_init(&plan, r, x, y)) { \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, xb, yb; \
        mag_binary_vectorization_plan_step(&plan, o, &rbo, &xb, &yb); \
        const T *px = bx + xb + ((plan.flags&MAG_VAX_CX) ? 0 : j); \
        const T *py = by + yb + ((plan.flags&MAG_VAX_CY) ? 0 : j); \
        T *pr = br + rbo + j; \
        int64_t t = 0; \
        if ((plan.flags&MAG_VAX_CX) && (plan.flags&MAG_VAX_CY)) { \
          T v = F(*px, *py); \
          for (; t < run; ++t) pr[t] = v; \
        } else if ((plan.flags&MAG_VAX_CX) || (plan.flags&MAG_VAX_CY)) { \
          T cs = (plan.flags&MAG_VAX_CX) ? *px : *py; \
          mag_vf32_t vc = SPLAT(cs); \
          if (plan.flags&MAG_VAX_CX) { \
            for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) STORE(pr+t, VF(vc, LOAD(py+t))); \
            if (t < run) STORE##_tail(pr+t, VF(vc, LOAD##_tail(py+t, run-t)), run-t); \
          } else { \
            for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(px+t), vc)); \
            if (t < run) STORE##_tail(pr+t, VF(LOAD##_tail(px+t, run-t), vc), run-t); \
          } \
        } else { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(px+t), LOAD(py+t))); \
          if (t < run) STORE##_tail(pr+t, VF(LOAD##_tail(px+t, run-t), LOAD##_tail(py+t, run-t)), run-t); \
        } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_bin_stride_iter(T, T, \
      int64_t t = 0; \
      for (; t+MAG_VF32_LANES <= n; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(px+t), LOAD(py+t))); \
      if (t < n) STORE##_tail(pr+t, VF(LOAD##_tail(px+t, n-t), LOAD##_tail(py+t, n-t)), n-t); \
    )


#define MAG_BIN_TILE 32
#define mag_bin_tile_gather(T, dst, base, sA, sB, an, bn) \
    if ((sA) == 1 || (sB) != 1) { for (int64_t tb=0; tb < (bn); ++tb) { const T *c = (base) + tb*(sB); for (int64_t ta=0; ta < (an); ++ta) (dst)[tb*MAG_BIN_TILE+ta] = c[ta*(sA)]; } } \
    else { for (int64_t ta=0; ta < (an); ++ta) { const T *c = (base) + ta*(sA); for (int64_t tb=0; tb < (bn); ++tb) (dst)[tb*MAG_BIN_TILE+ta] = c[tb]; } }

#define mag_bin_tiled_impl(T, RT, ...) \
    if (r->meta.coords.rank >= 2 && x->meta.coords.rank <= r->meta.coords.rank && y->meta.coords.rank <= r->meta.coords.rank) { \
      int64_t rank = r->meta.coords.rank; \
      int64_t dx = rank - x->meta.coords.rank, dy = rank - y->meta.coords.rank; \
      const int64_t *rs = r->meta.coords.shape; \
      int64_t rt[MAG_MAX_DIMS], xt[MAG_MAX_DIMS], yt[MAG_MAX_DIMS]; \
      bool ok = true; \
      for (int64_t d=0; d < rank; ++d) { \
        int64_t xsd = d < dx ? 1 : x->meta.coords.shape[d-dx]; \
        int64_t ysd = d < dy ? 1 : y->meta.coords.shape[d-dy]; \
        rt[d] = rs[d] == 1 ? 0 : r->meta.coords.strides[d]; \
        xt[d] = d < dx || xsd == 1 ? 0 : x->meta.coords.strides[d-dx]; \
        yt[d] = d < dy || ysd == 1 ? 0 : y->meta.coords.strides[d-dy]; \
        if ((xsd != 1 && xsd != rs[d]) || (ysd != 1 && ysd != rs[d])) ok = false; \
      } \
      mag_tile_plan_t tp; \
      if (ok && mag_tile_plan_init(&tp, r, rt, xt, yt, MAG_BIN_TILE)) { \
        T tx[MAG_BIN_TILE*MAG_BIN_TILE], ty[MAG_BIN_TILE*MAG_BIN_TILE]; \
        RT tr[MAG_BIN_TILE*MAG_BIN_TILE]; \
        int64_t org[MAG_MAX_DIMS]; \
        for (int64_t tile_i=0; tile_i < tp.ntiles; ++tile_i) { \
          mag_tile_plan_origin(&tp, tile_i, org); \
          int64_t first = 0, ro = 0, xo = 0, yo = 0; \
          for (int64_t k=0; k < rank; ++k) { first += org[k]*tp.cstr[k]; ro += org[k]*rt[k]; xo += org[k]*xt[k]; yo += org[k]*yt[k]; } \
          if (first >= rb) break; \
          if (first < ra) continue; \
          int64_t an = mag_vmin(MAG_BIN_TILE, rs[tp.a]-org[tp.a]), bn = mag_vmin(MAG_BIN_TILE, rs[tp.b]-org[tp.b]); \
          mag_bin_tile_gather(T, tx, bx + xo, xt[tp.a], xt[tp.b], an, bn) \
          mag_bin_tile_gather(T, ty, by + yo, yt[tp.a], yt[tp.b], an, bn) \
          __VA_ARGS__ \
          int64_t rsA = rt[tp.a], rsB = rt[tp.b]; \
          RT *pr = br + ro; \
          if (rsA == 1 || rsB != 1) { for (int64_t tb=0; tb < bn; ++tb) { RT *o = pr + tb*rsB; const RT *c = tr + tb*MAG_BIN_TILE; for (int64_t ta=0; ta < an; ++ta) o[ta*rsA] = c[ta]; } } \
          else { for (int64_t ta=0; ta < an; ++ta) { RT *o = pr + ta*rsA; for (int64_t tb=0; tb < bn; ++tb) o[tb] = tr[tb*MAG_BIN_TILE+ta]; } } \
        } \
        return MAG_OK; \
      } \
    }

#define mag_bin_tiled(T, RT, EXPR) \
    mag_bin_tiled_impl(T, RT, \
      for (int64_t tb=0; tb < bn; ++tb) { \
        const T *px = tx + tb*MAG_BIN_TILE; const T *py = ty + tb*MAG_BIN_TILE; RT *po = tr + tb*MAG_BIN_TILE; \
        for (int64_t ta=0; ta < an; ++ta) { T xa = px[ta]; T ya = py[ta]; po[ta] = EXPR; } \
      } \
    )
#define mag_bin_tiled_simd(T, LOAD, STORE, VF, F) \
    mag_bin_tiled_impl(T, T, \
      for (int64_t tb=0; tb < bn; ++tb) { \
        const T *px = tx + tb*MAG_BIN_TILE; const T *py = ty + tb*MAG_BIN_TILE; T *po = tr + tb*MAG_BIN_TILE; \
        int64_t ta = 0; \
        for (; ta+MAG_VF32_LANES <= an; ta += MAG_VF32_LANES) STORE(po+ta, VF(LOAD(px+ta), LOAD(py+ta))); \
        if (ta < an) STORE##_tail(po+ta, VF(LOAD##_tail(px+ta, an-ta), LOAD##_tail(py+ta, an-ta)), an-ta); \
      } \
    )

#define mag_gen_bin_scalar(T, TF, name, suffix) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *by = (const T *)mag_tensor_data_ptr(y); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r,x,y},3)) { \
      mag_ivdep_##suffix for (int64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##suffix(bx[i],by[i]); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      T cs = *by; \
      mag_ivdep_##suffix for (int64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##suffix(bx[i],cs); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      T cs = *bx; \
      mag_ivdep_##suffix for (int64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##suffix(cs,by[i]); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl(T, T, mag_fn_##name##_##suffix(xa,ya)) \
    mag_bin_tiled(T, T, mag_fn_##name##_##suffix(xa,ya)) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi],by[yi]); \
    } \
    return MAG_OK; \
  }

#define mag_gen_bin_simd(T, TF, suffix, LOAD, STORE, name) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *by = (const T *)mag_tensor_data_ptr(y); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r, x, y}, 3)) { \
      int64_t i=ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) { \
        mag_vf32_t vx = LOAD(bx+i); \
        mag_vf32_t vy = LOAD(by+i); \
        mag_vf32_t vr = mag_vec_##name##_f32(vx,vy); \
        STORE(br+i,vr); \
      } \
      if (i < rb) STORE##_tail(br+i, mag_vec_##name##_f32(LOAD##_tail(bx+i, rb-i), LOAD##_tail(by+i, rb-i)), rb-i); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      T cs = *by; \
      mag_vf32_t vc = mag_splat_##suffix(cs); \
      int64_t i=ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) STORE(br+i, mag_vec_##name##_f32(LOAD(bx+i), vc)); \
      if (i < rb) STORE##_tail(br+i, mag_vec_##name##_f32(LOAD##_tail(bx+i, rb-i), vc), rb-i); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      T cs = *bx; \
      mag_vf32_t vc = mag_splat_##suffix(cs); \
      int64_t i=ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) STORE(br+i, mag_vec_##name##_f32(vc, LOAD(by+i))); \
      if (i < rb) STORE##_tail(br+i, mag_vec_##name##_f32(vc, LOAD##_tail(by+i, rb-i)), rb-i); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl_simd(T, LOAD, STORE, mag_splat_##suffix, mag_vec_##name##_f32, mag_fn_##name##_##suffix) \
    mag_bin_tiled_simd(T, LOAD, STORE, mag_vec_##name##_f32, mag_fn_##name##_##suffix) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi],by[yi]); \
    } \
    return MAG_OK; \
  }

#define mag_gen_float_bin_scalar(name) \
  mag_gen_bin_scalar(float,float32,name,f32) \
  mag_gen_bin_scalar(mag_float16_t,float16,name,f16) \
  mag_gen_bin_scalar(mag_bfloat16_t,bfloat16,name,bf16) \
  mag_gen_bin_scalar(mag_float8_e4m3fn_t,float8_e4m3fn,name,f8_e4m3fn)

#define mag_gen_float_bin_simd(name) \
  mag_gen_bin_simd(float,float32,f32,mag_vf32_loadu_f32,mag_vf32_storeu_f32,name) \
  mag_gen_bin_simd(mag_float16_t,float16,f16,mag_vf32_loadu_f16,mag_vf32_storeu_f16,name) \
  mag_gen_bin_simd(mag_bfloat16_t,bfloat16,bf16,mag_vf32_loadu_bf16,mag_vf32_storeu_bf16,name) \
  mag_gen_bin_simd(mag_float8_e4m3fn_t,float8_e4m3fn,f8_e4m3fn,mag_vf32_loadu_float8_e4m3fn,mag_vf32_storeu_float8_e4m3fn,name)

mag_gen_float_bin_simd(add)
mag_gen_float_bin_simd(sub)
mag_gen_float_bin_simd(mul)
mag_gen_float_bin_simd(div)
#if MAG_VF32_FUSED_FMA
mag_gen_float_bin_simd(floordiv)
mag_gen_float_bin_simd(mod)
#else
mag_gen_float_bin_scalar(floordiv)
mag_gen_float_bin_scalar(mod)
#endif
mag_gen_float_bin_simd(pow)
mag_gen_float_bin_simd(min)
mag_gen_float_bin_simd(max)
mag_gen_float_bin_simd(swiglu)

#define mag_gen_int_bin_common(name) \
  mag_gen_bin_scalar(uint8_t,uint8,name,int) \
  mag_gen_bin_scalar(int8_t,int8,name,int) \
  mag_gen_bin_scalar(uint16_t,uint16,name,int) \
  mag_gen_bin_scalar(int16_t,int16,name,int) \
  mag_gen_bin_scalar(uint32_t,uint32,name,int) \
  mag_gen_bin_scalar(int32_t,int32,name,int) \
  mag_gen_bin_scalar(uint64_t,uint64,name,int) \
  mag_gen_bin_scalar(int64_t,int64,name,int)

mag_gen_int_bin_common(add)
mag_gen_int_bin_common(sub)
mag_gen_int_bin_common(mul)
mag_gen_int_bin_common(and)
mag_gen_int_bin_common(or)
mag_gen_int_bin_common(xor)
mag_gen_int_bin_common(min)
mag_gen_int_bin_common(max)

#define mag_gen_int_signed_unsigned(name) \
  mag_gen_bin_scalar(uint8_t,uint8,name,u) \
  mag_gen_bin_scalar(int8_t,int8,name,i) \
  mag_gen_bin_scalar(uint16_t,uint16,name,u) \
  mag_gen_bin_scalar(int16_t,int16,name,i) \
  mag_gen_bin_scalar(uint32_t,uint32,name,u) \
  mag_gen_bin_scalar(int32_t,int32,name,i) \
  mag_gen_bin_scalar(uint64_t,uint64,name,u) \
  mag_gen_bin_scalar(int64_t,int64,name,i)

mag_gen_int_signed_unsigned(div)
mag_gen_int_signed_unsigned(floordiv)
mag_gen_int_signed_unsigned(mod)
mag_gen_int_signed_unsigned(pow)

#define mag_gen_shift(T, TF, name, sign) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *by = (const T *)mag_tensor_data_ptr(y); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r,x,y},3)) { \
      for (int64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##sign(bx[i],by[i],T); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      T cs = *by; \
      for (int64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##sign(bx[i],cs,T); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      T cs = *bx; \
      for (int64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##sign(cs,by[i],T); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl(T, T, mag_fn_##name##_##sign(xa,ya,T)) \
    mag_bin_tiled(T, T, mag_fn_##name##_##sign(xa,ya,T)) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = mag_fn_##name##_##sign(bx[xi],by[yi],T); \
    } \
    return MAG_OK; \
  }

#define mag_gen_shift_all(name) \
  mag_gen_shift(uint8_t,uint8,name,u) \
  mag_gen_shift(int8_t,int8,name,i) \
  mag_gen_shift(uint16_t,uint16,name,u) \
  mag_gen_shift(int16_t,int16,name,i) \
  mag_gen_shift(uint32_t,uint32,name,u) \
  mag_gen_shift(int32_t,int32,name,i) \
  mag_gen_shift(uint64_t,uint64,name,u) \
  mag_gen_shift(int64_t,int64,name,i)

mag_gen_shift_all(shl)
mag_gen_shift_all(shr)

#define mag_gen_cmp(T, TF, name, OP, CVT) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    uint8_t *br = (uint8_t *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *by = (const T *)mag_tensor_data_ptr(y); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total+tc-1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r,x,y},3)) { \
      for (int64_t i=ra; i < rb; ++i) br[i] = CVT(bx[i]) OP CVT(by[i]); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      T cs = *by; \
      for (int64_t i=ra; i < rb; ++i) br[i] = CVT(bx[i]) OP CVT(cs); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      T cs = *bx; \
      for (int64_t i=ra; i < rb; ++i) br[i] = CVT(cs) OP CVT(by[i]); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl(T, uint8_t, CVT(xa) OP CVT(ya)) \
    mag_bin_tiled(T, uint8_t, CVT(xa) OP CVT(ya)) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = CVT(bx[xi]) OP CVT(by[yi]); \
    } \
    return MAG_OK; \
  }


#define mag_gen_cmp_all(name, OP) \
  mag_gen_cmp(float,float32,name,OP,mag_cvt_nop) \
  mag_gen_cmp(mag_float16_t,float16,name,OP,mag_float16_to_float32) \
  mag_gen_cmp(mag_bfloat16_t,bfloat16,name,OP,mag_bfloat16_to_float32) \
  mag_gen_cmp(mag_float8_e4m3fn_t,float8_e4m3fn,name,OP,mag_float8_e4m3fn_to_float32) \
  mag_gen_cmp(uint8_t,uint8,name,OP,mag_cvt_nop) \
  mag_gen_cmp(int8_t,int8,name,OP,mag_cvt_nop) \
  mag_gen_cmp(uint16_t,uint16,name,OP,mag_cvt_nop) \
  mag_gen_cmp(int16_t,int16,name,OP,mag_cvt_nop) \
  mag_gen_cmp(uint32_t,uint32,name,OP,mag_cvt_nop) \
  mag_gen_cmp(int32_t,int32,name,OP,mag_cvt_nop) \
  mag_gen_cmp(uint64_t,uint64,name,OP,mag_cvt_nop) \
  mag_gen_cmp(int64_t,int64,name,OP,mag_cvt_nop)

mag_gen_cmp_all(eq, ==)
mag_gen_cmp_all(ne, !=)
mag_gen_cmp_all(lt, <)
mag_gen_cmp_all(gt, >)
mag_gen_cmp_all(le, <=)
mag_gen_cmp_all(ge, >=)

#undef mag_gen_cmp_all
#undef mag_gen_cmp
#undef mag_bin_tiled
#undef mag_bin_tiled_simd
#undef mag_bin_tiled_impl
#undef mag_bin_tile_gather
#undef MAG_BIN_TILE
#undef mag_gen_shift_all
#undef mag_gen_shift
#undef mag_gen_int_signed_unsigned
#undef mag_gen_int_bin_common
#undef mag_gen_float_bin_simd
#undef mag_gen_float_bin_scalar
#undef mag_gen_bin_simd
#undef mag_gen_bin_scalar
#undef mag_vec_scalar_fallback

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
