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
#define mag_fn_floordiv_u(x,y) (sizeof(x)<=4 ? (mag_i64_t)mag_div_u32((x),(y)) : (mag_i64_t)mag_fn_div_u((x),(y)))
#define mag_fn_mod_i(x,y) (sizeof(x)<=4 ? mag_rem_s32((x),(y)) : mag_rem_s64((x),(y)))
#define mag_fn_mod_u(x,y) (sizeof(x)<=4 ? (mag_u64_t)mag_rem_u32((x),(y)) : (mag_u64_t)((y) ? (x)%(y) : (x)))
#define mag_fn_pow_i(x,y) mag_powi((x),(y))
#define mag_fn_pow_u(x,y) mag_powu((x),(y))
#define mag_fn_shl_i(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (T)((mag_u64_t)(x)<<(y)))
#define mag_fn_shl_u(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (T)((mag_u64_t)(x)<<(y)))
#define mag_fn_shr_i(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (x)>>(y))
#define mag_fn_shr_u(x,y,T) (mag_unlikely((y)<0 || (y)>=(sizeof(T)<<3)) ? 0 : (x)>>(y))
#define mag_fn_min_int(x,y) ((x)<(y)?(x):(y))
#define mag_fn_max_int(x,y) ((x)>(y)?(x):(y))

#define mag_bin_stride_iter(T, RT, ...) \
    { \
      mag_strided_plan_t plan; \
      if (mag_strided_plan_init(&plan, r, (const mag_tensor_t *const[2]){x, y}, 2)) { \
        T sbx_[MAG_STRIDED_BUF], sby_[MAG_STRIDED_BUF]; \
        mag_i64_t s0_ = plan.step[0], s1_ = plan.step[1]; \
        for (mag_i64_t i=ra; i < rb; ) { \
          mag_i64_t o = i/plan.inner; \
          mag_i64_t j = i - o*plan.inner; \
          mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
          mag_i64_t rbo, ib_[3]; \
          mag_strided_plan_step(&plan, o, &rbo, ib_); \
          const T *sx_ = bx + ib_[0] + j*s0_; \
          const T *sy_ = by + ib_[1] + j*s1_; \
          RT *pr0_ = br + rbo + j; \
          for (mag_i64_t c=0; c < run; c += MAG_STRIDED_BUF) { \
            mag_i64_t n = mag_vmin((mag_i64_t)MAG_STRIDED_BUF, run-c); \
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
      for (mag_i64_t i=ra; i < rb; ) { \
        mag_i64_t o = i/plan.inner; \
        mag_i64_t j = i - o*plan.inner; \
        mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
        mag_i64_t rbo, xb, yb; \
        mag_binary_vectorization_plan_step(&plan, o, &rbo, &xb, &yb); \
        const T *px = bx + xb + ((plan.flags&MAG_VAX_CX) ? 0 : j); \
        const T *py = by + yb + ((plan.flags&MAG_VAX_CY) ? 0 : j); \
        RT *pr = br + rbo + j; \
        if ((plan.flags&MAG_VAX_CX) && (plan.flags&MAG_VAX_CY)) { T xa = *px; T ya = *py; RT v = EXPR; for (mag_i64_t t=0; t < run; ++t) pr[t] = v; } \
        else if (plan.flags&MAG_VAX_CX) { T xa = *px; for (mag_i64_t t=0; t < run; ++t) { T ya = py[t]; pr[t] = EXPR; } } \
        else if (plan.flags&MAG_VAX_CY) { T ya = *py; for (mag_i64_t t=0; t < run; ++t) { T xa = px[t]; pr[t] = EXPR; } } \
        else { for (mag_i64_t t=0; t < run; ++t) { T xa = px[t]; T ya = py[t]; pr[t] = EXPR; } } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_bin_stride_iter(T, RT, for (mag_i64_t t=0; t < n; ++t) { T xa = px[t]; T ya = py[t]; pr[t] = EXPR; })

#define mag_splat_f32(x) mag_vf32_splat(x)
#define mag_splat_f16(x) mag_vf32_splat(mag_float16_to_float32(x))
#define mag_splat_bf16(x) mag_vf32_splat(mag_bfloat16_to_float32(x))
#define mag_splat_f8_e4m3fn(x) mag_vf32_splat(mag_float8_e4m3fn_to_float32(x))

#define mag_bin_exec_impl_simd(T, LOAD, STORE, SPLAT, VF, F) \
    mag_binary_vectorization_plan_t plan; \
    if (mag_binary_vectorization_plan_init(&plan, r, x, y)) { \
      for (mag_i64_t i=ra; i < rb; ) { \
        mag_i64_t o = i/plan.inner; \
        mag_i64_t j = i - o*plan.inner; \
        mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
        mag_i64_t rbo, xb, yb; \
        mag_binary_vectorization_plan_step(&plan, o, &rbo, &xb, &yb); \
        const T *px = bx + xb + ((plan.flags&MAG_VAX_CX) ? 0 : j); \
        const T *py = by + yb + ((plan.flags&MAG_VAX_CY) ? 0 : j); \
        T *pr = br + rbo + j; \
        mag_i64_t t = 0; \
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
      mag_i64_t t = 0; \
      for (; t+MAG_VF32_LANES <= n; t += MAG_VF32_LANES) STORE(pr+t, VF(LOAD(px+t), LOAD(py+t))); \
      if (t < n) STORE##_tail(pr+t, VF(LOAD##_tail(px+t, n-t), LOAD##_tail(py+t, n-t)), n-t); \
    )


#define MAG_BIN_TILE 32
#define mag_bin_tile_gather(T, dst, base, sA, sB, an, bn) \
    if ((sA) == 1 || (sB) != 1) { for (mag_i64_t tb=0; tb < (bn); ++tb) { const T *c = (base) + tb*(sB); for (mag_i64_t ta=0; ta < (an); ++ta) (dst)[tb*MAG_BIN_TILE+ta] = c[ta*(sA)]; } } \
    else { for (mag_i64_t ta=0; ta < (an); ++ta) { const T *c = (base) + ta*(sA); for (mag_i64_t tb=0; tb < (bn); ++tb) (dst)[tb*MAG_BIN_TILE+ta] = c[tb]; } }

#define mag_bin_tiled_impl(T, RT, ...) \
    if (r->meta.coords.rank >= 2 && x->meta.coords.rank <= r->meta.coords.rank && y->meta.coords.rank <= r->meta.coords.rank) { \
      mag_i64_t rank = r->meta.coords.rank; \
      mag_i64_t dx = rank - x->meta.coords.rank, dy = rank - y->meta.coords.rank; \
      const mag_i64_t *rs = r->meta.coords.shape; \
      mag_i64_t rt[MAG_MAX_DIMS], xt[MAG_MAX_DIMS], yt[MAG_MAX_DIMS]; \
      bool ok = true; \
      for (mag_i64_t d=0; d < rank; ++d) { \
        mag_i64_t xsd = d < dx ? 1 : x->meta.coords.shape[d-dx]; \
        mag_i64_t ysd = d < dy ? 1 : y->meta.coords.shape[d-dy]; \
        rt[d] = rs[d] == 1 ? 0 : r->meta.coords.strides[d]; \
        xt[d] = d < dx || xsd == 1 ? 0 : x->meta.coords.strides[d-dx]; \
        yt[d] = d < dy || ysd == 1 ? 0 : y->meta.coords.strides[d-dy]; \
        if ((xsd != 1 && xsd != rs[d]) || (ysd != 1 && ysd != rs[d])) ok = false; \
      } \
      mag_tile_plan_t tp; \
      if (ok && mag_tile_plan_init(&tp, r, rt, xt, yt, MAG_BIN_TILE)) { \
        T tx[MAG_BIN_TILE*MAG_BIN_TILE], ty[MAG_BIN_TILE*MAG_BIN_TILE]; \
        RT tr[MAG_BIN_TILE*MAG_BIN_TILE]; \
        mag_i64_t org[MAG_MAX_DIMS]; \
        for (mag_i64_t tile_i=0; tile_i < tp.ntiles; ++tile_i) { \
          mag_tile_plan_origin(&tp, tile_i, org); \
          mag_i64_t first = 0, ro = 0, xo = 0, yo = 0; \
          for (mag_i64_t k=0; k < rank; ++k) { first += org[k]*tp.cstr[k]; ro += org[k]*rt[k]; xo += org[k]*xt[k]; yo += org[k]*yt[k]; } \
          if (first >= rb) break; \
          if (first < ra) continue; \
          mag_i64_t an = mag_vmin(MAG_BIN_TILE, rs[tp.a]-org[tp.a]), bn = mag_vmin(MAG_BIN_TILE, rs[tp.b]-org[tp.b]); \
          mag_bin_tile_gather(T, tx, bx + xo, xt[tp.a], xt[tp.b], an, bn) \
          mag_bin_tile_gather(T, ty, by + yo, yt[tp.a], yt[tp.b], an, bn) \
          __VA_ARGS__ \
          mag_i64_t rsA = rt[tp.a], rsB = rt[tp.b]; \
          RT *pr = br + ro; \
          if (rsA == 1 || rsB != 1) { for (mag_i64_t tb=0; tb < bn; ++tb) { RT *o = pr + tb*rsB; const RT *c = tr + tb*MAG_BIN_TILE; for (mag_i64_t ta=0; ta < an; ++ta) o[ta*rsA] = c[ta]; } } \
          else { for (mag_i64_t ta=0; ta < an; ++ta) { RT *o = pr + ta*rsA; for (mag_i64_t tb=0; tb < bn; ++tb) o[tb] = tr[tb*MAG_BIN_TILE+ta]; } } \
        } \
        return MAG_OK; \
      } \
    }

#define mag_bin_tiled(T, RT, EXPR) \
    mag_bin_tiled_impl(T, RT, \
      for (mag_i64_t tb=0; tb < bn; ++tb) { \
        const T *px = tx + tb*MAG_BIN_TILE; const T *py = ty + tb*MAG_BIN_TILE; RT *po = tr + tb*MAG_BIN_TILE; \
        for (mag_i64_t ta=0; ta < an; ++ta) { T xa = px[ta]; T ya = py[ta]; po[ta] = EXPR; } \
      } \
    )
#define mag_bin_tiled_simd(T, LOAD, STORE, VF, F) \
    mag_bin_tiled_impl(T, T, \
      for (mag_i64_t tb=0; tb < bn; ++tb) { \
        const T *px = tx + tb*MAG_BIN_TILE; const T *py = ty + tb*MAG_BIN_TILE; T *po = tr + tb*MAG_BIN_TILE; \
        mag_i64_t ta = 0; \
        for (; ta+MAG_VF32_LANES <= an; ta += MAG_VF32_LANES) STORE(po+ta, VF(LOAD(px+ta), LOAD(py+ta))); \
        if (ta < an) STORE##_tail(po+ta, VF(LOAD##_tail(px+ta, an-ta), LOAD##_tail(py+ta, an-ta)), an-ta); \
      } \
    )

#define mag_gen_bin_scalar(TF, name, suffix) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *by = (const mag_T(TF) *)mag_tensor_data_ptr(y); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r,x,y},3)) { \
      mag_ivdep_##suffix for (mag_i64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##suffix(bx[i],by[i]); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      mag_T(TF) cs = *by; \
      mag_ivdep_##suffix for (mag_i64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##suffix(bx[i],cs); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      mag_T(TF) cs = *bx; \
      mag_ivdep_##suffix for (mag_i64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##suffix(cs,by[i]); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl(mag_T(TF), mag_T(TF), mag_fn_##name##_##suffix(xa,ya)) \
    mag_bin_tiled(mag_T(TF), mag_T(TF), mag_fn_##name##_##suffix(xa,ya)) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi],by[yi]); \
    } \
    return MAG_OK; \
  }

#define mag_gen_bin_simd(TF, suffix, LOAD, STORE, name, VF) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *by = (const mag_T(TF) *)mag_tensor_data_ptr(y); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r, x, y}, 3)) { \
      mag_i64_t i=ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) { \
        mag_vf32_t vx = LOAD(bx+i); \
        mag_vf32_t vy = LOAD(by+i); \
        mag_vf32_t vr = VF(vx,vy); \
        STORE(br+i,vr); \
      } \
      if (i < rb) STORE##_tail(br+i, VF(LOAD##_tail(bx+i, rb-i), LOAD##_tail(by+i, rb-i)), rb-i); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      mag_T(TF) cs = *by; \
      mag_vf32_t vc = mag_splat_##suffix(cs); \
      mag_i64_t i=ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) STORE(br+i, VF(LOAD(bx+i), vc)); \
      if (i < rb) STORE##_tail(br+i, VF(LOAD##_tail(bx+i, rb-i), vc), rb-i); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      mag_T(TF) cs = *bx; \
      mag_vf32_t vc = mag_splat_##suffix(cs); \
      mag_i64_t i=ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) STORE(br+i, VF(vc, LOAD(by+i))); \
      if (i < rb) STORE##_tail(br+i, VF(vc, LOAD##_tail(by+i, rb-i)), rb-i); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl_simd(mag_T(TF), LOAD, STORE, mag_splat_##suffix, VF, mag_fn_##name##_##suffix) \
    mag_bin_tiled_simd(mag_T(TF), LOAD, STORE, VF, mag_fn_##name##_##suffix) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = mag_fn_##name##_##suffix(bx[xi],by[yi]); \
    } \
    return MAG_OK; \
  }

#define mag_gen_bin_scalar_dt_(TF, name) mag_dt_call(mag_gen_bin_scalar, TF, name, mag_dt(sfx, TF))
#define mag_gen_float_bin_scalar(name) MAG_DTYPES_FLOAT(mag_gen_bin_scalar_dt_, name)

#define mag_gen_bin_simd_dt_(TF, name, VF) mag_dt_call(mag_gen_bin_simd, TF, mag_dt(sfx, TF), mag_dt(vld, TF), mag_dt(vst, TF), name, VF)
#define mag_gen_float_bin_simd(name, VF) MAG_DTYPES_FLOAT(mag_gen_bin_simd_dt_, name, VF)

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
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *by = (const mag_T(TF) *)mag_tensor_data_ptr(y); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r,x,y},3)) { \
      for (mag_i64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##sign(bx[i],by[i],mag_T(TF)); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      mag_T(TF) cs = *by; \
      for (mag_i64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##sign(bx[i],cs,mag_T(TF)); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      mag_T(TF) cs = *bx; \
      for (mag_i64_t i=ra; i < rb; ++i) br[i] = mag_fn_##name##_##sign(cs,by[i],mag_T(TF)); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl(mag_T(TF), mag_T(TF), mag_fn_##name##_##sign(xa,ya,mag_T(TF))) \
    mag_bin_tiled(mag_T(TF), mag_T(TF), mag_fn_##name##_##sign(xa,ya,mag_T(TF))) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = mag_fn_##name##_##sign(bx[xi],by[yi],mag_T(TF)); \
    } \
    return MAG_OK; \
  }

#define mag_gen_shift_sign_(TF, name) mag_dt_call(mag_gen_shift, TF, name, mag_dt(sign, TF))
#define mag_gen_shift_all(name) MAG_DTYPES_INT(mag_gen_shift_sign_, name)

mag_gen_shift_all(shl)
mag_gen_shift_all(shr)

#define mag_gen_cmp(TF, name, OP, CVT) \
  static mag_status_t MAG_HOTPROC mag_##name##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *y = payload->cmd->in[1]; \
    mag_u8_t *br = (mag_u8_t *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *by = (const mag_T(TF) *)mag_tensor_data_ptr(y); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total+tc-1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra+chunk,total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r,x,y},3)) { \
      for (mag_i64_t i=ra; i < rb; ++i) br[i] = CVT(bx[i]) OP CVT(by[i]); \
      return MAG_OK; \
    } \
    if (y->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,x},2)) { \
      mag_T(TF) cs = *by; \
      for (mag_i64_t i=ra; i < rb; ++i) br[i] = CVT(bx[i]) OP CVT(cs); \
      return MAG_OK; \
    } \
    if (x->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r,y},2)) { \
      mag_T(TF) cs = *bx; \
      for (mag_i64_t i=ra; i < rb; ++i) br[i] = CVT(cs) OP CVT(by[i]); \
      return MAG_OK; \
    } \
    mag_bin_exec_impl(mag_T(TF), mag_u8_t, CVT(xa) OP CVT(ya)) \
    mag_bin_tiled(mag_T(TF), mag_u8_t, CVT(xa) OP CVT(ya)) \
    mag_coords_iter_t cr,cx,cy; \
    mag_coords_iter_init(&cr,&r->meta.coords); \
    mag_coords_iter_init(&cx,&x->meta.coords); \
    mag_coords_iter_init(&cy,&y->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri,xi,yi; \
      mag_coords_iter_offset3(&cr,&cx,&cy,i,&ri,&xi,&yi); \
      br[ri] = CVT(bx[xi]) OP CVT(by[yi]); \
    } \
    return MAG_OK; \
  }


#define mag_gen_cmp_f_(TF, name, OP) mag_gen_cmp(TF, name, OP, mag_dt(to_f32, TF))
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
#undef mag_bin_tiled
#undef mag_bin_tiled_simd
#undef mag_bin_tiled_impl
#undef mag_bin_tile_gather
#undef MAG_BIN_TILE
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
#undef mag_gen_bin_simd_dt_
#undef mag_gen_float_bin_scalar
#undef mag_gen_bin_scalar_dt_
#undef mag_gen_bin_simd
#undef mag_gen_bin_scalar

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
