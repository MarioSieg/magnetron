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

#include <core/mag_reduce_plan.h>

#define mag_red_prologue(T, OT) \
  (void)err; \
  mag_tensor_t *r = payload->cmd->out[0]; \
  const mag_tensor_t *x = payload->cmd->in[0]; \
  OT *br = (OT *)mag_tensor_data_ptr_mut(r); \
  const T *bx = (const T *)mag_tensor_data_ptr(x); \
  const mag_reduce_plan_t *plan = &payload->cmd->params->reduction.red_plan; \
  mag_i64_t numel = r->meta.numel; \
  mag_i64_t red_prod = plan->red_prod; \
  mag_i64_t tc = payload->thread_num; \
  mag_i64_t ti = payload->thread_idx;

/* split reduced dims into a contiguous inner run and the outer rest */
#define mag_red_split_inner() \
  mag_i64_t red_rank = plan->red_rank; \
  mag_i64_t od = red_rank > 0 && plan->red_strides[red_rank-1] == 1 ? red_rank-1 : red_rank; \
  mag_i64_t inner = od < red_rank ? plan->red_sizes[red_rank-1] : 1; \
  mag_i64_t outer = red_prod/inner;

static MAG_AINLINE mag_i64_t mag_red_offset_fast(const mag_reduce_plan_t *plan, mag_i64_t base, mag_i64_t ri) {
  return plan->red_rank == 1 ? base + ri*plan->red_strides[0] : mag_reduce_plan_red_offset(plan, base, ri, plan->red_rank);
}

/* round a per-thread chunk up to whole interference units */
static MAG_AINLINE mag_i64_t mag_red_chunk_align(mag_i64_t chunk, size_t esz) {
  mag_i64_t cl = mag_vmax((mag_i64_t)MAG_VF32_LANES, (mag_i64_t)(MAG_DESTRUCTIVE_INTERFERENCE_SIZE/esz));
  return (chunk + cl - 1)/cl*cl;
}

static bool mag_red_flat_dense(const mag_tensor_t *x, const mag_u8_t **base, mag_i64_t *n) {
  mag_i64_t rank = x->meta.coords.rank;
  const mag_i64_t *shp = x->meta.coords.shape;
  const mag_i64_t *str = x->meta.coords.strides;
  mag_i64_t es[MAG_MAX_DIMS], ex[MAG_MAX_DIMS];
  mag_i64_t k = 0, minoff = 0;
  for (mag_i64_t d=0; d < rank; ++d) {
    if (shp[d] <= 1) continue;
    mag_i64_t s = str[d];
    if (s < 0) { minoff += (shp[d]-1)*s; s = -s; }
    mag_i64_t j = k++;
    while (j > 0 && es[j-1] > s) { es[j] = es[j-1]; ex[j] = ex[j-1]; --j; }
    es[j] = s; ex[j] = shp[d];
  }
  mag_i64_t expect = 1;
  for (mag_i64_t i=0; i < k; ++i) {
    if (es[i] != expect) return false;
    expect *= ex[i];
  }
  *base = (const mag_u8_t *)mag_tensor_data_ptr(x) + minoff*(mag_i64_t)mag_type_trait(x->meta.dtype)->size;
  *n = x->meta.numel;
  return true;
}

#define mag_red_full_try(T, ACC_T, PARTIAL, COMBINE, FINAL) \
  if (r->meta.numel == 1 && x->meta.numel > 0) { \
    const mag_u8_t *fb_; \
    mag_i64_t fn_; \
    if ((size_t)payload->thread_num*sizeof(ACC_T) <= MAG_CPU_OP_SCRATCH_SIZE && mag_red_flat_dense(x, &fb_, &fn_)) { \
      mag_i64_t tc_ = payload->thread_num; \
      mag_i64_t ti_ = payload->thread_idx; \
      mag_i64_t ch_ = (((fn_ + tc_ - 1)/tc_) + 63)&~(mag_i64_t)63; \
      mag_i64_t a_ = mag_vmin(ti_*ch_, fn_); \
      mag_i64_t b_ = mag_vmin(a_ + ch_, fn_); \
      ACC_T part_ = PARTIAL((const T *)fb_ + a_, b_ - a_); \
      ACC_T acc_; \
      if (tc_ > 1) { \
        ACC_T *slots_ = (ACC_T *)payload->tile_sched->scratch; \
        slots_[ti_] = part_; \
        if (mag_atomic64_fetch_add(&payload->tile_sched->arrive, 1, MAG_MO_ACQ_REL) != tc_-1) return MAG_OK; \
        acc_ = slots_[0]; \
        for (mag_i64_t t_=1; t_ < tc_; ++t_) acc_ = COMBINE(acc_, slots_[t_]); \
      } else { \
        acc_ = part_; \
      } \
      { FINAL } \
      return MAG_OK; \
    } \
  }

#define MAG_RED_SUM_BLOCK 8192
#define mag_red_gen_part_vsum(TF) \
  static mag_f64_t MAG_HOTPROC mag_red_part_sum_##TF(const mag_T(TF) *p, mag_i64_t n) { \
    mag_f64_t tot = 0.0; \
    for (mag_i64_t b0=0; b0 < n; b0 += MAG_RED_SUM_BLOCK) { \
      mag_i64_t be = mag_vmin(n, b0 + MAG_RED_SUM_BLOCK); \
      mag_vf32_t a0 = mag_vf32_zero(), a1 = mag_vf32_zero(), a2 = mag_vf32_zero(), a3 = mag_vf32_zero(); \
      mag_i64_t i = b0; \
      mag_vf32_fold4(mag_vf32_add, mag_dt(vld, TF), p, i, be, a0, a1, a2, a3); \
      mag_f32_t s = mag_vf32_reduce_add(mag_vf32_tree4(mag_vf32_add, a0, a1, a2, a3)); \
      for (; i < be; ++i) s += mag_dt(to_f32, TF)(p[i]); \
      tot += (mag_f64_t)s; \
    } \
    return tot; \
  }

#define mag_red_gen_part_vext(TF, NAME, VLOAD, CVT, VOP, VRED, SOP, IDENT) \
  static mag_f32_t MAG_HOTPROC mag_red_part_##NAME##_##TF(const mag_T(TF) *p, mag_i64_t n) { \
    mag_vf32_t a0 = mag_vf32_splat(IDENT), a1 = a0, a2 = a0, a3 = a0; \
    mag_i64_t i = 0; \
    mag_vf32_fold4(VOP, VLOAD, p, i, n, a0, a1, a2, a3); \
    mag_f32_t s = VRED(mag_vf32_tree4(VOP, a0, a1, a2, a3)); \
    for (; i < n; ++i) s = SOP(s, CVT(p[i])); \
    return s; \
  }

#define MAG_REDUCE_ROW_BLOCK 256
#define mag_cpu_impl_reduce_axes(OT, TF, FUNC, ACC_T, INIT_EXPR, UPDATE_STMT, FINAL_STMT, FULL) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    mag_red_prologue(mag_T(TF), OT) \
    mag_red_split_inner() \
    mag_i64_t row_len = mag_reduce_plan_row_len(plan); \
    FULL \
    mag_i64_t chunk = (numel + tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, numel); \
    mag_i64_t oi = oa; \
    while (oi < ob) { \
      ACC_T acc = INIT_EXPR; \
      if (row_len >= 2 && inner == 1) { \
        mag_i64_t row_start = oi - oi%row_len; \
        mag_i64_t seg_end = mag_vmin(ob, row_start + row_len); \
        mag_i64_t base = mag_reduce_plan_to_offset(plan, row_start); \
        for (mag_i64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          mag_i64_t nb = mag_vmin((mag_i64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          ACC_T accs[MAG_REDUCE_ROW_BLOCK]; \
          for (mag_i64_t j=0; j < nb; ++j) { ACC_T init = INIT_EXPR; accs[j] = init; } \
          for (mag_i64_t ri=0; ri < red_prod; ++ri) { \
            mag_i64_t roff0 = mag_reduce_plan_red_offset(plan, base + j0, ri, red_rank); \
            mag_bnd_chk(bx + roff0 + nb - 1, x->storage->base, x->storage->size); \
            for (mag_i64_t j=0; j < nb; ++j) { \
              mag_i64_t roff = roff0 + j; \
              acc = accs[j]; \
              { UPDATE_STMT } \
              accs[j] = acc; \
            } \
          } \
          for (mag_i64_t j=0; j < nb; ++j) { \
            OT *o = br + row_start + j0 + j; \
            acc = accs[j]; \
            { FINAL_STMT } \
          } \
        } \
        oi = seg_end; \
        continue; \
      } \
      mag_i64_t base = mag_reduce_plan_to_offset(plan, oi); \
      for (mag_i64_t ro=0; ro < outer; ++ro) { \
        mag_i64_t roff0 = mag_reduce_plan_red_offset(plan, base, ro, od); \
        mag_bnd_chk(bx + roff0 + inner - 1, x->storage->base, x->storage->size); \
        for (mag_i64_t j=0; j < inner; ++j) { \
          mag_i64_t roff = roff0 + j; \
          mag_i64_t ri = ro*inner + j; \
          (void)ri; \
          { UPDATE_STMT } \
        } \
      } \
      OT *o = br+oi; \
      { FINAL_STMT } \
      ++oi; \
    } \
    return MAG_OK; \
  }

#define mag_final_mean(a) ((a)/(mag_f32_t)red_prod)
#define mag_cpu_impl_reduce_hfp(TF, FUNC, VINIT, VACC, VRED, SINIT, SCOMB, FINAL_ACC) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_red_prologue(mag_T(TF), mag_T(TF)) \
    mag_red_split_inner() \
    mag_i64_t row_len = mag_reduce_plan_row_len(plan); \
    mag_red_full_try(mag_T(TF), mag_f64_t, mag_red_part_##FUNC##_##TF, mag_red_comb_##FUNC, br[0] = mag_dt(from_f32, TF)((mag_f32_t)FINAL_ACC(acc_));) \
    mag_i64_t chunk = (numel+tc - 1)/tc; \
    if (row_len >= MAG_VF32_LANES && inner == 1) { \
      chunk = mag_red_chunk_align(chunk, sizeof(mag_T(TF))); \
    } \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa+chunk, numel); \
    mag_i64_t oi = oa; \
    while (oi < ob) { \
      if (row_len >= MAG_VF32_LANES && inner == 1) { \
        mag_i64_t row_start = oi - oi%row_len; \
        mag_i64_t seg_end = mag_vmin(ob, row_start + row_len); \
        mag_i64_t base = mag_reduce_plan_to_offset(plan, row_start); \
        for (mag_i64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          mag_i64_t nb = mag_vmin((mag_i64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          mag_f32_t accs[MAG_REDUCE_ROW_BLOCK]; \
          for (mag_i64_t j=0; j < nb; ++j) accs[j] = (SINIT); \
          for (mag_i64_t ri=0; ri < red_prod; ++ri) { \
            mag_i64_t roff = mag_red_offset_fast(plan, base+j0, ri); \
            const mag_T(TF) *p = bx+roff; \
            mag_bnd_chk(p+nb - 1, x->storage->base, x->storage->size); \
            mag_i64_t j = 0; \
            for (; j+MAG_VF32_LANES <= nb; j += MAG_VF32_LANES) mag_vf32_storeu(accs+j, VACC(mag_vf32_loadu(accs+j), mag_dt(vld, TF)(p+j))); \
            for (; j < nb; ++j) { mag_f32_t xv = mag_dt(to_f32, TF)(p[j]); accs[j] = SCOMB(accs[j], xv); } \
          } \
          for (mag_i64_t j=0; j < nb; ++j) br[row_start+j0+j] = mag_dt(from_f32, TF)(FINAL_ACC(accs[j])); \
        } \
        oi = seg_end; \
        continue; \
      } \
      mag_i64_t base = mag_reduce_plan_to_offset(plan, oi); \
      mag_f32_t acc = (SINIT); \
      mag_vf32_t vacc = (VINIT); \
      mag_vf32_t vacc1 = (VINIT); \
      mag_vf32_t vacc2 = (VINIT); \
      mag_vf32_t vacc3 = (VINIT); \
      for (mag_i64_t ro=0; ro < outer; ++ro) { \
        mag_i64_t roff = mag_reduce_plan_red_offset(plan, base, ro, od); \
        const mag_T(TF) *p = bx+roff; \
        mag_bnd_chk(p+inner - 1, x->storage->base, x->storage->size); \
        mag_i64_t i = 0; \
        mag_vf32_fold4(VACC, mag_dt(vld, TF), p, i, inner, vacc, vacc1, vacc2, vacc3); \
        for (; i < inner; ++i) { mag_f32_t xv = mag_dt(to_f32, TF)(p[i]); acc = SCOMB(acc, xv); } \
      } \
      acc = SCOMB(acc, VRED(mag_vf32_tree4(VACC, vacc, vacc1, vacc2, vacc3))); \
      br[oi] = mag_dt(from_f32, TF)(FINAL_ACC(acc)); \
      ++oi; \
    } \
    return MAG_OK; \
  }

mag_red_gen_part_vsum(float32)
mag_red_gen_part_vsum(float16)
mag_red_gen_part_vsum(bfloat16)
#define mag_red_part_mean_float32 mag_red_part_sum_float32
#define mag_red_part_mean_float16 mag_red_part_sum_float16
#define mag_red_part_mean_bfloat16 mag_red_part_sum_bfloat16
#define mag_red_comb_sum(a, b) ((a)+(b))
#define mag_red_comb_mean mag_red_comb_sum
static MAG_AINLINE mag_f64_t mag_red_comb_minima(mag_f64_t a, mag_f64_t b) { return a != a || b != b ? a+b : a < b ? a : b; }
static MAG_AINLINE mag_f64_t mag_red_comb_maxima(mag_f64_t a, mag_f64_t b) { return a != a || b != b ? a+b : a > b ? a : b; }
mag_cpu_impl_reduce_hfp(float32, sum, mag_vf32_zero(), mag_vf32_add, mag_vf32_reduce_add, 0.0f, mag_red_comb_sum, mag_cvt_nop)
mag_cpu_impl_reduce_hfp(float16, sum, mag_vf32_zero(), mag_vf32_add, mag_vf32_reduce_add, 0.0f, mag_red_comb_sum, mag_cvt_nop)
mag_cpu_impl_reduce_hfp(bfloat16, sum, mag_vf32_zero(), mag_vf32_add, mag_vf32_reduce_add, 0.0f, mag_red_comb_sum, mag_cvt_nop)
mag_cpu_impl_reduce_hfp(float32, mean, mag_vf32_zero(), mag_vf32_add, mag_vf32_reduce_add, 0.0f, mag_red_comb_sum, mag_final_mean)
mag_cpu_impl_reduce_hfp(float16, mean, mag_vf32_zero(), mag_vf32_add, mag_vf32_reduce_add, 0.0f, mag_red_comb_sum, mag_final_mean)
mag_cpu_impl_reduce_hfp(bfloat16, mean, mag_vf32_zero(), mag_vf32_add, mag_vf32_reduce_add, 0.0f, mag_red_comb_sum, mag_final_mean)
#define MAG_REDUCE_PROD_UNROLL 8

typedef struct mag_prod_acc_t {
  mag_f64_t m;
  mag_i64_t e;
} mag_prod_acc_t;

static MAG_AINLINE void mag_prod_acc_norm(mag_prod_acc_t *a) {
  mag_f64_t am = fabs(a->m);
  if (mag_unlikely((am > 0x1p500 || (am < 0x1p-500 && am != 0.0)) && isfinite(am))) {
    mag_i32_t k;
    a->m = frexp(a->m, &k);
    a->e += k;
  }
}
static MAG_AINLINE void mag_prod_acc_mul(mag_prod_acc_t *a, mag_f64_t x) {
  a->m *= x;
  mag_prod_acc_norm(a);
}
static MAG_AINLINE void mag_prod_acc_merge(mag_prod_acc_t *a, mag_prod_acc_t b) {
  a->m *= b.m;
  a->e += b.e;
  mag_prod_acc_norm(a);
}
static MAG_AINLINE mag_f32_t mag_prod_acc_final(mag_prod_acc_t a) {
  mag_i64_t e = a.e < -4096 ? -4096 : a.e > 4096 ? 4096 : a.e;
  return (mag_f32_t)ldexp(a.m, (mag_i32_t)e);
}

static MAG_AINLINE mag_vmask32_t mag_red_prod_oor(mag_vf32_t v) {
  mag_vi32_t e = mag_vi32_and(mag_vi32_srli(mag_vi32_reinterpret_from_vf32(v), 23), mag_vi32_splat(0xff));
  e = mag_vi32_sub(e, mag_vi32_splat(127-64));
  return mag_vmask32_or(mag_vi32_cmplt(e, mag_vi32_zero()), mag_vi32_cmpgt(e, mag_vi32_splat(128)));
}
static MAG_AINLINE void mag_red_prod_flush(mag_prod_acc_t *lanes, mag_vf32_t acc, const mag_f32_t *x) {
  mag_f32_t a[MAG_VF32_LANES];
  mag_vf32_storeu(a, acc);
  for (mag_i64_t l=0; l < MAG_VF32_LANES; ++l) {
    mag_prod_acc_mul(lanes+l, (mag_f64_t)a[l]);
    if (x) mag_prod_acc_mul(lanes+l, (mag_f64_t)x[l]);
  }
}

static MAG_NOINLINE MAG_COLDPROC void mag_red_prod_rescue(mag_prod_acc_t *lanes, bool *flushed, mag_vf32_t *acc, mag_vi32_t *ve, const mag_vf32_t *v, mag_i32_t nk) {
  mag_vf32_t one = mag_vf32_splat(1.f);
  for (mag_i32_t k=0; k < nk; ++k) {
    mag_vf32_t np = mag_vf32_mul(acc[k], v[k]);
    if (nk == 1 && !mag_vmask32_any(mag_red_prod_oor(np))) { acc[k] = np; continue; }
    mag_vi32_t vek = ve[k];
    mag_vmask32_t sp;
    mag_vf32_t m = mag_vf32_renorm(np, &vek, &sp);
    if (mag_likely(!mag_vmask32_any(sp))) { acc[k] = m; ve[k] = vek; continue; }
    if (!*flushed) { for (mag_i64_t l=0; l < 4*MAG_VF32_LANES; ++l) lanes[l] = (mag_prod_acc_t){1.0, 0}; *flushed = true; }
    mag_f32_t xv[MAG_VF32_LANES];
    mag_vf32_storeu(xv, v[k]);
    mag_red_prod_flush(lanes+k*MAG_VF32_LANES, acc[k], xv);
    acc[k] = one;
  }
}

static MAG_AINLINE mag_prod_acc_t mag_red_prod_combine(mag_vf32_t a0, mag_vf32_t a1, mag_vf32_t a2, mag_vf32_t a3, mag_vi32_t e0, mag_vi32_t e1, mag_vi32_t e2, mag_vi32_t e3) {
  mag_prod_acc_t res = {1.0, 0};
  mag_vi32_t r0 = e0, r1 = e1, r2 = e2, r3 = e3;
  mag_vmask32_t s0, s1, s2, s3;
  mag_vf32_t m0 = mag_vf32_renorm(a0, &r0, &s0), m1 = mag_vf32_renorm(a1, &r1, &s1);
  mag_vf32_t m2 = mag_vf32_renorm(a2, &r2, &s2), m3 = mag_vf32_renorm(a3, &r3, &s3);
  if (mag_likely(!mag_vmask32_any(mag_vmask32_or(mag_vmask32_or(s0, s1), mag_vmask32_or(s2, s3))))) {
    mag_f32_t fm[MAG_VF32_LANES];
    mag_i32_t fe[MAG_VF32_LANES];
    mag_vf32_storeu(fm, mag_vf32_mul(mag_vf32_mul(m0, m1), mag_vf32_mul(m2, m3)));
    mag_vi32_storeu(fe, mag_vi32_add(mag_vi32_add(r0, r1), mag_vi32_add(r2, r3)));
    mag_f64_t p0 = 1.0, p1 = 1.0;
    mag_i64_t es = 0;
    for (mag_i64_t l=0; l < MAG_VF32_LANES; l += 2) {
      p0 *= (mag_f64_t)fm[l];
      p1 *= (mag_f64_t)fm[l+1];
      es += (mag_i64_t)fe[l] + fe[l+1];
    }
    res.m = p0*p1;
    res.e = es;
    mag_prod_acc_norm(&res);
    return res;
  }
  mag_f32_t fa[4*MAG_VF32_LANES];
  mag_i32_t fe[4*MAG_VF32_LANES];
  mag_vf32_storeu(fa, a0); mag_vf32_storeu(fa+MAG_VF32_LANES, a1); mag_vf32_storeu(fa+2*MAG_VF32_LANES, a2); mag_vf32_storeu(fa+3*MAG_VF32_LANES, a3);
  mag_vi32_storeu(fe, e0); mag_vi32_storeu(fe+MAG_VF32_LANES, e1); mag_vi32_storeu(fe+2*MAG_VF32_LANES, e2); mag_vi32_storeu(fe+3*MAG_VF32_LANES, e3);
  for (mag_i64_t l=0; l < MAG_VF32_LANES; ++l) {
    mag_prod_acc_mul(&res, (mag_f64_t)fa[l]*(mag_f64_t)fa[MAG_VF32_LANES+l]*(mag_f64_t)fa[2*MAG_VF32_LANES+l]*(mag_f64_t)fa[3*MAG_VF32_LANES+l]);
    res.e += (mag_i64_t)fe[l] + fe[MAG_VF32_LANES+l] + fe[2*MAG_VF32_LANES+l] + fe[3*MAG_VF32_LANES+l];
  }
  return res;
}

#define mag_red_gen_part_prod(TF) \
  static mag_prod_acc_t MAG_HOTPROC mag_red_part_prod_##TF(const mag_T(TF) *p, mag_i64_t n) { \
    mag_prod_acc_t lanes[4*MAG_VF32_LANES]; \
    bool flushed = false; \
    mag_vf32_t one = mag_vf32_splat(1.f); \
    mag_vf32_t lim_hi = mag_vf32_splat(0x1p64f), lim_lo = mag_vf32_splat(0x1p-64f); \
    mag_vf32_t a0 = one, a1 = one, a2 = one, a3 = one; \
    mag_vi32_t e0 = mag_vi32_zero(), e1 = e0, e2 = e0, e3 = e0; \
    mag_i64_t i = 0; \
    for (; i+4*MAG_VF32_LANES <= n; i += 4*MAG_VF32_LANES) { \
      mag_vf32_t v0 = mag_dt(vld, TF)(p+i), v1 = mag_dt(vld, TF)(p+i+MAG_VF32_LANES), v2 = mag_dt(vld, TF)(p+i+2*MAG_VF32_LANES), v3 = mag_dt(vld, TF)(p+i+3*MAG_VF32_LANES); \
      mag_vf32_t n0 = mag_vf32_mul(a0, v0), n1 = mag_vf32_mul(a1, v1), n2 = mag_vf32_mul(a2, v2), n3 = mag_vf32_mul(a3, v3); \
      mag_vf32_t b0 = mag_vf32_abs(n0), b1 = mag_vf32_abs(n1), b2 = mag_vf32_abs(n2), b3 = mag_vf32_abs(n3); \
      mag_vf32_t hi = mag_vf32_max(mag_vf32_max(b0, b1), mag_vf32_max(b2, b3)); \
      mag_vf32_t lo = mag_vf32_min(mag_vf32_min(b0, b1), mag_vf32_min(b2, b3)); \
      if (mag_likely(!mag_vmask32_any(mag_vmask32_or(mag_vf32_cmpgt(hi, lim_hi), mag_vf32_cmplt(lo, lim_lo))))) { \
        a0 = n0; a1 = n1; a2 = n2; a3 = n3; \
        continue; \
      } \
      mag_vf32_t ac[4] = {a0, a1, a2, a3}, vv[4] = {v0, v1, v2, v3}; \
      mag_vi32_t ve[4] = {e0, e1, e2, e3}; \
      mag_red_prod_rescue(lanes, &flushed, ac, ve, vv, 4); \
      a0 = ac[0]; a1 = ac[1]; a2 = ac[2]; a3 = ac[3]; \
      e0 = ve[0]; e1 = ve[1]; e2 = ve[2]; e3 = ve[3]; \
    } \
    for (; i+MAG_VF32_LANES <= n; i += MAG_VF32_LANES) { \
      mag_vf32_t v = mag_dt(vld, TF)(p+i); \
      mag_vf32_t np = mag_vf32_mul(a0, v); \
      if (mag_likely(!mag_vmask32_any(mag_red_prod_oor(np)))) { a0 = np; continue; } \
      mag_red_prod_rescue(lanes, &flushed, &a0, &e0, &v, 1); \
    } \
    mag_prod_acc_t res = mag_red_prod_combine(a0, a1, a2, a3, e0, e1, e2, e3); \
    for (; i < n; ++i) mag_prod_acc_mul(&res, (mag_f64_t)mag_dt(to_f32, TF)(p[i])); \
    if (flushed) for (mag_i64_t l=0; l < 4*MAG_VF32_LANES; ++l) mag_prod_acc_merge(&res, lanes[l]); \
    return res; \
  }
static MAG_AINLINE mag_prod_acc_t mag_red_comb_prod(mag_prod_acc_t a, mag_prod_acc_t b) { mag_prod_acc_merge(&a, b); return a; }
MAG_DTYPES_FLOAT(mag_red_gen_part_prod)

#define mag_cpu_impl_reduce_prod_hfp(TF) \
  static mag_status_t MAG_HOTPROC mag_prod_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_red_prologue(mag_T(TF), mag_T(TF)) \
    mag_red_full_try(mag_T(TF), mag_prod_acc_t, mag_red_part_prod_##TF, mag_red_comb_prod, br[0] = mag_dt(from_f32, TF)(mag_prod_acc_final(acc_));) \
    bool mag_contig = plan->red_rank == 1 && plan->red_strides[0] == 1; \
    mag_i64_t row_len = mag_reduce_plan_row_len(plan); \
    mag_i64_t chunk = (numel + tc - 1)/tc; \
    if (row_len > 0 && !mag_contig) { /* whole interference units per thread */ \
      chunk = mag_red_chunk_align(chunk, sizeof(mag_T(TF))); \
    } \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, numel); \
    for (mag_i64_t oi=oa; oi < ob; ++oi) { \
      mag_i64_t base = mag_reduce_plan_to_offset(plan, oi); \
      mag_prod_acc_t acc = {1.0, 0}; \
      if (mag_contig && red_prod >= 4*MAG_VF32_LANES) { \
        acc = mag_red_part_prod_##TF(bx + base, red_prod); \
      } else if (mag_contig) { \
        const mag_T(TF) *p = bx + base; \
        mag_prod_acc_t lanes[MAG_REDUCE_PROD_UNROLL]; \
        for (mag_i32_t u=0; u < MAG_REDUCE_PROD_UNROLL; ++u) lanes[u] = (mag_prod_acc_t){1.0, 0}; \
        mag_i64_t i = 0; \
        for (; i + MAG_REDUCE_PROD_UNROLL <= red_prod; i += MAG_REDUCE_PROD_UNROLL) { \
          mag_bnd_chk(p + i + MAG_REDUCE_PROD_UNROLL - 1, x->storage->base, x->storage->size); \
          for (mag_i32_t u=0; u < MAG_REDUCE_PROD_UNROLL; ++u) mag_prod_acc_mul(&lanes[u], (mag_f64_t)mag_dt(to_f32, TF)(p[i + u])); \
        } \
        for (; i < red_prod; ++i) { \
          mag_bnd_chk(p + i, x->storage->base, x->storage->size); \
          mag_prod_acc_mul(&acc, (mag_f64_t)mag_dt(to_f32, TF)(p[i])); \
        } \
        for (mag_i32_t u=0; u < MAG_REDUCE_PROD_UNROLL; ++u) mag_prod_acc_merge(&acc, lanes[u]); \
      } else if (row_len >= 2) { \
        mag_i64_t row_start = oi - oi%row_len; \
        mag_i64_t seg_end = mag_vmin(ob, row_start + row_len); \
        base = mag_reduce_plan_to_offset(plan, row_start); \
        for (mag_i64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          mag_i64_t nb = mag_vmin((mag_i64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          mag_prod_acc_t accs[MAG_REDUCE_ROW_BLOCK]; \
          for (mag_i64_t j=0; j < nb; ++j) accs[j] = (mag_prod_acc_t){1.0, 0}; \
          mag_f32_t pv[MAG_REDUCE_ROW_BLOCK]; \
          mag_i32_t pe[MAG_REDUCE_ROW_BLOCK]; \
          mag_i64_t nbv = nb - nb%MAG_VF32_LANES; \
          for (mag_i64_t j=0; j < nbv; ++j) { pv[j] = 1.f; pe[j] = 0; } \
          for (mag_i64_t ri=0; ri < red_prod; ++ri) { \
            mag_i64_t roff0 = mag_red_offset_fast(plan, base + j0, ri); \
            mag_bnd_chk(bx + roff0 + nb - 1, x->storage->base, x->storage->size); \
            const mag_T(TF) *p = bx + roff0; \
            for (mag_i64_t j=0; j < nbv; j += MAG_VF32_LANES) { \
              mag_vf32_t a = mag_vf32_loadu(pv+j); \
              mag_vf32_t v = mag_dt(vld, TF)(p+j); \
              mag_vf32_t np = mag_vf32_mul(a, v); \
              if (mag_unlikely(mag_vmask32_any(mag_red_prod_oor(np)))) { \
                mag_vi32_t ve = mag_vi32_loadu(pe+j); \
                mag_vmask32_t sp; \
                mag_vf32_t m = mag_vf32_renorm(np, &ve, &sp); \
                if (mag_likely(!mag_vmask32_any(sp))) { np = m; mag_vi32_storeu(pe+j, ve); } \
                else { \
                  mag_f32_t xv[MAG_VF32_LANES]; \
                  mag_vf32_storeu(xv, v); \
                  mag_red_prod_flush(accs+j, a, xv); \
                  np = mag_vf32_splat(1.f); \
                } \
              } \
              mag_vf32_storeu(pv+j, np); \
            } \
            for (mag_i64_t j=nbv; j < nb; ++j) mag_prod_acc_mul(&accs[j], (mag_f64_t)mag_dt(to_f32, TF)(p[j])); \
          } \
          for (mag_i64_t j=0; j < nbv; j += MAG_VF32_LANES) mag_red_prod_flush(accs+j, mag_vf32_loadu(pv+j), NULL); \
          for (mag_i64_t j=0; j < nbv; ++j) accs[j].e += pe[j]; \
          for (mag_i64_t j=0; j < nb; ++j) br[row_start + j0 + j] = mag_dt(from_f32, TF)(mag_prod_acc_final(accs[j])); \
        } \
        oi = seg_end - 1; \
        continue; \
      } else { \
        for (mag_i64_t ri=0; ri < red_prod; ++ri) { \
          mag_i64_t roff = mag_reduce_plan_red_offset(plan, base, ri, plan->red_rank); \
          mag_bnd_chk(bx + roff, x->storage->base, x->storage->size); \
          mag_prod_acc_mul(&acc, (mag_f64_t)mag_dt(to_f32, TF)(bx[roff])); \
        } \
      } \
      br[oi] = mag_dt(from_f32, TF)(mag_prod_acc_final(acc)); \
    } \
    return MAG_OK; \
  }

#define mag_red_gen_part_minmax(TF) \
  mag_red_gen_part_vext(TF, minima_f, mag_dt(vld, TF), mag_dt(to_f32, TF), mag_vf32_min_nan, mag_vf32_reduce_min_nan, mag_fminf_nan, INFINITY) \
  mag_red_gen_part_vext(TF, maxima_f, mag_dt(vld, TF), mag_dt(to_f32, TF), mag_vf32_max_nan, mag_vf32_reduce_max_nan, mag_fmaxf_nan, -INFINITY) \
  static MAG_AINLINE mag_f64_t mag_red_part_minima_##TF(const mag_T(TF) *p, mag_i64_t n) { return (mag_f64_t)mag_red_part_minima_f_##TF(p, n); } \
  static MAG_AINLINE mag_f64_t mag_red_part_maxima_##TF(const mag_T(TF) *p, mag_i64_t n) { return (mag_f64_t)mag_red_part_maxima_f_##TF(p, n); }
MAG_DTYPES_FLOAT(mag_red_gen_part_minmax)
#undef mag_red_gen_part_minmax
MAG_DTYPES_FLOAT(mag_cpu_impl_reduce_prod_hfp)
MAG_DTYPES_FLOAT(mag_cpu_impl_reduce_hfp, minima, mag_vf32_splat(INFINITY), mag_vf32_min_nan, mag_vf32_reduce_min_nan, INFINITY, mag_fminf_nan, mag_cvt_nop)
MAG_DTYPES_FLOAT(mag_cpu_impl_reduce_hfp, maxima, mag_vf32_splat(-INFINITY), mag_vf32_max_nan, mag_vf32_reduce_max_nan, -INFINITY, mag_fmaxf_nan, mag_cvt_nop)
#undef mag_final_mean

#define mag_red_gen_part_int(TF) \
  static mag_dt(wide, TF) MAG_HOTPROC mag_red_part_sum_##TF(const mag_T(TF) *p, mag_i64_t n) { mag_u64_t s = 0; for (mag_i64_t i=0; i < n; ++i) s += (mag_u64_t)(mag_dt(wide, TF))p[i]; return (mag_dt(wide, TF))s; } \
  static mag_dt(wide, TF) MAG_HOTPROC mag_red_part_prod_##TF(const mag_T(TF) *p, mag_i64_t n) { \
    mag_u64_t a0 = 1, a1 = 1, a2 = 1, a3 = 1; mag_i64_t i = 0; \
    for (; i+4 <= n; i += 4) { a0 *= (mag_u64_t)(mag_dt(wide, TF))p[i]; a1 *= (mag_u64_t)(mag_dt(wide, TF))p[i+1]; a2 *= (mag_u64_t)(mag_dt(wide, TF))p[i+2]; a3 *= (mag_u64_t)(mag_dt(wide, TF))p[i+3]; } \
    for (; i < n; ++i) a0 *= (mag_u64_t)(mag_dt(wide, TF))p[i]; \
    return (mag_dt(wide, TF))(a0*a1*a2*a3); \
  } \
  static mag_T(TF) MAG_HOTPROC mag_red_part_minima_##TF(const mag_T(TF) *p, mag_i64_t n) { mag_T(TF) m = mag_dt(max, TF); for (mag_i64_t i=0; i < n; ++i) m = p[i] < m ? p[i] : m; return m; } \
  static mag_T(TF) MAG_HOTPROC mag_red_part_maxima_##TF(const mag_T(TF) *p, mag_i64_t n) { mag_T(TF) m = mag_dt(min, TF); for (mag_i64_t i=0; i < n; ++i) m = p[i] > m ? p[i] : m; return m; }
MAG_DTYPES_INT(mag_red_gen_part_int)
#undef mag_red_gen_part_int
#define mag_red_icomb_sum(a, b) ((a) + (b))
#define mag_red_icomb_prod(a, b) ((a) * (b))
#define mag_red_icomb_minima(a, b) ((a) < (b) ? (a) : (b))
#define mag_red_icomb_maxima(a, b) ((a) > (b) ? (a) : (b))
#define mag_red_ifull(ACC, FUNC, TF) mag_red_full_try(mag_T(TF), ACC, mag_red_part_##FUNC##_##TF, mag_red_icomb_##FUNC, br[0] = acc_;)

#define mag_red_int_sum_(TF, W) mag_cpu_impl_reduce_axes(W, TF, sum, W, 0, acc += (W)bx[roff];, *o = acc; , mag_red_ifull(W, sum, TF))
#define mag_red_int_prod_(TF, W) mag_cpu_impl_reduce_axes(W, TF, prod, W, 1, acc = (W)((mag_u64_t)acc*(mag_u64_t)(W)bx[roff]);, *o = acc; , mag_red_ifull(W, prod, TF))
#define mag_red_int_minima_(TF) mag_cpu_impl_reduce_axes(mag_T(TF), TF, minima, mag_T(TF), mag_dt(max, TF), acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(mag_T(TF), minima, TF))
#define mag_red_int_maxima_(TF) mag_cpu_impl_reduce_axes(mag_T(TF), TF, maxima, mag_T(TF), mag_dt(min, TF), acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(mag_T(TF), maxima, TF))
#define mag_red_int_wide_(TF, GEN) GEN(TF, mag_dt(wide, TF))
MAG_DTYPES_INT(mag_red_int_wide_, mag_red_int_sum_)
MAG_DTYPES_INT(mag_red_int_wide_, mag_red_int_prod_)
MAG_DTYPES_INT(mag_red_int_minima_)
MAG_DTYPES_INT(mag_red_int_maxima_)

#undef mag_red_int_sum_
#undef mag_red_int_prod_
#undef mag_red_int_minima_
#undef mag_red_int_maxima_
#undef mag_red_int_wide_

typedef struct mag_argmax_acc_f32_t {
  mag_f32_t val;
  mag_i64_t idx;
  bool set;
} mag_argmax_acc_f32_t;

typedef struct mag_argmax_acc_i64_t {
  mag_i64_t val;
  mag_i64_t idx;
  bool set;
} mag_argmax_acc_i64_t;

static mag_i64_t mag_red_flat_to_logical(const mag_tensor_t *x, mag_i64_t p) {
  mag_i64_t rank = x->meta.coords.rank;
  const mag_i64_t *shp = x->meta.coords.shape;
  const mag_i64_t *str = x->meta.coords.strides;
  mag_i64_t li = 0, cs = 1;
  for (mag_i64_t d=rank-1; d >= 0; --d) {
    mag_i64_t c = 0;
    if (shp[d] > 1) {
      mag_i64_t s = str[d] < 0 ? -str[d] : str[d];
      c = (p/s) % shp[d];
      if (str[d] < 0) c = shp[d]-1-c;
    }
    li += c*cs;
    cs *= shp[d];
  }
  return li;
}

#define mag_red_argext_full_try(T, CVT, PARTIAL, COMB) \
  if (numel == 1 && x->meta.numel > 0 && (size_t)tc*sizeof(mag_f64_t) <= MAG_CPU_OP_SCRATCH_SIZE/2) { \
    const mag_u8_t *fb_; mag_i64_t fn_; \
    if (mag_red_flat_dense(x, &fb_, &fn_)) { \
      const T *fp_ = (const T *)fb_; \
      mag_i64_t ch_ = (((fn_ + tc - 1)/tc) + 63)&~(mag_i64_t)63; \
      mag_i64_t a_ = mag_vmin(ti*ch_, fn_), b_ = mag_vmin(a_ + ch_, fn_); \
      mag_f64_t *vslots_ = (mag_f64_t *)payload->tile_sched->scratch; \
      mag_i64_t *islots_ = (mag_i64_t *)((mag_u8_t *)payload->tile_sched->scratch + MAG_CPU_OP_SCRATCH_SIZE/2); \
      vslots_[ti] = b_ > a_ ? PARTIAL(fp_ + a_, b_ - a_) : NAN; \
      mag_tile_sched_barrier_n(payload->tile_sched, tc, 1); \
      mag_f64_t best_ = NAN; bool have_ = false; \
      for (mag_i64_t t_=0; t_ < tc; ++t_) { \
        mag_i64_t ta_ = mag_vmin(t_*ch_, fn_), tb_ = mag_vmin(ta_ + ch_, fn_); \
        if (tb_ <= ta_) continue; \
        best_ = have_ ? COMB(best_, vslots_[t_]) : vslots_[t_]; have_ = true; \
      } \
      bool bnan_ = best_ != best_; \
      mag_i64_t li_ = MAG_I64_MAX; \
      for (mag_i64_t p_=a_; p_ < b_; ++p_) { \
        mag_f32_t xv_ = CVT(fp_[p_]); \
        if (bnan_ ? xv_ != xv_ : (mag_f64_t)xv_ == best_) { mag_i64_t l_ = mag_red_flat_to_logical(x, p_); if (l_ < li_) li_ = l_; } \
      } \
      islots_[ti] = li_; \
      mag_tile_sched_barrier_n(payload->tile_sched, tc, 2); \
      if (ti == 0) { mag_i64_t m_ = MAG_I64_MAX; for (mag_i64_t t_=0; t_ < tc; ++t_) m_ = islots_[t_] < m_ ? islots_[t_] : m_; br[0] = m_; } \
      return MAG_OK; \
    } \
  }

#define mag_cpu_impl_argext_hfp(TF, FUNC, VCMP, SCMP) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_red_prologue(mag_T(TF), mag_i64_t) \
    mag_i64_t chunk = (numel+tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa+chunk, numel); \
    mag_red_argext_full_try(mag_T(TF), mag_dt(to_f32, TF), mag_red_argext_part_##FUNC##_##TF, mag_red_argext_comb_##FUNC) \
    bool mag_contig = plan->red_rank == 1 && plan->red_strides[0] == 1; \
    mag_i64_t row_len = mag_reduce_plan_row_len(plan); \
    if (row_len > 0 && !mag_contig) { /* whole interference units per thread */ \
      chunk = mag_red_chunk_align(chunk, sizeof(mag_T(TF))); oa = ti*chunk; ob = mag_vmin(oa + chunk, numel); \
    } \
    for (mag_i64_t oi=oa; oi < ob; ++oi) { \
      mag_i64_t base = mag_reduce_plan_to_offset(plan, oi); \
      mag_f32_t best = 0.f; \
      mag_i64_t best_idx = 0; \
      bool set = false; \
      mag_i64_t ri = 0; \
      if (mag_contig && red_prod >= MAG_VF32_LANES && red_prod < (1ll<<24)) { \
        const mag_T(TF) *p = bx+base; \
        mag_f32_t lane_ids[MAG_VF32_LANES]; \
        for (mag_i64_t l=0; l < MAG_VF32_LANES; ++l) lane_ids[l] = (mag_f32_t)l; \
        mag_vf32_t vlane = mag_vf32_loadu(lane_ids); \
        mag_vf32_t vbest = mag_dt(vld, TF)(p); \
        mag_vf32_t vidx = vlane; \
        for (ri=MAG_VF32_LANES; ri+MAG_VF32_LANES <= red_prod; ri += MAG_VF32_LANES) { \
          mag_bnd_chk(p+ri+MAG_VF32_LANES - 1, x->storage->base, x->storage->size); \
          mag_vf32_t v = mag_dt(vld, TF)(p+ri); \
          mag_vmask32_t m = VCMP(v, vbest); \
          vbest = mag_vf32_blend(m, v, vbest); \
          vidx = mag_vf32_blend(m, mag_vf32_add(vlane, mag_vf32_splat((mag_f32_t)ri)), vidx); \
        } \
        mag_f32_t bests[MAG_VF32_LANES]; \
        mag_f32_t idxs[MAG_VF32_LANES]; \
        mag_vf32_storeu(bests, vbest); \
        mag_vf32_storeu(idxs, vidx); \
        for (mag_i64_t l=0; l < MAG_VF32_LANES; ++l) { \
          mag_i64_t li = (mag_i64_t)idxs[l]; \
          if (!set || SCMP(bests[l], best) || ((bests[l] == best || (bests[l] != bests[l] && best != best)) && li < best_idx)) { best = bests[l]; best_idx = li; set = true; } \
        } \
        for (; ri < red_prod; ++ri) { \
          mag_f32_t xv = mag_dt(to_f32, TF)(p[ri]); \
          if (SCMP(xv, best)) { best = xv; best_idx = ri; } \
        } \
      } else if (row_len >= 2) { \
        mag_i64_t row_start = oi - oi%row_len; \
        mag_i64_t seg_end = mag_vmin(ob, row_start + row_len); \
        base = mag_reduce_plan_to_offset(plan, row_start); \
        for (mag_i64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          mag_i64_t nb = mag_vmin((mag_i64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          mag_i64_t nbv = red_prod < (1ll<<24) ? nb - nb%MAG_VF32_LANES : 0; \
          mag_f32_t bests[MAG_REDUCE_ROW_BLOCK]; \
          mag_f32_t vids[MAG_REDUCE_ROW_BLOCK]; \
          mag_i64_t idxs[MAG_REDUCE_ROW_BLOCK]; \
          for (ri=0; ri < red_prod; ++ri) { \
            mag_i64_t roff0 = mag_red_offset_fast(plan, base + j0, ri); \
            const mag_T(TF) *p = bx + roff0; \
            mag_bnd_chk(p + nb - 1, x->storage->base, x->storage->size); \
            if (ri == 0) { \
              for (mag_i64_t j=0; j < nbv; j += MAG_VF32_LANES) { mag_vf32_storeu(bests+j, mag_dt(vld, TF)(p+j)); mag_vf32_storeu(vids+j, mag_vf32_zero()); } \
            } else { \
              mag_vf32_t vri = mag_vf32_splat((mag_f32_t)ri); \
              for (mag_i64_t j=0; j < nbv; j += MAG_VF32_LANES) { \
                mag_vf32_t v = mag_dt(vld, TF)(p+j); \
                mag_vf32_t vb = mag_vf32_loadu(bests+j); \
                mag_vmask32_t m = VCMP(v, vb); \
                mag_vf32_storeu(bests+j, mag_vf32_blend(m, v, vb)); \
                mag_vf32_storeu(vids+j, mag_vf32_blend(m, vri, mag_vf32_loadu(vids+j))); \
              } \
            } \
            for (mag_i64_t j=nbv; j < nb; ++j) { \
              mag_f32_t xv = mag_dt(to_f32, TF)(p[j]); \
              if (ri == 0 || SCMP(xv, bests[j])) { bests[j] = xv; idxs[j] = ri; } \
            } \
          } \
          for (mag_i64_t j=0; j < nbv; ++j) idxs[j] = (mag_i64_t)vids[j]; \
          for (mag_i64_t j=0; j < nb; ++j) br[row_start + j0 + j] = idxs[j]; \
        } \
        oi = seg_end - 1; \
        continue; \
      } else { \
        for (ri=0; ri < red_prod; ++ri) { \
          mag_i64_t roff = mag_contig ? base + ri : mag_reduce_plan_red_offset(plan, base, ri, plan->red_rank); \
          mag_bnd_chk(bx+roff, x->storage->base, x->storage->size); \
          mag_f32_t xv = mag_dt(to_f32, TF)(bx[roff]); \
          if (!set || SCMP(xv, best)) { best = xv; best_idx = ri; set = true; } \
        } \
      } \
      br[oi] = best_idx; \
    } \
    return MAG_OK; \
  }

#define mag_scmp_gt(a, b) ((a) > (b) || ((a) != (a) && (b) == (b)))
#define mag_scmp_lt(a, b) ((a) < (b) || ((a) != (a) && (b) == (b)))
#define mag_red_argext_part_argmax_float32 mag_red_part_maxima_float32
#define mag_red_argext_part_argmin_float32 mag_red_part_minima_float32
#define mag_red_argext_part_argmax_float16 mag_red_part_maxima_float16
#define mag_red_argext_part_argmin_float16 mag_red_part_minima_float16
#define mag_red_argext_part_argmax_bfloat16 mag_red_part_maxima_bfloat16
#define mag_red_argext_part_argmin_bfloat16 mag_red_part_minima_bfloat16
#define mag_red_argext_part_argmax_float8_e4m3fn mag_red_part_maxima_float8_e4m3fn
#define mag_red_argext_part_argmin_float8_e4m3fn mag_red_part_minima_float8_e4m3fn
#define mag_red_argext_comb_argmax mag_red_comb_maxima
#define mag_red_argext_comb_argmin mag_red_comb_minima
MAG_DTYPES_FLOAT(mag_cpu_impl_argext_hfp, argmax, mag_vf32_cmpgt_nan, mag_scmp_gt)
MAG_DTYPES_FLOAT(mag_cpu_impl_argext_hfp, argmin, mag_vf32_cmplt_nan, mag_scmp_lt)

#define mag_argkey_int(T, x) ((T)-1 > 0 && sizeof(T) == 8 ? (mag_i64_t)((mag_u64_t)(x)^0x8000000000000000ull) : (mag_i64_t)(x))

#define mag_cpu_impl_argminmax_int(TF) \
  mag_cpu_impl_reduce_axes( mag_i64_t, TF, argmax, mag_argmax_acc_i64_t, \
    {0}, \
    { \
      mag_i64_t xv = mag_argkey_int(mag_T(TF), bx[roff]); \
      if (!acc.set || xv > acc.val) { \
        acc.val = xv; \
        acc.idx = ri; \
        acc.set = true; \
      } \
    }, \
    { *o = acc.idx; }, \
  ); \
  mag_cpu_impl_reduce_axes( mag_i64_t, TF, argmin, mag_argmax_acc_i64_t, \
    {0}, \
    { \
      mag_i64_t xv = mag_argkey_int(mag_T(TF), bx[roff]); \
      if (!acc.set || xv < acc.val) { \
        acc.val = xv; \
        acc.idx = ri; \
        acc.set = true; \
      } \
    }, \
    { *o = acc.idx; }, \
  )

MAG_DTYPES_INT(mag_cpu_impl_argminmax_int)

#undef mag_cpu_impl_argminmax_int
#undef mag_argkey_int

mag_cpu_impl_reduce_axes(mag_float8_e4m3fn_t, float8_e4m3fn, sum, mag_f32_t, 0.0f, acc += mag_float8_e4m3fn_to_float32(bx[roff]);, *o = mag_float32_to_float8_e4m3fn(acc); , )
mag_cpu_impl_reduce_axes(mag_float8_e4m3fn_t, float8_e4m3fn, mean, mag_f32_t, 0.0f, acc += mag_float8_e4m3fn_to_float32(bx[roff]);, acc /= (mag_f32_t)red_prod; *o = mag_float32_to_float8_e4m3fn(acc); , )
#undef mag_cpu_impl_reduce_axes

#define mag_cpu_impl_reduce_axes_logical(TF, FUNC, IDENTITY, UPDATE_STMT, BREAK_COND) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_red_prologue(mag_T(TF), mag_u8_t) \
    mag_i64_t chunk = (numel+tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa+chunk, numel); \
    for (mag_i64_t oi=oa; oi < ob; ++oi) { \
      mag_u8_t acc = (IDENTITY); \
      if (red_prod == 0) { \
        br[oi] = acc; \
        continue; \
      } \
      mag_i64_t base = mag_reduce_plan_to_offset(plan, oi); \
      for (mag_i64_t ri=0; ri < red_prod; ++ri) { \
        mag_i64_t roff = mag_reduce_plan_red_offset(plan, base, ri, plan->red_rank); \
        mag_bnd_chk(bx+roff, x->storage->base, x->storage->size); \
        { UPDATE_STMT } \
        if (BREAK_COND) break; \
      } \
      br[oi] = acc; \
    } \
    return MAG_OK; \
  }

#define mag_impl_logical_reduce_pair(TF, unpack) \
  mag_cpu_impl_reduce_axes_logical( TF, any, \
    0, \
    { if (unpack(bx[roff]) != 0) acc = 1; }, \
    acc == 1 \
  ); \
  mag_cpu_impl_reduce_axes_logical( TF, all, \
    1, \
    { if (unpack(bx[roff]) == 0) acc = 0; }, \
    acc == 0 \
  )

#define mag_unpack_h16(x) ((x).bits&0x7fff)
#define mag_unpack_f8(x) ((x).bits&0x7f)

mag_impl_logical_reduce_pair(float32, mag_cvt_nop);
mag_impl_logical_reduce_pair(float16, mag_unpack_h16);
mag_impl_logical_reduce_pair(bfloat16, mag_unpack_h16);
mag_impl_logical_reduce_pair(float8_e4m3fn, mag_unpack_f8);
MAG_DTYPES_INT(mag_impl_logical_reduce_pair, mag_cvt_nop)

#undef mag_unpack_h16
#undef mag_unpack_f8

#undef mag_impl_logical_reduce_pair
#undef mag_red_prologue
#undef mag_red_split_inner
