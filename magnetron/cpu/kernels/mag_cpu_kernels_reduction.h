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

static bool mag_red_flat_dense(const mag_tensor_t *x, const uint8_t **base, int64_t *n) {
  int64_t rank = x->meta.coords.rank;
  const int64_t *shp = x->meta.coords.shape;
  const int64_t *str = x->meta.coords.strides;
  int64_t es[MAG_MAX_DIMS], ex[MAG_MAX_DIMS];
  int64_t k = 0, minoff = 0;
  for (int64_t d=0; d < rank; ++d) {
    if (shp[d] <= 1) continue;
    int64_t s = str[d];
    if (s < 0) { minoff += (shp[d]-1)*s; s = -s; }
    int64_t j = k++;
    while (j > 0 && es[j-1] > s) { es[j] = es[j-1]; ex[j] = ex[j-1]; --j; }
    es[j] = s; ex[j] = shp[d];
  }
  int64_t expect = 1;
  for (int64_t i=0; i < k; ++i) {
    if (es[i] != expect) return false;
    expect *= ex[i];
  }
  *base = (const uint8_t *)mag_tensor_data_ptr(x) + minoff*(int64_t)mag_type_trait(x->meta.dtype)->size;
  *n = x->meta.numel;
  return true;
}

#define mag_red_full_try(T, ACC_T, PARTIAL, COMBINE, FINAL) \
  if (r->meta.numel == 1 && x->meta.numel > 0) { \
    const uint8_t *fb_; \
    int64_t fn_; \
    if ((size_t)payload->thread_num*sizeof(ACC_T) <= MAG_CPU_OP_SCRATCH_SIZE && mag_red_flat_dense(x, &fb_, &fn_)) { \
      int64_t tc_ = payload->thread_num; \
      int64_t ti_ = payload->thread_idx; \
      int64_t ch_ = (((fn_ + tc_ - 1)/tc_) + 63)&~(int64_t)63; \
      int64_t a_ = mag_vmin(ti_*ch_, fn_); \
      int64_t b_ = mag_vmin(a_ + ch_, fn_); \
      ACC_T part_ = PARTIAL((const T *)fb_ + a_, b_ - a_); \
      ACC_T acc_; \
      if (tc_ > 1) { \
        ACC_T *slots_ = (ACC_T *)payload->tile_sched->scratch; \
        slots_[ti_] = part_; \
        if (mag_atomic64_fetch_add(&payload->tile_sched->arrive, 1, MAG_MO_ACQ_REL) != tc_-1) return MAG_OK; \
        acc_ = slots_[0]; \
        for (int64_t t_=1; t_ < tc_; ++t_) acc_ = COMBINE(acc_, slots_[t_]); \
      } else { \
        acc_ = part_; \
      } \
      { FINAL } \
      return MAG_OK; \
    } \
  }

#define MAG_RED_SUM_BLOCK 8192
#define mag_red_gen_part_vsum(T, TF, VLOAD, CVT) \
  static double MAG_HOTPROC mag_red_part_sum_##TF(const T *p, int64_t n) { \
    double tot = 0.0; \
    for (int64_t b0=0; b0 < n; b0 += MAG_RED_SUM_BLOCK) { \
      int64_t be = mag_vmin(n, b0 + MAG_RED_SUM_BLOCK); \
      mag_vf32_t a0 = mag_vf32_zero(), a1 = mag_vf32_zero(), a2 = mag_vf32_zero(), a3 = mag_vf32_zero(); \
      int64_t i = b0; \
      for (; i+4*MAG_VF32_LANES <= be; i += 4*MAG_VF32_LANES) { \
        a0 = mag_vf32_add(a0, VLOAD(p+i)); \
        a1 = mag_vf32_add(a1, VLOAD(p+i+MAG_VF32_LANES)); \
        a2 = mag_vf32_add(a2, VLOAD(p+i+2*MAG_VF32_LANES)); \
        a3 = mag_vf32_add(a3, VLOAD(p+i+3*MAG_VF32_LANES)); \
      } \
      for (; i+MAG_VF32_LANES <= be; i += MAG_VF32_LANES) a0 = mag_vf32_add(a0, VLOAD(p+i)); \
      float s = mag_vf32_reduce_add(mag_vf32_add(mag_vf32_add(a0, a1), mag_vf32_add(a2, a3))); \
      for (; i < be; ++i) s += CVT(p[i]); \
      tot += (double)s; \
    } \
    return tot; \
  }

#define mag_red_gen_part_vext(T, TF, NAME, VLOAD, CVT, VOP, VRED, SOP, IDENT) \
  static float MAG_HOTPROC mag_red_part_##NAME##_##TF(const T *p, int64_t n) { \
    mag_vf32_t a0 = mag_vf32_splat(IDENT), a1 = a0, a2 = a0, a3 = a0; \
    int64_t i = 0; \
    for (; i+4*MAG_VF32_LANES <= n; i += 4*MAG_VF32_LANES) { \
      a0 = VOP(a0, VLOAD(p+i)); \
      a1 = VOP(a1, VLOAD(p+i+MAG_VF32_LANES)); \
      a2 = VOP(a2, VLOAD(p+i+2*MAG_VF32_LANES)); \
      a3 = VOP(a3, VLOAD(p+i+3*MAG_VF32_LANES)); \
    } \
    for (; i+MAG_VF32_LANES <= n; i += MAG_VF32_LANES) a0 = VOP(a0, VLOAD(p+i)); \
    float s = VRED(VOP(VOP(a0, a1), VOP(a2, a3))); \
    for (; i < n; ++i) s = SOP(s, CVT(p[i])); \
    return s; \
  }

#define mag_red_add_d(a, b) ((a)+(b))

#define MAG_REDUCE_ROW_BLOCK 256
#define mag_cpu_impl_reduce_axes(T, OT, TF, FUNC, ACC_T, INIT_EXPR, UPDATE_STMT, FINAL_STMT, FULL) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    OT *br = (OT *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const mag_reduce_plan_t *plan = &payload->cmd->params->reduction.red_plan; \
    int64_t numel = r->meta.numel; \
    int64_t red_prod = plan->red_prod; \
    int64_t red_rank = plan->red_rank; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t od = red_rank > 0 && plan->red_strides[red_rank-1] == 1 ? red_rank-1 : red_rank; \
    int64_t inner = od < red_rank ? plan->red_sizes[red_rank-1] : 1; \
    int64_t outer = red_prod/inner; \
    int64_t row_len = plan->nk > 0 && plan->in_strides[plan->keep_axes[plan->nk-1]] == 1 ? plan->in_shape[plan->keep_axes[plan->nk-1]] : 0; \
    FULL \
    int64_t chunk = (numel + tc - 1)/tc; \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa + chunk, numel); \
    int64_t oi = oa; \
    while (oi < ob) { \
      ACC_T acc = INIT_EXPR; \
      if (row_len >= 2 && inner == 1) { \
        int64_t row_start = oi - oi%row_len; \
        int64_t seg_end = mag_vmin(ob, row_start + row_len); \
        int64_t base = mag_reduce_plan_to_offset(plan, row_start); \
        for (int64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          int64_t nb = mag_vmin((int64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          ACC_T accs[MAG_REDUCE_ROW_BLOCK]; \
          for (int64_t j=0; j < nb; ++j) { ACC_T init = INIT_EXPR; accs[j] = init; } \
          for (int64_t ri=0; ri < red_prod; ++ri) { \
            int64_t tmp = ri; \
            int64_t roff0 = base + j0; \
            for (int64_t k=red_rank - 1; k >= 0; --k) { \
              int64_t sz = plan->red_sizes[k]; \
              int64_t idx = tmp % sz; \
              tmp /= sz; \
              roff0 += idx*plan->red_strides[k]; \
            } \
            mag_bnd_chk(bx + roff0 + nb - 1, x->storage->base, x->storage->size); \
            for (int64_t j=0; j < nb; ++j) { \
              int64_t roff = roff0 + j; \
              acc = accs[j]; \
              { UPDATE_STMT } \
              accs[j] = acc; \
            } \
          } \
          for (int64_t j=0; j < nb; ++j) { \
            OT *o = br + row_start + j0 + j; \
            acc = accs[j]; \
            { FINAL_STMT } \
          } \
        } \
        oi = seg_end; \
        continue; \
      } \
      int64_t base = mag_reduce_plan_to_offset(plan, oi); \
      for (int64_t ro=0; ro < outer; ++ro) { \
        int64_t tmp = ro; \
        int64_t roff0 = base; \
        for (int64_t k=od - 1; k >= 0; --k) { \
          int64_t sz = plan->red_sizes[k]; \
          int64_t idx = tmp % sz; \
          tmp /= sz; \
          roff0 += idx*plan->red_strides[k]; \
        } \
        mag_bnd_chk(bx + roff0 + inner - 1, x->storage->base, x->storage->size); \
        for (int64_t j=0; j < inner; ++j) { \
          int64_t roff = roff0 + j; \
          int64_t ri = ro*inner + j; \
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

#define mag_add_f32(a, b) ((a)+(b))
#define mag_final_id(a) (a)
#define mag_final_mean(a) ((a)/(float)red_prod)
#define mag_cpu_impl_reduce_hfp(T, TF, FUNC, CVT, RCVT, VLOAD, VINIT, VACC, VRED, SINIT, SCOMB, FINAL_ACC) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const mag_reduce_plan_t *plan = &payload->cmd->params->reduction.red_plan; \
    int64_t numel = r->meta.numel; \
    int64_t red_prod = plan->red_prod; \
    int64_t red_rank = plan->red_rank; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t od = red_rank > 0 && plan->red_strides[red_rank-1] == 1 ? red_rank-1 : red_rank; \
    int64_t inner = od < red_rank ? plan->red_sizes[red_rank-1] : 1; \
    int64_t outer = red_prod/inner; \
    int64_t row_len = plan->nk > 0 && plan->in_strides[plan->keep_axes[plan->nk-1]] == 1 ? plan->in_shape[plan->keep_axes[plan->nk-1]] : 0; \
    mag_red_full_try(T, double, mag_red_part_##FUNC##_##TF, mag_red_comb_##FUNC, br[0] = RCVT((float)FINAL_ACC(acc_));) \
    int64_t chunk = (numel+tc - 1)/tc; \
    if (row_len >= MAG_VF32_LANES && inner == 1) { \
      int64_t cl = mag_vmax((int64_t)MAG_VF32_LANES, (int64_t)(MAG_DESTRUCTIVE_INTERFERENCE_SIZE/sizeof(T))); \
      chunk = (chunk + cl - 1)/cl*cl; \
    } \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa+chunk, numel); \
    int64_t oi = oa; \
    while (oi < ob) { \
      if (row_len >= MAG_VF32_LANES && inner == 1) { \
        int64_t row_start = oi - oi%row_len; \
        int64_t seg_end = mag_vmin(ob, row_start + row_len); \
        int64_t base = mag_reduce_plan_to_offset(plan, row_start); \
        for (int64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          int64_t nb = mag_vmin((int64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          float accs[MAG_REDUCE_ROW_BLOCK]; \
          for (int64_t j=0; j < nb; ++j) accs[j] = (SINIT); \
          for (int64_t ri=0; ri < red_prod; ++ri) { \
            int64_t roff = base+j0; \
            if (red_rank == 1) roff += ri*plan->red_strides[0]; \
            else { \
              int64_t tmp = ri; \
              for (int64_t k=red_rank - 1; k >= 0; --k) { \
                int64_t sz = plan->red_sizes[k]; \
                int64_t idx = tmp % sz; \
                tmp /= sz; \
                roff += idx*plan->red_strides[k]; \
              } \
            } \
            const T *p = bx+roff; \
            mag_bnd_chk(p+nb - 1, x->storage->base, x->storage->size); \
            int64_t j = 0; \
            for (; j+MAG_VF32_LANES <= nb; j += MAG_VF32_LANES) mag_vf32_storeu(accs+j, VACC(mag_vf32_loadu(accs+j), VLOAD(p+j))); \
            for (; j < nb; ++j) { float xv = CVT(p[j]); accs[j] = SCOMB(accs[j], xv); } \
          } \
          for (int64_t j=0; j < nb; ++j) br[row_start+j0+j] = RCVT(FINAL_ACC(accs[j])); \
        } \
        oi = seg_end; \
        continue; \
      } \
      int64_t base = mag_reduce_plan_to_offset(plan, oi); \
      float acc = (SINIT); \
      mag_vf32_t vacc = (VINIT); \
      mag_vf32_t vacc1 = (VINIT); \
      mag_vf32_t vacc2 = (VINIT); \
      mag_vf32_t vacc3 = (VINIT); \
      for (int64_t ro=0; ro < outer; ++ro) { \
        int64_t tmp = ro; \
        int64_t roff = base; \
        for (int64_t k=od - 1; k >= 0; --k) { \
          int64_t sz = plan->red_sizes[k]; \
          int64_t idx = tmp % sz; \
          tmp /= sz; \
          roff += idx*plan->red_strides[k]; \
        } \
        const T *p = bx+roff; \
        mag_bnd_chk(p+inner - 1, x->storage->base, x->storage->size); \
        int64_t i = 0; \
        for (; i+4*MAG_VF32_LANES <= inner; i += 4*MAG_VF32_LANES) { \
          vacc = VACC(vacc, VLOAD(p+i)); \
          vacc1 = VACC(vacc1, VLOAD(p+i+MAG_VF32_LANES)); \
          vacc2 = VACC(vacc2, VLOAD(p+i+2*MAG_VF32_LANES)); \
          vacc3 = VACC(vacc3, VLOAD(p+i+3*MAG_VF32_LANES)); \
        } \
        for (; i+MAG_VF32_LANES <= inner; i += MAG_VF32_LANES) vacc = VACC(vacc, VLOAD(p+i)); \
        for (; i < inner; ++i) { float xv = CVT(p[i]); acc = SCOMB(acc, xv); } \
      } \
      vacc = VACC(vacc, vacc1); \
      vacc2 = VACC(vacc2, vacc3); \
      vacc = VACC(vacc, vacc2); \
      acc = SCOMB(acc, VRED(vacc)); \
      br[oi] = RCVT(FINAL_ACC(acc)); \
      ++oi; \
    } \
    return MAG_OK; \
  }

mag_red_gen_part_vsum(float, float32, mag_vf32_loadu, mag_cvt_nop)
mag_red_gen_part_vsum(mag_float16_t, float16, mag_vf32_loadu_f16, mag_float16_to_float32)
mag_red_gen_part_vsum(mag_bfloat16_t, bfloat16, mag_vf32_loadu_bf16, mag_bfloat16_to_float32)
#define mag_red_part_mean_float32 mag_red_part_sum_float32
#define mag_red_part_mean_float16 mag_red_part_sum_float16
#define mag_red_part_mean_bfloat16 mag_red_part_sum_bfloat16
#define mag_red_comb_sum(a, b) ((a)+(b))
#define mag_red_comb_mean(a, b) ((a)+(b))
static MAG_AINLINE double mag_red_comb_minima(double a, double b) { return a != a || b != b ? a+b : a < b ? a : b; }
static MAG_AINLINE double mag_red_comb_maxima(double a, double b) { return a != a || b != b ? a+b : a > b ? a : b; }
mag_cpu_impl_reduce_hfp(float,          float32,  sum,    mag_cvt_nop,             mag_cvt_nop,               mag_vf32_loadu,      mag_vf32_zero(),               mag_vf32_add, mag_vf32_reduce_add, 0.0f,      mag_add_f32, mag_final_id)
mag_cpu_impl_reduce_hfp(mag_float16_t,  float16,  sum,    mag_float16_to_float32,  mag_float32_to_float16,   mag_vf32_loadu_f16,  mag_vf32_zero(),               mag_vf32_add, mag_vf32_reduce_add, 0.0f,      mag_add_f32, mag_final_id)
mag_cpu_impl_reduce_hfp(mag_bfloat16_t, bfloat16, sum,    mag_bfloat16_to_float32, mag_float32_to_bfloat16,  mag_vf32_loadu_bf16, mag_vf32_zero(),               mag_vf32_add, mag_vf32_reduce_add, 0.0f,      mag_add_f32, mag_final_id)
mag_cpu_impl_reduce_hfp(float,          float32,  mean,   mag_cvt_nop,             mag_cvt_nop,               mag_vf32_loadu,      mag_vf32_zero(),               mag_vf32_add, mag_vf32_reduce_add, 0.0f,      mag_add_f32, mag_final_mean)
mag_cpu_impl_reduce_hfp(mag_float16_t,  float16,  mean,   mag_float16_to_float32,  mag_float32_to_float16,   mag_vf32_loadu_f16,  mag_vf32_zero(),               mag_vf32_add, mag_vf32_reduce_add, 0.0f,      mag_add_f32, mag_final_mean)
mag_cpu_impl_reduce_hfp(mag_bfloat16_t, bfloat16, mean,   mag_bfloat16_to_float32, mag_float32_to_bfloat16,  mag_vf32_loadu_bf16, mag_vf32_zero(),               mag_vf32_add, mag_vf32_reduce_add, 0.0f,      mag_add_f32, mag_final_mean)
#define MAG_REDUCE_PROD_UNROLL 8

typedef struct mag_prod_acc_t {
  double m;
  int64_t e;
} mag_prod_acc_t;

static MAG_AINLINE void mag_prod_acc_norm(mag_prod_acc_t *a) {
  double am = fabs(a->m);
  if (mag_unlikely((am > 0x1p500 || (am < 0x1p-500 && am != 0.0)) && isfinite(am))) {
    int k;
    a->m = frexp(a->m, &k);
    a->e += k;
  }
}
static MAG_AINLINE void mag_prod_acc_mul(mag_prod_acc_t *a, double x) {
  a->m *= x;
  mag_prod_acc_norm(a);
}
static MAG_AINLINE void mag_prod_acc_merge(mag_prod_acc_t *a, mag_prod_acc_t b) {
  a->m *= b.m;
  a->e += b.e;
  mag_prod_acc_norm(a);
}
static MAG_AINLINE float mag_prod_acc_final(mag_prod_acc_t a) {
  int64_t e = a.e < -4096 ? -4096 : a.e > 4096 ? 4096 : a.e;
  return (float)ldexp(a.m, (int)e);
}

static MAG_AINLINE mag_vmask32_t mag_red_prod_oor(mag_vf32_t v) {
  mag_vi32_t e = mag_vi32_and(mag_vi32_srli(mag_vi32_reinterpret_from_vf32(v), 23), mag_vi32_splat(0xff));
  e = mag_vi32_sub(e, mag_vi32_splat(127-64));
  return mag_vmask32_or(mag_vi32_cmplt(e, mag_vi32_zero()), mag_vi32_cmpgt(e, mag_vi32_splat(128)));
}
static MAG_AINLINE void mag_red_prod_flush(mag_prod_acc_t *lanes, mag_vf32_t acc, const float *x) {
  float a[MAG_VF32_LANES];
  mag_vf32_storeu(a, acc);
  for (int64_t l=0; l < MAG_VF32_LANES; ++l) {
    mag_prod_acc_mul(lanes+l, (double)a[l]);
    if (x) mag_prod_acc_mul(lanes+l, (double)x[l]);
  }
}

static MAG_NOINLINE MAG_COLDPROC void mag_red_prod_rescue(mag_prod_acc_t *lanes, bool *flushed, mag_vf32_t *acc, mag_vi32_t *ve, const mag_vf32_t *v, int nk) {
  mag_vf32_t one = mag_vf32_splat(1.f);
  for (int k=0; k < nk; ++k) {
    mag_vf32_t np = mag_vf32_mul(acc[k], v[k]);
    if (nk == 1 && !mag_vmask32_any(mag_red_prod_oor(np))) { acc[k] = np; continue; }
    mag_vi32_t vek = ve[k];
    mag_vmask32_t sp;
    mag_vf32_t m = mag_vf32_renorm(np, &vek, &sp);
    if (mag_likely(!mag_vmask32_any(sp))) { acc[k] = m; ve[k] = vek; continue; }
    if (!*flushed) { for (int64_t l=0; l < 4*MAG_VF32_LANES; ++l) lanes[l] = (mag_prod_acc_t){1.0, 0}; *flushed = true; }
    float xv[MAG_VF32_LANES];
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
    float fm[MAG_VF32_LANES];
    int32_t fe[MAG_VF32_LANES];
    mag_vf32_storeu(fm, mag_vf32_mul(mag_vf32_mul(m0, m1), mag_vf32_mul(m2, m3)));
    mag_vi32_storeu(fe, mag_vi32_add(mag_vi32_add(r0, r1), mag_vi32_add(r2, r3)));
    double p0 = 1.0, p1 = 1.0;
    int64_t es = 0;
    for (int64_t l=0; l < MAG_VF32_LANES; l += 2) {
      p0 *= (double)fm[l];
      p1 *= (double)fm[l+1];
      es += (int64_t)fe[l] + fe[l+1];
    }
    res.m = p0*p1;
    res.e = es;
    mag_prod_acc_norm(&res);
    return res;
  }
  float fa[4*MAG_VF32_LANES];
  int32_t fe[4*MAG_VF32_LANES];
  mag_vf32_storeu(fa, a0); mag_vf32_storeu(fa+MAG_VF32_LANES, a1); mag_vf32_storeu(fa+2*MAG_VF32_LANES, a2); mag_vf32_storeu(fa+3*MAG_VF32_LANES, a3);
  mag_vi32_storeu(fe, e0); mag_vi32_storeu(fe+MAG_VF32_LANES, e1); mag_vi32_storeu(fe+2*MAG_VF32_LANES, e2); mag_vi32_storeu(fe+3*MAG_VF32_LANES, e3);
  for (int64_t l=0; l < MAG_VF32_LANES; ++l) {
    mag_prod_acc_mul(&res, (double)fa[l]*(double)fa[MAG_VF32_LANES+l]*(double)fa[2*MAG_VF32_LANES+l]*(double)fa[3*MAG_VF32_LANES+l]);
    res.e += (int64_t)fe[l] + fe[MAG_VF32_LANES+l] + fe[2*MAG_VF32_LANES+l] + fe[3*MAG_VF32_LANES+l];
  }
  return res;
}

#define mag_red_gen_part_prod(T, TF, VLOAD, CVT) \
  static mag_prod_acc_t MAG_HOTPROC mag_red_part_prod_##TF(const T *p, int64_t n) { \
    mag_prod_acc_t lanes[4*MAG_VF32_LANES]; \
    bool flushed = false; \
    mag_vf32_t one = mag_vf32_splat(1.f); \
    mag_vf32_t lim_hi = mag_vf32_splat(0x1p64f), lim_lo = mag_vf32_splat(0x1p-64f); \
    mag_vf32_t a0 = one, a1 = one, a2 = one, a3 = one; \
    mag_vi32_t e0 = mag_vi32_zero(), e1 = e0, e2 = e0, e3 = e0; \
    int64_t i = 0; \
    for (; i+4*MAG_VF32_LANES <= n; i += 4*MAG_VF32_LANES) { \
      mag_vf32_t v0 = VLOAD(p+i), v1 = VLOAD(p+i+MAG_VF32_LANES), v2 = VLOAD(p+i+2*MAG_VF32_LANES), v3 = VLOAD(p+i+3*MAG_VF32_LANES); \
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
      mag_vf32_t v = VLOAD(p+i); \
      mag_vf32_t np = mag_vf32_mul(a0, v); \
      if (mag_likely(!mag_vmask32_any(mag_red_prod_oor(np)))) { a0 = np; continue; } \
      mag_red_prod_rescue(lanes, &flushed, &a0, &e0, &v, 1); \
    } \
    mag_prod_acc_t res = mag_red_prod_combine(a0, a1, a2, a3, e0, e1, e2, e3); \
    for (; i < n; ++i) mag_prod_acc_mul(&res, (double)CVT(p[i])); \
    if (flushed) for (int64_t l=0; l < 4*MAG_VF32_LANES; ++l) mag_prod_acc_merge(&res, lanes[l]); \
    return res; \
  }
static MAG_AINLINE mag_prod_acc_t mag_red_comb_prod(mag_prod_acc_t a, mag_prod_acc_t b) { mag_prod_acc_merge(&a, b); return a; }
mag_red_gen_part_prod(float, float32, mag_vf32_loadu, mag_cvt_nop)
mag_red_gen_part_prod(mag_float16_t, float16, mag_vf32_loadu_f16, mag_float16_to_float32)
mag_red_gen_part_prod(mag_bfloat16_t, bfloat16, mag_vf32_loadu_bf16, mag_bfloat16_to_float32)
mag_red_gen_part_prod(mag_float8_e4m3fn_t, float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_float8_e4m3fn_to_float32)

#define mag_cpu_impl_reduce_prod_hfp(T, TF, CVT, RCVT, VLOAD) \
  static mag_status_t MAG_HOTPROC mag_prod_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const mag_reduce_plan_t *plan = &payload->cmd->params->reduction.red_plan; \
    int64_t numel = r->meta.numel; \
    int64_t red_prod = plan->red_prod; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    mag_red_full_try(T, mag_prod_acc_t, mag_red_part_prod_##TF, mag_red_comb_prod, br[0] = RCVT(mag_prod_acc_final(acc_));) \
    bool mag_contig = plan->red_rank == 1 && plan->red_strides[0] == 1; \
    int64_t row_len = plan->nk > 0 && plan->in_strides[plan->keep_axes[plan->nk-1]] == 1 ? plan->in_shape[plan->keep_axes[plan->nk-1]] : 0; \
    int64_t chunk = (numel + tc - 1)/tc; \
    if (row_len > 0 && !mag_contig) { /* whole interference units per thread */ \
      int64_t cl = mag_vmax((int64_t)MAG_VF32_LANES, (int64_t)(MAG_DESTRUCTIVE_INTERFERENCE_SIZE/sizeof(T))); \
      chunk = (chunk + cl - 1)/cl*cl; \
    } \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa + chunk, numel); \
    for (int64_t oi=oa; oi < ob; ++oi) { \
      int64_t base = mag_reduce_plan_to_offset(plan, oi); \
      mag_prod_acc_t acc = {1.0, 0}; \
      if (mag_contig && red_prod >= 4*MAG_VF32_LANES) { \
        acc = mag_red_part_prod_##TF(bx + base, red_prod); \
      } else if (mag_contig) { \
        const T *p = bx + base; \
        mag_prod_acc_t lanes[MAG_REDUCE_PROD_UNROLL]; \
        for (int u=0; u < MAG_REDUCE_PROD_UNROLL; ++u) lanes[u] = (mag_prod_acc_t){1.0, 0}; \
        int64_t i = 0; \
        for (; i + MAG_REDUCE_PROD_UNROLL <= red_prod; i += MAG_REDUCE_PROD_UNROLL) { \
          mag_bnd_chk(p + i + MAG_REDUCE_PROD_UNROLL - 1, x->storage->base, x->storage->size); \
          for (int u=0; u < MAG_REDUCE_PROD_UNROLL; ++u) mag_prod_acc_mul(&lanes[u], (double)CVT(p[i + u])); \
        } \
        for (; i < red_prod; ++i) { \
          mag_bnd_chk(p + i, x->storage->base, x->storage->size); \
          mag_prod_acc_mul(&acc, (double)CVT(p[i])); \
        } \
        for (int u=0; u < MAG_REDUCE_PROD_UNROLL; ++u) mag_prod_acc_merge(&acc, lanes[u]); \
      } else if (row_len >= 2) { \
        int64_t row_start = oi - oi%row_len; \
        int64_t seg_end = mag_vmin(ob, row_start + row_len); \
        base = mag_reduce_plan_to_offset(plan, row_start); \
        for (int64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          int64_t nb = mag_vmin((int64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          mag_prod_acc_t accs[MAG_REDUCE_ROW_BLOCK]; \
          for (int64_t j=0; j < nb; ++j) accs[j] = (mag_prod_acc_t){1.0, 0}; \
          float pv[MAG_REDUCE_ROW_BLOCK]; \
          int32_t pe[MAG_REDUCE_ROW_BLOCK]; \
          int64_t nbv = nb - nb%MAG_VF32_LANES; \
          for (int64_t j=0; j < nbv; ++j) { pv[j] = 1.f; pe[j] = 0; } \
          for (int64_t ri=0; ri < red_prod; ++ri) { \
            int64_t roff0 = base + j0; \
            if (plan->red_rank == 1) roff0 += ri*plan->red_strides[0]; \
            else { \
              int64_t tmp = ri; \
              for (int64_t k=plan->red_rank - 1; k >= 0; --k) { \
                int64_t sz = plan->red_sizes[k]; \
                int64_t idx = tmp % sz; \
                tmp /= sz; \
                roff0 += idx*plan->red_strides[k]; \
              } \
            } \
            mag_bnd_chk(bx + roff0 + nb - 1, x->storage->base, x->storage->size); \
            const T *p = bx + roff0; \
            for (int64_t j=0; j < nbv; j += MAG_VF32_LANES) { \
              mag_vf32_t a = mag_vf32_loadu(pv+j); \
              mag_vf32_t v = VLOAD(p+j); \
              mag_vf32_t np = mag_vf32_mul(a, v); \
              if (mag_unlikely(mag_vmask32_any(mag_red_prod_oor(np)))) { \
                mag_vi32_t ve = mag_vi32_loadu(pe+j); \
                mag_vmask32_t sp; \
                mag_vf32_t m = mag_vf32_renorm(np, &ve, &sp); \
                if (mag_likely(!mag_vmask32_any(sp))) { np = m; mag_vi32_storeu(pe+j, ve); } \
                else { \
                  float xv[MAG_VF32_LANES]; \
                  mag_vf32_storeu(xv, v); \
                  mag_red_prod_flush(accs+j, a, xv); \
                  np = mag_vf32_splat(1.f); \
                } \
              } \
              mag_vf32_storeu(pv+j, np); \
            } \
            for (int64_t j=nbv; j < nb; ++j) mag_prod_acc_mul(&accs[j], (double)CVT(p[j])); \
          } \
          for (int64_t j=0; j < nbv; j += MAG_VF32_LANES) mag_red_prod_flush(accs+j, mag_vf32_loadu(pv+j), NULL); \
          for (int64_t j=0; j < nbv; ++j) accs[j].e += pe[j]; \
          for (int64_t j=0; j < nb; ++j) br[row_start + j0 + j] = RCVT(mag_prod_acc_final(accs[j])); \
        } \
        oi = seg_end - 1; \
        continue; \
      } else { \
        for (int64_t ri=0; ri < red_prod; ++ri) { \
          int64_t tmp = ri; \
          int64_t roff = base; \
          for (int64_t k=plan->red_rank - 1; k >= 0; --k) { \
            int64_t sz = plan->red_sizes[k]; \
            int64_t idx = tmp % sz; \
            tmp /= sz; \
            roff += idx*plan->red_strides[k]; \
          } \
          mag_bnd_chk(bx + roff, x->storage->base, x->storage->size); \
          mag_prod_acc_mul(&acc, (double)CVT(bx[roff])); \
        } \
      } \
      br[oi] = RCVT(mag_prod_acc_final(acc)); \
    } \
    return MAG_OK; \
  }

#define mag_red_gen_part_minmax(T, TF, VLOAD, CVT) \
  mag_red_gen_part_vext(T, TF, minima_f, VLOAD, CVT, mag_vf32_min_nan, mag_vf32_reduce_min_nan, mag_fminf_nan, INFINITY) \
  mag_red_gen_part_vext(T, TF, maxima_f, VLOAD, CVT, mag_vf32_max_nan, mag_vf32_reduce_max_nan, mag_fmaxf_nan, -INFINITY) \
  static MAG_AINLINE double mag_red_part_minima_##TF(const T *p, int64_t n) { return (double)mag_red_part_minima_f_##TF(p, n); } \
  static MAG_AINLINE double mag_red_part_maxima_##TF(const T *p, int64_t n) { return (double)mag_red_part_maxima_f_##TF(p, n); }
mag_red_gen_part_minmax(float, float32, mag_vf32_loadu, mag_cvt_nop)
mag_red_gen_part_minmax(mag_float16_t, float16, mag_vf32_loadu_f16, mag_float16_to_float32)
mag_red_gen_part_minmax(mag_bfloat16_t, bfloat16, mag_vf32_loadu_bf16, mag_bfloat16_to_float32)
mag_red_gen_part_minmax(mag_float8_e4m3fn_t, float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_float8_e4m3fn_to_float32)
#undef mag_red_gen_part_minmax
mag_cpu_impl_reduce_prod_hfp(float, float32, mag_cvt_nop, mag_cvt_nop, mag_vf32_loadu)
mag_cpu_impl_reduce_prod_hfp(mag_float16_t, float16, mag_float16_to_float32, mag_float32_to_float16, mag_vf32_loadu_f16)
mag_cpu_impl_reduce_prod_hfp(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_float32_to_bfloat16, mag_vf32_loadu_bf16)
mag_cpu_impl_reduce_hfp(float, float32, minima, mag_cvt_nop, mag_cvt_nop, mag_vf32_loadu, mag_vf32_splat(INFINITY), mag_vf32_min_nan, mag_vf32_reduce_min_nan, INFINITY, mag_fminf_nan, mag_final_id)
mag_cpu_impl_reduce_hfp(mag_float16_t, float16, minima, mag_float16_to_float32, mag_float32_to_float16, mag_vf32_loadu_f16, mag_vf32_splat(INFINITY), mag_vf32_min_nan, mag_vf32_reduce_min_nan, INFINITY, mag_fminf_nan, mag_final_id)
mag_cpu_impl_reduce_hfp(mag_bfloat16_t, bfloat16, minima, mag_bfloat16_to_float32, mag_float32_to_bfloat16, mag_vf32_loadu_bf16, mag_vf32_splat(INFINITY), mag_vf32_min_nan, mag_vf32_reduce_min_nan, INFINITY, mag_fminf_nan, mag_final_id)
mag_cpu_impl_reduce_hfp(float,          float32,  maxima, mag_cvt_nop,             mag_cvt_nop,               mag_vf32_loadu,      mag_vf32_splat(-INFINITY),     mag_vf32_max_nan, mag_vf32_reduce_max_nan, -INFINITY, mag_fmaxf_nan,       mag_final_id)
mag_cpu_impl_reduce_hfp(mag_float16_t,  float16,  maxima, mag_float16_to_float32,  mag_float32_to_float16,   mag_vf32_loadu_f16,  mag_vf32_splat(-INFINITY),     mag_vf32_max_nan, mag_vf32_reduce_max_nan, -INFINITY, mag_fmaxf_nan,       mag_final_id)
mag_cpu_impl_reduce_hfp(mag_bfloat16_t, bfloat16, maxima, mag_bfloat16_to_float32, mag_float32_to_bfloat16,  mag_vf32_loadu_bf16, mag_vf32_splat(-INFINITY),     mag_vf32_max_nan, mag_vf32_reduce_max_nan, -INFINITY, mag_fmaxf_nan,       mag_final_id)
mag_cpu_impl_reduce_hfp(mag_float8_e4m3fn_t, float8_e4m3fn, minima, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_splat(INFINITY), mag_vf32_min_nan, mag_vf32_reduce_min_nan, INFINITY, mag_fminf_nan, mag_final_id)
mag_cpu_impl_reduce_hfp(mag_float8_e4m3fn_t, float8_e4m3fn, maxima, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_splat(-INFINITY), mag_vf32_max_nan, mag_vf32_reduce_max_nan, -INFINITY, mag_fmaxf_nan, mag_final_id)
mag_cpu_impl_reduce_prod_hfp(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn)
#undef mag_final_id
#undef mag_final_mean

#define mag_red_gen_part_int(T, OT, TF, TMAX, TMIN) \
  static OT MAG_HOTPROC mag_red_part_sum_##TF(const T *p, int64_t n) { uint64_t s = 0; for (int64_t i=0; i < n; ++i) s += (uint64_t)(OT)p[i]; return (OT)s; } \
  static OT MAG_HOTPROC mag_red_part_prod_##TF(const T *p, int64_t n) { \
    uint64_t a0 = 1, a1 = 1, a2 = 1, a3 = 1; int64_t i = 0; \
    for (; i+4 <= n; i += 4) { a0 *= (uint64_t)(OT)p[i]; a1 *= (uint64_t)(OT)p[i+1]; a2 *= (uint64_t)(OT)p[i+2]; a3 *= (uint64_t)(OT)p[i+3]; } \
    for (; i < n; ++i) a0 *= (uint64_t)(OT)p[i]; \
    return (OT)(a0*a1*a2*a3); \
  } \
  static T MAG_HOTPROC mag_red_part_minima_##TF(const T *p, int64_t n) { T m = TMAX; for (int64_t i=0; i < n; ++i) m = p[i] < m ? p[i] : m; return m; } \
  static T MAG_HOTPROC mag_red_part_maxima_##TF(const T *p, int64_t n) { T m = TMIN; for (int64_t i=0; i < n; ++i) m = p[i] > m ? p[i] : m; return m; }
mag_red_gen_part_int(uint8_t, uint64_t, uint8, UINT8_MAX, 0)
mag_red_gen_part_int(int8_t, int64_t, int8, INT8_MAX, INT8_MIN)
mag_red_gen_part_int(uint16_t, uint64_t, uint16, UINT16_MAX, 0)
mag_red_gen_part_int(int16_t, int64_t, int16, INT16_MAX, INT16_MIN)
mag_red_gen_part_int(uint32_t, uint64_t, uint32, UINT32_MAX, 0)
mag_red_gen_part_int(int32_t, int64_t, int32, INT32_MAX, INT32_MIN)
mag_red_gen_part_int(uint64_t, uint64_t, uint64, UINT64_MAX, 0)
mag_red_gen_part_int(int64_t, int64_t, int64, INT64_MAX, INT64_MIN)
#undef mag_red_gen_part_int
#define mag_red_icomb_sum(a, b) ((a) + (b))
#define mag_red_icomb_prod(a, b) ((a) * (b))
#define mag_red_icomb_minima(a, b) ((a) < (b) ? (a) : (b))
#define mag_red_icomb_maxima(a, b) ((a) > (b) ? (a) : (b))
#define mag_red_ifull(T, ACC, FUNC, TF) mag_red_full_try(T, ACC, mag_red_part_##FUNC##_##TF, mag_red_icomb_##FUNC, br[0] = acc_;)

mag_cpu_impl_reduce_axes(uint8_t, uint64_t, uint8, sum, uint64_t, 0, acc += (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint8_t, uint64_t, sum, uint8))
mag_cpu_impl_reduce_axes(int8_t, int64_t, int8, sum, int64_t, 0, acc += (int64_t)bx[roff];, *o = acc; , mag_red_ifull(int8_t, int64_t, sum, int8))
mag_cpu_impl_reduce_axes(uint16_t, uint64_t, uint16, sum, uint64_t, 0, acc += (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint16_t, uint64_t, sum, uint16))
mag_cpu_impl_reduce_axes(int16_t, int64_t, int16, sum, int64_t, 0, acc += (int64_t)bx[roff];, *o = acc; , mag_red_ifull(int16_t, int64_t, sum, int16))
mag_cpu_impl_reduce_axes(uint32_t, uint64_t, uint32, sum, uint64_t, 0, acc += (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint32_t, uint64_t, sum, uint32))
mag_cpu_impl_reduce_axes(int32_t, int64_t, int32, sum, int64_t, 0, acc += (int64_t)bx[roff];, *o = acc; , mag_red_ifull(int32_t, int64_t, sum, int32))
mag_cpu_impl_reduce_axes(uint64_t, uint64_t, uint64, sum, uint64_t, 0, acc += (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint64_t, uint64_t, sum, uint64))
mag_cpu_impl_reduce_axes(int64_t, int64_t, int64, sum, int64_t, 0, acc += (int64_t)bx[roff];, *o = acc; , mag_red_ifull(int64_t, int64_t, sum, int64))

mag_cpu_impl_reduce_axes(uint8_t, uint64_t, uint8, prod, uint64_t, 1, acc *= (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint8_t, uint64_t, prod, uint8))
mag_cpu_impl_reduce_axes(int8_t, int64_t, int8, prod, int64_t, 1, acc = (int64_t)((uint64_t)acc*(uint64_t)(int64_t)bx[roff]);, *o = acc; , mag_red_ifull(int8_t, int64_t, prod, int8))
mag_cpu_impl_reduce_axes(uint16_t, uint64_t, uint16, prod, uint64_t, 1, acc *= (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint16_t, uint64_t, prod, uint16))
mag_cpu_impl_reduce_axes(int16_t, int64_t, int16, prod, int64_t, 1, acc = (int64_t)((uint64_t)acc*(uint64_t)(int64_t)bx[roff]);, *o = acc; , mag_red_ifull(int16_t, int64_t, prod, int16))
mag_cpu_impl_reduce_axes(uint32_t, uint64_t, uint32, prod, uint64_t, 1, acc *= (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint32_t, uint64_t, prod, uint32))
mag_cpu_impl_reduce_axes(int32_t, int64_t, int32, prod, int64_t, 1, acc = (int64_t)((uint64_t)acc*(uint64_t)(int64_t)bx[roff]);, *o = acc; , mag_red_ifull(int32_t, int64_t, prod, int32))
mag_cpu_impl_reduce_axes(uint64_t, uint64_t, uint64, prod, uint64_t, 1, acc *= (uint64_t)bx[roff];, *o = acc; , mag_red_ifull(uint64_t, uint64_t, prod, uint64))
mag_cpu_impl_reduce_axes(int64_t, int64_t, int64, prod, int64_t, 1, acc = (int64_t)((uint64_t)acc*(uint64_t)(int64_t)bx[roff]);, *o = acc; , mag_red_ifull(int64_t, int64_t, prod, int64))

mag_cpu_impl_reduce_axes(uint8_t, uint8_t, uint8, minima, uint8_t, UINT8_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint8_t, uint8_t, minima, uint8))
mag_cpu_impl_reduce_axes(int8_t, int8_t, int8, minima, int8_t, INT8_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(int8_t, int8_t, minima, int8))
mag_cpu_impl_reduce_axes(uint16_t, uint16_t, uint16, minima, uint16_t, UINT16_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint16_t, uint16_t, minima, uint16))
mag_cpu_impl_reduce_axes(int16_t, int16_t, int16, minima, int16_t, INT16_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(int16_t, int16_t, minima, int16))
mag_cpu_impl_reduce_axes(uint32_t, uint32_t, uint32, minima, uint32_t, UINT32_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint32_t, uint32_t, minima, uint32))
mag_cpu_impl_reduce_axes(int32_t, int32_t, int32, minima, int32_t, INT32_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(int32_t, int32_t, minima, int32))
mag_cpu_impl_reduce_axes(uint64_t, uint64_t, uint64, minima, uint64_t, UINT64_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint64_t, uint64_t, minima, uint64))
mag_cpu_impl_reduce_axes(int64_t, int64_t, int64, minima, int64_t, INT64_MAX, acc = mag_vmin(acc, bx[roff]);, *o = acc; , mag_red_ifull(int64_t, int64_t, minima, int64))

mag_cpu_impl_reduce_axes(uint8_t, uint8_t, uint8, maxima, uint8_t, 0, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint8_t, uint8_t, maxima, uint8))
mag_cpu_impl_reduce_axes(int8_t, int8_t, int8, maxima, int8_t, INT8_MIN, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(int8_t, int8_t, maxima, int8))
mag_cpu_impl_reduce_axes(uint16_t, uint16_t, uint16, maxima, uint16_t, 0, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint16_t, uint16_t, maxima, uint16))
mag_cpu_impl_reduce_axes(int16_t, int16_t, int16, maxima, int16_t, INT16_MIN, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(int16_t, int16_t, maxima, int16))
mag_cpu_impl_reduce_axes(uint32_t, uint32_t, uint32, maxima, uint32_t, 0, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint32_t, uint32_t, maxima, uint32))
mag_cpu_impl_reduce_axes(int32_t, int32_t, int32, maxima, int32_t, INT32_MIN, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(int32_t, int32_t, maxima, int32))
mag_cpu_impl_reduce_axes(uint64_t, uint64_t, uint64, maxima, uint64_t, 0, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(uint64_t, uint64_t, maxima, uint64))
mag_cpu_impl_reduce_axes(int64_t, int64_t, int64, maxima, int64_t, INT64_MIN, acc = mag_vmax(acc, bx[roff]);, *o = acc; , mag_red_ifull(int64_t, int64_t, maxima, int64))

typedef struct mag_argmax_acc_f32_t {
  float val;
  int64_t idx;
  bool set;
} mag_argmax_acc_f32_t;

typedef struct mag_argmax_acc_i64_t {
  int64_t val;
  int64_t idx;
  bool set;
} mag_argmax_acc_i64_t;

static int64_t mag_red_flat_to_logical(const mag_tensor_t *x, int64_t p) {
  int64_t rank = x->meta.coords.rank;
  const int64_t *shp = x->meta.coords.shape;
  const int64_t *str = x->meta.coords.strides;
  int64_t li = 0, cs = 1;
  for (int64_t d=rank-1; d >= 0; --d) {
    int64_t c = 0;
    if (shp[d] > 1) {
      int64_t s = str[d] < 0 ? -str[d] : str[d];
      c = (p/s) % shp[d];
      if (str[d] < 0) c = shp[d]-1-c;
    }
    li += c*cs;
    cs *= shp[d];
  }
  return li;
}

#define mag_red_argext_full_try(T, CVT, PARTIAL, COMB) \
  if (numel == 1 && x->meta.numel > 0 && (size_t)tc*sizeof(double) <= MAG_CPU_OP_SCRATCH_SIZE/2) { \
    const uint8_t *fb_; int64_t fn_; \
    if (mag_red_flat_dense(x, &fb_, &fn_)) { \
      const T *fp_ = (const T *)fb_; \
      int64_t ch_ = (((fn_ + tc - 1)/tc) + 63)&~(int64_t)63; \
      int64_t a_ = mag_vmin(ti*ch_, fn_), b_ = mag_vmin(a_ + ch_, fn_); \
      double *vslots_ = (double *)payload->tile_sched->scratch; \
      int64_t *islots_ = (int64_t *)((uint8_t *)payload->tile_sched->scratch + MAG_CPU_OP_SCRATCH_SIZE/2); \
      vslots_[ti] = b_ > a_ ? PARTIAL(fp_ + a_, b_ - a_) : NAN; \
      mag_tile_sched_barrier_n(payload->tile_sched, tc, 1); \
      double best_ = NAN; bool have_ = false; \
      for (int64_t t_=0; t_ < tc; ++t_) { \
        int64_t ta_ = mag_vmin(t_*ch_, fn_), tb_ = mag_vmin(ta_ + ch_, fn_); \
        if (tb_ <= ta_) continue; \
        best_ = have_ ? COMB(best_, vslots_[t_]) : vslots_[t_]; have_ = true; \
      } \
      bool bnan_ = best_ != best_; \
      int64_t li_ = INT64_MAX; \
      for (int64_t p_=a_; p_ < b_; ++p_) { \
        float xv_ = CVT(fp_[p_]); \
        if (bnan_ ? xv_ != xv_ : (double)xv_ == best_) { int64_t l_ = mag_red_flat_to_logical(x, p_); if (l_ < li_) li_ = l_; } \
      } \
      islots_[ti] = li_; \
      mag_tile_sched_barrier_n(payload->tile_sched, tc, 2); \
      if (ti == 0) { int64_t m_ = INT64_MAX; for (int64_t t_=0; t_ < tc; ++t_) m_ = islots_[t_] < m_ ? islots_[t_] : m_; br[0] = m_; } \
      return MAG_OK; \
    } \
  }

#define mag_cpu_impl_argext_hfp(T, TF, FUNC, CVT, VLOAD, VCMP, SCMP) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    int64_t *br = (int64_t *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const mag_reduce_plan_t *plan = &payload->cmd->params->reduction.red_plan; \
    int64_t numel = r->meta.numel; \
    int64_t red_prod = plan->red_prod; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (numel+tc - 1)/tc; \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa+chunk, numel); \
    mag_red_argext_full_try(T, CVT, mag_red_argext_part_##FUNC##_##TF, mag_red_argext_comb_##FUNC) \
    bool mag_contig = plan->red_rank == 1 && plan->red_strides[0] == 1; \
    int64_t row_len = plan->nk > 0 && plan->in_strides[plan->keep_axes[plan->nk-1]] == 1 ? plan->in_shape[plan->keep_axes[plan->nk-1]] : 0; \
    if (row_len > 0 && !mag_contig) { /* whole interference units per thread */ \
      int64_t cl = mag_vmax((int64_t)MAG_VF32_LANES, (int64_t)(MAG_DESTRUCTIVE_INTERFERENCE_SIZE/sizeof(T))); \
      chunk = (chunk + cl - 1)/cl*cl; oa = ti*chunk; ob = mag_vmin(oa + chunk, numel); \
    } \
    for (int64_t oi=oa; oi < ob; ++oi) { \
      int64_t base = mag_reduce_plan_to_offset(plan, oi); \
      float best = 0.f; \
      int64_t best_idx = 0; \
      bool set = false; \
      int64_t ri = 0; \
      if (mag_contig && red_prod >= MAG_VF32_LANES && red_prod < (1ll<<24)) { \
        const T *p = bx+base; \
        float lane_ids[MAG_VF32_LANES]; \
        for (int64_t l=0; l < MAG_VF32_LANES; ++l) lane_ids[l] = (float)l; \
        mag_vf32_t vlane = mag_vf32_loadu(lane_ids); \
        mag_vf32_t vbest = VLOAD(p); \
        mag_vf32_t vidx = vlane; \
        for (ri=MAG_VF32_LANES; ri+MAG_VF32_LANES <= red_prod; ri += MAG_VF32_LANES) { \
          mag_bnd_chk(p+ri+MAG_VF32_LANES - 1, x->storage->base, x->storage->size); \
          mag_vf32_t v = VLOAD(p+ri); \
          mag_vmask32_t m = VCMP(v, vbest); \
          vbest = mag_vf32_blend(m, v, vbest); \
          vidx = mag_vf32_blend(m, mag_vf32_add(vlane, mag_vf32_splat((float)ri)), vidx); \
        } \
        float bests[MAG_VF32_LANES]; \
        float idxs[MAG_VF32_LANES]; \
        mag_vf32_storeu(bests, vbest); \
        mag_vf32_storeu(idxs, vidx); \
        for (int64_t l=0; l < MAG_VF32_LANES; ++l) { \
          int64_t li = (int64_t)idxs[l]; \
          if (!set || SCMP(bests[l], best) || ((bests[l] == best || (bests[l] != bests[l] && best != best)) && li < best_idx)) { best = bests[l]; best_idx = li; set = true; } \
        } \
        for (; ri < red_prod; ++ri) { \
          float xv = CVT(p[ri]); \
          if (SCMP(xv, best)) { best = xv; best_idx = ri; } \
        } \
      } else if (row_len >= 2) { \
        int64_t row_start = oi - oi%row_len; \
        int64_t seg_end = mag_vmin(ob, row_start + row_len); \
        base = mag_reduce_plan_to_offset(plan, row_start); \
        for (int64_t j0=oi-row_start; j0 < seg_end-row_start; j0 += MAG_REDUCE_ROW_BLOCK) { \
          int64_t nb = mag_vmin((int64_t)MAG_REDUCE_ROW_BLOCK, seg_end-row_start-j0); \
          int64_t nbv = red_prod < (1ll<<24) ? nb - nb%MAG_VF32_LANES : 0; \
          float bests[MAG_REDUCE_ROW_BLOCK]; \
          float vids[MAG_REDUCE_ROW_BLOCK]; \
          int64_t idxs[MAG_REDUCE_ROW_BLOCK]; \
          for (ri=0; ri < red_prod; ++ri) { \
            int64_t roff0 = base + j0; \
            if (plan->red_rank == 1) roff0 += ri*plan->red_strides[0]; \
            else { \
              int64_t tmp = ri; \
              for (int64_t k=plan->red_rank - 1; k >= 0; --k) { \
                int64_t sz = plan->red_sizes[k]; \
                int64_t idx = tmp % sz; \
                tmp /= sz; \
                roff0 += idx*plan->red_strides[k]; \
              } \
            } \
            const T *p = bx + roff0; \
            mag_bnd_chk(p + nb - 1, x->storage->base, x->storage->size); \
            if (ri == 0) { \
              for (int64_t j=0; j < nbv; j += MAG_VF32_LANES) { mag_vf32_storeu(bests+j, VLOAD(p+j)); mag_vf32_storeu(vids+j, mag_vf32_zero()); } \
            } else { \
              mag_vf32_t vri = mag_vf32_splat((float)ri); \
              for (int64_t j=0; j < nbv; j += MAG_VF32_LANES) { \
                mag_vf32_t v = VLOAD(p+j); \
                mag_vf32_t vb = mag_vf32_loadu(bests+j); \
                mag_vmask32_t m = VCMP(v, vb); \
                mag_vf32_storeu(bests+j, mag_vf32_blend(m, v, vb)); \
                mag_vf32_storeu(vids+j, mag_vf32_blend(m, vri, mag_vf32_loadu(vids+j))); \
              } \
            } \
            for (int64_t j=nbv; j < nb; ++j) { \
              float xv = CVT(p[j]); \
              if (ri == 0 || SCMP(xv, bests[j])) { bests[j] = xv; idxs[j] = ri; } \
            } \
          } \
          for (int64_t j=0; j < nbv; ++j) idxs[j] = (int64_t)vids[j]; \
          for (int64_t j=0; j < nb; ++j) br[row_start + j0 + j] = idxs[j]; \
        } \
        oi = seg_end - 1; \
        continue; \
      } else { \
        for (ri=0; ri < red_prod; ++ri) { \
          int64_t tmp = ri; \
          int64_t roff = base; \
          if (mag_contig) roff += ri; \
          else for (int64_t k=plan->red_rank - 1; k >= 0; --k) { \
            int64_t sz = plan->red_sizes[k]; \
            int64_t idx = tmp % sz; \
            tmp /= sz; \
            roff += idx*plan->red_strides[k]; \
          } \
          mag_bnd_chk(bx+roff, x->storage->base, x->storage->size); \
          float xv = CVT(bx[roff]); \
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
mag_cpu_impl_argext_hfp(float, float32, argmax, mag_cvt_nop, mag_vf32_loadu, mag_vf32_cmpgt_nan, mag_scmp_gt)
mag_cpu_impl_argext_hfp(float, float32, argmin, mag_cvt_nop, mag_vf32_loadu, mag_vf32_cmplt_nan, mag_scmp_lt)
mag_cpu_impl_argext_hfp(mag_float16_t, float16, argmax, mag_float16_to_float32, mag_vf32_loadu_f16, mag_vf32_cmpgt_nan, mag_scmp_gt)
mag_cpu_impl_argext_hfp(mag_float16_t, float16, argmin, mag_float16_to_float32, mag_vf32_loadu_f16, mag_vf32_cmplt_nan, mag_scmp_lt)
mag_cpu_impl_argext_hfp(mag_bfloat16_t, bfloat16, argmax, mag_bfloat16_to_float32, mag_vf32_loadu_bf16, mag_vf32_cmpgt_nan, mag_scmp_gt)
mag_cpu_impl_argext_hfp(mag_bfloat16_t, bfloat16, argmin, mag_bfloat16_to_float32, mag_vf32_loadu_bf16, mag_vf32_cmplt_nan, mag_scmp_lt)
mag_cpu_impl_argext_hfp(mag_float8_e4m3fn_t, float8_e4m3fn, argmax, mag_float8_e4m3fn_to_float32, mag_vf32_loadu_float8_e4m3fn, mag_vf32_cmpgt_nan, mag_scmp_gt)
mag_cpu_impl_argext_hfp(mag_float8_e4m3fn_t, float8_e4m3fn, argmin, mag_float8_e4m3fn_to_float32, mag_vf32_loadu_float8_e4m3fn, mag_vf32_cmplt_nan, mag_scmp_lt)

#define mag_argkey_int(T, x) ((T)-1 > 0 && sizeof(T) == 8 ? (int64_t)((uint64_t)(x)^0x8000000000000000ull) : (int64_t)(x))

#define mag_cpu_impl_argminmax_int(T, TF) \
  mag_cpu_impl_reduce_axes( \
    T, int64_t, TF, argmax, mag_argmax_acc_i64_t, \
    {0}, \
    { \
      int64_t xv = mag_argkey_int(T, bx[roff]); \
      if (!acc.set || xv > acc.val) { \
        acc.val = xv; \
        acc.idx = ri; \
        acc.set = true; \
      } \
    }, \
    { *o = acc.idx; }, \
  ); \
  mag_cpu_impl_reduce_axes( \
    T, int64_t, TF, argmin, mag_argmax_acc_i64_t, \
    {0}, \
    { \
      int64_t xv = mag_argkey_int(T, bx[roff]); \
      if (!acc.set || xv < acc.val) { \
        acc.val = xv; \
        acc.idx = ri; \
        acc.set = true; \
      } \
    }, \
    { *o = acc.idx; }, \
  )

mag_cpu_impl_argminmax_int(uint8_t,  uint8);
mag_cpu_impl_argminmax_int(int8_t,   int8);
mag_cpu_impl_argminmax_int(uint16_t, uint16);
mag_cpu_impl_argminmax_int(int16_t,  int16);
mag_cpu_impl_argminmax_int(uint32_t, uint32);
mag_cpu_impl_argminmax_int(int32_t,  int32);
mag_cpu_impl_argminmax_int(uint64_t, uint64);
mag_cpu_impl_argminmax_int(int64_t,  int64);

#undef mag_cpu_impl_argminmax_int
#undef mag_argkey_int

mag_cpu_impl_reduce_axes(mag_float8_e4m3fn_t, mag_float8_e4m3fn_t, float8_e4m3fn, sum, float, 0.0f, acc += mag_float8_e4m3fn_to_float32(bx[roff]);, *o = mag_float32_to_float8_e4m3fn(acc); , )
mag_cpu_impl_reduce_axes(mag_float8_e4m3fn_t, mag_float8_e4m3fn_t, float8_e4m3fn, mean, float, 0.0f, acc += mag_float8_e4m3fn_to_float32(bx[roff]);, acc /= (float)red_prod; *o = mag_float32_to_float8_e4m3fn(acc); , )
#undef mag_cpu_impl_reduce_axes

#define mag_cpu_impl_reduce_axes_logical(T, TF, FUNC, IDENTITY, UPDATE_STMT, BREAK_COND) \
  static mag_status_t MAG_HOTPROC mag_##FUNC##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    uint8_t *br = (uint8_t *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const mag_reduce_plan_t *plan = &payload->cmd->params->reduction.red_plan; \
    int64_t numel = r->meta.numel; \
    int64_t red_prod = plan->red_prod; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (numel+tc - 1)/tc; \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa+chunk, numel); \
    for (int64_t oi=oa; oi < ob; ++oi) { \
      uint8_t acc = (IDENTITY); \
      if (red_prod == 0) { \
        br[oi] = acc; \
        continue; \
      } \
      int64_t base = mag_reduce_plan_to_offset(plan, oi); \
      for (int64_t ri=0; ri < red_prod; ++ri) { \
        int64_t tmp = ri; \
        int64_t roff = base; \
        for (int64_t k=plan->red_rank-1; k >= 0; --k) { \
          int64_t sz = plan->red_sizes[k]; \
          int64_t idx = tmp % sz; \
          tmp /= sz; \
          roff += idx*plan->red_strides[k]; \
        } \
        mag_bnd_chk(bx+roff, x->storage->base, x->storage->size); \
        { UPDATE_STMT } \
        if (BREAK_COND) break; \
      } \
      br[oi] = acc; \
    } \
    return MAG_OK; \
  }

#define mag_impl_logical_reduce_pair(T, TF, unpack) \
  mag_cpu_impl_reduce_axes_logical( \
    T, TF, any, \
    0, \
    { if (unpack(bx[roff]) != 0) acc = 1; }, \
    acc == 1 \
  ); \
  mag_cpu_impl_reduce_axes_logical( \
    T, TF, all, \
    1, \
    { if (unpack(bx[roff]) == 0) acc = 0; }, \
    acc == 0 \
  )

#define mag_unpack_nop(x) (x)
#define mag_unpack_h16(x) ((x).bits&0x7fff)
#define mag_unpack_f8(x) ((x).bits&0x7f)

mag_impl_logical_reduce_pair(float, float32, mag_unpack_nop);
mag_impl_logical_reduce_pair(mag_float16_t, float16, mag_unpack_h16);
mag_impl_logical_reduce_pair(mag_bfloat16_t, bfloat16, mag_unpack_h16);
mag_impl_logical_reduce_pair(mag_float8_e4m3fn_t, float8_e4m3fn, mag_unpack_f8);
mag_impl_logical_reduce_pair(uint8_t, uint8, mag_unpack_nop);
mag_impl_logical_reduce_pair(int8_t, int8, mag_unpack_nop);
mag_impl_logical_reduce_pair(uint16_t, uint16, mag_unpack_nop);
mag_impl_logical_reduce_pair(int16_t, int16, mag_unpack_nop);
mag_impl_logical_reduce_pair(uint32_t, uint32, mag_unpack_nop);
mag_impl_logical_reduce_pair(int32_t, int32, mag_unpack_nop);
mag_impl_logical_reduce_pair(uint64_t, uint64, mag_unpack_nop);
mag_impl_logical_reduce_pair(int64_t, int64, mag_unpack_nop);

#undef mag_unpack_nop
#undef mag_unpack_h16
#undef mag_unpack_f8

#undef mag_impl_logical_reduce_pair
