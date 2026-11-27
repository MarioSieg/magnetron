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

#define mag_gen_stub_cat(T, TF) \
  static MAG_HOTPROC mag_status_t mag_cat_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    int64_t dim = payload->cmd->params->cat.dim; \
    int64_t n = payload->cmd->num_in; \
    mag_assert2(r && n > 0); \
    mag_assert2(dim >= 0 && dim < r->meta.coords.rank); \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    mag_assert2(mag_tensor_is_contiguous(r)); \
    int64_t inner = 1; \
    for (int64_t d = dim+1; d < r->meta.coords.rank; ++d) inner *= r->meta.coords.shape[d]; \
    int64_t outer = 1; \
    for (int64_t d = 0; d < dim; ++d) outer *= r->meta.coords.shape[d]; \
    int64_t out_dim = r->meta.coords.shape[dim]; \
    int64_t out_outer_stride = out_dim * inner; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (outer + tc - 1)/tc; \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa + chunk, outer); \
    bool all_contig = true; \
    for (int64_t i = 0; i < n && all_contig; ++i) \
      if (!mag_tensor_is_contiguous(payload->cmd->in[i])) all_contig = false; \
    if (mag_likely(all_contig)) { \
      size_t xo_nb = mag_align_up((size_t)n*sizeof(int64_t), MAG_MM_SCRATCH_ALIGN); \
      uint8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, xo_nb + (size_t)n*sizeof(const T *)); \
      if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "cat: failed to allocate scratch buffer."); \
      int64_t *xi_outer = (int64_t *)blk; \
      const T **bxi = (const T **)(blk + xo_nb); \
      for (int64_t i=0; i < n; ++i) { \
        const mag_tensor_t *x = payload->cmd->in[i]; \
        xi_outer[i] = x->meta.coords.shape[dim] * inner; \
        bxi[i] = (const T *)mag_tensor_data_ptr(x); \
      } \
      (void)oa; (void)ob; \
      int64_t total = outer*out_outer_stride; \
      int64_t fch = (total + tc - 1)/tc; \
      fch = (fch + 63)&~(int64_t)63; \
      int64_t fa = mag_vmin(ti*fch, total), fb = mag_vmin(fa + fch, total); \
      int64_t pos = fa; \
      while (pos < fb) { \
        int64_t p = pos/out_outer_stride; \
        int64_t off = pos - p*out_outer_stride; \
        int64_t i = 0; \
        while (off >= xi_outer[i]) { off -= xi_outer[i]; ++i; } \
        int64_t len = mag_vmin(xi_outer[i] - off, fb - pos); \
        memcpy(br + pos, bxi[i] + p*xi_outer[i] + off, (size_t)len*sizeof(T)); \
        pos += len; \
      } \
      mag_scratch_arena_clear(&mag_tls_arena); \
    } else { \
      int64_t mult[MAG_MAX_DIMS]; \
      for (int64_t d = 0; d < dim; ++d) { \
        int64_t m = 1; \
        for (int64_t k = d+1; k < dim; ++k) m *= r->meta.coords.shape[k]; \
        mult[d] = m; \
      } \
      for (int64_t p = oa; p < ob; ++p) { \
        int64_t idx_prefix[MAG_MAX_DIMS]; \
        int64_t rtmp = p; \
        for (int64_t d = 0; d < dim; ++d) { \
          int64_t q = mult[d] ? rtmp/mult[d] : 0; \
          if (mult[d]) rtmp %= mult[d]; \
          idx_prefix[d] = q; \
        } \
        int64_t moff = 0; \
        for (int64_t d = 0; d < dim; ++d) moff += idx_prefix[d]*r->meta.coords.strides[d]; \
        int64_t cur = 0; \
        for (int64_t i = 0; i < n; ++i) { \
          const mag_tensor_t *x = payload->cmd->in[i]; \
          int64_t smoff = 0; \
          for (int64_t d = 0; d < dim; ++d) smoff += idx_prefix[d]*x->meta.coords.strides[d]; \
          int64_t cl = x->meta.coords.shape[dim]; \
          const T *bx = (const T *)mag_tensor_data_ptr(x); \
          memcpy(br + moff + cur*r->meta.coords.strides[dim], bx + smoff, (size_t)(cl*inner)*sizeof(T)); \
          cur += cl; \
        } \
      } \
    } \
    return MAG_OK; \
  }

mag_gen_stub_cat(float, float32)
mag_gen_stub_cat(mag_float16_t, float16)
mag_gen_stub_cat(mag_bfloat16_t, bfloat16)
mag_gen_stub_cat(mag_float8_e4m3fn_t, float8_e4m3fn)
mag_gen_stub_cat(uint8_t, uint8)
mag_gen_stub_cat(int8_t, int8)
mag_gen_stub_cat(uint16_t, uint16)
mag_gen_stub_cat(int16_t, int16)
mag_gen_stub_cat(uint32_t, uint32)
mag_gen_stub_cat(int32_t, int32)
mag_gen_stub_cat(uint64_t, uint64)
mag_gen_stub_cat(int64_t, int64)

#undef mag_gen_stub_cat


typedef struct mag_rb_group_t {
  int64_t size;
  int64_t xstride;
  int64_t rstride;
} mag_rb_group_t;

typedef enum mag_rb_mode_t {
  MAG_RB_GENERAL = 0,
  MAG_RB_INNER_KEPT,
  MAG_RB_INNER_REDUCED
} mag_rb_mode_t;

typedef struct mag_rb_plan_t {
  mag_rb_mode_t mode;
  int64_t red_prod;
  int64_t inner;
  mag_rb_group_t kept[MAG_MAX_DIMS];
  int64_t nkept;
  mag_rb_group_t red[MAG_MAX_DIMS];
  int64_t nred;
  int64_t g_rank;
  int64_t g_rshape[MAG_MAX_DIMS];
  int64_t g_rstride[MAG_MAX_DIMS];
  int64_t g_xkept[MAG_MAX_DIMS];
  mag_rb_group_t g_red[MAG_MAX_DIMS];
  int64_t g_nred;
} mag_rb_plan_t;

static void mag_rb_build_plan(mag_rb_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x) {
  int64_t rr = r->meta.coords.rank;
  int64_t rx = x->meta.coords.rank;
  const int64_t *rd = r->meta.coords.shape;
  const int64_t *rs = r->meta.coords.strides;
  const int64_t *xd = x->meta.coords.shape;
  const int64_t *xs = x->meta.coords.strides;
  int64_t delta = rx - rr;
  p->g_rank = rr;
  for (int64_t kd=0; kd < rr; ++kd) {
    p->g_rshape[kd] = rd[kd];
    p->g_rstride[kd] = rs[kd];
    p->g_xkept[kd] = (rd[kd] > 1) ? xs[kd+delta] : 0;
  }
  p->g_nred = 0;
  int64_t red_prod = 1;
  for (int64_t k=0; k < rx; ++k) {
    int64_t kd = k - delta;
    bool reduced = (kd < 0) || (rd[kd] == 1);
    if (reduced && xd[k] > 1) {
      p->g_red[p->g_nred].size = xd[k];
      p->g_red[p->g_nred].xstride = xs[k];
      p->g_red[p->g_nred].rstride = 0;
      ++p->g_nred;
      red_prod *= xd[k];
    }
  }
  p->red_prod = red_prod;
  if (!(mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(x))) {
    p->mode = MAG_RB_GENERAL;
    return;
  }
  int64_t gsize[MAG_MAX_DIMS];
  bool gkept[MAG_MAX_DIMS];
  int64_t ng = 0;
  for (int64_t k=0; k < rx; ++k) {
    int64_t kd = k - delta;
    bool kept = (kd >= 0) && (rd[kd] > 1);
    int64_t sz = xd[k];
    if (sz == 1) continue;
    if (ng > 0 && gkept[ng-1] == kept) gsize[ng-1] *= sz;
    else { gsize[ng] = sz; gkept[ng] = kept; ++ng; }
  }
  if (ng == 0) {
    p->mode = MAG_RB_INNER_KEPT;
    p->inner = 1;
    p->nkept = 1; p->kept[0].size = 1; p->kept[0].xstride = 1; p->kept[0].rstride = 1;
    p->nred = 0; p->red_prod = 1;
    return;
  }
  int64_t gxstride[MAG_MAX_DIMS];
  gxstride[ng-1] = 1;
  for (int64_t j=ng-2; j >= 0; --j) gxstride[j] = gxstride[j+1]*gsize[j+1];
  int64_t grstride[MAG_MAX_DIMS];
  int64_t racc = 1;
  for (int64_t j=ng-1; j >= 0; --j) {
    if (gkept[j]) { grstride[j] = racc; racc *= gsize[j]; }
    else grstride[j] = 0;
  }
  p->nkept = 0; p->nred = 0;
  for (int64_t j=0; j < ng; ++j) {
    if (gkept[j]) {
      p->kept[p->nkept].size = gsize[j];
      p->kept[p->nkept].xstride = gxstride[j];
      p->kept[p->nkept].rstride = grstride[j];
      ++p->nkept;
    } else {
      p->red[p->nred].size = gsize[j];
      p->red[p->nred].xstride = gxstride[j];
      p->red[p->nred].rstride = 0;
      ++p->nred;
    }
  }
  int64_t rp = 1;
  for (int64_t j=0; j < p->nred; ++j) rp *= p->red[j].size;
  p->red_prod = rp;
  if (gkept[ng-1]) { p->mode = MAG_RB_INNER_KEPT; p->inner = p->kept[p->nkept-1].size; }
  else { p->mode = MAG_RB_INNER_REDUCED; p->inner = p->red[p->nred-1].size; }
}

#define mag_gen_stub_repeat_back(T, TF, CVT, RCVT, LDV, STV) \
  static mag_status_t MAG_HOTPROC mag_repeat_back_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t rnumel = r->meta.numel; \
    if (mag_unlikely(rnumel == 0)) return MAG_OK; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    const int64_t LANES = MAG_VF32_LANES; \
    mag_rb_plan_t plan; \
    mag_rb_build_plan(&plan, r, x); \
    if (plan.mode == MAG_RB_INNER_KEPT) { \
      int64_t chunk = (rnumel + tc - 1)/tc; \
      int64_t ra = ti*chunk; \
      int64_t rb = mag_vmin(ra + chunk, rnumel); \
      if (ra >= rb) return MAG_OK; \
      if (plan.red_prod == 1) { \
        for (int64_t i=ra; i < rb; ++i) br[i] = bx[i]; \
        return MAG_OK; \
      } \
      int64_t IN = plan.inner; \
      size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
      float *accf = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)IN*sizeof(float)); \
      if (mag_unlikely(!accf)) return mag_set_error(err, MAG_ERR_OOM, "repeat_back: failed to allocate %" PRIi64 " f32 accumulators.", (int64_t)IN); \
      int64_t ob0 = ra / IN; \
      int64_t ob1 = (rb - 1) / IN; \
      for (int64_t oo=ob0; oo <= ob1; ++oo) { \
        int64_t blk_lo = oo*IN; \
        int64_t c0 = mag_vmax(ra, blk_lo) - blk_lo; \
        int64_t c1 = mag_vmin(rb, blk_lo + IN) - blk_lo; \
        int64_t w = c1 - c0; \
        int64_t x_base = 0; \
        { int64_t tmp = oo; for (int64_t g=plan.nkept-2; g >= 0; --g) { int64_t idx = tmp % plan.kept[g].size; tmp /= plan.kept[g].size; x_base += idx*plan.kept[g].xstride; } } \
        for (int64_t c=0; c < w; ++c) accf[c] = .0f; \
        for (int64_t j=0; j < plan.red_prod; ++j) { \
          int64_t redoff = 0; \
          { int64_t rt = j; for (int64_t g=plan.nred-1; g >= 0; --g) { int64_t idx = rt % plan.red[g].size; rt /= plan.red[g].size; redoff += idx*plan.red[g].xstride; } } \
          const T *restrict xp = bx + x_base + redoff + c0; \
          int64_t c = 0; \
          for (; c + LANES <= w; c += LANES) mag_vf32_storeu(accf+c, mag_vf32_add(mag_vf32_loadu(accf+c), LDV(xp+c))); \
          for (; c < w; ++c) accf[c] += CVT(xp[c]); \
        } \
        T *restrict rp = br + blk_lo + c0; \
        int64_t c = 0; \
        for (; c + LANES <= w; c += LANES) STV(rp+c, mag_vf32_loadu(accf+c)); \
        for (; c < w; ++c) rp[c] = RCVT(accf[c]); \
      } \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return MAG_OK; \
    } \
    if (plan.mode == MAG_RB_INNER_REDUCED) { \
      int64_t IN = plan.inner; \
      int64_t red_outer = plan.red_prod / IN; \
      int64_t chunk = (rnumel + tc - 1)/tc; \
      int64_t ra = ti*chunk; \
      int64_t rb = mag_vmin(ra + chunk, rnumel); \
      for (int64_t o=ra; o < rb; ++o) { \
        int64_t x_base = 0, r_off = 0; \
        { int64_t tmp = o; for (int64_t g=plan.nkept-1; g >= 0; --g) { int64_t idx = tmp % plan.kept[g].size; tmp /= plan.kept[g].size; x_base += idx*plan.kept[g].xstride; r_off += idx*plan.kept[g].rstride; } } \
        mag_vf32_t vacc = mag_vf32_zero(); \
        float sacc = .0f; \
        for (int64_t jo=0; jo < red_outer; ++jo) { \
          int64_t redoff = 0; \
          { int64_t rt = jo; for (int64_t g=plan.nred-2; g >= 0; --g) { int64_t idx = rt % plan.red[g].size; rt /= plan.red[g].size; redoff += idx*plan.red[g].xstride; } } \
          const T *restrict xp = bx + x_base + redoff; \
          int64_t c = 0; \
          for (; c + LANES <= IN; c += LANES) vacc = mag_vf32_add(vacc, LDV(xp+c)); \
          for (; c < IN; ++c) sacc += CVT(xp[c]); \
        } \
        br[r_off] = RCVT(mag_vf32_reduce_add(vacc) + sacc); \
      } \
      return MAG_OK; \
    } \
    { \
      int64_t chunk = (rnumel + tc - 1)/tc; \
      int64_t ra = ti*chunk; \
      int64_t rb = mag_vmin(ra + chunk, rnumel); \
      for (int64_t oi=ra; oi < rb; ++oi) { \
        int64_t r_off = 0, x_base = 0; \
        { int64_t tmp = oi; for (int64_t kd=plan.g_rank-1; kd >= 0; --kd) { int64_t dim = plan.g_rshape[kd]; int64_t ax = tmp % dim; tmp /= dim; r_off += ax*plan.g_rstride[kd]; x_base += ax*plan.g_xkept[kd]; } } \
        float acc = .0f; \
        for (int64_t j=0; j < plan.red_prod; ++j) { \
          int64_t redoff = 0; \
          { int64_t rt = j; for (int64_t g=plan.g_nred-1; g >= 0; --g) { int64_t idx = rt % plan.g_red[g].size; rt /= plan.g_red[g].size; redoff += idx*plan.g_red[g].xstride; } } \
          mag_bnd_chk(bx+x_base+redoff, x->storage->base, x->storage->size); \
          acc += CVT(bx[x_base+redoff]); \
        } \
        mag_bnd_chk(br+r_off, r->storage->base, r->storage->size); \
        br[r_off] = RCVT(acc); \
      } \
      return MAG_OK; \
    } \
  }

mag_gen_stub_repeat_back(float, float32, mag_cvt_nop, mag_cvt_nop, mag_vf32_loadu, mag_vf32_storeu)
mag_gen_stub_repeat_back(mag_float16_t, float16, mag_float16_to_float32, mag_float32_to_float16, mag_vf32_loadu_f16, mag_vf32_storeu_f16)
mag_gen_stub_repeat_back(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_float32_to_bfloat16, mag_vf32_loadu_bf16, mag_vf32_storeu_bf16)
mag_gen_stub_repeat_back(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_float8_e4m3fn)

#undef mag_gen_stub_repeat_back

#define mag_gen_stub_tri_mask(T, TF, S, Z, CMP) \
  static mag_status_t MAG_HOTPROC mag_tri##S##_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    mag_coords_iter_t cr, cx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    int64_t diag = payload->cmd->params->trilu.diag; \
    int64_t rk = r->meta.coords.rank; \
    int64_t cols = r->meta.coords.shape[rk-1]; \
    int64_t rows = r->meta.coords.shape[rk-2]; \
    if (mag_unlikely(!cols || !rows)) return MAG_OK; \
    int64_t nrows = r->meta.numel/cols; \
    int64_t rs = r->meta.coords.strides[rk-1]; \
    int64_t xs = x->meta.coords.strides[x->meta.coords.rank-1]; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (nrows + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, nrows); \
    T zero = (Z); \
    for (int64_t rr=ra; rr < rb; ++rr) { \
      int64_t row = rr % rows; \
      int64_t ri, xi; \
      mag_coords_iter_offset2(&cr, &cx, rr*cols, &ri, &xi); \
      T *pr = br + ri; \
      const T *px = bx + xi; \
      int64_t b0 = mag_vmax((int64_t)0, mag_vmin(cols, (0 CMP 1) ? row+diag+1 : row+diag)); \
      int64_t k0 = (0 CMP 1) ? 0 : b0, k1 = (0 CMP 1) ? b0 : cols; \
      if (rs == 1 && xs == 1) { \
        if (k0 > 0) { for (int64_t c=0; c < k0; ++c) pr[c] = zero; } \
        if (k1 > k0 && pr != px) memcpy(pr+k0, px+k0, (size_t)(k1-k0)*sizeof(T)); \
        for (int64_t c=k1; c < cols; ++c) pr[c] = zero; \
      } else { \
        for (int64_t c=0; c < cols; ++c) pr[c*rs] = c >= k0 && c < k1 ? px[c*xs] : zero; \
      } \
    } \
    return MAG_OK; \
  }

mag_gen_stub_tri_mask(float, float32, l, 0.f, <=)
mag_gen_stub_tri_mask(mag_float16_t, float16, l, MAG_FLOAT16_ZERO, <=)
mag_gen_stub_tri_mask(mag_bfloat16_t, bfloat16, l, MAG_BFLOAT16_ZERO, <=)
mag_gen_stub_tri_mask(mag_float8_e4m3fn_t, float8_e4m3fn, l, MAG_FLOAT8_E4M3FN_ZERO, <=)
mag_gen_stub_tri_mask(uint8_t, uint8, l, 0, <=)
mag_gen_stub_tri_mask(int8_t, int8, l, 0, <=)
mag_gen_stub_tri_mask(uint16_t, uint16, l, 0, <=)
mag_gen_stub_tri_mask(int16_t, int16, l, 0, <=)
mag_gen_stub_tri_mask(uint32_t, uint32, l, 0, <=)
mag_gen_stub_tri_mask(int32_t, int32, l, 0, <=)
mag_gen_stub_tri_mask(uint64_t, uint64, l, 0, <=)
mag_gen_stub_tri_mask(int64_t, int64, l, 0, <=)

mag_gen_stub_tri_mask(float, float32, u, 0.f, >=)
mag_gen_stub_tri_mask(mag_float16_t, float16, u, MAG_FLOAT16_ZERO, >=)
mag_gen_stub_tri_mask(mag_bfloat16_t, bfloat16, u, MAG_BFLOAT16_ZERO, >=)
mag_gen_stub_tri_mask(mag_float8_e4m3fn_t, float8_e4m3fn, u, MAG_FLOAT8_E4M3FN_ZERO, >=)
mag_gen_stub_tri_mask(uint8_t, uint8, u, 0, >=)
mag_gen_stub_tri_mask(int8_t, int8, u, 0, >=)
mag_gen_stub_tri_mask(uint16_t, uint16, u, 0, >=)
mag_gen_stub_tri_mask(int16_t, int16, u, 0, >=)
mag_gen_stub_tri_mask(uint32_t, uint32, u, 0, >=)
mag_gen_stub_tri_mask(int32_t, int32, u, 0, >=)
mag_gen_stub_tri_mask(uint64_t, uint64, u, 0, >=)
mag_gen_stub_tri_mask(int64_t, int64, u, 0, >=)

#undef mag_gen_stub_tri_mask

#define mag_topk_gt(a, b) (((a) != (a)) ? ((b) == (b)) : ((b) == (b) && (a) > (b)))
#define mag_topk_eq(a, b) (((a) != (a)) ? ((b) != (b)) : ((a) == (b)))

static MAG_AINLINE uint64_t mag_topk_key_f32(float f) {
  uint32_t u; memcpy(&u, &f, sizeof(u));
  uint32_t a = 0x7fffffffu&u;
  u = a ? u : 0;
  uint32_t m = (uint32_t)((int32_t)u>>31);
  uint64_t key = (uint64_t)(u^(m|0x80000000u));
  return a > 0x7f800000u ? UINT64_MAX : key;
}
#define mag_topk_key_signed(x) ((uint64_t)(int64_t)(x)^UINT64_C(0x8000000000000000))
#define mag_topk_key_unsigned(x) ((uint64_t)(x))
#define mag_topk_better(ka, ia, kb, ib) ((ka) > (kb) || ((ka) == (kb) && (ia) < (ib)))

typedef struct mag_topk_ent_t { uint64_t key; int64_t idx; } mag_topk_ent_t;

static int mag_topk_ent_cmp(const void *a, const void *b) {
  const mag_topk_ent_t *x = a, *y = b;
  if (x->key != y->key) return x->key > y->key ? -1 : 1;
  return (x->idx > y->idx) - (x->idx < y->idx);
}

static MAG_AINLINE void mag_topk_insert(mag_topk_ent_t *best, int64_t k, int64_t *filled, uint64_t key, int64_t idx) {
  int64_t n = *filled;
  if (n == k) {
    if (!mag_topk_better(key, idx, best[k-1].key, best[k-1].idx)) return;
    n = k-1;
  } else ++*filled;
  int64_t ins = n;
  while (ins > 0 && mag_topk_better(key, idx, best[ins-1].key, best[ins-1].idx)) { best[ins] = best[ins-1]; --ins; }
  best[ins].key = key;
  best[ins].idx = idx;
}

static void mag_topk_select(mag_topk_ent_t *a, int64_t n, int64_t k) {
  int64_t lo = 0, hi = n-1;
  while (hi > lo) {
    int64_t mid = lo + ((hi-lo)>>1);
    mag_topk_ent_t x = a[lo], y = a[mid], z = a[hi], pv;
    if (mag_topk_better(x.key, x.idx, y.key, y.idx)) { mag_topk_ent_t t = x; x = y; y = t; }
    if (mag_topk_better(y.key, y.idx, z.key, z.idx)) { y = z; if (mag_topk_better(y.key, y.idx, x.key, x.idx)) y = x; }
    pv = y;
    int64_t i = lo, j = hi;
    while (i <= j) {
      while (mag_topk_better(a[i].key, a[i].idx, pv.key, pv.idx)) ++i;
      while (mag_topk_better(pv.key, pv.idx, a[j].key, a[j].idx)) --j;
      if (i <= j) { mag_topk_ent_t t = a[i]; a[i] = a[j]; a[j] = t; ++i; --j; }
    }
    if (k-1 <= j) hi = j;
    else if (k-1 >= i) lo = i;
    else return;
  }
}

static void mag_topk_sort(mag_topk_ent_t *a, int64_t n) {
  if (n > 64) { qsort(a, (size_t)n, sizeof(*a), &mag_topk_ent_cmp); return; }
  for (int64_t i=1; i < n; ++i) {
    mag_topk_ent_t v = a[i];
    int64_t j = i;
    while (j > 0 && mag_topk_better(v.key, v.idx, a[j-1].key, a[j-1].idx)) { a[j] = a[j-1]; --j; }
    a[j] = v;
  }
}

static MAG_AINLINE void mag_topk_sift_down(mag_topk_ent_t *h, int64_t n, int64_t i) {
  mag_topk_ent_t v = h[i];
  for (;;) {
    int64_t c = (i<<1)+1;
    if (c >= n) break;
    if (c+1 < n && mag_topk_better(h[c].key, h[c].idx, h[c+1].key, h[c+1].idx)) ++c;
    if (!mag_topk_better(v.key, v.idx, h[c].key, h[c].idx)) break;
    h[i] = h[c];
    i = c;
  }
  h[i] = v;
}

#define MAG_TOPK_INSERT_MAX 16

#define mag_gen_stub_topk(T, TF, KEY) \
  static int64_t mag_topk_scan_##TF(const T *px, int64_t sx, int64_t p0, int64_t p1, int64_t k, bool largest, mag_topk_ent_t *out) { \
    uint64_t inv = largest ? 0 : UINT64_MAX; \
    int64_t n = p1 - p0; \
    if (n <= 0) return 0; \
    if (k > MAG_TOPK_INSERT_MAX && k*8 <= n) { \
      for (int64_t p=p0; p < p0+k; ++p) { out[p-p0].key = KEY(px[p*sx]) ^ inv; out[p-p0].idx = p; } \
      for (int64_t i=k/2-1; i >= 0; --i) mag_topk_sift_down(out, k, i); \
      int64_t p = p0+k; \
      if (sx == 1) { \
        uint64_t kb[256]; \
        for (; p+256 <= p1; p += 256) { \
          uint64_t mx = 0; \
          for (int64_t j=0; j < 256; ++j) { uint64_t key = KEY(px[p+j]) ^ inv; kb[j] = key; mx = key > mx ? key : mx; } \
          if (mag_likely(mx <= out[0].key)) continue; \
          for (int64_t j=0; j < 256; ++j) { \
            if (kb[j] <= out[0].key) continue; \
            out[0].key = kb[j]; out[0].idx = p+j; \
            mag_topk_sift_down(out, k, 0); \
          } \
        } \
      } \
      for (; p < p1; ++p) { \
        uint64_t key = KEY(px[p*sx]) ^ inv; \
        if (key <= out[0].key) continue; \
        out[0].key = key; out[0].idx = p; \
        mag_topk_sift_down(out, k, 0); \
      } \
      mag_topk_sort(out, k); \
      return k; \
    } \
    if (k > MAG_TOPK_INSERT_MAX || k*8 > n) { \
      size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
      mag_topk_ent_t *all = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)n*sizeof(*all)); \
      for (int64_t p=p0; p < p1; ++p) { all[p-p0].key = KEY(px[p*sx])^inv; all[p-p0].idx = p; } \
      int64_t m = mag_vmin(k, n); \
      if (m < n) mag_topk_select(all, n, m); \
      mag_topk_sort(all, m); \
      memcpy(out, all, (size_t)m*sizeof(*all)); \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return m; \
    } \
    int64_t filled = 0; \
    int64_t p = p0; \
    for (; p < p1 && filled < k; ++p) mag_topk_insert(out, k, &filled, KEY(px[p*sx]) ^ inv, p); \
    uint64_t worst = out[k-1].key; \
    if (sx == 1) { \
      uint64_t kb[256]; \
      for (; p+256 <= p1; p += 256) { \
        uint64_t mx = 0; \
        for (int64_t j=0; j < 256; ++j) { uint64_t key = KEY(px[p+j])^inv; kb[j] = key; mx = key > mx ? key : mx; } \
        if (mag_likely(mx <= worst)) continue; \
        for (int64_t j=0; j < 256; ++j) { \
          if (kb[j] <= worst) continue; \
          mag_topk_insert(out, k, &filled, kb[j], p+j); \
          worst = out[k-1].key; \
        } \
      } \
      for (; p < p1; ++p) { \
        uint64_t key = KEY(px[p]) ^ inv; \
        if (mag_likely(key <= worst)) continue; \
        mag_topk_insert(out, k, &filled, key, p); \
        worst = out[k-1].key; \
      } \
    } else { \
      for (; p < p1; ++p) { \
        uint64_t key = KEY(px[p*sx]) ^ inv; \
        if (mag_likely(key <= worst)) continue; \
        mag_topk_insert(out, k, &filled, key, p); \
        worst = out[k-1].key; \
      } \
    } \
    return filled; \
  } \
  static MAG_HOTPROC mag_status_t mag_topk_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_tensor_t *v = payload->cmd->out[0]; \
    mag_tensor_t *idx = payload->cmd->out[1]; \
    int64_t k = payload->cmd->params->topk.k; \
    int64_t dim = payload->cmd->params->topk.dim; \
    bool largest = payload->cmd->params->topk.largest; \
    const int64_t R = x->meta.coords.rank; \
    mag_assert2(R > 0 && dim >= 0 && dim < R); \
    const int64_t dim_size = x->meta.coords.shape[dim]; \
    mag_assert2(k > 0 && k <= dim_size); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    T *bv = (T *)mag_tensor_data_ptr_mut(v); \
    int64_t *bi = (int64_t *)mag_tensor_data_ptr_mut(idx); \
    const int64_t tc = payload->thread_num; \
    const int64_t ti = payload->thread_idx; \
    const int64_t outer_count = x->meta.numel / dim_size; \
    if (outer_count <= 0) return MAG_OK; \
    const int64_t sx = x->meta.coords.strides[dim]; \
    const int64_t sv = v->meta.coords.strides[dim]; \
    const int64_t si = idx->meta.coords.strides[dim]; \
    int64_t oshape[MAG_MAX_DIMS], oxs[MAG_MAX_DIMS], ovs[MAG_MAX_DIMS], ois[MAG_MAX_DIMS]; \
    int64_t orank = 0; \
    for (int64_t d=0; d < R; ++d) { \
      if (d == dim) continue; \
      oshape[orank] = x->meta.coords.shape[d]; \
      oxs[orank] = x->meta.coords.strides[d]; \
      ovs[orank] = v->meta.coords.strides[d]; \
      ois[orank] = idx->meta.coords.strides[d]; \
      ++orank; \
    } \
    size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
    mag_topk_ent_t *best = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)k*sizeof(*best)); \
    if (mag_unlikely(!best)) return mag_set_error(err, MAG_ERR_OOM, "topk: failed to allocate scratch buffer for k=%" PRIi64 ".", k); \
    if (outer_count == 1 && tc > 1 && (size_t)tc*(size_t)k*sizeof(mag_topk_ent_t) + (size_t)tc*sizeof(int64_t) <= MAG_CPU_OP_SCRATCH_SIZE) { \
      int64_t ch = (dim_size + tc - 1)/tc; \
      int64_t p0 = mag_vmin(ti*ch, dim_size), p1 = mag_vmin(p0 + ch, dim_size); \
      mag_topk_ent_t *parts = (mag_topk_ent_t *)payload->tile_sched->scratch; \
      int64_t *counts = (int64_t *)(parts + tc*k); \
      counts[ti] = mag_topk_scan_##TF(bx, sx, p0, p1, k, largest, parts + ti*k); \
      if (mag_atomic64_fetch_add(&payload->tile_sched->arrive, 1, MAG_MO_ACQ_REL) == tc-1) { \
        int64_t filled = 0; \
        for (int64_t t=0; t < tc; ++t) \
          for (int64_t j=0; j < counts[t]; ++j) mag_topk_insert(best, k, &filled, parts[t*k+j].key, parts[t*k+j].idx); \
        for (int64_t r=0; r < filled; ++r) { bv[r*sv] = bx[best[r].idx*sx]; bi[r*si] = best[r].idx; } \
      } \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return MAG_OK; \
    } \
    const int64_t chunk = (outer_count + tc - 1)/tc; \
    const int64_t oa = ti*chunk; \
    const int64_t ob = mag_vmin(oa + chunk, outer_count); \
    for (int64_t row=oa; row < ob; ++row) { \
      int64_t rtmp = row, offx = 0, offv = 0, offi = 0; \
      for (int64_t t=orank-1; t >= 0; --t) { \
        int64_t c = rtmp % oshape[t]; \
        rtmp /= oshape[t]; \
        offx += c*oxs[t]; offv += c*ovs[t]; offi += c*ois[t]; \
      } \
      const T *px = bx + offx; \
      int64_t filled = mag_topk_scan_##TF(px, sx, 0, dim_size, k, largest, best); \
      for (int64_t r=0; r < filled; ++r) { bv[offv + r*sv] = px[best[r].idx*sx]; bi[offi + r*si] = best[r].idx; } \
    } \
    mag_scratch_arena_reset(&mag_tls_arena, mark); \
    return MAG_OK; \
  }

static MAG_AINLINE uint64_t mag_topk_key_h16(uint16_t b, uint16_t inf_bits) {
  uint32_t a = b & 0x7fffu;
  uint32_t u = a ? b : 0;
  uint32_t m = (0x8000u&u) ? 0xffffu : 0;
  uint64_t key = (uint64_t)((u^(m|0x8000u))&0xffffu);
  return a > inf_bits ? UINT64_MAX : key;
}
#define mag_topk_key_f16(x) mag_topk_key_h16((x).bits, 0x7c00)
#define mag_topk_key_bf16(x) mag_topk_key_h16((x).bits, 0x7f80)
#define mag_topk_key_f8(x) mag_topk_key_f32(mag_float8_e4m3fn_to_float32(x))
mag_gen_stub_topk(float, float32, mag_topk_key_f32)
mag_gen_stub_topk(mag_float16_t, float16, mag_topk_key_f16)
mag_gen_stub_topk(mag_bfloat16_t, bfloat16, mag_topk_key_bf16)
mag_gen_stub_topk(mag_float8_e4m3fn_t, float8_e4m3fn, mag_topk_key_f8)
mag_gen_stub_topk(uint8_t, uint8, mag_topk_key_unsigned)
mag_gen_stub_topk(int8_t, int8, mag_topk_key_signed)
mag_gen_stub_topk(uint16_t, uint16, mag_topk_key_unsigned)
mag_gen_stub_topk(int16_t, int16, mag_topk_key_signed)
mag_gen_stub_topk(uint32_t, uint32, mag_topk_key_unsigned)
mag_gen_stub_topk(int32_t, int32, mag_topk_key_signed)
mag_gen_stub_topk(uint64_t, uint64, mag_topk_key_unsigned)
mag_gen_stub_topk(int64_t, int64, mag_topk_key_signed)

#undef mag_gen_stub_topk

static MAG_AINLINE uint32_t mag_sort_key_f32(float f) {
  uint32_t u; memcpy(&u, &f, sizeof(u));
  uint32_t a = u & 0x7fffffffu;
  u = a ? u : 0;
  uint32_t m = (uint32_t)((int32_t)u >> 31);
  uint32_t key = u^(m|0x80000000u);
  return a > 0x7f800000u ? 0xffffffffu : key;
}
static MAG_AINLINE uint32_t mag_sort_key_h16(uint16_t b, uint16_t inf_bits) {
  uint32_t a = b & 0x7fffu;
  uint32_t u = a ? b : 0;
  uint32_t m = (u & 0x8000u) ? 0xffffu : 0;
  uint32_t key = (u^(m|0x8000u)) & 0xffffu;
  return a > inf_bits ? 0xffffu : key;
}
#define mag_sort_key_f32x(x) mag_sort_key_f32(x)
#define mag_sort_key_f16(x) mag_sort_key_h16((x).bits, 0x7c00)
#define mag_sort_key_bf16(x) mag_sort_key_h16((x).bits, 0x7f80)
#define mag_sort_key_f8(x) mag_sort_key_f32(mag_float8_e4m3fn_to_float32(x))
#define mag_sort_key_u(x) (x)
#define mag_sort_key_s8(x) ((uint32_t)(uint8_t)((uint8_t)(x) ^ 0x80u))
#define mag_sort_key_s16(x) ((uint32_t)(uint16_t)((uint16_t)(x) ^ 0x8000u))
#define mag_sort_key_s32(x) ((uint32_t)(x) ^ 0x80000000u)
#define mag_sort_key_s64(x) ((uint64_t)(x) ^ UINT64_C(0x8000000000000000))

#define mag_gen_stub_sort(T, TF, KT, KEY, KBITS) \
  static MAG_HOTPROC mag_status_t mag_sort_impl_##TF(mag_error_t *err, const mag_kernel_payload_t *payload, bool with_values) { \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_tensor_t *v = with_values ? payload->cmd->out[0] : NULL; \
    mag_tensor_t *idx = payload->cmd->out[with_values ? 1 : 0]; \
    int64_t dim = payload->cmd->params->sort.dim; \
    bool desc = payload->cmd->params->sort.descending; \
    int64_t R = x->meta.coords.rank; \
    mag_assert2(R > 0 && dim >= 0 && dim < R); \
    if (x->meta.numel == 0) return MAG_OK; \
    int64_t n = x->meta.coords.shape[dim]; \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    T *bv = v ? (T *)mag_tensor_data_ptr_mut(v) : NULL; \
    int64_t *bi = (int64_t *)mag_tensor_data_ptr_mut(idx); \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t outer_count = x->meta.numel / n; \
    int64_t sx = x->meta.coords.strides[dim]; \
    int64_t svd = v ? v->meta.coords.strides[dim] : 0; \
    int64_t sid = idx->meta.coords.strides[dim]; \
    int64_t oshape[MAG_MAX_DIMS], oxs[MAG_MAX_DIMS], ovs[MAG_MAX_DIMS], ois[MAG_MAX_DIMS]; \
    int64_t orank = 0; \
    for (int64_t d=0; d < R; ++d) { \
      if (d == dim) continue; \
      oshape[orank] = x->meta.coords.shape[d]; \
      oxs[orank] = x->meta.coords.strides[d]; \
      ovs[orank] = v ? v->meta.coords.strides[d] : 0; \
      ois[orank] = idx->meta.coords.strides[d]; \
      ++orank; \
    } \
    int64_t chunk = (outer_count + tc - 1)/tc; \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa + chunk, outer_count); \
    if (oa >= ob) return MAG_OK; \
    size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
    size_t k_nb = mag_align_up((size_t)n*sizeof(KT), MAG_MM_SCRATCH_ALIGN); \
    size_t p_nb = mag_align_up((size_t)n*sizeof(int64_t), MAG_MM_SCRATCH_ALIGN); \
    uint8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, 2*k_nb + 2*p_nb); \
    if (mag_unlikely(!blk)) { \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return mag_set_error(err, MAG_ERR_OOM, "sort: failed to allocate scratch buffer for n=%" PRIi64 ".", n); \
    } \
    const KT inv = desc ? (KT)((KBITS) >= 64 ? ~UINT64_C(0) : ((UINT64_C(1) << ((KBITS) & 63)) - 1)) : (KT)0; \
    enum { npass = (KBITS)/8 }; \
    for (int64_t row=oa; row < ob; ++row) { \
      int64_t rtmp = row, offx = 0, offv = 0, offi = 0; \
      for (int64_t t=orank-1; t >= 0; --t) { \
        int64_t c = rtmp % oshape[t]; \
        rtmp /= oshape[t]; \
        offx += c*oxs[t]; offv += c*ovs[t]; offi += c*ois[t]; \
      } \
      const T *px = bx + offx; \
      KT *k0 = (KT *)blk, *k1 = (KT *)(blk + k_nb); \
      int64_t *p0 = (int64_t *)(blk + 2*k_nb), *p1 = (int64_t *)(blk + 2*k_nb + p_nb); \
      uint32_t hist[npass][256]; \
      memset(hist, 0, sizeof(hist)); \
      for (int64_t i=0; i < n; ++i) { \
        KT key = (KT)(KEY(px[i*sx])) ^ inv; \
        k0[i] = key; \
        p0[i] = i; \
        for (int ps=0; ps < npass; ++ps) ++hist[ps][(key >> (8*ps)) & 0xff]; \
      } \
      for (int ps=0; ps < npass; ++ps) { \
        uint32_t *h = hist[ps]; \
        bool trivial = false; \
        for (int b=0; b < 256; ++b) if (h[b] == (uint32_t)n) { trivial = true; break; } \
        if (trivial) continue; \
        uint32_t off = 0; \
        for (int b=0; b < 256; ++b) { uint32_t c = h[b]; h[b] = off; off += c; } \
        int sh = 8*ps; \
        for (int64_t i=0; i < n; ++i) { \
          KT key = k0[i]; \
          uint32_t pos = h[(key >> sh) & 0xff]++; \
          k1[pos] = key; \
          p1[pos] = p0[i]; \
        } \
        KT *kt = k0; k0 = k1; k1 = kt; \
        int64_t *pt = p0; p0 = p1; p1 = pt; \
      } \
      int64_t *pi = bi + offi; \
      if (sid == 1) memcpy(pi, p0, (size_t)n*sizeof(int64_t)); \
      else for (int64_t r=0; r < n; ++r) pi[r*sid] = p0[r]; \
      if (bv) { \
        T *pv = bv + offv; \
        for (int64_t r=0; r < n; ++r) pv[r*svd] = px[p0[r]*sx]; \
      } \
    } \
    mag_scratch_arena_reset(&mag_tls_arena, mark); \
    return MAG_OK; \
  } \
  static MAG_HOTPROC mag_status_t mag_sort_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    return mag_sort_impl_##TF(err, payload, true); \
  } \
  static MAG_HOTPROC mag_status_t mag_argsort_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    return mag_sort_impl_##TF(err, payload, false); \
  }

mag_gen_stub_sort(float, float32, uint32_t, mag_sort_key_f32x, 32)
mag_gen_stub_sort(mag_float16_t, float16, uint32_t, mag_sort_key_f16, 16)
mag_gen_stub_sort(mag_bfloat16_t, bfloat16, uint32_t, mag_sort_key_bf16, 16)
mag_gen_stub_sort(mag_float8_e4m3fn_t, float8_e4m3fn, uint32_t, mag_sort_key_f8, 32)
mag_gen_stub_sort(uint8_t, uint8, uint32_t, mag_sort_key_u, 8)
mag_gen_stub_sort(int8_t, int8, uint32_t, mag_sort_key_s8, 8)
mag_gen_stub_sort(uint16_t, uint16, uint32_t, mag_sort_key_u, 16)
mag_gen_stub_sort(int16_t, int16, uint32_t, mag_sort_key_s16, 16)
mag_gen_stub_sort(uint32_t, uint32, uint32_t, mag_sort_key_u, 32)
mag_gen_stub_sort(int32_t, int32, uint32_t, mag_sort_key_s32, 32)
mag_gen_stub_sort(uint64_t, uint64, uint64_t, mag_sort_key_u, 64)
mag_gen_stub_sort(int64_t, int64, uint64_t, mag_sort_key_s64, 64)

#undef mag_gen_stub_sort

#define mag_gen_stub_bincount(T, TF, CVT_IN, CVT_OUT) \
  static MAG_HOTPROC mag_status_t mag_bincount_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *w = payload->cmd->num_in > 1 ? payload->cmd->in[1] : NULL; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_assert2(x->meta.dtype == MAG_DTYPE_INT64); \
    mag_assert2(x->meta.coords.rank == 1 && r->meta.coords.rank == 1); \
    mag_assert2(!w || (w->meta.coords.rank == 1 && w->meta.numel == x->meta.numel && w->meta.dtype == r->meta.dtype)); \
    mag_assert2(mag_tensor_is_contiguous(r)); \
    const int64_t n = x->meta.numel; \
    const int64_t bins = r->meta.numel; \
    const int64_t *bx = (const int64_t *)mag_tensor_data_ptr(x); \
    const T *bw = w ? (const T *)mag_tensor_data_ptr(w) : NULL; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const int64_t sx = x->meta.coords.strides[0]; \
    const int64_t sw = w ? w->meta.coords.strides[0] : 0; \
    const int64_t tc = payload->thread_num, ti = payload->thread_idx; \
    if (!bw && tc > 1 && (size_t)tc*sizeof(void *) <= MAG_CPU_OP_SCRATCH_SIZE) { \
      size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
      int64_t *h = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)bins*sizeof(int64_t)); \
      int64_t **hs = (int64_t **)payload->tile_sched->scratch; \
      hs[ti] = h; \
      mag_status_t st = MAG_OK; \
      if (h) { \
        memset(h, 0, (size_t)bins*sizeof(int64_t)); \
        int64_t ch = (n + tc - 1)/tc; \
        int64_t a = mag_vmin(ti*ch, n), b = mag_vmin(a + ch, n); \
        for (int64_t i=a; i < b; ++i) { \
          int64_t bin = bx[i*sx]; \
          if (mag_unlikely(bin < 0 || bin >= bins)) { st = mag_set_error(err, MAG_ERR_PARAM, "bincount: value %" PRIi64 " at index %" PRIi64 " is out of range for %" PRIi64 " bins.", bin, i, bins); break; } \
          ++h[bin]; \
        } \
      } \
      mag_tile_sched_barrier_n(payload->tile_sched, tc, 1); \
      bool all = true; \
      for (int64_t t=0; t < tc; ++t) all &= hs[t] != NULL; \
      if (all) { \
        int64_t bch = (bins + tc - 1)/tc; \
        int64_t ba = mag_vmin(ti*bch, bins), bb = mag_vmin(ba + bch, bins); \
        for (int64_t bin=ba; bin < bb; ++bin) { \
          int64_t c = 0; \
          for (int64_t t=0; t < tc; ++t) c += hs[t][bin]; \
          br[bin] = CVT_OUT(CVT_IN(br[bin]) + c); \
        } \
      } \
      mag_tile_sched_barrier_n(payload->tile_sched, tc, 2); \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      if (!all) return mag_set_error(err, MAG_ERR_OOM, "bincount: failed to allocate scratch histogram."); \
      return st; \
    } \
    if (ti != 0) return MAG_OK; \
    for (int64_t i=0; i < n; ++i) { \
      mag_bnd_chk(bx + i*sx, x->storage->base, x->storage->size); \
      const int64_t bin = bx[i*sx]; \
      if (mag_unlikely(bin < 0 || bin >= bins)) \
        return mag_set_error(err, MAG_ERR_PARAM, "bincount: value %" PRIi64 " at index %" PRIi64 " is out of range for %" PRIi64 " bins.", bin, i, bins); \
      if (bw) { \
        mag_bnd_chk(bw + i*sw, w->storage->base, w->storage->size); \
        br[bin] = CVT_OUT(CVT_IN(br[bin]) + CVT_IN(bw[i*sw])); \
      } else { \
        br[bin] = CVT_OUT(CVT_IN(br[bin]) + 1); \
      } \
    } \
    return MAG_OK; \
  }

mag_gen_stub_bincount(int64_t, int64, mag_cvt_nop, mag_cvt_nop)
mag_gen_stub_bincount(float, float32, mag_cvt_nop, mag_cvt_nop)
mag_gen_stub_bincount(mag_float16_t, float16, mag_float16_to_float32, mag_float32_to_float16)
mag_gen_stub_bincount(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_float32_to_bfloat16)
mag_gen_stub_bincount(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn)

#undef mag_gen_stub_bincount

#define mag_nonzero_pred_arith(v) ((v) != 0)
#define mag_nonzero_pred_bits16(v) (((v).bits & 0x7fff) != 0)
#define mag_nonzero_pred_bits8(v) (((v).bits & 0x7f) != 0)

#define mag_gen_stub_nonzero(T, TF, IS_NZ) \
  static MAG_HOTPROC mag_status_t mag_nonzero_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64 && mag_tensor_is_contiguous(r)); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t *br = (int64_t *)mag_tensor_data_ptr_mut(r); \
    const int64_t total = x->meta.numel; \
    const int64_t rank = x->meta.coords.rank; \
    const bool count_only = payload->cmd->params->nonzero.count_only; \
    int64_t tc = payload->thread_num, ti = payload->thread_idx; \
    if (mag_tensor_is_contiguous(x) && (size_t)tc*sizeof(int64_t) <= MAG_CPU_OP_SCRATCH_SIZE) { \
      int64_t ch = (total + tc - 1)/tc; \
      int64_t a = mag_vmin(ti*ch, total), b = mag_vmin(a + ch, total); \
      int64_t n = 0; \
      for (int64_t i=a; i < b; ++i) n += IS_NZ(bx[i]) != 0; \
      int64_t *slots = (int64_t *)payload->tile_sched->scratch; \
      slots[ti] = n; \
      if (count_only) { \
        if (tc > 1 && mag_atomic64_fetch_add(&payload->tile_sched->arrive, 1, MAG_MO_ACQ_REL) != tc-1) return MAG_OK; \
        int64_t tot = 0; \
        for (int64_t t=0; t < tc; ++t) tot += slots[t]; \
        *br = tot; \
        return MAG_OK; \
      } \
      mag_tile_sched_barrier_once(payload->tile_sched, tc); \
      int64_t pos = 0; \
      for (int64_t t=0; t < ti; ++t) pos += slots[t]; \
      const int64_t cap = r->meta.coords.shape[0]; \
      if (a >= b || pos >= cap) return MAG_OK; \
      int64_t idx[MAG_MAX_DIMS] = {0}; \
      { int64_t tmp = a; for (int64_t k=rank-1; k >= 0; --k) { idx[k] = tmp % x->meta.coords.shape[k]; tmp /= x->meta.coords.shape[k]; } } \
      if (rank == 1) { \
        for (int64_t i=a; i < b && pos < cap; ++i) if (IS_NZ(bx[i])) br[pos++] = i; \
        return MAG_OK; \
      } \
      for (int64_t i=a; i < b && pos < cap; ++i) { \
        if (IS_NZ(bx[i])) { \
          int64_t *row = br + pos*rank; \
          for (int64_t k=0; k < rank; ++k) row[k] = idx[k]; \
          ++pos; \
        } \
        for (int64_t k=rank-1; k >= 0; --k) { if (++idx[k] < x->meta.coords.shape[k]) break; idx[k] = 0; } \
      } \
      return MAG_OK; \
    } \
    if (ti != 0) return MAG_OK; \
    mag_coords_iter_t cx; \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    const int64_t cap = count_only ? INT64_MAX : r->meta.coords.shape[0]; \
    int64_t idx[MAG_MAX_DIMS] = {0}; \
    int64_t off = 0; \
    int64_t n = 0; \
    for (int64_t i=0; i < total && n < cap; ++i) { \
      mag_bnd_chk(bx+off, x->storage->base, x->storage->size); \
      if (IS_NZ(bx[off])) { \
        if (!count_only) { \
          int64_t *row = br + n*rank; \
          for (int64_t k=0; k < rank; ++k) row[k] = idx[k]; \
        } \
        ++n; \
      } \
      for (int64_t k=rank-1; k >= 0; --k) { \
        if (++idx[k] < cx.shape[k]) { \
          off += cx.strides[k]; \
          break; \
        } \
        idx[k] = 0; \
        off -= (cx.shape[k]-1)*cx.strides[k]; \
      } \
    } \
    if (count_only) *br = n; \
    return MAG_OK; \
  }

mag_gen_stub_nonzero(float, float32, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(mag_float16_t, float16, mag_nonzero_pred_bits16)
mag_gen_stub_nonzero(mag_bfloat16_t, bfloat16, mag_nonzero_pred_bits16)
mag_gen_stub_nonzero(mag_float8_e4m3fn_t, float8_e4m3fn, mag_nonzero_pred_bits8)
mag_gen_stub_nonzero(uint8_t, uint8, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(int8_t, int8, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(uint16_t, uint16, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(int16_t, int16, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(uint32_t, uint32, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(int32_t, int32, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(uint64_t, uint64, mag_nonzero_pred_arith)
mag_gen_stub_nonzero(int64_t, int64, mag_nonzero_pred_arith)

#undef mag_gen_stub_nonzero
#undef mag_nonzero_pred_arith
#undef mag_nonzero_pred_bits16
#undef mag_nonzero_pred_bits8
#undef MAG_SORT_RUN
#undef mag_sort_never_nan

#define mag_gen_stub_where(T, TF, U) \
  static mag_status_t MAG_HOTPROC mag_where_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *cond = payload->cmd->in[0]; \
    const mag_tensor_t *x = payload->cmd->in[1]; \
    const mag_tensor_t *y = payload->cmd->in[2]; \
    mag_assert2(cond->meta.dtype == MAG_DTYPE_BOOLEAN); \
    U *br = (U *)mag_tensor_data_ptr_mut(r); \
    const uint8_t *bc = (const uint8_t *)mag_tensor_data_ptr(cond); \
    const U *bx = (const U *)mag_tensor_data_ptr(x); \
    const U *by = (const U *)mag_tensor_data_ptr(y); \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t total = r->meta.numel; \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, cond, x, y}, 4)) { \
      for (int64_t i=ra; i < rb; ++i) br[i] = bc[i] ? bx[i] : by[i]; \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, cond, x, y)) { \
      bool cc = plan.flags & MAG_VAX_CX, cx = plan.flags & MAG_VAX_CY, cy = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, cb, xb, yb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &cb, &xb, &yb); \
        const uint8_t *pc = bc + cb + (cc ? 0 : j); \
        const U *px = bx + xb + (cx ? 0 : j); \
        const U *py = by + yb + (cy ? 0 : j); \
        U *pr = br + rbo + j; \
        if (cc) { \
          const U *src = *pc ? px : py; \
          bool csrc = *pc ? cx : cy; \
          if (csrc) { U v = *src; for (int64_t t=0; t < run; ++t) pr[t] = v; } \
          else memcpy(pr, src, (size_t)run*sizeof(U)); \
        } else if (!cx && !cy) { \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? px[t] : py[t]; \
        } else if (cx && cy) { \
          U vx = *px, vy = *py; \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? vx : vy; \
        } else if (cx) { \
          U vx = *px; \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? vx : py[t]; \
        } else { \
          U vy = *py; \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? px[t] : vy; \
        } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cc, cx, cy; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cc, &cond->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cy, &y->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, ci, xi, yi; \
      mag_coords_iter_offset4(&cr, &cc, &cx, &cy, i, &ri, &ci, &xi, &yi); \
      mag_bnd_chk(bc+ci, cond->storage->base, cond->storage->size); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      mag_bnd_chk(by+yi, y->storage->base, y->storage->size); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = bc[ci] ? bx[xi] : by[yi]; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_where(float, float32, uint32_t)
mag_gen_stub_where(mag_float16_t, float16, uint16_t)
mag_gen_stub_where(mag_bfloat16_t, bfloat16, uint16_t)
mag_gen_stub_where(mag_float8_e4m3fn_t, float8_e4m3fn, uint8_t)
mag_gen_stub_where(uint8_t, uint8, uint8_t)
mag_gen_stub_where(int8_t, int8, uint8_t)
mag_gen_stub_where(uint16_t, uint16, uint16_t)
mag_gen_stub_where(int16_t, int16, uint16_t)
mag_gen_stub_where(uint32_t, uint32, uint32_t)
mag_gen_stub_where(int32_t, int32, uint32_t)
mag_gen_stub_where(uint64_t, uint64, uint64_t)
mag_gen_stub_where(int64_t, int64, uint64_t)

#undef mag_gen_stub_where

static MAG_AINLINE float mag_fn_clamp_f32(float v, float lo, float hi) {
  float o = (v < lo ? lo : v) > hi ? hi : (v < lo ? lo : v);
  if (lo != lo || hi != hi) o = lo != lo ? lo : hi;
  return o;
}

static MAG_AINLINE mag_vf32_t mag_vec_clamp_f32(mag_vf32_t v, mag_vf32_t lo, mag_vf32_t hi) {
  mag_vf32_t a = mag_vf32_blend(mag_vf32_cmplt(v, lo), lo, v);
  mag_vf32_t o = mag_vf32_blend(mag_vf32_cmpgt(a, hi), hi, a);
  o = mag_vf32_blend(mag_vf32_cmpne(hi, hi), hi, o);
  return mag_vf32_blend(mag_vf32_cmpne(lo, lo), lo, o);
}

#define mag_gen_stub_clamp_cvt(T, TF, CVT, FROMF32, LOAD, STORE) \
  static mag_status_t MAG_HOTPROC mag_clamp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mn = payload->cmd->in[1]; \
    const mag_tensor_t *mx = payload->cmd->in[2]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *bmn = (const T *)mag_tensor_data_ptr(mn); \
    const T *bmx = (const T *)mag_tensor_data_ptr(mx); \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t total = r->meta.numel; \
    int64_t chunk = (total + tc - 1) / tc; \
    int64_t ra = ti * chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, x, mn, mx}, 4)) { \
      int64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) STORE(br+i, mag_vec_clamp_f32(LOAD(bx+i), LOAD(bmn+i), LOAD(bmx+i))); \
      for (; i < rb; ++i) br[i] = FROMF32(mag_fn_clamp_f32(CVT(bx[i]), CVT(bmn[i]), CVT(bmx[i]))); \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, x, mn, mx)) { \
      bool cx = plan.flags & MAG_VAX_CX, cl = plan.flags & MAG_VAX_CY, ch = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, xb, lb, hb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &xb, &lb, &hb); \
        const T *px = bx + xb + (cx ? 0 : j); \
        const T *pl = bmn + lb + (cl ? 0 : j); \
        const T *ph = bmx + hb + (ch ? 0 : j); \
        T *pr = br + rbo + j; \
        float fx = CVT(*px), fl = CVT(*pl), fh = CVT(*ph); \
        mag_vf32_t vx = mag_vf32_splat(fx), vl = mag_vf32_splat(fl), vh = mag_vf32_splat(fh); \
        int64_t t = 0; \
        if (cx && cl && ch) { \
          T v = FROMF32(mag_fn_clamp_f32(fx, fl, fh)); \
          for (; t < run; ++t) pr[t] = v; \
        } else { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_clamp_f32(cx ? vx : LOAD(px+t), cl ? vl : LOAD(pl+t), ch ? vh : LOAD(ph+t))); \
          for (; t < run; ++t) \
            pr[t] = FROMF32(mag_fn_clamp_f32(cx ? fx : CVT(px[t]), cl ? fl : CVT(pl[t]), ch ? fh : CVT(ph[t]))); \
        } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cx, cmn, cmx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cmn, &mn->meta.coords); \
    mag_coords_iter_init(&cmx, &mx->meta.coords); \
    for (int64_t i = ra; i < rb; ++i) { \
      int64_t ri, xi, mni, mxi; \
      mag_coords_iter_offset4(&cr, &cx, &cmn, &cmx, i, &ri, &xi, &mni, &mxi); \
      br[ri] = FROMF32(mag_fn_clamp_f32(CVT(bx[xi]), CVT(bmn[mni]), CVT(bmx[mxi]))); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_clamp_cvt(float, float32, mag_cvt_nop, mag_cvt_nop, mag_vf32_loadu, mag_vf32_storeu)
mag_gen_stub_clamp_cvt(mag_float16_t, float16, mag_float16_to_float32, mag_float32_to_float16, mag_vf32_loadu_f16, mag_vf32_storeu_f16)
mag_gen_stub_clamp_cvt(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_float32_to_bfloat16, mag_vf32_loadu_bf16, mag_vf32_storeu_bf16)
mag_gen_stub_clamp_cvt(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_float8_e4m3fn)

#undef mag_gen_stub_clamp_cvt

#define mag_gen_stub_clamp_ord(T, TF) \
  static mag_status_t MAG_HOTPROC mag_clamp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mn = payload->cmd->in[1]; \
    const mag_tensor_t *mx = payload->cmd->in[2]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *bmn = (const T *)mag_tensor_data_ptr(mn); \
    const T *bmx = (const T *)mag_tensor_data_ptr(mx); \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t total = r->meta.numel; \
    int64_t chunk = (total + tc - 1) / tc; \
    int64_t ra = ti * chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, x, mn, mx}, 4)) { \
      for (int64_t i=ra; i < rb; ++i) { T v = bx[i], lo = bmn[i], hi = bmx[i]; v = v < lo ? lo : v; br[i] = v > hi ? hi : v; } \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, x, mn, mx)) { \
      bool cx = plan.flags & MAG_VAX_CX, cl = plan.flags & MAG_VAX_CY, ch = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, xb, lb, hb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &xb, &lb, &hb); \
        const T *px = bx + xb + (cx ? 0 : j); \
        const T *pl = bmn + lb + (cl ? 0 : j); \
        const T *ph = bmx + hb + (ch ? 0 : j); \
        T *pr = br + rbo + j; \
        if (!cx && cl && ch) { \
          T lo = *pl, hi = *ph; \
          for (int64_t t=0; t < run; ++t) { T v = px[t]; v = v < lo ? lo : v; pr[t] = v > hi ? hi : v; } \
        } else { \
          for (int64_t t=0; t < run; ++t) { T v = px[cx ? 0 : t], lo = pl[cl ? 0 : t], hi = ph[ch ? 0 : t]; v = v < lo ? lo : v; pr[t] = v > hi ? hi : v; } \
        } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cx, cmn, cmx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cmn, &mn->meta.coords); \
    mag_coords_iter_init(&cmx, &mx->meta.coords); \
    for (int64_t i = ra; i < rb; ++i) { \
      int64_t ri, xi, mni, mxi; \
      mag_coords_iter_offset4(&cr, &cx, &cmn, &cmx, i, &ri, &xi, &mni, &mxi); \
      T v = bx[xi]; \
      T lo = bmn[mni]; \
      T hi = bmx[mxi]; \
      br[ri] = (v < lo ? lo : v) > hi ? hi : (v < lo ? lo : v); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_clamp_ord(uint8_t, uint8)
mag_gen_stub_clamp_ord(int8_t, int8)
mag_gen_stub_clamp_ord(uint16_t, uint16)
mag_gen_stub_clamp_ord(int16_t, int16)
mag_gen_stub_clamp_ord(uint32_t, uint32)
mag_gen_stub_clamp_ord(int32_t, int32)
mag_gen_stub_clamp_ord(uint64_t, uint64)
mag_gen_stub_clamp_ord(int64_t, int64)

static MAG_AINLINE float mag_fn_lerp_f32(float s, float e, float w) {
  float d = e - s;
  return fabsf(w) < .5f ? s + w*d : e - d*(1.f - w);
}

static MAG_AINLINE mag_vf32_t mag_vec_lerp_f32(mag_vf32_t s, mag_vf32_t e, mag_vf32_t w) {
  mag_vf32_t d = mag_vf32_sub(e, s);
  mag_vf32_t lo = mag_vf32_fmadd(w, d, s);
  mag_vf32_t hi = mag_vf32_fnmadd(d, mag_vf32_sub(mag_vf32_splat(1.f), w), e);
  return mag_vf32_blend(mag_vf32_cmplt(mag_vf32_abs(w), mag_vf32_splat(.5f)), lo, hi);
}

static MAG_AINLINE mag_vf32_t mag_vec_lerp_uniform_f32(mag_vf32_t s, mag_vf32_t e, mag_vf32_t w, mag_vf32_t omw, bool small) {
  mag_vf32_t d = mag_vf32_sub(e, s);
  return small ? mag_vf32_fmadd(w, d, s) : mag_vf32_fnmadd(d, omw, e);
}

#define mag_gen_stub_lerp(T, TF, CVT, FROMF32, LOAD, STORE) \
  static mag_status_t MAG_HOTPROC mag_lerp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *s = payload->cmd->in[0]; \
    const mag_tensor_t *e = payload->cmd->in[1]; \
    const mag_tensor_t *w = payload->cmd->in[2]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bs = (const T *)mag_tensor_data_ptr(s); \
    const T *be = (const T *)mag_tensor_data_ptr(e); \
    const T *bw = (const T *)mag_tensor_data_ptr(w); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, s, e, w}, 4)) { \
      int64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) \
        STORE(br+i, mag_vec_lerp_f32(LOAD(bs+i), LOAD(be+i), LOAD(bw+i))); \
      for (; i < rb; ++i) br[i] = FROMF32(mag_fn_lerp_f32(CVT(bs[i]), CVT(be[i]), CVT(bw[i]))); \
      return MAG_OK; \
    } \
    if (w->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r, s, e}, 3)) { \
      float ws = CVT(*bw); \
      bool small = fabsf(ws) < .5f; \
      mag_vf32_t vw = mag_vf32_splat(ws); \
      mag_vf32_t vomw = mag_vf32_splat(1.f - ws); \
      int64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) \
        STORE(br+i, mag_vec_lerp_uniform_f32(LOAD(bs+i), LOAD(be+i), vw, vomw, small)); \
      for (; i < rb; ++i) br[i] = FROMF32(mag_fn_lerp_f32(CVT(bs[i]), CVT(be[i]), ws)); \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, s, e, w)) { \
      bool cs = plan.flags & MAG_VAX_CX, ce = plan.flags & MAG_VAX_CY, cw = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, sb, eb, wb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &sb, &eb, &wb); \
        const T *ps = bs + sb + (cs ? 0 : j); \
        const T *pe = be + eb + (ce ? 0 : j); \
        const T *pw = bw + wb + (cw ? 0 : j); \
        T *pr = br + rbo + j; \
        float fs = CVT(*ps), fe = CVT(*pe), fw = CVT(*pw); \
        mag_vf32_t vs = mag_vf32_splat(fs), ve = mag_vf32_splat(fe), vw = mag_vf32_splat(fw); \
        int64_t t = 0; \
        if (cs && ce && cw) { \
          T v = FROMF32(mag_fn_lerp_f32(fs, fe, fw)); \
          for (; t < run; ++t) pr[t] = v; \
        } else if (!cs && !ce && !cw) { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_lerp_f32(LOAD(ps+t), LOAD(pe+t), LOAD(pw+t))); \
        } else if (cw) { \
          bool small = fabsf(fw) < .5f; \
          mag_vf32_t vomw = mag_vf32_splat(1.f - fw); \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_lerp_uniform_f32(cs ? vs : LOAD(ps+t), ce ? ve : LOAD(pe+t), vw, vomw, small)); \
        } else { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_lerp_f32(cs ? vs : LOAD(ps+t), ce ? ve : LOAD(pe+t), LOAD(pw+t))); \
        } \
        for (; t < run; ++t) \
          pr[t] = FROMF32(mag_fn_lerp_f32(cs ? fs : CVT(ps[t]), ce ? fe : CVT(pe[t]), cw ? fw : CVT(pw[t]))); \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cs_, ce_, cw_; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cs_, &s->meta.coords); \
    mag_coords_iter_init(&ce_, &e->meta.coords); \
    mag_coords_iter_init(&cw_, &w->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, si, ei, wi; \
      mag_coords_iter_offset4(&cr, &cs_, &ce_, &cw_, i, &ri, &si, &ei, &wi); \
      br[ri] = FROMF32(mag_fn_lerp_f32(CVT(bs[si]), CVT(be[ei]), CVT(bw[wi]))); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_lerp(float, float32, mag_cvt_nop, mag_cvt_nop, mag_vf32_loadu_f32, mag_vf32_storeu_f32)
mag_gen_stub_lerp(mag_float16_t, float16, mag_float16_to_float32, mag_float32_to_float16, mag_vf32_loadu_f16, mag_vf32_storeu_f16)
mag_gen_stub_lerp(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_float32_to_bfloat16, mag_vf32_loadu_bf16, mag_vf32_storeu_bf16)
mag_gen_stub_lerp(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_float8_e4m3fn)

#undef mag_gen_stub_lerp

typedef struct mag_discrete_sample_pair_t {
  float score;
  int64_t idx;
} mag_discrete_sample_pair_t;

static int mag_discrete_sample_pair_cmp(const void *a, const void *b) {
  const mag_discrete_sample_pair_t *A = a;
  const mag_discrete_sample_pair_t *B = b;
  return A->score < B->score ? 1 : A->score > B->score ? -1 : 0;
}

#define mag_gen_stub_multinomial(T, TF, CVT) \
  static mag_status_t MAG_HOTPROC mag_multinomial_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64); \
    int64_t *br = (int64_t *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t num_samples = payload->cmd->params->multinomial.samples; \
    mag_philox4x32_stream_t *rng = payload->prng; \
    int64_t K = x->meta.coords.shape[x->meta.coords.rank-1]; \
    if (mag_unlikely(K <= 0)) return MAG_OK; \
    int64_t B = x->meta.numel / K; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (B + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, B); \
    for (int64_t b=ra; b < rb; ++b) { \
      const T *w = bx + b*K; \
      int64_t *o = br + b*num_samples; \
      float sumw = .0f; \
      int64_t nnz = 0; \
      for (int64_t i=0; i < K; ++i) { \
        float wi = CVT(w[i]); \
        if (!isfinite(wi) || wi <= .0f) wi = .0f; \
        sumw += wi; \
        if (wi > .0f) ++nnz; \
      } \
      if (!(sumw > .0f) || nnz == 0) { \
        for (int64_t s=0; s < num_samples; ++s) o[s] = -1; \
        continue; \
      } \
      if (payload->cmd->params->multinomial.replacement) { \
        size_t cmark = mag_scratch_arena_mark(&mag_tls_arena); \
        double *cdf = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)K*sizeof(*cdf)); \
        if (mag_unlikely(!cdf)) \
          return mag_set_error(err, MAG_ERR_OOM, "multinomial: failed to allocate scratch buffer for %" PRIi64 " entries.", K); \
        double acc = 0.0; \
        int64_t last = 0; \
        for (int64_t i=0; i < K; ++i) { \
          float wi = CVT(w[i]); \
          if (isfinite(wi) && wi > .0f) { acc += wi; last = i; } \
          cdf[i] = acc; \
        } \
        for (int64_t s=0; s < num_samples; ++s) { \
          double u = (double)mag_philox4x32_next_float32(rng)*acc; \
          int64_t lo = 0, hi = K-1; \
          while (lo < hi) { int64_t mid = lo + ((hi-lo)>>1); if (cdf[mid] > u) hi = mid; else lo = mid+1; } \
          o[s] = cdf[lo] > u ? lo : last; \
        } \
        mag_scratch_arena_reset(&mag_tls_arena, cmark); \
        continue; \
      } \
      int64_t k = num_samples; \
      if (k > nnz) k = nnz; \
      if (mag_unlikely(k <= 0)) { \
        for (int64_t s=0; s < num_samples; ++s) o[s] = -1; \
        continue; \
      } \
      if (k <= 64) { /* Gumbel top-k: same draws as below, SIMD logs in blocks, keep only the k best scores */ \
        mag_discrete_sample_pair_t best[64]; \
        int64_t nb = 0; \
        float bw[256], bu[256], bs[256]; \
        int64_t bi[256]; \
        for (int64_t i0=0; i0 < K; ) { \
          int64_t cnt = 0; \
          for (; i0 < K && cnt < 256; ++i0) { \
            float wi = CVT(w[i0]); \
            if (mag_unlikely(!isfinite(wi) || wi <= .0f)) continue; \
            bw[cnt] = wi; bu[cnt] = mag_philox4x32_next_float32(rng); bi[cnt] = i0; ++cnt; \
          } \
          int64_t j = 0; \
          for (; j+MAG_VF32_LANES <= cnt; j += MAG_VF32_LANES) { \
            mag_vf32_t g = mag_vf32_log(mag_vf32_sub(mag_vf32_zero(), mag_vf32_log(mag_vf32_loadu(bu+j)))); \
            mag_vf32_storeu(bs+j, mag_vf32_sub(mag_vf32_log(mag_vf32_loadu(bw+j)), g)); \
          } \
          for (; j < cnt; ++j) bs[j] = logf(bw[j]) - logf(-logf(bu[j])); \
          for (j=0; j < cnt; ++j) { \
            float sc = bs[j]; \
            if (nb == k && !(sc > best[k-1].score)) continue; /* equal score: keep the earlier index */ \
            int64_t ins = nb < k ? nb++ : k-1; \
            while (ins > 0 && best[ins-1].score < sc) { best[ins] = best[ins-1]; --ins; } \
            best[ins].score = sc; best[ins].idx = bi[j]; \
          } \
        } \
        for (int64_t s2=0; s2 < k; ++s2) o[s2] = best[s2].idx; \
        for (int64_t s2=k; s2 < num_samples; ++s2) o[s2] = -1; \
        continue; \
      } \
      size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
      mag_discrete_sample_pair_t *arr = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)nnz*sizeof(*arr)); \
      if (mag_unlikely(!arr)) \
        return mag_set_error(err, MAG_ERR_OOM, "multinomial: failed to allocate scratch buffer for %" PRIi64 " entries.", (int64_t)nnz); \
      int64_t m=0; \
      for (int64_t i=0; i < K; ++i) { \
        float wi = CVT(w[i]); \
        if (mag_unlikely(!isfinite(wi) || wi <= .0f)) continue; \
        float u = mag_philox4x32_next_float32(rng); \
        float g = -logf(-logf(u)); \
        arr[m].score = logf(wi) + g; \
        arr[m].idx = i; \
        ++m; \
      } \
      qsort(arr, (size_t)m, sizeof(*arr), mag_discrete_sample_pair_cmp); \
      for (int64_t s=0; s < k; ++s) o[s] = arr[s].idx; \
      for (int64_t s=k; s < num_samples; ++s) o[s] = -1; \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_multinomial(float, float32, mag_cvt_nop)
mag_gen_stub_multinomial(mag_float16_t, float16, mag_float16_to_float32)
mag_gen_stub_multinomial(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32)
mag_gen_stub_multinomial(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32)

#undef mag_gen_stub_multinomial

static int64_t mag_pad_reflect_index(int64_t i, int64_t size) {
  if (size <= 1) return 0;
  int64_t period = 2*(size - 1);
  i %= period;
  if (i < 0) i += period;
  if (i >= size) i = period - i;
  return i;
}

static int64_t mag_pad_replicate_index(int64_t i, int64_t size) {
  if (size <= 0) return 0;
  if (i < 0) return 0;
  if (i >= size) return size - 1;
  return i;
}

static int64_t mag_pad_circular_index(int64_t i, int64_t size) {
  if (size <= 0) return 0;
  i %= size;
  if (i < 0) i += size;
  return i;
}

static int64_t mag_pad_map_index(int64_t i, int64_t size, mag_pad_mode_t mode) {
  switch (mode) {
    case MAG_PAD_MODE_REFLECT: return mag_pad_reflect_index(i, size);
    case MAG_PAD_MODE_REPLICATE: return mag_pad_replicate_index(i, size);
    case MAG_PAD_MODE_CIRCULAR: return mag_pad_circular_index(i, size);
    default: mag_panic("pad: invalid mode %d.", (int)mode);
  }
}

#define mag_gen_stub_pad(T, TF, CVT) \
  static MAG_HOTPROC mag_status_t mag_pad_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T fill = (CVT(payload->cmd->params->pad.value)); \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t R = payload->cmd->params->pad.rank; \
    mag_pad_mode_t mode = payload->cmd->params->pad.mode; \
    const int64_t *pre = payload->cmd->params->pad.pre_pad; \
    const int64_t *in_shape = x->meta.coords.shape; \
    const int64_t *in_stride = x->meta.coords.strides; \
    const int64_t *out_shape = r->meta.coords.shape; \
    if (mag_unlikely(!r->meta.numel)) return MAG_OK; \
    if (R == 0) { if (payload->thread_idx == 0) *br = *bx; return MAG_OK; } \
    int64_t ocols = out_shape[R-1], icols = in_shape[R-1], p0 = pre[R-1]; \
    int64_t rs = r->meta.coords.strides[R-1], xs = in_stride[R-1]; \
    int64_t nrows = r->meta.numel/ocols; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (nrows + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, nrows); \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    int64_t c0 = mag_vmax((int64_t)0, mag_vmin(ocols, p0)); \
    int64_t c1 = mag_vmax(c0, mag_vmin(ocols, p0 + icols)); \
    for (int64_t rr=ra; rr < rb; ++rr) { \
      T *pr = br + mag_coords_iter_to_offset(&cr, rr*ocols); \
      int64_t tmp = rr, xo = 0; \
      bool outside = false; \
      for (int64_t d=R-2; d >= 0; --d) { \
        int64_t oc = tmp % out_shape[d]; \
        tmp /= out_shape[d]; \
        int64_t ic = oc - pre[d]; \
        if (mode == MAG_PAD_MODE_CONSTANT) { if (ic < 0 || ic >= in_shape[d]) { outside = true; break; } } \
        else ic = mag_pad_map_index(ic, in_shape[d], mode); \
        xo += ic*in_stride[d]; \
      } \
      if (outside || (mode == MAG_PAD_MODE_CONSTANT && c0 == c1)) { \
        for (int64_t c=0; c < ocols; ++c) pr[c*rs] = fill; \
        continue; \
      } \
      const T *px = bx + xo; \
      if (mode == MAG_PAD_MODE_CONSTANT) { \
        if (rs == 1) { \
          for (int64_t c=0; c < c0; ++c) pr[c] = fill; \
          if (xs == 1) memcpy(pr+c0, px+(c0-p0), (size_t)(c1-c0)*sizeof(T)); \
          else for (int64_t c=c0; c < c1; ++c) pr[c] = px[(c-p0)*xs]; \
          for (int64_t c=c1; c < ocols; ++c) pr[c] = fill; \
        } else { \
          for (int64_t c=0; c < ocols; ++c) pr[c*rs] = c >= c0 && c < c1 ? px[(c-p0)*xs] : fill; \
        } \
      } else { \
        for (int64_t c=0; c < ocols; ++c) { \
          int64_t ic = c - p0; \
          if (ic < 0 || ic >= icols) ic = mag_pad_map_index(ic, icols, mode); \
          pr[c*rs] = px[ic*xs]; \
        } \
      } \
    } \
    return MAG_OK; \
  }

mag_gen_stub_pad(float, float32, mag_scalar_to_float32)
mag_gen_stub_pad(mag_float16_t, float16, mag_scalar_to_float16)
mag_gen_stub_pad(mag_bfloat16_t, bfloat16, mag_scalar_to_bfloat16)
mag_gen_stub_pad(mag_float8_e4m3fn_t, float8_e4m3fn, mag_scalar_to_float8_e4m3fn)
mag_gen_stub_pad(uint8_t, uint8, mag_scalar_to_uint8)
mag_gen_stub_pad(int8_t, int8, mag_scalar_to_int8)
mag_gen_stub_pad(uint16_t, uint16, mag_scalar_to_uint16)
mag_gen_stub_pad(int16_t, int16, mag_scalar_to_int16)
mag_gen_stub_pad(uint32_t, uint32, mag_scalar_to_uint32)
mag_gen_stub_pad(int32_t, int32, mag_scalar_to_int32)
mag_gen_stub_pad(uint64_t, uint64, mag_scalar_to_uint64)
mag_gen_stub_pad(int64_t, int64, mag_scalar_to_int64)

#undef mag_gen_stub_pad
