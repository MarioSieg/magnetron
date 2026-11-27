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

static MAG_AINLINE int64_t mag_repeat_in_elem_offset(
  int64_t flat_out,
  const mag_op_params_t *plan,
  const mag_coords_t *in_coords
) {
  int64_t tmp = flat_out;
  int64_t off = 0;
  for (int64_t d = plan->repeat.rank - 1; d >= 0; --d) {
    int64_t oc = tmp % plan->repeat.out_shape[d];
    tmp /= plan->repeat.out_shape[d];
    int64_t ic = oc % plan->repeat.in_shape[d];
    int64_t id = d - (plan->repeat.rank - plan->repeat.in_rank);
    if (id >= 0)
      off += ic * in_coords->strides[id];
  }
  return off;
}

#define mag_gen_stub_repeat(T, TF) \
  static MAG_HOTPROC mag_status_t mag_repeat_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const mag_op_params_t *pp = payload->cmd->params; \
    int64_t total = r->meta.numel; \
    if (mag_unlikely(total == 0)) return MAG_OK; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t rank = pp->repeat.rank; \
    int64_t lead = rank - pp->repeat.in_rank; \
    if (mag_tensor_is_contiguous(r) && rank > 0) { \
      int64_t inner_out = pp->repeat.out_shape[rank-1]; \
      int64_t inner_in = rank-1 >= lead ? pp->repeat.in_shape[rank-1] : 1; \
      int64_t inner_st = rank-1 >= lead ? x->meta.coords.strides[rank-1-lead] : 0; \
      int64_t rows = total/inner_out; \
      int64_t chunk = (rows + tc - 1)/tc; \
      int64_t ra = ti*chunk; \
      int64_t rb = mag_vmin(ra + chunk, rows); \
      if (ra >= rb) return MAG_OK; \
      int64_t oc[MAG_MAX_DIMS]; \
      int64_t ic[MAG_MAX_DIMS]; \
      int64_t xoff = 0; \
      { \
        int64_t tmp = ra; \
        for (int64_t d=rank-2; d >= 0; --d) { \
          oc[d] = tmp % pp->repeat.out_shape[d]; \
          tmp /= pp->repeat.out_shape[d]; \
          ic[d] = d >= lead ? oc[d] % pp->repeat.in_shape[d] : 0; \
          if (d >= lead) xoff += ic[d]*x->meta.coords.strides[d-lead]; \
        } \
      } \
      for (int64_t row=ra; row < rb; ++row) { \
        T *dst = br + row*inner_out; \
        const T *src = bx + xoff; \
        if (inner_in == 1) { \
          T v = *src; \
          for (int64_t j=0; j < inner_out; ++j) dst[j] = v; \
        } else if (inner_st == 1) { \
          for (int64_t j=0; j < inner_out; j += inner_in) memcpy(dst + j, src, (size_t)inner_in*sizeof(T)); \
        } else { \
          for (int64_t j=0; j < inner_out; j += inner_in) \
            for (int64_t k=0; k < inner_in; ++k) dst[j+k] = src[k*inner_st]; \
        } \
        for (int64_t d=rank-2; d >= 0; --d) { \
          int64_t st = d >= lead ? x->meta.coords.strides[d-lead] : 0; \
          int64_t ins = d >= lead ? pp->repeat.in_shape[d] : 1; \
          if (++oc[d] < pp->repeat.out_shape[d]) { \
            if (++ic[d] < ins) xoff += st; \
            else { ic[d] = 0; xoff -= st*(ins-1); } \
            break; \
          } \
          oc[d] = 0; \
          xoff -= st*ic[d]; \
          ic[d] = 0; \
        } \
      } \
      return MAG_OK; \
    } \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri = mag_coords_iter_to_offset(&cr, i); \
      int64_t xi = mag_repeat_in_elem_offset(i, pp, &x->meta.coords); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      br[ri] = bx[xi]; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_repeat(float, float32)
mag_gen_stub_repeat(mag_float16_t, float16)
mag_gen_stub_repeat(mag_bfloat16_t, bfloat16)
mag_gen_stub_repeat(mag_float8_e4m3fn_t, float8_e4m3fn)
mag_gen_stub_repeat(uint8_t, uint8)
mag_gen_stub_repeat(int8_t, int8)
mag_gen_stub_repeat(uint16_t, uint16)
mag_gen_stub_repeat(int16_t, int16)
mag_gen_stub_repeat(uint32_t, uint32)
mag_gen_stub_repeat(int32_t, int32)
mag_gen_stub_repeat(uint64_t, uint64)
mag_gen_stub_repeat(int64_t, int64)

#undef mag_gen_stub_repeat

#define mag_gen_stub_repeat_interleave(T, TF) \
  static MAG_HOTPROC mag_status_t mag_repeat_interleave_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    mag_assert2(mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(x)); \
    if (payload->cmd->params->repeat_interleave.flatten) { \
      int64_t n = x->meta.numel; \
      mag_assert2(payload->cmd->params->repeat_interleave.count_len == 1 || payload->cmd->params->repeat_interleave.count_len == n); \
      int64_t out_i = 0; \
      for (int64_t i=0; i < n; ++i) { \
        int64_t rep = payload->cmd->params->repeat_interleave.count_len == 1 ? payload->cmd->params->repeat_interleave.counts[0] : payload->cmd->params->repeat_interleave.counts[i]; \
        mag_assert2(rep >= 0); \
        for (int64_t k=0; k < rep; ++k) { \
          mag_bnd_chk(br+out_i, r->storage->base, r->storage->size); \
          mag_bnd_chk(bx+i, x->storage->base, x->storage->size); \
          br[out_i++] = bx[i]; \
        } \
      } \
      mag_assert2(out_i == r->meta.numel); \
      return MAG_OK; \
    } \
    int64_t dim = payload->cmd->params->repeat_interleave.dim; \
    int64_t R = x->meta.coords.rank; \
    int64_t inner_block = 1; \
    for (int64_t d = dim+1; d < R; ++d) inner_block *= x->meta.coords.shape[d]; \
    int64_t outer_count = 1; \
    for (int64_t d=0; d < dim; ++d) outer_count *= x->meta.coords.shape[d]; \
    int64_t axis_len = x->meta.coords.shape[dim]; \
    mag_assert2(payload->cmd->params->repeat_interleave.count_len == 1 || payload->cmd->params->repeat_interleave.count_len == axis_len); \
    int64_t mult[MAG_MAX_DIMS]; \
    for (int64_t d = 0; d < dim; ++d) { \
      int64_t m = 1; \
      for (int64_t k = d + 1; k < dim; ++k) m *= x->meta.coords.shape[k]; \
      mult[d] = m; \
    } \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (outer_count + tc - 1)/tc; \
    int64_t oa = ti*chunk; \
    int64_t ob = mag_vmin(oa + chunk, outer_count); \
    for (int64_t p=oa; p < ob; ++p) { \
      int64_t idx_prefix[MAG_MAX_DIMS]; \
      int64_t rtmp = p; \
      for (int64_t d = 0; d < dim; ++d) { \
        int64_t q = !mult[d] ? 0 : rtmp/mult[d]; \
        if (mult[d] != 0) rtmp = rtmp%mult[d]; \
        idx_prefix[d] = q; \
      } \
      int64_t moff = 0; \
      for (int64_t d=0; d < dim; ++d) moff += idx_prefix[d]*r->meta.coords.strides[d]; \
      int64_t smoff = 0; \
      for (int64_t d=0; d < dim; ++d) smoff += idx_prefix[d]*x->meta.coords.strides[d]; \
      int64_t cur = 0; \
      for (int64_t a=0; a < axis_len; ++a) { \
        int64_t rep = payload->cmd->params->repeat_interleave.count_len == 1 ? payload->cmd->params->repeat_interleave.counts[0] : payload->cmd->params->repeat_interleave.counts[a]; \
        mag_assert2(rep >= 0); \
        int64_t oel = moff + cur*r->meta.coords.strides[dim]; \
        int64_t sel = smoff + a*x->meta.coords.strides[dim]; \
        const T *restrict src_ptr = bx + sel; \
        T *restrict dst_ptr = br + oel; \
        if (rep) {\
          mag_bnd_chk(bx + sel, x->storage->base, x->storage->size); \
          mag_bnd_chk(br + oel, r->storage->base, r->storage->size); \
        } \
        for (int64_t k=0; k < rep; ++k) { \
          mag_bnd_chk(dst_ptr + k*inner_block, r->storage->base, r->storage->size); \
          memcpy(dst_ptr + k*inner_block, src_ptr, (size_t)inner_block*sizeof(T)); \
        } \
        cur += rep; \
      } \
    } \
    return MAG_OK; \
  }

mag_gen_stub_repeat_interleave(float, float32)
mag_gen_stub_repeat_interleave(mag_float16_t, float16)
mag_gen_stub_repeat_interleave(mag_bfloat16_t, bfloat16)
mag_gen_stub_repeat_interleave(mag_float8_e4m3fn_t, float8_e4m3fn)
mag_gen_stub_repeat_interleave(uint8_t, uint8)
mag_gen_stub_repeat_interleave(int8_t, int8)
mag_gen_stub_repeat_interleave(uint16_t, uint16)
mag_gen_stub_repeat_interleave(int16_t, int16)
mag_gen_stub_repeat_interleave(uint32_t, uint32)
mag_gen_stub_repeat_interleave(int32_t, int32)
mag_gen_stub_repeat_interleave(uint64_t, uint64)
mag_gen_stub_repeat_interleave(int64_t, int64)

#undef mag_gen_stub_repeat_interleave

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
