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

static MAG_AINLINE mag_i64_t mag_repeat_in_elem_offset(
  mag_i64_t flat_out,
  const mag_op_params_t *plan,
  const mag_coords_t *in_coords
) {
  mag_i64_t tmp = flat_out;
  mag_i64_t off = 0;
  for (mag_i64_t d = plan->repeat.rank - 1; d >= 0; --d) {
    mag_i64_t oc = tmp % plan->repeat.out_shape[d];
    tmp /= plan->repeat.out_shape[d];
    mag_i64_t ic = oc % plan->repeat.in_shape[d];
    mag_i64_t id = d - (plan->repeat.rank - plan->repeat.in_rank);
    if (id >= 0)
      off += ic * in_coords->strides[id];
  }
  return off;
}

#define mag_gen_stub_repeat(TF) \
  static MAG_HOTPROC mag_status_t mag_repeat_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_op_params_t *pp = payload->cmd->params; \
    mag_i64_t total = r->meta.numel; \
    if (mag_unlikely(total == 0)) return MAG_OK; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t rank = pp->repeat.rank; \
    mag_i64_t lead = rank - pp->repeat.in_rank; \
    if (mag_tensor_is_contiguous(r) && rank > 0) { \
      mag_i64_t inner_out = pp->repeat.out_shape[rank-1]; \
      mag_i64_t inner_in = rank-1 >= lead ? pp->repeat.in_shape[rank-1] : 1; \
      mag_i64_t inner_st = rank-1 >= lead ? x->meta.coords.strides[rank-1-lead] : 0; \
      mag_i64_t rows = total/inner_out; \
      mag_i64_t chunk = (rows + tc - 1)/tc; \
      mag_i64_t ra = ti*chunk; \
      mag_i64_t rb = mag_vmin(ra + chunk, rows); \
      if (ra >= rb) return MAG_OK; \
      mag_i64_t oc[MAG_MAX_DIMS]; \
      mag_i64_t ic[MAG_MAX_DIMS]; \
      mag_i64_t xoff = 0; \
      { \
        mag_i64_t tmp = ra; \
        for (mag_i64_t d=rank-2; d >= 0; --d) { \
          oc[d] = tmp % pp->repeat.out_shape[d]; \
          tmp /= pp->repeat.out_shape[d]; \
          ic[d] = d >= lead ? oc[d] % pp->repeat.in_shape[d] : 0; \
          if (d >= lead) xoff += ic[d]*x->meta.coords.strides[d-lead]; \
        } \
      } \
      for (mag_i64_t row=ra; row < rb; ++row) { \
        mag_T(TF) *dst = br + row*inner_out; \
        const mag_T(TF) *src = bx + xoff; \
        if (inner_in == 1) { \
          mag_T(TF) v = *src; \
          for (mag_i64_t j=0; j < inner_out; ++j) dst[j] = v; \
        } else if (inner_st == 1) { \
          for (mag_i64_t j=0; j < inner_out; j += inner_in) memcpy(dst + j, src, (size_t)inner_in*sizeof(mag_T(TF))); \
        } else { \
          for (mag_i64_t j=0; j < inner_out; j += inner_in) \
            for (mag_i64_t k=0; k < inner_in; ++k) dst[j+k] = src[k*inner_st]; \
        } \
        for (mag_i64_t d=rank-2; d >= 0; --d) { \
          mag_i64_t st = d >= lead ? x->meta.coords.strides[d-lead] : 0; \
          mag_i64_t ins = d >= lead ? pp->repeat.in_shape[d] : 1; \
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
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, total, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, "repeat", r, NULL, 0, MAG_DENSE_ITER_ROWS_ONLY, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      mag_T(TF) *pr = (mag_T(TF) *)di.ptr[0]; \
      for (mag_i64_t t=0; t < di.n; ++t) { \
        mag_i64_t xi = mag_repeat_in_elem_offset(di.start+t, pp, &x->meta.coords); \
        mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
        pr[t] = bx[xi]; \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_repeat)

#undef mag_gen_stub_repeat

#define mag_gen_stub_repeat_interleave(TF) \
  static MAG_HOTPROC mag_status_t mag_repeat_interleave_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_assert2(mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(x)); \
    if (payload->cmd->params->repeat_interleave.flatten) { \
      mag_i64_t n = x->meta.numel; \
      mag_assert2(payload->cmd->params->repeat_interleave.count_len == 1 || payload->cmd->params->repeat_interleave.count_len == n); \
      mag_i64_t out_i = 0; \
      for (mag_i64_t i=0; i < n; ++i) { \
        mag_i64_t rep = payload->cmd->params->repeat_interleave.count_len == 1 ? payload->cmd->params->repeat_interleave.counts[0] : payload->cmd->params->repeat_interleave.counts[i]; \
        mag_assert2(rep >= 0); \
        for (mag_i64_t k=0; k < rep; ++k) { \
          mag_bnd_chk(br+out_i, r->storage->base, r->storage->size); \
          mag_bnd_chk(bx+i, x->storage->base, x->storage->size); \
          br[out_i++] = bx[i]; \
        } \
      } \
      mag_assert2(out_i == r->meta.numel); \
      return MAG_OK; \
    } \
    mag_i64_t dim = payload->cmd->params->repeat_interleave.dim; \
    mag_i64_t R = x->meta.coords.rank; \
    mag_i64_t inner_block = 1; \
    for (mag_i64_t d = dim+1; d < R; ++d) inner_block *= x->meta.coords.shape[d]; \
    mag_i64_t outer_count = 1; \
    for (mag_i64_t d=0; d < dim; ++d) outer_count *= x->meta.coords.shape[d]; \
    mag_i64_t axis_len = x->meta.coords.shape[dim]; \
    mag_assert2(payload->cmd->params->repeat_interleave.count_len == 1 || payload->cmd->params->repeat_interleave.count_len == axis_len); \
    mag_i64_t mult[MAG_MAX_DIMS]; \
    for (mag_i64_t d = 0; d < dim; ++d) { \
      mag_i64_t m = 1; \
      for (mag_i64_t k = d + 1; k < dim; ++k) m *= x->meta.coords.shape[k]; \
      mult[d] = m; \
    } \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (outer_count + tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, outer_count); \
    for (mag_i64_t p=oa; p < ob; ++p) { \
      mag_i64_t idx_prefix[MAG_MAX_DIMS]; \
      mag_i64_t rtmp = p; \
      for (mag_i64_t d = 0; d < dim; ++d) { \
        mag_i64_t q = !mult[d] ? 0 : rtmp/mult[d]; \
        if (mult[d] != 0) rtmp = rtmp%mult[d]; \
        idx_prefix[d] = q; \
      } \
      mag_i64_t moff = 0; \
      for (mag_i64_t d=0; d < dim; ++d) moff += idx_prefix[d]*r->meta.coords.strides[d]; \
      mag_i64_t smoff = 0; \
      for (mag_i64_t d=0; d < dim; ++d) smoff += idx_prefix[d]*x->meta.coords.strides[d]; \
      mag_i64_t cur = 0; \
      for (mag_i64_t a=0; a < axis_len; ++a) { \
        mag_i64_t rep = payload->cmd->params->repeat_interleave.count_len == 1 ? payload->cmd->params->repeat_interleave.counts[0] : payload->cmd->params->repeat_interleave.counts[a]; \
        mag_assert2(rep >= 0); \
        mag_i64_t oel = moff + cur*r->meta.coords.strides[dim]; \
        mag_i64_t sel = smoff + a*x->meta.coords.strides[dim]; \
        const mag_T(TF) *restrict src_ptr = bx + sel; \
        mag_T(TF) *restrict dst_ptr = br + oel; \
        if (rep) {\
          mag_bnd_chk(bx + sel, x->storage->base, x->storage->size); \
          mag_bnd_chk(br + oel, r->storage->base, r->storage->size); \
        } \
        for (mag_i64_t k=0; k < rep; ++k) { \
          mag_bnd_chk(dst_ptr + k*inner_block, r->storage->base, r->storage->size); \
          memcpy(dst_ptr + k*inner_block, src_ptr, (size_t)inner_block*sizeof(mag_T(TF))); \
        } \
        cur += rep; \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_repeat_interleave)

#undef mag_gen_stub_repeat_interleave

typedef struct mag_rb_group_t {
  mag_i64_t size;
  mag_i64_t xstride;
  mag_i64_t rstride;
} mag_rb_group_t;

typedef enum mag_rb_mode_t {
  MAG_RB_GENERAL = 0,
  MAG_RB_INNER_KEPT,
  MAG_RB_INNER_REDUCED
} mag_rb_mode_t;

typedef struct mag_rb_plan_t {
  mag_rb_mode_t mode;
  mag_i64_t red_prod;
  mag_i64_t inner;
  mag_rb_group_t kept[MAG_MAX_DIMS];
  mag_i64_t nkept;
  mag_rb_group_t red[MAG_MAX_DIMS];
  mag_i64_t nred;
  mag_i64_t g_rank;
  mag_i64_t g_rshape[MAG_MAX_DIMS];
  mag_i64_t g_rstride[MAG_MAX_DIMS];
  mag_i64_t g_xkept[MAG_MAX_DIMS];
  mag_rb_group_t g_red[MAG_MAX_DIMS];
  mag_i64_t g_nred;
} mag_rb_plan_t;

static void mag_rb_build_plan(mag_rb_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x) {
  mag_i64_t rr = r->meta.coords.rank;
  mag_i64_t rx = x->meta.coords.rank;
  const mag_i64_t *rd = r->meta.coords.shape;
  const mag_i64_t *rs = r->meta.coords.strides;
  const mag_i64_t *xd = x->meta.coords.shape;
  const mag_i64_t *xs = x->meta.coords.strides;
  mag_i64_t delta = rx - rr;
  p->g_rank = rr;
  for (mag_i64_t kd=0; kd < rr; ++kd) {
    p->g_rshape[kd] = rd[kd];
    p->g_rstride[kd] = rs[kd];
    p->g_xkept[kd] = (rd[kd] > 1) ? xs[kd+delta] : 0;
  }
  p->g_nred = 0;
  mag_i64_t red_prod = 1;
  for (mag_i64_t k=0; k < rx; ++k) {
    mag_i64_t kd = k - delta;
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
  mag_i64_t gsize[MAG_MAX_DIMS];
  bool gkept[MAG_MAX_DIMS];
  mag_i64_t ng = 0;
  for (mag_i64_t k=0; k < rx; ++k) {
    mag_i64_t kd = k - delta;
    bool kept = (kd >= 0) && (rd[kd] > 1);
    mag_i64_t sz = xd[k];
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
  mag_i64_t gxstride[MAG_MAX_DIMS];
  gxstride[ng-1] = 1;
  for (mag_i64_t j=ng-2; j >= 0; --j) gxstride[j] = gxstride[j+1]*gsize[j+1];
  mag_i64_t grstride[MAG_MAX_DIMS];
  mag_i64_t racc = 1;
  for (mag_i64_t j=ng-1; j >= 0; --j) {
    if (gkept[j]) { grstride[j] = racc; racc *= gsize[j]; }
    else grstride[j] = 0;
  }
  p->nkept = 0; p->nred = 0;
  for (mag_i64_t j=0; j < ng; ++j) {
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
  mag_i64_t rp = 1;
  for (mag_i64_t j=0; j < p->nred; ++j) rp *= p->red[j].size;
  p->red_prod = rp;
  if (gkept[ng-1]) { p->mode = MAG_RB_INNER_KEPT; p->inner = p->kept[p->nkept-1].size; }
  else { p->mode = MAG_RB_INNER_REDUCED; p->inner = p->red[p->nred-1].size; }
}

#define mag_gen_stub_repeat_back(TF) \
  static mag_status_t MAG_HOTPROC mag_repeat_back_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t rnumel = r->meta.numel; \
    if (mag_unlikely(rnumel == 0)) return MAG_OK; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    const mag_i64_t LANES = MAG_VF32_LANES; \
    mag_rb_plan_t plan; \
    mag_rb_build_plan(&plan, r, x); \
    if (plan.mode == MAG_RB_INNER_KEPT) { \
      mag_i64_t chunk = (rnumel + tc - 1)/tc; \
      mag_i64_t ra = ti*chunk; \
      mag_i64_t rb = mag_vmin(ra + chunk, rnumel); \
      if (ra >= rb) return MAG_OK; \
      if (plan.red_prod == 1) { \
        for (mag_i64_t i=ra; i < rb; ++i) br[i] = bx[i]; \
        return MAG_OK; \
      } \
      mag_i64_t IN = plan.inner; \
      size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
      mag_f32_t *accf = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)IN*sizeof(mag_f32_t)); \
      if (mag_unlikely(!accf)) return mag_set_error(err, MAG_ERR_OOM, "repeat_back: failed to allocate %" PRIi64 " f32 accumulators.", (mag_i64_t)IN); \
      mag_i64_t ob0 = ra / IN; \
      mag_i64_t ob1 = (rb - 1) / IN; \
      for (mag_i64_t oo=ob0; oo <= ob1; ++oo) { \
        mag_i64_t blk_lo = oo*IN; \
        mag_i64_t c0 = mag_vmax(ra, blk_lo) - blk_lo; \
        mag_i64_t c1 = mag_vmin(rb, blk_lo + IN) - blk_lo; \
        mag_i64_t w = c1 - c0; \
        mag_i64_t x_base = 0; \
        { mag_i64_t tmp = oo; for (mag_i64_t g=plan.nkept-2; g >= 0; --g) { mag_i64_t idx = tmp % plan.kept[g].size; tmp /= plan.kept[g].size; x_base += idx*plan.kept[g].xstride; } } \
        for (mag_i64_t c=0; c < w; ++c) accf[c] = .0f; \
        for (mag_i64_t j=0; j < plan.red_prod; ++j) { \
          mag_i64_t redoff = 0; \
          { mag_i64_t rt = j; for (mag_i64_t g=plan.nred-1; g >= 0; --g) { mag_i64_t idx = rt % plan.red[g].size; rt /= plan.red[g].size; redoff += idx*plan.red[g].xstride; } } \
          const mag_T(TF) *restrict xp = bx + x_base + redoff + c0; \
          mag_i64_t c = 0; \
          for (; c + LANES <= w; c += LANES) mag_vf32_storeu(accf+c, mag_vf32_add(mag_vf32_loadu(accf+c), mag_vf32_loadu_##TF(xp+c))); \
          for (; c < w; ++c) accf[c] += mag_##TF##_to_f32(xp[c]); \
        } \
        mag_T(TF) *restrict rp = br + blk_lo + c0; \
        mag_i64_t c = 0; \
        for (; c + LANES <= w; c += LANES) mag_vf32_storeu_##TF(rp+c, mag_vf32_loadu(accf+c)); \
        for (; c < w; ++c) rp[c] = mag_f32_to_##TF(accf[c]); \
      } \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return MAG_OK; \
    } \
    if (plan.mode == MAG_RB_INNER_REDUCED) { \
      mag_i64_t IN = plan.inner; \
      mag_i64_t red_outer = plan.red_prod / IN; \
      mag_i64_t chunk = (rnumel + tc - 1)/tc; \
      mag_i64_t ra = ti*chunk; \
      mag_i64_t rb = mag_vmin(ra + chunk, rnumel); \
      for (mag_i64_t o=ra; o < rb; ++o) { \
        mag_i64_t x_base = 0, r_off = 0; \
        { mag_i64_t tmp = o; for (mag_i64_t g=plan.nkept-1; g >= 0; --g) { mag_i64_t idx = tmp % plan.kept[g].size; tmp /= plan.kept[g].size; x_base += idx*plan.kept[g].xstride; r_off += idx*plan.kept[g].rstride; } } \
        mag_vf32_t vacc = mag_vf32_zero(); \
        mag_f32_t sacc = .0f; \
        for (mag_i64_t jo=0; jo < red_outer; ++jo) { \
          mag_i64_t redoff = 0; \
          { mag_i64_t rt = jo; for (mag_i64_t g=plan.nred-2; g >= 0; --g) { mag_i64_t idx = rt % plan.red[g].size; rt /= plan.red[g].size; redoff += idx*plan.red[g].xstride; } } \
          const mag_T(TF) *restrict xp = bx + x_base + redoff; \
          mag_i64_t c = 0; \
          for (; c + LANES <= IN; c += LANES) vacc = mag_vf32_add(vacc, mag_vf32_loadu_##TF(xp+c)); \
          for (; c < IN; ++c) sacc += mag_##TF##_to_f32(xp[c]); \
        } \
        br[r_off] = mag_f32_to_##TF(mag_vf32_reduce_add(vacc) + sacc); \
      } \
      return MAG_OK; \
    } \
    { \
      mag_i64_t chunk = (rnumel + tc - 1)/tc; \
      mag_i64_t ra = ti*chunk; \
      mag_i64_t rb = mag_vmin(ra + chunk, rnumel); \
      for (mag_i64_t oi=ra; oi < rb; ++oi) { \
        mag_i64_t r_off = 0, x_base = 0; \
        { mag_i64_t tmp = oi; for (mag_i64_t kd=plan.g_rank-1; kd >= 0; --kd) { mag_i64_t dim = plan.g_rshape[kd]; mag_i64_t ax = tmp % dim; tmp /= dim; r_off += ax*plan.g_rstride[kd]; x_base += ax*plan.g_xkept[kd]; } } \
        mag_f32_t acc = .0f; \
        for (mag_i64_t j=0; j < plan.red_prod; ++j) { \
          mag_i64_t redoff = 0; \
          { mag_i64_t rt = j; for (mag_i64_t g=plan.g_nred-1; g >= 0; --g) { mag_i64_t idx = rt % plan.g_red[g].size; rt /= plan.g_red[g].size; redoff += idx*plan.g_red[g].xstride; } } \
          mag_bnd_chk(bx+x_base+redoff, x->storage->base, x->storage->size); \
          acc += mag_##TF##_to_f32(bx[x_base+redoff]); \
        } \
        mag_bnd_chk(br+r_off, r->storage->base, r->storage->size); \
        br[r_off] = mag_f32_to_##TF(acc); \
      } \
      return MAG_OK; \
    } \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_repeat_back)

#undef mag_gen_stub_repeat_back
