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

#define mag_gen_stub_cat(TF) \
  static MAG_HOTPROC mag_status_t mag_cat_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_i64_t dim = payload->cmd->params->cat.dim; \
    mag_i64_t n = payload->cmd->num_in; \
    mag_assert2(r && n > 0); \
    mag_assert2(dim >= 0 && dim < r->meta.coords.rank); \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    mag_assert2(mag_tensor_is_contiguous(r)); \
    mag_i64_t inner = 1; \
    for (mag_i64_t d = dim+1; d < r->meta.coords.rank; ++d) inner *= r->meta.coords.shape[d]; \
    mag_i64_t outer = 1; \
    for (mag_i64_t d = 0; d < dim; ++d) outer *= r->meta.coords.shape[d]; \
    mag_i64_t out_dim = r->meta.coords.shape[dim]; \
    mag_i64_t out_outer_stride = out_dim * inner; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (outer + tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, outer); \
    bool all_contig = true; \
    for (mag_i64_t i = 0; i < n && all_contig; ++i) \
      if (!mag_tensor_is_contiguous(payload->cmd->in[i])) all_contig = false; \
    if (mag_likely(all_contig)) { \
      size_t xo_nb = mag_align_up((size_t)n*sizeof(mag_i64_t), MAG_MM_SCRATCH_ALIGN); \
      mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, xo_nb + (size_t)n*sizeof(const mag_T(TF) *)); \
      if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "cat: failed to allocate scratch buffer."); \
      mag_i64_t *xi_outer = (mag_i64_t *)blk; \
      const mag_T(TF) **bxi = (const mag_T(TF) **)(blk + xo_nb); \
      for (mag_i64_t i=0; i < n; ++i) { \
        const mag_tensor_t *x = payload->cmd->in[i]; \
        xi_outer[i] = x->meta.coords.shape[dim] * inner; \
        bxi[i] = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
      } \
      (void)oa; (void)ob; \
      mag_i64_t total = outer*out_outer_stride; \
      mag_i64_t fch = (total + tc - 1)/tc; \
      fch = (fch + 63)&~(mag_i64_t)63; \
      mag_i64_t fa = mag_vmin(ti*fch, total), fb = mag_vmin(fa + fch, total); \
      mag_i64_t pos = fa; \
      while (pos < fb) { \
        mag_i64_t p = pos/out_outer_stride; \
        mag_i64_t off = pos - p*out_outer_stride; \
        mag_i64_t i = 0; \
        while (off >= xi_outer[i]) { off -= xi_outer[i]; ++i; } \
        mag_i64_t len = mag_vmin(xi_outer[i] - off, fb - pos); \
        memcpy(br + pos, bxi[i] + p*xi_outer[i] + off, (size_t)len*sizeof(mag_T(TF))); \
        pos += len; \
      } \
      mag_scratch_arena_clear(&mag_tls_arena); \
    } else { \
      mag_i64_t mult[MAG_MAX_DIMS]; \
      for (mag_i64_t d = 0; d < dim; ++d) { \
        mag_i64_t m = 1; \
        for (mag_i64_t k = d+1; k < dim; ++k) m *= r->meta.coords.shape[k]; \
        mult[d] = m; \
      } \
      for (mag_i64_t p = oa; p < ob; ++p) { \
        mag_i64_t idx_prefix[MAG_MAX_DIMS]; \
        mag_i64_t rtmp = p; \
        for (mag_i64_t d = 0; d < dim; ++d) { \
          mag_i64_t q = mult[d] ? rtmp/mult[d] : 0; \
          if (mult[d]) rtmp %= mult[d]; \
          idx_prefix[d] = q; \
        } \
        mag_i64_t moff = 0; \
        for (mag_i64_t d = 0; d < dim; ++d) moff += idx_prefix[d]*r->meta.coords.strides[d]; \
        mag_i64_t cur = 0; \
        for (mag_i64_t i = 0; i < n; ++i) { \
          const mag_tensor_t *x = payload->cmd->in[i]; \
          mag_i64_t smoff = 0; \
          for (mag_i64_t d = 0; d < dim; ++d) smoff += idx_prefix[d]*x->meta.coords.strides[d]; \
          mag_i64_t cl = x->meta.coords.shape[dim]; \
          const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
          memcpy(br + moff + cur*r->meta.coords.strides[dim], bx + smoff, (size_t)(cl*inner)*sizeof(mag_T(TF))); \
          cur += cl; \
        } \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_cat)

#undef mag_gen_stub_cat

#define mag_gen_stub_tri_mask(TF, S, CMP) \
  static mag_status_t MAG_HOTPROC mag_tri##S##_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t diag = payload->cmd->params->trilu.diag; \
    mag_i64_t rk = r->meta.coords.rank; \
    mag_i64_t cols = r->meta.coords.shape[rk-1]; \
    mag_i64_t rows = r->meta.coords.shape[rk-2]; \
    if (mag_unlikely(!cols || !rows)) return MAG_OK; \
    mag_i64_t nrows = r->meta.numel/cols; \
    mag_i64_t rs = r->meta.coords.strides[rk-1]; \
    mag_i64_t xs = x->meta.coords.strides[x->meta.coords.rank-1]; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (nrows + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, nrows); \
    mag_T(TF) zero = (mag_dt(zero, TF)); \
    mag_coords_t r_rows = mag_coords_outer(&r->meta.coords); \
    mag_coords_t x_rows = mag_coords_outer(&x->meta.coords); \
    const mag_coords_t *x_rows_p = &x_rows; \
    mag_iter_t it; \
    if (mag_unlikely(!mag_iter_init(&it, &r_rows, &x_rows_p, 1))) \
      return mag_set_error(err, MAG_ERR_BROADCAST, "tri: input can't be broadcast to the output shape."); \
    mag_i64_t rstep = mag_iter_inner_step(&it, 0), xstep = mag_iter_inner_step(&it, 1); \
    mag_iter_rows_t rws; \
    mag_iter_rows_begin(&it, &rws, ra, rb); \
    while (mag_iter_rows_next(&it, &rws)) for (mag_i64_t t=0; t < rws.len; ++t) { \
      mag_i64_t rr = rws.start+t; \
      mag_i64_t row = rr % rows; \
      mag_T(TF) *pr = br + rws.off[0] + t*rstep; \
      const mag_T(TF) *px = bx + rws.off[1] + t*xstep; \
      mag_i64_t b0 = mag_vmax((mag_i64_t)0, mag_vmin(cols, (0 CMP 1) ? row+diag+1 : row+diag)); \
      mag_i64_t k0 = (0 CMP 1) ? 0 : b0, k1 = (0 CMP 1) ? b0 : cols; \
      if (rs == 1 && xs == 1) { \
        if (k0 > 0) { for (mag_i64_t c=0; c < k0; ++c) pr[c] = zero; } \
        if (k1 > k0 && pr != px) memcpy(pr+k0, px+k0, (size_t)(k1-k0)*sizeof(mag_T(TF))); \
        for (mag_i64_t c=k1; c < cols; ++c) pr[c] = zero; \
      } else { \
        for (mag_i64_t c=0; c < cols; ++c) pr[c*rs] = c >= k0 && c < k1 ? px[c*xs] : zero; \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_tri_mask, l, <=)

MAG_DTYPES_NUMERIC(mag_gen_stub_tri_mask, u, >=)

#undef mag_gen_stub_tri_mask

static mag_i64_t mag_pad_reflect_index(mag_i64_t i, mag_i64_t size) {
  if (size <= 1) return 0;
  mag_i64_t period = (size - 1)<<1;
  i %= period;
  if (i < 0) i += period;
  if (i >= size) i = period - i;
  return i;
}

static mag_i64_t mag_pad_replicate_index(mag_i64_t i, mag_i64_t size) {
  if (size <= 0) return 0;
  if (i < 0) return 0;
  if (i >= size) return size - 1;
  return i;
}

static mag_i64_t mag_pad_circular_index(mag_i64_t i, mag_i64_t size) {
  if (size <= 0) return 0;
  i %= size;
  if (i < 0) i += size;
  return i;
}

static mag_i64_t mag_pad_map_index(mag_i64_t i, mag_i64_t size, mag_pad_mode_t mode) {
  switch (mode) {
    case MAG_PAD_MODE_REFLECT: return mag_pad_reflect_index(i, size);
    case MAG_PAD_MODE_REPLICATE: return mag_pad_replicate_index(i, size);
    case MAG_PAD_MODE_CIRCULAR: return mag_pad_circular_index(i, size);
    default: mag_panic("pad: invalid mode %d.", (mag_i32_t)mode);
  }
}

#define mag_gen_stub_pad(TF) \
  static MAG_HOTPROC mag_status_t mag_pad_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_T(TF) fill = (mag_scalar_to_##TF(payload->cmd->params->pad.value)); \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t R = payload->cmd->params->pad.rank; \
    mag_pad_mode_t mode = payload->cmd->params->pad.mode; \
    const mag_i64_t *pre = payload->cmd->params->pad.pre_pad; \
    const mag_i64_t *in_shape = x->meta.coords.shape; \
    const mag_i64_t *in_stride = x->meta.coords.strides; \
    const mag_i64_t *out_shape = r->meta.coords.shape; \
    if (mag_unlikely(!r->meta.numel)) return MAG_OK; \
    if (R == 0) { if (payload->thread_idx == 0) *br = *bx; return MAG_OK; } \
    mag_i64_t ocols = out_shape[R-1], icols = in_shape[R-1], p0 = pre[R-1]; \
    mag_i64_t rs = r->meta.coords.strides[R-1], xs = in_stride[R-1]; \
    mag_i64_t nrows = r->meta.numel/ocols; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (nrows + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, nrows); \
    mag_coords_t r_rows = mag_coords_outer(&r->meta.coords); \
    mag_iter_t it; \
    mag_iter_init(&it, &r_rows, NULL, 0); \
    mag_i64_t rstep = mag_iter_inner_step(&it, 0); \
    mag_i64_t c0 = mag_vmax((mag_i64_t)0, mag_vmin(ocols, p0)); \
    mag_i64_t c1 = mag_vmax(c0, mag_vmin(ocols, p0 + icols)); \
    mag_iter_rows_t rws; \
    mag_iter_rows_begin(&it, &rws, ra, rb); \
    while (mag_iter_rows_next(&it, &rws)) for (mag_i64_t t=0; t < rws.len; ++t) { \
      mag_i64_t rr = rws.start+t; \
      mag_T(TF) *pr = br + rws.off[0] + t*rstep; \
      mag_i64_t tmp = rr, xo = 0; \
      bool outside = false; \
      for (mag_i64_t d=R-2; d >= 0; --d) { \
        mag_i64_t oc = tmp % out_shape[d]; \
        tmp /= out_shape[d]; \
        mag_i64_t ic = oc - pre[d]; \
        if (mode == MAG_PAD_MODE_CONSTANT) { if (ic < 0 || ic >= in_shape[d]) { outside = true; break; } } \
        else ic = mag_pad_map_index(ic, in_shape[d], mode); \
        xo += ic*in_stride[d]; \
      } \
      if (outside || (mode == MAG_PAD_MODE_CONSTANT && c0 == c1)) { \
        for (mag_i64_t c=0; c < ocols; ++c) pr[c*rs] = fill; \
        continue; \
      } \
      const mag_T(TF) *px = bx + xo; \
      if (mode == MAG_PAD_MODE_CONSTANT) { \
        if (rs == 1) { \
          for (mag_i64_t c=0; c < c0; ++c) pr[c] = fill; \
          if (xs == 1) memcpy(pr+c0, px+(c0-p0), (size_t)(c1-c0)*sizeof(mag_T(TF))); \
          else for (mag_i64_t c=c0; c < c1; ++c) pr[c] = px[(c-p0)*xs]; \
          for (mag_i64_t c=c1; c < ocols; ++c) pr[c] = fill; \
        } else { \
          for (mag_i64_t c=0; c < ocols; ++c) pr[c*rs] = c >= c0 && c < c1 ? px[(c-p0)*xs] : fill; \
        } \
      } else { \
        for (mag_i64_t c=0; c < ocols; ++c) { \
          mag_i64_t ic = c - p0; \
          if (ic < 0 || ic >= icols) ic = mag_pad_map_index(ic, icols, mode); \
          pr[c*rs] = px[ic*xs]; \
        } \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_pad)

#undef mag_gen_stub_pad
