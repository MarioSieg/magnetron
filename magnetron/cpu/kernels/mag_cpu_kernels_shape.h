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

static int64_t mag_pad_reflect_index(int64_t i, int64_t size) {
  if (size <= 1) return 0;
  int64_t period = (size - 1)<<1;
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
