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

#define mag_gen_rms_norm(TF) \
  static mag_status_t MAG_HOTPROC mag_rms_norm_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    const mag_command_t *cmd = payload->cmd; \
    mag_tensor_t *r = cmd->out[0]; \
    const mag_tensor_t *x = cmd->in[0]; \
    bool gated = cmd->params->rms_norm.gated != 0; \
    const mag_tensor_t *w = cmd->num_in > (gated ? 2u : 1u) ? cmd->in[1] : NULL; \
    const mag_tensor_t *g = gated ? cmd->in[cmd->num_in-1] : NULL; \
    if (mag_unlikely(!mag_tensor_is_contiguous(x) || !mag_tensor_is_contiguous(r) || (w && !mag_tensor_is_contiguous(w)) || (g && !mag_tensor_is_contiguous(g)))) \
      return mag_set_error(err, MAG_ERR_KERNEL, "rms_norm: tensors must be contiguous."); \
    mag_i64_t numel = r->meta.numel; \
    mag_i64_t dim = r->meta.coords.shape[r->meta.coords.rank-1]; \
    if (mag_unlikely(!numel || !dim)) return MAG_OK; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *bw = w ? (const mag_T(TF) *)mag_tensor_data_ptr(w) : NULL; \
    const mag_T(TF) *bg = g ? (const mag_T(TF) *)mag_tensor_data_ptr(g) : NULL; \
    mag_f32_t eps = (mag_f32_t)cmd->params->rms_norm.eps; \
    mag_f32_t off = (mag_f32_t)cmd->params->rms_norm.weight_offset; \
    mag_f32_t inv_dim = (mag_f32_t)cmd->params->rms_norm.sq_scale; \
    mag_i64_t rows = numel/dim; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t rpt = (rows + tc - 1)/tc; \
    mag_i64_t ra = ti*rpt; \
    mag_i64_t rb = mag_vmin(ra + rpt, rows); \
    mag_vf32_t voff = mag_vf32_splat(off); \
    for (mag_i64_t ri=ra; ri < rb; ++ri) { \
      const mag_T(TF) *px = bx + ri*dim; \
      const mag_T(TF) *pg = bg ? bg + ri*dim : NULL; \
      mag_T(TF) *pr = br + ri*dim; \
      mag_i64_t i=0; \
      mag_vf32_t vss = mag_vf32_zero(); \
      for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = mag_vf32_loadu_##TF(px + i); \
        vss = mag_vf32_add(vss, mag_vf32_mul(v, v)); \
      } \
      mag_f32_t ss = mag_vf32_reduce_add(vss); \
      for (; i < dim; ++i) { \
        mag_f32_t v = mag_##TF##_to_f32(px[i]); \
        ss += v*v; \
      } \
      mag_f32_t rs = 1.0f/sqrtf(ss*inv_dim + eps); \
      mag_vf32_t vrs = mag_vf32_splat(rs); \
      i=0; \
      if (pg) { \
        for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) { \
          mag_vf32_t v = mag_vf32_mul(mag_vf32_loadu_##TF(px + i), vrs); \
          if (bw) v = mag_vf32_mul(v, mag_vf32_add(mag_vf32_loadu_##TF(bw + i), voff)); \
          mag_vf32_storeu_##TF(pr + i, mag_vf32_mul(v, mag_vf32_silu(mag_vf32_loadu_##TF(pg + i)))); \
        } \
        for (; i < dim; ++i) { \
          mag_f32_t v = mag_##TF##_to_f32(px[i])*rs; \
          if (bw) v *= mag_##TF##_to_f32(bw[i]) + off; \
          pr[i] = mag_f32_to_##TF(v*mag_fn_silu_f32(mag_##TF##_to_f32(pg[i]))); \
        } \
      } else if (bw) { \
        for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) \
          mag_vf32_storeu_##TF(pr + i, mag_vf32_mul(mag_vf32_mul(mag_vf32_loadu_##TF(px + i), vrs), mag_vf32_add(mag_vf32_loadu_##TF(bw + i), voff))); \
        for (; i < dim; ++i) \
          pr[i] = mag_f32_to_##TF(mag_##TF##_to_f32(px[i])*rs*(mag_##TF##_to_f32(bw[i]) + off)); \
      } else { \
        for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) \
          mag_vf32_storeu_##TF(pr + i, mag_vf32_mul(mag_vf32_loadu_##TF(px + i), vrs)); \
        for (; i < dim; ++i) \
          pr[i] = mag_f32_to_##TF(mag_##TF##_to_f32(px[i])*rs); \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_rms_norm)

#undef mag_gen_rms_norm

#define mag_gen_softmax_simd(TF) \
  static mag_status_t MAG_HOTPROC mag_softmax_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    if (mag_unlikely(!(mag_tensor_is_contiguous(x)))) { \
      return mag_set_error(err, MAG_ERR_KERNEL, "softmax: input tensor must be contiguous."); \
    } \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t rank = r->meta.coords.rank; \
    mag_i64_t numel = r->meta.numel; \
    if (mag_unlikely(!numel)) return MAG_OK; \
    mag_i64_t sdim1 = payload->cmd->params ? payload->cmd->params->softmax.dim1 : 0; \
    if (sdim1 > 0 && sdim1-1 < rank-1) { \
      mag_i64_t d = sdim1-1, D = r->meta.coords.shape[d], inner = 1, outer = 1; \
      for (mag_i64_t k=d+1; k < rank; ++k) inner *= r->meta.coords.shape[k]; \
      for (mag_i64_t k=0; k < d; ++k) outer *= r->meta.coords.shape[k]; \
      mag_i64_t work = outer*inner; \
      mag_i64_t ch = (work + payload->thread_num - 1)/payload->thread_num; \
      mag_i64_t cl = mag_vmax((mag_i64_t)16, (mag_i64_t)(MAG_DESTRUCTIVE_INTERFERENCE_SIZE/sizeof(mag_T(TF))));\
      ch = (ch + cl - 1)/cl*cl; \
      mag_i64_t wa = mag_vmin(payload->thread_idx*ch, work), wb = mag_vmin(wa + ch, work); \
      mag_f32_t mx[256], sm[256]; \
      mag_i64_t bw = mag_vmax((mag_i64_t)16, mag_vmin((mag_i64_t)256, ((mag_i64_t)(256<<10)/(D*(mag_i64_t)sizeof(mag_f32_t)))&~(mag_i64_t)15)); \
      for (mag_i64_t w=wa; w < wb; ) { \
        mag_i64_t o = w/inner, c0 = w - o*inner; \
        mag_i64_t cn = mag_vmin(bw, mag_vmin(inner - c0, wb - w)); \
        mag_i64_t cv = cn - cn%MAG_VF32_LANES; \
        const mag_T(TF) *px = bx + o*D*inner + c0; \
        mag_T(TF) *pr = br + o*D*inner + c0; \
        for (mag_i64_t c=0; c < cn; ++c) { mx[c] = -INFINITY; sm[c] = 0.f; } \
        for (mag_i64_t p=0; p < D; ++p) { \
          const mag_T(TF) *row = px + p*inner; \
          mag_i64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) mag_vf32_storeu(mx+c, mag_vf32_max(mag_vf32_loadu(mx+c), mag_vf32_loadu_##TF(row+c))); \
          for (; c < cn; ++c) mx[c] = mag_vmax(mx[c], mag_##TF##_to_f32(row[c])); \
        } \
        for (mag_i64_t p=0; p < D; ++p) { \
          const mag_T(TF) *row = px + p*inner; \
          mag_T(TF) *orow = pr + p*inner; \
          mag_i64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) { \
            mag_vf32_t e = mag_vf32_exp(mag_vf32_sub(mag_vf32_loadu_##TF(row+c), mag_vf32_loadu(mx+c))); \
            mag_vf32_storeu_##TF(orow+c, e); \
            mag_vf32_storeu(sm+c, mag_vf32_add(mag_vf32_loadu(sm+c), e)); \
          } \
          for (; c < cn; ++c) { mag_f32_t e = expf(mag_##TF##_to_f32(row[c]) - mx[c]); orow[c] = mag_f32_to_##TF(e); sm[c] += e; } \
        } \
        for (mag_i64_t c=0; c < cn; ++c) sm[c] = 1.f/sm[c]; \
        for (mag_i64_t p=0; p < D; ++p) { \
          mag_T(TF) *orow = pr + p*inner; \
          mag_i64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) mag_vf32_storeu_##TF(orow+c, mag_vf32_mul(mag_vf32_loadu_##TF(orow+c), mag_vf32_loadu(sm+c))); \
          for (; c < cn; ++c) orow[c] = mag_f32_to_##TF(mag_##TF##_to_f32(orow[c])*sm[c]); \
        } \
        w += cn; \
      } \
      return MAG_OK; \
    } \
    if (rank == 0) { \
      if (payload->thread_idx == 0) *br = mag_dt(one, TF); \
      return MAG_OK; \
    } \
    mag_i64_t last_dim = r->meta.coords.shape[rank - 1]; \
    mag_i64_t rows = numel / last_dim; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t rpt = (rows + tc - 1) / tc; \
    mag_i64_t ra = ti * rpt; \
    mag_i64_t rb = mag_vmin(ra + rpt, rows); \
    for (mag_i64_t ri = ra; ri < rb; ++ri) { \
      const mag_T(TF) *row_in = bx + ri * last_dim; \
      mag_T(TF) *row_out = br + ri * last_dim; \
      mag_i64_t i=0; \
      mag_vf32_t vmax = mag_vf32_splat(-INFINITY); \
      for (; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        vmax = mag_vf32_max(vmax, mag_vf32_loadu_##TF(row_in + i)); \
      } \
      mag_f32_t max_val = mag_vf32_reduce_max(vmax); \
      for (; i < last_dim; ++i) { \
        max_val = mag_vmax(max_val, mag_##TF##_to_f32(row_in[i])); \
      } \
      i=0; \
      mag_vf32_t vsum = mag_vf32_zero(); \
      mag_vf32_t vm = mag_vf32_splat(max_val); \
      for (; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = mag_vf32_loadu_##TF(row_in + i); \
        v = mag_vf32_exp(mag_vf32_sub(v, vm)); \
        mag_vf32_storeu_##TF(row_out + i, v); \
        vsum = mag_vf32_add(vsum, v); \
      } \
      mag_f32_t sum = mag_vf32_reduce_add(vsum); \
      for (; i < last_dim; ++i) { \
        mag_f32_t v = expf(mag_##TF##_to_f32(row_in[i]) - max_val); \
        row_out[i] = mag_f32_to_##TF(v); \
        sum += v; \
      } \
      mag_f32_t inv = 1.0f / sum; \
      mag_vf32_t vinv = mag_vf32_splat(inv); \
      for (i=0; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = mag_vf32_loadu_##TF(row_out + i); \
        mag_vf32_storeu_##TF(row_out + i, mag_vf32_mul(v, vinv)); \
      } \
      for (; i < last_dim; ++i) { \
        row_out[i] = mag_f32_to_##TF(mag_##TF##_to_f32(row_out[i]) * inv); \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_softmax_simd)

#undef mag_gen_softmax_simd
