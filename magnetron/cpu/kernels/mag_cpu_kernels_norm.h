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

#define mag_gen_rms_norm(T, TF, LOAD, STORE, TO_F32, FROM_F32) \
  static mag_status_t MAG_HOTPROC mag_rms_norm_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    const mag_command_t *cmd = payload->cmd; \
    mag_tensor_t *r = cmd->out[0]; \
    const mag_tensor_t *x = cmd->in[0]; \
    bool gated = cmd->params->rms_norm.gated != 0; \
    const mag_tensor_t *w = cmd->num_in > (gated ? 2u : 1u) ? cmd->in[1] : NULL; \
    const mag_tensor_t *g = gated ? cmd->in[cmd->num_in-1] : NULL; \
    if (mag_unlikely(!mag_tensor_is_contiguous(x) || !mag_tensor_is_contiguous(r) || (w && !mag_tensor_is_contiguous(w)) || (g && !mag_tensor_is_contiguous(g)))) \
      return mag_set_error(err, MAG_ERR_KERNEL, "rms_norm: tensors must be contiguous."); \
    int64_t numel = r->meta.numel; \
    int64_t dim = r->meta.coords.shape[r->meta.coords.rank-1]; \
    if (mag_unlikely(!numel || !dim)) return MAG_OK; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *bw = w ? (const T *)mag_tensor_data_ptr(w) : NULL; \
    const T *bg = g ? (const T *)mag_tensor_data_ptr(g) : NULL; \
    float eps = (float)cmd->params->rms_norm.eps; \
    float off = (float)cmd->params->rms_norm.weight_offset; \
    float inv_dim = (float)cmd->params->rms_norm.sq_scale; \
    int64_t rows = numel/dim; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t rpt = (rows + tc - 1)/tc; \
    int64_t ra = ti*rpt; \
    int64_t rb = mag_vmin(ra + rpt, rows); \
    mag_vf32_t voff = mag_vf32_splat(off); \
    for (int64_t ri=ra; ri < rb; ++ri) { \
      const T *px = bx + ri*dim; \
      const T *pg = bg ? bg + ri*dim : NULL; \
      T *pr = br + ri*dim; \
      int64_t i=0; \
      mag_vf32_t vss = mag_vf32_zero(); \
      for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = LOAD(px + i); \
        vss = mag_vf32_add(vss, mag_vf32_mul(v, v)); \
      } \
      float ss = mag_vf32_reduce_add(vss); \
      for (; i < dim; ++i) { \
        float v = TO_F32(px[i]); \
        ss += v*v; \
      } \
      float rs = 1.0f/sqrtf(ss*inv_dim + eps); \
      mag_vf32_t vrs = mag_vf32_splat(rs); \
      i=0; \
      if (pg) { \
        for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) { \
          mag_vf32_t v = mag_vf32_mul(LOAD(px + i), vrs); \
          if (bw) v = mag_vf32_mul(v, mag_vf32_add(LOAD(bw + i), voff)); \
          STORE(pr + i, mag_vf32_mul(v, mag_vf32_silu(LOAD(pg + i)))); \
        } \
        for (; i < dim; ++i) { \
          float v = TO_F32(px[i])*rs; \
          if (bw) v *= TO_F32(bw[i]) + off; \
          pr[i] = FROM_F32(v*mag_fn_silu_f32(TO_F32(pg[i]))); \
        } \
      } else if (bw) { \
        for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) \
          STORE(pr + i, mag_vf32_mul(mag_vf32_mul(LOAD(px + i), vrs), mag_vf32_add(LOAD(bw + i), voff))); \
        for (; i < dim; ++i) \
          pr[i] = FROM_F32(TO_F32(px[i])*rs*(TO_F32(bw[i]) + off)); \
      } else { \
        for (; i+MAG_VF32_LANES <= dim; i += MAG_VF32_LANES) \
          STORE(pr + i, mag_vf32_mul(LOAD(px + i), vrs)); \
        for (; i < dim; ++i) \
          pr[i] = FROM_F32(TO_F32(px[i])*rs); \
      } \
    } \
    return MAG_OK; \
  }

#define mag_rms_f32_id(x) (x)

mag_gen_rms_norm(float, float32, mag_vf32_loadu_f32, mag_vf32_storeu_f32, mag_rms_f32_id, mag_rms_f32_id)
mag_gen_rms_norm(mag_float16_t, float16, mag_vf32_loadu_f16, mag_vf32_storeu_f16, mag_float16_to_float32, mag_float32_to_float16)
mag_gen_rms_norm(mag_bfloat16_t, bfloat16, mag_vf32_loadu_bf16, mag_vf32_storeu_bf16, mag_bfloat16_to_float32, mag_float32_to_bfloat16)
mag_gen_rms_norm(mag_float8_e4m3fn_t, float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn)

#undef mag_rms_f32_id
#undef mag_gen_rms_norm
