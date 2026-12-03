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

#define mag_gen_softmax_simd(T, TF, ONE, LOAD, STORE, TO_F32, FROM_F32) \
  static mag_status_t MAG_HOTPROC mag_softmax_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    if (mag_unlikely(!(mag_tensor_is_contiguous(x)))) { \
      return mag_set_error(err, MAG_ERR_KERNEL, "softmax: input tensor must be contiguous."); \
    } \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t rank = r->meta.coords.rank; \
    int64_t numel = r->meta.numel; \
    if (mag_unlikely(!numel)) return MAG_OK; \
    int64_t sdim1 = payload->cmd->params ? payload->cmd->params->softmax.dim1 : 0; \
    if (sdim1 > 0 && sdim1-1 < rank-1) { \
      int64_t d = sdim1-1, D = r->meta.coords.shape[d], inner = 1, outer = 1; \
      for (int64_t k=d+1; k < rank; ++k) inner *= r->meta.coords.shape[k]; \
      for (int64_t k=0; k < d; ++k) outer *= r->meta.coords.shape[k]; \
      int64_t work = outer*inner; \
      int64_t ch = (work + payload->thread_num - 1)/payload->thread_num; \
      int64_t cl = mag_vmax((int64_t)16, (int64_t)(MAG_DESTRUCTIVE_INTERFERENCE_SIZE/sizeof(T)));\
      ch = (ch + cl - 1)/cl*cl; \
      int64_t wa = mag_vmin(payload->thread_idx*ch, work), wb = mag_vmin(wa + ch, work); \
      float mx[256], sm[256]; \
      int64_t bw = mag_vmax((int64_t)16, mag_vmin((int64_t)256, ((int64_t)(256<<10)/(D*(int64_t)sizeof(float)))&~(int64_t)15)); \
      for (int64_t w=wa; w < wb; ) { \
        int64_t o = w/inner, c0 = w - o*inner; \
        int64_t cn = mag_vmin(bw, mag_vmin(inner - c0, wb - w)); \
        int64_t cv = cn - cn%MAG_VF32_LANES; \
        const T *px = bx + o*D*inner + c0; \
        T *pr = br + o*D*inner + c0; \
        for (int64_t c=0; c < cn; ++c) { mx[c] = -INFINITY; sm[c] = 0.f; } \
        for (int64_t p=0; p < D; ++p) { \
          const T *row = px + p*inner; \
          int64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) mag_vf32_storeu(mx+c, mag_vf32_max(mag_vf32_loadu(mx+c), LOAD(row+c))); \
          for (; c < cn; ++c) mx[c] = mag_vmax(mx[c], TO_F32(row[c])); \
        } \
        for (int64_t p=0; p < D; ++p) { \
          const T *row = px + p*inner; \
          T *orow = pr + p*inner; \
          int64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) { \
            mag_vf32_t e = mag_vf32_exp(mag_vf32_sub(LOAD(row+c), mag_vf32_loadu(mx+c))); \
            STORE(orow+c, e); \
            mag_vf32_storeu(sm+c, mag_vf32_add(mag_vf32_loadu(sm+c), e)); \
          } \
          for (; c < cn; ++c) { float e = expf(TO_F32(row[c]) - mx[c]); orow[c] = FROM_F32(e); sm[c] += e; } \
        } \
        for (int64_t c=0; c < cn; ++c) sm[c] = 1.f/sm[c]; \
        for (int64_t p=0; p < D; ++p) { \
          T *orow = pr + p*inner; \
          int64_t c = 0; \
          for (; c < cv; c += MAG_VF32_LANES) STORE(orow+c, mag_vf32_mul(LOAD(orow+c), mag_vf32_loadu(sm+c))); \
          for (; c < cn; ++c) orow[c] = FROM_F32(TO_F32(orow[c])*sm[c]); \
        } \
        w += cn; \
      } \
      return MAG_OK; \
    } \
    if (rank == 0) { \
      if (payload->thread_idx == 0) *br = ONE; \
      return MAG_OK; \
    } \
    int64_t last_dim = r->meta.coords.shape[rank - 1]; \
    int64_t rows = numel / last_dim; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t rpt = (rows + tc - 1) / tc; \
    int64_t ra = ti * rpt; \
    int64_t rb = mag_vmin(ra + rpt, rows); \
    for (int64_t ri = ra; ri < rb; ++ri) { \
      const T *row_in = bx + ri * last_dim; \
      T *row_out = br + ri * last_dim; \
      int64_t i=0; \
      mag_vf32_t vmax = mag_vf32_splat(-INFINITY); \
      for (; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        vmax = mag_vf32_max(vmax, LOAD(row_in + i)); \
      } \
      float max_val = mag_vf32_reduce_max(vmax); \
      for (; i < last_dim; ++i) { \
        max_val = mag_vmax(max_val, TO_F32(row_in[i])); \
      } \
      i=0; \
      mag_vf32_t vsum = mag_vf32_zero(); \
      mag_vf32_t vm = mag_vf32_splat(max_val); \
      for (; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = LOAD(row_in + i); \
        v = mag_vf32_exp(mag_vf32_sub(v, vm)); \
        STORE(row_out + i, v); \
        vsum = mag_vf32_add(vsum, v); \
      } \
      float sum = mag_vf32_reduce_add(vsum); \
      for (; i < last_dim; ++i) { \
        float v = expf(TO_F32(row_in[i]) - max_val); \
        row_out[i] = FROM_F32(v); \
        sum += v; \
      } \
      float inv = 1.0f / sum; \
      mag_vf32_t vinv = mag_vf32_splat(inv); \
      for (i=0; i+MAG_VF32_LANES <= last_dim; i += MAG_VF32_LANES) { \
        mag_vf32_t v = LOAD(row_out + i); \
        STORE(row_out + i, mag_vf32_mul(v, vinv)); \
      } \
      for (; i < last_dim; ++i) { \
        row_out[i] = FROM_F32(TO_F32(row_out[i]) * inv); \
      } \
    } \
    return MAG_OK; \
  }

#define mag_f32_id(x) (x)

mag_gen_softmax_simd(
  float,
  float32,
  1.0f,
  mag_vf32_loadu_f32,
  mag_vf32_storeu_f32,
  mag_f32_id,
  mag_f32_id
)

mag_gen_softmax_simd(
  mag_float16_t,
  float16,
  MAG_FLOAT16_ONE,
  mag_vf32_loadu_f16,
  mag_vf32_storeu_f16,
  mag_float16_to_float32,
  mag_float32_to_float16
)

mag_gen_softmax_simd(
  mag_bfloat16_t,
  bfloat16,
  MAG_BFLOAT16_ONE,
  mag_vf32_loadu_bf16,
  mag_vf32_storeu_bf16,
  mag_bfloat16_to_float32,
  mag_float32_to_bfloat16
)

mag_gen_softmax_simd(
  mag_float8_e4m3fn_t,
  float8_e4m3fn,
  MAG_FLOAT8_E4M3FN_ONE,
  mag_vf32_loadu_float8_e4m3fn,
  mag_vf32_storeu_float8_e4m3fn,
  mag_float8_e4m3fn_to_float32,
  mag_float32_to_float8_e4m3fn
)

#undef mag_f32_id
#undef mag_gen_softmax_simd
