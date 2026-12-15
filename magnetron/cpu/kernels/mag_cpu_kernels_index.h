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

#define mag_gen_stub_gather(TF) \
  static MAG_HOTPROC mag_status_t mag_gather_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *src = payload->cmd->in[0]; \
    const mag_tensor_t *index = payload->cmd->in[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(src); \
    const mag_i64_t *bi = (const mag_i64_t *)mag_tensor_data_ptr(index); \
    mag_i64_t axis = payload->cmd->params->gather.dim; \
    if (axis < 0) axis += src->meta.coords.rank; \
    mag_i64_t ax = src->meta.coords.shape[axis]; \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    mag_i64_t inner = 1; \
    for (mag_i64_t d = axis+1; d < src->meta.coords.rank; ++d) inner *= src->meta.coords.shape[d]; \
    mag_i64_t out_ax = r->meta.coords.shape[axis]; \
    bool same_outer = true; \
    for (mag_i64_t d = 0; d < src->meta.coords.rank; ++d) if (d != axis && index->meta.coords.shape[d] != src->meta.coords.shape[d]) same_outer = false; \
    if (mag_likely(same_outer && mag_tensor_is_contiguous(src) && mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(index))) { \
      mag_i64_t cur_k, cur_j, cur_o; \
      { mag_i64_t tmp = ra; cur_k = tmp % inner; tmp /= inner; cur_j = tmp % out_ax; cur_o = tmp / out_ax; } \
      if (inner == 1) { \
        for (mag_i64_t flat = ra; flat < rb; ) { \
          mag_i64_t seg = mag_vmin(rb - flat, out_ax - cur_j); \
          const mag_T(TF) *row = bx + cur_o*ax; \
          const mag_i64_t *pi = bi + flat; \
          mag_T(TF) *po = br + flat; \
          mag_u64_t bad = 0; \
          for (mag_i64_t t=0; t < seg; ++t) { mag_i64_t g = pi[t]; g += g < 0 ? ax : 0; bad |= (mag_u64_t)g >= (mag_u64_t)ax; po[t] = row[bad ? 0 : g]; } \
          if (mag_unlikely(bad)) { \
            for (mag_i64_t t=0; t < seg; ++t) { mag_i64_t g = pi[t]; mag_index_wrap_or_fail("gather", g, ax); } \
          } \
          flat += seg; \
          cur_j = 0; ++cur_o; \
        } \
      } else { \
        for (mag_i64_t flat = ra; flat < rb; ++flat) { \
          mag_i64_t g = bi[flat]; \
          mag_index_wrap_or_fail("gather", g, ax); \
          br[flat] = bx[(cur_o*ax + g)*inner + cur_k]; \
          if (++cur_k == inner) { cur_k = 0; if (++cur_j == out_ax) { cur_j = 0; ++cur_o; } } \
        } \
      } \
      return MAG_OK; \
    } \
    mag_i64_t oc[MAG_MAX_DIMS]; \
    for (mag_i64_t flat = ra; flat < rb; ++flat) { \
      mag_i64_t tmp = flat; \
      for (mag_i64_t d = r->meta.coords.rank-1; d >= 0; --d) { oc[d] = tmp % r->meta.coords.shape[d]; tmp /= r->meta.coords.shape[d]; } \
      mag_i64_t index_offset = 0; \
      for (mag_i64_t d = 0; d < index->meta.coords.rank; ++d) index_offset += oc[d]*index->meta.coords.strides[d]; \
      mag_i64_t g = bi[index_offset]; \
      mag_index_wrap_or_fail("gather", g, ax); \
      mag_i64_t src_off = 0, dst_off = 0; \
      for (mag_i64_t d = 0; d < src->meta.coords.rank; ++d) src_off += (d == axis ? g : oc[d])*src->meta.coords.strides[d]; \
      for (mag_i64_t d = 0; d < r->meta.coords.rank; ++d) dst_off += oc[d]*r->meta.coords.strides[d]; \
      br[dst_off] = bx[src_off]; \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_gather)

#undef mag_gen_stub_gather

#define mag_gen_stub_embedding(TF) \
  static MAG_HOTPROC mag_status_t mag_embedding_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *weight = payload->cmd->in[0]; \
    const mag_tensor_t *indices = payload->cmd->in[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(weight); \
    const mag_i64_t *bi = (const mag_i64_t *)mag_tensor_data_ptr(indices); \
    mag_i64_t vocab_size = weight->meta.coords.shape[0]; \
    mag_i64_t row_size = vocab_size ? weight->meta.numel / vocab_size : 0; \
    mag_i64_t n_idx = indices->meta.numel; \
    mag_i64_t total = n_idx*row_size; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    if (mag_unlikely(!row_size)) { \
      mag_i64_t ichunk = (n_idx + tc - 1)/tc; \
      mag_i64_t ia = ti*ichunk, ib = mag_vmin(ia + ichunk, n_idx); \
      mag_iter_t it; \
      mag_iter_init(&it, &indices->meta.coords, NULL, 0); \
      mag_i64_t step = mag_iter_inner_step(&it, 0); \
      mag_iter_rows_t rws; \
      mag_iter_rows_begin(&it, &rws, ia, ib); \
      while (mag_iter_rows_next(&it, &rws)) for (mag_i64_t t=0; t < rws.len; ++t) { \
        mag_i64_t g = bi[rws.off[0] + t*step]; \
        mag_index_wrap_or_fail("embedding", g, vocab_size); \
      } \
      return MAG_OK; \
    } \
    mag_i64_t chunk = (total + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_likely(mag_tensor_is_contiguous(weight) && mag_tensor_is_contiguous(indices))) { \
      mag_i64_t row_start = ra / row_size; \
      mag_i64_t row_end   = (rb - 1) / row_size; \
      for (mag_i64_t row = row_start; row <= row_end; ++row) { \
        mag_i64_t g = bi[row]; \
        mag_index_wrap_or_fail("embedding", g, vocab_size); \
        mag_i64_t dst_off = row*row_size; \
        mag_i64_t src_off = g  * row_size; \
        mag_i64_t a = (row == row_start) ? (ra - dst_off) : 0; \
        mag_i64_t b = (row == row_end)   ? (rb - dst_off) : row_size; \
        memcpy(br + dst_off + a, bx + src_off + a, (size_t)(b - a)*sizeof(mag_T(TF))); \
      } \
      return MAG_OK; \
    } \
    mag_i64_t cur_col = ra % row_size; \
    mag_i64_t cur_row = ra / row_size; \
    mag_i64_t cur_g; \
    { mag_i64_t idx_off = 0, tmp = cur_row; \
      for (mag_i64_t d = indices->meta.coords.rank-1; d >= 0; --d) { idx_off += (tmp % indices->meta.coords.shape[d])*indices->meta.coords.strides[d]; tmp /= indices->meta.coords.shape[d]; } \
      cur_g = bi[idx_off]; mag_index_wrap_or_fail("embedding", cur_g, vocab_size); \
    } \
    for (mag_i64_t flat = ra; flat < rb; ++flat) { \
      mag_i64_t w_off = cur_g*weight->meta.coords.strides[0]; \
      { mag_i64_t tmp2 = cur_col; \
        for (mag_i64_t d = weight->meta.coords.rank-1; d >= 1; --d) { w_off += (tmp2 % weight->meta.coords.shape[d])*weight->meta.coords.strides[d]; tmp2 /= weight->meta.coords.shape[d]; } \
      } \
      br[flat] = bx[w_off]; \
      if (++cur_col == row_size) { \
        cur_col = 0; ++cur_row; \
        if (mag_likely(cur_row < n_idx)) { \
          mag_i64_t idx_off = 0, tmp = cur_row; \
          for (mag_i64_t d = indices->meta.coords.rank-1; d >= 0; --d) { idx_off += (tmp % indices->meta.coords.shape[d])*indices->meta.coords.strides[d]; tmp /= indices->meta.coords.shape[d]; } \
          cur_g = bi[idx_off]; mag_index_wrap_or_fail("embedding", cur_g, vocab_size); \
        } \
      } \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_embedding)

#undef mag_gen_stub_embedding

#define mag_gen_stub_index_add(TF, CVT, ACC_T, MUL, FROM_ACC, IS_F32) \
  static MAG_HOTPROC mag_status_t mag_index_add_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)payload; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *src = payload->cmd->in[1]; \
    const mag_tensor_t *idx = payload->cmd->in[2]; \
    mag_T(TF) *bs = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(src); \
    const mag_i64_t *bi = (const mag_i64_t *)mag_tensor_data_ptr(idx); \
    mag_i64_t ax = payload->cmd->params->index_add.dim; \
    mag_f64_t alpha = payload->cmd->params->index_add.alpha; \
    if (ax < 0) ax += r->meta.coords.rank; \
    mag_assert2(ax >= 0 && ax < r->meta.coords.rank); \
    mag_i64_t ra = r->meta.coords.rank; \
    mag_i64_t rra = r->meta.coords.shape[ax]; \
    mag_i64_t total = src->meta.numel; \
    mag_i64_t nidx = idx->meta.numel; \
    mag_i64_t ist = idx->meta.coords.strides[0]; \
    for (mag_i64_t j=0; j < nidx; ++j) {\
      mag_i64_t g = bi[j*ist]; \
      mag_index_wrap_or_fail("index_add_", g, rra); \
    } \
    if (mag_likely(mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(src) && nidx > 0)) { \
      mag_i64_t inner = 1, outer = 1; \
      for (mag_i64_t d=ax+1; d < ra; ++d) inner *= r->meta.coords.shape[d]; \
      for (mag_i64_t d=0; d < ax; ++d) outer *= r->meta.coords.shape[d]; \
      mag_i64_t tc = payload->thread_num, ti = payload->thread_idx; \
      if (inner >= 64) { \
        mag_i64_t rows = outer*rra; \
        mag_i64_t ch = (rows + tc - 1)/tc; \
        mag_i64_t wa = mag_vmin(ti*ch, rows), wb = mag_vmin(wa + ch, rows); \
        for (mag_i64_t o = wa/rra; o*rra < wb; ++o) { \
          mag_i64_t ga = mag_vmax((mag_i64_t)0, wa - o*rra), gb = mag_vmin(rra, wb - o*rra); \
          mag_T(TF) *rbase = bs + o*rra*inner; \
          const mag_T(TF) *sbase = bx + o*nidx*inner; \
          for (mag_i64_t j=0; j < nidx; ++j) { \
            mag_i64_t g = bi[j*ist]; \
            if (g < 0) g += rra; \
            if (g < ga || g >= gb) continue; \
            mag_T(TF) *pd = rbase + g*inner; \
            const mag_T(TF) *ps = sbase + j*inner; \
            if (alpha == 1.0 && (IS_F32)) { \
              for (mag_i64_t k=0; k < inner; ++k) pd[k] = FROM_ACC((mag_f32_t)CVT(pd[k]) + (mag_f32_t)CVT(ps[k])); \
            } else { \
              for (mag_i64_t k=0; k < inner; ++k) pd[k] = FROM_ACC((ACC_T)(CVT(pd[k])) + (ACC_T)(MUL(CVT(ps[k]), alpha))); \
            } \
          } \
        } \
        return MAG_OK; \
      } \
      mag_i64_t work = outer*inner; \
      mag_i64_t ch = (work + tc - 1)/tc; \
      mag_i64_t wa = mag_vmin(ti*ch, work), wb = mag_vmin(wa + ch, work); \
      for (mag_i64_t w=wa; w < wb; ) { \
        mag_i64_t o = w/inner, k0 = w - o*inner; \
        mag_i64_t k1 = mag_vmin(inner, k0 + (wb - w)); \
        mag_T(TF) *rbase = bs + o*rra*inner; \
        const mag_T(TF) *sbase = bx + o*nidx*inner; \
        for (mag_i64_t j=0; j < nidx; ++j) { \
          mag_i64_t g = bi[j*ist]; \
          if (g < 0) g += rra; \
          mag_T(TF) *pd = rbase + g*inner; \
          const mag_T(TF) *ps = sbase + j*inner; \
          if (alpha == 1.0 && (IS_F32)) { \
            for (mag_i64_t k=k0; k < k1; ++k) pd[k] = FROM_ACC((mag_f32_t)CVT(pd[k]) + (mag_f32_t)CVT(ps[k])); \
          } else { \
            for (mag_i64_t k=k0; k < k1; ++k) pd[k] = FROM_ACC((ACC_T)(CVT(pd[k])) + (ACC_T)(MUL(CVT(ps[k]), alpha))); \
          } \
        } \
        w += k1 - k0; \
      } \
      return MAG_OK; \
    } \
    if (payload->thread_idx != 0) return MAG_OK; \
    for (mag_i64_t flat=0; flat < total; ++flat) { \
      mag_i64_t tmp = flat; \
      mag_i64_t sc[MAG_MAX_DIMS]; \
      for (mag_i64_t dx = ra-1; dx >= 0; --dx) { \
        sc[dx] = tmp % src->meta.coords.shape[dx]; \
        tmp /= src->meta.coords.shape[dx]; \
      } \
      mag_i64_t j = sc[ax]; \
      mag_i64_t idx_off = j*idx->meta.coords.strides[0]; \
      mag_i64_t g = bi[idx_off]; \
      mag_index_wrap_or_fail("index_add_", g, rra); \
      mag_i64_t src_off = 0; \
      for (mag_i64_t dx=0; dx < ra; ++dx) src_off += sc[dx]*src->meta.coords.strides[dx]; \
      sc[ax] = g; \
      mag_i64_t dst_off = 0; \
      for (mag_i64_t dx=0; dx < ra; ++dx) dst_off += sc[dx]*r->meta.coords.strides[dx]; \
      mag_bnd_chk(bs+dst_off, r->storage->base, r->storage->size); \
      mag_bnd_chk(bx+src_off, src->storage->base, src->storage->size); \
      bs[dst_off] = FROM_ACC((ACC_T)(CVT(bs[dst_off])) + (ACC_T)(MUL(CVT(bx[src_off]), alpha))); \
    } \
    return MAG_OK; \
  }

#define mag_index_add_mul_float(x, a) ((mag_f64_t)(x)*(a))
#define mag_index_add_mul_int(x, a) ((mag_i64_t)(x)*(mag_i64_t)(a))

mag_gen_stub_index_add(f32, mag_cvt_nop, mag_f64_t, mag_index_add_mul_float, mag_cvt_nop, 1)
mag_gen_stub_index_add(f16, mag_f16_to_f32, mag_f32_t, mag_index_add_mul_float, mag_f32_to_f16, 0)
mag_gen_stub_index_add(bf16, mag_bf16_to_f32, mag_f32_t, mag_index_add_mul_float, mag_f32_to_bf16, 0)
mag_gen_stub_index_add(f8e4m3fn, mag_f8e4m3fn_to_f32, mag_f32_t, mag_index_add_mul_float, mag_f32_to_f8e4m3fn, 0)
MAG_DTYPES_INT(mag_gen_stub_index_add, mag_cvt_nop, mag_i64_t, mag_index_add_mul_int, mag_cvt_nop, 0)

#undef mag_index_add_mul_int
#undef mag_index_add_mul_float
#undef mag_gen_stub_index_add

#define mag_gen_stub_scatter_body(T, OP) \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *src = payload->cmd->in[1]; \
    const mag_tensor_t *idx = payload->cmd->in[2]; \
    T *bs = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(src); \
    const mag_i64_t *bi = (const mag_i64_t *)mag_tensor_data_ptr(idx); \
    mag_i64_t axis = payload->cmd->params->scatter.dim; \
    if (axis < 0) axis += r->meta.coords.rank; \
    mag_i64_t rank = idx->meta.coords.rank; \
    mag_i64_t self_ax = r->meta.coords.shape[axis]; \
    mag_i64_t s_axis = idx->meta.coords.shape[axis]; \
    mag_i64_t total = idx->meta.numel; \
    if (mag_unlikely(total == 0)) return MAG_OK; \
    mag_i64_t num_rows = total/s_axis; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (num_rows + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, num_rows); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    mag_i64_t ist = idx->meta.coords.strides[axis]; \
    mag_i64_t xst = src->meta.coords.strides[axis]; \
    mag_i64_t rst = r->meta.coords.strides[axis]; \
    mag_i64_t c[MAG_MAX_DIMS]; \
    for (mag_i64_t row=ra; row < rb; ++row) { \
      mag_i64_t rem = row; \
      for (mag_i64_t d = rank-1; d >= 0; --d) { if (d == axis) continue; c[d] = rem % idx->meta.coords.shape[d]; rem /= idx->meta.coords.shape[d]; } \
      mag_i64_t idx_row = 0, src_row = 0, dst_row = 0; \
      for (mag_i64_t d=0; d < rank; ++d) { if (d == axis) continue; idx_row += c[d]*idx->meta.coords.strides[d]; src_row += c[d]*src->meta.coords.strides[d]; dst_row += c[d]*r->meta.coords.strides[d]; } \
      mag_u64_t bad = 0; \
      for (mag_i64_t j=0; j < s_axis; ++j) { mag_i64_t g = bi[idx_row + j*ist]; g += g < 0 ? self_ax : 0; bad |= (mag_u64_t)g >= (mag_u64_t)self_ax; } \
      if (mag_unlikely(bad)) for (mag_i64_t j=0; j < s_axis; ++j) { mag_i64_t g = bi[idx_row + j*ist]; mag_index_wrap_or_fail("scatter", g, self_ax); } \
      if (ist == 1 && xst == 1 && rst == 1) { \
        const mag_i64_t *pi = bi + idx_row; \
        for (mag_i64_t j=0; j < s_axis; ++j) { \
          mag_i64_t g = pi[j]; \
          g += g < 0 ? self_ax : 0; \
          mag_i64_t dst_off = dst_row + g; \
          mag_i64_t src_off = src_row + j; \
          OP; \
        } \
        continue; \
      } \
      for (mag_i64_t j=0; j < s_axis; ++j) { \
        mag_i64_t g = bi[idx_row + j*ist]; \
        g += g < 0 ? self_ax : 0; \
        mag_i64_t dst_off = dst_row + g*rst; \
        mag_i64_t src_off = src_row + j*xst; \
        mag_bnd_chk(bs+dst_off, r->storage->base, r->storage->size); \
        mag_bnd_chk(bx+src_off, src->storage->base, src->storage->size); \
        OP; \
      } \
    } \
    return MAG_OK;

#define mag_gen_stub_scatter(TF) \
  static MAG_HOTPROC mag_status_t mag_scatter_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_gen_stub_scatter_body(mag_T(TF), bs[dst_off] = bx[src_off]) \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_scatter)

#undef mag_gen_stub_scatter

#define mag_gen_stub_scatter_add(TF, CVT, ACC_T, FROM_ACC) \
  static MAG_HOTPROC mag_status_t mag_scatter_add_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_gen_stub_scatter_body(mag_T(TF), bs[dst_off] = FROM_ACC((ACC_T)(CVT(bs[dst_off])) + (ACC_T)(CVT(bx[src_off])))) \
  }

#define mag_gen_stub_scatter_add_f_(TF) mag_gen_stub_scatter_add(TF, mag_##TF##_to_f32, mag_f32_t, mag_f32_to_##TF)
MAG_DTYPES_FLOAT(mag_gen_stub_scatter_add_f_)
MAG_DTYPES_INT(mag_gen_stub_scatter_add, mag_cvt_nop, mag_i64_t, mag_cvt_nop)

#undef mag_gen_stub_scatter_add
#undef mag_gen_stub_scatter_add_f_
#undef mag_gen_stub_scatter_body
