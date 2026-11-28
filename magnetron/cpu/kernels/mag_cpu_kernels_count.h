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

#define mag_nz_vmask_none(p) mag_vmask32_zero()
#define mag_nz_vmask_none_ok 0
#define mag_nz_vmask_f32(p) mag_vf32_cmpne(mag_vf32_loadu(p), mag_vf32_zero())
#define mag_nz_vmask_f32_ok 1
#define mag_nz_vmask_f16(p) mag_vf32_cmpne(mag_vf32_loadu_f16(p), mag_vf32_zero())
#define mag_nz_vmask_f16_ok 1
#define mag_nz_vmask_bf16(p) mag_vf32_cmpne(mag_vf32_loadu_bf16(p), mag_vf32_zero())
#define mag_nz_vmask_bf16_ok 1
#define mag_nz_vmask_e4m3fn(p) mag_vf32_cmpne(mag_vf32_loadu_float8_e4m3fn(p), mag_vf32_zero())
#define mag_nz_vmask_e4m3fn_ok 1
#define mag_nz_vmask_b32(p) mag_vmask32_not(mag_vi32_cmpeq(mag_vi32_loadu((const int32_t *)(p)), mag_vi32_zero()))
#define mag_nz_vmask_b32_ok 1

#define mag_gen_stub_nonzero(T, TF, IS_NZ, VNZ) \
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
      int64_t i0 = a; \
      if (VNZ##_ok) for (; i0+MAG_VF32_LANES <= b; i0 += MAG_VF32_LANES) n += mag_vmask32_popcount(VNZ(bx+i0)); \
      for (; i0 < b; ++i0) n += IS_NZ(bx[i0]) != 0; \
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
      int64_t end = mag_vmin(pos + n, cap); \
      if (rank == 1) { \
        int64_t i = a; \
        if (VNZ##_ok) for (; pos+MAG_VF32_LANES <= end && i+MAG_VF32_LANES <= b; i += MAG_VF32_LANES) pos += mag_vmask32_compress_iota_i64(br+pos, i, VNZ(bx+i)); \
        for (; pos < end; ++i) { br[pos] = i; pos += IS_NZ(bx[i]) != 0; } \
        return MAG_OK; \
      } \
      if (rank == 2) { \
        int64_t cols = x->meta.coords.shape[1]; \
        int64_t i0 = idx[0], i1 = idx[1]; \
        const T *px = bx + a; \
        while (pos < end) { \
          int64_t lim = mag_vmin(cols, i1 + (b - (px - bx))); \
          for (; i1 < lim && pos < end; ++i1, ++px) { int64_t *row = br + 2*pos; row[0] = i0; row[1] = i1; pos += IS_NZ(*px) != 0; } \
          i1 = 0; ++i0; \
        } \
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

mag_gen_stub_nonzero(float, float32, mag_nonzero_pred_arith, mag_nz_vmask_f32)
mag_gen_stub_nonzero(mag_float16_t, float16, mag_nonzero_pred_bits16, mag_nz_vmask_f16)
mag_gen_stub_nonzero(mag_bfloat16_t, bfloat16, mag_nonzero_pred_bits16, mag_nz_vmask_bf16)
mag_gen_stub_nonzero(mag_float8_e4m3fn_t, float8_e4m3fn, mag_nonzero_pred_bits8, mag_nz_vmask_e4m3fn)
mag_gen_stub_nonzero(uint8_t, uint8, mag_nonzero_pred_arith, mag_nz_vmask_none)
mag_gen_stub_nonzero(int8_t, int8, mag_nonzero_pred_arith, mag_nz_vmask_none)
mag_gen_stub_nonzero(uint16_t, uint16, mag_nonzero_pred_arith, mag_nz_vmask_none)
mag_gen_stub_nonzero(int16_t, int16, mag_nonzero_pred_arith, mag_nz_vmask_none)
mag_gen_stub_nonzero(uint32_t, uint32, mag_nonzero_pred_arith, mag_nz_vmask_b32)
mag_gen_stub_nonzero(int32_t, int32, mag_nonzero_pred_arith, mag_nz_vmask_b32)
mag_gen_stub_nonzero(uint64_t, uint64, mag_nonzero_pred_arith, mag_nz_vmask_none)
mag_gen_stub_nonzero(int64_t, int64, mag_nonzero_pred_arith, mag_nz_vmask_none)

#undef mag_gen_stub_nonzero
#undef mag_nonzero_pred_arith
#undef mag_nonzero_pred_bits16
#undef mag_nonzero_pred_bits8
#undef mag_nz_vmask_none
#undef mag_nz_vmask_none_ok
#undef mag_nz_vmask_f32
#undef mag_nz_vmask_f32_ok
#undef mag_nz_vmask_f16
#undef mag_nz_vmask_f16_ok
#undef mag_nz_vmask_bf16
#undef mag_nz_vmask_bf16_ok
#undef mag_nz_vmask_e4m3fn
#undef mag_nz_vmask_e4m3fn_ok
#undef mag_nz_vmask_b32
#undef mag_nz_vmask_b32_ok
