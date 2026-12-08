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

#define mag_ordkey_f8(x) mag_ordkey_f32(mag_float8_e4m3fn_to_float32(x)) /* Backend specific fp8 decode */

typedef struct mag_topk_ent_t { mag_u64_t key; mag_i64_t idx; } mag_topk_ent_t;

static mag_i32_t mag_topk_ent_cmp(const void *a, const void *b) {
  const mag_topk_ent_t *x = a, *y = b;
  if (x->key != y->key) return x->key > y->key ? -1 : 1;
  return (x->idx > y->idx) - (x->idx < y->idx);
}

static MAG_AINLINE void mag_topk_insert(mag_topk_ent_t *best, mag_i64_t k, mag_i64_t *filled, mag_u64_t key, mag_i64_t idx) {
  mag_i64_t n = *filled;
  if (n == k) {
    if (!mag_topk_better(key, idx, best[k-1].key, best[k-1].idx)) return;
    n = k-1;
  } else ++*filled;
  mag_i64_t ins = n;
  while (ins > 0 && mag_topk_better(key, idx, best[ins-1].key, best[ins-1].idx)) { best[ins] = best[ins-1]; --ins; }
  best[ins].key = key;
  best[ins].idx = idx;
}

static void mag_topk_select(mag_topk_ent_t *a, mag_i64_t n, mag_i64_t k) {
  mag_i64_t lo = 0, hi = n-1;
  while (hi > lo) {
    mag_i64_t mid = lo + ((hi-lo)>>1);
    mag_topk_ent_t x = a[lo], y = a[mid], z = a[hi], pv;
    if (mag_topk_better(x.key, x.idx, y.key, y.idx)) { mag_topk_ent_t t = x; x = y; y = t; }
    if (mag_topk_better(y.key, y.idx, z.key, z.idx)) { y = z; if (mag_topk_better(y.key, y.idx, x.key, x.idx)) y = x; }
    pv = y;
    mag_i64_t i = lo, j = hi;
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

static void mag_topk_sort(mag_topk_ent_t *a, mag_i64_t n) {
  if (n > 64) { qsort(a, (size_t)n, sizeof(*a), &mag_topk_ent_cmp); return; }
  for (mag_i64_t i=1; i < n; ++i) {
    mag_topk_ent_t v = a[i];
    mag_i64_t j = i;
    while (j > 0 && mag_topk_better(v.key, v.idx, a[j-1].key, a[j-1].idx)) { a[j] = a[j-1]; --j; }
    a[j] = v;
  }
}

static MAG_AINLINE void mag_topk_sift_down(mag_topk_ent_t *h, mag_i64_t n, mag_i64_t i) {
  mag_topk_ent_t v = h[i];
  for (;;) {
    mag_i64_t c = (i<<1)+1;
    if (c >= n) break;
    if (c+1 < n && mag_topk_better(h[c].key, h[c].idx, h[c+1].key, h[c+1].idx)) ++c;
    if (!mag_topk_better(v.key, v.idx, h[c].key, h[c].idx)) break;
    h[i] = h[c];
    i = c;
  }
  h[i] = v;
}

#define MAG_TOPK_INSERT_MAX 16

#define mag_gen_stub_topk(TF, KEY) \
  static mag_i64_t mag_topk_scan_##TF(const mag_T(TF) *px, mag_i64_t sx, mag_i64_t p0, mag_i64_t p1, mag_i64_t k, bool largest, mag_topk_ent_t *out) { \
    mag_u64_t inv = largest ? 0 : MAG_U64_MAX; \
    mag_i64_t n = p1 - p0; \
    if (n <= 0) return 0; \
    if (k > MAG_TOPK_INSERT_MAX && k*8 <= n) { \
      for (mag_i64_t p=p0; p < p0+k; ++p) { out[p-p0].key = KEY(px[p*sx]) ^ inv; out[p-p0].idx = p; } \
      for (mag_i64_t i=k/2-1; i >= 0; --i) mag_topk_sift_down(out, k, i); \
      mag_i64_t p = p0+k; \
      if (sx == 1) { \
        mag_u64_t kb[256]; \
        for (; p+256 <= p1; p += 256) { \
          mag_u64_t mx = 0; \
          for (mag_i64_t j=0; j < 256; ++j) { mag_u64_t key = KEY(px[p+j]) ^ inv; kb[j] = key; mx = key > mx ? key : mx; } \
          if (mag_likely(mx <= out[0].key)) continue; \
          for (mag_i64_t j=0; j < 256; ++j) { \
            if (kb[j] <= out[0].key) continue; \
            out[0].key = kb[j]; out[0].idx = p+j; \
            mag_topk_sift_down(out, k, 0); \
          } \
        } \
      } \
      for (; p < p1; ++p) { \
        mag_u64_t key = KEY(px[p*sx]) ^ inv; \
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
      for (mag_i64_t p=p0; p < p1; ++p) { all[p-p0].key = KEY(px[p*sx])^inv; all[p-p0].idx = p; } \
      mag_i64_t m = mag_vmin(k, n); \
      if (m < n) mag_topk_select(all, n, m); \
      mag_topk_sort(all, m); \
      memcpy(out, all, (size_t)m*sizeof(*all)); \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return m; \
    } \
    mag_i64_t filled = 0; \
    mag_i64_t p = p0; \
    for (; p < p1 && filled < k; ++p) mag_topk_insert(out, k, &filled, KEY(px[p*sx]) ^ inv, p); \
    mag_u64_t worst = out[k-1].key; \
    if (sx == 1) { \
      mag_u64_t kb[256]; \
      for (; p+256 <= p1; p += 256) { \
        mag_u64_t mx = 0; \
        for (mag_i64_t j=0; j < 256; ++j) { mag_u64_t key = KEY(px[p+j])^inv; kb[j] = key; mx = key > mx ? key : mx; } \
        if (mag_likely(mx <= worst)) continue; \
        for (mag_i64_t j=0; j < 256; ++j) { \
          if (kb[j] <= worst) continue; \
          mag_topk_insert(out, k, &filled, kb[j], p+j); \
          worst = out[k-1].key; \
        } \
      } \
      for (; p < p1; ++p) { \
        mag_u64_t key = KEY(px[p]) ^ inv; \
        if (mag_likely(key <= worst)) continue; \
        mag_topk_insert(out, k, &filled, key, p); \
        worst = out[k-1].key; \
      } \
    } else { \
      for (; p < p1; ++p) { \
        mag_u64_t key = KEY(px[p*sx]) ^ inv; \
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
    mag_i64_t k = payload->cmd->params->topk.k; \
    mag_i64_t dim = payload->cmd->params->topk.dim; \
    bool largest = payload->cmd->params->topk.largest; \
    const mag_i64_t R = x->meta.coords.rank; \
    mag_assert2(R > 0 && dim >= 0 && dim < R); \
    const mag_i64_t dim_size = x->meta.coords.shape[dim]; \
    mag_assert2(k > 0 && k <= dim_size); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_T(TF) *bv = (mag_T(TF) *)mag_tensor_data_ptr_mut(v); \
    mag_i64_t *bi = (mag_i64_t *)mag_tensor_data_ptr_mut(idx); \
    const mag_i64_t tc = payload->thread_num; \
    const mag_i64_t ti = payload->thread_idx; \
    const mag_i64_t outer_count = x->meta.numel / dim_size; \
    if (outer_count <= 0) return MAG_OK; \
    const mag_i64_t sx = x->meta.coords.strides[dim]; \
    const mag_i64_t sv = v->meta.coords.strides[dim]; \
    const mag_i64_t si = idx->meta.coords.strides[dim]; \
    mag_i64_t oshape[MAG_MAX_DIMS], oxs[MAG_MAX_DIMS], ovs[MAG_MAX_DIMS], ois[MAG_MAX_DIMS]; \
    mag_i64_t orank = 0; \
    for (mag_i64_t d=0; d < R; ++d) { \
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
    if (outer_count == 1 && tc > 1 && (size_t)tc*(size_t)k*sizeof(mag_topk_ent_t) + (size_t)tc*sizeof(mag_i64_t) <= MAG_CPU_OP_SCRATCH_SIZE) { \
      mag_i64_t ch = (dim_size + tc - 1)/tc; \
      mag_i64_t p0 = mag_vmin(ti*ch, dim_size), p1 = mag_vmin(p0 + ch, dim_size); \
      mag_topk_ent_t *parts = (mag_topk_ent_t *)payload->tile_sched->scratch; \
      mag_i64_t *counts = (mag_i64_t *)(parts + tc*k); \
      counts[ti] = mag_topk_scan_##TF(bx, sx, p0, p1, k, largest, parts + ti*k); \
      if (mag_atomic64_fetch_add(&payload->tile_sched->arrive, 1, MAG_MO_ACQ_REL) == tc-1) { \
        mag_i64_t filled = 0; \
        for (mag_i64_t t=0; t < tc; ++t) \
          for (mag_i64_t j=0; j < counts[t]; ++j) mag_topk_insert(best, k, &filled, parts[t*k+j].key, parts[t*k+j].idx); \
        for (mag_i64_t r=0; r < filled; ++r) { bv[r*sv] = bx[best[r].idx*sx]; bi[r*si] = best[r].idx; } \
      } \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return MAG_OK; \
    } \
    const mag_i64_t chunk = (outer_count + tc - 1)/tc; \
    const mag_i64_t oa = ti*chunk; \
    const mag_i64_t ob = mag_vmin(oa + chunk, outer_count); \
    for (mag_i64_t row=oa; row < ob; ++row) { \
      mag_i64_t rtmp = row, offx = 0, offv = 0, offi = 0; \
      for (mag_i64_t t=orank-1; t >= 0; --t) { \
        mag_i64_t c = rtmp % oshape[t]; \
        rtmp /= oshape[t]; \
        offx += c*oxs[t]; offv += c*ovs[t]; offi += c*ois[t]; \
      } \
      const mag_T(TF) *px = bx + offx; \
      mag_i64_t filled = mag_topk_scan_##TF(px, sx, 0, dim_size, k, largest, best); \
      for (mag_i64_t r=0; r < filled; ++r) { bv[offv + r*sv] = px[best[r].idx*sx]; bi[offi + r*si] = best[r].idx; } \
    } \
    mag_scratch_arena_reset(&mag_tls_arena, mark); \
    return MAG_OK; \
  }

mag_gen_stub_topk(float32, mag_ordkey_f32)
mag_gen_stub_topk(float16, mag_ordkey_f16)
mag_gen_stub_topk(bfloat16, mag_ordkey_bf16)
mag_gen_stub_topk(float8_e4m3fn, mag_ordkey_f8)
mag_gen_stub_topk(uint8, mag_ordkey_u)
mag_gen_stub_topk(int8, mag_ordkey_s8)
mag_gen_stub_topk(uint16, mag_ordkey_u)
mag_gen_stub_topk(int16, mag_ordkey_s16)
mag_gen_stub_topk(uint32, mag_ordkey_u)
mag_gen_stub_topk(int32, mag_ordkey_s32)
mag_gen_stub_topk(uint64, mag_ordkey_u)
mag_gen_stub_topk(int64, mag_ordkey_s64)

#undef mag_gen_stub_topk

#define mag_gen_stub_sort(TF, KT, KEY, KBITS) \
  static MAG_HOTPROC mag_status_t mag_sort_impl_##TF(mag_error_t *err, const mag_kernel_payload_t *payload, bool with_values) { \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_tensor_t *v = with_values ? payload->cmd->out[0] : NULL; \
    mag_tensor_t *idx = payload->cmd->out[with_values ? 1 : 0]; \
    mag_i64_t dim = payload->cmd->params->sort.dim; \
    bool desc = payload->cmd->params->sort.descending; \
    mag_i64_t R = x->meta.coords.rank; \
    mag_assert2(R > 0 && dim >= 0 && dim < R); \
    if (x->meta.numel == 0) return MAG_OK; \
    mag_i64_t n = x->meta.coords.shape[dim]; \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_T(TF) *bv = v ? (mag_T(TF) *)mag_tensor_data_ptr_mut(v) : NULL; \
    mag_i64_t *bi = (mag_i64_t *)mag_tensor_data_ptr_mut(idx); \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t outer_count = x->meta.numel / n; \
    mag_i64_t sx = x->meta.coords.strides[dim]; \
    mag_i64_t svd = v ? v->meta.coords.strides[dim] : 0; \
    mag_i64_t sid = idx->meta.coords.strides[dim]; \
    mag_i64_t oshape[MAG_MAX_DIMS], oxs[MAG_MAX_DIMS], ovs[MAG_MAX_DIMS], ois[MAG_MAX_DIMS]; \
    mag_i64_t orank = 0; \
    for (mag_i64_t d=0; d < R; ++d) { \
      if (d == dim) continue; \
      oshape[orank] = x->meta.coords.shape[d]; \
      oxs[orank] = x->meta.coords.strides[d]; \
      ovs[orank] = v ? v->meta.coords.strides[d] : 0; \
      ois[orank] = idx->meta.coords.strides[d]; \
      ++orank; \
    } \
    mag_i64_t chunk = (outer_count + tc - 1)/tc; \
    mag_i64_t oa = ti*chunk; \
    mag_i64_t ob = mag_vmin(oa + chunk, outer_count); \
    if (oa >= ob) return MAG_OK; \
    size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
    size_t k_nb = mag_align_up((size_t)n*sizeof(KT), MAG_MM_SCRATCH_ALIGN); \
    size_t p_nb = mag_align_up((size_t)n*sizeof(mag_i64_t), MAG_MM_SCRATCH_ALIGN); \
    mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, 2*k_nb + 2*p_nb); \
    if (mag_unlikely(!blk)) { \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
      return mag_set_error(err, MAG_ERR_OOM, "sort: failed to allocate scratch buffer for n=%" PRIi64 ".", n); \
    } \
    const KT inv = desc ? (KT)((KBITS) >= 64 ? ~UINT64_C(0) : ((UINT64_C(1) << ((KBITS) & 63)) - 1)) : (KT)0; \
    enum { npass = (KBITS)/8 }; \
    for (mag_i64_t row=oa; row < ob; ++row) { \
      mag_i64_t rtmp = row, offx = 0, offv = 0, offi = 0; \
      for (mag_i64_t t=orank-1; t >= 0; --t) { \
        mag_i64_t c = rtmp % oshape[t]; \
        rtmp /= oshape[t]; \
        offx += c*oxs[t]; offv += c*ovs[t]; offi += c*ois[t]; \
      } \
      const mag_T(TF) *px = bx + offx; \
      KT *k0 = (KT *)blk, *k1 = (KT *)(blk + k_nb); \
      mag_i64_t *p0 = (mag_i64_t *)(blk + 2*k_nb), *p1 = (mag_i64_t *)(blk + 2*k_nb + p_nb); \
      mag_u32_t hist[npass][256]; \
      memset(hist, 0, sizeof(hist)); \
      for (mag_i64_t i=0; i < n; ++i) { \
        KT key = (KT)(KEY(px[i*sx])) ^ inv; \
        k0[i] = key; \
        p0[i] = i; \
        for (mag_i32_t ps=0; ps < npass; ++ps) ++hist[ps][(key >> (8*ps)) & 0xff]; \
      } \
      for (mag_i32_t ps=0; ps < npass; ++ps) { \
        mag_u32_t *h = hist[ps]; \
        bool trivial = false; \
        for (mag_i32_t b=0; b < 256; ++b) if (h[b] == (mag_u32_t)n) { trivial = true; break; } \
        if (trivial) continue; \
        mag_u32_t off = 0; \
        for (mag_i32_t b=0; b < 256; ++b) { mag_u32_t c = h[b]; h[b] = off; off += c; } \
        mag_i32_t sh = 8*ps; \
        for (mag_i64_t i=0; i < n; ++i) { \
          KT key = k0[i]; \
          mag_u32_t pos = h[(key >> sh) & 0xff]++; \
          k1[pos] = key; \
          p1[pos] = p0[i]; \
        } \
        KT *kt = k0; k0 = k1; k1 = kt; \
        mag_i64_t *pt = p0; p0 = p1; p1 = pt; \
      } \
      mag_i64_t *pi = bi + offi; \
      if (sid == 1) memcpy(pi, p0, (size_t)n*sizeof(mag_i64_t)); \
      else for (mag_i64_t r=0; r < n; ++r) pi[r*sid] = p0[r]; \
      if (bv) { \
        mag_T(TF) *pv = bv + offv; \
        for (mag_i64_t r=0; r < n; ++r) pv[r*svd] = px[p0[r]*sx]; \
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

mag_gen_stub_sort(float32, mag_u32_t, mag_ordkey_f32, 32)
mag_gen_stub_sort(float16, mag_u32_t, mag_ordkey_f16, 16)
mag_gen_stub_sort(bfloat16, mag_u32_t, mag_ordkey_bf16, 16)
mag_gen_stub_sort(float8_e4m3fn, mag_u32_t, mag_ordkey_f8, 32)
mag_gen_stub_sort(uint8, mag_u32_t, mag_ordkey_u, 8)
mag_gen_stub_sort(int8, mag_u32_t, mag_ordkey_s8, 8)
mag_gen_stub_sort(uint16, mag_u32_t, mag_ordkey_u, 16)
mag_gen_stub_sort(int16, mag_u32_t, mag_ordkey_s16, 16)
mag_gen_stub_sort(uint32, mag_u32_t, mag_ordkey_u, 32)
mag_gen_stub_sort(int32, mag_u32_t, mag_ordkey_s32, 32)
mag_gen_stub_sort(uint64, mag_u64_t, mag_ordkey_u, 64)
mag_gen_stub_sort(int64, mag_u64_t, mag_ordkey_s64, 64)

#undef mag_gen_stub_sort
