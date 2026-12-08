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

/* Generate N bernoulli distributed booleans. */
static void MAG_AINLINE mag_vrand_bernoulli_bool(mag_philox4x32_stream_t *prng, mag_i64_t numel, mag_u8_t *restrict o, mag_f32_t p) {
  if (mag_unlikely(p <= 0.0f)) {
    memset(o, 0, sizeof(*o)*numel);
    return;
  }
  if (mag_unlikely(p >= 1.0f)) {
    for (mag_i64_t i=0; i < numel; ++i) o[i] = 1;
    return;
  }
  mag_u32_t thresh = (mag_u32_t)(p*4294967296.f); /* 2^32 */
  mag_i64_t i=0;
  for (; i+3 < numel; i += 4) {
    mag_philox4x32_uint32x4_t r = mag_philox4x32_next_uint32x4(prng);
    for (mag_i32_t j=0; j < 4; ++j)
      o[i+j] = r.v[j] < thresh;
  }
  if (i < numel) {
    mag_philox4x32_uint32x4_t r = mag_philox4x32_next_uint32x4(prng);
    for (mag_i64_t t=0; i < numel; ++i, ++t)
      o[i] = r.v[t] < thresh;
  }
}

#define mag_gen_vrand_uniform_int(TF) \
  static MAG_HOTPROC void mag_vrand_uniform_##TF(mag_philox4x32_stream_t *prng, mag_i64_t numel, mag_T(TF) *restrict o, mag_T(TF) min, mag_T(TF) max) {                                                                  \
    mag_dt(uint, TF) umin = (mag_dt(uint, TF))min; \
    mag_dt(uint, TF) umax = (mag_dt(uint, TF))max; \
    mag_u64_t span64 = (mag_u64_t)((mag_dt(uint, TF))(umax - umin))+1ull; \
    if (!span64) { \
      for (mag_i64_t i=0; i < numel; ++i) { \
        mag_dt(uint, TF) r = (mag_dt(uint, TF))mag_philox4x32_next_uint64(prng); \
        o[i] = (mag_T(TF))r; \
      } \
      return; \
    } \
    if (sizeof(mag_dt(uint, TF)) <= 4) { \
      mag_u32_t span = (mag_u32_t)span64; \
      mag_u32_t thresh = (mag_u32_t)(0u-span)%span; \
      for (mag_i64_t i=0; i < numel; ++i) { \
        for (;;) { \
          mag_u32_t x = mag_philox4x32_next_uint32(prng); \
          mag_u64_t m = (mag_u64_t)x * (mag_u64_t)span; \
          mag_u32_t lo = (mag_u32_t)m; \
          if (mag_unlikely(lo < thresh)) continue; \
          mag_u32_t hi = (mag_u32_t)(m>>32); \
          mag_dt(uint, TF) v = (mag_dt(uint, TF))((mag_u32_t)umin + hi); \
          o[i] = (mag_T(TF))v; \
          break; \
        } \
      } \
    } else { \
      mag_u64_t span = span64; \
      mag_u64_t thresh = (mag_u64_t)(0ull-span)%span; \
      for (mag_i64_t i=0; i < numel; ++i) { \
        for (;;) { \
          mag_u64_t x = mag_philox4x32_next_uint64(prng); \
          mag_u128_t m = mag_uint128_mul128(x, span); \
          mag_u64_t lo = mag_uint128_lo(m), hi = mag_uint128_hi(m); \
          if (mag_unlikely(lo < thresh)) continue; \
          mag_dt(uint, TF) v = (mag_dt(uint, TF))(umin + hi); \
          o[i] = (mag_T(TF))v; \
          break; \
        } \
      } \
    } \
  }

MAG_DTYPES_INT(mag_gen_vrand_uniform_int)

#undef mag_gen_vrand_uniform_int

#define mag_gen_stub_fill_rand(TF, D) \
  static MAG_HOTPROC mag_status_t mag_fill_rand_##D##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_dt(wide, TF) min = (mag_dt(wide, TF))mag_dt_scalar_as(TF, payload->cmd->params->uniform.low); \
    mag_dt(wide, TF) max = (mag_dt(wide, TF))mag_dt_scalar_as(TF, payload->cmd->params->uniform.high); \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    mag_philox4x32_stream_t *prng = payload->prng; \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      mag_vrand_##D##_##TF(prng, rb-ra, br+ra, min, max); \
      return MAG_OK; \
    } \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      mag_vrand_##D##_##TF(prng, 1, br+ri, min, max); \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_INT(mag_gen_stub_fill_rand, uniform)

#undef mag_gen_stub_fill_rand

#define mag_gen_stub_fill_rand_fp_simd_only(TF, D) \
  static MAG_HOTPROC mag_status_t mag_fill_rand_##D##_##TF( \
    mag_error_t *err, const mag_kernel_payload_t *payload \
  ) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_f32_t min = (mag_f32_t)mag_dt_scalar_as(TF, payload->cmd->params->uniform.low); /* todo: this works because normal params has name bit layout  ut wtf, fix it */ \
    mag_f32_t max = (mag_f32_t)mag_dt_scalar_as(TF, payload->cmd->params->uniform.high); \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    mag_philox4x32_stream_t *prng = payload->prng; \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t block = MAG_VF32_LANES<<2; \
    mag_i64_t blocks = (total+block-1)/block; \
    mag_i64_t chunk_blocks = (blocks+tc-1)/tc; \
    mag_i64_t ba = ti*chunk_blocks; \
    mag_i64_t bb = mag_vmin(ba+chunk_blocks, blocks); \
    mag_i64_t ra = ba*block; \
    mag_i64_t rb = mag_vmin(bb*block, total); \
    mag_u64_t seed = ((mag_u64_t)prng->key.v[1]<<32)|prng->key.v[0]; \
    mag_u64_t subseq = ((mag_u64_t)prng->ctr.v[3]<<32)|prng->ctr.v[2]; \
    mag_u64_t base = ((mag_u64_t)prng->ctr.v[1]<<32)|prng->ctr.v[0]; \
    mag_u64_t next = base + (mag_u64_t)blocks*MAG_VF32_LANES; \
    prng->ctr.v[0] = (mag_u32_t)next; \
    prng->ctr.v[1] = (mag_u32_t)(next>>32); \
    prng->idx = 4; \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    mag_u64_t counter = base + (mag_u64_t)ba*MAG_VF32_LANES; \
    if (mag_tensor_is_contiguous(r)) { \
      mag_vrand_##D##_##TF##_simd(seed, subseq, counter, rb - ra, br + ra, min, max); \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      mag_u64_t elem_block = (mag_u64_t)i/(MAG_VF32_LANES<<2); \
      mag_u64_t elem_off = (mag_u64_t)i%(MAG_VF32_LANES<<2); \
      mag_T(TF) tmp[4*MAG_VF32_LANES]; \
      mag_vrand_##D##_##TF##_simd( \
        seed, subseq, base + elem_block*MAG_VF32_LANES, \
        MAG_VF32_LANES<<2, tmp, min, max \
      ); \
      br[ri] = tmp[elem_off]; \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_fill_rand_fp_simd_only, uniform)

MAG_DTYPES_FLOAT(mag_gen_stub_fill_rand_fp_simd_only, normal)

#undef mag_gen_stub_fill_rand_fp_simd_only

static MAG_HOTPROC mag_status_t mag_fill_rand_bernoulli_bool(mag_error_t *err, const mag_kernel_payload_t *payload) {
  (void)err;
  mag_tensor_t *r = payload->cmd->out[0];
  mag_f32_t p = (mag_f32_t)payload->cmd->params->bernoulli.p;
  mag_u8_t *b_r = (mag_u8_t *)mag_tensor_data_ptr_mut(r);
  mag_i64_t numel = r->meta.numel;
  if (mag_tensor_is_contiguous(r)) {
    mag_vrand_bernoulli_bool(payload->prng, numel, b_r, p);
    return MAG_OK;
  }
  mag_u8_t tmp[512];
  mag_coords_iter_t cr;
  mag_coords_iter_init(&cr, &r->meta.coords); /* TODO fix this */
  for (mag_i64_t i=0; i < numel; i += (mag_i64_t)sizeof(tmp)) {
    mag_i64_t n = mag_vmin((mag_i64_t)sizeof(tmp), numel-i);
    mag_vrand_bernoulli_bool(payload->prng, n, tmp, p);
    for (mag_i64_t j=0; j < n; ++j) {
      mag_i64_t off = mag_coords_iter_to_offset(&cr, i+j);
      mag_bnd_chk(b_r+off, r->storage->base, r->storage->size);
      b_r[off] = tmp[j];
    }
  }
  return MAG_OK;
}

#define mag_gen_stub_rand_perm(TF, CVT) \
  static MAG_HOTPROC mag_status_t mag_rand_perm_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    mag_i64_t numel = r->meta.numel; \
    mag_philox4x32_stream_t *prng = payload->prng; \
    if (mag_tensor_is_contiguous(r)) { \
      for (mag_i64_t i=0; i < numel; ++i) { \
        mag_bnd_chk(br+i, r->storage->base, r->storage->size); \
        br[i] = CVT((mag_i64_t)i); \
      } \
      for (mag_i64_t i=0; i < numel-1; ++i) { \
        mag_i64_t j = i+(mag_i64_t)(mag_philox4x32_next_uint64(prng)%(mag_u64_t)(numel-i)); \
        mag_bnd_chk(br+j, r->storage->base, r->storage->size); \
        mag_T(TF) tmp = br[i]; \
        br[i] = br[j]; \
        br[j] = tmp; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t it; \
    mag_coords_iter_init(&it, &r->meta.coords); \
    for (mag_i64_t i=0; i < numel; ++i) { \
      mag_i64_t off = mag_coords_iter_to_offset(&it, i); \
      mag_bnd_chk(br+off, r->storage->base, r->storage->size); \
      br[off] = CVT((mag_i64_t)i); \
    } \
    for (mag_i64_t i=0; i < numel-1; ++i) { \
      mag_i64_t j = i+(mag_i64_t)(mag_philox4x32_next_uint64(prng)%(mag_u64_t)(numel-i)); \
      mag_i64_t off_i = mag_coords_iter_to_offset(&it, i); \
      mag_i64_t off_j = mag_coords_iter_to_offset(&it, j); \
      mag_bnd_chk(br+off_i, r->storage->base, r->storage->size); \
      mag_bnd_chk(br+off_j, r->storage->base, r->storage->size); \
      mag_T(TF) tmp = br[off_i]; \
      br[off_i] = br[off_j]; \
      br[off_j] = tmp; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_rand_perm(uint8, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(int8, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(uint16, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(int16, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(uint32, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(int32, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(uint64, mag_cvt_nop)
mag_gen_stub_rand_perm(int64, mag_cvt_nop)
#undef mag_gen_stub_rand_perm

typedef struct mag_discrete_sample_pair_t {
  mag_f32_t score;
  mag_i64_t idx;
} mag_discrete_sample_pair_t;

static mag_i32_t mag_discrete_sample_pair_cmp(const void *a, const void *b) {
  const mag_discrete_sample_pair_t *A = a;
  const mag_discrete_sample_pair_t *B = b;
  return A->score < B->score ? 1 : A->score > B->score ? -1 : 0;
}

#define mag_gen_stub_multinomial(TF) \
  static mag_status_t MAG_HOTPROC mag_multinomial_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64); \
    mag_i64_t *br = (mag_i64_t *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    mag_i64_t num_samples = payload->cmd->params->multinomial.samples; \
    mag_philox4x32_stream_t *rng = payload->prng; \
    mag_i64_t K = x->meta.coords.shape[x->meta.coords.rank-1]; \
    if (mag_unlikely(K <= 0)) return MAG_OK; \
    mag_i64_t B = x->meta.numel / K; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (B + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, B); \
    for (mag_i64_t b=ra; b < rb; ++b) { \
      const mag_T(TF) *w = bx + b*K; \
      mag_i64_t *o = br + b*num_samples; \
      mag_f32_t sumw = .0f; \
      mag_i64_t nnz = 0; \
      for (mag_i64_t i=0; i < K; ++i) { \
        mag_f32_t wi = mag_dt(to_f32, TF)(w[i]); \
        if (!isfinite(wi) || wi <= .0f) wi = .0f; \
        sumw += wi; \
        if (wi > .0f) ++nnz; \
      } \
      if (!(sumw > .0f) || nnz == 0) { \
        for (mag_i64_t s=0; s < num_samples; ++s) o[s] = -1; \
        continue; \
      } \
      if (payload->cmd->params->multinomial.replacement) { \
        size_t cmark = mag_scratch_arena_mark(&mag_tls_arena); \
        mag_f64_t *cdf = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)K*sizeof(*cdf)); \
        if (mag_unlikely(!cdf)) \
          return mag_set_error(err, MAG_ERR_OOM, "multinomial: failed to allocate scratch buffer for %" PRIi64 " entries.", K); \
        mag_f64_t acc = 0.0; \
        mag_i64_t last = 0; \
        for (mag_i64_t i=0; i < K; ++i) { \
          mag_f32_t wi = mag_dt(to_f32, TF)(w[i]); \
          if (isfinite(wi) && wi > .0f) { acc += wi; last = i; } \
          cdf[i] = acc; \
        } \
        for (mag_i64_t s=0; s < num_samples; ++s) { \
          mag_f64_t u = (mag_f64_t)mag_philox4x32_next_float32(rng)*acc; \
          mag_i64_t lo = 0, hi = K-1; \
          while (lo < hi) { mag_i64_t mid = lo + ((hi-lo)>>1); if (cdf[mid] > u) hi = mid; else lo = mid+1; } \
          o[s] = cdf[lo] > u ? lo : last; \
        } \
        mag_scratch_arena_reset(&mag_tls_arena, cmark); \
        continue; \
      } \
      mag_i64_t k = num_samples; \
      if (k > nnz) k = nnz; \
      if (mag_unlikely(k <= 0)) { \
        for (mag_i64_t s=0; s < num_samples; ++s) o[s] = -1; \
        continue; \
      } \
      if (k <= 64) { /* Gumbel top-k */ \
        mag_discrete_sample_pair_t best[64]; \
        mag_i64_t nb = 0; \
        mag_f32_t bw[256], bu[256], bs[256]; \
        mag_i64_t bi[256]; \
        for (mag_i64_t i0=0; i0 < K; ) { \
          mag_i64_t cnt = 0; \
          for (; i0 < K && cnt < 256; ++i0) { \
            mag_f32_t wi = mag_dt(to_f32, TF)(w[i0]); \
            if (mag_unlikely(!isfinite(wi) || wi <= .0f)) continue; \
            bw[cnt] = wi; bu[cnt] = mag_philox4x32_next_float32(rng); bi[cnt] = i0; ++cnt; \
          } \
          mag_i64_t j = 0; \
          for (; j+MAG_VF32_LANES <= cnt; j += MAG_VF32_LANES) { \
            mag_vf32_t g = mag_vf32_log(mag_vf32_sub(mag_vf32_zero(), mag_vf32_log(mag_vf32_loadu(bu+j)))); \
            mag_vf32_storeu(bs+j, mag_vf32_sub(mag_vf32_log(mag_vf32_loadu(bw+j)), g)); \
          } \
          for (; j < cnt; ++j) bs[j] = logf(bw[j]) - logf(-logf(bu[j])); \
          for (j=0; j < cnt; ++j) { \
            mag_f32_t sc = bs[j]; \
            if (nb == k && !(sc > best[k-1].score)) continue; \
            mag_i64_t ins = nb < k ? nb++ : k-1; \
            while (ins > 0 && best[ins-1].score < sc) { best[ins] = best[ins-1]; --ins; } \
            best[ins].score = sc; best[ins].idx = bi[j]; \
          } \
        } \
        for (mag_i64_t s2=0; s2 < k; ++s2) o[s2] = best[s2].idx; \
        for (mag_i64_t s2=k; s2 < num_samples; ++s2) o[s2] = -1; \
        continue; \
      } \
      size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
      mag_discrete_sample_pair_t *arr = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)nnz*sizeof(*arr)); \
      if (mag_unlikely(!arr)) \
        return mag_set_error(err, MAG_ERR_OOM, "multinomial: failed to allocate scratch buffer for %" PRIi64 " entries.", (mag_i64_t)nnz); \
      mag_i64_t m=0; \
      for (mag_i64_t i=0; i < K; ++i) { \
        mag_f32_t wi = mag_dt(to_f32, TF)(w[i]); \
        if (mag_unlikely(!isfinite(wi) || wi <= .0f)) continue; \
        mag_f32_t u = mag_philox4x32_next_float32(rng); \
        mag_f32_t g = -logf(-logf(u)); \
        arr[m].score = logf(wi) + g; \
        arr[m].idx = i; \
        ++m; \
      } \
      qsort(arr, (size_t)m, sizeof(*arr), mag_discrete_sample_pair_cmp); \
      for (mag_i64_t s=0; s < k; ++s) o[s] = arr[s].idx; \
      for (mag_i64_t s=k; s < num_samples; ++s) o[s] = -1; \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_multinomial)

#undef mag_gen_stub_multinomial
