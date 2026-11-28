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
static void MAG_AINLINE mag_vrand_bernoulli_bool(mag_philox4x32_stream_t *prng, int64_t numel, uint8_t *restrict o, float p) {
  if (mag_unlikely(p <= 0.0f)) {
    memset(o, 0, sizeof(*o)*numel);
    return;
  }
  if (mag_unlikely(p >= 1.0f)) {
    for (int64_t i=0; i < numel; ++i) o[i] = 1;
    return;
  }
  uint32_t thresh = (uint32_t)(p*4294967296.f); /* 2^32 */
  int64_t i=0;
  for (; i+3 < numel; i += 4) {
    mag_philox4x32_uint32x4_t r = mag_philox4x32_next_uint32x4(prng);
    for (int j=0; j < 4; ++j)
      o[i+j] = r.v[j] < thresh;
  }
  if (i < numel) {
    mag_philox4x32_uint32x4_t r = mag_philox4x32_next_uint32x4(prng);
    for (int64_t t=0; i < numel; ++i, ++t)
      o[i] = r.v[t] < thresh;
  }
}

#define mag_gen_vrand_uniform_int(T, UT) \
  static MAG_HOTPROC void mag_vrand_uniform_##T(mag_philox4x32_stream_t *prng, int64_t numel, T *restrict o, T min, T max) {                                                                  \
    UT umin = (UT)min; \
    UT umax = (UT)max; \
    uint64_t span64 = (uint64_t)((UT)(umax - umin))+1ull; \
    if (!span64) { \
      for (int64_t i=0; i < numel; ++i) { \
        UT r = (UT)mag_philox4x32_next_uint64(prng); \
        o[i] = (T)r; \
      } \
      return; \
    } \
    if (sizeof(UT) <= 4) { \
      uint32_t span = (uint32_t)span64; \
      uint32_t thresh = (uint32_t)(0u-span)%span; \
      for (int64_t i=0; i < numel; ++i) { \
        for (;;) { \
          uint32_t x = mag_philox4x32_next_uint32(prng); \
          uint64_t m = (uint64_t)x * (uint64_t)span; \
          uint32_t lo = (uint32_t)m; \
          if (mag_unlikely(lo < thresh)) continue; \
          uint32_t hi = (uint32_t)(m>>32); \
          UT v = (UT)((uint32_t)umin + hi); \
          o[i] = (T)v; \
          break; \
        } \
      } \
    } else { \
      uint64_t span = span64; \
      uint64_t thresh = (uint64_t)(0ull-span)%span; \
      for (int64_t i=0; i < numel; ++i) { \
        for (;;) { \
          uint64_t x = mag_philox4x32_next_uint64(prng); \
          mag_uint128_t m = mag_uint128_mul128(x, span); \
          uint64_t lo = mag_uint128_lo(m), hi = mag_uint128_hi(m); \
          if (mag_unlikely(lo < thresh)) continue; \
          UT v = (UT)(umin + hi); \
          o[i] = (T)v; \
          break; \
        } \
      } \
    } \
  }

mag_gen_vrand_uniform_int(uint8_t, uint8_t)
mag_gen_vrand_uniform_int(int8_t, uint8_t)
mag_gen_vrand_uniform_int(uint16_t, uint16_t)
mag_gen_vrand_uniform_int(int16_t, uint16_t)
mag_gen_vrand_uniform_int(uint32_t, uint32_t)
mag_gen_vrand_uniform_int(int32_t, uint32_t)
mag_gen_vrand_uniform_int(uint64_t, uint64_t)
mag_gen_vrand_uniform_int(int64_t, uint64_t)

#undef mag_gen_vrand_uniform_int

#define mag_gen_stub_fill_rand(D, T, TS, UT, TF) \
  static MAG_HOTPROC mag_status_t mag_fill_rand_##D##_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    TS min = (TS)mag_scalar_as_##UT(payload->cmd->params->uniform.low); \
    TS max = (TS)mag_scalar_as_##UT(payload->cmd->params->uniform.high); \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    mag_philox4x32_stream_t *prng = payload->prng; \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_tensor_is_contiguous(r)) { \
      mag_vrand_##D##_##T(prng, rb-ra, br+ra, min, max); \
      return MAG_OK; \
    } \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      mag_vrand_##D##_##T(prng, 1, br+ri, min, max); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_fill_rand(uniform, uint8_t, uint64_t, uint64, uint8)
mag_gen_stub_fill_rand(uniform, int8_t, int64_t, int64, int8)
mag_gen_stub_fill_rand(uniform, uint16_t, uint64_t, uint64, uint16)
mag_gen_stub_fill_rand(uniform, int16_t, int64_t, int64, int16)
mag_gen_stub_fill_rand(uniform, uint32_t, uint64_t, uint64, uint32)
mag_gen_stub_fill_rand(uniform, int32_t, int64_t, int64, int32)
mag_gen_stub_fill_rand(uniform, uint64_t, uint64_t, uint64, uint64)
mag_gen_stub_fill_rand(uniform, int64_t, int64_t, int64, int64)

#undef mag_gen_stub_fill_rand

#define mag_gen_stub_fill_rand_fp_simd_only(D, T, TS, UT, TF) \
  static MAG_HOTPROC mag_status_t mag_fill_rand_##D##_##TF( \
    mag_error_t *err, const mag_kernel_payload_t *payload \
  ) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    TS min = (TS)mag_scalar_as_##UT(payload->cmd->params->uniform.low); /* todo: this works because normal params has name bit layout  ut wtf, fix it */ \
    TS max = (TS)mag_scalar_as_##UT(payload->cmd->params->uniform.high); \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    mag_philox4x32_stream_t *prng = payload->prng; \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t block = MAG_VF32_LANES<<2; \
    int64_t blocks = (total+block-1)/block; \
    int64_t chunk_blocks = (blocks+tc-1)/tc; \
    int64_t ba = ti*chunk_blocks; \
    int64_t bb = mag_vmin(ba+chunk_blocks, blocks); \
    int64_t ra = ba*block; \
    int64_t rb = mag_vmin(bb*block, total); \
    uint64_t seed = ((uint64_t)prng->key.v[1]<<32)|prng->key.v[0]; \
    uint64_t subseq = ((uint64_t)prng->ctr.v[3]<<32)|prng->ctr.v[2]; \
    uint64_t base = ((uint64_t)prng->ctr.v[1]<<32)|prng->ctr.v[0]; \
    uint64_t next = base + (uint64_t)blocks*MAG_VF32_LANES; \
    prng->ctr.v[0] = (uint32_t)next; \
    prng->ctr.v[1] = (uint32_t)(next>>32); \
    prng->idx = 4; \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    uint64_t counter = base + (uint64_t)ba*MAG_VF32_LANES; \
    if (mag_tensor_is_contiguous(r)) { \
      mag_vrand_##D##_##T##_simd(seed, subseq, counter, rb - ra, br + ra, min, max); \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri = mag_coords_iter_to_offset(&cr, i); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      uint64_t elem_block = (uint64_t)i/(MAG_VF32_LANES<<2); \
      uint64_t elem_off = (uint64_t)i%(MAG_VF32_LANES<<2); \
      T tmp[4*MAG_VF32_LANES]; \
      mag_vrand_##D##_##T##_simd( \
        seed, subseq, base + elem_block*MAG_VF32_LANES, \
        MAG_VF32_LANES<<2, tmp, min, max \
      ); \
      br[ri] = tmp[elem_off]; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_fill_rand_fp_simd_only(uniform, float, float, float64, float32)
mag_gen_stub_fill_rand_fp_simd_only(uniform, mag_float16_t, float, float64, float16)
mag_gen_stub_fill_rand_fp_simd_only(uniform, mag_bfloat16_t, float, float64, bfloat16)
mag_gen_stub_fill_rand_fp_simd_only(uniform, mag_float8_e4m3fn_t, float, float64, float8_e4m3fn)

mag_gen_stub_fill_rand_fp_simd_only(normal, float, float, float64, float32)
mag_gen_stub_fill_rand_fp_simd_only(normal, mag_float16_t, float, float64, float16)
mag_gen_stub_fill_rand_fp_simd_only(normal, mag_bfloat16_t, float, float64, bfloat16)
mag_gen_stub_fill_rand_fp_simd_only(normal, mag_float8_e4m3fn_t, float, float64, float8_e4m3fn)

#undef mag_gen_stub_fill_rand_fp_simd_only

static MAG_HOTPROC mag_status_t mag_fill_rand_bernoulli_bool(mag_error_t *err, const mag_kernel_payload_t *payload) {
  (void)err;
  mag_tensor_t *r = payload->cmd->out[0];
  float p = (float)payload->cmd->params->bernoulli.p;
  uint8_t *b_r = (uint8_t *)mag_tensor_data_ptr_mut(r);
  int64_t numel = r->meta.numel;
  if (mag_tensor_is_contiguous(r)) {
    mag_vrand_bernoulli_bool(payload->prng, numel, b_r, p);
    return MAG_OK;
  }
  uint8_t tmp[512];
  mag_coords_iter_t cr;
  mag_coords_iter_init(&cr, &r->meta.coords); /* TODO fix this */
  for (int64_t i=0; i < numel; i += (int64_t)sizeof(tmp)) {
    int64_t n = mag_vmin((int64_t)sizeof(tmp), numel-i);
    mag_vrand_bernoulli_bool(payload->prng, n, tmp, p);
    for (int64_t j=0; j < n; ++j) {
      int64_t off = mag_coords_iter_to_offset(&cr, i+j);
      mag_bnd_chk(b_r+off, r->storage->base, r->storage->size);
      b_r[off] = tmp[j];
    }
  }
  return MAG_OK;
}

#define mag_gen_stub_rand_perm(T, TF, CVT) \
  static MAG_HOTPROC mag_status_t mag_rand_perm_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    int64_t numel = r->meta.numel; \
    mag_philox4x32_stream_t *prng = payload->prng; \
    if (mag_tensor_is_contiguous(r)) { \
      for (int64_t i=0; i < numel; ++i) { \
        mag_bnd_chk(br+i, r->storage->base, r->storage->size); \
        br[i] = CVT((int64_t)i); \
      } \
      for (int64_t i=0; i < numel-1; ++i) { \
        int64_t j = i+(int64_t)(mag_philox4x32_next_uint64(prng)%(uint64_t)(numel-i)); \
        mag_bnd_chk(br+j, r->storage->base, r->storage->size); \
        T tmp = br[i]; \
        br[i] = br[j]; \
        br[j] = tmp; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t it; \
    mag_coords_iter_init(&it, &r->meta.coords); \
    for (int64_t i=0; i < numel; ++i) { \
      int64_t off = mag_coords_iter_to_offset(&it, i); \
      mag_bnd_chk(br+off, r->storage->base, r->storage->size); \
      br[off] = CVT((int64_t)i); \
    } \
    for (int64_t i=0; i < numel-1; ++i) { \
      int64_t j = i+(int64_t)(mag_philox4x32_next_uint64(prng)%(uint64_t)(numel-i)); \
      int64_t off_i = mag_coords_iter_to_offset(&it, i); \
      int64_t off_j = mag_coords_iter_to_offset(&it, j); \
      mag_bnd_chk(br+off_i, r->storage->base, r->storage->size); \
      mag_bnd_chk(br+off_j, r->storage->base, r->storage->size); \
      T tmp = br[off_i]; \
      br[off_i] = br[off_j]; \
      br[off_j] = tmp; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_rand_perm(uint8_t, uint8, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(int8_t, int8, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(uint16_t, uint16, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(int16_t, int16, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(uint32_t, uint32, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(int32_t, int32, mag_cvt_int32_to_int64)
mag_gen_stub_rand_perm(uint64_t, uint64, mag_cvt_nop)
mag_gen_stub_rand_perm(int64_t, int64, mag_cvt_nop)
#undef mag_gen_stub_rand_perm

typedef struct mag_discrete_sample_pair_t {
  float score;
  int64_t idx;
} mag_discrete_sample_pair_t;

static int mag_discrete_sample_pair_cmp(const void *a, const void *b) {
  const mag_discrete_sample_pair_t *A = a;
  const mag_discrete_sample_pair_t *B = b;
  return A->score < B->score ? 1 : A->score > B->score ? -1 : 0;
}

#define mag_gen_stub_multinomial(T, TF, CVT) \
  static mag_status_t MAG_HOTPROC mag_multinomial_##TF(mag_error_t *err,const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64); \
    int64_t *br = (int64_t *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    int64_t num_samples = payload->cmd->params->multinomial.samples; \
    mag_philox4x32_stream_t *rng = payload->prng; \
    int64_t K = x->meta.coords.shape[x->meta.coords.rank-1]; \
    if (mag_unlikely(K <= 0)) return MAG_OK; \
    int64_t B = x->meta.numel / K; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (B + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, B); \
    for (int64_t b=ra; b < rb; ++b) { \
      const T *w = bx + b*K; \
      int64_t *o = br + b*num_samples; \
      float sumw = .0f; \
      int64_t nnz = 0; \
      for (int64_t i=0; i < K; ++i) { \
        float wi = CVT(w[i]); \
        if (!isfinite(wi) || wi <= .0f) wi = .0f; \
        sumw += wi; \
        if (wi > .0f) ++nnz; \
      } \
      if (!(sumw > .0f) || nnz == 0) { \
        for (int64_t s=0; s < num_samples; ++s) o[s] = -1; \
        continue; \
      } \
      if (payload->cmd->params->multinomial.replacement) { \
        size_t cmark = mag_scratch_arena_mark(&mag_tls_arena); \
        double *cdf = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)K*sizeof(*cdf)); \
        if (mag_unlikely(!cdf)) \
          return mag_set_error(err, MAG_ERR_OOM, "multinomial: failed to allocate scratch buffer for %" PRIi64 " entries.", K); \
        double acc = 0.0; \
        int64_t last = 0; \
        for (int64_t i=0; i < K; ++i) { \
          float wi = CVT(w[i]); \
          if (isfinite(wi) && wi > .0f) { acc += wi; last = i; } \
          cdf[i] = acc; \
        } \
        for (int64_t s=0; s < num_samples; ++s) { \
          double u = (double)mag_philox4x32_next_float32(rng)*acc; \
          int64_t lo = 0, hi = K-1; \
          while (lo < hi) { int64_t mid = lo + ((hi-lo)>>1); if (cdf[mid] > u) hi = mid; else lo = mid+1; } \
          o[s] = cdf[lo] > u ? lo : last; \
        } \
        mag_scratch_arena_reset(&mag_tls_arena, cmark); \
        continue; \
      } \
      int64_t k = num_samples; \
      if (k > nnz) k = nnz; \
      if (mag_unlikely(k <= 0)) { \
        for (int64_t s=0; s < num_samples; ++s) o[s] = -1; \
        continue; \
      } \
      if (k <= 64) { /* Gumbel top-k */ \
        mag_discrete_sample_pair_t best[64]; \
        int64_t nb = 0; \
        float bw[256], bu[256], bs[256]; \
        int64_t bi[256]; \
        for (int64_t i0=0; i0 < K; ) { \
          int64_t cnt = 0; \
          for (; i0 < K && cnt < 256; ++i0) { \
            float wi = CVT(w[i0]); \
            if (mag_unlikely(!isfinite(wi) || wi <= .0f)) continue; \
            bw[cnt] = wi; bu[cnt] = mag_philox4x32_next_float32(rng); bi[cnt] = i0; ++cnt; \
          } \
          int64_t j = 0; \
          for (; j+MAG_VF32_LANES <= cnt; j += MAG_VF32_LANES) { \
            mag_vf32_t g = mag_vf32_log(mag_vf32_sub(mag_vf32_zero(), mag_vf32_log(mag_vf32_loadu(bu+j)))); \
            mag_vf32_storeu(bs+j, mag_vf32_sub(mag_vf32_log(mag_vf32_loadu(bw+j)), g)); \
          } \
          for (; j < cnt; ++j) bs[j] = logf(bw[j]) - logf(-logf(bu[j])); \
          for (j=0; j < cnt; ++j) { \
            float sc = bs[j]; \
            if (nb == k && !(sc > best[k-1].score)) continue; \
            int64_t ins = nb < k ? nb++ : k-1; \
            while (ins > 0 && best[ins-1].score < sc) { best[ins] = best[ins-1]; --ins; } \
            best[ins].score = sc; best[ins].idx = bi[j]; \
          } \
        } \
        for (int64_t s2=0; s2 < k; ++s2) o[s2] = best[s2].idx; \
        for (int64_t s2=k; s2 < num_samples; ++s2) o[s2] = -1; \
        continue; \
      } \
      size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
      mag_discrete_sample_pair_t *arr = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)nnz*sizeof(*arr)); \
      if (mag_unlikely(!arr)) \
        return mag_set_error(err, MAG_ERR_OOM, "multinomial: failed to allocate scratch buffer for %" PRIi64 " entries.", (int64_t)nnz); \
      int64_t m=0; \
      for (int64_t i=0; i < K; ++i) { \
        float wi = CVT(w[i]); \
        if (mag_unlikely(!isfinite(wi) || wi <= .0f)) continue; \
        float u = mag_philox4x32_next_float32(rng); \
        float g = -logf(-logf(u)); \
        arr[m].score = logf(wi) + g; \
        arr[m].idx = i; \
        ++m; \
      } \
      qsort(arr, (size_t)m, sizeof(*arr), mag_discrete_sample_pair_cmp); \
      for (int64_t s=0; s < k; ++s) o[s] = arr[s].idx; \
      for (int64_t s=k; s < num_samples; ++s) o[s] = -1; \
      mag_scratch_arena_reset(&mag_tls_arena, mark); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_multinomial(float, float32, mag_cvt_nop)
mag_gen_stub_multinomial(mag_float16_t, float16, mag_float16_to_float32)
mag_gen_stub_multinomial(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32)
mag_gen_stub_multinomial(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32)

#undef mag_gen_stub_multinomial
