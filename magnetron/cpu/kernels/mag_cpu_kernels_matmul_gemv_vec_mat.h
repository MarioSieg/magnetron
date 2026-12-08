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

typedef void (mag_gemv_vec_mat_kernel_contig_t)(mag_i64_t K, mag_i64_t N, void *pr, const void *px, const void *py, mag_i64_t sy);
#define mag_gemv_vec_mat_kernel_contig_impl(S) \
  static MAG_HOTPROC void mag_gemv_vec_mat_kernel_contig_##S(mag_i64_t K, mag_i64_t N, void *pr, const void *px, const void *py, mag_i64_t sy) { \
    MAG_MM_T(S) *restrict r = (MAG_MM_T(S) *)pr; \
    const MAG_MM_T(S) *x = (const MAG_MM_T(S) *)px; \
    const MAG_MM_T(S) *y = (const MAG_MM_T(S) *)py; \
    const mag_i64_t L = MAG_VF32_LANES; \
    mag_i64_t j = 0; \
    for (; j+4*L-1 < N; j += 4*L) { \
      mag_vf32_t a0 = mag_vf32_zero(), a1 = mag_vf32_zero(), a2 = mag_vf32_zero(), a3 = mag_vf32_zero(); \
      for (mag_i64_t k=0; k < K; ++k) { \
        mag_vf32_t xv = mag_vf32_splat(MAG_MM_S2F(S)(x[k])); \
        const MAG_MM_T(S) *row = y + k*sy + j; \
        a0 = mag_vf32_fmadd(xv, MAG_MM_LD(S)(row + 0*L), a0); \
        a1 = mag_vf32_fmadd(xv, MAG_MM_LD(S)(row + 1*L), a1); \
        a2 = mag_vf32_fmadd(xv, MAG_MM_LD(S)(row + 2*L), a2); \
        a3 = mag_vf32_fmadd(xv, MAG_MM_LD(S)(row + 3*L), a3); \
      } \
      MAG_MM_ST(S)(r + j + 0*L, a0); \
      MAG_MM_ST(S)(r + j + 1*L, a1); \
      MAG_MM_ST(S)(r + j + 2*L, a2); \
      MAG_MM_ST(S)(r + j + 3*L, a3); \
    } \
    for (; j+L-1 < N; j += L) { \
      mag_vf32_t a0 = mag_vf32_zero(); \
      for (mag_i64_t k=0; k < K; ++k) \
        a0 = mag_vf32_fmadd(mag_vf32_splat(MAG_MM_S2F(S)(x[k])), MAG_MM_LD(S)(y + k*sy + j), a0); \
      MAG_MM_ST(S)(r + j, a0); \
    } \
    for (; j < N; ++j) { \
      mag_f32_t acc = 0.f; \
      for (mag_i64_t k=0; k < K; ++k) acc += MAG_MM_S2F(S)(x[k])*MAG_MM_S2F(S)(y[k*sy + j]); \
      r[j] = MAG_MM_F2S(S)(acc); \
    } \
  }
mag_mm_instantiate_storage(mag_gemv_vec_mat_kernel_contig_impl)
#undef mag_gemv_vec_mat_kernel_contig_impl

static MAG_HOTPROC void mag_matmul_gemv_vec_mat_impl(
  mag_dtype_t dtype,
  mag_i64_t ti,
  mag_i64_t tc,
  mag_i64_t N,
  mag_i64_t K,
  void *restrict pr,
  const void *px, mag_i64_t sx,
  const void *py, mag_i64_t sy0, mag_i64_t sy1
) {
  static mag_gemv_vec_mat_kernel_contig_t *const kernel_lut_contig[4] = mag_mm_lut(mag_gemv_vec_mat_kernel_contig_, bf16);
  mag_i64_t nr = 4*MAG_VF32_LANES;
  mag_i64_t chunk = (N + tc - 1) / tc;
  chunk = ((chunk + nr - 1) / nr) * nr;
  mag_i64_t start = ti * chunk;
  mag_i64_t end = mag_vmin(N, start + chunk);
  if (mag_unlikely(start >= end)) return;
  mag_i64_t Nt = end-start;
  mag_i64_t el = (mag_i64_t)mag_type_trait(dtype)->size;
  pr = (mag_u8_t *)pr + start*el;
  py = (const mag_u8_t *)py + start*sy1*el;
  if (sx == 1 && sy0 == N && sy1 == 1)
    (*kernel_lut_contig[dtype])(K, Nt, pr, px, py, N);
  else if (sx == 1 && sy0 == 1)
    (*mag_mm_lut_rowdot[dtype])(Nt, K, pr, py, sy1, px);
  else
    (*mag_mm_lut_rowdot_strided[dtype])(Nt, K, pr, py, sy1, sy0, px, sx);
}

static MAG_HOTPROC void mag_matmul_gemv_vec_mat(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  mag_i64_t sx = x->meta.coords.strides[0];
  mag_i64_t sy0 = y->meta.coords.strides[0];
  mag_i64_t sy1 = y->meta.coords.strides[1];
  mag_i64_t K = x->meta.coords.shape[0];
  mag_i64_t N = y->meta.coords.shape[1];
  void *restrict pr = (void *)mag_tensor_data_ptr_mut(r);
  const void *px = (const void *)mag_tensor_data_ptr(x);
  const void *py = (const void *)mag_tensor_data_ptr(y);
  mag_matmul_gemv_vec_mat_impl(r->meta.dtype, payload->thread_idx, payload->thread_num, N, K, pr, px, sx, py, sy0, sy1);
}
