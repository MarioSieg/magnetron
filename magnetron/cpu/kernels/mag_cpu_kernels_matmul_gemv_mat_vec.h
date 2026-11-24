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

static MAG_HOTPROC void mag_matmul_gemv_mat_vec_impl(
  mag_dtype_t dtype,
  int64_t ti,
  int64_t tc,
  int64_t M,
  int64_t K,
  void *pr,
  const void *px, int64_t sx0, int64_t sx1,
  const void *py, int64_t sy
) {
  int64_t chunk = (M+tc-1)/tc;
  int64_t start = ti*chunk;
  int64_t end = mag_vmin(M, start+chunk);
  if (mag_unlikely(start >= end)) return;
  int64_t Mt = end-start;
  int64_t el = (int64_t)mag_type_trait(dtype)->size;
  pr = (uint8_t *)pr + start*el;
  px = (const uint8_t *)px + start*sx0*el;
  if (sx1 == 1 && sy == 1)
    (*mag_mm_lut_rowdot[dtype])(Mt, K, pr, px, sx0, py);
  else
    (*mag_mm_lut_rowdot_strided[dtype])(Mt, K, pr, px, sx0, sx1, py, sy);
}

static MAG_HOTPROC void mag_matmul_gemv_mat_vec(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  int64_t M = x->meta.coords.shape[0];
  int64_t K = x->meta.coords.shape[1];
  int64_t sx0 = x->meta.coords.strides[0];
  int64_t sx1 = x->meta.coords.strides[1];
  int64_t sy = y->meta.coords.strides[0];
  void *pr = (void *)mag_tensor_data_ptr_mut(r);
  const void *px = (const void *)mag_tensor_data_ptr(x);
  const void *py = (const void *)mag_tensor_data_ptr(y);
  mag_matmul_gemv_mat_vec_impl(r->meta.dtype, payload->thread_idx, payload->thread_num, M, K, pr, px, sx0, sx1, py, sy);
}
