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

static MAG_HOTPROC void mag_matmul_dot_impl(
  mag_dtype_t dtype,
  mag_i64_t ti,
  mag_i64_t N,
  void *pr,
  const void *px, mag_i64_t sx,
  const void *py, mag_i64_t sy
) {
  if (ti != 0) return;
  if (sx == 1 && sy == 1) (*mag_mm_lut_rowdot[dtype])(1, N, pr, px, 0, py); /* Contig fast path */
  else (*mag_mm_lut_rowdot_strided[dtype])(1, N, pr, px, 0, sx, py, sy);
}

static MAG_HOTPROC void mag_matmul_dot(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  void *pr = (void *)mag_tensor_data_ptr_mut(r);
  const void *px = (const void *)mag_tensor_data_ptr(x);
  const void *py = (const void *)mag_tensor_data_ptr(y);
  mag_i64_t sx = x->meta.coords.strides[0];
  mag_i64_t sy = y->meta.coords.strides[0];
  mag_i64_t N = x->meta.coords.shape[0];
  mag_matmul_dot_impl(r->meta.dtype, payload->thread_idx, N, pr, px, sx, py, sy);
}
