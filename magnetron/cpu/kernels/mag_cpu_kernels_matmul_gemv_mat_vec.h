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
  mag_i64_t ti,
  mag_i64_t tc,
  mag_i64_t M,
  mag_i64_t K,
  void *pr,
  const void *px, mag_i64_t sx0, mag_i64_t sx1,
  const void *py, mag_i64_t sy
) {
  mag_i64_t chunk = (M+tc-1)/tc;
  mag_i64_t start = ti*chunk;
  mag_i64_t end = mag_vmin(M, start+chunk);
  if (mag_unlikely(start >= end)) return;
  mag_i64_t Mt = end-start;
  mag_i64_t el = (mag_i64_t)mag_type_trait(dtype)->size;
  if (sx0 == 1 && sx1 != 1 && dtype <= MAG_DTYPE_BFLOAT16) {
    for (mag_i64_t m0=start; m0 < end; m0 += 512) {
      mag_i64_t mb = mag_vmin((mag_i64_t)512, end-m0);
      mag_i64_t mbv = mb - mb%MAG_VF32_LANES;
      mag_f32_t acc[512];
      memset(acc, 0, (size_t)mb*sizeof(mag_f32_t));
      for (mag_i64_t k=0; k < K; ++k) {
        switch (dtype) {
          case MAG_DTYPE_FLOAT32: {
            const mag_f32_t *col = (const mag_f32_t *)px + m0 + k*sx1;
            mag_f32_t yk = ((const mag_f32_t *)py)[k*sy];
            mag_vf32_t vy = mag_vf32_splat(yk);
            mag_i64_t i = 0;
            for (; i < mbv; i += MAG_VF32_LANES) mag_vf32_storeu(acc+i, mag_vf32_fmadd(vy, mag_vf32_loadu(col+i), mag_vf32_loadu(acc+i)));
            for (; i < mb; ++i) acc[i] += yk*col[i];
          } break;
          case MAG_DTYPE_FLOAT16: {
            const mag_float16_t *col = (const mag_float16_t *)px + m0 + k*sx1;
            mag_f32_t yk = mag_float16_to_float32(((const mag_float16_t *)py)[k*sy]);
            mag_vf32_t vy = mag_vf32_splat(yk);
            mag_i64_t i = 0;
            for (; i < mbv; i += MAG_VF32_LANES) mag_vf32_storeu(acc+i, mag_vf32_fmadd(vy, mag_vf32_loadu_f16(col+i), mag_vf32_loadu(acc+i)));
            for (; i < mb; ++i) acc[i] += yk*mag_float16_to_float32(col[i]);
          } break;
          default: {
            const mag_bfloat16_t *col = (const mag_bfloat16_t *)px + m0 + k*sx1;
            mag_f32_t yk = mag_bfloat16_to_float32(((const mag_bfloat16_t *)py)[k*sy]);
            mag_vf32_t vy = mag_vf32_splat(yk);
            mag_i64_t i = 0;
            for (; i < mbv; i += MAG_VF32_LANES) mag_vf32_storeu(acc+i, mag_vf32_fmadd(vy, mag_vf32_loadu_bf16(col+i), mag_vf32_loadu(acc+i)));
            for (; i < mb; ++i) acc[i] += yk*mag_bfloat16_to_float32(col[i]);
          } break;
        }
      }
      switch (dtype) {
        case MAG_DTYPE_FLOAT32: memcpy((mag_f32_t *)pr + m0, acc, (size_t)mb*sizeof(mag_f32_t)); break;
        case MAG_DTYPE_FLOAT16: for (mag_i64_t i=0; i < mb; ++i) ((mag_float16_t *)pr)[m0+i] = mag_float32_to_float16(acc[i]); break;
        default: for (mag_i64_t i=0; i < mb; ++i) ((mag_bfloat16_t *)pr)[m0+i] = mag_float32_to_bfloat16(acc[i]); break;
      }
    }
    return;
  }
  pr = (mag_u8_t *)pr + start*el;
  px = (const mag_u8_t *)px + start*sx0*el;
  if (sx1 == 1 && sy == 1)
    (*mag_mm_lut_rowdot[dtype])(Mt, K, pr, px, sx0, py);
  else
    (*mag_mm_lut_rowdot_strided[dtype])(Mt, K, pr, px, sx0, sx1, py, sy);
}

static MAG_HOTPROC void mag_matmul_gemv_mat_vec(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  mag_i64_t M = x->meta.coords.shape[0];
  mag_i64_t K = x->meta.coords.shape[1];
  mag_i64_t sx0 = x->meta.coords.strides[0];
  mag_i64_t sx1 = x->meta.coords.strides[1];
  mag_i64_t sy = y->meta.coords.strides[0];
  void *pr = (void *)mag_tensor_data_ptr_mut(r);
  const void *px = (const void *)mag_tensor_data_ptr(x);
  const void *py = (const void *)mag_tensor_data_ptr(y);
  mag_matmul_gemv_mat_vec_impl(r->meta.dtype, payload->thread_idx, payload->thread_num, M, K, pr, px, sx0, sx1, py, sy);
}
