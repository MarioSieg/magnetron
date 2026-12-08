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

#include "mag_cuda_norm.cuh"

namespace mag {
  static constexpr unsigned RMS_BLOCK = 256;

  __device__ __forceinline__ static mag_f32_t rms_silu(mag_f32_t g) { return g*(1.f/(1.f + __expf(-g))); }

  __device__ __forceinline__ static mag_f32_t rms_warp_sum(mag_f32_t v) {
    #pragma unroll
    for (mag_i32_t o=16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
  }

  template <typename T, mag_i32_t PER_LANE, bool HAS_W, bool HAS_G>
  __global__ static void rms_norm_warp_kernel(mag_i64_t rows, mag_i32_t dim, mag_f32_t sq_scale, mag_f32_t eps, mag_f32_t off, T *__restrict__ r, const T *__restrict__ x, const T *__restrict__ w, const T *__restrict__ g) {
    mag_i32_t lane = static_cast<mag_i32_t>(threadIdx.x & 31);
    mag_i64_t row = static_cast<mag_i64_t>(blockIdx.x)*(blockDim.x>>5) + (threadIdx.x>>5);
    if (row >= rows) return;
    const T *px = x + row*dim;
    T *pr = r + row*dim;
    mag_f32_t v[PER_LANE];
    mag_f32_t ss = 0.f;
    #pragma unroll
    for (mag_i32_t j=0; j < PER_LANE; ++j) {
      mag_i32_t i = lane + (j<<5);
      v[j] = i < dim ? static_cast<mag_f32_t>(px[i]) : 0.f;
      ss += v[j]*v[j];
    }
    mag_f32_t rs = rsqrtf(rms_warp_sum(ss)*sq_scale + eps);
    #pragma unroll
    for (mag_i32_t j=0; j < PER_LANE; ++j) {
      mag_i32_t i = lane + (j<<5);
      if (i < dim) {
        mag_f32_t s = HAS_W ? static_cast<mag_f32_t>(w[i]) + off : 1.f;
        if constexpr (HAS_G) s *= rms_silu(static_cast<mag_f32_t>(g[row*dim + i]));
        pr[i] = static_cast<T>(v[j]*rs*s);
      }
    }
  }

  template <typename T, bool HAS_W, bool HAS_G>
  __global__ static void rms_norm_block_kernel(mag_i64_t dim, mag_f32_t sq_scale, mag_f32_t eps, mag_f32_t off, T *__restrict__ r, const T *__restrict__ x, const T *__restrict__ w, const T *__restrict__ g) {
    __shared__ mag_f32_t smem[32];
    const T *px = x + static_cast<mag_i64_t>(blockIdx.x)*dim;
    const T *pg = HAS_G ? g + static_cast<mag_i64_t>(blockIdx.x)*dim : nullptr;
    T *pr = r + static_cast<mag_i64_t>(blockIdx.x)*dim;
    mag_f32_t ss = 0.f;
    for (mag_i64_t i=threadIdx.x; i < dim; i += blockDim.x) {
      mag_f32_t v = static_cast<mag_f32_t>(px[i]);
      ss += v*v;
    }
    mag_i32_t lane = static_cast<mag_i32_t>(threadIdx.x & 31);
    mag_i32_t warp = static_cast<mag_i32_t>(threadIdx.x >> 5);
    ss = rms_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
      mag_f32_t t = lane < static_cast<mag_i32_t>(blockDim.x >> 5) ? smem[lane] : 0.f;
      t = rms_warp_sum(t);
      if (lane == 0) smem[0] = rsqrtf(t*sq_scale + eps);
    }
    __syncthreads();
    mag_f32_t rs = smem[0];
    for (mag_i64_t i=threadIdx.x; i < dim; i += blockDim.x) {
      mag_f32_t s = HAS_W ? static_cast<mag_f32_t>(w[i]) + off : 1.f;
      if constexpr (HAS_G) s *= rms_silu(static_cast<mag_f32_t>(pg[i]));
      pr[i] = static_cast<T>(static_cast<mag_f32_t>(px[i])*rs*s);
    }
  }

  template <typename T, bool HAS_W, bool HAS_G>
  static void launch_rms_norm(mag_i64_t rows, mag_i64_t dim, mag_f32_t sq_scale, mag_f32_t eps, mag_f32_t off, T *r, const T *x, const T *w, const T *g, cudaStream_t stream) {
    if (dim <= 1024) {
      static constexpr mag_i64_t ROWS_PER_BLOCK = RMS_BLOCK/32;
      auto blocks = static_cast<unsigned>((rows + ROWS_PER_BLOCK-1)/ROWS_PER_BLOCK);
      mag_i32_t d = static_cast<mag_i32_t>(dim);
      if (dim <= 128) rms_norm_warp_kernel<T, 4, HAS_W, HAS_G><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w, g);
      else if (dim <= 256) rms_norm_warp_kernel<T, 8, HAS_W, HAS_G><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w, g);
      else if (dim <= 512) rms_norm_warp_kernel<T, 16, HAS_W, HAS_G><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w, g);
      else rms_norm_warp_kernel<T, 32, HAS_W, HAS_G><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w, g);
    } else {
      unsigned threads = dim >= 4096 ? 1024 : dim >= 2048 ? 512 : 256;
      rms_norm_block_kernel<T, HAS_W, HAS_G><<<static_cast<unsigned>(rows), threads, 0, stream>>>(dim, sq_scale, eps, off, r, x, w, g);
    }
  }

  template <typename T>
  static mag_status_t rms_norm_typed(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    bool gated = cmd.params->rms_norm.gated != 0;
    const mag_tensor_t *w = cmd.num_in > (gated ? 2u : 1u) ? cmd.in[1] : nullptr;
    const mag_tensor_t *g = gated ? cmd.in[cmd.num_in-1] : nullptr;
    if (mag_unlikely(!mag_tensor_is_contiguous(x) || !mag_tensor_is_contiguous(r) || (w && !mag_tensor_is_contiguous(w)) || (g && !mag_tensor_is_contiguous(g))))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: rms_norm: tensors must be contiguous.");
    mag_i64_t numel = mag_tensor_numel(r);
    mag_i64_t dim = r->meta.coords.shape[r->meta.coords.rank-1];
    if (mag_unlikely(!numel || !dim)) return MAG_OK;
    mag_i64_t rows = numel/dim;
    if (mag_unlikely(rows > 0x7fffffff))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: rms_norm: too many rows (%" PRIi64 ").", rows);
    auto sq_scale = static_cast<mag_f32_t>(cmd.params->rms_norm.sq_scale); /* 1/D: RMS norm, 1: L2 norm */
    auto eps = static_cast<mag_f32_t>(cmd.params->rms_norm.eps);
    auto off = static_cast<mag_f32_t>(cmd.params->rms_norm.weight_offset);
    auto *pr = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    const auto *pw = w ? reinterpret_cast<const T *>(mag_tensor_data_ptr(w)) : nullptr;
    const auto *pg = g ? reinterpret_cast<const T *>(mag_tensor_data_ptr(g)) : nullptr;
    if (pw && pg) launch_rms_norm<T, true, true>(rows, dim, sq_scale, eps, off, pr, px, pw, pg, stream);
    else if (pw) launch_rms_norm<T, true, false>(rows, dim, sq_scale, eps, off, pr, px, pw, nullptr, stream);
    else if (pg) launch_rms_norm<T, false, true>(rows, dim, sq_scale, eps, off, pr, px, nullptr, pg, stream);
    else launch_rms_norm<T, false, false>(rows, dim, sq_scale, eps, off, pr, px, nullptr, nullptr, stream);
    return MAG_OK;
  }

  mag_status_t norm_op_rms_norm(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    switch (cmd.out[0]->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return rms_norm_typed<mag_f32_t>(err, cmd, stream);
      case MAG_DTYPE_FLOAT16: return rms_norm_typed<half>(err, cmd, stream);
      case MAG_DTYPE_BFLOAT16: return rms_norm_typed<__nv_bfloat16>(err, cmd, stream);
      case MAG_DTYPE_FLOAT8_E4M3FN: return rms_norm_typed<__nv_fp8_e4m3>(err, cmd, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: rms_norm: unsupported dtype %s.", mag_type_trait(cmd.out[0]->meta.dtype)->name);
    }
  }
}
