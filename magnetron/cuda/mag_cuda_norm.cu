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

  __device__ __forceinline__ static float rms_warp_sum(float v) {
    #pragma unroll
    for (int o=16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
  }

  template <typename T, int PER_LANE, bool HAS_W>
  __global__ static void rms_norm_warp_kernel(int64_t rows, int dim, float sq_scale, float eps, float off, T *__restrict__ r, const T *__restrict__ x, const T *__restrict__ w) {
    int lane = static_cast<int>(threadIdx.x & 31);
    int64_t row = static_cast<int64_t>(blockIdx.x)*(blockDim.x>>5) + (threadIdx.x>>5);
    if (row >= rows) return;
    const T *px = x + row*dim;
    T *pr = r + row*dim;
    float v[PER_LANE];
    float ss = 0.f;
    #pragma unroll
    for (int j=0; j < PER_LANE; ++j) {
      int i = lane + (j<<5);
      v[j] = i < dim ? static_cast<float>(px[i]) : 0.f;
      ss += v[j]*v[j];
    }
    float rs = rsqrtf(rms_warp_sum(ss)*sq_scale + eps);
    #pragma unroll
    for (int j=0; j < PER_LANE; ++j) {
      int i = lane + (j<<5);
      if (i < dim) {
        float g = HAS_W ? static_cast<float>(w[i]) + off : 1.f;
        pr[i] = static_cast<T>(v[j]*rs*g);
      }
    }
  }

  template <typename T, bool HAS_W>
  __global__ static void rms_norm_block_kernel(int64_t dim, float sq_scale, float eps, float off, T *__restrict__ r, const T *__restrict__ x, const T *__restrict__ w) {
    __shared__ float smem[32];
    const T *px = x + static_cast<int64_t>(blockIdx.x)*dim;
    T *pr = r + static_cast<int64_t>(blockIdx.x)*dim;
    float ss = 0.f;
    for (int64_t i=threadIdx.x; i < dim; i += blockDim.x) {
      float v = static_cast<float>(px[i]);
      ss += v*v;
    }
    int lane = static_cast<int>(threadIdx.x & 31);
    int warp = static_cast<int>(threadIdx.x >> 5);
    ss = rms_warp_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
      float t = lane < static_cast<int>(blockDim.x >> 5) ? smem[lane] : 0.f;
      t = rms_warp_sum(t);
      if (lane == 0) smem[0] = rsqrtf(t*sq_scale + eps);
    }
    __syncthreads();
    float rs = smem[0];
    for (int64_t i=threadIdx.x; i < dim; i += blockDim.x) {
      float g = HAS_W ? static_cast<float>(w[i]) + off : 1.f;
      pr[i] = static_cast<T>(static_cast<float>(px[i])*rs*g);
    }
  }

  template <typename T, bool HAS_W>
  static void launch_rms_norm(int64_t rows, int64_t dim, float sq_scale, float eps, float off, T *r, const T *x, const T *w, cudaStream_t stream) {
    if (dim <= 1024) {
      static constexpr int64_t ROWS_PER_BLOCK = RMS_BLOCK/32;
      auto blocks = static_cast<unsigned>((rows + ROWS_PER_BLOCK-1)/ROWS_PER_BLOCK);
      int d = static_cast<int>(dim);
      if (dim <= 128) rms_norm_warp_kernel<T, 4, HAS_W><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w);
      else if (dim <= 256) rms_norm_warp_kernel<T, 8, HAS_W><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w);
      else if (dim <= 512) rms_norm_warp_kernel<T, 16, HAS_W><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w);
      else rms_norm_warp_kernel<T, 32, HAS_W><<<blocks, RMS_BLOCK, 0, stream>>>(rows, d, sq_scale, eps, off, r, x, w);
    } else {
      unsigned threads = dim >= 4096 ? 1024 : dim >= 2048 ? 512 : 256;
      rms_norm_block_kernel<T, HAS_W><<<static_cast<unsigned>(rows), threads, 0, stream>>>(dim, sq_scale, eps, off, r, x, w);
    }
  }

  template <typename T>
  static mag_status_t rms_norm_typed(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *w = cmd.num_in > 1 ? cmd.in[1] : nullptr;
    if (mag_unlikely(!mag_tensor_is_contiguous(x) || !mag_tensor_is_contiguous(r) || (w && !mag_tensor_is_contiguous(w))))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: rms_norm: tensors must be contiguous.");
    int64_t numel = mag_tensor_numel(r);
    int64_t dim = r->meta.coords.shape[r->meta.coords.rank-1];
    if (mag_unlikely(!numel || !dim)) return MAG_OK;
    int64_t rows = numel/dim;
    if (mag_unlikely(rows > 0x7fffffff))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: rms_norm: too many rows (%" PRIi64 ").", rows);
    auto sq_scale = static_cast<float>(cmd.params->rms_norm.sq_scale); /* 1/D: RMS norm, 1: L2 norm */
    auto eps = static_cast<float>(cmd.params->rms_norm.eps);
    auto off = static_cast<float>(cmd.params->rms_norm.weight_offset);
    auto *pr = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    if (w) launch_rms_norm<T, true>(rows, dim, sq_scale, eps, off, pr, px, reinterpret_cast<const T *>(mag_tensor_data_ptr(w)), stream);
    else launch_rms_norm<T, false>(rows, dim, sq_scale, eps, off, pr, px, nullptr, stream);
    return MAG_OK;
  }

  mag_status_t norm_op_rms_norm(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    switch (cmd.out[0]->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return rms_norm_typed<float>(err, cmd, stream);
      case MAG_DTYPE_FLOAT16: return rms_norm_typed<half>(err, cmd, stream);
      case MAG_DTYPE_BFLOAT16: return rms_norm_typed<__nv_bfloat16>(err, cmd, stream);
      case MAG_DTYPE_FLOAT8_E4M3FN: return rms_norm_typed<__nv_fp8_e4m3>(err, cmd, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: rms_norm: unsupported dtype %s.", mag_type_trait(cmd.out[0]->meta.dtype)->name);
    }
  }
}
