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

#include "mag_cuda_misc.cuh"

#include "mag_cuda_unary.cuh"

#include <core/mag_prng_philox4x32.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>

namespace mag {
  static void cuda_check(cudaError_t e, const char *what) {
    if (mag_unlikely(e != cudaSuccess))
      mag_panic("%s: %s", what, cudaGetErrorString(e));
  }

  [[nodiscard]] static index_fault *index_fault_of(const mag_tensor_t *t) {
    return static_cast<const physical_device *>(t->storage->device->impl)->index_fault_ptr();
  }

  template <const bool SameLayout>
  __global__ static void one_hot_kernel(
    int total,
    int nc,
    int64_t *__restrict__ pr,
    const int64_t *__restrict__ pi,
    mag_coords_iter_t it,
    index_fault *fault
  ) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int step = blockDim.x*gridDim.x;
    for (; i < total; i += step) {
      int pir = SameLayout ? i : mag_coords_iter_to_offset(&it, i);
      int64_t cls = pi[pir];
      if (static_cast<uint64_t>(cls) >= static_cast<uint64_t>(nc)) {
        report_index_fault(fault, MAG_OP_ONE_HOT, cls, nc);
        continue;
      }
      pr[static_cast<int64_t>(i)*nc + cls] = 1;
    }
  }

  mag_status_t misc_op_one_hot(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    (void)err;
    mag_tensor_t *r = cmd.out[0];
    mag_tensor_t *idx = cmd.in[0];
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64 && idx->meta.dtype == MAG_DTYPE_INT64);
    int nc = cmd.params->one_hot.num_classes;
    int n = mag_tensor_numel(idx); // TODO: i64 numel
    auto *pr = reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(r));
    const auto *pidx = reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(idx));
    int blocks = (n+MISC_BLOCK_SIZE-1)/MISC_BLOCK_SIZE;
    if (std::array<const mag_tensor_t *, 2> tensors{r, idx}; mag_all_shapes_equal_and_contig(tensors.data(), tensors.size())) {
      one_hot_kernel<true><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, nc, pr, pidx, {}, index_fault_of(r));
    } else {
      mag_coords_iter_t it;
      mag_coords_iter_init(&it, &idx->meta.coords);
      one_hot_kernel<false><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, nc, pr, pidx, it, index_fault_of(r));
    }
    return MAG_OK;
  }

  template <typename T, const bool upper>
  __global__ static void tri_mask_kernel(
    int64_t total,
    T *__restrict__ br,
    const T *__restrict__ bx,
    mag_coords_iter_t cr,
    mag_coords_iter_t cx,
    int64_t diag
  ) {
    T z{};
    if constexpr (std::is_same_v<T, float>) z = 0.f;
    else if constexpr (std::is_same_v<T, half>) z = __float2half(0.f);
    else if constexpr (std::is_same_v<T, __nv_bfloat16>) z = __float2bfloat16(0.f);
    else z = T{};
    int64_t ti = static_cast<int64_t>(blockIdx.x)*static_cast<int64_t>(blockDim.x) + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(gridDim.x);
    int64_t cols = cr.shape[cr.rank-1];
    int64_t rows = cr.shape[cr.rank-2];
    int64_t mat = rows*cols;
    for (; ti < total; ti += step) {
      int64_t inner = ti % mat;
      int64_t row = inner / cols;
      int64_t col = inner - row*cols;
      int ri, xi;
      mag_coords_iter_offset2(&cr, &cx, ti, &ri, &xi);
      bool keep = upper ? (col - row) >= diag : (col - row) <= diag;
      br[ri] = keep ? bx[xi] : z;
    }
  }

  template <typename T, const bool upper>
  static void launch_tri_mask(mag_tensor_t *r, const mag_tensor_t *x, int64_t diag, cudaStream_t stream) {
    int64_t n = mag_tensor_numel(r);
    int64_t blocks = (n + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE;
    mag_coords_iter_t cr, cx;
    mag_coords_iter_init(&cr, &r->meta.coords);
    mag_coords_iter_init(&cx, &x->meta.coords);
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    tri_mask_kernel<T, upper><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, br, bx, cr, cx, diag);
  }

  mag_status_t misc_op_tril(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    int64_t diag = cmd.params->trilu.diag;
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_tri_mask<float, false>(r, x, diag, stream); break;
      case MAG_DTYPE_FLOAT16: launch_tri_mask<half, false>(r, x, diag, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_tri_mask<__nv_bfloat16, false>(r, x, diag, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_tri_mask<__nv_fp8_e4m3, false>(r, x, diag, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_tri_mask<uint8_t, false>(r, x, diag, stream); break;
      case MAG_DTYPE_INT8: launch_tri_mask<int8_t, false>(r, x, diag, stream); break;
      case MAG_DTYPE_UINT16: launch_tri_mask<uint16_t, false>(r, x, diag, stream); break;
      case MAG_DTYPE_INT16: launch_tri_mask<int16_t, false>(r, x, diag, stream); break;
      case MAG_DTYPE_UINT32: launch_tri_mask<uint32_t, false>(r, x, diag, stream); break;
      case MAG_DTYPE_INT32: launch_tri_mask<int32_t, false>(r, x, diag, stream); break;
      case MAG_DTYPE_UINT64: launch_tri_mask<uint64_t, false>(r, x, diag, stream); break;
      case MAG_DTYPE_INT64: launch_tri_mask<int64_t, false>(r, x, diag, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: tril: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t misc_op_triu(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    int64_t diag = cmd.params->trilu.diag;
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_tri_mask<float, true>(r, x, diag, stream); break;
      case MAG_DTYPE_FLOAT16: launch_tri_mask<half, true>(r, x, diag, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_tri_mask<__nv_bfloat16, true>(r, x, diag, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_tri_mask<__nv_fp8_e4m3, true>(r, x, diag, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_tri_mask<uint8_t, true>(r, x, diag, stream); break;
      case MAG_DTYPE_INT8: launch_tri_mask<int8_t, true>(r, x, diag, stream); break;
      case MAG_DTYPE_UINT16: launch_tri_mask<uint16_t, true>(r, x, diag, stream); break;
      case MAG_DTYPE_INT16: launch_tri_mask<int16_t, true>(r, x, diag, stream); break;
      case MAG_DTYPE_UINT32: launch_tri_mask<uint32_t, true>(r, x, diag, stream); break;
      case MAG_DTYPE_INT32: launch_tri_mask<int32_t, true>(r, x, diag, stream); break;
      case MAG_DTYPE_UINT64: launch_tri_mask<uint64_t, true>(r, x, diag, stream); break;
      case MAG_DTYPE_INT64: launch_tri_mask<int64_t, true>(r, x, diag, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: triu: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <typename T, const bool C>
  __global__ static void where_kernel(
    int n,
    T *__restrict__ br,
    const uint8_t *__restrict__ bc,
    const T *__restrict__ bx,
    const T *__restrict__ by,
    [[maybe_unused]] mag_coords_iter_t cr,
    [[maybe_unused]] mag_coords_iter_t cc,
    [[maybe_unused]] mag_coords_iter_t cx,
    [[maybe_unused]] mag_coords_iter_t cy
  ) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    int step = blockDim.x*gridDim.x;
    if constexpr (C) {
      for (; i < n; i += step) {
        br[i] = bc[i] ? bx[i] : by[i];
      }
    } else {
      for (; i < n; i += step) {
        int ri, ci, xi, yi;
        mag_coords_iter_offset4(&cr, &cc, &cx, &cy, i, &ri, &ci, &xi, &yi);
        br[ri] = bc[ci] ? bx[xi] : by[yi];
      }
    }
  }

  template <typename T>
  static void launch_where(mag_tensor_t *r, const mag_tensor_t *cond, const mag_tensor_t *x, const mag_tensor_t *y, cudaStream_t stream) {
    int n = mag_tensor_numel(r); // TODO: i64 numel
    int blocks = (n+UNARY_BLOCK_SIZE-1)/UNARY_BLOCK_SIZE;
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bc = reinterpret_cast<const uint8_t *>(mag_tensor_data_ptr(cond));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    const auto *by = reinterpret_cast<const T *>(mag_tensor_data_ptr(y));
    if (std::array<const mag_tensor_t *, 4> tensors{r, cond, x, y}; mag_all_shapes_equal_and_contig(tensors.data(), tensors.size())) {
      where_kernel<T, true><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(n, br, bc, bx, by, {}, {}, {}, {});
    } else {
      mag_coords_iter_t cr, cc, cx, cy;
      mag_coords_iter_init(&cr, &r->meta.coords);
      mag_coords_iter_init(&cc, &cond->meta.coords);
      mag_coords_iter_init(&cx, &x->meta.coords);
      mag_coords_iter_init(&cy, &y->meta.coords);
      where_kernel<T, false><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(n, br, bc, bx, by, cr, cc, cx, cy);
    }
  }

  mag_status_t misc_op_where(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *cond = cmd.in[0];
    const mag_tensor_t *x = cmd.in[1];
    const mag_tensor_t *y = cmd.in[2];
    mag_assert2(cond->meta.dtype == MAG_DTYPE_BOOLEAN);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_where<float>(r, cond, x, y, stream); break;
      case MAG_DTYPE_FLOAT16: launch_where<half>(r, cond, x, y, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_where<__nv_bfloat16>(r, cond, x, y, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_where<__nv_fp8_e4m3>(r, cond, x, y, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_where<uint8_t>(r, cond, x, y, stream); break;
      case MAG_DTYPE_INT8: launch_where<int8_t>(r, cond, x, y, stream); break;
      case MAG_DTYPE_UINT16: launch_where<uint16_t>(r, cond, x, y, stream); break;
      case MAG_DTYPE_INT16: launch_where<int16_t>(r, cond, x, y, stream); break;
      case MAG_DTYPE_UINT32: launch_where<uint32_t>(r, cond, x, y, stream); break;
      case MAG_DTYPE_INT32: launch_where<int32_t>(r, cond, x, y, stream); break;
      case MAG_DTYPE_UINT64: launch_where<uint64_t>(r, cond, x, y, stream); break;
      case MAG_DTYPE_INT64: launch_where<int64_t>(r, cond, x, y, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: where: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  /*
  ** repeat_back: r[c] = sum of x over every coordinate that repeat maps onto c. Dims are trailing-aligned, x
  ** coordinate ax lands on r coordinate ax % rd and leading x dims without an r counterpart are summed out.
  ** Each output enumerates its own contributors (no atomics, fixed order, so results are deterministic).
  */
  struct repeat_back_plan final {
    int rx;
    int delta;
    int64_t xd[MAG_MAX_DIMS];
    int64_t xs[MAG_MAX_DIMS];
    int64_t rd[MAG_MAX_DIMS];
    int64_t rs[MAG_MAX_DIMS];
    int rr;
  };

  struct repeat_back_slot final {
    int64_t ro;
    int64_t total;
    int64_t base[MAG_MAX_DIMS];
    int64_t step[MAG_MAX_DIMS];
    int64_t reps[MAG_MAX_DIMS];
  };

  __device__ __forceinline__ void repeat_back_locate(const repeat_back_plan &p, int64_t j, repeat_back_slot &s) {
    int64_t c[MAG_MAX_DIMS];
    s.ro = 0;
    for (int k=p.rr-1; k >= 0; --k) {
      c[k] = j % p.rd[k];
      j /= p.rd[k];
      s.ro += c[k]*p.rs[k];
    }
    s.total = 1;
    for (int k=0; k < p.rx; ++k) {
      int kd = k - p.delta;
      if (kd < 0) {
        s.base[k] = 0;
        s.step[k] = 1;
        s.reps[k] = p.xd[k];
      } else {
        s.base[k] = c[kd];
        s.step[k] = p.rd[kd];
        s.reps[k] = c[kd] < p.xd[k] ? (p.xd[k] - c[kd] - 1)/p.rd[kd] + 1 : 0;
      }
      s.total *= s.reps[k];
    }
  }

  __device__ __forceinline__ int64_t repeat_back_x_offset(const repeat_back_plan &p, const repeat_back_slot &s, int64_t t) {
    int64_t o = 0;
    for (int k=p.rx-1; k >= 0; --k) {
      int64_t m = t % s.reps[k];
      t /= s.reps[k];
      o += (s.base[k] + m*s.step[k])*p.xs[k];
    }
    return o;
  }

  template <typename T>
  __global__ static void repeat_back_thread_kernel(int64_t rn, repeat_back_plan p, T *__restrict__ br, const T *__restrict__ bx) {
    for (int64_t j = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x; j < rn; j += static_cast<int64_t>(blockDim.x)*gridDim.x) {
      repeat_back_slot s;
      repeat_back_locate(p, j, s);
      float acc = 0.f;
      for (int64_t t=0; t < s.total; ++t) acc += static_cast<float>(bx[repeat_back_x_offset(p, s, t)]);
      br[s.ro] = static_cast<T>(acc);
    }
  }

  static constexpr unsigned REPEAT_BACK_BLOCK = 256;

  template <typename T>
  __global__ static void repeat_back_block_kernel(int64_t rn, repeat_back_plan p, T *__restrict__ br, const T *__restrict__ bx) {
    __shared__ float part[REPEAT_BACK_BLOCK];
    for (int64_t j = blockIdx.x; j < rn; j += gridDim.x) {
      repeat_back_slot s;
      repeat_back_locate(p, j, s);
      float acc = 0.f;
      for (int64_t t=threadIdx.x; t < s.total; t += blockDim.x) acc += static_cast<float>(bx[repeat_back_x_offset(p, s, t)]);
      part[threadIdx.x] = acc;
      __syncthreads();
      for (unsigned w=blockDim.x>>1; w; w >>= 1) {
        if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
      }
      if (threadIdx.x == 0) br[s.ro] = static_cast<T>(part[0]);
      __syncthreads();
    }
  }

  template <typename T>
  static void launch_repeat_back(const mag_tensor_t *r, const mag_tensor_t *x, const repeat_back_plan &p, cudaStream_t stream) {
    int64_t rn = mag_tensor_numel(r);
    int64_t xn = mag_tensor_numel(x);
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    static constexpr int64_t k_max_grid = 65535*16;
    if (xn/std::max<int64_t>(rn, 1) >= 64) {
      auto grid = static_cast<unsigned>(std::min<int64_t>(rn, k_max_grid));
      repeat_back_block_kernel<T><<<grid, REPEAT_BACK_BLOCK, 0, stream>>>(rn, p, br, bx);
    } else {
      auto grid = static_cast<unsigned>(std::min<int64_t>((rn + 255)/256, k_max_grid));
      repeat_back_thread_kernel<T><<<grid, 256, 0, stream>>>(rn, p, br, bx);
    }
  }

  mag_status_t misc_op_repeat_back(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const auto &cr = r->meta.coords;
    const auto &cx = x->meta.coords;
    if (mag_unlikely(cx.rank < cr.rank))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: repeat_back: input rank %d is below output rank %d.", static_cast<int>(cx.rank), static_cast<int>(cr.rank));
    repeat_back_plan p {};
    p.rx = static_cast<int>(cx.rank);
    p.rr = static_cast<int>(cr.rank);
    p.delta = p.rx - p.rr;
    for (int k=0; k < p.rx; ++k) { p.xd[k] = cx.shape[k]; p.xs[k] = cx.strides[k]; }
    for (int k=0; k < p.rr; ++k) { p.rd[k] = cr.shape[k]; p.rs[k] = cr.strides[k]; }
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_repeat_back<float>(r, x, p, stream); return MAG_OK;
      case MAG_DTYPE_FLOAT16: launch_repeat_back<half>(r, x, p, stream); return MAG_OK;
      case MAG_DTYPE_BFLOAT16: launch_repeat_back<__nv_bfloat16>(r, x, p, stream); return MAG_OK;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_repeat_back<__nv_fp8_e4m3>(r, x, p, stream); return MAG_OK;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: repeat_back: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
  }

  template <typename T>
  __global__ static void gather_kernel_3d(
    T *__restrict__ br,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    int64_t inner,
    int64_t out_ax,
    int64_t ax,
    index_fault *fault
  ) {
    int64_t k = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    int64_t j = static_cast<int64_t>(blockIdx.y);
    int64_t o = static_cast<int64_t>(blockIdx.z);
    if (k >= inner) return;
    int64_t flat = (o*out_ax + j)*inner + k;
    int64_t g = __ldg(bi + flat);
    if (!wrap_index(fault, MAG_OP_GATHER, g, ax)) return;
    br[flat] = bx[(o*ax + g)*inner + k];
  }

  template <typename T>
  __global__ static void gather_kernel_flat(
    int64_t on,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    int64_t inner,
    int64_t out_ax,
    int64_t ax,
    index_fault *fault
  ) {
    int64_t flat = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(blockIdx.x) + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(gridDim.x);
    for (; flat < on; flat += step) {
      int64_t g = __ldg(bi + flat);
      if (!wrap_index(fault, MAG_OP_GATHER, g, ax)) continue;
      int64_t k = flat % inner;
      int64_t t = flat / inner;
      int64_t o = t / out_ax;
      br[flat] = bx[(o*ax + g)*inner + k];
    }
  }

  template <typename T>
  __global__ static void gather_kernel_strided(
    int64_t on,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    mag_tensor_t src,
    mag_tensor_t index,
    mag_tensor_t out,
    int64_t axis_in,
    int64_t ax,
    index_fault *fault
  ) {
    int64_t flat = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(blockIdx.x) + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(gridDim.x);
    for (; flat < on; flat += step) {
      int64_t oc[MAG_MAX_DIMS];
      int64_t tmp = flat;
      for (int64_t d = out.meta.coords.rank-1; d >= 0; --d) {
        oc[d] = tmp % out.meta.coords.shape[d];
        tmp /= out.meta.coords.shape[d];
      }
      int64_t index_offset = 0;
      for (int64_t d = 0; d < index.meta.coords.rank; ++d) index_offset += oc[d]*index.meta.coords.strides[d];
      int64_t g = __ldg(bi + index_offset);
      if (!wrap_index(fault, MAG_OP_GATHER, g, ax)) continue;
      int64_t src_off = 0, dst_off = 0;
      for (int64_t d = 0; d < src.meta.coords.rank; ++d) src_off += (d == axis_in ? g : oc[d])*src.meta.coords.strides[d];
      for (int64_t d = 0; d < out.meta.coords.rank; ++d) dst_off += oc[d]*out.meta.coords.strides[d];
      br[dst_off] = bx[src_off];
    }
  }

  template <typename T>
  static void launch_gather(const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *src = cmd.in[0];
    const mag_tensor_t *index = cmd.in[1];
    int64_t axis = cmd.params->gather.dim;
    if (axis < 0) axis += src->meta.coords.rank;
    mag_assert2(axis >= 0 && axis < src->meta.coords.rank);
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(src));
    const auto *bi = reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index));
    int64_t ax = src->meta.coords.shape[axis];
    index_fault *fault = index_fault_of(r);
    bool same_outer_shape = true;
    for (int64_t d=0; d < src->meta.coords.rank && same_outer_shape; ++d)
      same_outer_shape = d == axis || r->meta.coords.shape[d] == src->meta.coords.shape[d];
    if (same_outer_shape && mag_tensor_is_contiguous(src) && mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(index)) {
      int64_t inner = 1;
      for (int64_t d = axis+1; d < src->meta.coords.rank; ++d) inner *= src->meta.coords.shape[d];
      int64_t out_ax = r->meta.coords.shape[axis];
      int64_t outer = r->meta.numel / (out_ax*inner);
      constexpr int64_t MAX_DIM = 65535;
      if (outer <= MAX_DIM && out_ax <= MAX_DIM) {
        dim3 block(MISC_BLOCK_SIZE, 1, 1);
        dim3 grid(
          static_cast<unsigned>((inner + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE),
          static_cast<unsigned>(out_ax),
          static_cast<unsigned>(outer)
        );
        gather_kernel_3d<T><<<grid, block, 0, stream>>>(br, bx, bi, inner, out_ax, ax, fault);
      } else {
        int64_t on = r->meta.numel;
        int64_t blocks = (on + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE;
        gather_kernel_flat<T><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(on, br, bx, bi, inner, out_ax, ax, fault);
      }
    } else {
      int64_t on = r->meta.numel;
      int64_t blocks = (on + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE;
      gather_kernel_strided<T><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(on, br, bx, bi, *src, *index, *r, axis, ax, fault);
    }
  }

  mag_status_t misc_op_gather(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_gather<float>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_gather<half>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_gather<__nv_bfloat16>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_gather<__nv_fp8_e4m3>(cmd, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_gather<uint8_t>(cmd, stream); break;
      case MAG_DTYPE_INT8: launch_gather<int8_t>(cmd, stream); break;
      case MAG_DTYPE_UINT16: launch_gather<uint16_t>(cmd, stream); break;
      case MAG_DTYPE_INT16: launch_gather<int16_t>(cmd, stream); break;
      case MAG_DTYPE_UINT32: launch_gather<uint32_t>(cmd, stream); break;
      case MAG_DTYPE_INT32: launch_gather<int32_t>(cmd, stream); break;
      case MAG_DTYPE_UINT64: launch_gather<uint64_t>(cmd, stream); break;
      case MAG_DTYPE_INT64: launch_gather<int64_t>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: gather: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <typename T>
  __global__ static void embedding_kernel_2d(
    T *__restrict__ br,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    int64_t row_size,
    int64_t vocab_size,
    index_fault *fault
  ) {
    int64_t col = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    int64_t row = static_cast<int64_t>(blockIdx.y);
    if (col >= row_size) return;
    int64_t g = __ldg(bi + row);
    if (!wrap_index(fault, MAG_OP_EMBEDDING, g, vocab_size)) return;
    br[row*row_size + col] = bx[g*row_size + col];
  }

  template <typename T>
  __global__ static void embedding_kernel_flat(
    int64_t on,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    int64_t row_size,
    int64_t vocab_size,
    index_fault *fault
  ) {
    int64_t flat = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(blockIdx.x) + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(gridDim.x);
    for (; flat < on; flat += step) {
      int64_t row = flat / row_size;
      int64_t col = flat % row_size;
      int64_t g = __ldg(bi + row);
      if (!wrap_index(fault, MAG_OP_EMBEDDING, g, vocab_size)) continue;
      br[flat] = bx[g*row_size + col];
    }
  }

  template <typename T>
  static void launch_embedding(mag_tensor_t *r, const mag_tensor_t *weight, const mag_tensor_t *indices, cudaStream_t stream) {
    int64_t vocab_size = weight->meta.coords.shape[0];
    int64_t row_size = weight->meta.numel / vocab_size;
    int64_t n_indices = indices->meta.numel;
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(weight));
    const auto *bi = reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(indices));
    constexpr int64_t MAX_DIM = 65535;
    if (n_indices <= MAX_DIM) {
      dim3 block(MISC_BLOCK_SIZE, 1, 1);
      dim3 grid(
        static_cast<unsigned>((row_size + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE),
        static_cast<unsigned>(n_indices)
      );
      embedding_kernel_2d<T><<<grid, block, 0, stream>>>(br, bx, bi, row_size, vocab_size, index_fault_of(r));
    } else {
      int64_t on = n_indices*row_size;
      int64_t blocks = (on + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE;
      embedding_kernel_flat<T><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(on, br, bx, bi, row_size, vocab_size, index_fault_of(r));
    }
  }

  mag_status_t misc_op_embedding(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(mag_tensor_is_contiguous(r));
    mag_tensor_t *weight = cmd.in[0]; /* The kernels index weight and indices densely: strided/broadcast views need a contiguous copy */
    mag_tensor_t *indices = cmd.in[1];
    if (mag_status_t stat = mag_contiguous(err, &weight, weight); mag_iserr(stat)) return stat;
    if (mag_status_t stat = mag_contiguous(err, &indices, indices); mag_iserr(stat)) {
      mag_tensor_decref(weight);
      return stat;
    }
    mag_status_t stat = MAG_OK;
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32:       launch_embedding<float>(r, weight, indices, stream); break;
      case MAG_DTYPE_FLOAT16:       launch_embedding<half>(r, weight, indices, stream); break;
      case MAG_DTYPE_BFLOAT16:      launch_embedding<__nv_bfloat16>(r, weight, indices, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_embedding<__nv_fp8_e4m3>(r, weight, indices, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8:         launch_embedding<uint8_t>(r, weight, indices, stream); break;
      case MAG_DTYPE_INT8:          launch_embedding<int8_t>(r, weight, indices, stream); break;
      case MAG_DTYPE_UINT16:        launch_embedding<uint16_t>(r, weight, indices, stream); break;
      case MAG_DTYPE_INT16:         launch_embedding<int16_t>(r, weight, indices, stream); break;
      case MAG_DTYPE_UINT32:        launch_embedding<uint32_t>(r, weight, indices, stream); break;
      case MAG_DTYPE_INT32:         launch_embedding<int32_t>(r, weight, indices, stream); break;
      case MAG_DTYPE_UINT64:        launch_embedding<uint64_t>(r, weight, indices, stream); break;
      case MAG_DTYPE_INT64:         launch_embedding<int64_t>(r, weight, indices, stream); break;
      default: stat = mag_set_error(err, MAG_ERR_KERNEL, "cuda: embedding: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name); break;
    }
    mag_tensor_decref(weight);
    mag_tensor_decref(indices);
    return stat;
  }

  template <typename T>
  __global__ static void cat_kernel_2d(
    T *__restrict__ br, const T *__restrict__ bx,
    int64_t jk_total, int64_t out_jk_base, int64_t out_jk_stride
  ) {
    int64_t jk = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    int64_t o  = static_cast<int64_t>(blockIdx.y);
    if (jk >= jk_total) return;
    br[o*out_jk_stride + out_jk_base + jk] = bx[o*jk_total + jk];
  }

  template <typename T>
  __global__ static void cat_kernel_2d_strided(
    T *__restrict__ br, const T *__restrict__ bx,
    int64_t jk_total, int64_t out_jk_base, int64_t out_jk_stride, int64_t outer
  ) {
    int64_t jk = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (jk >= jk_total) return;
    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y)
      br[o*out_jk_stride + out_jk_base + jk] = bx[o*jk_total + jk];
  }

  template <typename T>
  __global__ static void cat_kernel_nc(
    int64_t numel,
    T *__restrict__ br, const T *__restrict__ bx,
    int64_t inner, int64_t xi_dim, int64_t out_dim, int64_t dst_off, int64_t outer,
    mag_tensor_t src_t, int64_t axis
  ) {
    int64_t flat = static_cast<int64_t>(blockDim.x)*blockIdx.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*gridDim.x;
    for (; flat < numel; flat += step) {
      int64_t k = flat % inner;
      int64_t t = flat / inner;
      int64_t j = t % xi_dim;
      int64_t o = t / xi_dim;
      int64_t src_off = j*src_t.meta.coords.strides[axis];
      int64_t o_rem = o;
      for (int64_t d = axis - 1; d >= 0; --d) {
        src_off += (o_rem % src_t.meta.coords.shape[d])*src_t.meta.coords.strides[d];
        o_rem /= src_t.meta.coords.shape[d];
      }
      int64_t k_rem = k;
      for (int64_t d = src_t.meta.coords.rank - 1; d > axis; --d) {
        src_off += (k_rem % src_t.meta.coords.shape[d])*src_t.meta.coords.strides[d];
        k_rem /= src_t.meta.coords.shape[d];
      }
      br[(o*out_dim + dst_off + j)*inner + k] = bx[src_off];
    }
  }

  template <typename T>
  static void launch_cat(const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(mag_tensor_is_contiguous(r));
    const int64_t dim = cmd.params->cat.dim;
    const int64_t R = r->meta.coords.rank;
    T *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    int64_t inner = 1;
    for (int64_t d = dim+1; d < R; ++d) inner *= r->meta.coords.shape[d];
    int64_t outer = 1;
    for (int64_t d = 0; d < dim; ++d) outer *= r->meta.coords.shape[d];
    int64_t out_dim = r->meta.coords.shape[dim];
    constexpr int64_t MAX_OUTER = 65535;
    int64_t dst_off = 0;
    for (uint32_t i = 0; i < cmd.num_in; ++i) {
      const mag_tensor_t *x = cmd.in[i];
      int64_t xi_dim = x->meta.coords.shape[dim];
      if (!x->meta.numel) { /* Nothing to copy, and a zero-sized grid is an invalid launch */
        dst_off += xi_dim;
        continue;
      }
      const T *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
      if (mag_tensor_is_contiguous(x)) {
        int64_t jk_total    = xi_dim*inner;
        int64_t out_jk_base = dst_off*inner;
        int64_t out_jk_str  = out_dim*inner;
        dim3 block(MISC_BLOCK_SIZE, 1, 1);
        unsigned gx = static_cast<unsigned>((jk_total + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE);
        if (outer <= MAX_OUTER) {
          dim3 grid(gx, static_cast<unsigned>(outer), 1);
          cat_kernel_2d<T><<<grid, block, 0, stream>>>(br, bx, jk_total, out_jk_base, out_jk_str);
        } else {
          dim3 grid(gx, static_cast<unsigned>(MAX_OUTER), 1);
          cat_kernel_2d_strided<T><<<grid, block, 0, stream>>>(br, bx, jk_total, out_jk_base, out_jk_str, outer);
        }
      } else {
        int64_t numel  = outer*xi_dim*inner;
        int64_t blocks = (numel + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE;
        cat_kernel_nc<T><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(numel, br, bx, inner, xi_dim, out_dim, dst_off, outer, *x, dim);
      }
      dst_off += xi_dim;
    }
  }

  mag_status_t misc_op_cat(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32:       launch_cat<float>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16:       launch_cat<half>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16:      launch_cat<__nv_bfloat16>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_cat<__nv_fp8_e4m3>(cmd, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8:         launch_cat<uint8_t>(cmd, stream); break;
      case MAG_DTYPE_INT8:          launch_cat<int8_t>(cmd, stream); break;
      case MAG_DTYPE_UINT16:        launch_cat<uint16_t>(cmd, stream); break;
      case MAG_DTYPE_INT16:         launch_cat<int16_t>(cmd, stream); break;
      case MAG_DTYPE_UINT32:        launch_cat<uint32_t>(cmd, stream); break;
      case MAG_DTYPE_INT32:         launch_cat<int32_t>(cmd, stream); break;
      case MAG_DTYPE_UINT64:        launch_cat<uint64_t>(cmd, stream); break;
      case MAG_DTYPE_INT64:         launch_cat<int64_t>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: cat: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  /* Top-k runs entirely on unsigned integer keys. Every supported dtype maps to an unsigned integer that
     orders the way the values do, which turns "find the k largest" into a radix problem: no comparator, no
     data dependent branching, and one pass structure that serves every dtype. */
  template <typename T>
  struct topk_order {
    using key_t = uint32_t;
    [[nodiscard]] static __device__ __forceinline__ key_t encode(T x) {
      if constexpr (std::is_signed_v<T>) return static_cast<uint32_t>(static_cast<int32_t>(x))^0x80000000u;
      else return static_cast<uint32_t>(x);
    }
  };

  /* Flipping the sign bit on positives and every bit on negatives turns IEEE 754 into its total order: -0
     lands just below +0, and NaNs fall outside the finite range at whichever end their sign points to. */
  [[nodiscard]] static __device__ __forceinline__ uint32_t topk_encode_f32(float x) {
    if (isnan(x)) return 0xFFFFFFFFu; /* NaN is the largest value whatever its sign bit (torch); a negative NaN would sort below -inf */
    if (x == 0.f) x = 0.f; /* -0 == +0: equal keys, so ties resolve by position (stable sort) */
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u|0x80000000u);
  }

  /* The narrow floats widen to float exactly and monotonically, so they can share its encoding. */
  template <> struct topk_order<float> {
    using key_t = uint32_t;
    [[nodiscard]] static __device__ __forceinline__ uint32_t encode(float x) { return topk_encode_f32(x); }
  };
  template <> struct topk_order<half> {
    using key_t = uint32_t;
    [[nodiscard]] static __device__ __forceinline__ uint32_t encode(half x) { return topk_encode_f32(__half2float(x)); }
  };
  template <> struct topk_order<__nv_bfloat16> {
    using key_t = uint32_t;
    [[nodiscard]] static __device__ __forceinline__ uint32_t encode(__nv_bfloat16 x) { return topk_encode_f32(__bfloat162float(x)); }
  };
  template <> struct topk_order<__nv_fp8_e4m3> {
    using key_t = uint32_t;
    [[nodiscard]] static __device__ __forceinline__ uint32_t encode(__nv_fp8_e4m3 x) { return topk_encode_f32(static_cast<float>(x)); }
  };
  template <> struct topk_order<int64_t> {
    using key_t = uint64_t;
    [[nodiscard]] static __device__ __forceinline__ uint64_t encode(int64_t x) { return static_cast<uint64_t>(x)^0x8000000000000000ull; }
  };
  template <> struct topk_order<uint64_t> {
    using key_t = uint64_t;
    [[nodiscard]] static __device__ __forceinline__ uint64_t encode(uint64_t x) { return x; }
  };

  /* The composite has to hold the ordering key plus a 32 bit position, so 64 bit keys need the wider slot. */
  template <typename K> struct topk_composite;
  template <> struct topk_composite<uint32_t> { using type = uint64_t; };
  template <> struct topk_composite<uint64_t> { using type = unsigned __int128; };

  static constexpr int MAG_TOPK_BLOCK = 512;
  static constexpr int MAG_TOPK_RADIX_BITS = 8;
  static constexpr int MAG_TOPK_RADIX_BINS = 1<<MAG_TOPK_RADIX_BITS;
  static constexpr int MAG_TOPK_POS_BITS = 32;

  /* One integer carries both the ordering key and the position, so every composite within a row is distinct
     and the k largest of them are exactly the k elements the op must return, in the order it must return
     them. The position rides in the low bits complemented, so a tie on value resolves towards the lower
     index, which is the rule the CPU kernel follows. Smallest-first is the same search over complemented
     keys, which is why only the key is flipped and the position is not. */
  template <typename T>
  [[nodiscard]] static __device__ __forceinline__ typename topk_composite<typename topk_order<T>::key_t>::type
  topk_make(T value, int64_t pos, bool largest) {
    using key_t = typename topk_order<T>::key_t;
    using comp_t = typename topk_composite<key_t>::type;
    key_t key = topk_order<T>::encode(value);
    if (!largest) key = static_cast<key_t>(~key);
    return (static_cast<comp_t>(key)<<MAG_TOPK_POS_BITS)|static_cast<comp_t>(~static_cast<uint32_t>(pos));
  }

  template <typename T>
  __global__ static void topk_rows_kernel(
    int64_t dim_size,
    int64_t k,
    bool largest,
    int64_t R,
    int64_t dim,
    int64_t stride_x_dim,
    int64_t stride_v_dim,
    mag_tensor_t x_t,
    mag_tensor_t v_t,
    const T *bx,
    T *bv,
    int64_t *bi,
    char *scratch_base,
    size_t row_bytes,
    int64_t sort_len
  ) {
    using key_t = typename topk_order<T>::key_t;
    using comp_t = typename topk_composite<key_t>::type;
    constexpr int used_bits = static_cast<int>(sizeof(key_t))*8 + MAG_TOPK_POS_BITS;
    constexpr int num_passes = used_bits/MAG_TOPK_RADIX_BITS;
    int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t *shape_x = x_t.meta.coords.shape;
    const int64_t *str_x = x_t.meta.coords.strides;
    const int64_t *str_v = v_t.meta.coords.strides;
    int64_t outer_rank = R - 1;
    int64_t shape_outer[MAG_MAX_DIMS];
    int64_t mult_outer[MAG_MAX_DIMS];
    int64_t outer_to_full[MAG_MAX_DIMS];
    {
      int64_t t=0;
      for (int64_t d=0; d < R; ++d) {
        if (d == dim) continue;
        shape_outer[t] = shape_x[d];
        outer_to_full[t] = d;
        ++t;
      }
      for (int64_t t2=0; t2 < outer_rank; ++t2) {
        int64_t m=1;
        for (int64_t k2=t2+1; k2 < outer_rank; ++k2)
          m *= shape_outer[k2];
        mult_outer[t2] = m;
      }
    }
    int64_t rtmp = row;
    int64_t base_idx[MAG_MAX_DIMS] = {0};
    for (int64_t t=0; t < outer_rank; ++t) {
      int64_t q = mult_outer[t] == 0 ? 0 : rtmp/mult_outer[t];
      if (mult_outer[t] != 0) rtmp = rtmp%mult_outer[t];
      base_idx[outer_to_full[t]] = q;
    }
    base_idx[dim] = 0;
    int64_t off_x0=0;
    int64_t off_v0=0;
    for (int64_t d=0; d < R; ++d) {
      off_x0 += base_idx[d]*str_x[d];
      off_v0 += base_idx[d]*str_v[d];
    }
    comp_t *comps = reinterpret_cast<comp_t *>(scratch_base + static_cast<size_t>(row)*row_bytes);
    comp_t *sorted = comps + dim_size;
    __shared__ uint32_t hist[MAG_TOPK_RADIX_BINS];
    __shared__ comp_t sh_prefix;
    __shared__ int64_t sh_rank;
    __shared__ uint32_t sh_count;
    for (int64_t p=threadIdx.x; p < dim_size; p += blockDim.x)
      comps[p] = topk_make<T>(bx[off_x0 + p*stride_x_dim], p, largest);
    if (threadIdx.x == 0) {
      sh_prefix = 0;
      sh_rank = k;
    }
    __syncthreads();
    comp_t hi_mask = 0;
    for (int pass=0; pass < num_passes; ++pass) {
      int shift = used_bits - MAG_TOPK_RADIX_BITS*(pass+1);
      for (int b=threadIdx.x; b < MAG_TOPK_RADIX_BINS; b += blockDim.x) hist[b] = 0;
      __syncthreads();
      comp_t prefix = sh_prefix;
      for (int64_t p=threadIdx.x; p < dim_size; p += blockDim.x) {
        comp_t c = comps[p];
        if ((c & hi_mask) == prefix)
          atomicAdd(hist + static_cast<uint32_t>((c>>shift)&0xFF), 1u);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int64_t rank = sh_rank;
        for (int b=MAG_TOPK_RADIX_BINS-1; b >= 0; --b) {
          int64_t cnt = static_cast<int64_t>(hist[b]);
          if (cnt >= rank) {
            sh_prefix |= static_cast<comp_t>(static_cast<uint32_t>(b))<<shift;
            break;
          }
          rank -= cnt;
        }
        sh_rank = rank;
      }
      __syncthreads();
      hi_mask |= static_cast<comp_t>(0xFFu)<<shift;
    }
    comp_t threshold = sh_prefix;
    if (threadIdx.x == 0) sh_count = 0;
    __syncthreads();
    for (int64_t p=threadIdx.x; p < dim_size; p += blockDim.x) {
      comp_t c = comps[p];
      if (c >= threshold) sorted[atomicAdd(&sh_count, 1u)] = c;
    }
    __syncthreads();
    for (int64_t p=static_cast<int64_t>(sh_count)+threadIdx.x; p < sort_len; p += blockDim.x)
      sorted[p] = 0;
    __syncthreads();
    for (int64_t size=2; size <= sort_len; size <<= 1) {
      for (int64_t stride=size>>1; stride > 0; stride >>= 1) {
        for (int64_t i=threadIdx.x; i < sort_len; i += blockDim.x) {
          int64_t j = i^stride;
          if (j > i) {
            comp_t a = sorted[i];
            comp_t b = sorted[j];
            if ((i & size) == 0 ? a < b : a > b) {
              sorted[i] = b;
              sorted[j] = a;
            }
          }
        }
        __syncthreads();
      }
    }
    for (int64_t r=threadIdx.x; r < k; r += blockDim.x) {
      int64_t pos = static_cast<int64_t>(~static_cast<uint32_t>(sorted[r]));
      int64_t off_v = off_v0 + r*stride_v_dim;
      bv[off_v] = bx[off_x0 + pos*stride_x_dim];
      bi[off_v] = pos;
    }
  }

  template <typename T>
  static mag_status_t launch_topk(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    using key_t = typename topk_order<T>::key_t;
    using comp_t = typename topk_composite<key_t>::type;
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *v = cmd.out[0];
    mag_tensor_t *idx = cmd.out[1];
    const int64_t k = cmd.params->topk.k;
    int64_t dim = cmd.params->topk.dim;
    bool largest = cmd.params->topk.largest;
    int64_t R = x->meta.coords.rank;
    mag_assert2(dim >= 0 && dim < R);
    const int64_t dim_size = x->meta.coords.shape[dim];
    mag_assert2(k > 0 && k <= dim_size);
    int64_t outer_count = x->meta.numel/dim_size;
    if (outer_count <= 0) return MAG_OK;
    if (mag_unlikely(dim_size > 0xFFFFFFFFll))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: topk: reduced dimension of %lld exceeds the supported maximum of %lld.", static_cast<long long>(dim_size), 0xFFFFFFFFll);
    int64_t sort_len = 1;
    while (sort_len < k) sort_len <<= 1;
    size_t row_bytes = (static_cast<size_t>(dim_size) + static_cast<size_t>(sort_len))*sizeof(comp_t);
    size_t scratch_bytes = row_bytes*static_cast<size_t>(outer_count);
    void *d_scratch = nullptr;
    if (cudaError_t ce = stream_alloc(&d_scratch, scratch_bytes, stream); mag_unlikely(ce != cudaSuccess)) return mag_set_error(err, MAG_ERR_OOM, "cuda: topk device allocation of %zu bytes failed: %s.", scratch_bytes, cudaGetErrorString(ce));
    const T *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    T *bv = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(v));
    int64_t *bi = reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(idx));
    int64_t stride_x_dim = x->meta.coords.strides[dim];
    int64_t stride_v_dim = v->meta.coords.strides[dim];
    topk_rows_kernel<T><<<static_cast<unsigned>(outer_count), MAG_TOPK_BLOCK, 0, stream>>>(
      dim_size, k, largest, R, dim, stride_x_dim, stride_v_dim,
      *x, *v, bx, bv, bi, reinterpret_cast<char *>(d_scratch), row_bytes, sort_len);
    if (cudaError_t ce = cudaGetLastError(); mag_unlikely(ce != cudaSuccess)) {
      cuda_check(stream_free(d_scratch, stream), "topk scratch free");
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: topk kernel launch failed: %s.", cudaGetErrorString(ce));
    }
    cuda_check(stream_free(d_scratch, stream), "topk scratch free");
    return MAG_OK;
  }

  mag_status_t misc_op_topk(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return launch_topk<float>(err, cmd, stream);
      case MAG_DTYPE_FLOAT16: return launch_topk<half>(err, cmd, stream);
      case MAG_DTYPE_BFLOAT16: return launch_topk<__nv_bfloat16>(err, cmd, stream);
      case MAG_DTYPE_FLOAT8_E4M3FN: return launch_topk<__nv_fp8_e4m3>(err, cmd, stream);
      case MAG_DTYPE_UINT8: return launch_topk<uint8_t>(err, cmd, stream);
      case MAG_DTYPE_INT8: return launch_topk<int8_t>(err, cmd, stream);
      case MAG_DTYPE_UINT16: return launch_topk<uint16_t>(err, cmd, stream);
      case MAG_DTYPE_INT16: return launch_topk<int16_t>(err, cmd, stream);
      case MAG_DTYPE_UINT32: return launch_topk<uint32_t>(err, cmd, stream);
      case MAG_DTYPE_INT32: return launch_topk<int32_t>(err, cmd, stream);
      case MAG_DTYPE_UINT64: return launch_topk<uint64_t>(err, cmd, stream);
      case MAG_DTYPE_INT64: return launch_topk<int64_t>(err, cmd, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: topk: unsupported dtype: %s.", mag_type_trait(x->meta.dtype)->name);
    }
  }

  template <typename T> struct sort_is_float : std::false_type {};
  template <> struct sort_is_float<float> : std::true_type {};
  template <> struct sort_is_float<half> : std::true_type {};
  template <> struct sort_is_float<__nv_bfloat16> : std::true_type {};
  template <> struct sort_is_float<__nv_fp8_e4m3> : std::true_type {};

  [[nodiscard]] static __device__ __forceinline__ float sort_to_f32(float x) { return x; }
  [[nodiscard]] static __device__ __forceinline__ float sort_to_f32(half x) { return __half2float(x); }
  [[nodiscard]] static __device__ __forceinline__ float sort_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
  [[nodiscard]] static __device__ __forceinline__ float sort_to_f32(__nv_fp8_e4m3 x) { return static_cast<float>(x); }

  template <typename T>
  [[nodiscard]] static __device__ __forceinline__ typename topk_composite<typename topk_order<T>::key_t>::type
  sort_make(T value, int64_t pos, bool descending) {
    using key_t = typename topk_order<T>::key_t;
    using comp_t = typename topk_composite<key_t>::type;
    key_t key;
    if constexpr (sort_is_float<T>::value) {
      float f = sort_to_f32(value);
      key = isnan(f) ? static_cast<key_t>(0xFFFFFFFFu) : static_cast<key_t>(topk_encode_f32(f));
    } else {
      key = topk_order<T>::encode(value);
    }
    if (!descending) key = static_cast<key_t>(~key);
    return (static_cast<comp_t>(key)<<MAG_TOPK_POS_BITS)|static_cast<comp_t>(~static_cast<uint32_t>(pos));
  }

  static constexpr int MAG_SORT_BLOCK = 512;
  static constexpr int MAG_SORT_SMALL_MAX = 32;
  static constexpr size_t MAG_SORT_SCRATCH_BUDGET = static_cast<size_t>(64)<<20;

  __device__ __forceinline__ static void sort_row_offsets(
    const mag_tensor_t &x_t,
    const mag_tensor_t &i_t,
    const mag_tensor_t &v_t,
    int64_t R,
    int64_t dim,
    int64_t row,
    int64_t &off_x0,
    int64_t &off_i0,
    int64_t &off_v0
  ) {
    const int64_t *shape_x = x_t.meta.coords.shape;
    int64_t outer_rank = R - 1;
    int64_t shape_outer[MAG_MAX_DIMS];
    int64_t mult_outer[MAG_MAX_DIMS];
    int64_t outer_to_full[MAG_MAX_DIMS];
    int64_t t=0;
    for (int64_t d=0; d < R; ++d) {
      if (d == dim) continue;
      shape_outer[t] = shape_x[d];
      outer_to_full[t] = d;
      ++t;
    }
    for (int64_t t2=0; t2 < outer_rank; ++t2) {
      int64_t m=1;
      for (int64_t k2=t2+1; k2 < outer_rank; ++k2)
        m *= shape_outer[k2];
      mult_outer[t2] = m;
    }
    int64_t rtmp = row;
    int64_t base_idx[MAG_MAX_DIMS] = {0};
    for (int64_t t3=0; t3 < outer_rank; ++t3) {
      int64_t q = mult_outer[t3] == 0 ? 0 : rtmp/mult_outer[t3];
      if (mult_outer[t3] != 0) rtmp = rtmp%mult_outer[t3];
      base_idx[outer_to_full[t3]] = q;
    }
    base_idx[dim] = 0;
    off_x0 = 0;
    off_i0 = 0;
    off_v0 = 0;
    for (int64_t d=0; d < R; ++d) {
      off_x0 += base_idx[d]*x_t.meta.coords.strides[d];
      off_i0 += base_idx[d]*i_t.meta.coords.strides[d];
      off_v0 += base_idx[d]*v_t.meta.coords.strides[d];
    }
  }

  template <typename T, bool WithValues>
  __global__ static void sort_small_rows_kernel(
    int64_t outer_count,
    int64_t dim_size,
    bool descending,
    int64_t R,
    int64_t dim,
    int64_t stride_x_dim,
    int64_t stride_v_dim,
    int64_t stride_i_dim,
    mag_tensor_t x_t,
    mag_tensor_t i_t,
    mag_tensor_t v_t,
    const T *bx,
    T *bv,
    int64_t *bi
  ) {
    using key_t = typename topk_order<T>::key_t;
    using comp_t = typename topk_composite<key_t>::type;
    int64_t row = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (row >= outer_count) return;
    int64_t off_x0, off_i0, off_v0;
    sort_row_offsets(x_t, i_t, v_t, R, dim, row, off_x0, off_i0, off_v0);
    comp_t buf[MAG_SORT_SMALL_MAX];
    for (int64_t p=0; p < dim_size; ++p) {
      comp_t c = sort_make<T>(bx[off_x0 + p*stride_x_dim], p, descending);
      int64_t j = p;
      while (j > 0 && buf[j-1] < c) {
        buf[j] = buf[j-1];
        --j;
      }
      buf[j] = c;
    }
    for (int64_t r=0; r < dim_size; ++r) {
      int64_t pos = static_cast<int64_t>(~static_cast<uint32_t>(buf[r]));
      bi[off_i0 + r*stride_i_dim] = pos;
      if constexpr (WithValues) bv[off_v0 + r*stride_v_dim] = bx[off_x0 + pos*stride_x_dim];
    }
  }

  template <typename T, bool WithValues>
  __global__ static void sort_rows_kernel(
    int64_t row_base,
    int64_t dim_size,
    bool descending,
    int64_t R,
    int64_t dim,
    int64_t stride_x_dim,
    int64_t stride_v_dim,
    int64_t stride_i_dim,
    mag_tensor_t x_t,
    mag_tensor_t i_t,
    mag_tensor_t v_t,
    const T *bx,
    T *bv,
    int64_t *bi,
    char *scratch_base,
    size_t row_bytes,
    int64_t sort_len
  ) {
    using key_t = typename topk_order<T>::key_t;
    using comp_t = typename topk_composite<key_t>::type;
    int64_t row = row_base + static_cast<int64_t>(blockIdx.x);
    int64_t off_x0, off_i0, off_v0;
    sort_row_offsets(x_t, i_t, v_t, R, dim, row, off_x0, off_i0, off_v0);
    comp_t *sorted = reinterpret_cast<comp_t *>(scratch_base + static_cast<size_t>(blockIdx.x)*row_bytes);
    for (int64_t p=threadIdx.x; p < dim_size; p += blockDim.x)
      sorted[p] = sort_make<T>(bx[off_x0 + p*stride_x_dim], p, descending);
    for (int64_t p=dim_size+threadIdx.x; p < sort_len; p += blockDim.x)
      sorted[p] = 0;
    __syncthreads();
    for (int64_t size=2; size <= sort_len; size <<= 1) {
      for (int64_t stride=size>>1; stride > 0; stride >>= 1) {
        for (int64_t i=threadIdx.x; i < sort_len; i += blockDim.x) {
          int64_t j = i^stride;
          if (j > i) {
            comp_t a = sorted[i];
            comp_t b = sorted[j];
            if ((i & size) == 0 ? a < b : a > b) {
              sorted[i] = b;
              sorted[j] = a;
            }
          }
        }
        __syncthreads();
      }
    }
    for (int64_t r=threadIdx.x; r < dim_size; r += blockDim.x) {
      int64_t pos = static_cast<int64_t>(~static_cast<uint32_t>(sorted[r]));
      bi[off_i0 + r*stride_i_dim] = pos;
      if constexpr (WithValues) bv[off_v0 + r*stride_v_dim] = bx[off_x0 + pos*stride_x_dim];
    }
  }

  template <typename T, bool WithValues>
  static mag_status_t launch_sort(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    using key_t = typename topk_order<T>::key_t;
    using comp_t = typename topk_composite<key_t>::type;
    const char *name = WithValues ? "sort" : "argsort";
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *v = WithValues ? cmd.out[0] : nullptr;
    mag_tensor_t *idx = cmd.out[WithValues ? 1 : 0];
    int64_t dim = cmd.params->sort.dim;
    bool descending = cmd.params->sort.descending;
    int64_t R = x->meta.coords.rank;
    mag_assert2(dim >= 0 && dim < R);
    if (x->meta.numel == 0) return MAG_OK;
    const int64_t dim_size = x->meta.coords.shape[dim];
    int64_t outer_count = x->meta.numel/dim_size;
    if (mag_unlikely(dim_size > 0xFFFFFFFFll))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: %s: sorted dimension of %lld exceeds the supported maximum of %lld.", name, static_cast<long long>(dim_size), 0xFFFFFFFFll);
    const T *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    T *bv = v ? reinterpret_cast<T *>(mag_tensor_data_ptr_mut(v)) : nullptr;
    int64_t *bi = reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(idx));
    int64_t stride_x_dim = x->meta.coords.strides[dim];
    int64_t stride_v_dim = v ? v->meta.coords.strides[dim] : 0;
    int64_t stride_i_dim = idx->meta.coords.strides[dim];
    const mag_tensor_t &v_t = v ? *v : *idx;
    if (dim_size <= MAG_SORT_SMALL_MAX) {
      unsigned blocks = static_cast<unsigned>((outer_count + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE);
      sort_small_rows_kernel<T, WithValues><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(
        outer_count, dim_size, descending, R, dim, stride_x_dim, stride_v_dim, stride_i_dim,
        *x, *idx, v_t, bx, bv, bi);
      if (cudaError_t ce = cudaGetLastError(); mag_unlikely(ce != cudaSuccess))
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: %s kernel launch failed: %s.", name, cudaGetErrorString(ce));
      return MAG_OK;
    }
    int64_t sort_len = 1;
    while (sort_len < dim_size) sort_len <<= 1;
    size_t row_bytes = static_cast<size_t>(sort_len)*sizeof(comp_t);
    int64_t rows_per_launch = static_cast<int64_t>(MAG_SORT_SCRATCH_BUDGET/row_bytes);
    rows_per_launch = std::max<int64_t>(1, std::min<int64_t>(rows_per_launch, outer_count));
    size_t scratch_bytes = row_bytes*static_cast<size_t>(rows_per_launch);
    void *d_scratch = nullptr;
    if (cudaError_t ce = stream_alloc(&d_scratch, scratch_bytes, stream); mag_unlikely(ce != cudaSuccess))
      return mag_set_error(err, MAG_ERR_OOM, "cuda: %s device allocation of %zu bytes failed: %s.", name, scratch_bytes, cudaGetErrorString(ce));
    for (int64_t row_base=0; row_base < outer_count; row_base += rows_per_launch) {
      int64_t rows = std::min<int64_t>(rows_per_launch, outer_count - row_base);
      sort_rows_kernel<T, WithValues><<<static_cast<unsigned>(rows), MAG_SORT_BLOCK, 0, stream>>>(
        row_base, dim_size, descending, R, dim, stride_x_dim, stride_v_dim, stride_i_dim,
        *x, *idx, v_t, bx, bv, bi, reinterpret_cast<char *>(d_scratch), row_bytes, sort_len);
      if (cudaError_t ce = cudaGetLastError(); mag_unlikely(ce != cudaSuccess)) {
        cuda_check(stream_free(d_scratch, stream), "sort scratch free");
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: %s kernel launch failed: %s.", name, cudaGetErrorString(ce));
      }
    }
    cuda_check(stream_free(d_scratch, stream), "sort scratch free");
    return MAG_OK;
  }

  template <bool WithValues>
  static mag_status_t dispatch_sort(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return launch_sort<float, WithValues>(err, cmd, stream);
      case MAG_DTYPE_FLOAT16: return launch_sort<half, WithValues>(err, cmd, stream);
      case MAG_DTYPE_BFLOAT16: return launch_sort<__nv_bfloat16, WithValues>(err, cmd, stream);
      case MAG_DTYPE_FLOAT8_E4M3FN: return launch_sort<__nv_fp8_e4m3, WithValues>(err, cmd, stream);
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: return launch_sort<uint8_t, WithValues>(err, cmd, stream);
      case MAG_DTYPE_INT8: return launch_sort<int8_t, WithValues>(err, cmd, stream);
      case MAG_DTYPE_UINT16: return launch_sort<uint16_t, WithValues>(err, cmd, stream);
      case MAG_DTYPE_INT16: return launch_sort<int16_t, WithValues>(err, cmd, stream);
      case MAG_DTYPE_UINT32: return launch_sort<uint32_t, WithValues>(err, cmd, stream);
      case MAG_DTYPE_INT32: return launch_sort<int32_t, WithValues>(err, cmd, stream);
      case MAG_DTYPE_UINT64: return launch_sort<uint64_t, WithValues>(err, cmd, stream);
      case MAG_DTYPE_INT64: return launch_sort<int64_t, WithValues>(err, cmd, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: %s: unsupported dtype: %s.", WithValues ? "sort" : "argsort", mag_type_trait(x->meta.dtype)->name);
    }
  }

  mag_status_t misc_op_sort(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    return dispatch_sort<true>(err, cmd, stream);
  }

  mag_status_t misc_op_argsort(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    return dispatch_sort<false>(err, cmd, stream);
  }

  __global__ static void bincount_count_kernel(int64_t n, const int64_t *__restrict__ bx, int64_t sx, unsigned long long *__restrict__ cnt, int64_t bins, index_fault *fault) {
    int64_t i = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*gridDim.x;
    for (; i < n; i += step) {
      int64_t bin = bx[i*sx];
      if (bin >= 0 && bin < bins) atomicAdd(cnt + bin, 1ull);
      else report_index_fault(fault, MAG_OP_BINCOUNT, bin, bins);
    }
  }

  template <typename T>
  __global__ static void bincount_weighted_kernel(int64_t n, const int64_t *__restrict__ bx, int64_t sx, const T *__restrict__ bw, int64_t sw, float *__restrict__ acc, int64_t bins, index_fault *fault) {
    int64_t i = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*gridDim.x;
    for (; i < n; i += step) {
      int64_t bin = bx[i*sx];
      if (bin >= 0 && bin < bins) atomicAdd(acc + bin, static_cast<float>(bw[i*sw]));
      else report_index_fault(fault, MAG_OP_BINCOUNT, bin, bins);
    }
  }

  template <typename T>
  __global__ static void bincount_convert_kernel(int64_t bins, T *__restrict__ br, const float *__restrict__ acc) {
    int64_t i = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*gridDim.x;
    for (; i < bins; i += step) br[i] = static_cast<T>(acc[i]);
  }

  template <typename T>
  static mag_status_t launch_bincount_weighted(mag_error_t *err, const mag_tensor_t *x, const mag_tensor_t *w, mag_tensor_t *r, cudaStream_t stream) {
    int64_t n = x->meta.numel;
    int64_t bins = r->meta.numel;
    const int64_t *bx = reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(x));
    const T *bw = reinterpret_cast<const T *>(mag_tensor_data_ptr(w));
    T *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    int64_t sx = x->meta.coords.strides[0];
    int64_t sw = w->meta.coords.strides[0];
    unsigned blocks_n = static_cast<unsigned>(std::min<int64_t>((n + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE, 65535));
    unsigned blocks_b = static_cast<unsigned>(std::min<int64_t>((bins + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE, 65535));
    if constexpr (std::is_same_v<T, float>) {
      bincount_weighted_kernel<float><<<blocks_n, MISC_BLOCK_SIZE, 0, stream>>>(n, bx, sx, bw, sw, br, bins, index_fault_of(r));
      if (cudaError_t ce = cudaGetLastError(); mag_unlikely(ce != cudaSuccess))
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: bincount kernel launch failed: %s.", cudaGetErrorString(ce));
      return MAG_OK;
    } else {
      size_t scratch_bytes = static_cast<size_t>(bins)*sizeof(float);
      void *d_scratch = nullptr;
      if (cudaError_t ce = stream_alloc(&d_scratch, scratch_bytes, stream); mag_unlikely(ce != cudaSuccess))
        return mag_set_error(err, MAG_ERR_OOM, "cuda: bincount device allocation of %zu bytes failed: %s.", scratch_bytes, cudaGetErrorString(ce));
      float *acc = reinterpret_cast<float *>(d_scratch);
      if (cudaError_t ce = cudaMemsetAsync(acc, 0, scratch_bytes, stream); mag_unlikely(ce != cudaSuccess)) {
        cuda_check(stream_free(d_scratch, stream), "bincount scratch free");
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: bincount scratch memset failed: %s.", cudaGetErrorString(ce));
      }
      bincount_weighted_kernel<T><<<blocks_n, MISC_BLOCK_SIZE, 0, stream>>>(n, bx, sx, bw, sw, acc, bins, index_fault_of(r));
      bincount_convert_kernel<T><<<blocks_b, MISC_BLOCK_SIZE, 0, stream>>>(bins, br, acc);
      cudaError_t ce = cudaGetLastError();
      cuda_check(stream_free(d_scratch, stream), "bincount scratch free");
      if (mag_unlikely(ce != cudaSuccess))
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: bincount kernel launch failed: %s.", cudaGetErrorString(ce));
      return MAG_OK;
    }
  }

  mag_status_t misc_op_bincount(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *w = cmd.num_in > 1 ? cmd.in[1] : nullptr;
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(x->meta.dtype == MAG_DTYPE_INT64);
    mag_assert2(x->meta.coords.rank == 1 && r->meta.coords.rank == 1);
    int64_t n = x->meta.numel;
    int64_t bins = r->meta.numel;
    if (n == 0 || bins == 0) return MAG_OK;
    if (!w) {
      mag_assert2(r->meta.dtype == MAG_DTYPE_INT64);
      const int64_t *bx = reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(x));
      auto *cnt = reinterpret_cast<unsigned long long *>(mag_tensor_data_ptr_mut(r));
      unsigned blocks = static_cast<unsigned>(std::min<int64_t>((n + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE, 65535));
      bincount_count_kernel<<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, bx, x->meta.coords.strides[0], cnt, bins, index_fault_of(r));
      if (cudaError_t ce = cudaGetLastError(); mag_unlikely(ce != cudaSuccess))
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: bincount kernel launch failed: %s.", cudaGetErrorString(ce));
      return MAG_OK;
    }
    mag_assert2(w->meta.dtype == r->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return launch_bincount_weighted<float>(err, x, w, r, stream);
      case MAG_DTYPE_FLOAT16: return launch_bincount_weighted<half>(err, x, w, r, stream);
      case MAG_DTYPE_BFLOAT16: return launch_bincount_weighted<__nv_bfloat16>(err, x, w, r, stream);
      case MAG_DTYPE_FLOAT8_E4M3FN: return launch_bincount_weighted<__nv_fp8_e4m3>(err, x, w, r, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: bincount: unsupported weights dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
  }

  constexpr int64_t NONZERO_TILE = 8*MISC_BLOCK_SIZE;
  constexpr unsigned NONZERO_WARPS = MISC_BLOCK_SIZE/32;

  template <typename T>
  __device__ static inline bool nonzero_pred(T v) {
    if constexpr (std::is_same_v<T, half>) return (__half_as_ushort(v) & 0x7fffu) != 0;
    else if constexpr (std::is_same_v<T, __nv_bfloat16>) return (__bfloat16_as_ushort(v) & 0x7fffu) != 0;
    else if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) return (v.__x & 0x7fu) != 0;
    else return v != static_cast<T>(0);
  }

  __device__ static inline int nonzero_unravel(int64_t i, const mag_coords_iter_t &cx, int64_t *__restrict__ coords) {
    int off = 0;
    for (int k = cx.rank-1; k >= 0; --k) {
      int64_t d = cx.shape[k];
      int64_t ax = i % d;
      i /= d;
      coords[k] = ax;
      off += static_cast<int>(ax)*cx.strides[k];
    }
    return off;
  }

  template <typename T, const bool Contig, const bool Atomic>
  __global__ static void nonzero_tile_count_kernel(int64_t total, const T *__restrict__ bx, mag_coords_iter_t cx, unsigned long long *__restrict__ out) {
    __shared__ unsigned warp_sums[NONZERO_WARPS];
    int64_t base = static_cast<int64_t>(blockIdx.x)*NONZERO_TILE;
    unsigned cnt = 0;
    for (int64_t j = threadIdx.x; j < NONZERO_TILE; j += blockDim.x) {
      int64_t i = base + j;
      if (i >= total) break;
      int off;
      if constexpr (Contig) off = static_cast<int>(i);
      else off = mag_coords_iter_to_offset(&cx, static_cast<int>(i));
      cnt += nonzero_pred<T>(bx[off]) ? 1u : 0u;
    }
    for (unsigned o = 16; o > 0; o >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned long long sum = 0;
      for (unsigned w = 0; w < NONZERO_WARPS; ++w) sum += warp_sums[w];
      if constexpr (Atomic) atomicAdd(out, sum);
      else out[blockIdx.x] = sum;
    }
  }

  __global__ static void nonzero_scan_tiles_kernel(int64_t ntiles, unsigned long long *__restrict__ counts) {
    __shared__ unsigned long long sh[1024];
    unsigned t = threadIdx.x;
    unsigned long long carry = 0;
    for (int64_t base = 0; base < ntiles; base += blockDim.x) {
      int64_t i = base + t;
      unsigned long long v = i < ntiles ? counts[i] : 0ull;
      sh[t] = v;
      __syncthreads();
      for (unsigned o = 1; o < blockDim.x; o <<= 1) {
        unsigned long long a = t >= o ? sh[t-o] : 0ull;
        __syncthreads();
        sh[t] += a;
        __syncthreads();
      }
      if (i < ntiles) counts[i] = carry + sh[t] - v;
      carry += sh[blockDim.x-1];
      __syncthreads();
    }
  }

  template <typename T>
  __global__ static void nonzero_scatter_kernel(int64_t total, const T *__restrict__ bx, mag_coords_iter_t cx, const unsigned long long *__restrict__ tile_offsets, int64_t *__restrict__ br) {
    __shared__ unsigned warp_sums[NONZERO_WARPS];
    int64_t base = static_cast<int64_t>(blockIdx.x)*NONZERO_TILE;
    unsigned long long row = tile_offsets[blockIdx.x];
    unsigned lane = threadIdx.x & 31;
    unsigned warp = threadIdx.x >> 5;
    int rank = cx.rank;
    for (int64_t j = threadIdx.x; j < NONZERO_TILE; j += blockDim.x) {
      int64_t i = base + j;
      int64_t coords[MAG_MAX_DIMS];
      bool flag = false;
      if (i < total) {
        int off = nonzero_unravel(i, cx, coords);
        flag = nonzero_pred<T>(bx[off]);
      }
      unsigned mask = __ballot_sync(0xffffffffu, flag);
      unsigned in_warp = __popc(mask & ((1u << lane) - 1u));
      if (lane == 0) warp_sums[warp] = __popc(mask);
      __syncthreads();
      unsigned prefix = 0;
      unsigned round_total = 0;
      for (unsigned w = 0; w < NONZERO_WARPS; ++w) {
        unsigned c = warp_sums[w];
        prefix += w < warp ? c : 0u;
        round_total += c;
      }
      __syncthreads();
      if (flag) {
        int64_t *dst = br + static_cast<int64_t>(row + prefix + in_warp)*rank;
        for (int k = 0; k < rank; ++k) dst[k] = coords[k];
      }
      row += round_total;
    }
  }

  template <typename T>
  static mag_status_t launch_nonzero(mag_error_t *err, const mag_tensor_t *x, mag_tensor_t *r, bool count_only, cudaStream_t stream) {
    int64_t total = x->meta.numel;
    const T *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    mag_coords_iter_t cx;
    mag_coords_iter_init(&cx, &x->meta.coords);
    unsigned ntiles = static_cast<unsigned>((total + NONZERO_TILE - 1)/NONZERO_TILE);
    bool contig = mag_tensor_is_contiguous(x);
    if (count_only) {
      auto *cnt = reinterpret_cast<unsigned long long *>(mag_tensor_data_ptr_mut(r));
      if (cudaError_t ce = cudaMemsetAsync(cnt, 0, sizeof(*cnt), stream); mag_unlikely(ce != cudaSuccess))
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: nonzero count memset failed: %s.", cudaGetErrorString(ce));
      if (total == 0) return MAG_OK;
      if (contig) nonzero_tile_count_kernel<T, true, true><<<ntiles, MISC_BLOCK_SIZE, 0, stream>>>(total, bx, cx, cnt);
      else nonzero_tile_count_kernel<T, false, true><<<ntiles, MISC_BLOCK_SIZE, 0, stream>>>(total, bx, cx, cnt);
      if (cudaError_t ce = cudaGetLastError(); mag_unlikely(ce != cudaSuccess))
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: nonzero kernel launch failed: %s.", cudaGetErrorString(ce));
      return MAG_OK;
    }
    if (total == 0 || r->meta.numel == 0) return MAG_OK;
    auto *br = reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(r));
    size_t scratch_bytes = static_cast<size_t>(ntiles)*sizeof(unsigned long long);
    void *d_scratch = nullptr;
    if (cudaError_t ce = stream_alloc(&d_scratch, scratch_bytes, stream); mag_unlikely(ce != cudaSuccess))
      return mag_set_error(err, MAG_ERR_OOM, "cuda: nonzero device allocation of %zu bytes failed: %s.", scratch_bytes, cudaGetErrorString(ce));
    auto *tiles = reinterpret_cast<unsigned long long *>(d_scratch);
    if (contig) nonzero_tile_count_kernel<T, true, false><<<ntiles, MISC_BLOCK_SIZE, 0, stream>>>(total, bx, cx, tiles);
    else nonzero_tile_count_kernel<T, false, false><<<ntiles, MISC_BLOCK_SIZE, 0, stream>>>(total, bx, cx, tiles);
    nonzero_scan_tiles_kernel<<<1, 1024, 0, stream>>>(ntiles, tiles);
    nonzero_scatter_kernel<T><<<ntiles, MISC_BLOCK_SIZE, 0, stream>>>(total, bx, cx, tiles, br);
    cudaError_t ce = cudaGetLastError();
    cuda_check(stream_free(d_scratch, stream), "nonzero scratch free");
    if (mag_unlikely(ce != cudaSuccess))
      return mag_set_error(err, MAG_ERR_KERNEL, "cuda: nonzero kernel launch failed: %s.", cudaGetErrorString(ce));
    return MAG_OK;
  }

  mag_status_t misc_op_nonzero(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *r = cmd.out[0];
    bool count_only = cmd.params->nonzero.count_only;
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64);
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return launch_nonzero<float>(err, x, r, count_only, stream);
      case MAG_DTYPE_FLOAT16: return launch_nonzero<half>(err, x, r, count_only, stream);
      case MAG_DTYPE_BFLOAT16: return launch_nonzero<__nv_bfloat16>(err, x, r, count_only, stream);
      case MAG_DTYPE_FLOAT8_E4M3FN: return launch_nonzero<__nv_fp8_e4m3>(err, x, r, count_only, stream);
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: return launch_nonzero<uint8_t>(err, x, r, count_only, stream);
      case MAG_DTYPE_INT8: return launch_nonzero<int8_t>(err, x, r, count_only, stream);
      case MAG_DTYPE_UINT16: return launch_nonzero<uint16_t>(err, x, r, count_only, stream);
      case MAG_DTYPE_INT16: return launch_nonzero<int16_t>(err, x, r, count_only, stream);
      case MAG_DTYPE_UINT32: return launch_nonzero<uint32_t>(err, x, r, count_only, stream);
      case MAG_DTYPE_INT32: return launch_nonzero<int32_t>(err, x, r, count_only, stream);
      case MAG_DTYPE_UINT64: return launch_nonzero<uint64_t>(err, x, r, count_only, stream);
      case MAG_DTYPE_INT64: return launch_nonzero<int64_t>(err, x, r, count_only, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: nonzero: unsupported dtype: %s.", mag_type_trait(x->meta.dtype)->name);
    }
  }

  struct mag_discrete_sample_pair_d {
    float score;
    int64_t idx;
  };

  __device__ __forceinline__ void insertion_sort_pairs_desc(mag_discrete_sample_pair_d *arr, int64_t n) {
    for (int64_t i = 1; i < n; ++i) {
      mag_discrete_sample_pair_d key = arr[i];
      int64_t j = i - 1;
      while (j >= 0 && (arr[j].score < key.score || (arr[j].score == key.score && arr[j].idx > key.idx))) {
        arr[j+1] = arr[j];
        --j;
      }
      arr[j+1] = key;
    }
  }

  template <typename T>
  __global__ static void multinomial_rows_kernel(
    int64_t B,
    int64_t K,
    int64_t num_samples,
    bool replacement,
    const T *bx,
    int64_t *br,
    uint64_t seed,
    uint64_t subseq0,
    mag_discrete_sample_pair_d *workspace
  ) {
    int64_t b = static_cast<int64_t>(blockIdx.x)*static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (b >= B) return;
    mag_philox4x32_stream_t stream;
    mag_philox4x32_stream_seed(&stream, seed, subseq0 + static_cast<uint64_t>(b));
    const T *w = bx + b*K;
    int64_t *o = br + b*num_samples;
    float sumw = 0.f;
    int64_t nnz = 0;
    for (int64_t i=0; i < K; ++i) {
      auto wi = static_cast<float>(w[i]);
      if (!isfinite(wi) || wi <= 0.f) wi = 0.f;
      sumw += wi;
      if (wi > 0.f) ++nnz;
    }
    mag_discrete_sample_pair_d *arr = workspace + b*K;
    if (!(sumw > 0.f) || nnz == 0) {
      for (int64_t s=0; s < num_samples; ++s) o[s] = -1;
      return;
    }
    if (replacement) {
      double acc = 0.0;
      int64_t last = 0;
      for (int64_t i=0; i < K; ++i) {
        auto wi = static_cast<float>(w[i]);
        if (isfinite(wi) && wi > 0.f) { acc += wi; last = i; }
        arr[i].score = acc;
      }
      for (int64_t s=0; s < num_samples; ++s) {
        double u = static_cast<double>(mag_philox4x32_next_float32(&stream))*acc;
        int64_t lo = 0, hi = K-1;
        while (lo < hi) {
          int64_t mid = lo + ((hi-lo)>>1);
          if (arr[mid].score > u) hi = mid;
          else lo = mid+1;
        }
        o[s] = arr[lo].score > u ? lo : last;
      }
      return;
    }
    int64_t kout = num_samples;
    if (kout > nnz) kout = nnz;
    if (kout <= 0) {
      for (int64_t s=0; s < num_samples; ++s) o[s] = -1;
      return;
    }
    int64_t m = 0;
    for (int64_t i=0; i < K; ++i) {
      auto wi = static_cast<float>(w[i]);
      if (!isfinite(wi) || wi <= 0.f) continue;
      float u = mag_philox4x32_next_float32(&stream);
      u = fmaxf(u, 1e-37f);
      float g = -logf(-logf(u));
      arr[m].score = logf(wi) + g;
      arr[m].idx = i;
      ++m;
    }
    insertion_sort_pairs_desc(arr, m);
    for (int64_t s=0; s < kout; ++s) o[s] = arr[s].idx;
    for (int64_t s=kout; s < num_samples; ++s) o[s] = -1;
  }

  mag_status_t misc_op_multinomial(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64);
    int64_t num_samples = cmd.params->multinomial.samples;
    int64_t K = x->meta.coords.shape[x->meta.coords.rank-1];
    if (K <= 0) return MAG_OK;
    int64_t B = x->meta.numel / K;
    if (B <= 0) return MAG_OK;
    size_t ws = static_cast<size_t>(B)*static_cast<size_t>(K)*sizeof(mag_discrete_sample_pair_d);
    void *d_ws = nullptr;
    if (cudaError_t ce = stream_alloc(&d_ws, ws, stream); mag_unlikely(ce != cudaSuccess)) return mag_set_error(err, MAG_ERR_OOM, "cuda: multinomial device allocation of %zu bytes failed: %s.", ws, cudaGetErrorString(ce));
    uint64_t seed = global_seed.load(std::memory_order_relaxed);
    uint64_t subseq = global_subseq.fetch_add(static_cast<uint64_t>(B), std::memory_order_relaxed);
    int64_t *br = reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(r));
    int64_t blocks = (B + MISC_BLOCK_SIZE - 1) / MISC_BLOCK_SIZE;
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32:
        multinomial_rows_kernel<float><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(B, K, num_samples, cmd.params->multinomial.replacement, reinterpret_cast<const float *>(mag_tensor_data_ptr(x)), br, seed, subseq, reinterpret_cast<mag_discrete_sample_pair_d *>(d_ws));
        break;
      case MAG_DTYPE_FLOAT16:
        multinomial_rows_kernel<half><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(B, K, num_samples, cmd.params->multinomial.replacement, reinterpret_cast<const half *>(mag_tensor_data_ptr(x)), br, seed, subseq, reinterpret_cast<mag_discrete_sample_pair_d *>(d_ws));
        break;
      case MAG_DTYPE_BFLOAT16:
        multinomial_rows_kernel<__nv_bfloat16><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(B, K, num_samples, cmd.params->multinomial.replacement, reinterpret_cast<const __nv_bfloat16 *>(mag_tensor_data_ptr(x)), br, seed, subseq, reinterpret_cast<mag_discrete_sample_pair_d *>(d_ws));
        break;
      case MAG_DTYPE_FLOAT8_E4M3FN:
        multinomial_rows_kernel<__nv_fp8_e4m3><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(B, K, num_samples, cmd.params->multinomial.replacement, reinterpret_cast<const __nv_fp8_e4m3 *>(mag_tensor_data_ptr(x)), br, seed, subseq, reinterpret_cast<mag_discrete_sample_pair_d *>(d_ws));
        break;
      default:
        cuda_check(stream_free(d_ws, stream), "multinomial scratch free");
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: multinomial: unsupported dtype: %s.", mag_type_trait(x->meta.dtype)->name);
    }
    cuda_check(stream_free(d_ws, stream), "multinomial scratch free");
    return MAG_OK;
  }

  [[nodiscard]] __device__ __forceinline__ static int pad_reflect_index(int i, int size) {
    if (size <= 1) return 0;
    int period = (size - 1)<<1;
    i %= period;
    if (i < 0) i += period;
    if (i >= size) i = period - i;
    return i;
  }

  [[nodiscard]] __device__ __forceinline__ static int pad_replicate_index(int i, int size) {
    if (size <= 0) return 0;
    if (i < 0) return 0;
    if (i >= size) return size - 1;
    return i;
  }

  [[nodiscard]] __device__ __forceinline__ static int pad_circular_index(int i, int size) {
    if (size <= 0) return 0;
    i %= size;
    if (i < 0) i += size;
    return i;
  }

  template <typename T, int MODE, bool C>
  __global__ static void pad_kernel(
    int total,
    int R,
    mag_op_params_t plan,
    [[maybe_unused]] mag_coords_iter_t cr,
    mag_coords_iter_t cx,
    T *br,
    const T *bx
  ) {
    int ti = blockIdx.x*blockDim.x + threadIdx.x;
    int step = blockDim.x*gridDim.x;
    const int *in_shape = cx.shape;
    const int *in_stride = cx.strides;
    const int *out_shape = cr.shape;
    T fill = unpack_scalar<T>(plan.pad.value);
    for (; ti < total; ti += step) {
      int ri = C ? ti : mag_coords_iter_to_offset(&cr, ti);
      int tmp = ti;
      int oc[MAG_MAX_DIMS];
      for (int dim = R-1; dim >= 0; --dim) {
        oc[dim] = tmp % out_shape[dim];
        tmp /= out_shape[dim];
      }
      int si[MAG_MAX_DIMS];
      if constexpr (MODE == MAG_PAD_MODE_CONSTANT) {
        bool outside = false;
        for (int dim = 0; dim < R; ++dim) {
          int ic = oc[dim] - plan.pad.pre_pad[dim];
          if (ic < 0 || ic >= in_shape[dim]) {
            outside = true;
            break;
          }
          si[dim] = ic;
        }
        if (outside) {
          br[ri] = fill;
          continue;
        }
      } else {
        for (int dim=0; dim < R; ++dim) {
          int ic = oc[dim] - plan.pad.pre_pad[dim];
          if constexpr (MODE == MAG_PAD_MODE_REFLECT)
            si[dim] = pad_reflect_index(ic, in_shape[dim]);
          else if constexpr (MODE == MAG_PAD_MODE_REPLICATE)
            si[dim] = pad_replicate_index(ic, in_shape[dim]);
          else if constexpr (MODE == MAG_PAD_MODE_CIRCULAR)
            si[dim] = pad_circular_index(ic, in_shape[dim]);
        }
      }
      int xi = 0;
      for (int dim=0; dim < R; ++dim)
        xi += si[dim]*in_stride[dim];
      br[ri] = bx[xi];
    }
  }

  template <typename T, bool C>
  static mag_status_t launch_pad_mode(
    mag_error_t *err,
    int blocks,
    int n,
    int R,
    const mag_op_params_t &plan,
    mag_coords_iter_t cr,
    mag_coords_iter_t cx,
    T *br,
    const T *bx,
    cudaStream_t stream
  ) {
    switch (plan.pad.mode) {
      case MAG_PAD_MODE_CONSTANT: pad_kernel<T, MAG_PAD_MODE_CONSTANT, C><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, R, plan, cr, cx, br, bx); break;
      case MAG_PAD_MODE_REFLECT: pad_kernel<T, MAG_PAD_MODE_REFLECT, C> <<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, R, plan, cr, cx, br, bx); break;
      case MAG_PAD_MODE_REPLICATE: pad_kernel<T, MAG_PAD_MODE_REPLICATE, C> <<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, R, plan, cr, cx, br, bx); break;
      case MAG_PAD_MODE_CIRCULAR: pad_kernel<T, MAG_PAD_MODE_CIRCULAR, C> <<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(n, R, plan, cr, cx, br, bx); break;
      default: return mag_set_error(err, MAG_ERR_PARAM, "cuda: pad: unsupported mode: %d.", plan.pad.mode);
    }
    return MAG_OK;
  }

  template <typename T>
  static mag_status_t launch_pad(mag_error_t *err, mag_tensor_t *r, const mag_tensor_t *x, const mag_op_params_t &plan, cudaStream_t stream) {
    int n = static_cast<int>(mag_tensor_numel(r));
    int blocks = (n + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE;
    mag_coords_iter_t cr, cx;
    mag_coords_iter_init(&cr, &r->meta.coords);
    mag_coords_iter_init(&cx, &x->meta.coords);
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    if (mag_tensor_is_contiguous(r)) {
      return launch_pad_mode<T, true>(err, blocks, n, plan.pad.rank, plan, cr, cx, br, bx, stream);
    } else {
      return launch_pad_mode<T, false>(err, blocks, n, plan.pad.rank, plan, cr, cx, br, bx, stream);
    }
  }

  mag_status_t misc_op_pad(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const auto &plan = *cmd.params;
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return launch_pad<float>(err, r, x, plan, stream);
      case MAG_DTYPE_FLOAT16: return launch_pad<half>(err, r, x, plan, stream);
      case MAG_DTYPE_BFLOAT16: return launch_pad<__nv_bfloat16>(err, r, x, plan, stream);
      case MAG_DTYPE_FLOAT8_E4M3FN: return launch_pad<__nv_fp8_e4m3>(err, r, x, plan, stream);
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: return launch_pad<uint8_t>(err, r, x, plan, stream);
      case MAG_DTYPE_INT8: return launch_pad<int8_t>(err, r, x, plan, stream);
      case MAG_DTYPE_UINT16: return launch_pad<uint16_t>(err, r, x, plan, stream);
      case MAG_DTYPE_INT16: return launch_pad<int16_t>(err, r, x, plan, stream);
      case MAG_DTYPE_UINT32: return launch_pad<uint32_t>(err, r, x, plan, stream);
      case MAG_DTYPE_INT32: return launch_pad<int32_t>(err, r, x, plan, stream);
      case MAG_DTYPE_UINT64: return launch_pad<uint64_t>(err, r, x, plan, stream);
      case MAG_DTYPE_INT64: return launch_pad<int64_t>(err, r, x, plan, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: pad: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
  }

  template <typename T, typename ACC, bool is_prod>
  __global__ static void cu_scan_rows_kernel(
    int outer_count,
    int dim_size,
    int R,
    int dim,
    int stride_x_dim,
    int stride_r_dim,
    mag_tensor_t x_t, // TODO
    mag_tensor_t r_t,
    const T *bx,
    T *br
  ) {
    int row = blockIdx.x;
    if (row >= outer_count || threadIdx.x != 0) return;
    const int64_t *shape_x = x_t.meta.coords.shape;
    const int64_t *str_x = x_t.meta.coords.strides;
    const int64_t *str_r = r_t.meta.coords.strides;
    int outer_rank = R - 1;
    int shape_outer[MAG_MAX_DIMS];
    int mult_outer[MAG_MAX_DIMS];
    int outer_to_full[MAG_MAX_DIMS];
    {
      int t=0;
      for (int d=0; d < R; ++d) {
        if (d == dim) continue;
        shape_outer[t] = shape_x[d];
        outer_to_full[t] = d;
        ++t;
      }
      for (int t2=0; t2 < outer_rank; ++t2) {
        int m=1;
        for (int k2=t2+1; k2 < outer_rank; ++k2) m *= shape_outer[k2];
        mult_outer[t2] = m;
      }
    }
    int rtmp = row;
    int base_idx[MAG_MAX_DIMS] = {0};
    for (int t=0; t < outer_rank; ++t) {
      int q = mult_outer[t] == 0 ? 0 : rtmp / mult_outer[t];
      if (mult_outer[t] != 0) rtmp = rtmp % mult_outer[t];
      base_idx[outer_to_full[t]] = q;
    }
    base_idx[dim] = 0;
    int off_x0=0;
    int off_r0=0;
    for (int d=0; d < R; ++d) {
      off_x0 += base_idx[d]*str_x[d];
      off_r0 += base_idx[d]*str_r[d];
    }
    auto acc = is_prod ? static_cast<ACC>(1) : static_cast<ACC>(0);
    for (int p=0; p < dim_size; ++p) {
      int off_x = off_x0 + p*stride_x_dim;
      int off_r = off_r0 + p*stride_r_dim;
      T xv = bx[off_x];
      if constexpr (std::is_floating_point_v<ACC>) {
        auto fv = static_cast<float>(xv);
        if constexpr (is_prod) acc = acc*static_cast<ACC>(fv);
        else acc = acc + static_cast<ACC>(fv);
      } else {
        if constexpr (is_prod) acc = acc*static_cast<ACC>(xv);
        else acc = acc + static_cast<ACC>(xv);
      }
      br[off_r] = static_cast<T>(acc);
    }
  }

  template <typename T, bool is_max>
  __global__ static void cu_ext_rows_kernel(
    int64_t outer_count,
    int64_t dim_size,
    int64_t R,
    int64_t dim,
    int64_t stride_x_dim,
    int64_t stride_v_dim,
    int64_t stride_i_dim,
    mag_tensor_t x_t, // TODO
    mag_tensor_t v_t,
    mag_tensor_t i_t,
    const T *bx,
    T *bv,
    int64_t *bi
  ) {
    int row = blockIdx.x;
    if (row >= outer_count || threadIdx.x != 0) return;
    const int64_t *shape_x = x_t.meta.coords.shape;
    const int64_t *str_x = x_t.meta.coords.strides;
    const int64_t *str_v = v_t.meta.coords.strides;
    const int64_t *str_i = i_t.meta.coords.strides;
    int outer_rank = R - 1;
    int shape_outer[MAG_MAX_DIMS];
    int mult_outer[MAG_MAX_DIMS];
    int outer_to_full[MAG_MAX_DIMS];
    {
      int t=0;
      for (int d=0; d < R; ++d) {
        if (d == dim) continue;
        shape_outer[t] = shape_x[d];
        outer_to_full[t] = d;
        ++t;
      }
      for (int t2=0; t2 < outer_rank; ++t2) {
        int m=1;
        for (int k2=t2+1; k2 < outer_rank; ++k2) m *= shape_outer[k2];
        mult_outer[t2] = m;
      }
    }
    int rtmp = row;
    int base_idx[MAG_MAX_DIMS] = {0};
    for (int t=0; t < outer_rank; ++t) {
      int q = mult_outer[t] == 0 ? 0 : rtmp / mult_outer[t];
      if (mult_outer[t] != 0) rtmp = rtmp % mult_outer[t];
      base_idx[outer_to_full[t]] = q;
    }
    base_idx[dim] = 0;
    int off_x0=0;
    int off_v0=0;
    int off_i0=0;
    for (int d=0; d < R; ++d) {
      off_x0 += base_idx[d]*str_x[d];
      off_v0 += base_idx[d]*str_v[d];
      off_i0 += base_idx[d]*str_i[d];
    }
    T best{};
    int best_idx = 0;
    for (int p=0; p < dim_size; ++p) {
      int off_x = off_x0 + p*stride_x_dim;
      int off_v = off_v0 + p*stride_v_dim;
      int off_i = off_i0 + p*stride_i_dim;
      T xv = bx[off_x];
      if (p == 0) {
        best = xv;
        best_idx = 0;
      } else {
        bool better;
        if constexpr (std::is_integral_v<T>) {
          better = is_max ? xv >= best : xv <= best;
        } else {
          auto xvc = static_cast<float>(xv);
          auto bestc = static_cast<float>(best);
          bool xnan = isnan(xvc), bnan = isnan(bestc);
          better = xnan || (!bnan && (is_max ? xvc >= bestc : xvc <= bestc));
        }
        if (better) { best = xv; best_idx = p; }
      }
      bv[off_v] = best;
      bi[off_i] = best_idx;
    }
  }

  template <typename T, typename ACC, bool is_prod>
  static void launch_cu_scan(const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *r = cmd.out[0];
    int dim = cmd.params->cumu.dim;
    if (dim < 0) dim += static_cast<int>(x->meta.coords.rank);
    int R = static_cast<int>(x->meta.coords.rank);
    int dim_size = static_cast<int>(x->meta.coords.shape[dim]);
    if (dim_size <= 0) return;
    int outer_count = mag_tensor_numel(x) / dim_size; // TODO: i64 nume lfix
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    cu_scan_rows_kernel<T, ACC, is_prod><<<static_cast<unsigned>(outer_count), 1, 0, stream>>>(outer_count, dim_size, R, dim, x->meta.coords.strides[dim], r->meta.coords.strides[dim], *x, *r, bx, br);
  }

  template <typename T, bool is_max>
  static void launch_cu_ext(const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *v = cmd.out[0];
    mag_tensor_t *idx = cmd.out[1];
    int dim = cmd.params->cumu.dim;
    if (dim < 0) dim += static_cast<int>(x->meta.coords.rank);
    int R = static_cast<int>(x->meta.coords.rank);
    int dim_size = static_cast<int>(x->meta.coords.shape[dim]);
    if (dim_size <= 0) return;
    int outer_count = mag_tensor_numel(x) / dim_size; // TODO: i64 numel fix
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    auto *bv = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(v));
    auto *bi = reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(idx));
    cu_ext_rows_kernel<T, is_max><<<static_cast<unsigned>(outer_count), 1, 0, stream>>>(
      outer_count, dim_size, R, dim, x->meta.coords.strides[dim], v->meta.coords.strides[dim], idx->meta.coords.strides[dim],
      *x, *v, *idx, bx, bv, bi
    );
  }

  static mag_status_t impl_cu_scan(mag_error_t *err, const mag_command_t &cmd, bool is_prod, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32:
        if (is_prod) launch_cu_scan<float, double, true>(cmd, stream);
        else launch_cu_scan<float, double, false>(cmd, stream);
        break;
      case MAG_DTYPE_FLOAT16:
        if (is_prod) launch_cu_scan<half, float, true>(cmd, stream);
        else launch_cu_scan<half, float, false>(cmd, stream);
        break;
      case MAG_DTYPE_BFLOAT16:
        if (is_prod) launch_cu_scan<__nv_bfloat16, float, true>(cmd, stream);
        else launch_cu_scan<__nv_bfloat16, float, false>(cmd, stream);
        break;
      case MAG_DTYPE_FLOAT8_E4M3FN:
        if (is_prod) launch_cu_scan<__nv_fp8_e4m3, float, true>(cmd, stream);
        else launch_cu_scan<__nv_fp8_e4m3, float, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT8:
        if (is_prod) launch_cu_scan<uint8_t, uint64_t, true>(cmd, stream);
        else launch_cu_scan<uint8_t, uint64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT8:
        if (is_prod) launch_cu_scan<int8_t, int64_t, true>(cmd, stream);
        else launch_cu_scan<int8_t, int64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT16:
        if (is_prod) launch_cu_scan<uint16_t, uint64_t, true>(cmd, stream);
        else launch_cu_scan<uint16_t, uint64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT16:
        if (is_prod) launch_cu_scan<int16_t, int64_t, true>(cmd, stream);
        else launch_cu_scan<int16_t, int64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT32:
        if (is_prod) launch_cu_scan<uint32_t, uint64_t, true>(cmd, stream);
        else launch_cu_scan<uint32_t, uint64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT32:
        if (is_prod) launch_cu_scan<int32_t, int64_t, true>(cmd, stream);
        else launch_cu_scan<int32_t, int64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT64:
        if (is_prod) launch_cu_scan<uint64_t, uint64_t, true>(cmd, stream);
        else launch_cu_scan<uint64_t, uint64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT64:
        if (is_prod) launch_cu_scan<int64_t, int64_t, true>(cmd, stream);
        else launch_cu_scan<int64_t, int64_t, false>(cmd, stream);
        break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: cu*: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  static mag_status_t impl_cu_ext(mag_error_t *err, const mag_command_t &cmd, bool is_max, cudaStream_t stream) {
    mag_tensor_t *v = cmd.out[0];
    switch (v->meta.dtype) {
      case MAG_DTYPE_FLOAT32:
        if (is_max) launch_cu_ext<float, true>(cmd, stream);
        else launch_cu_ext<float, false>(cmd, stream);
        break;
      case MAG_DTYPE_FLOAT16:
        if (is_max) launch_cu_ext<half, true>(cmd, stream);
        else launch_cu_ext<half, false>(cmd, stream);
        break;
      case MAG_DTYPE_BFLOAT16:
        if (is_max) launch_cu_ext<__nv_bfloat16, true>(cmd, stream);
        else launch_cu_ext<__nv_bfloat16, false>(cmd, stream);
        break;
      case MAG_DTYPE_FLOAT8_E4M3FN:
        if (is_max) launch_cu_ext<__nv_fp8_e4m3, true>(cmd, stream);
        else launch_cu_ext<__nv_fp8_e4m3, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT8:
        if (is_max) launch_cu_ext<uint8_t, true>(cmd, stream);
        else launch_cu_ext<uint8_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT8:
        if (is_max) launch_cu_ext<int8_t, true>(cmd, stream);
        else launch_cu_ext<int8_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT16:
        if (is_max) launch_cu_ext<uint16_t, true>(cmd, stream);
        else launch_cu_ext<uint16_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT16:
        if (is_max) launch_cu_ext<int16_t, true>(cmd, stream);
        else launch_cu_ext<int16_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT32:
        if (is_max) launch_cu_ext<uint32_t, true>(cmd, stream);
        else launch_cu_ext<uint32_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT32:
        if (is_max) launch_cu_ext<int32_t, true>(cmd, stream);
        else launch_cu_ext<int32_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_UINT64:
        if (is_max) launch_cu_ext<uint64_t, true>(cmd, stream);
        else launch_cu_ext<uint64_t, false>(cmd, stream);
        break;
      case MAG_DTYPE_INT64:
        if (is_max) launch_cu_ext<int64_t, true>(cmd, stream);
        else launch_cu_ext<int64_t, false>(cmd, stream);
        break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: cu*: unsupported dtype: %s.", mag_type_trait(v->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t misc_op_cusum(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_cu_scan(err, cmd, false, stream); }
  mag_status_t misc_op_cuprod(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_cu_scan(err, cmd, true, stream); }
  mag_status_t misc_op_cumax(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_cu_ext(err, cmd, true, stream); }
  mag_status_t misc_op_cumin(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_cu_ext(err, cmd, false, stream); }

  [[nodiscard]] __device__ static int repeat_in_elem_offset_dev(
    int64_t flat_out,
    const mag_op_params_t *plan,
    const mag_coords_iter_t *cx
  ) {
    int64_t tmp = flat_out;
    int64_t off = 0;
    for (int64_t d = plan->repeat.rank - 1; d >= 0; --d) {
      int64_t oc = tmp % plan->repeat.out_shape[d];
      tmp /= plan->repeat.out_shape[d];
      int64_t ic = oc % plan->repeat.in_shape[d];
      int64_t id = d - (plan->repeat.rank - plan->repeat.in_rank);
      if (id >= 0)
        off += ic*cx->strides[id];
    }
    return off;
  }

  template <typename T>
  __global__ static void repeat_kernel(
    int64_t on,
    T *__restrict__ br,
    const T *__restrict__ bx,
    mag_op_params_t plan,
    mag_coords_iter_t cr,
    mag_coords_iter_t cx
  ) {
    int64_t flat = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(blockIdx.x) + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(gridDim.x);
    for (; flat < on; flat += step) {
      int64_t ri = mag_coords_iter_to_offset(&cr, flat);
      int64_t xi = repeat_in_elem_offset_dev(flat, &plan, &cx);
      br[ri] = bx[xi];
    }
  }

  static mag_status_t launch_repeat(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const auto *plan = cmd.params;
    mag_coords_iter_t cr, cx;
    mag_coords_iter_init(&cr, &r->meta.coords);
    mag_coords_iter_init(&cx, &x->meta.coords);
    int64_t on = r->meta.numel;
    unsigned block = 256;
    unsigned grid = static_cast<unsigned>((on + block - 1)/block);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: repeat_kernel<float><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<float *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const float *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_FLOAT16: repeat_kernel<half><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<half *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const half *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_BFLOAT16: repeat_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<__nv_bfloat16 *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const __nv_bfloat16 *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: repeat_kernel<__nv_fp8_e4m3><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<__nv_fp8_e4m3 *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const __nv_fp8_e4m3 *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: repeat_kernel<uint8_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<uint8_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const uint8_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_INT8: repeat_kernel<int8_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<int8_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const int8_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_UINT16: repeat_kernel<uint16_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<uint16_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const uint16_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_INT16: repeat_kernel<int16_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<int16_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const int16_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_UINT32: repeat_kernel<uint32_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<uint32_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const uint32_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_INT32: repeat_kernel<int32_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<int32_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const int32_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_UINT64: repeat_kernel<uint64_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<uint64_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const uint64_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      case MAG_DTYPE_INT64: repeat_kernel<int64_t><<<grid, block, 0, stream>>>(
        on,
        reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(r)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(x)),
        *plan, cr, cx
      ); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: repeat: unsupported dtype: %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t misc_op_repeat(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return launch_repeat(err, cmd, stream); }

  template <typename W>
  __global__ static void repeat_interleave_uniform_kernel(int64_t total, int64_t inner, int64_t out_axis, int64_t in_axis, int64_t rep, W *__restrict__ r, const W *__restrict__ x) {
    int64_t step = static_cast<int64_t>(gridDim.x)*blockDim.x;
    for (int64_t e=static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x; e < total; e += step) {
      int64_t i = e % inner;
      int64_t t = e / inner;
      int64_t a = t % out_axis;
      int64_t o = t / out_axis;
      r[e] = x[(o*in_axis + a/rep)*inner + i];
    }
  }

  template <typename W>
  static void launch_repeat_interleave_uniform(int64_t outer, int64_t in_axis, int64_t inner_bytes, int64_t rep, void *r, const void *x, cudaStream_t stream) {
    int64_t inner = inner_bytes/static_cast<int64_t>(sizeof(W));
    int64_t total = outer*in_axis*rep*inner;
    if (!total) return;
    unsigned blocks = static_cast<unsigned>(std::min<int64_t>((total + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE, int64_t{65535}*16));
    repeat_interleave_uniform_kernel<W><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(total, inner, in_axis*rep, in_axis, rep, static_cast<W *>(r), static_cast<const W *>(x));
  }

  mag_status_t misc_op_repeat_interleave(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    (void)err;
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const auto *plan = cmd.params;
    mag_assert2(mag_tensor_is_contiguous(r) && mag_tensor_is_contiguous(x));
    size_t elsz = static_cast<size_t>(mag_tensor_numbytes(r) / mag_tensor_numel(r));
    if (plan->repeat_interleave.count_len == 1) {
      int64_t rep = plan->repeat_interleave.counts[0];
      int64_t outer = 1, axis, inner = 1;
      if (plan->repeat_interleave.flatten) {
        axis = x->meta.numel;
      } else {
        int64_t dim = plan->repeat_interleave.dim;
        for (int64_t d=0; d < dim; ++d) outer *= x->meta.coords.shape[d];
        axis = x->meta.coords.shape[dim];
        for (int64_t d=dim+1; d < x->meta.coords.rank; ++d) inner *= x->meta.coords.shape[d];
      }
      int64_t inner_bytes = inner*static_cast<int64_t>(elsz);
      uintptr_t bpr = mag_tensor_data_ptr_mut(r);
      uintptr_t bpx = mag_tensor_data_ptr(x);
      uintptr_t align = bpr|bpx|static_cast<uintptr_t>(inner_bytes);
      auto *pr = reinterpret_cast<void *>(bpr);
      const auto *px = reinterpret_cast<const void *>(bpx);
      if (!(align & 15)) launch_repeat_interleave_uniform<uint4>(outer, axis, inner_bytes, rep, pr, px, stream);
      else if (!(align & 7)) launch_repeat_interleave_uniform<uint64_t>(outer, axis, inner_bytes, rep, pr, px, stream);
      else if (!(align & 3)) launch_repeat_interleave_uniform<uint32_t>(outer, axis, inner_bytes, rep, pr, px, stream);
      else if (!(align & 1)) launch_repeat_interleave_uniform<uint16_t>(outer, axis, inner_bytes, rep, pr, px, stream);
      else launch_repeat_interleave_uniform<uint8_t>(outer, axis, inner_bytes, rep, pr, px, stream);
      mag_cu_rt_check(err, cudaGetLastError(), "repeat_interleave");
      return MAG_OK;
    }
    if (plan->repeat_interleave.flatten) {
      int64_t n = x->meta.numel;
      int64_t out_i = 0;
      for (int64_t i=0; i < n; ++i) {
        int64_t rep = plan->repeat_interleave.count_len == 1 ? plan->repeat_interleave.counts[0] : plan->repeat_interleave.counts[i];
        for (int64_t k=0; k < rep; ++k) {
          const uint8_t *src = reinterpret_cast<const uint8_t *>(mag_tensor_data_ptr(x)) + i*static_cast<int64_t>(elsz);
          uint8_t *dst = reinterpret_cast<uint8_t *>(mag_tensor_data_ptr_mut(r)) + out_i*static_cast<int64_t>(elsz);
          cudaMemcpyAsync(dst, src, elsz, cudaMemcpyDeviceToDevice, stream);
          ++out_i;
        }
      }
      return MAG_OK;
    }
    int64_t dim = plan->repeat_interleave.dim;
    int64_t R = x->meta.coords.rank;
    int64_t inner_block = 1;
    for (int64_t d = dim+1; d < R; ++d) inner_block *= x->meta.coords.shape[d];
    int64_t outer_count = 1;
    for (int64_t d=0; d < dim; ++d) outer_count *= x->meta.coords.shape[d];
    int64_t axis_len = x->meta.coords.shape[dim];
    int64_t mult[MAG_MAX_DIMS];
    for (int64_t d = 0; d < dim; ++d) {
      int64_t m = 1;
      for (int64_t k = d + 1; k < dim; ++k) m *= x->meta.coords.shape[k];
      mult[d] = m;
    }
    for (int64_t p=0; p < outer_count; ++p) {
      int64_t idx_prefix[MAG_MAX_DIMS];
      int64_t rtmp = p;
      for (int64_t d = 0; d < dim; ++d) {
        int64_t q = !mult[d] ? 0 : rtmp/mult[d];
        if (mult[d] != 0) rtmp = rtmp%mult[d];
        idx_prefix[d] = q;
      }
      int64_t moff = 0;
      for (int64_t d=0; d < dim; ++d) moff += idx_prefix[d]*r->meta.coords.strides[d];
      int64_t smoff = 0;
      for (int64_t d=0; d < dim; ++d) smoff += idx_prefix[d]*x->meta.coords.strides[d];
      int64_t cur = 0;
      for (int64_t a=0; a < axis_len; ++a) {
        int64_t rep = plan->repeat_interleave.count_len == 1 ? plan->repeat_interleave.counts[0] : plan->repeat_interleave.counts[a];
        int64_t oel = moff + cur*r->meta.coords.strides[dim];
        int64_t sel = smoff + a*x->meta.coords.strides[dim];
        const uint8_t *src_ptr = reinterpret_cast<const uint8_t *>(mag_tensor_data_ptr(x)) + sel*static_cast<int64_t>(elsz);
        uint8_t *dst_ptr = reinterpret_cast<uint8_t *>(mag_tensor_data_ptr_mut(r)) + oel*static_cast<int64_t>(elsz);
        for (int64_t k=0; k < rep; ++k) {
          cudaMemcpyAsync(
            dst_ptr + k*inner_block*static_cast<int64_t>(elsz),
            src_ptr,
            static_cast<size_t>(inner_block)*elsz,
            cudaMemcpyDeviceToDevice,
            stream
          );
        }
        cur += rep;
      }
    }
    return MAG_OK;
  }

  template <typename T, bool is_int>
  __global__ static void index_add_kernel(
    int64_t total,
    int64_t R,
    int64_t axis,
    int64_t self_ax,
    T *__restrict__ bs,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    mag_tensor_t self,
    mag_tensor_t source,
    mag_tensor_t index,
    double alpha,
    index_fault *fault
  ) {
    for (int64_t flat=0; flat < total; ++flat) {
      int64_t tmp = flat;
      int64_t sc[MAG_MAX_DIMS];
      for (int64_t d = R-1; d >= 0; --d) {
        sc[d] = tmp % source.meta.coords.shape[d];
        tmp /= source.meta.coords.shape[d];
      }
      int64_t j = sc[axis];
      int64_t idx_off = j*index.meta.coords.strides[0];
      int64_t g = bi[idx_off];
      if (!wrap_index(fault, MAG_OP_INDEX_ADD, g, self_ax)) continue;
      int64_t src_off = 0;
      for (int64_t d=0; d < R; ++d) src_off += sc[d]*source.meta.coords.strides[d];
      sc[axis] = g;
      int64_t dst_off = 0;
      for (int64_t d=0; d < R; ++d) dst_off += sc[d]*self.meta.coords.strides[d];
      if (is_int) {
        auto cur = static_cast<int64_t>(bs[dst_off]);
        auto add = static_cast<int64_t>(bx[src_off])*static_cast<int64_t>(alpha);
        bs[dst_off] = static_cast<T>(cur + add);
      } else {
        auto cur = static_cast<float>(bs[dst_off]);
        auto add = static_cast<float>(bx[src_off])*static_cast<float>(alpha);
        bs[dst_off] = static_cast<T>(cur + add);
      }
    }
  }

  static mag_status_t launch_index_add(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *self = cmd.out[0];
    const mag_tensor_t *source = cmd.in[1];
    const mag_tensor_t *index = cmd.in[2];
    int64_t axis = cmd.params->index_add.dim;
    double alpha = cmd.params->index_add.alpha;
    if (axis < 0) axis += self->meta.coords.rank;
    int64_t R = self->meta.coords.rank;
    int64_t total = source->meta.numel;
    int64_t self_ax = self->meta.coords.shape[axis];
    index_fault *fault = index_fault_of(self);
    switch (self->meta.dtype) {
      case MAG_DTYPE_FLOAT32: index_add_kernel<float, false><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<float *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const float *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_FLOAT16: index_add_kernel<half, false><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<half *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const half *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_BFLOAT16: index_add_kernel<__nv_bfloat16, false><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<__nv_bfloat16 *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const __nv_bfloat16 *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: index_add_kernel<__nv_fp8_e4m3, false><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<__nv_fp8_e4m3 *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const __nv_fp8_e4m3 *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_UINT8: index_add_kernel<uint8_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<uint8_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const uint8_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_INT8: index_add_kernel<int8_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<int8_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const int8_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_UINT16: index_add_kernel<uint16_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<uint16_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const uint16_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_INT16: index_add_kernel<int16_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<int16_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const int16_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_UINT32: index_add_kernel<uint32_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<uint32_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const uint32_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_INT32: index_add_kernel<int32_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<int32_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const int32_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_UINT64: index_add_kernel<uint64_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<uint64_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const uint64_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      case MAG_DTYPE_INT64: index_add_kernel<int64_t, true><<<1, 1, 0, stream>>>(
        total, R, axis, self_ax,
        reinterpret_cast<int64_t *>(mag_tensor_data_ptr_mut(self)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(source)),
        reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
        *self, *source, *index, alpha, fault
      ); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: index_add_: unsupported dtype: %s.", mag_type_trait(self->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t misc_op_index_add(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return launch_index_add(err, cmd, stream); }

  template <typename T>
  __global__ static void scatter_kernel(
    int64_t total,
    int64_t rank,
    int64_t axis,
    int64_t self_ax,
    T *__restrict__ bs,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    mag_tensor_t self,
    mag_tensor_t src,
    mag_tensor_t index,
    index_fault *fault
  ) {
    int64_t flat = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(blockIdx.x) + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(gridDim.x);
    for (; flat < total; flat += step) {
      int64_t ic[MAG_MAX_DIMS];
      int64_t tmp = flat;
      for (int64_t d = rank-1; d >= 0; --d) { ic[d] = tmp % index.meta.coords.shape[d]; tmp /= index.meta.coords.shape[d]; }
      int64_t idx_off = 0, src_off = 0, dst_off = 0;
      for (int64_t d=0; d < rank; ++d) {
        idx_off += ic[d]*index.meta.coords.strides[d];
        src_off += ic[d]*src.meta.coords.strides[d];
        if (d != axis) dst_off += ic[d]*self.meta.coords.strides[d];
      }
      int64_t g = __ldg(bi + idx_off);
      if (!wrap_index(fault, MAG_OP_SCATTER, g, self_ax)) continue;
      dst_off += g*self.meta.coords.strides[axis];
      bs[dst_off] = bx[src_off];
    }
  }

  template <typename T>
  static void launch_scatter(const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *self = cmd.out[0];
    const mag_tensor_t *src = cmd.in[1];
    const mag_tensor_t *index = cmd.in[2];
    int64_t axis = cmd.params->scatter.dim;
    if (axis < 0) axis += self->meta.coords.rank;
    mag_assert2(axis >= 0 && axis < self->meta.coords.rank);
    int64_t rank = index->meta.coords.rank;
    int64_t total = index->meta.numel;
    if (total <= 0) return;
    int64_t self_ax = self->meta.coords.shape[axis];
    int64_t blocks = (total + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE;
    scatter_kernel<T><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(
      total, rank, axis, self_ax,
      reinterpret_cast<T *>(mag_tensor_data_ptr_mut(self)),
      reinterpret_cast<const T *>(mag_tensor_data_ptr(src)),
      reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
      *self, *src, *index, index_fault_of(self)
    );
  }

  mag_status_t misc_op_scatter(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *self = cmd.out[0];
    switch (self->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_scatter<float>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_scatter<half>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_scatter<__nv_bfloat16>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_scatter<__nv_fp8_e4m3>(cmd, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_scatter<uint8_t>(cmd, stream); break;
      case MAG_DTYPE_INT8: launch_scatter<int8_t>(cmd, stream); break;
      case MAG_DTYPE_UINT16: launch_scatter<uint16_t>(cmd, stream); break;
      case MAG_DTYPE_INT16: launch_scatter<int16_t>(cmd, stream); break;
      case MAG_DTYPE_UINT32: launch_scatter<uint32_t>(cmd, stream); break;
      case MAG_DTYPE_INT32: launch_scatter<int32_t>(cmd, stream); break;
      case MAG_DTYPE_UINT64: launch_scatter<uint64_t>(cmd, stream); break;
      case MAG_DTYPE_INT64: launch_scatter<int64_t>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: scatter: unsupported dtype: %s.", mag_type_trait(self->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <typename T, bool is_int>
  __global__ static void scatter_add_kernel(
    int64_t num_rows,
    int64_t rank,
    int64_t axis,
    int64_t self_ax,
    int64_t s_axis,
    T *__restrict__ bs,
    const T *__restrict__ bx,
    const int64_t *__restrict__ bi,
    mag_tensor_t self,
    mag_tensor_t src,
    mag_tensor_t index,
    index_fault *fault
  ) {
    int64_t row = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(blockIdx.x) + threadIdx.x;
    int64_t step = static_cast<int64_t>(blockDim.x)*static_cast<int64_t>(gridDim.x);
    int64_t ist = index.meta.coords.strides[axis];
    int64_t xst = src.meta.coords.strides[axis];
    int64_t rst = self.meta.coords.strides[axis];
    for (; row < num_rows; row += step) {
      int64_t c[MAG_MAX_DIMS];
      int64_t rem = row;
      for (int64_t d = rank-1; d >= 0; --d) { if (d == axis) continue; c[d] = rem % index.meta.coords.shape[d]; rem /= index.meta.coords.shape[d]; }
      int64_t idx_row = 0, src_row = 0, dst_row = 0;
      for (int64_t d=0; d < rank; ++d) { if (d == axis) continue; idx_row += c[d]*index.meta.coords.strides[d]; src_row += c[d]*src.meta.coords.strides[d]; dst_row += c[d]*self.meta.coords.strides[d]; }
      for (int64_t j=0; j < s_axis; ++j) {
        int64_t g = bi[idx_row + j*ist];
        if (!wrap_index(fault, MAG_OP_SCATTER_ADD, g, self_ax)) continue;
        int64_t dst_off = dst_row + g*rst;
        int64_t src_off = src_row + j*xst;
        if (is_int) {
          auto cur = static_cast<int64_t>(bs[dst_off]);
          auto add = static_cast<int64_t>(bx[src_off]);
          bs[dst_off] = static_cast<T>(cur + add);
        } else {
          auto cur = static_cast<float>(bs[dst_off]);
          auto add = static_cast<float>(bx[src_off]);
          bs[dst_off] = static_cast<T>(cur + add);
        }
      }
    }
  }

  template <typename T, bool is_int>
  static void launch_scatter_add_typed(const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *self = cmd.out[0];
    const mag_tensor_t *src = cmd.in[1];
    const mag_tensor_t *index = cmd.in[2];
    int64_t axis = cmd.params->scatter.dim;
    if (axis < 0) axis += self->meta.coords.rank;
    int64_t rank = index->meta.coords.rank;
    int64_t total = index->meta.numel;
    if (total <= 0) return;
    int64_t s_axis = index->meta.coords.shape[axis];
    int64_t self_ax = self->meta.coords.shape[axis];
    int64_t num_rows = total/s_axis;
    int64_t blocks = (num_rows + MISC_BLOCK_SIZE - 1)/MISC_BLOCK_SIZE;
    scatter_add_kernel<T, is_int><<<blocks, MISC_BLOCK_SIZE, 0, stream>>>(
      num_rows, rank, axis, self_ax, s_axis,
      reinterpret_cast<T *>(mag_tensor_data_ptr_mut(self)),
      reinterpret_cast<const T *>(mag_tensor_data_ptr(src)),
      reinterpret_cast<const int64_t *>(mag_tensor_data_ptr(index)),
      *self, *src, *index, index_fault_of(self)
    );
  }

  mag_status_t misc_op_scatter_add(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *self = cmd.out[0];
    switch (self->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_scatter_add_typed<float, false>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_scatter_add_typed<half, false>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_scatter_add_typed<__nv_bfloat16, false>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_scatter_add_typed<__nv_fp8_e4m3, false>(cmd, stream); break;
      case MAG_DTYPE_UINT8: launch_scatter_add_typed<uint8_t, true>(cmd, stream); break;
      case MAG_DTYPE_INT8: launch_scatter_add_typed<int8_t, true>(cmd, stream); break;
      case MAG_DTYPE_UINT16: launch_scatter_add_typed<uint16_t, true>(cmd, stream); break;
      case MAG_DTYPE_INT16: launch_scatter_add_typed<int16_t, true>(cmd, stream); break;
      case MAG_DTYPE_UINT32: launch_scatter_add_typed<uint32_t, true>(cmd, stream); break;
      case MAG_DTYPE_INT32: launch_scatter_add_typed<int32_t, true>(cmd, stream); break;
      case MAG_DTYPE_UINT64: launch_scatter_add_typed<uint64_t, true>(cmd, stream); break;
      case MAG_DTYPE_INT64: launch_scatter_add_typed<int64_t, true>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: scatter_add: unsupported dtype: %s.", mag_type_trait(self->meta.dtype)->name);
    }
    return MAG_OK;
  }
}
