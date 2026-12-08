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

#include "mag_cuda_reduction.cuh"


#include <algorithm>
#include <core/mag_reduce_plan.h>

#include <cuda/std/limits>
#include <type_traits>
#include <stdint.h>

namespace mag {

  template <typename T> [[nodiscard]] __device__ __forceinline__ T fn_min(T a, T b) {
    if constexpr (std::is_integral_v<T>) return a < b ? a : b;
    mag_f32_t fa = static_cast<mag_f32_t>(a), fb = static_cast<mag_f32_t>(b);
    if (isnan(fa)) return a;
    if (isnan(fb)) return b;
    return fa < fb ? a : b;
  }
  template <> [[nodiscard]] __device__ __forceinline__ mag_f32_t fn_min<mag_f32_t>(mag_f32_t a, mag_f32_t b) { return isnan(a) || isnan(b) ? a+b : fminf(a, b); }
  template <> [[nodiscard]] __device__ __forceinline__ mag_f64_t fn_min<mag_f64_t>(mag_f64_t a, mag_f64_t b) { return isnan(a) || isnan(b) ? a+b : fmin(a, b); }

  template <typename T> [[nodiscard]] __device__ __forceinline__ T fn_max(T a, T b) {
    if constexpr (std::is_integral_v<T>) return a > b ? a : b;
    mag_f32_t fa = static_cast<mag_f32_t>(a), fb = static_cast<mag_f32_t>(b);
    if (isnan(fa)) return a;
    if (isnan(fb)) return b;
    return fa > fb ? a : b;
  }
  template <> [[nodiscard]] __device__ __forceinline__ mag_f32_t fn_max<mag_f32_t>(mag_f32_t a, mag_f32_t b) { return isnan(a) || isnan(b) ? a+b : fmaxf(a, b); }
  template <> [[nodiscard]] __device__ __forceinline__ mag_f64_t fn_max<mag_f64_t>(mag_f64_t a, mag_f64_t b) { return isnan(a) || isnan(b) ? a+b : fmax(a, b); }

  template <typename TIn, typename TOut, typename TAcc>
  struct op_mean {
    using In  = TIn;
    using Out = TOut;
    using Acc = TAcc;

    [[nodiscard]] __device__ __forceinline__ Acc init() const { return Acc{}; }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const { return static_cast<Acc>(x); }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return a + b; }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, mag_i64_t red_prod) const {
      acc /= static_cast<Acc>(red_prod);
      return static_cast<Out>(acc);
    }
  };

  template <typename TIn, typename TOut, typename TAcc>
  struct op_sum {
    using In  = TIn;
    using Out = TOut;
    using Acc = TAcc;

    [[nodiscard]] __device__ __forceinline__ Acc init() const { return Acc{}; }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const { return static_cast<Acc>(x); }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return a + b; }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, [[maybe_unused]] mag_i64_t red_prod) const {
      return static_cast<Out>(acc);
    }
  };

  template <typename TIn, typename TOut, typename TAcc>
  struct op_prod {
    using In  = TIn;
    using Out = TOut;
    using Acc = TAcc;

    [[nodiscard]] __device__ __forceinline__ Acc init() const { return static_cast<Acc>(1); }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const { return static_cast<Acc>(x); }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return a * b; }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, [[maybe_unused]] mag_i64_t red_prod) const {
      return static_cast<Out>(acc);
    }
  };

  struct prod_acc final {
    mag_f64_t m;
    mag_i64_t e;
  };

  template <typename TIn, typename TOut, typename TAcc>
  struct op_prod_fp {
    using In  = TIn;
    using Out = TOut;
    using Acc = prod_acc;

    [[nodiscard]] __device__ __forceinline__ static Acc norm(mag_f64_t m, mag_i64_t e) {
      mag_i32_t k = 0;
      m = frexp(m, &k);
      return {m, isfinite(m) && m != 0.0 ? e + k : 0};
    }
    [[nodiscard]] __device__ __forceinline__ Acc init() const { return {1.0, 0}; }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const { return norm(static_cast<mag_f64_t>(static_cast<mag_f32_t>(x)), 0); }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return norm(a.m*b.m, a.e + b.e); }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, [[maybe_unused]] mag_i64_t red_prod) const {
      mag_i64_t e = acc.e < -4096 ? -4096 : acc.e > 4096 ? 4096 : acc.e;
      return static_cast<Out>(static_cast<mag_f32_t>(ldexp(acc.m, static_cast<mag_i32_t>(e))));
    }
  };

  template <typename TIn, typename TOut, typename TAcc>
  struct op_min {
    using In  = TIn;
    using Out = TOut;
    using Acc = TAcc;

    [[nodiscard]] __device__ __forceinline__ Acc init() const {
      if constexpr (std::is_floating_point_v<Acc>) return cuda::std::numeric_limits<Acc>::infinity();
      else return cuda::std::numeric_limits<Acc>::max();
    }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const { return static_cast<Acc>(x); }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return fn_min<Acc>(a, b); }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, [[maybe_unused]] mag_i64_t red_prod) const {
      return static_cast<Out>(acc);
    }
  };

  template <typename TIn, typename TOut, typename TAcc>
  struct op_max {
    using In  = TIn;
    using Out = TOut;
    using Acc = TAcc;

    [[nodiscard]] __device__ __forceinline__ Acc init() const {
      if constexpr (std::is_floating_point_v<Acc>) return -cuda::std::numeric_limits<Acc>::infinity();
      else return cuda::std::numeric_limits<Acc>::lowest();
    }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const { return static_cast<Acc>(x); }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return fn_max<Acc>(a, b); }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, [[maybe_unused]] mag_i64_t red_prod) const {
      return static_cast<Out>(acc);
    }
  };

  template <typename TIn, typename TOut, typename TAcc>
  struct op_all {
    using In  = TIn;
    using Out = TOut;
    using Acc = TAcc;

    [[nodiscard]] __device__ __forceinline__ Acc init() const { return static_cast<Acc>(1); }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const {
      return static_cast<Acc>(static_cast<mag_f32_t>(x) != static_cast<mag_f32_t>(In{}));
    }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return static_cast<Acc>(a && b); }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, [[maybe_unused]] mag_i64_t red_prod) const {
      return static_cast<Out>(acc != 0);
    }
  };

  template <typename TIn, typename TOut, typename TAcc>
  struct op_any {
    using In  = TIn;
    using Out = TOut;
    using Acc = TAcc;

    [[nodiscard]] __device__ __forceinline__ Acc init() const { return static_cast<Acc>(0); }
    [[nodiscard]] __device__ __forceinline__ Acc transform(In x) const {
      return static_cast<Acc>(static_cast<mag_f32_t>(x) != static_cast<mag_f32_t>(In{}));
    }
    [[nodiscard]] __device__ __forceinline__ Acc reduce(Acc a, Acc b) const { return static_cast<Acc>(a || b); }
    [[nodiscard]] __device__ __forceinline__ Out finalize(Acc acc, [[maybe_unused]] mag_i64_t red_prod) const {
      return static_cast<Out>(acc != 0);
    }
  };

  template <typename Op>
  __global__ static void reduce_op_kernel(
    Op op,
    mag_i64_t numel,
    typename Op::Out *__restrict__ o,
    const typename Op::In *__restrict__ x,
    mag_reduce_plan_t plan
  ) {
    mag_i64_t oi = blockIdx.x;
    if (oi >= numel) return;
    mag_i64_t base = mag_reduce_plan_to_offset(&plan, oi);
    typename Op::Acc acc = op.init();

    if (plan.red_rank == 1 && plan.red_strides[0] == 1) {
      for (mag_i64_t ri=threadIdx.x; ri < plan.red_prod; ri += blockDim.x)
        acc = op.reduce(acc, op.transform(x[base+ri]));
    } else if (plan.red_rank == 1) {
      const mag_i64_t rs = plan.red_strides[0];
      for (mag_i64_t ri=threadIdx.x; ri < plan.red_prod; ri += blockDim.x)
        acc = op.reduce(acc, op.transform(x[base+ri*rs]));
    } else {
      for (mag_i64_t ri=threadIdx.x; ri < plan.red_prod; ri += blockDim.x) {
        mag_i64_t t = ri;
        mag_i64_t xi = base;
        for (mag_i64_t k=plan.red_rank-1; k >= 0; --k) {
          mag_i64_t sz = plan.red_sizes[k];
          mag_i64_t j = t % sz;
          t /= sz;
          xi += j*plan.red_strides[k];
        }
        acc = op.reduce(acc, op.transform(x[xi]));
      }
    }
    extern __shared__ mag_u8_t smem_raw[];
    auto *smem = reinterpret_cast<typename Op::Acc *>(smem_raw);
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned stride = blockDim.x>>1; stride > 0; stride >>= 1) {   // blockDim.x is guaranteed power-of-two by launcher
      if (threadIdx.x < stride)
        smem[threadIdx.x] = op.reduce(smem[threadIdx.x], smem[threadIdx.x + stride]);
      __syncthreads();
    }
    if (threadIdx.x == 0)
      o[oi] = op.finalize(smem[0], plan.red_prod);
  }

  template <typename Op>
  __global__ static void reduce_op_partial_kernel(
    Op op,
    mag_i64_t numel,
    typename Op::Acc *__restrict__ partials,
    const typename Op::In *__restrict__ x,
    mag_reduce_plan_t plan,
    mag_i64_t splits
  ) {
    mag_i64_t oi = static_cast<mag_i64_t>(blockIdx.y);
    if (oi >= numel) return;
    const mag_i64_t base = mag_reduce_plan_to_offset(&plan, oi);
    const mag_i64_t start = static_cast<mag_i64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    const mag_i64_t step = static_cast<mag_i64_t>(blockDim.x)*splits;
    typename Op::Acc acc = op.init();
    if (plan.red_rank == 1 && plan.red_strides[0] == 1) {
      for (mag_i64_t ri=start; ri < plan.red_prod; ri += step)
        acc = op.reduce(acc, op.transform(x[base+ri]));
    } else if (plan.red_rank == 1) { /* One axis of any stride: a scale, not a coordinate walk. */
      const mag_i64_t rs = plan.red_strides[0];
      for (mag_i64_t ri=start; ri < plan.red_prod; ri += step)
        acc = op.reduce(acc, op.transform(x[base+ri*rs]));
    } else {
      for (mag_i64_t ri=start; ri < plan.red_prod; ri += step) {
        mag_i64_t t = ri;
        mag_i64_t xi = base;
        for (mag_i64_t k=plan.red_rank-1; k >= 0; --k) {
          mag_i64_t sz = plan.red_sizes[k];
          mag_i64_t j = t % sz;
          t /= sz;
          xi += j*plan.red_strides[k];
        }
        acc = op.reduce(acc, op.transform(x[xi]));
      }
    }
    extern __shared__ mag_u8_t smem_raw[];
    auto *smem = reinterpret_cast<typename Op::Acc *>(smem_raw);
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned stride = blockDim.x>>1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride)
        smem[threadIdx.x] = op.reduce(smem[threadIdx.x], smem[threadIdx.x + stride]);
      __syncthreads();
    }
    if (threadIdx.x == 0)
      partials[oi*splits + static_cast<mag_i64_t>(blockIdx.x)] = smem[0];
  }

  template <typename Op>
  __global__ static void reduce_op_combine_kernel(
    Op op,
    mag_i64_t numel,
    typename Op::Out *__restrict__ o,
    const typename Op::Acc *__restrict__ partials,
    mag_i64_t splits,
    mag_i64_t red_prod
  ) {
    mag_i64_t oi = static_cast<mag_i64_t>(blockIdx.x);
    if (oi >= numel) return;
    typename Op::Acc acc = op.init();
    for (mag_i64_t i=threadIdx.x; i < splits; i += blockDim.x)
      acc = op.reduce(acc, partials[oi*splits + i]);
    extern __shared__ mag_u8_t smem_raw[];
    auto *smem = reinterpret_cast<typename Op::Acc *>(smem_raw);
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned stride = blockDim.x>>1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride)
        smem[threadIdx.x] = op.reduce(smem[threadIdx.x], smem[threadIdx.x + stride]);
      __syncthreads();
    }
    if (threadIdx.x == 0)
      o[oi] = op.finalize(smem[0], red_prod);
  }

  template <typename Op>
  static void launch_reduce_op(const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const auto &plan = cmd.params->reduction.red_plan;
    mag_i64_t numel = mag_tensor_numel(r);
    unsigned threads = REDUCTION_BLOCK_SIZE;
    if (plan.red_prod < threads)
      threads = static_cast<mag_i32_t>(mag_next_pow2_u32(static_cast<mag_u32_t>(plan.red_prod > 0 ? plan.red_prod : 1)));
    threads = std::clamp(threads, 1u, static_cast<decltype(threads)>(REDUCTION_BLOCK_SIZE));
    auto blocks = static_cast<unsigned>(numel);
    size_t shmemnb = sizeof(typename Op::Acc)*static_cast<size_t>(threads);
    auto *pr = reinterpret_cast<typename Op::Out *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const typename Op::In *>(mag_tensor_data_ptr(x));
    auto *dvc = static_cast<physical_device *>(r->meta.device->impl);
    mag_i64_t splits = 1;
    if (numel <= REDUCTION_SPLIT_MAX_OUTPUTS && plan.red_prod >= REDUCTION_SPLIT_MIN_ELEMS)
      splits = std::clamp<mag_i64_t>(plan.red_prod/(threads*REDUCTION_SPLIT_ELEMS_PER_THREAD), 1, REDUCTION_MAX_SPLITS);
    if (splits > 1 && mag_isok(dvc->reserve_scratch(nullptr, sizeof(typename Op::Acc)*static_cast<size_t>(numel*splits)))) {
      auto *partials = static_cast<typename Op::Acc *>(dvc->scratch());
      dim3 grid {static_cast<unsigned>(splits), static_cast<unsigned>(numel), 1};
      reduce_op_partial_kernel<Op><<<grid, threads, shmemnb, stream>>>(Op{}, numel, partials, px, plan, splits);
      unsigned cthreads = std::clamp(mag_next_pow2_u32(static_cast<mag_u32_t>(splits)), 1u, REDUCTION_BLOCK_SIZE);
      reduce_op_combine_kernel<Op><<<blocks, cthreads, sizeof(typename Op::Acc)*cthreads, stream>>>(
        Op{}, numel, pr, partials, splits, plan.red_prod);
      return;
    }
    reduce_op_kernel<Op><<<blocks, threads, shmemnb, stream>>>(Op{}, numel, pr, px, plan);
  }

  template <template <typename, typename, typename> typename Op>
  static mag_status_t impl_reduce_op_fp(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(r->meta.dtype == x->meta.dtype);
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_reduce_op<Op<mag_f32_t, mag_f32_t, mag_f64_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_reduce_op<Op<half, half, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_reduce_op<Op<__nv_bfloat16, __nv_bfloat16, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_reduce_op<Op<__nv_fp8_e4m3, __nv_fp8_e4m3, mag_f32_t>>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in floating reduction op: %s", mag_type_trait(x->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <template <typename, typename, typename> typename Op>
  static mag_status_t impl_reduce_op_sumprod(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_reduce_op<Op<mag_f32_t, mag_f32_t, mag_f64_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_reduce_op<Op<half, half, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_reduce_op<Op<__nv_bfloat16, __nv_bfloat16, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_reduce_op<Op<__nv_fp8_e4m3, __nv_fp8_e4m3, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_BOOLEAN: launch_reduce_op<Op<mag_u8_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT8: launch_reduce_op<Op<mag_u8_t,  mag_u64_t, mag_u64_t>>(cmd, stream); break;
      case MAG_DTYPE_INT8: launch_reduce_op<Op<mag_i8_t,   mag_i64_t,  mag_i64_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT16: launch_reduce_op<Op<mag_u16_t, mag_u64_t, mag_u64_t>>(cmd, stream); break;
      case MAG_DTYPE_INT16: launch_reduce_op<Op<mag_i16_t,  mag_i64_t,  mag_i64_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT32: launch_reduce_op<Op<mag_u32_t, mag_u64_t, mag_u64_t>>(cmd, stream); break;
      case MAG_DTYPE_INT32: launch_reduce_op<Op<mag_i32_t,  mag_i64_t,  mag_i64_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT64: launch_reduce_op<Op<mag_u64_t, mag_u64_t, mag_u64_t>>(cmd, stream); break;
      case MAG_DTYPE_INT64: launch_reduce_op<Op<mag_i64_t,  mag_i64_t,  mag_i64_t>>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in sum/prod reduction op: %s", mag_type_trait(x->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <template <typename, typename, typename> typename Op>
  static mag_status_t impl_reduce_op_extrema(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(r->meta.dtype == x->meta.dtype);
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_reduce_op<Op<mag_f32_t, mag_f32_t, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_reduce_op<Op<half, half, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_reduce_op<Op<__nv_bfloat16, __nv_bfloat16, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_reduce_op<Op<__nv_fp8_e4m3, __nv_fp8_e4m3, mag_f32_t>>(cmd, stream); break;
      case MAG_DTYPE_BOOLEAN: launch_reduce_op<Op<mag_u8_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT8: launch_reduce_op<Op<mag_u8_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_INT8: launch_reduce_op<Op<mag_i8_t, mag_i8_t, mag_i8_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT16: launch_reduce_op<Op<mag_u16_t, mag_u16_t, mag_u16_t>>(cmd, stream); break;
      case MAG_DTYPE_INT16: launch_reduce_op<Op<mag_i16_t, mag_i16_t, mag_i16_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT32: launch_reduce_op<Op<mag_u32_t, mag_u32_t, mag_u32_t>>(cmd, stream); break;
      case MAG_DTYPE_INT32: launch_reduce_op<Op<mag_i32_t, mag_i32_t, mag_i32_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT64: launch_reduce_op<Op<mag_u64_t, mag_u64_t, mag_u64_t>>(cmd, stream); break;
      case MAG_DTYPE_INT64: launch_reduce_op<Op<mag_i64_t, mag_i64_t, mag_i64_t>>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in min/max reduction op: %s", mag_type_trait(x->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <template <typename, typename, typename> typename Op>
  static mag_status_t impl_reduce_op_logical(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(r->meta.dtype == MAG_DTYPE_BOOLEAN);
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_reduce_op<Op<mag_f32_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_reduce_op<Op<half, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_reduce_op<Op<__nv_bfloat16, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_reduce_op<Op<__nv_fp8_e4m3, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_BOOLEAN: launch_reduce_op<Op<mag_u8_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT8: launch_reduce_op<Op<mag_u8_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_INT8: launch_reduce_op<Op<mag_i8_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT16: launch_reduce_op<Op<mag_u16_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_INT16: launch_reduce_op<Op<mag_i16_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT32: launch_reduce_op<Op<mag_u32_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_INT32: launch_reduce_op<Op<mag_i32_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_UINT64: launch_reduce_op<Op<mag_u64_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      case MAG_DTYPE_INT64: launch_reduce_op<Op<mag_i64_t, mag_u8_t, mag_u8_t>>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in logical reduction op: %s", mag_type_trait(x->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t reduce_op_mean(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_reduce_op_fp<op_mean>(err, cmd, stream); }
  mag_status_t reduce_op_sum (mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_reduce_op_sumprod<op_sum>(err, cmd, stream); }
  mag_status_t reduce_op_prod(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    switch (cmd.in[0]->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_reduce_op<op_prod_fp<mag_f32_t, mag_f32_t, mag_f64_t>>(cmd, stream); return MAG_OK;
      case MAG_DTYPE_FLOAT16: launch_reduce_op<op_prod_fp<half, half, mag_f64_t>>(cmd, stream); return MAG_OK;
      case MAG_DTYPE_BFLOAT16: launch_reduce_op<op_prod_fp<__nv_bfloat16, __nv_bfloat16, mag_f64_t>>(cmd, stream); return MAG_OK;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_reduce_op<op_prod_fp<__nv_fp8_e4m3, __nv_fp8_e4m3, mag_f64_t>>(cmd, stream); return MAG_OK;
      default: return impl_reduce_op_sumprod<op_prod>(err, cmd, stream);
    }
  }
  mag_status_t reduce_op_minima (mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_reduce_op_extrema<op_min>(err, cmd, stream); }
  mag_status_t reduce_op_maxima (mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_reduce_op_extrema<op_max>(err, cmd, stream); }
  mag_status_t reduce_op_all (mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_reduce_op_logical<op_all>(err, cmd, stream); }
  mag_status_t reduce_op_any (mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_reduce_op_logical<op_any>(err, cmd, stream); }

  struct arg_acc_f32 {
    mag_f32_t val;
    mag_i64_t idx;
    bool set;
  };

  struct arg_acc_i64 {
    mag_i64_t val;
    mag_i64_t idx;
    bool set;
  };

  /* NaN beats any number so arg reductions return the first NaN, like torch. */
  template <bool is_max>
  __device__ __forceinline__ bool arg_beats_f32(mag_f32_t a, mag_f32_t b) {
    if (isnan(a)) return !isnan(b);
    return is_max ? a > b : a < b;
  }

  template <bool is_max>
  __device__ __forceinline__ arg_acc_f32 merge_arg_f32(arg_acc_f32 a, arg_acc_f32 b) {
    if (!a.set) return b;
    if (!b.set) return a;
    if (arg_beats_f32<is_max>(b.val, a.val)) return b;
    if (arg_beats_f32<is_max>(a.val, b.val)) return a;
    return a.idx <= b.idx ? a : b;
  }

  template <bool is_max>
  __device__ __forceinline__ arg_acc_i64 merge_arg_i64(arg_acc_i64 a, arg_acc_i64 b) {
    if (!a.set) return b;
    if (!b.set) return a;
    if constexpr (is_max) {
      if (b.val > a.val) return b;
      if (a.val > b.val) return a;
    } else {
      if (b.val < a.val) return b;
      if (a.val < b.val) return a;
    }
    return a.idx <= b.idx ? a : b;
  }

  template <typename T>
  __device__ __forceinline__ mag_f32_t arg_to_cmp_float(T x) {
    if constexpr (std::is_same_v<T, mag_f32_t>) return x;
    else if constexpr (std::is_same_v<T, half>) return __half2float(x);
    else if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) return static_cast<mag_f32_t>(x);
    else return __bfloat162float(x);
  }

  template <typename T, bool is_max>
  __device__ __forceinline__ arg_acc_f32 reduce_arg_acc_f32(arg_acc_f32 acc, T x, mag_i64_t ri) {
    mag_f32_t xv = arg_to_cmp_float(x);
    if (!acc.set || arg_beats_f32<is_max>(xv, acc.val)) {
      acc.val = xv;
      acc.idx = ri;
      acc.set = true;
    }
    return acc;
  }

  template <typename T, bool is_max>
  __device__ __forceinline__ arg_acc_i64 reduce_arg_acc_i64(arg_acc_i64 acc, T x, mag_i64_t ri) {
    mag_i64_t xv;
    if constexpr (std::is_same_v<T, mag_u64_t>) xv = static_cast<mag_i64_t>(x^0x8000000000000000ull);
    else xv = static_cast<mag_i64_t>(x);
    if (!acc.set || (is_max ? xv > acc.val : xv < acc.val)) {
      acc.val = xv;
      acc.idx = ri;
      acc.set = true;
    }
    return acc;
  }

  template <typename T, bool is_max>
  __global__ static void reduce_arg_op_kernel(
    mag_i64_t n,
    mag_i64_t *__restrict__ o,
    const T *__restrict__ x,
    mag_reduce_plan_t plan
  ) {
    mag_i64_t oi = static_cast<mag_i64_t>(blockIdx.x);
    if (oi >= n) return;
    const mag_i64_t base = mag_reduce_plan_to_offset(&plan, oi);
    arg_acc_f32 acc {};
    if (plan.red_rank == 1 && plan.red_strides[0] == 1) {
      for (mag_i64_t ri = threadIdx.x; ri < plan.red_prod; ri += blockDim.x)
        acc = reduce_arg_acc_f32<T, is_max>(acc, x[base+ri], ri);
    } else if (plan.red_rank == 1) {
      const mag_i64_t rs = plan.red_strides[0];
      for (mag_i64_t ri = threadIdx.x; ri < plan.red_prod; ri += blockDim.x)
        acc = reduce_arg_acc_f32<T, is_max>(acc, x[base+ri*rs], ri);
    } else {
      for (mag_i64_t ri = threadIdx.x; ri < plan.red_prod; ri += blockDim.x) {
        mag_i64_t t = ri;
        mag_i64_t xi = base;
        #pragma unroll
        for (mag_i64_t k = plan.red_rank - 1; k >= 0; --k) {
          const mag_i64_t sz = plan.red_sizes[k];
          const mag_i64_t j  = t % sz;
          t /= sz;
          xi += j * plan.red_strides[k];
        }
        acc = reduce_arg_acc_f32<T, is_max>(acc, x[xi], ri);
      }
    }
    extern __shared__ mag_u8_t smem_raw[];
    auto *smem = reinterpret_cast<arg_acc_f32 *>(smem_raw);
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (mag_u32_t stride = blockDim.x>>1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride)
        smem[threadIdx.x] = merge_arg_f32<is_max>(smem[threadIdx.x], smem[threadIdx.x + stride]);
      __syncthreads();
    }
    if (threadIdx.x == 0)
      o[oi] = smem[0].set ? smem[0].idx : 0;
  }

  template <typename T, bool is_max>
  __global__ static void reduce_arg_op_kernel_int(
    mag_i64_t n,
    mag_i64_t *__restrict__ o,
    const T *__restrict__ x,
    mag_reduce_plan_t plan
  ) {
    mag_i64_t oi = static_cast<mag_i64_t>(blockIdx.x);
    if (oi >= n) return;
    const mag_i64_t base = mag_reduce_plan_to_offset(&plan, oi);
    arg_acc_i64 acc {};
    for (mag_i64_t ri = threadIdx.x; ri < plan.red_prod; ri += blockDim.x) {
      mag_i64_t t = ri;
      mag_i64_t xi = base;
      #pragma unroll
      for (mag_i64_t k = plan.red_rank - 1; k >= 0; --k) {
        const mag_i64_t sz = plan.red_sizes[k];
        const mag_i64_t j  = t % sz;
        t /= sz;
        xi += j * plan.red_strides[k];
      }
      acc = reduce_arg_acc_i64<T, is_max>(acc, x[xi], ri);
    }
    extern __shared__ mag_u8_t smem_raw[];
    auto *smem = reinterpret_cast<arg_acc_i64 *>(smem_raw);
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (mag_u32_t stride = blockDim.x>>1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride)
        smem[threadIdx.x] = merge_arg_i64<is_max>(smem[threadIdx.x], smem[threadIdx.x + stride]);
      __syncthreads();
    }
    if (threadIdx.x == 0)
      o[oi] = smem[0].set ? smem[0].idx : 0;
  }

  template <typename T, bool is_max>
  static void launch_reduce_arg_op(const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    mag_i64_t n = mag_tensor_numel(r);
    const auto *plan = &cmd.params->reduction.red_plan;

    unsigned threads = n <= WIDE_REDUCTION_OUTPUTS ? WIDE_REDUCTION_BLOCK_SIZE : REDUCTION_BLOCK_SIZE;
    if (plan->red_prod < threads)
      threads = static_cast<mag_i32_t>(mag_next_pow2_u32(static_cast<mag_u32_t>(plan->red_prod > 0 ? plan->red_prod : 1)));
    threads = std::clamp(threads, 1u, WIDE_REDUCTION_BLOCK_SIZE);
    size_t shmem = sizeof(arg_acc_f32)*static_cast<size_t>(threads);
    auto *pr = reinterpret_cast<mag_i64_t *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    reduce_arg_op_kernel<T, is_max><<<static_cast<unsigned>(n), threads, shmem, stream>>>(n, pr, px, *plan);
  }

  template <typename T, bool is_max>
  static void launch_reduce_arg_op_int(const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    mag_i64_t n = mag_tensor_numel(r);
    const auto *plan = &cmd.params->reduction.red_plan;
    unsigned threads = REDUCTION_BLOCK_SIZE;
    if (plan->red_prod < threads)
      threads = static_cast<mag_i32_t>(mag_next_pow2_u32(static_cast<mag_u32_t>(plan->red_prod > 0 ? plan->red_prod : 1)));
    threads = std::clamp(threads, 1u, REDUCTION_BLOCK_SIZE);
    size_t shmem = sizeof(arg_acc_i64)*static_cast<size_t>(threads);
    auto *pr = reinterpret_cast<mag_i64_t *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    reduce_arg_op_kernel_int<T, is_max><<<static_cast<unsigned>(n), threads, shmem, stream>>>(n, pr, px, *plan);
  }

  template <bool is_max>
  static mag_status_t impl_reduce_op_arg_fp(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64);
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_reduce_arg_op<mag_f32_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_FLOAT16: launch_reduce_arg_op<half, is_max>(cmd, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_reduce_arg_op<__nv_bfloat16, is_max>(cmd, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_reduce_arg_op<__nv_fp8_e4m3, is_max>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in argmin/argmax fp reduction op: %s", mag_type_trait(x->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <bool is_max>
  static mag_status_t impl_reduce_op_arg_int(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *r = cmd.out[0];
    mag_assert2(r->meta.dtype == MAG_DTYPE_INT64);
    switch (x->meta.dtype) {
      case MAG_DTYPE_UINT8: launch_reduce_arg_op_int<mag_u8_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_INT8: launch_reduce_arg_op_int<mag_i8_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_UINT16: launch_reduce_arg_op_int<mag_u16_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_INT16: launch_reduce_arg_op_int<mag_i16_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_UINT32: launch_reduce_arg_op_int<mag_u32_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_INT32: launch_reduce_arg_op_int<mag_i32_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_UINT64: launch_reduce_arg_op_int<mag_u64_t, is_max>(cmd, stream); break;
      case MAG_DTYPE_INT64: launch_reduce_arg_op_int<mag_i64_t, is_max>(cmd, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in argmin/argmax mag_i32_t reduction op: %s", mag_type_trait(x->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t reduce_op_argmin(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    if (mag_tensor_is_floating_point_typed(x))
      return impl_reduce_op_arg_fp<false>(err, cmd, stream);
    else
      return impl_reduce_op_arg_int<false>(err, cmd, stream);
  }

  mag_status_t reduce_op_argmax(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    if (mag_tensor_is_floating_point_typed(x))
      return impl_reduce_op_arg_fp<true>(err, cmd, stream);
    else
      return impl_reduce_op_arg_int<true>(err, cmd, stream);
  }
}
