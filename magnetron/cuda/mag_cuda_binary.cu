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

#include "mag_cuda_binary.cuh"

#include <array>
#include <cmath>
#include <cuda/std/tuple>

namespace mag {
  template <typename In, typename Out>
  struct op_add {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return static_cast<OutT>(x + y);
      return static_cast<OutT>(static_cast<mag_f32_t>(x) + static_cast<mag_f32_t>(y));
    }
  };

  template <typename In, typename Out>
  struct op_sub {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return static_cast<OutT>(x - y);
      return static_cast<OutT>(static_cast<mag_f32_t>(x) - static_cast<mag_f32_t>(y));
    }
  };

  template <typename In, typename Out>
  struct op_mul {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return static_cast<OutT>(x * y);
      return static_cast<OutT>(static_cast<mag_f32_t>(x) * static_cast<mag_f32_t>(y));
    }
  };

  template <typename In, typename Out>
  struct op_div {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) {
        if constexpr (std::is_unsigned_v<InT>) return static_cast<OutT>(y ? x/y : static_cast<InT>(~InT{0}));
        else return static_cast<OutT>(mag_divi(static_cast<mag_i64_t>(x), static_cast<mag_i64_t>(y)));
      }
      return static_cast<OutT>(static_cast<mag_f32_t>(x) / static_cast<mag_f32_t>(y));
    }
  };

  template <typename In, typename Out>
  struct op_min {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return static_cast<OutT>(x < y ? x : y);
      mag_f32_t fx = static_cast<mag_f32_t>(x), fy = static_cast<mag_f32_t>(y);
      return static_cast<OutT>(fx != fx || fy != fy ? fx+fy : fminf(fx, fy));
    }
  };

  template <typename In, typename Out>
  struct op_max {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return static_cast<OutT>(x > y ? x : y);
      mag_f32_t fx = static_cast<mag_f32_t>(x), fy = static_cast<mag_f32_t>(y);
      return static_cast<OutT>(fx != fx || fy != fy ? fx+fy : fmaxf(fx, fy));
    }
  };

  template <typename In, typename Out>
  struct op_floordiv {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) {
        if constexpr (std::is_unsigned_v<InT>) {
          return static_cast<OutT>(y ? x/y : static_cast<InT>(~InT{0}));
        } else {
          return static_cast<OutT>(mag_floordivi(static_cast<mag_i64_t>(x), static_cast<mag_i64_t>(y)));
        }
      } else {
        mag_f32_t fx = static_cast<mag_f32_t>(x), fy = static_cast<mag_f32_t>(y);
        if (fy == 0.f) return static_cast<OutT>(fx/fy);
        mag_f32_t mod = fmodf(fx, fy);
        mag_f32_t div = (fx - mod)/fy;
        if (mod != 0.f && (fy < 0.f) != (mod < 0.f)) div -= 1.f;
        if (div == 0.f) return static_cast<OutT>(copysignf(0.f, fx/fy));
        mag_f32_t fl = floorf(div);
        if (div - fl > .5f) fl += 1.f;
        return static_cast<OutT>(fl);
      }
    }
  };

  template <typename In, typename Out>
  struct op_mod {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) {
        if constexpr (std::is_unsigned_v<InT>) {
          return static_cast<OutT>(y ? x%y : x);
        } else {
          return static_cast<OutT>(mag_remi(static_cast<mag_i64_t>(x), static_cast<mag_i64_t>(y)));
        }
      } else {
        auto xf32 = static_cast<mag_f32_t>(x);
        auto yf32 = static_cast<mag_f32_t>(y);
        mag_f32_t r = fmodf(xf32, yf32);
        if (r != 0.0f && (r < 0.0f) != (yf32 < 0.0f)) r += yf32;
        return static_cast<OutT>(r);
      }
    }
  };

  template <typename In, typename Out>
  struct op_pow {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) {
        if constexpr (std::is_unsigned_v<InT>) {
          return static_cast<OutT>(mag_powu(static_cast<mag_u64_t>(x), static_cast<mag_u64_t>(y)));
        } else {
          return static_cast<OutT>(mag_powi(static_cast<mag_i64_t>(x), static_cast<mag_i64_t>(y)));
        }
      } else {
        return static_cast<OutT>(pow(static_cast<mag_f64_t>(x), static_cast<mag_f64_t>(y)));
      }
    }
  };

  template <typename In, typename Out>
  struct op_swiglu {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      mag_f32_t fx = static_cast<mag_f32_t>(x);
      return static_cast<OutT>(fx*(1.f/(1.f + __expf(-fx)))*static_cast<mag_f32_t>(y));
    }
  };

  template <typename In, typename Out>
  struct op_and {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const { return x&y; }
  };

  template <typename In, typename Out>
  struct op_or {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const { return x|y; }
  };

  template <typename In, typename Out>
  struct op_xor {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const { return x^y; }
  };

  template <typename In, typename Out>
  struct op_shl {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      constexpr mag_u64_t bits = sizeof(InT)<<3;
      auto uy = static_cast<mag_u64_t>(static_cast<mag_i64_t>(y));
      return uy < bits ? static_cast<OutT>(static_cast<mag_u64_t>(x)<<(uy&(bits-1))) : OutT(0);
    }
  };

  template <typename In, typename Out>
  struct op_shr {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      constexpr mag_u64_t bits = sizeof(InT)<<3;
      auto uy = static_cast<mag_u64_t>(static_cast<mag_i64_t>(y));
      return uy < bits ? static_cast<OutT>(x>>(uy&(bits-1))) : OutT(0);
    }
  };

  template <typename In, typename Out>
  struct op_eq {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return x == y;
      return static_cast<mag_f32_t>(x) == static_cast<mag_f32_t>(y);
    }
  };

  template <typename In, typename Out>
  struct op_ne {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return x != y;
      return static_cast<mag_f32_t>(x) != static_cast<mag_f32_t>(y);
    }
  };

  template <typename In, typename Out>
  struct op_le {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return x <= y;
      return static_cast<mag_f32_t>(x) <= static_cast<mag_f32_t>(y);
    }
  };

  template <typename In, typename Out>
  struct op_ge {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return x >= y;
      return static_cast<mag_f32_t>(x) >= static_cast<mag_f32_t>(y);
    }
  };

  template <typename In, typename Out>
  struct op_lt {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return x < y;
      return static_cast<mag_f32_t>(x) < static_cast<mag_f32_t>(y);
    }
  };

  template <typename In, typename Out>
  struct op_gt {
    using InT = In;
    using OutT = Out;
    [[nodiscard]] __device__ __forceinline__ OutT operator()(InT x, InT y) const {
      if constexpr (std::is_integral_v<InT>) return x > y;
      return static_cast<mag_f32_t>(x) > static_cast<mag_f32_t>(y);
    }
  };

  template <typename Op, typename I, const bool Contig>
  __global__ static void binary_op_kernel(
    Op op,
    I numel,
    typename Op::OutT *r,
    const typename Op::InT *x,
    const typename Op::InT *y,
    [[maybe_unused]] coords_iter<I> rc,
    [[maybe_unused]] coords_iter<I> xc,
    [[maybe_unused]] coords_iter<I> yc
  ) {
    I i = static_cast<I>(blockDim.x)*static_cast<I>(blockIdx.x) + static_cast<I>(threadIdx.x);
    I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
    if constexpr (Contig) {
      for (; i < numel; i += step)
        r[i] = op(x[i], y[i]);
    } else {
      for (; i < numel; i += step)
        r[rc(i)] = op(x[rc.broadcast(xc, i)], y[rc.broadcast(yc, i)]);
    }
  }

  template <typename Op, typename I, const bool ScalarRhs>
  __global__ static void binary_op_scalar_kernel(
    Op op,
    I numel,
    typename Op::OutT *__restrict__ r,
    const typename Op::InT *__restrict__ x,
    const typename Op::InT *__restrict__ s
  ) {
    I i = static_cast<I>(blockDim.x)*static_cast<I>(blockIdx.x) + static_cast<I>(threadIdx.x);
    I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
    auto xi = *s;
    if constexpr (ScalarRhs) {
      for (; i < numel; i += step)
        r[i] = op(x[i], xi);
    } else {
      for (; i < numel; i += step)
        r[i] = op(xi, x[i]);
    }
  }

  template <typename Op>
  static void launch_binary_op(mag_tensor_t *r, const mag_tensor_t *x, const mag_tensor_t *y, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    auto blocks = static_cast<unsigned>(std::min((numel+BINARY_BLOCK_SIZE-1)/BINARY_BLOCK_SIZE, static_cast<mag_i64_t>(std::numeric_limits<mag_i32_t>::max())));
    auto *pr = reinterpret_cast<typename Op::OutT *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const typename Op::InT *>(mag_tensor_data_ptr(x));
    const auto *py = reinterpret_cast<const typename Op::InT *>(mag_tensor_data_ptr(y));
    if (std::array<const mag_tensor_t *, 3> tensors {r, x, y}; mag_all_shapes_equal_and_contig(tensors.data(), tensors.size())) {
      binary_op_kernel<Op, mag_i64_t, true><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(Op {}, numel, pr, px, py, {}, {}, {});
    } else if (std::array<const mag_tensor_t *, 2> rx {r, x}; mag_tensor_numel(y) == 1 && mag_all_shapes_equal_and_contig(rx.data(), rx.size())) {
      binary_op_scalar_kernel<Op, mag_i64_t, true><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(Op {}, numel, pr, px, py);
    } else if (std::array<const mag_tensor_t *, 2> ry {r, y}; mag_tensor_numel(x) == 1 && mag_all_shapes_equal_and_contig(ry.data(), ry.size())) {
      binary_op_scalar_kernel<Op, mag_i64_t, false><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(Op {}, numel, pr, py, px);
    } else {
      coords_iter<mag_i64_t> rc {r};
      coords_iter<mag_i64_t> xc {x};
      coords_iter<mag_i64_t> yc {y};
      binary_op_kernel<Op, mag_i64_t, false><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(Op {}, numel, pr, px, py, rc, xc, yc);
    }
  }

  template <template <typename, typename> typename Op>
  static mag_status_t impl_binary_op_numeric(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *y = cmd.in[1];
    mag_assert2(r->meta.dtype == x->meta.dtype && r->meta.dtype == y->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_binary_op<Op<mag_f32_t, mag_f32_t>>(r, x, y, stream); break;
      case MAG_DTYPE_FLOAT16: launch_binary_op<Op<half, half>>(r, x, y, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_binary_op<Op<__nv_bfloat16, __nv_bfloat16>>(r, x, y, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_binary_op<Op<__nv_fp8_e4m3, __nv_fp8_e4m3>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT8: launch_binary_op<Op<mag_u8_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT8: launch_binary_op<Op<mag_i8_t, mag_i8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT16: launch_binary_op<Op<mag_u16_t, mag_u16_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT16: launch_binary_op<Op<mag_i16_t, mag_i16_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT32: launch_binary_op<Op<mag_u32_t, mag_u32_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT32: launch_binary_op<Op<mag_i32_t, mag_i32_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT64: launch_binary_op<Op<mag_u64_t, mag_u64_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT64: launch_binary_op<Op<mag_i64_t, mag_i64_t>>(r, x, y, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in binary operation: %s", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <template <typename, typename> typename Op>
  static mag_status_t impl_binary_op_float(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *y = cmd.in[1];
    mag_assert2(r->meta.dtype == x->meta.dtype && r->meta.dtype == y->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_binary_op<Op<mag_f32_t, mag_f32_t>>(r, x, y, stream); break;
      case MAG_DTYPE_FLOAT16: launch_binary_op<Op<half, half>>(r, x, y, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_binary_op<Op<__nv_bfloat16, __nv_bfloat16>>(r, x, y, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_binary_op<Op<__nv_fp8_e4m3, __nv_fp8_e4m3>>(r, x, y, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in binary operation: %s", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <template <typename, typename> typename Op>
  static mag_status_t impl_binary_op_logical(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *y = cmd.in[1];
    mag_assert2(r->meta.dtype == x->meta.dtype && r->meta.dtype == y->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_binary_op<Op<mag_u8_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT8: launch_binary_op<Op<mag_i8_t, mag_i8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT16: launch_binary_op<Op<mag_u16_t, mag_u16_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT16: launch_binary_op<Op<mag_i16_t, mag_i16_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT32: launch_binary_op<Op<mag_u32_t, mag_u32_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT32: launch_binary_op<Op<mag_i32_t, mag_i32_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT64: launch_binary_op<Op<mag_u64_t, mag_u64_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT64: launch_binary_op<Op<mag_i64_t, mag_i64_t>>(r, x, y, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in binary operation: %s", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <template <typename, typename> typename Op>
  static mag_status_t impl_binary_op_cmp(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *y = cmd.in[1];
    mag_assert2(r->meta.dtype == MAG_DTYPE_BOOLEAN && x->meta.dtype == y->meta.dtype);
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_binary_op<Op<mag_f32_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_FLOAT16: launch_binary_op<Op<half, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_binary_op<Op<__nv_bfloat16, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_binary_op<Op<__nv_fp8_e4m3, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_binary_op<Op<mag_u8_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT8: launch_binary_op<Op<mag_i8_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT16: launch_binary_op<Op<mag_u16_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT16: launch_binary_op<Op<mag_i16_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT32: launch_binary_op<Op<mag_u32_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT32: launch_binary_op<Op<mag_i32_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_UINT64: launch_binary_op<Op<mag_u64_t, mag_u8_t>>(r, x, y, stream); break;
      case MAG_DTYPE_INT64: launch_binary_op<Op<mag_i64_t, mag_u8_t>>(r, x, y, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in binary operation: %s", mag_type_trait(x->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <typename T, typename I, const bool Contig>
  __global__ static void clamp_kernel(
    I numel,
    T *__restrict__ r,
    const T *__restrict__ x,
    const T *__restrict__ lo,
    const T *__restrict__ hi,
    [[maybe_unused]] coords_iter<I> rc,
    [[maybe_unused]] coords_iter<I> xc,
    [[maybe_unused]] coords_iter<I> loc,
    [[maybe_unused]] coords_iter<I> hic
  ) {
    auto clamp1 = [](T v, T mn, T mx) -> T {
      if constexpr (std::is_integral_v<T>) {
        T lo = v < mn ? mn : v;
        return lo > mx ? mx : lo;
      } else {
        mag_f32_t fv = static_cast<mag_f32_t>(v), fmn = static_cast<mag_f32_t>(mn), fmx = static_cast<mag_f32_t>(mx);
        if (isnan(fmn) || isnan(fmx)) return isnan(fmn) ? mn : mx;
        mag_f32_t flo = fv < fmn ? fmn : fv;
        return static_cast<T>(flo > fmx ? fmx : flo);
      }
    };
    I i = static_cast<I>(blockDim.x)*static_cast<I>(blockIdx.x) + static_cast<I>(threadIdx.x);
    I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
    if constexpr (Contig) {
      for (; i < numel; i += step)
        r[i] = clamp1(x[i], lo[i], hi[i]);
    } else {
      for (; i < numel; i += step)
        r[rc(i)] = clamp1(x[rc.broadcast(xc, i)], lo[rc.broadcast(loc, i)], hi[rc.broadcast(hic, i)]);
    }
  }

  template <typename T>
  static void launch_clamp(mag_tensor_t *r, const mag_tensor_t *x, const mag_tensor_t *lo, const mag_tensor_t *hi, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    auto blocks = static_cast<unsigned>(std::min((numel+BINARY_BLOCK_SIZE-1)/BINARY_BLOCK_SIZE, static_cast<mag_i64_t>(std::numeric_limits<mag_i32_t>::max())));
    auto *pr = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    const auto *plo = reinterpret_cast<const T *>(mag_tensor_data_ptr(lo));
    const auto *phi = reinterpret_cast<const T *>(mag_tensor_data_ptr(hi));
    if (std::array<const mag_tensor_t *, 4> tensors {r, x, lo, hi}; mag_all_shapes_equal_and_contig(tensors.data(), tensors.size())) {
      clamp_kernel<T, mag_i64_t, true><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(numel, pr, px, plo, phi, {}, {}, {}, {});
    } else {
      coords_iter<mag_i64_t> rc {r};
      coords_iter<mag_i64_t> xc {x};
      coords_iter<mag_i64_t> loc {lo};
      coords_iter<mag_i64_t> hic {hi};
      clamp_kernel<T, mag_i64_t, false><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(numel, pr, px, plo, phi, rc, xc, loc, hic);
    }
  }

  mag_status_t binary_op_clamp(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *lo = cmd.in[1];
    const mag_tensor_t *hi = cmd.in[2];
    mag_assert2(r->meta.dtype == x->meta.dtype && r->meta.dtype == lo->meta.dtype && r->meta.dtype == hi->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_clamp<mag_f32_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_FLOAT16: launch_clamp<half>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_clamp<__nv_bfloat16>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_clamp<__nv_fp8_e4m3>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_UINT8: launch_clamp<mag_u8_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_INT8: launch_clamp<mag_i8_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_UINT16: launch_clamp<mag_u16_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_INT16: launch_clamp<mag_i16_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_UINT32: launch_clamp<mag_u32_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_INT32: launch_clamp<mag_i32_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_UINT64: launch_clamp<mag_u64_t>(r, x, lo, hi, stream); break;
      case MAG_DTYPE_INT64: launch_clamp<mag_i64_t>(r, x, lo, hi, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: clamp: unsupported dtype %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  [[nodiscard]] __device__ __forceinline__ static mag_f32_t lerp_f32(mag_f32_t s, mag_f32_t e, mag_f32_t w) {
    mag_f32_t d = e - s;
    return fabsf(w) < 0.5f ? fmaf(w, d, s) : fmaf(-d, 1.f - w, e);
  }

  template <typename T>
  struct alignas(16) lerp_pack final {
    static constexpr mag_i32_t N = static_cast<mag_i32_t>(16/sizeof(T));
    T v[N];
  };

  template <typename T, typename I, const bool ScalarW, const bool Vec>
  __global__ static void lerp_contig_kernel(I numel, T *r, const T *s, const T *e, const T *w) {
    I tid = static_cast<I>(blockDim.x)*static_cast<I>(blockIdx.x) + static_cast<I>(threadIdx.x);
    I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
    mag_f32_t ws = 0.f, omw = 0.f;
    bool small = false;
    if constexpr (ScalarW) {
      ws = static_cast<mag_f32_t>(*w);
      omw = 1.f - ws;
      small = fabsf(ws) < 0.5f;
    }
    auto lerp1 = [&](T sv, T ev, [[maybe_unused]] T wv) -> T {
      mag_f32_t fs = static_cast<mag_f32_t>(sv), fe = static_cast<mag_f32_t>(ev);
      if constexpr (ScalarW) {
        mag_f32_t d = fe - fs;
        return static_cast<T>(small ? fmaf(ws, d, fs) : fmaf(-d, omw, fe));
      } else {
        return static_cast<T>(lerp_f32(fs, fe, static_cast<mag_f32_t>(wv)));
      }
    };
    I head = 0;
    if constexpr (Vec) {
      using P = lerp_pack<T>;
      I npk = numel/P::N;
      auto *pr = reinterpret_cast<P *>(r);
      const auto *ps = reinterpret_cast<const P *>(s);
      const auto *pe = reinterpret_cast<const P *>(e);
      const auto *pw = reinterpret_cast<const P *>(w);
      for (I k=tid; k < npk; k += step) {
        P vs = ps[k], ve = pe[k], vr;
        if constexpr (ScalarW) {
          #pragma unroll
          for (mag_i32_t t=0; t < P::N; ++t) vr.v[t] = lerp1(vs.v[t], ve.v[t], T{});
        } else {
          P vw = pw[k];
          #pragma unroll
          for (mag_i32_t t=0; t < P::N; ++t) vr.v[t] = lerp1(vs.v[t], ve.v[t], vw.v[t]);
        }
        pr[k] = vr;
      }
      head = npk*P::N;
    }
    for (I i=head+tid; i < numel; i += step)
      r[i] = lerp1(s[i], e[i], ScalarW ? T{} : w[i]);
  }

  template <typename T, typename I>
  __global__ static void lerp_strided_kernel(
    I numel,
    T *r,
    const T *s,
    const T *e,
    const T *w,
    coords_iter<I> rc,
    coords_iter<I> sc,
    coords_iter<I> ec,
    coords_iter<I> wc
  ) {
    I i = static_cast<I>(blockDim.x)*static_cast<I>(blockIdx.x) + static_cast<I>(threadIdx.x);
    I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
    for (; i < numel; i += step) {
      mag_f32_t fs = static_cast<mag_f32_t>(s[rc.broadcast(sc, i)]);
      mag_f32_t fe = static_cast<mag_f32_t>(e[rc.broadcast(ec, i)]);
      mag_f32_t fw = static_cast<mag_f32_t>(w[rc.broadcast(wc, i)]);
      r[rc(i)] = static_cast<T>(lerp_f32(fs, fe, fw));
    }
  }

  [[nodiscard]] static inline bool is_aligned16(const void *p) noexcept { return !(reinterpret_cast<uintptr_t>(p) & 15); }

  template <typename T, typename I, const bool ScalarW>
  static void launch_lerp_contig(mag_i64_t numel, T *pr, const T *ps, const T *pe, const T *pw, cudaStream_t stream) {
    constexpr mag_i64_t N = lerp_pack<T>::N;
    bool vec = numel >= N && is_aligned16(pr) && is_aligned16(ps) && is_aligned16(pe) && (ScalarW || is_aligned16(pw));
    mag_i64_t work = vec ? numel/N + numel%N : numel;
    auto blocks = static_cast<unsigned>(std::min((work+BINARY_BLOCK_SIZE-1)/BINARY_BLOCK_SIZE, static_cast<mag_i64_t>(std::numeric_limits<mag_i32_t>::max())));
    if (vec) lerp_contig_kernel<T, I, ScalarW, true><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(static_cast<I>(numel), pr, ps, pe, pw);
    else lerp_contig_kernel<T, I, ScalarW, false><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(static_cast<I>(numel), pr, ps, pe, pw);
  }

  template <typename T, typename I>
  static void launch_lerp_indexed(mag_tensor_t *r, const mag_tensor_t *s, const mag_tensor_t *e, const mag_tensor_t *w, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    auto *pr = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *ps = reinterpret_cast<const T *>(mag_tensor_data_ptr(s));
    const auto *pe = reinterpret_cast<const T *>(mag_tensor_data_ptr(e));
    const auto *pw = reinterpret_cast<const T *>(mag_tensor_data_ptr(w));
    if (std::array<const mag_tensor_t *, 4> all {r, s, e, w}; mag_all_shapes_equal_and_contig(all.data(), all.size())) {
      launch_lerp_contig<T, I, false>(numel, pr, ps, pe, pw, stream);
    } else if (std::array<const mag_tensor_t *, 3> rse {r, s, e}; mag_tensor_numel(w) == 1 && mag_all_shapes_equal_and_contig(rse.data(), rse.size())) {
      launch_lerp_contig<T, I, true>(numel, pr, ps, pe, pw, stream);
    } else {
      auto blocks = static_cast<unsigned>(std::min((numel+BINARY_BLOCK_SIZE-1)/BINARY_BLOCK_SIZE, static_cast<mag_i64_t>(std::numeric_limits<mag_i32_t>::max())));
      lerp_strided_kernel<T, I><<<blocks, BINARY_BLOCK_SIZE, 0, stream>>>(
        static_cast<I>(numel), pr, ps, pe, pw,
        coords_iter<I>{r}, coords_iter<I>{s}, coords_iter<I>{e}, coords_iter<I>{w}
      );
    }
  }

  template <typename T>
  static void launch_lerp(mag_tensor_t *r, const mag_tensor_t *s, const mag_tensor_t *e, const mag_tensor_t *w, cudaStream_t stream) {
    if (mag_likely(can_all_use_i32_indexes(r, s, e, w))) launch_lerp_indexed<T, mag_i32_t>(r, s, e, w, stream);
    else launch_lerp_indexed<T, mag_i64_t>(r, s, e, w, stream);
  }

  mag_status_t binary_op_lerp(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *s = cmd.in[0];
    const mag_tensor_t *e = cmd.in[1];
    const mag_tensor_t *w = cmd.in[2];
    mag_assert2(r->meta.dtype == s->meta.dtype && r->meta.dtype == e->meta.dtype && r->meta.dtype == w->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_lerp<mag_f32_t>(r, s, e, w, stream); break;
      case MAG_DTYPE_FLOAT16: launch_lerp<half>(r, s, e, w, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_lerp<__nv_bfloat16>(r, s, e, w, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_lerp<__nv_fp8_e4m3>(r, s, e, w, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: lerp: unsupported dtype %s.", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t binary_op_add(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_numeric<op_add>(err, cmd, stream); }
  mag_status_t binary_op_sub(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_numeric<op_sub>(err, cmd, stream); }
  mag_status_t binary_op_mul(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_numeric<op_mul>(err, cmd, stream); }
  mag_status_t binary_op_div(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_numeric<op_div>(err, cmd, stream); }
  mag_status_t binary_op_floordiv(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_numeric<op_floordiv>(err, cmd, stream); }
  mag_status_t binary_op_mod(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_numeric<op_mod>(err, cmd, stream); }
  mag_status_t binary_op_pow(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_numeric<op_pow>(err, cmd, stream); }
  mag_status_t binary_op_swiglu(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_float<op_swiglu>(err, cmd, stream); }
  mag_status_t binary_op_min(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    if (cmd.out[0]->meta.dtype == MAG_DTYPE_BOOLEAN) return impl_binary_op_logical<op_min>(err, cmd, stream); /* bool: same as uint8 */
    return impl_binary_op_numeric<op_min>(err, cmd, stream);
  }
  mag_status_t binary_op_max(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    if (cmd.out[0]->meta.dtype == MAG_DTYPE_BOOLEAN) return impl_binary_op_logical<op_max>(err, cmd, stream);
    return impl_binary_op_numeric<op_max>(err, cmd, stream);
  }
  mag_status_t binary_op_and(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_logical<op_and>(err, cmd, stream); }
  mag_status_t binary_op_or(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream)  { return impl_binary_op_logical<op_or>(err, cmd, stream); }
  mag_status_t binary_op_xor(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_logical<op_xor>(err, cmd, stream); }
  mag_status_t binary_op_shl(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_logical<op_shl>(err, cmd, stream); }
  mag_status_t binary_op_shr(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_logical<op_shr>(err, cmd, stream); }
  mag_status_t binary_op_eq(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_cmp<op_eq>(err, cmd, stream); }
  mag_status_t binary_op_ne(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_cmp<op_ne>(err, cmd, stream); }
  mag_status_t binary_op_le(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_cmp<op_le>(err, cmd, stream); }
  mag_status_t binary_op_ge(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_cmp<op_ge>(err, cmd, stream); }
  mag_status_t binary_op_lt(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_cmp<op_lt>(err, cmd, stream); }
  mag_status_t binary_op_gt(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_binary_op_cmp<op_gt>(err, cmd, stream); }
}
