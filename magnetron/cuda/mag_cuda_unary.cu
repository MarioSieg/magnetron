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

#include "mag_cuda_unary.cuh"

#include <array>

namespace mag {
  struct cast_bool_t {};

  template <typename Dst>
  using cast_storage_t = std::conditional_t<std::is_same_v<Dst, cast_bool_t>, mag_u8_t, Dst>;

  template <typename Src, typename Dst>
  [[nodiscard]] __device__ __forceinline__ cast_storage_t<Dst> cast_one(Src v) {
    if constexpr (std::is_same_v<Dst, cast_bool_t>) {
      if constexpr (std::is_integral_v<Src>) return static_cast<mag_u8_t>(v != 0);
      else return static_cast<mag_u8_t>(static_cast<mag_f32_t>(v) != 0.f);
    } else if constexpr (std::is_integral_v<Src> && !std::is_integral_v<Dst> && !std::is_same_v<Dst, mag_f32_t>) {
      return static_cast<Dst>(static_cast<mag_f32_t>(v));
    } else {
      return static_cast<Dst>(v);
    }
  }

  template <typename Src, typename Dst, typename I, const bool C>
  __global__ static void cast_kernel(I numel, cast_storage_t<Dst> *__restrict__ o, const Src *__restrict__ x, [[maybe_unused]] coords_iter<I> rc, [[maybe_unused]] coords_iter<I> xc) {
    I i = static_cast<I>(blockDim.x)*static_cast<I>(blockIdx.x) + static_cast<I>(threadIdx.x);
    if constexpr (C) {
      if (i >= numel) return;
      o[i] = cast_one<Src, Dst>(x[i]);
    } else {
      I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
      for (; i < numel; i += step)
        o[rc(i)] = cast_one<Src, Dst>(x[xc(i)]);
    }
  }

  template <typename Src, typename Dst, typename I>
  static void launch_cast_indexed(mag_tensor_t *r, const mag_tensor_t *x, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    auto blocks = static_cast<unsigned>(std::min((numel+UNARY_BLOCK_SIZE-1)/UNARY_BLOCK_SIZE, static_cast<mag_i64_t>(std::numeric_limits<mag_i32_t>::max())));
    auto *pr = reinterpret_cast<cast_storage_t<Dst> *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const Src *>(mag_tensor_data_ptr(x));
    if (std::array<const mag_tensor_t *, 2> tensors {r, x}; mag_all_shapes_equal_and_contig(tensors.data(), tensors.size())) {
      cast_kernel<Src, Dst, I, true><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(static_cast<I>(numel), pr, px, {}, {});
    } else {
      coords_iter<I> rc {r};
      coords_iter<I> xc {x};
      cast_kernel<Src, Dst, I, false><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(static_cast<I>(numel), pr, px, rc, xc);
    }
  }

  template <typename Src, typename Dst>
  static void mag_cast_launcher(mag_tensor_t *r, const mag_tensor_t *x, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    if (mag_unlikely(numel <= 0)) return;
    if (mag_likely(can_all_use_i32_indexes(r, x))) {
      launch_cast_indexed<Src, Dst, mag_i32_t>(r, x, stream);
    } else {
      launch_cast_indexed<Src, Dst, mag_i64_t>(r, x, stream);
    }
  }

  mag_status_t unary_op_cast(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    using cast_fn = void (mag_tensor_t *, const mag_tensor_t *, cudaStream_t);
    static constexpr void (*const cast_table_2D[MAG_DTYPE__NUM][MAG_DTYPE__NUM])(mag_tensor_t *, const mag_tensor_t *, cudaStream_t) = {
      [MAG_DTYPE_FLOAT32] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_f32_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_f32_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_f32_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_f32_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_f32_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_f32_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_f32_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_f32_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_f32_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_f32_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_f32_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_f32_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_f32_t, mag_i64_t>,
      },
      [MAG_DTYPE_FLOAT16] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<half, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<half, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<half, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<half, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<half, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<half, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<half, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<half, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<half, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<half, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<half, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<half, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<half, mag_i64_t>,
      },
      [MAG_DTYPE_BFLOAT16] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<__nv_bfloat16, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<__nv_bfloat16, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<__nv_bfloat16, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<__nv_bfloat16, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<__nv_bfloat16, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<__nv_bfloat16, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<__nv_bfloat16, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<__nv_bfloat16, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<__nv_bfloat16, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<__nv_bfloat16, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<__nv_bfloat16, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<__nv_bfloat16, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<__nv_bfloat16, mag_i64_t>,
      },
      [MAG_DTYPE_FLOAT8_E4M3FN] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<__nv_fp8_e4m3, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<__nv_fp8_e4m3, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<__nv_fp8_e4m3, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<__nv_fp8_e4m3, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<__nv_fp8_e4m3, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<__nv_fp8_e4m3, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<__nv_fp8_e4m3, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<__nv_fp8_e4m3, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<__nv_fp8_e4m3, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<__nv_fp8_e4m3, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<__nv_fp8_e4m3, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<__nv_fp8_e4m3, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<__nv_fp8_e4m3, mag_i64_t>,
      },
      [MAG_DTYPE_BOOLEAN] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_u8_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_u8_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_u8_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_u8_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_u8_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_u8_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_u8_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_u8_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_u8_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_u8_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_u8_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_u8_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_u8_t, mag_i64_t>,
      },
      [MAG_DTYPE_UINT8] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_u8_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_u8_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_u8_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_u8_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_u8_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_u8_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_u8_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_u8_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_u8_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_u8_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_u8_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_u8_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_u8_t, mag_i64_t>,
      },
      [MAG_DTYPE_INT8] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_i8_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_i8_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_i8_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_i8_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_i8_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_i8_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_i8_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_i8_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_i8_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_i8_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_i8_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_i8_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_i8_t, mag_i64_t>,
      },
      [MAG_DTYPE_UINT16] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_u16_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_u16_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_u16_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_u16_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_u16_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_u16_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_u16_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_u16_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_u16_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_u16_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_u16_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_u16_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_u16_t, mag_i64_t>,
      },
      [MAG_DTYPE_INT16] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_i16_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_i16_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_i16_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_i16_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_i16_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_i16_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_i16_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_i16_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_i16_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_i16_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_i16_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_i16_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_i16_t, mag_i64_t>,
      },
      [MAG_DTYPE_UINT32] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_u32_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_u32_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_u32_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_u32_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_u32_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_u32_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_u32_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_u32_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_u32_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_u32_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_u32_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_u32_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_u32_t, mag_i64_t>,
      },
      [MAG_DTYPE_INT32] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_i32_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_i32_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_i32_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_i32_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_i32_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_i32_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_i32_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_i32_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_i32_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_i32_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_i32_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_i32_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_i32_t, mag_i64_t>,
      },
      [MAG_DTYPE_UINT64] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_u64_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_u64_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_u64_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_u64_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_u64_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_u64_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_u64_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_u64_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_u64_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_u64_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_u64_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_u64_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_u64_t, mag_i64_t>,
      },
      [MAG_DTYPE_INT64] = {
        [MAG_DTYPE_FLOAT32] = &mag_cast_launcher<mag_i64_t, mag_f32_t>,
        [MAG_DTYPE_FLOAT16] = &mag_cast_launcher<mag_i64_t, half>,
        [MAG_DTYPE_BFLOAT16] = &mag_cast_launcher<mag_i64_t, __nv_bfloat16>,
        [MAG_DTYPE_FLOAT8_E4M3FN] = &mag_cast_launcher<mag_i64_t, __nv_fp8_e4m3>,
        [MAG_DTYPE_BOOLEAN] = &mag_cast_launcher<mag_i64_t, cast_bool_t>,
        [MAG_DTYPE_UINT8] = &mag_cast_launcher<mag_i64_t, mag_u8_t>,
        [MAG_DTYPE_INT8] = &mag_cast_launcher<mag_i64_t, mag_i8_t>,
        [MAG_DTYPE_UINT16] = &mag_cast_launcher<mag_i64_t, mag_u16_t>,
        [MAG_DTYPE_INT16] = &mag_cast_launcher<mag_i64_t, mag_i16_t>,
        [MAG_DTYPE_UINT32] = &mag_cast_launcher<mag_i64_t, mag_u32_t>,
        [MAG_DTYPE_INT32] = &mag_cast_launcher<mag_i64_t, mag_i32_t>,
        [MAG_DTYPE_UINT64] = &mag_cast_launcher<mag_i64_t, mag_u64_t>,
        [MAG_DTYPE_INT64] = &mag_cast_launcher<mag_i64_t, mag_i64_t>,
      },
    };
    static_assert(std::size(cast_table_2D) == static_cast<size_t>(MAG_DTYPE__NUM));
    static_assert([]() -> bool {
      for (auto *fn : cast_table_2D) if (!fn) return false;
      return true;
    }());
    mag_dtype_t src = x->meta.dtype;
    mag_dtype_t dst = r->meta.dtype;
    cast_fn *kernel = cast_table_2D[src][dst];
    if (!kernel) return mag_set_error(err, MAG_ERR_KERNEL, "cuda: no kernel found for type cast: %s -> %s", mag_type_trait(src)->name, mag_type_trait(dst)->name);
    (*kernel)(r, x, stream);
    return MAG_OK;
  }

  template <typename T, typename I>
  __global__ static void clone_strided_kernel(I n, T *o, const T *x, coords_iter<I> rc, coords_iter<I> xc) {
    I i = static_cast<I>(blockIdx.x)*static_cast<I>(blockDim.x) + static_cast<I>(threadIdx.x);
    I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
    for (; i < n; i += step)
      o[rc(i)] = x[xc(i)];
  }

  template <typename T, typename I>
  static void launch_clone_indexed(mag_tensor_t *r, const mag_tensor_t *x, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    auto *pr = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    if (std::array<const mag_tensor_t *, 2> tensors {r, x}; mag_all_shapes_equal_and_contig(tensors.data(), tensors.size())) { // TODO: Can be relaxed to non-shape
      cudaMemcpyAsync(pr, px, numel*sizeof(T), cudaMemcpyDeviceToDevice, stream);
      return;
    }
    auto blocks = static_cast<unsigned>(std::min((numel+UNARY_BLOCK_SIZE-1)/UNARY_BLOCK_SIZE, static_cast<mag_i64_t>(std::numeric_limits<mag_i32_t>::max())));
    coords_iter<I> rc {r};
    coords_iter<I> xc {x};
    clone_strided_kernel<T, I><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(static_cast<I>(numel), pr, px, rc, xc);
  }

  template <typename T>
  static void launch_clone(mag_tensor_t *r, const mag_tensor_t *x, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    if (mag_unlikely(numel <= 0)) return;
    if (mag_likely(can_all_use_i32_indexes(r, x))) { /* Counting elements is not enough: a view's strides can outrun its numel. */
      launch_clone_indexed<T, mag_i32_t>(r, x, stream);
    } else {
      launch_clone_indexed<T, mag_i64_t>(r, x, stream);
    }
  }

  mag_status_t unary_op_clone(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    mag_assert2(r->meta.dtype == x->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_clone<mag_f32_t>(r, x, stream); break;
      case MAG_DTYPE_FLOAT16: launch_clone<half>(r, x, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_clone<__nv_bfloat16>(r, x, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_clone<__nv_fp8_e4m3>(r, x, stream); break;
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_clone<mag_u8_t>(r, x, stream); break;
      case MAG_DTYPE_INT8: launch_clone<mag_i8_t>(r, x, stream); break;
      case MAG_DTYPE_UINT16: launch_clone<mag_u16_t>(r, x, stream); break;
      case MAG_DTYPE_INT16: launch_clone<mag_i16_t>(r, x, stream); break;
      case MAG_DTYPE_UINT32: launch_clone<mag_u32_t>(r, x, stream); break;
      case MAG_DTYPE_INT32: launch_clone<mag_i32_t>(r, x, stream); break;
      case MAG_DTYPE_UINT64: launch_clone<mag_u64_t>(r, x, stream); break;
      case MAG_DTYPE_INT64: launch_clone<mag_i64_t>(r, x, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported dtype for unary op.");
    }
    return MAG_OK;
  }

  constexpr mag_f32_t INVSQRT2 = 0.707106781186547524400844362104849039284835937f /* 1/√2 */;
  constexpr mag_f32_t SQRT2OVERPI = 0.797884560802865355879892119868763736951717263f;
  constexpr mag_f32_t GELU_COEFF = 0.044715f;

  template <typename T>
  struct op_abs {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(fabsf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_abs_int {
    static_assert(std::is_integral_v<T>);
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      using U = std::make_unsigned_t<T>;
      return x < T(0) ? static_cast<Out>(U(0) - static_cast<U>(x)) : x; /* Wraps (INT_MIN stays INT_MIN), no signed overflow */
    }
  };

  template <typename T>
  struct op_sgn {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return xf32 > 0.f ? static_cast<Out>(1.f) : xf32 < 0.f ? static_cast<Out>(-1.f) : static_cast<Out>(0.f);
    }
  };

  template <typename T>
  struct op_sgn_int {
    static_assert(std::is_integral_v<T>);
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      if constexpr (std::is_unsigned_v<T>) return static_cast<Out>(x != 0);
      else return static_cast<Out>((x > 0) - (x < 0));
    }
  };

  template <typename T>
  struct op_neg_int {
    static_assert(std::is_integral_v<T>);
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      using U = std::make_unsigned_t<T>;
      return static_cast<Out>(U(0) - static_cast<U>(x));
    }
  };

  template <typename T>
  struct op_sqr_int {
    static_assert(std::is_integral_v<T>);
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      using U = std::conditional_t<sizeof(T) < sizeof(mag_u32_t), mag_u32_t, std::make_unsigned_t<T>>;
      return static_cast<Out>(static_cast<U>(x)*static_cast<U>(x));
    }
  };

  template <typename T>
  struct op_neg {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(-static_cast<mag_f32_t>(x));
    }
  };

  template <typename T>
  struct op_not {
    static_assert(std::is_integral_v<T>);
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return ~x;
    }
  };

  template <typename T>
  struct op_not_bool {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(!x);
    }
  };

  template <typename T>
  struct op_log {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(__logf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_log10 {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(__log10f(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_log1p {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(log1pf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_log2 {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(log2f(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_sqr {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return static_cast<Out>(xf32*xf32);
    }
  };

  template <typename T>
  struct op_rcp {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(1.f/static_cast<mag_f32_t>(x));
    }
  };

  template <typename T>
  struct op_sqrt {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(sqrtf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_rsqrt {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(1.f/sqrtf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_sin {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(__sinf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_cos {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(__cosf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_tan {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(tanf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_asin {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(asinf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_acos {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(acosf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_atan {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(atanf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_sinh {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(sinhf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_cosh {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(coshf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_tanh {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(tanhf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_asinh {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(asinhf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_acosh {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(acoshf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_atanh {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(atanhf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_step {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<mag_f32_t>(x) > .0f ? static_cast<Out>(1.f) : static_cast<Out>(.0f);
    }
  };

  template <typename T>
  struct op_erf {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(erff(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_erfc {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(erfcf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_exp {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(__expf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_exp2 {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(exp2f(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_expm1 {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(expm1f(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_floor {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(floorf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_ceil {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(ceilf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_round {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(rintf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_trunc {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(truncf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_softmax {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      return static_cast<Out>(__expf(static_cast<mag_f32_t>(x)));
    }
  };

  template <typename T>
  struct op_sigmoid {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return static_cast<Out>(1.f/(1.f + __expf(-xf32)));
    }
  };

  template <typename T>
  struct op_hard_sigmoid {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      mag_f32_t y = (static_cast<mag_f32_t>(x) + 3.f)/6.f;
      return static_cast<Out>(y < 0.f ? 0.f : y > 1.f ? 1.f : y);
    }
  };

  template <typename T>
  struct op_silu {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return static_cast<Out>(xf32*(1.f/(1.f + __expf(-xf32))));
    }
  };

  template <typename T>
  struct op_softplus {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return static_cast<Out>((xf32 > 0.f ? xf32 : 0.f) + log1pf(__expf(-fabsf(xf32))));
    }
  };

  template <typename T>
  struct op_relu {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return static_cast<Out>(xf32 < 0.f ? 0.f : xf32);
    }
  };

  template <typename T>
  struct op_gelu {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return static_cast<Out>(.5f*xf32*(1.f+erff(xf32*INVSQRT2)));
    }
  };

  template <typename T>
  struct op_gelu_approx {
    using In = T;
    using Out = T;
    [[nodiscard]] __device__ __forceinline__ Out operator()(In x) const {
      auto xf32 = static_cast<mag_f32_t>(x);
      return static_cast<Out>(.5f*xf32*(1.f + __tanhf(SQRT2OVERPI*(xf32 + GELU_COEFF*xf32*xf32*xf32))));
    }
  };

  template <typename Op, typename I, const bool Contig>
  __global__ static void unary_op_kernel(
    Op op,
    I n,
    typename Op::Out *r,
    const typename Op::In *x,
    [[maybe_unused]] coords_iter<I> rc,
    [[maybe_unused]] coords_iter<I> xc
  ) {
    I i = static_cast<I>(blockDim.x)*static_cast<I>(blockIdx.x) + static_cast<I>(threadIdx.x);
    if constexpr (Contig) {
      if (i >= n) return;
      r[i] = static_cast<typename Op::Out>(op(static_cast<typename Op::In>(x[i])));
    } else {
      I step = static_cast<I>(blockDim.x)*static_cast<I>(gridDim.x);
      for (; i < n; i += step)
        r[rc(i)] = op(x[rc.broadcast(xc, i)]);
    }
  }

  template <typename Op>
  static void launch_unary_op(mag_tensor_t *r, const mag_tensor_t *x, cudaStream_t stream) {
    mag_i64_t numel = mag_tensor_numel(r);
    auto blocks = static_cast<unsigned>(std::min((numel+UNARY_BLOCK_SIZE-1)/UNARY_BLOCK_SIZE, static_cast<mag_i64_t>(std::numeric_limits<mag_i32_t>::max())));
    auto *pr = reinterpret_cast<typename Op::Out *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const typename Op::In *>(mag_tensor_data_ptr(x));
    if (std::array<const mag_tensor_t *, 2> tensors {r, x}; mag_all_shapes_equal_and_contig(tensors.data(), tensors.size())) {
      unary_op_kernel<Op, mag_i64_t, true><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(Op{}, numel, pr, px, {}, {});
    } else {
      coords_iter<mag_i64_t> rc {r};
      coords_iter<mag_i64_t> xc {x};
      unary_op_kernel<Op, mag_i64_t, false><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(Op{}, numel, pr, px, rc, xc);
    }
  }

  template <template <typename> typename Op>
  static mag_status_t impl_unary_op_fp(mag_error_t *err, mag_tensor_t *r, mag_tensor_t *x, cudaStream_t stream) {
    mag_assert2(r->meta.dtype == x->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_unary_op<Op<mag_f32_t>>(r, x, stream); break;
      case MAG_DTYPE_FLOAT16: launch_unary_op<Op<half>>(r, x, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_unary_op<Op<__nv_bfloat16>>(r, x, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_unary_op<Op<__nv_fp8_e4m3>>(r, x, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in unary operation: %s", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  template <template <typename> typename Op>
  static mag_status_t impl_unary_op_int(mag_error_t *err, mag_tensor_t *r, mag_tensor_t *x, cudaStream_t stream) {
    mag_assert2(r->meta.dtype == x->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_BOOLEAN:
      case MAG_DTYPE_UINT8: launch_unary_op<Op<mag_u8_t>>(r, x, stream); break;
      case MAG_DTYPE_INT8: launch_unary_op<Op<mag_i8_t>>(r, x, stream); break;
      case MAG_DTYPE_UINT16: launch_unary_op<Op<mag_u16_t>>(r, x, stream); break;
      case MAG_DTYPE_INT16: launch_unary_op<Op<mag_i16_t>>(r, x, stream); break;
      case MAG_DTYPE_UINT32: launch_unary_op<Op<mag_u32_t>>(r, x, stream); break;
      case MAG_DTYPE_INT32: launch_unary_op<Op<mag_i32_t>>(r, x, stream); break;
      case MAG_DTYPE_UINT64: launch_unary_op<Op<mag_u64_t>>(r, x, stream); break;
      case MAG_DTYPE_INT64: launch_unary_op<Op<mag_i64_t>>(r, x, stream); break;
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported data type in unary operation: %s", mag_type_trait(r->meta.dtype)->name);
    }
    return MAG_OK;
  }

  mag_status_t unary_op_abs(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    mag_tensor_t *x = cmd.in[0];
    if (mag_type_category_is_integral(r->meta.dtype)) return impl_unary_op_int<op_abs_int>(err, r, x, stream);
    else return impl_unary_op_fp<op_abs>(err, r, x, stream);
  }
  mag_status_t unary_op_sgn(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    if (mag_type_category_is_integral(cmd.out[0]->meta.dtype)) return impl_unary_op_int<op_sgn_int>(err, cmd.out[0], cmd.in[0], stream);
    return impl_unary_op_fp<op_sgn>(err, cmd.out[0], cmd.in[0], stream);
  }
  mag_status_t unary_op_neg(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    if (mag_type_category_is_integral(cmd.out[0]->meta.dtype)) return impl_unary_op_int<op_neg_int>(err, cmd.out[0], cmd.in[0], stream);
    return impl_unary_op_fp<op_neg>(err, cmd.out[0], cmd.in[0], stream);
  }
  mag_status_t unary_op_not(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    mag_tensor_t *x = cmd.in[0];
    if (r->meta.dtype == MAG_DTYPE_BOOLEAN) return impl_unary_op_int<op_not_bool>(err, r, x, stream);
    return impl_unary_op_int<op_not>(err, r, x, stream);
  }
  mag_status_t unary_op_log(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_log>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_log10(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_log10>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_log1p(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_log1p>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_log2(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_log2>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_sqr(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    if (mag_type_category_is_integral(cmd.out[0]->meta.dtype)) return impl_unary_op_int<op_sqr_int>(err, cmd.out[0], cmd.in[0], stream);
    return impl_unary_op_fp<op_sqr>(err, cmd.out[0], cmd.in[0], stream);
  }
  mag_status_t unary_op_rcp(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_rcp>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_sqrt(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_sqrt>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_rsqrt(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_rsqrt>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_sin(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_sin>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_cos(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_cos>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_tan(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_tan>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_asin(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_asin>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_acos(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_acos>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_atan(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_atan>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_sinh(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_sinh>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_cosh(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_cosh>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_tanh(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_tanh>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_asinh(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_asinh>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_acosh(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_acosh>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_atanh(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_atanh>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_step(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_step>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_erf(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_erf>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_erfc(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_erfc>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_exp(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_exp>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_exp2(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_exp2>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_expm1(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_expm1>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_floor(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_floor>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_ceil(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_ceil>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_round(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_round>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_trunc(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_trunc>(err, cmd.out[0], cmd.in[0], stream); }

  static constexpr unsigned SOFTMAX_WARP_ROW_MAX = 256;

  __device__ __forceinline__ static mag_f32_t softmax_warp_max(mag_f32_t v) {
    #pragma unroll
    for (mag_i32_t o=16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
  }

  __device__ __forceinline__ static mag_f32_t softmax_warp_sum(mag_f32_t v) {
    #pragma unroll
    for (mag_i32_t o=16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
  }

  template <typename T>
  __global__ static void softmax_warp_kernel(mag_i64_t rows, mag_i64_t last_dim, T *__restrict__ r, const T *__restrict__ x) {
    static constexpr mag_i32_t PER_LANE = SOFTMAX_WARP_ROW_MAX/32;
    mag_i32_t lane = static_cast<mag_i32_t>(threadIdx.x & 31);
    mag_i64_t row = static_cast<mag_i64_t>(blockIdx.x)*(blockDim.x>>5) + (threadIdx.x>>5);
    if (row >= rows) return;
    const T *row_in = x + row*last_dim;
    T *row_out = r + row*last_dim;
    mag_f32_t v[PER_LANE];
    mag_f32_t maxv = -INFINITY;
    #pragma unroll
    for (mag_i32_t j=0; j < PER_LANE; ++j) {
      mag_i64_t i = lane + (j<<5);
      v[j] = i < last_dim ? static_cast<mag_f32_t>(row_in[i]) : -INFINITY;
      maxv = fmaxf(maxv, v[j]);
    }
    maxv = softmax_warp_max(maxv);
    mag_f32_t sum = 0.f;
    #pragma unroll
    for (mag_i32_t j=0; j < PER_LANE; ++j) {
      v[j] = lane + (j<<5) < last_dim ? __expf(v[j] - maxv) : 0.f;
      sum += v[j];
    }
    mag_f32_t inv = 1.f/softmax_warp_sum(sum);
    #pragma unroll
    for (mag_i32_t j=0; j < PER_LANE; ++j) {
      mag_i64_t i = lane + (j<<5);
      if (i < last_dim) row_out[i] = static_cast<T>(v[j]*inv);
    }
  }

  template <bool MAX>
  __device__ __forceinline__ static mag_f32_t softmax_block_reduce(mag_f32_t v, mag_f32_t *smem) {
    mag_i32_t lane = static_cast<mag_i32_t>(threadIdx.x & 31);
    mag_i32_t warp = static_cast<mag_i32_t>(threadIdx.x >> 5);
    mag_i32_t nwarps = static_cast<mag_i32_t>(blockDim.x >> 5);
    v = MAX ? softmax_warp_max(v) : softmax_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    v = lane < nwarps ? smem[lane] : (MAX ? -INFINITY : 0.f);
    v = MAX ? softmax_warp_max(v) : softmax_warp_sum(v);
    __syncthreads();
    return v;
  }

  template <typename T>
  __global__ static void softmax_block_kernel(mag_i64_t last_dim, T *__restrict__ r, const T *__restrict__ x) {
    __shared__ mag_f32_t smem[32];
    mag_i64_t row = blockIdx.x;
    const T *row_in = x + row*last_dim;
    T *row_out = r + row*last_dim;
    mag_f32_t maxv = -INFINITY;
    for (mag_i64_t i=threadIdx.x; i < last_dim; i += blockDim.x)
      maxv = fmaxf(maxv, static_cast<mag_f32_t>(row_in[i]));
    maxv = softmax_block_reduce<true>(maxv, smem);
    mag_f32_t sum = 0.f;
    for (mag_i64_t i=threadIdx.x; i < last_dim; i += blockDim.x)
      sum += __expf(static_cast<mag_f32_t>(row_in[i]) - maxv);
    mag_f32_t inv = 1.f/softmax_block_reduce<false>(sum, smem);
    for (mag_i64_t i=threadIdx.x; i < last_dim; i += blockDim.x)
      row_out[i] = static_cast<T>(__expf(static_cast<mag_f32_t>(row_in[i]) - maxv)*inv);
  }

  template <typename T>
  __global__ static void softmax_scalar_kernel(T *__restrict__ r) {
    r[0] = static_cast<T>(1.f);
  }

  template <typename T>
  static void launch_softmax(mag_tensor_t *r, const mag_tensor_t *x, cudaStream_t stream) {
    mag_i64_t rank = mag_tensor_rank(r);
    mag_i64_t numel = mag_tensor_numel(r);
    if (mag_unlikely(numel <= 0)) return;
    auto *pr = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *px = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    if (rank == 0) {
      softmax_scalar_kernel<T><<<1, 1, 0, stream>>>(pr);
      return;
    }
    mag_i64_t last_dim = r->meta.coords.shape[rank-1];
    mag_i64_t rows = numel/last_dim;
    if (last_dim <= SOFTMAX_WARP_ROW_MAX) {
      static constexpr mag_i64_t ROWS_PER_BLOCK = UNARY_BLOCK_SIZE/32;
      auto blocks = static_cast<unsigned>((rows + ROWS_PER_BLOCK-1)/ROWS_PER_BLOCK);
      softmax_warp_kernel<T><<<blocks, UNARY_BLOCK_SIZE, 0, stream>>>(rows, last_dim, pr, px);
    } else {
      unsigned threads = last_dim >= 2048 ? 512 : 256;
      softmax_block_kernel<T><<<static_cast<unsigned>(rows), threads, 0, stream>>>(last_dim, pr, px);
    }
  }

  static mag_status_t impl_softmax_op(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    mag_tensor_t *x = cmd.in[0];
    mag_assert2(mag_tensor_is_contiguous(r));
    if (mag_status_t stat = mag_contiguous(err, &x, x); mag_iserr(stat)) return stat;
    mag_assert2(r->meta.dtype == x->meta.dtype);
    switch (r->meta.dtype) {
      case MAG_DTYPE_FLOAT32: launch_softmax<mag_f32_t>(r, x, stream); break;
      case MAG_DTYPE_FLOAT16: launch_softmax<half>(r, x, stream); break;
      case MAG_DTYPE_BFLOAT16: launch_softmax<__nv_bfloat16>(r, x, stream); break;
      case MAG_DTYPE_FLOAT8_E4M3FN: launch_softmax<__nv_fp8_e4m3>(r, x, stream); break;
      default:
        mag_tensor_decref(x);
        return mag_set_error(err, MAG_ERR_KERNEL, "cuda: unsupported dtype for softmax.");
    }
    mag_tensor_decref(x);
    return MAG_OK;
  }

  mag_status_t unary_op_softmax(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_softmax_op(err, cmd, stream); }
  mag_status_t unary_op_sigmoid(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_sigmoid>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_hard_sigmoid(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_hard_sigmoid>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_silu(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_silu>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_softplus(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_softplus>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_relu(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_relu>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_gelu(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_gelu>(err, cmd.out[0], cmd.in[0], stream); }
  mag_status_t unary_op_gelu_approx(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) { return impl_unary_op_fp<op_gelu_approx>(err, cmd.out[0], cmd.in[0], stream); }
}
