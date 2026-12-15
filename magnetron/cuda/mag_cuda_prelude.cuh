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

#pragma once

#include <atomic>
#include <initializer_list>
#include <type_traits>
#include <stdexcept>
#include <string>

#include <core/mag_backend.h>
#include <core/mag_context.h>
#include <core/mag_tensor.h>
#include <core/mag_iter.h>
#include <core/mag_math.h>

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "mag_cuda_device.cuh"

extern "C" {
  mag_backend_decl_interface();
}

namespace mag {
  constexpr mag_u32_t MAG_CUDA_BACKEND_VERSION = mag_ver_encode(0, 1, 0);

#define mag_cu_check(E, expr, msg) \
  do { \
    CUresult ___res___ = (expr); \
    if (mag_unlikely(___res___ != CUDA_SUCCESS)) { \
      const char *___err___ = nullptr; \
      cuGetErrorString(___res___, &___err___); \
      return mag_set_error((E), MAG_ERR_BACKEND, \
        "cuda error in " #expr ": %s: %s", \
        (msg), ___err___ ? ___err___ : "unknown error"); \
    } \
  } while (0)

  #define mag_cu_rt_check(E, expr, msg) \
    do { \
      cudaError_t ___res___ = (expr); \
      if (mag_unlikely(___res___ != cudaSuccess)) \
        return mag_set_error((E), MAG_ERR_BACKEND, "cuda error in: " #expr ": %s: %s", (msg), cudaGetErrorString(___res___)); \
    } while (0)

  inline std::atomic_uint64_t global_seed = 0;
  inline std::atomic_uint64_t global_subseq = 0;
  inline std::atomic_bool global_async_alloc = false;

  [[nodiscard]] inline cudaError_t stream_alloc(void **p, size_t size, cudaStream_t stream) {
    if (global_async_alloc.load(std::memory_order_relaxed))
      return cudaMallocAsync(p, size, stream);
    return cudaMalloc(p, size);
  }

  [[nodiscard]] inline cudaError_t stream_free(void *p, cudaStream_t stream) {
    if (global_async_alloc.load(std::memory_order_relaxed))
      return cudaFreeAsync(p, stream);
    return cudaFree(p);
  }

  [[nodiscard]] inline mag_iter_t make_iter(const mag_tensor_t *r, std::initializer_list<const mag_tensor_t *> ins = {}) {
    const mag_coords_t *cins[MAG_ITER_MAX_OPS-1] {};
    mag_i32_t nin = 0;
    mag_assert2(ins.size() < MAG_ITER_MAX_OPS);
    for (const mag_tensor_t *t : ins) cins[nin++] = &t->meta.coords;
    mag_iter_t it;
    bool ok = mag_iter_init(&it, &r->meta.coords, cins, nin);
    mag_assert(ok, "cuda: inputs can't be broadcast to the output shape");
    return it;
  }

  [[nodiscard]] inline mag_iter_t make_iter_unordered(const mag_tensor_t *r, std::initializer_list<const mag_tensor_t *> ins = {}) {
    mag_iter_t it = make_iter(r, ins);
    mag_iter_reorder_dims(&it);
    return it;
  }

  template <typename I>
  __device__ __forceinline__ void iter_offsets(const mag_iter_t &it, mag_i32_t nops, I i, I *off) {
    static_assert(std::is_same_v<I, mag_i32_t> || std::is_same_v<I, mag_i64_t>, "index type must be mag_i32_t or mag_i64_t");
    if constexpr (std::is_same_v<I, mag_i32_t>) mag_iter_offsets_i32(&it, nops, i, off);
    else mag_iter_offsets(&it, nops, i, off);
  }

  /* Offset of the single operand of a one-operand plan (make_iter(t)). */
  template <typename I>
  [[nodiscard]] __device__ __forceinline__ I iter_offset(const mag_iter_t &it, I i) {
    I off[1];
    iter_offsets<I>(it, 1, i, off);
    return off[0];
  }

  [[nodiscard]] extern bool can_use_i32_indexes(const mag_tensor_t *tensor) noexcept;

  template <typename... Ts>
  [[nodiscard]] inline bool can_all_use_i32_indexes(Ts... tensors) noexcept {
    return (can_use_i32_indexes(tensors) && ...);
  }

  template <typename T>
  [[nodiscard]] __host__ __device__ __forceinline__ static constexpr T unpack_scalar(mag_scalar_t scalar) noexcept {
    switch (scalar.type) {
      case MAG_SCALAR_TYPE_F64:
        if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) return static_cast<T>(mag_sat_cvt_f642i64(scalar.value.float64));
        else if constexpr (std::is_integral_v<T>) return static_cast<T>(mag_sat_cvt_f642u64(scalar.value.float64));
        else return static_cast<T>(scalar.value.float64);
      case MAG_SCALAR_TYPE_I64: return static_cast<T>(scalar.value.int64);
      default:
      case MAG_SCALAR_TYPE_U64: return static_cast<T>(scalar.value.uint64);
    }
  }
}
