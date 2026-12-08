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

#include "mag_cuda_storage.cuh"

namespace mag {
  mag_status_t alloc_storage_buffer(
    mag_error_t *err,
    mag_device_t *dvc,
    mag_storage_buffer_t **out,
    size_t size
  ) {
    mag_context_t *ctx = dvc->ctx;
    uintptr_t base;
    mag_i32_t ordinal = static_cast<mag_i32_t>(dvc->id.device_ordinal);
    const auto &phys_device = *static_cast<const physical_device *>(dvc->impl);
    if (mag_status_t stat = phys_device.ensure_initialized(err); mag_iserr(stat)) return stat;
    block_cache &cache = phys_device.cache();
    bool caching = cache.enabled();
    size_t block = caching ? block_cache::round(size) : size;
    base = caching && block_cache::cacheable(block) ? reinterpret_cast<uintptr_t>(cache.take(block)) : 0;
    if (!base) {
      mag_cu_rt_check(err, cudaSetDevice(ordinal), "failed to set active device");
      cudaError_t res = stream_alloc(reinterpret_cast<void **>(&base), block, phys_device.stream());
      if (mag_unlikely(res != cudaSuccess) && caching) {
        cudaGetLastError();
        phys_device.release_cached();
        res = stream_alloc(reinterpret_cast<void **>(&base), block, phys_device.stream());
      }
      if (mag_unlikely(res != cudaSuccess)) {
        mag_f64_t amount = 0.0;
        const char *unit = "";
        mag_humanize_memory_size(size, &amount, &unit);
        return mag_set_error(err, MAG_ERR_OOM, "cuda: failed to allocate %.03f %s of device memory: %s.", amount, unit, cudaGetErrorString(res));
      }
    }
    *out = static_cast<mag_storage_buffer_t *>(mag_slab_alloc(&ctx->storage_slab));
    new (*out) mag_storage_buffer_t {
      .__rcb = {},
      .ctx = ctx,
      .device = dvc,
      .flags = MAG_STORAGE_FLAG_ACCESS_W,
      .alignment = 256, // cudaMalloc guarantees this
      .base = base,
      .size = size,
      .prev_write_seq = 0,
      .prev_acc_seq = 0,
      .aux = {},
    };
    mag_rc_init_object(*out, +[](void *self) -> mag_status_t {
      auto *buffer = static_cast<mag_storage_buffer_t *>(self);
      mag_context_t *ctx = buffer->ctx;
      mag_device_t *dvc = buffer->device;
      auto *base = reinterpret_cast<void *>(buffer->base);
      mag_assert(mag_atomic64_fetch_sub(&ctx->telemetry.num_alive_storages, 1, MAG_MO_ACQ_REL) > 0, "cuda: mag_f64_t free detected on CUDA storage buffer.");
      size_t size = buffer->size;
      mag_slab_free(&ctx->storage_slab, buffer);
      const auto &phys_device = *static_cast<const physical_device *>(dvc->impl);
      block_cache &cache = phys_device.cache();
      if (cache.enabled()) {
        size_t block = block_cache::round(size);
        if (block_cache::cacheable(block) && cache.put(base, block)) return MAG_OK;
      }
      if (mag_unlikely(cudaSetDevice(static_cast<mag_i32_t>(dvc->id.device_ordinal)) != cudaSuccess))
        return MAG_ERR_FREE;
      return stream_free(base, phys_device.stream()) == cudaSuccess ? MAG_OK : MAG_ERR_FREE;
    });
    mag_atomic64_fetch_add(&ctx->telemetry.num_alive_storages, 1, MAG_MO_RELAXED);
    return MAG_OK;
  }
}
