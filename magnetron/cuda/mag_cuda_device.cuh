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

#include <memory>
#include <mutex>

#include "mag_cuda_prelude.cuh"
#include "mag_cuda_alloc.cuh"

#include <string>
#include <type_traits>
#include <cuda_runtime_api.h>

namespace mag {
  struct index_fault final {
    mag_i32_t flag;
    mag_i32_t op;
    mag_i64_t index;
    mag_i64_t bound;
  };

  __device__ __forceinline__ void report_index_fault(index_fault *fault, mag_opcode_t op, mag_i64_t index, mag_i64_t bound) {
    if (atomicCAS(&fault->flag, 0, 1) != 0) return;
    fault->op = op;
    fault->index = index;
    fault->bound = bound;
    __threadfence_system();
  }

  __device__ __forceinline__ bool wrap_index(index_fault *fault, mag_opcode_t op, mag_i64_t &g, mag_i64_t bound) {
    mag_i64_t raw = g;
    if (g < 0) g += bound;
    if (static_cast<mag_u64_t>(g) < static_cast<mag_u64_t>(bound)) return true;
    report_index_fault(fault, op, raw, bound);
    return false;
  }

  struct device_features final {
    enum $ : mag_u32_t {
      none = 0,
      virt_mem = 1<<0,  // virtual memory support
      mem_pool = 1<<1,  // memory pool for cudaMallocAsync
      mma = 1<<2,       // mma.sync - base tensor cores, sm_70+
      ldmatrix = 1<<3,  // ldmatrix.sync.aligned, sm_75+
      cp_async = 1<<4,  // cp.async.ca/cg.shared.global, sm_80+
      mma_bf16 = 1<<5,  // mma.sync m16n8k16 bf16/tf32, sm_80+
      stmatrix = 1<<6,  // stmatrix.sync.aligned, sm_90+
      tma = 1<<7,       // cp.async.bulk.tensor and cuTensorMapEncode*, sm_90+
      clusters = 1<<8,  // thread block clusters and distributed shared memory, sm_90+
      wgmma = 1<<9,     // wgmma.mma_async, Hopper only
      tcgen05 = 1<<10,  // tcgen05.mma and tensor memory - datacenter Blackwell only
    };
    [[nodiscard]] static std::underlying_type_t<$> from_compute_caps(mag_u32_t cl) noexcept;
    [[nodiscard]] static std::string to_string(std::underlying_type_t<$> f);
  };

  class physical_device : public mag_device_t {
  public:
    physical_device(const physical_device &) = delete;
    physical_device(physical_device &&) = default;
    physical_device &operator=(const physical_device &) = delete;
    physical_device &operator=(physical_device &&) = default;
    virtual ~physical_device();

    [[nodiscard]] static mag_status_t create(
      mag_error_t *err,
      std::shared_ptr<physical_device> &out,
      mag_context_t *ctx,
      mag_i32_t ordinal
    );

    [[nodiscard]] mag_status_t ensure_initialized(mag_error_t *err) const;

    [[nodiscard]] size_t vram() const noexcept { return m_vram; }
    [[nodiscard]] mag_u32_t compute_capability() const noexcept { return m_cl; }
    [[nodiscard]] mag_u32_t num_sms() const noexcept { return m_nsm; }
    [[nodiscard]] mag_u32_t max_threads_per_block() const noexcept { return m_ntpb; }
    [[nodiscard]] size_t shared_mem_per_block() const noexcept { return m_smpb; }
    [[nodiscard]] size_t shared_mem_per_block_optin() const noexcept { return m_smpb_opt; }
    [[nodiscard]] size_t vmm_granularity() const noexcept { return m_vmm_granularity; }
    [[nodiscard]] bool is_integrated() const noexcept { return m_integrated; }
    [[nodiscard]] mag_f64_t peak_fp32_gflops() const noexcept;
    [[nodiscard]] mag_f64_t peak_mem_bandwidth_gbs() const noexcept;
    [[nodiscard]] mag_f64_t score() const noexcept { return m_score; }
    [[nodiscard]] std::string_view name() const noexcept { return physical_device_name; }
    [[nodiscard]] std::underlying_type_t<device_features::$> features() const noexcept { return m_features; }
    [[nodiscard]] bool has_features(std::underlying_type_t<device_features::$> mask) const noexcept { return (m_features & mask) == mask; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return m_stream; }
    [[nodiscard]] std::recursive_mutex &submit_mutex() const noexcept { return m_submit_mtx; }
    [[nodiscard]] cudaEvent_t event() const noexcept { return m_event; }
    [[nodiscard]] std::string info_string() const;
    [[nodiscard]] mag_status_t reserve_scratch(mag_error_t *err, size_t bytes);
    [[nodiscard]] void *scratch() const noexcept { return m_scratch; }
    [[nodiscard]] index_fault *index_fault_ptr() const noexcept { return m_fault_dev; }
    [[nodiscard]] mag_status_t check_index_fault(mag_error_t *err) const;
    [[nodiscard]] block_cache &cache() const noexcept { return m_cache; }
    void release_cached() const noexcept;

  protected:
    physical_device() = default;

  private:
    [[nodiscard]] mag_status_t initialize(mag_error_t *err, mag_i32_t ordinal) const;

    size_t m_vram = 0;
    mag_u32_t m_cl = 0;
    mag_u32_t m_nsm = 0;
    mag_u32_t m_ntpb = 0;
    size_t m_smpb = 0;
    size_t m_smpb_opt = 0;
    size_t m_vmm_granularity = 0;
    mag_u32_t m_clock_khz = 0;
    mag_u32_t m_mem_clock_khz = 0;
    mag_u32_t m_mem_bus_bits = 0;
    bool m_integrated = false;
    mag_f64_t m_score = 0.0;
    std::underlying_type_t<device_features::$> m_features = device_features::$::none;
    mutable std::once_flag m_init_once;
    mutable mag_status_t m_init_status = MAG_OK;
    mutable mag_error_t m_init_error = {};
    mutable std::recursive_mutex m_submit_mtx;
    mutable cudaStream_t m_stream = nullptr;
    mutable cudaEvent_t m_event = nullptr;
    void *m_scratch = nullptr;
    mutable index_fault *m_fault_host = nullptr;
    mutable index_fault *m_fault_dev = nullptr;
    size_t m_scratch_size = 0;
    mutable block_cache m_cache {};
  };

  [[nodiscard]] extern bool ranks_above(const physical_device &a, const physical_device &b) noexcept;

  [[nodiscard]] inline physical_device &device_of(const mag_tensor_t *tensor) noexcept {
    return *static_cast<physical_device *>(tensor->storage->device->impl);
  }
}
