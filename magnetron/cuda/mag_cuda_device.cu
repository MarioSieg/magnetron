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

#include "mag_cuda_device.cuh"

#include <algorithm>

#include "mag_cuda_transfer.cuh"
#include "mag_cuda_storage.cuh"
#include "mag_cuda_exec.cuh"

#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace mag {
  std::underlying_type_t<device_features::$> device_features::from_compute_caps(mag_u32_t cl) noexcept {
    std::underlying_type_t<$> f = none;
    if (cl >= 700) f |= mma;
    if (cl >= 750) f |= ldmatrix;
    if (cl >= 800) f |= cp_async|mma_bf16;
    if (cl >= 900) f |= stmatrix|tma|clusters;
    if (cl >= 900 && cl < 1000) f |= wgmma; // wgmma is Hopper only, Blackwell gropped it for tcgen05 again
    if (cl == 1000 || cl == 1010 || cl == 1030) f |= tcgen05; // only datacenter Blackwell has tcgen05, consumer doesn't
#if CUDART_VERSION < 12080
    f &= ~static_cast<decltype(f)>(tcgen05);
#endif
#if CUDART_VERSION < 12000
    f &= ~static_cast<decltype(f)>(stmatrix|tma|clusters|wgmma);
#endif
    return f;
  }

  std::string device_features::to_string(std::underlying_type_t<$> f) {
    static constexpr std::array<std::string_view, 11> table = {
      "virt_mem",
      "mem_pool",
      "mma",
      "ldmatrix",
      "cp_async",
      "mma_bf16",
      "stmatrix",
      "tma",
      "clusters",
      "wgmma",
      "tcgen05",
    };
    std::stringstream ss {};
    for (size_t i=0; i < table.size(); ++i) {
      if (!(f&(1u<<i))) continue;
      auto name = std::string{table[i]};
      std::for_each(name.begin(), name.end(), [](char &c) -> void { c = static_cast<char>(std::toupper(c)); });
      ss << name;
      if (i != (table.size()-1)) ss << " ";
    }
    auto res = ss.str();
    return res.empty() ? "none" : res;
  }

  static void set_global_seed([[maybe_unused]] mag_error_t *err, [[maybe_unused]] mag_device_t *dvc, mag_u64_t seed) {
    global_seed.store(seed, std::memory_order_relaxed);
    global_subseq.store(0, std::memory_order_relaxed);
  }

  static constexpr mag_u32_t cores_per_sm(mag_u32_t cl) noexcept {
    switch (cl) {
      case 700: case 720: case 750: case 800: return 64;
      default: return 128;
    }
  }

  mag_f64_t physical_device::peak_fp32_gflops() const noexcept {
    mag_f64_t khz = m_clock_khz ? static_cast<mag_f64_t>(m_clock_khz) : 1.0e6;
    return 2.0*cores_per_sm(m_cl)*m_nsm*khz*1e-6;
  }

  mag_f64_t physical_device::peak_mem_bandwidth_gbs() const noexcept {
    mag_f64_t khz = m_mem_clock_khz ? static_cast<mag_f64_t>(m_mem_clock_khz) : 1.0e6;
    mag_f64_t bits = m_mem_bus_bits ? static_cast<mag_f64_t>(m_mem_bus_bits) : 128.0;
    return 2.0*khz*1e3*(bits/8.0)/1e9;
  }

  bool ranks_above(const physical_device &a, const physical_device &b) noexcept {
    mag_f64_t sa = a.score();
    mag_f64_t sb = b.score();
    if (std::fabs(sa-sb) > 0.01*std::fmax(sa, sb)) return sa > sb;
    if (a.vram() != b.vram()) return a.vram() > b.vram();
    return a.id.device_ordinal < b.id.device_ordinal;
  }

  namespace {
    __global__ void image_probe_kernel() {}
  }

  mag_status_t physical_device::create(
     mag_error_t *err,
     std::shared_ptr<physical_device> &out,
     mag_context_t *ctx,
     mag_i32_t ordinal
   ) {
    if (mag_unlikely(ordinal > static_cast<mag_i32_t>(MAG_DEVICE_ORDINAL_MAX)))
      return mag_set_error(err, MAG_ERR_PARAM, "cuda: device ordinal exceeds maximum %d must be <= %d.", ordinal, MAG_DEVICE_ORDINAL_MAX);

    struct proxy final : physical_device {};
    auto device = std::make_shared<proxy>();

    // Init magnetron interface base
    dynamic_cast<mag_device_t &>(*device) = mag_device_t {
      .impl = &*device,
      .ctx = ctx,
      .id = mag_device_id_t {
        .is_virtual = false,
        .device_ordinal = static_cast<mag_u32_t>(ordinal),
        .type = MAG_BACKEND_TYPE_CUDA
      },
      .flags = MAG_DEVICE_FLAGS_ASYNC,
      .submit = &submit_op,
      .alloc_storage = &alloc_storage_buffer,
      .manual_seed = &set_global_seed,
      .transfer = &bidirectional_transfer,
      .sync = &sync_device,
      .materialization_barrier = &wait_device,
      .barrier_query = &query_device,
      .physical_device_name = {}
    };

    CUdevice dvc {};
    mag_cu_check(err, cuDeviceGet(&dvc, ordinal), "failed to get device ordinal");
    size_t vmm_gran = 0;
    if (mag_i32_t vmm_support = 0; cuDeviceGetAttribute(&vmm_support, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dvc) == CUDA_SUCCESS && !!vmm_support) {
      CUmemAllocationProp alloc_props {};
      alloc_props.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      alloc_props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      alloc_props.location.id = ordinal;
      CUresult res = cuMemGetAllocationGranularity(&vmm_gran, &alloc_props, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
      if (mag_likely(res == CUDA_SUCCESS)) device->m_features |= device_features::virt_mem;
    }
    cudaDeviceProp props = {};
    mag_cu_rt_check(err, cudaGetDeviceProperties(&props, ordinal), "failed to query device properties");
    if (mag_i32_t mode = cudaComputeModeDefault; cudaDeviceGetAttribute(&mode, cudaDevAttrComputeMode, ordinal) == cudaSuccess && mode == cudaComputeModeProhibited)
      return mag_set_error(err, MAG_ERR_DEVICE, "cuda: device %d (%s) is in prohibited compute mode and cannot be used.", ordinal, props.name);
    device->m_vram = props.totalGlobalMem;
    device->m_cl = static_cast<mag_u32_t>(100*props.major + 10*props.minor);
    device->m_nsm = static_cast<mag_u32_t>(props.multiProcessorCount);
    device->m_ntpb = static_cast<mag_u32_t>(props.maxThreadsPerBlock);
    device->m_smpb = props.sharedMemPerBlock;
    device->m_smpb_opt = props.sharedMemPerBlockOptin;
    device->m_vmm_granularity = vmm_gran;
    device->m_integrated = !!props.integrated;
    device->m_mem_bus_bits = static_cast<mag_u32_t>(props.memoryBusWidth);
    if (mag_i32_t khz = 0; cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, ordinal) == cudaSuccess && khz > 0)
      device->m_clock_khz = static_cast<mag_u32_t>(khz);
    if (mag_i32_t khz = 0; cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, ordinal) == cudaSuccess && khz > 0)
      device->m_mem_clock_khz = static_cast<mag_u32_t>(khz);
    mag_f64_t score = std::sqrt(device->peak_fp32_gflops()*device->peak_mem_bandwidth_gbs());
    if (device->is_integrated()) score *= 0.1;
    device->m_score = score;
    device->m_stream = nullptr;
    device->m_event = nullptr;
    std::snprintf(device->physical_device_name, std::size(device->physical_device_name), "%s", props.name);

    device->m_features |= device_features::from_compute_caps(device->m_cl); // Query device featuress from compute level
    if (device->m_features & device_features::clusters) {
      mag_i32_t cluster_support = 0;
      if (cudaDeviceGetAttribute(&cluster_support, cudaDevAttrClusterLaunch, ordinal) != cudaSuccess || !cluster_support) // Cluster launch requires additional check
        device->m_features &= ~static_cast<std::underlying_type_t<device_features::$>>(device_features::clusters);
    }
    if (mag_i32_t pool_support = 0; cudaDeviceGetAttribute(&pool_support, cudaDevAttrMemoryPoolsSupported, ordinal) == cudaSuccess && !!pool_support) {
      cudaMemPool_t pool = nullptr;
      if (mag_likely(cudaDeviceGetDefaultMemPool(&pool, ordinal) == cudaSuccess)) {
        mag_u64_t release_threshold = std::numeric_limits<mag_u64_t>::max();
        if (mag_likely(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &release_threshold) == cudaSuccess))
          device->m_features |= device_features::mem_pool;
      }
    }
    out = device;
    return MAG_OK;
  }

  mag_status_t physical_device::ensure_initialized(mag_error_t *err) const {
    std::call_once(m_init_once, [this]() -> void {
      mag_i32_t ordinal = static_cast<mag_i32_t>(id.device_ordinal);
      mag_u64_t start = mag_hpc_clock_ns();
      m_init_status = initialize(&m_init_error, ordinal);
      if (mag_isok(m_init_status))
        mag_log_info("Initialized CUDA device %d: %s in %.03f ms", ordinal, physical_device_name, mag_hpc_clock_elapsed_ms(start));
    });
    if (mag_unlikely(mag_iserr(m_init_status))) {
      if (err) *err = m_init_error;
      return m_init_status;
    }
    return MAG_OK;
  }

  mag_status_t physical_device::initialize(mag_error_t *err, mag_i32_t ordinal) const {
    mag_cu_rt_check(err, cudaSetDevice(ordinal), "failed to select device for stream creation");
    cudaFuncAttributes probe {};
    if (cudaError_t res = cudaFuncGetAttributes(&probe, &image_probe_kernel); mag_unlikely(res != cudaSuccess)) {
      cudaGetLastError();
      return mag_set_error(err, MAG_ERR_BACKEND,
        "cuda: device %d (%s, sm_%d%d) has no compatible kernel image: %s. This magnetron build was compiled for a different set of GPU architectures.",
        ordinal, physical_device_name, m_cl/100, (m_cl/10)%10, cudaGetErrorString(res)
      );
    }
    mag_cu_rt_check(err, cudaStreamCreateWithFlags(&m_stream, cudaStreamNonBlocking), "failed to create non-blocking stream");
    mag_cu_rt_check(err, cudaEventCreateWithFlags(&m_event, cudaEventDisableTiming), "failed to create device event");
    mag_cu_rt_check(err, cudaHostAlloc(reinterpret_cast<void **>(&m_fault_host), sizeof(*m_fault_host), cudaHostAllocMapped), "failed to allocate index fault record");
    *m_fault_host = {};
    mag_cu_rt_check(err, cudaHostGetDevicePointer(reinterpret_cast<void **>(&m_fault_dev), m_fault_host, 0), "failed to map index fault record");
    const char *cache_env = std::getenv("MAG_CUDA_CACHE_ALLOC");
    m_cache.configure(!cache_env || std::strcmp(cache_env, "0") != 0, std::min(block_cache::default_limit, m_vram/8));
    return MAG_OK;
  }

  void physical_device::release_cached() const noexcept {
    std::vector<void *> blocks = m_cache.drain();
    if (blocks.empty()) return;
    cudaSetDevice(static_cast<mag_i32_t>(id.device_ordinal));
    for (void *p : blocks)
      (void)stream_free(p, m_stream);
  }

  mag_status_t physical_device::check_index_fault(mag_error_t *err) const {
    if (mag_likely(!m_fault_host)) return MAG_OK;
    auto *fault = static_cast<volatile index_fault *>(m_fault_host);
    if (mag_likely(!fault->flag)) return MAG_OK;
    auto op = static_cast<mag_opcode_t>(fault->op);
    mag_i64_t index = fault->index;
    mag_i64_t bound = fault->bound;
    fault->op = 0;
    fault->index = 0;
    fault->bound = 0;
    fault->flag = 0;
    char name[64] {};
    for (size_t i=0; i+1 < sizeof(name) && mag_op_trait(op)->mnemonic[i]; ++i)
      name[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(mag_op_trait(op)->mnemonic[i])));
    return mag_set_error(err, MAG_ERR_BOUNDS, "%s: index %" PRIi64 " is out of bounds for dimension with size %" PRIi64 ".", name, index, bound);
  }

  std::string physical_device::info_string() const {
    std::ostringstream ss {};
    ss << (*physical_device_name ? physical_device_name : "Unknown CUDA Device");
    mag_f64_t amount = 0.0;
    const char *unit = "";
    mag_humanize_memory_size(m_vram, &amount, &unit);
    ss << "\n\tVRAM: " << amount << " " << unit;
    ss.setf(std::ios::fixed);
    ss.precision(0);
    ss << "\n\tPEAK: " << peak_fp32_gflops() << " GFLOP/s FP32, " << peak_mem_bandwidth_gbs() << " GB/s";
    if (m_integrated) ss << " (integrated)";
    ss.unsetf(std::ios::fixed);
    ss << "\n\tCAPS: " << device_features::to_string(m_features);
    return ss.str();
  }

  mag_status_t physical_device::reserve_scratch(mag_error_t *err, size_t bytes) {
    if (bytes <= m_scratch_size) return MAG_OK;
    if (m_scratch) {
      mag_cu_rt_check(err, cudaStreamSynchronize(m_stream), "failed to drain stream before growing scratch");
      mag_cu_rt_check(err, cudaFree(m_scratch), "failed to free device scratch");
      m_scratch = nullptr;
      m_scratch_size = 0;
    }
    mag_cu_rt_check(err, cudaMalloc(&m_scratch, bytes), "failed to allocate device scratch");
    m_scratch_size = bytes;
    return MAG_OK;
  }

  physical_device::~physical_device() {
    if (m_stream || m_event || m_scratch || m_fault_host) {
      cudaSetDevice(static_cast<mag_i32_t>(id.device_ordinal));
      if (m_stream) {
        release_cached();
        cudaStreamSynchronize(m_stream);
        cudaStreamDestroy(m_stream);
      }
      if (m_event) cudaEventDestroy(m_event);
      if (m_scratch) cudaFree(m_scratch);
      if (m_fault_host) cudaFreeHost(m_fault_host);
    }
  }
}
