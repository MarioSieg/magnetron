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

#include "mag_cpu.h"
#include "mag_cpu_specialization_detector.h"
#include "mag_cpu_threadpool.h"
#include "mag_cpu_tls_arena.h"

#include <core/mag_alloc.h>
#include <core/mag_context.h>
#include <core/mag_envcfg.h>
#include <core/mag_mmap_ra.h>
#include <core/mag_tensor.h>
#include <core/mag_threadlib.h>

#ifdef __gnu_linux__
#include <sched.h>
#endif

MAG_THREAD_LOCAL mag_scratch_arena_t mag_tls_arena = MAG_SCRATCH_ARENA_INIT(4ull<<20);

const mag_u32_t mag_crc32c_lut[256] = {
  0x00000000, 0xf26b8303, 0xe13b70f7, 0x1350f3f4, 0xc79a971f, 0x35f1141c,
  0x26a1e7e8, 0xd4ca64eb, 0x8ad958cf, 0x78b2dbcc, 0x6be22838, 0x9989ab3b,
  0x4d43cfd0, 0xbf284cd3, 0xac78bf27, 0x5e133c24, 0x105ec76f, 0xe235446c,
  0xf165b798, 0x030e349b, 0xd7c45070, 0x25afd373, 0x36ff2087, 0xc494a384,
  0x9a879fa0, 0x68ec1ca3, 0x7bbcef57, 0x89d76c54, 0x5d1d08bf, 0xaf768bbc,
  0xbc267848, 0x4e4dfb4b, 0x20bd8ede, 0xd2d60ddd, 0xc186fe29, 0x33ed7d2a,
  0xe72719c1, 0x154c9ac2, 0x061c6936, 0xf477ea35, 0xaa64d611, 0x580f5512,
  0x4b5fa6e6, 0xb93425e5, 0x6dfe410e, 0x9f95c20d, 0x8cc531f9, 0x7eaeb2fa,
  0x30e349b1, 0xc288cab2, 0xd1d83946, 0x23b3ba45, 0xf779deae, 0x05125dad,
  0x1642ae59, 0xe4292d5a, 0xba3a117e, 0x4851927d, 0x5b016189, 0xa96ae28a,
  0x7da08661, 0x8fcb0562, 0x9c9bf696, 0x6ef07595, 0x417b1dbc, 0xb3109ebf,
  0xa0406d4b, 0x522bee48, 0x86e18aa3, 0x748a09a0, 0x67dafa54, 0x95b17957,
  0xcba24573, 0x39c9c670, 0x2a993584, 0xd8f2b687, 0x0c38d26c, 0xfe53516f,
  0xed03a29b, 0x1f682198, 0x5125dad3, 0xa34e59d0, 0xb01eaa24, 0x42752927,
  0x96bf4dcc, 0x64d4cecf, 0x77843d3b, 0x85efbe38, 0xdbfc821c, 0x2997011f,
  0x3ac7f2eb, 0xc8ac71e8, 0x1c661503, 0xee0d9600, 0xfd5d65f4, 0x0f36e6f7,
  0x61c69362, 0x93ad1061, 0x80fde395, 0x72966096, 0xa65c047d, 0x5437877e,
  0x4767748a, 0xb50cf789, 0xeb1fcbad, 0x197448ae, 0x0a24bb5a, 0xf84f3859,
  0x2c855cb2, 0xdeeedfb1, 0xcdbe2c45, 0x3fd5af46, 0x7198540d, 0x83f3d70e,
  0x90a324fa, 0x62c8a7f9, 0xb602c312, 0x44694011, 0x5739b3e5, 0xa55230e6,
  0xfb410cc2, 0x092a8fc1, 0x1a7a7c35, 0xe811ff36, 0x3cdb9bdd, 0xceb018de,
  0xdde0eb2a, 0x2f8b6829, 0x82f63b78, 0x709db87b, 0x63cd4b8f, 0x91a6c88c,
  0x456cac67, 0xb7072f64, 0xa457dc90, 0x563c5f93, 0x082f63b7, 0xfa44e0b4,
  0xe9141340, 0x1b7f9043, 0xcfb5f4a8, 0x3dde77ab, 0x2e8e845f, 0xdce5075c,
  0x92a8fc17, 0x60c37f14, 0x73938ce0, 0x81f80fe3, 0x55326b08, 0xa759e80b,
  0xb4091bff, 0x466298fc, 0x1871a4d8, 0xea1a27db, 0xf94ad42f, 0x0b21572c,
  0xdfeb33c7, 0x2d80b0c4, 0x3ed04330, 0xccbbc033, 0xa24bb5a6, 0x502036a5,
  0x4370c551, 0xb11b4652, 0x65d122b9, 0x97baa1ba, 0x84ea524e, 0x7681d14d,
  0x2892ed69, 0xdaf96e6a, 0xc9a99d9e, 0x3bc21e9d, 0xef087a76, 0x1d63f975,
  0x0e330a81, 0xfc588982, 0xb21572c9, 0x407ef1ca, 0x532e023e, 0xa145813d,
  0x758fe5d6, 0x87e466d5, 0x94b49521, 0x66df1622, 0x38cc2a06, 0xcaa7a905,
  0xd9f75af1, 0x2b9cd9f2, 0xff56bd19, 0x0d3d3e1a, 0x1e6dcdee, 0xec064eed,
  0xc38d26c4, 0x31e6a5c7, 0x22b65633, 0xd0ddd530, 0x0417b1db, 0xf67c32d8,
  0xe52cc12c, 0x1747422f, 0x49547e0b, 0xbb3ffd08, 0xa86f0efc, 0x5a048dff,
  0x8ecee914, 0x7ca56a17, 0x6ff599e3, 0x9d9e1ae0, 0xd3d3e1ab, 0x21b862a8,
  0x32e8915c, 0xc083125f, 0x144976b4, 0xe622f5b7, 0xf5720643, 0x07198540,
  0x590ab964, 0xab613a67, 0xb831c993, 0x4a5a4a90, 0x9e902e7b, 0x6cfbad78,
  0x7fab5e8c, 0x8dc0dd8f, 0xe330a81a, 0x115b2b19, 0x020bd8ed, 0xf0605bee,
  0x24aa3f05, 0xd6c1bc06, 0xc5914ff2, 0x37faccf1, 0x69e9f0d5, 0x9b8273d6,
  0x88d28022, 0x7ab90321, 0xae7367ca, 0x5c18e4c9, 0x4f48173d, 0xbd23943e,
  0xf36e6f75, 0x0105ec76, 0x12551f82, 0xe03e9c81, 0x34f4f86a, 0xc69f7b69,
  0xd5cf889d, 0x27a40b9e, 0x79b737ba, 0x8bdcb4b9, 0x988c474d, 0x6ae7c44e,
  0xbe2da0a5, 0x4c4623a6, 0x5f16d052, 0xad7d5351
};

static MAG_HOTPROC mag_status_t mag_cpu_exec_command(mag_error_t *err, mag_cpu_device_t *cpu_dvc, const mag_command_t *cmd) {
  mag_u32_t intraop_workers = mag_cpu_tune_eager_intra_op_worker_count(cmd, cpu_dvc->device);
  mag_status_t stat;
  if (intraop_workers <= 1) {
    mag_alignas(MAG_DESTRUCTIVE_INTERFERENCE_SIZE) mag_u8_t op_scratch[MAG_CPU_OP_SCRATCH_SIZE];
    mag_alignas(MAG_DESTRUCTIVE_INTERFERENCE_SIZE) mag_tile_sched_t tile_sched = {0};
    tile_sched.scratch = op_scratch;
    mag_kernel_payload_t payload = {
      .cmd = cmd,
      .thread_idx = 0,
      .thread_num = 1,
      .prng = &cpu_dvc->primary_prng,
      .tile_sched = &tile_sched,
    };
    stat = mag_worker_exec_thread_local(err, &cpu_dvc->kernels, &payload);
  } else {
    stat = mag_threadpool_parallel_compute(err, cpu_dvc->pool, cmd, intraop_workers); /* Multithreaded exec + barrier */
  }
  for (mag_u32_t i=0; i < cmd->num_in; ++i) {
    const mag_tensor_t *t = cmd->in[i];
    if (t->storage->flags&MAG_STORAGE_FLAG_BORROWED) /* release borrowed mmap data */
      mag_mmap_release_hint((const void *)mag_tensor_data_ptr(t), mag_tensor_numbytes(t));
  }
  return stat;
}

static mag_status_t mag_cpu_stream_exec(mag_error_t *err, void *user, const mag_command_t *cmd) {
  return mag_cpu_exec_command(err, user, cmd);
}

static void mag_cpu_seed_prngs(mag_cpu_device_t *cpu_dvc, mag_u64_t seed) {
  mag_philox4x32_stream_seed(&cpu_dvc->primary_prng, seed, 0);
  if (cpu_dvc->pool) {
    for (mag_u32_t i=0; i < cpu_dvc->pool->num_allocated_workers; ++i) {
      mag_worker_t *worker = &cpu_dvc->pool->workers[i];
      mag_philox4x32_stream_seed(&worker->prng, seed, worker->payload.thread_idx+1);
    }
  }
}

static void mag_cpu_stream_seed(void *user, mag_u64_t seed) {
  mag_cpu_seed_prngs(user, seed);
}

static void mag_cpu_stream_thread_init(void *user) {
  mag_cpu_device_t *cpu_dvc = user;
  if (cpu_dvc->pool && mag_numa_is_numa(cpu_dvc->pool->numa_ctrl)) /* Executor is worker 0, pin it like the workers */
    mag_numa_pin_thread_affinity(cpu_dvc->pool->numa_ctrl, 0);
}

static MAG_HOTPROC mag_status_t mag_cpu_submit(mag_error_t *err, mag_device_t *device, const mag_command_t *cmd) {
  mag_cpu_device_t *cpu_dvc = device->impl;
  if (mag_op_trait(cmd->op)->flags&MAG_OP_FLAG_META) return MAG_OK; /* Metadata only, nothing to execute */
  for (mag_u32_t i=0; i < cmd->num_in; ++i) {
    const mag_tensor_t *t = cmd->in[i];
    if (t->storage->flags&MAG_STORAGE_FLAG_BORROWED) /* Prefetch borrowed mmap data, at enqueue time in async mode so it streams in early */
      mag_mmap_readahead_hint((const void *)mag_tensor_data_ptr(t), mag_tensor_numbytes(t));
  }
  if (cpu_dvc->stream) {
    mag_dtype_t dtype = mag_command_dispatch_dtype(cmd); /* Report missing kernels sync directly */
    if (mag_unlikely(!cpu_dvc->kernels.operators[cmd->op][dtype]))
      return mag_set_error(err, MAG_ERR_KERNEL, "cpu: no kernel found for operator '%s' with dtype '%s'.", mag_op_trait(cmd->op)->mnemonic, mag_type_trait(dtype)->name);
    mag_i64_t mx_el=0;
    for (mag_u32_t i=0; i < cmd->num_in; ++i) mx_el = mag_vmax(mx_el, cmd->in[i]->meta.numel);
    for (mag_u32_t i=0; i < cmd->num_out; ++i) mx_el = mag_vmax(mx_el, cmd->out[i]->meta.numel);
    bool inline_ok = mx_el <= MAG_CPU_INLINE_MAX_NUMEL && mag_cpu_tune_eager_intra_op_worker_count(cmd, device) <= 1;
    return mag_cpu_stream_submit(err, cpu_dvc->stream, cmd, inline_ok);
  }
  mag_lock_acquire(&cpu_dvc->submit_lock);
  mag_status_t stat = mag_cpu_exec_command(err, cpu_dvc, cmd);
  mag_lock_release(&cpu_dvc->submit_lock);
  return stat;
}

static mag_status_t mag_cpu_sync(mag_error_t *err, mag_device_t *device) {
  mag_cpu_device_t *cpu_dvc = device->impl;
  return cpu_dvc->stream ? mag_cpu_stream_barrier(err, cpu_dvc->stream) : MAG_OK;
}

static mag_status_t mag_cpu_materialization_barrier(mag_error_t *err, mag_device_t *device, mag_u64_t seq) {
  mag_cpu_device_t *cpu_dvc = device->impl;
  return cpu_dvc->stream ? mag_cpu_stream_wait(err, cpu_dvc->stream, seq) : MAG_OK;
}

static bool mag_cpu_query(mag_device_t *device, mag_u64_t seq) {
  mag_cpu_device_t *cpu_dvc = device->impl;
  return !cpu_dvc->stream || mag_cpu_stream_query(cpu_dvc->stream, seq);
}

static mag_status_t mag_cpu_storage_dtor(void *self) {
  mag_storage_buffer_t *buf = self;
  mag_context_t *ctx = buf->ctx;
  mag_assert(mag_atomic64_fetch_sub(&ctx->telemetry.num_alive_storages, 1, MAG_MO_ACQ_REL) > 0, "cpu: double free detected on CPU storage buffer.");
  if (!(buf->flags&MAG_STORAGE_FLAG_BORROWED))
    (*mag_try_alloc)((void *)buf->base, 0, MAG_CPU_HEAP_BUF_ALIGN);
  mag_slab_free(&ctx->storage_slab, buf);
  return MAG_OK;
}

static mag_status_t mag_cpu_alloc_storage(mag_error_t *err, mag_device_t *device, mag_storage_buffer_t **out, size_t size) {
  mag_context_t *ctx = device->ctx;
  mag_status_t stat = MAG_OK;
  mag_storage_buffer_t *buf = mag_slab_alloc(&ctx->storage_slab);
  if (mag_unlikely(!buf))
    return mag_set_error(err, MAG_ERR_OOM, "cpu: failed to allocate storage buffer header.");
  *buf = (mag_storage_buffer_t) { /* Set up storage buffer. */
    .ctx = ctx,
    .aux = {},
    .flags = MAG_STORAGE_FLAG_ACCESS_W|MAG_STORAGE_FLAG_HOST_VISIBLE,
    .alignment = MAG_CPU_BUF_MIN_REQ_ALIGN,
    .base = 0,
    .size = size,
    .device = device,
  };
  if (size <= MAG_CPU_BUF_INTRUSIVE_CAP) { /* Store value intrusive (scalar storage optimization) */
    buf->base = (uintptr_t)buf->aux.intrusive_storage;
    buf->flags|=MAG_STORAGE_FLAG_BORROWED;
  } else {
    void *base = (*mag_try_alloc)(NULL, size, MAG_CPU_HEAP_BUF_ALIGN); /* cache line aligned so full width vector loads never straddle lines */
    if (mag_unlikely(!(base != NULL))) {
      stat = mag_set_error(err, MAG_ERR_OOM, "cpu: failed to allocate CPU storage buffer of %zu bytes.", size);
      goto cleanup;
    }
    buf->base = (uintptr_t)base;
  }
  mag_assert2(!(buf->base&(MAG_CPU_BUF_MIN_REQ_ALIGN-1))); /* Ensure alignment */
  mag_rc_init_object(buf, &mag_cpu_storage_dtor);
  mag_atomic64_fetch_add(&device->ctx->telemetry.num_alive_storages, 1, MAG_MO_RELAXED);
  *out = buf;
  return MAG_OK;
cleanup:
  mag_slab_free(&ctx->storage_slab, buf);
  return stat;
}

static void mag_cpu_manual_seed(mag_error_t *err, mag_device_t *device, mag_u64_t seed) {
  mag_cpu_device_t *cpu_dvc = device->impl;
  if (cpu_dvc->stream) mag_cpu_stream_submit_seed(err, cpu_dvc->stream, seed); /* Ordered with in-flight RNG ops */
  else mag_cpu_seed_prngs(cpu_dvc, seed);
}

static mag_status_t mag_cpu_init_device(mag_error_t *err, mag_cpu_device_t **out, mag_context_t *ctx, mag_u32_t num_threads) {
  mag_thread_prio_t sched_prio = MAG_THREAD_PRIO_NORMAL; /* TODO: make configureable */
  *out = NULL;
  mag_cpu_device_t *device = (*mag_try_alloc)(NULL, sizeof(*device), 0);
  if (mag_unlikely(!device))
    return mag_set_error(err, MAG_ERR_OOM, "cpu: failed to allocate CPU device struct.");
  memset(device, 0, sizeof(*device));
  *device = (mag_cpu_device_t) {
    .ctx = ctx,
    .submit_lock = MAG_LOCK_INIT,
    .pool = NULL,
    .num_allocated_workers = 0,
    .kernels = {},
    .primary_prng = {}
  };
  mag_numa_init(&device->numa_ctrl, (mag_numa_strategy_t)mag_envcfg_numa_strategy(MAG_NUMA_STRATEGY_DISTRIBUTE)); /* Overridable via MAG_NUMA_STRATEGY */
  mag_blas_detect_optimal_specialization(ctx, &device->kernels);
  if (num_threads > 1) {
    mag_status_t stat = mag_threadpool_create(err, &device->pool, ctx, num_threads, &device->kernels, &device->numa_ctrl, sched_prio);
    if (mag_iserr(stat)) {
      mag_numa_destroy(&device->numa_ctrl);
      (*mag_alloc)(device, 0, 0);
      return stat;
    }
    device->num_allocated_workers = num_threads;
  }
  mag_u32_t cores = ctx->machine.cpu_physical_cores; /* Per-op worker cap, see mag_cpu_tune_eager_intra_op_worker_count */
  device->num_core_workers = mag_vmax(1, cores ? mag_vmin(num_threads, cores) : num_threads);
  if (*device->kernels.init) (*device->kernels.init)();
  *out = device;
  return MAG_OK;
}

static void mag_cpu_destroy_device(mag_cpu_device_t *device) {
  if (device->stream) mag_cpu_stream_shutdown(device->stream);
  if (*device->kernels.deinit) (*device->kernels.deinit)();
  if (device->pool) mag_threadpool_destroy(device->pool);
  mag_numa_destroy(&device->numa_ctrl);
  (*mag_try_alloc)(device, 0, 0);
}

static mag_status_t mag_cpu_init_interface(mag_error_t *err, mag_device_t **out, mag_context_t *ctx, mag_u32_t num_threads, bool async) {
  *out=NULL;
  mag_cpu_device_t *cpu_dvc=NULL;
  mag_status_t stat = mag_cpu_init_device(err, &cpu_dvc, ctx, num_threads);
  if (mag_iserr(stat)) return stat;
  mag_device_t *device = (*mag_try_alloc)(NULL, sizeof(*device), 0);
  if (mag_unlikely(!device)) {
    mag_cpu_destroy_device(cpu_dvc);
    return stat;
  }
  *device = (mag_device_t) { /* Initialize device interface */
    .ctx = ctx,
    .id = mag_device(CPU, 0),
    .physical_device_name = "CPU",
    .impl = cpu_dvc,
    .flags = MAG_DEVICE_FLAGS_IS_HOST,
    .submit = &mag_cpu_submit,
    .alloc_storage = &mag_cpu_alloc_storage,
    .manual_seed = &mag_cpu_manual_seed,
    .transfer = NULL,
    .sync = &mag_cpu_sync,
    .materialization_barrier = &mag_cpu_materialization_barrier,
    .barrier_query = &mag_cpu_query,
  };
  snprintf(device->physical_device_name, sizeof(device->physical_device_name), "%s", ctx->machine.cpu_name);
  cpu_dvc->device = device;
  if (async) {
    mag_u32_t depth = mag_envcfg_cpu_queue_depth(MAG_CPU_ASYNC_STREAM_DEF_DEPTH);
    mag_u64_t mb = mag_envcfg_cpu_queue_mb(MAG_CPU_ASYNC_STREAM_DEF_MB);
    stat = mag_cpu_stream_create(err, &cpu_dvc->stream, ctx, depth, (size_t)mb<<20, &mag_cpu_stream_exec, &mag_cpu_stream_seed, &mag_cpu_stream_thread_init, cpu_dvc, MAG_THREAD_PRIO_NORMAL);
    if (mag_iserr(stat)) {
      mag_cpu_destroy_device(cpu_dvc);
      (*mag_alloc)(device, 0, 0);
      return stat;
    }
    cpu_dvc->stream->launch_blocking = mag_envcfg_launch_blocking();
    device->flags|=MAG_DEVICE_FLAGS_ASYNC;
    mag_log_info("CPU backend: async command stream enabled (queue depth %u, %" PRIu64 " MiB in flight%s)", depth, mb, cpu_dvc->stream->launch_blocking ? ", launch blocking" : "");
  }
  *out = device;
  return MAG_OK;
}

static void mag_cpu_release_interface(mag_device_t *ctx) {
  mag_cpu_device_t *cpu_dvc = ctx->impl;
  mag_cpu_destroy_device(cpu_dvc);
  (*mag_alloc)(ctx, 0, 0); /* Free all memory */
}

#ifdef __gnu_linux__
static mag_u32_t mag_cpu_cgroup_quota_cpus(void) {
  long long int quota=-1, period=0;
  FILE *f = mag_fopen("/sys/fs/cgroup/cpu.max", "r");
  if (f) { /* cgroup v2 */
    char q[32] = {0};
    if (fscanf(f, "%31s %lld", q, &period) == 2 && strcmp(q, "max") != 0) quota = strtoll(q, NULL, 10);
    fclose(f);
  } else { /* cgroup v1 */
    f = mag_fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
    if (mag_unlikely(!f)) f = mag_fopen("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "r");
    if (mag_unlikely(!f)) return 0;
    if (fscanf(f, "%lld", &quota) != 1) quota = -1;
    fclose(f);
    f = mag_fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
    if (mag_unlikely(!f)) f = mag_fopen("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "r");
    if (mag_unlikely(!f)) return 0;
    if (fscanf(f, "%lld", &period) != 1) period = 0;
    fclose(f);
  }
  if (mag_unlikely(quota <= 0 || period <= 0)) return 0;
  return (mag_u32_t)((quota+period-1)/period);
}

static mag_u32_t mag_cpu_usable_cpus(mag_u32_t online) {
  mag_u32_t usable = online;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    mag_u32_t n = (mag_u32_t)CPU_COUNT(&set);
    if (n) usable = mag_vmin(usable, n);
  }
  mag_u32_t quota = mag_cpu_cgroup_quota_cpus();
  if (quota) {
    if (quota < usable) mag_log_warn("cgroup CPU quota limits this process to %u CPU(s) of %u online, using %u worker threads (override with " MAG_ENV_CPU_THREADS ")", quota, online, quota);
    usable = mag_vmin(usable, quota);
  }
  return mag_vmax(1, usable);
}
#endif

static mag_status_t mag_cpu_init(mag_error_t *err, mag_backend_t *self, mag_context_t *ctx) {
  mag_assert2(!self->impl);
  const mag_machine_info_t *m = &ctx->machine;
  mag_u32_t usable = mag_vmax(1, m->cpu_virtual_cores);
#ifdef __gnu_linux__
  usable = mag_cpu_usable_cpus(usable);
#endif
  mag_u32_t nt = m->cpu_perf_virtual_cores ? mag_vmin(usable, m->cpu_perf_virtual_cores) : usable; /* Skip E-cores*/
  mag_i32_t async_cfg = mag_envcfg_cpu_async();
  bool async = async_cfg == 1 || (async_cfg == -1 && nt > MAG_CPU_ASYNC_RESERVED_CPUS);
  if (!mag_envcfg_cpu_threads(0)) {
    if (async)
      nt = nt > MAG_CPU_ASYNC_RESERVED_CPUS ? nt-MAG_CPU_ASYNC_RESERVED_CPUS : 1;
    else if (nt >= usable && m->cpu_physical_cores >= m->cpu_virtual_cores && nt > MAG_CPU_SYNC_RESERVE_MIN_CPUS)
      nt -= MAG_CPU_SYNC_RESERVED_CPUS;
  }
  nt = mag_envcfg_cpu_threads(nt);
  nt = mag_vmax(1, nt);
  mag_log_info("CPU backend: %u worker threads%s", nt, async ? " (async, incl. executor)" : "");
  ctx->telemetry.cpu_workers = nt;
  return mag_cpu_init_interface(err, (mag_device_t **)&self->impl, ctx, nt, async);
}
static mag_status_t mag_cpu_shutdown(mag_error_t *err, mag_backend_t *self) {
  mag_assert2(self->impl);
  mag_cpu_release_interface(self->impl);
  self->impl = NULL;
  return MAG_OK;
}
static mag_u32_t mag_cpu_backend_version(mag_backend_t *backend) { return MAG_CPU_BACKEND_VERSION; }
static mag_u32_t mag_cpu_backend_runtime_version(mag_backend_t *backend) { return MAG_VERSION; }
static const char* mag_cpu_backend_id(mag_backend_t *backend) { return "cpu"; }
static mag_u32_t mag_cpu_backend_num_devices(mag_backend_t *backend) { return 1; }
static mag_u32_t mag_cpu_backend_best_device_idx(mag_backend_t *backend) { return 0; }
mag_device_t *mag_cpu_backend_get_device(mag_backend_t *backend, mag_u32_t idx) {
  return backend->impl;
}

mag_u32_t MAG_BACKEND_SYM_ABI_COOKIE(void) {
  return mag_pack_abi_cookie('M', 'A', 'G', MAG_BACKEND_MODULE_ABI_VER);
}

mag_status_t MAG_BACKEND_SYM_INIT(mag_error_t *err, mag_backend_t **out, mag_context_t *ctx) { /* Create and return interface struct */
  *out = NULL;
  mag_backend_t *backend = (*mag_try_alloc)(NULL, sizeof(*backend)+sizeof(mag_device_t *), 0);
  if (mag_unlikely(!backend))
    return mag_set_error(err, MAG_ERR_OOM, "cpu: failed to allocate backend interface struct.");
  memset(backend, 0, sizeof(*backend)+sizeof(mag_device_t *));
  *backend = (mag_backend_t){
    .impl = NULL,
    .init = &mag_cpu_init,
    .shutdown = &mag_cpu_shutdown,
    .backend_version = &mag_cpu_backend_version,
    .runtime_version = &mag_cpu_backend_runtime_version,
    .id = &mag_cpu_backend_id,
    .num_devices = &mag_cpu_backend_num_devices,
    .best_device_id = &mag_cpu_backend_best_device_idx,
    .get_device = &mag_cpu_backend_get_device,
  };
  *out = backend;
  return MAG_OK;
}

mag_status_t MAG_BACKEND_SYM_SHUTDOWN(mag_error_t *err, mag_backend_t *backend) { /* Free interface struct */
  (*mag_alloc)(backend, 0, 0);
  return MAG_OK;
}

