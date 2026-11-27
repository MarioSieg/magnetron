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

#ifndef MAG_CPU_KERNEL_DATA_H
#define MAG_CPU_KERNEL_DATA_H

#include <core/mag_backend.h>
#include <core/mag_prng_philox4x32.h>
#include <core/mag_threadlib.h>

#include "mag_cpu_autotune.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAG_CPU_OP_SCRATCH_SIZE (64<<10) /* Per-op shared scratch for example cross-thread partial acc */

typedef mag_alignas(MAG_DESTRUCTIVE_INTERFERENCE_SIZE) struct mag_tile_sched_t {
  mag_alignas(MAG_DESTRUCTIVE_INTERFERENCE_SIZE) volatile mag_atomic64_t tile_idx;
  mag_alignas(MAG_DESTRUCTIVE_INTERFERENCE_SIZE) volatile mag_atomic64_t arrive;
  void *scratch;
} mag_tile_sched_t;

static inline int64_t mag_tile_sched_acquire_next(mag_tile_sched_t *sched) {
  return mag_atomic64_fetch_add(&sched->tile_idx, 1, MAG_MO_RELAXED);
}

static inline void mag_tile_sched_barrier_once(mag_tile_sched_t *sched, int64_t thread_num) {
  if (thread_num <= 1) return;
  mag_atomic64_fetch_add(&sched->arrive, 1, MAG_MO_ACQ_REL);
  uint32_t spins = 0;
  while (mag_atomic64_load(&sched->arrive, MAG_MO_ACQUIRE) < thread_num) {
    mag_cpu_pause();
    if (++spins > 4096) { mag_curr_thread_yield(); spins = 0; }
  }
}

static inline void mag_tile_sched_barrier_n(mag_tile_sched_t *sched, int64_t thread_num, int64_t k) {
  if (thread_num <= 1) return;
  mag_atomic64_fetch_add(&sched->arrive, 1, MAG_MO_ACQ_REL);
  uint32_t spins = 0;
  while (mag_atomic64_load(&sched->arrive, MAG_MO_ACQUIRE) < k*thread_num) {
    mag_cpu_pause();
    if (++spins > 4096) { mag_curr_thread_yield(); spins = 0; }
  }
}

typedef struct mag_kernel_payload_t {
  const mag_command_t *cmd;
  int64_t thread_num;
  int64_t thread_idx;
  mag_philox4x32_stream_t *prng;
  mag_tile_sched_t *tile_sched;
} mag_kernel_payload_t;

typedef struct mag_kernel_registry_t {
  void (*init)(void);
  void (*deinit)(void);
  mag_status_t (*operators[MAG_OP__NUM][MAG_DTYPE__NUM])(mag_error_t *, const mag_kernel_payload_t *);
  size_t (*vreg_width)(void);
  uint32_t (*crc32c)(const void *buf, size_t nb);
} mag_kernel_registry_t;

#ifdef __cplusplus
}
#endif

#endif
