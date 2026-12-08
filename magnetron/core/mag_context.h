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

#ifndef MAG_CONTEXT_H
#define MAG_CONTEXT_H

#include "mag_def.h"
#include "mag_slab.h"
#include "mag_machine.h"
#include "mag_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mag_tls_state_t {
  mag_dtype_t dtype;
  mag_device_id_t device;
  bool no_grad;
} mag_tls_state_t;
mag_static_assert(MAG_DTYPE_FLOAT32 == 0);
mag_static_assert(MAG_BACKEND_TYPE_CPU == 0);

extern MAG_THREAD_LOCAL mag_tls_state_t mag_tls_state; /* Thread local partial state. Needs to be TLS instead of context to enable cross-thread API invocation. */

typedef struct mag_rt_telemetry_t {
  mag_atomic64_t num_alive_tensors;           /* Total tensor instances allocated. */
  mag_atomic64_t num_alive_storages;          /* Total storage buffers allocated. */
  mag_atomic64_t num_created_tensors;         /* Total tensor instances created. */
  mag_atomic64_t num_created_views;
  mag_atomic64_t storage_bytes_allocated;     /* Total bytes allocated for storage buffers. */
  mag_atomic64_t ops_dispatched;              /* Total number of dispatched operations. */
  mag_atomic64_t backward_passes;
  mag_atomic64_t backward_nodes_visited;
  mag_atomic64_t grads_materialized;
  mag_atomic64_t host_waits;                  /* Total number of host waits. */
  mag_atomic64_t host_waits_ns;               /* Total time spent in host waits. */
  mag_atomic64_t queue_full_stalls;           /* Total number of times the device queue was full and submit blocked. */
  mag_u32_t cpu_workers;
} mag_rt_telemetry_t;

#define MAG_SCALAR_CONST_CAP 1024 /* Scalar slot cache count */
mag_static_assert(!(MAG_SCALAR_CONST_CAP&(MAG_SCALAR_CONST_CAP-1)));
#define MAG_SCALAR_CONST_MASK (MAG_SCALAR_CONST_CAP-1)
typedef struct mag_scalar_const_slot_t {
  uintptr_t tagged;       /* tagged ptr with scalar type in low 2 bits 🫩*/
  mag_u64_t bits;          /* Raw value bits */
} mag_scalar_const_slot_t;
mag_static_assert(sizeof(mag_scalar_const_slot_t) == 16);

struct mag_context_t {
  mag_machine_info_t machine;                 /* Machine information. */
  mag_rt_telemetry_t telemetry;               /* Runtime telemetry */
  mag_u64_t boot_timestamp_ns;                 /* Context boot timestamp in ns */
  mag_slab_alloc_t tensor_slab;               /* Tensor headers. */
  mag_slab_alloc_t storage_slab;              /* Storage headers. */
  mag_slab_alloc_t view_meta_slab;            /* View metadata headers. */
  mag_slab_alloc_t au_state_slab;             /* Autodiff states. */
  mag_slab_alloc_t au_state_op_params_slab;   /* Autodiff state op params slab allocator */
  mag_slab_alloc_t cmd_params_slab;          /* Op params slab alloc owned by queued async cmds */
  mag_backend_registry_t *backend_registry;   /* Compute backend registry */
  mag_atomic64_t topo_traversal_epoch;        /* Epoch counter for topological traversal of the computation graph */
  mag_lock_t scalar_const_lock;               /* Guards the scalar constant cache. */
  mag_u32_t scalar_const_count;                /* Occupied slots in scalar_consts. */
  mag_scalar_const_slot_t scalar_consts[MAG_SCALAR_CONST_CAP]; /* Open-addressed cache of shared immutable scalar tensors */
#ifdef MAG_DEBUG
  mag_lock_t leak_lock;                       /* Guards alive_head. */
  mag_tensor_t *alive_head;                   /* List of alive tensors used for leak detection. */
#endif
};

extern void mag_ctx_clear_scalar_consts(mag_context_t *ctx);  /* Releases the cached scalar constants, see mag_scalar_const. */
extern mag_u32_t mag_ctx_num_scalar_consts(mag_context_t *ctx); /* Number of cached scalar constants. */

#ifdef __cplusplus
}
#endif

#endif
