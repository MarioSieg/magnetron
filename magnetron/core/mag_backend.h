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

#ifndef MAG_BACKEND_H
#define MAG_BACKEND_H

#include "mag_def.h"
#include "mag_rc.h"
#include "mag_operator.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Device interface to any compute backend device (CPU, GPU, TPU etc..) */
typedef struct mag_device_t mag_device_t;

typedef enum mag_transfer_dir_t {
  /* Contiguous tensor copy; dvc is the accelerator that performs the copy (destination for H2D/D2D, source for D2H). */
  MAG_TRANSFER_DIR_H2D,   /* Host-visible storage -> device-local storage. */
  MAG_TRANSFER_DIR_D2H,   /* Device-local storage -> host-visible storage. */
  MAG_TRANSFER_DIR_D2D,   /* Device-local -> device-local (peer; dvc matches destination tensor's device). */
} mag_transfer_dir_t;

typedef enum mag_storage_flags_t {
  MAG_STORAGE_FLAG_NONE = 0,
  MAG_STORAGE_FLAG_BORROWED = 1<<0,       /* Storage memory is borrowed and must not be freed. */
  MAG_STORAGE_FLAG_ACCESS_W = 1<<1,       /* Write access. Enforced at op disaptch time. */
  MAG_STORAGE_FLAG_HOST_VISIBLE = 1<<2,   /* Storage is visible to host (CPU) and can be accessed directly. */
  MAG_STORAGE_FLAG_HOST_ALIASED = 1<<3,    /* Storage is host-aliased outside Magnetron (for example numpy array). */
} mag_storage_flags_t;

typedef mag_u64_t mag_sync_barrier_seq_t; /* Storage command sequence */
#define MAG_SYNC_BARRIER_NONE 0

/* Buffer interface on a compute device */
typedef struct mag_storage_buffer_t mag_storage_buffer_t;
struct mag_storage_buffer_t {
  MAG_RC_INJECT_HEADER;                   /* RC Control block must be first */
  mag_context_t *ctx;                     /* Owning context */
  mag_device_t *device;                   /* Device where the buffer is allocated on */
  mag_storage_flags_t flags;              /* Storage buffer flags. */
  mag_u32_t alignment;                     /* Alignment of buffer. */
  uintptr_t base;                         /* Pointer to buffer on device. Might point to GPU or any other device memory. */
  size_t size;                            /* Size of buffer in bytes. */
  mag_sync_barrier_seq_t prev_write_seq;      /* Async devices: last cmd seq no writing this storage, MAG_SYNC_BARRIER_NONE if none, prod only */
  mag_sync_barrier_seq_t prev_acc_seq;        /* Async devices: last cmd seq no reading or writing this storage, MAG_SYNC_BARRIER_NONE if none, prod only. */
  mag_alignas(MAG_CPU_BUF_INTRUSIVE_CAP) union {
    void *impl;                                             /* Backend specific storage buffer implementation, if any. */
    mag_alignas(MAG_CPU_BUF_INTRUSIVE_CAP) mag_u8_t intrusive_storage[MAG_CPU_BUF_INTRUSIVE_CAP]; /* (CPU only) Intrusive inline st */
  } aux;
};
MAG_RC_OBJECT_IS_VALID(mag_storage_buffer_t);

mag_static_assert(offsetof(mag_storage_buffer_t, aux) % MAG_CPU_BUF_MIN_REQ_ALIGN == 0); /* Ensure aux is properly aligned for intrusive storage. */

typedef struct mag_command_t {
  mag_opcode_t op;
  mag_tensor_t **in;
  mag_u32_t num_in;
  mag_tensor_t **out;
  mag_u32_t num_out;
  const mag_op_params_t *params;
} mag_command_t;

typedef enum mag_device_flags_t {
  MAG_DEVICE_FLAGS_NONE = 0,
  MAG_DEVICE_FLAGS_IS_HOST = 1<<0,  /* Device is the host CPU. */
  MAG_DEVICE_FLAGS_ASYNC = 1<<1,    /* Device executes commands asynchronously. */
} mag_device_flags_t;

/* Device interface to any compute backend device (CPU, GPU, TPU etc..) */
struct mag_device_t {
  void *impl;                                                                                                                   /* Backend specific device implementation, if any. */
  mag_context_t *ctx;                                                                                                           /* Owning context */
  mag_device_id_t id;                                                                                                           /* Device ID, (e.g. cuda:0, cpu, etc..) */
  mag_device_flags_t flags;                                                                                                     /* Device flags. */
  mag_status_t (*submit)(mag_error_t *err, mag_device_t *dvc, const mag_command_t *cmd);                                        /* Submit a command to the device for execution. */
  mag_status_t (*alloc_storage)(mag_error_t *err, mag_device_t *dvc, mag_storage_buffer_t **out, size_t size);                  /* Allocate a storage buffer on the device. */
  void (*manual_seed)(mag_error_t *err, mag_device_t *dvc, mag_u64_t seed);                                                      /* Manually seed the device's RNG. */
  mag_status_t (*transfer)(mag_error_t *err, mag_device_t *dvc, mag_transfer_dir_t dir, mag_tensor_t *src, mag_tensor_t *dst);  /* Transfer data between host and device or between devices. */
  mag_status_t (*sync)(mag_error_t *err, mag_device_t *dvc);                                                                    /* Wait for all commands to finish. */
  mag_status_t (*materialization_barrier)(mag_error_t *err, mag_device_t *dvc, mag_sync_barrier_seq_t seq);                     /* Wait for command 'seq' to finish. */
  bool (*barrier_query)(mag_device_t *dvc, mag_sync_barrier_seq_t seq);                                                         /* Non-blocking check if command 'seq' has finished. */
  char physical_device_name[256];                                                                                               /* Physical device name, (e.g. "RTX 5080", "Threadripper 9980X") */
};

#define MAG_BACKEND_MODULE_ABI_VER 3 /* Changed if the mag_backend_t struct is changed in a non-compatible way. */
typedef struct mag_backend_t mag_backend_t;
struct mag_backend_t {
  mag_context_t *ctx;
  void *impl;
  /* !!! VTABLE - only function pointers below till end end, respect/update AG_BACKEND_VTABLE_* on changes */
  mag_status_t (*init)(mag_error_t *err, mag_backend_t *self, mag_context_t *ctx);
  mag_status_t (*shutdown)(mag_error_t *err, mag_backend_t *self);
  mag_u32_t (*backend_version)(mag_backend_t *bck);
  mag_u32_t (*runtime_version)(mag_backend_t *bck);
  const char *(*id)(mag_backend_t *bck);
  mag_u32_t (*num_devices)(mag_backend_t *bck);
  mag_u32_t (*best_device_id)(mag_backend_t *bck);
  mag_device_t *(*get_device)(mag_backend_t *bck, mag_u32_t idx);
};
#define MAG_BACKEND_VTABLE_START offsetof(mag_backend_t, init)
#define MAG_BACKEND_VTABLE_SIZE ((sizeof(mag_backend_t) - MAG_BACKEND_VTABLE_START)/sizeof(void *))
mag_static_assert(MAG_BACKEND_VTABLE_START % sizeof(void *) == 0);
mag_static_assert(sizeof(mag_backend_t) % sizeof(void *) == 0);
mag_static_assert((MAG_BACKEND_VTABLE_START/sizeof(void *)) + MAG_BACKEND_VTABLE_SIZE == sizeof(mag_backend_t)/sizeof(void *));

#define mag_backend_cat_name(x,y) x##y
#define mag_backend_sym_fn_name(x) mag_backend_cat_name(x, _t)
#define mag_pack_abi_cookie(a,b,c,ver) (((a)&255)|(((b)&255)<<8)|(((c)&255)<<16)|(((ver)&255)<<24))
#define mag_abi_cookie_ver(x) (((x)>>24)&255)

#define MAG_BACKEND_SYM_ABI_COOKIE mag_backend_module_hook_abi_cookie
#define MAG_BACKEND_SYM_FN_ABI_COOKIE mag_backend_sym_fn_name(MAG_BACKEND_SYM_ABI_COOKIE)
#define MAG_BACKEND_SYM_NAME_ABI_COOKIE MAG_STRINGIZE(MAG_BACKEND_SYM_ABI_COOKIE)
typedef mag_u32_t (MAG_BACKEND_SYM_FN_ABI_COOKIE)(void);

#define MAG_BACKEND_SYM_INIT mag_backend_module_hook_init
#define MAG_BACKEND_SYM_FN_INIT mag_backend_sym_fn_name(MAG_BACKEND_SYM_INIT)
#define MAG_BACKEND_SYM_NAME_INIT MAG_STRINGIZE(MAG_BACKEND_SYM_INIT)
typedef mag_status_t (MAG_BACKEND_SYM_FN_INIT)(mag_error_t *, mag_backend_t **, mag_context_t *);

#define MAG_BACKEND_SYM_SHUTDOWN mag_backend_module_hook_shutdown
#define MAG_BACKEND_SYM_FN_SHUTDOWN mag_backend_sym_fn_name(MAG_BACKEND_SYM_SHUTDOWN)
#define MAG_BACKEND_SYM_NAME_SHUTDOWN MAG_STRINGIZE(MAG_BACKEND_SYM_SHUTDOWN)
typedef mag_status_t (MAG_BACKEND_SYM_FN_SHUTDOWN)(mag_error_t *, mag_backend_t *);

#define mag_backend_decl_interface() \
  extern MAG_EXPORT mag_u32_t MAG_BACKEND_SYM_ABI_COOKIE(void); \
  extern MAG_EXPORT mag_status_t MAG_BACKEND_SYM_INIT(mag_error_t *, mag_backend_t **, mag_context_t *); \
  extern MAG_EXPORT mag_status_t MAG_BACKEND_SYM_SHUTDOWN(mag_error_t *, mag_backend_t *)

typedef struct mag_backend_registry_t mag_backend_registry_t;

extern MAG_EXPORT mag_status_t mag_backend_registry_init(mag_error_t *err, mag_context_t *ctx, mag_backend_registry_t **out_reg);
extern MAG_EXPORT mag_backend_t *mag_backend_registry_get_backend(mag_backend_registry_t *reg, mag_backend_type_t type);
extern MAG_EXPORT bool mag_backend_registry_lookup_device_id(mag_backend_registry_t *reg, mag_device_id_t id, mag_backend_t **out_bck, mag_device_t **out_dvc);
extern MAG_EXPORT bool mag_backend_registry_best_device(mag_backend_registry_t *reg, mag_backend_type_t type, mag_backend_t **out_bck, mag_device_t **out_dvc);
extern MAG_EXPORT void mag_backend_registry_manual_seed(mag_backend_registry_t *reg, mag_u64_t seed);
extern MAG_EXPORT mag_status_t mag_backend_registry_sync(mag_error_t *err, mag_backend_registry_t *reg);    /* Sync all devices of all loaded backends - basicall mag_ctx_sync() */
extern MAG_EXPORT mag_status_t mag_backend_registry_shutdown(mag_error_t *err, mag_backend_registry_t *reg);

/* Async storage barriers */
extern MAG_EXPORT mag_status_t mag_sto_sync_barrier_r(mag_error_t *err, mag_storage_buffer_t *sto);   /* R.A.W. barrier */
extern MAG_EXPORT mag_status_t mag_sto_sync_barrier_w(mag_error_t *err, mag_storage_buffer_t *sto);   /* R.A.W. + W.A.W. barrier */
extern MAG_EXPORT bool mag_sto_sync_barrier_raw_query(const mag_storage_buffer_t *sto);               /* Non-blocking check if read barrier is reached */

#ifdef __cplusplus
}
#endif

#endif
