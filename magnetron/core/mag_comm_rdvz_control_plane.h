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

#ifndef MAG_COMM_RDVZ_CONTROL_PLANE_H
#define MAG_COMM_RDVZ_CONTROL_PLANE_H

#include "mag_def.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAG_COMM_SPLIT_NOCOLOR MAG_U32_MAX

typedef struct mag_comm_rendezvous_ops_t mag_comm_rendezvous_ops_t;

typedef struct mag_comm_rendezvous_t {
  const mag_comm_rendezvous_ops_t *ops;
  mag_u32_t rank;
  mag_u32_t size;
  mag_u64_t id;
  mag_u32_t split_seq;
} mag_comm_rendezvous_t;

typedef struct mag_comm_rendezvous_split_plan_t {
  mag_u32_t color;
  mag_u32_t key;
  mag_u32_t seq;
  mag_u64_t child_id;
  mag_u32_t child_rank;
  mag_u32_t child_size;
  const mag_u32_t *ordered_members;
} mag_comm_rendezvous_split_plan_t;

typedef struct mag_comm_rendezvous_desc_t {
  const char *master_addr;
  mag_u16_t master_port;
  mag_u32_t timeout_ms;
  mag_u32_t op_timeout_ms;
  mag_u64_t job_id;
  const char *advertise_addr;
  const char *ifname;
} mag_comm_rendezvous_desc_t;

struct mag_comm_rendezvous_ops_t {
  const char *name;
  mag_status_t (*init)(mag_error_t *err, mag_comm_rendezvous_t **out, mag_u32_t world_rank, mag_u32_t world_size, const mag_comm_rendezvous_desc_t *desc);
  mag_status_t (*split)(mag_error_t *err, mag_comm_rendezvous_t *parent, mag_comm_rendezvous_t **out_child, const mag_comm_rendezvous_split_plan_t *split_plan);
  mag_status_t (*broadcast)(mag_error_t *err, mag_comm_rendezvous_t *rdv, void *buf, size_t nb, mag_u32_t root);
  mag_status_t (*all_gather)(mag_error_t *err, mag_comm_rendezvous_t *rdv, const void *in, void *out, size_t nb);
  mag_status_t (*barrier)(mag_error_t *err, mag_comm_rendezvous_t *rdv);
  void (*abort)(mag_comm_rendezvous_t *rdv);
  void (*shutdown)(mag_comm_rendezvous_t *rdv);
};

typedef struct mag_comm_rendezvous_topology_t {
  mag_u32_t local_rank;
  mag_u32_t local_size;
  mag_u32_t node_rank;
  mag_u32_t num_nodes;
} mag_comm_rendezvous_topology_t;

extern MAG_EXPORT void mag_rendezvous_base_init(mag_comm_rendezvous_t *rdv, const mag_comm_rendezvous_ops_t *ops, mag_u32_t rank, mag_u32_t size, mag_u64_t id);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_hdr_init(mag_error_t *err, const mag_comm_rendezvous_ops_t *ops, mag_comm_rendezvous_t **out, mag_u32_t rank, mag_u32_t size, const mag_comm_rendezvous_desc_t *desc);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_split(mag_error_t *err, mag_comm_rendezvous_t *parent, mag_comm_rendezvous_t **out_child, mag_u32_t color, mag_u32_t key);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_broadcast(mag_error_t *err, mag_comm_rendezvous_t *rdv, void *buf, size_t nb, mag_u32_t root);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_all_gather(mag_error_t *err, mag_comm_rendezvous_t *rdv, const void *in, void *out, size_t nb);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_barrier(mag_error_t *err, mag_comm_rendezvous_t *rdv);
extern MAG_EXPORT void mag_comm_rdvz_abort(mag_comm_rendezvous_t *rdv);
extern MAG_EXPORT void mag_comm_rdvz_destroy(mag_comm_rendezvous_t *rdv);

extern MAG_EXPORT mag_status_t mag_comm_rdvz_topology(mag_error_t *err, mag_comm_rendezvous_t *rdv, mag_comm_rendezvous_topology_t *out);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_split_local(mag_error_t *err, mag_comm_rendezvous_t *rdv, mag_comm_rendezvous_t **out_child);

#ifdef __cplusplus
}
#endif
#endif
