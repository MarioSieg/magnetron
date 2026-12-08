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

#ifndef MAG_COMM_RDVZ_TCP_H
#define MAG_COMM_RDVZ_TCP_H

#include "mag_def.h"
#include "mag_comm_rdvz_control_plane.h"

#ifdef __cplusplus
extern "C" {
#endif

extern MAG_EXPORT const mag_comm_rendezvous_ops_t mag_comm_rdvz_tcp;

extern MAG_EXPORT bool mag_comm_rdvz_is_tcp(const mag_comm_rendezvous_t *rdvz);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_tcp_send(
  mag_error_t *err,
  mag_comm_rendezvous_t *rdvz,
  mag_u32_t dst,
  mag_u32_t tag,
  const void *buf,
  size_t nb
);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_tcp_recv(
  mag_error_t *err,
  mag_comm_rendezvous_t *rdvz,
  mag_u32_t src,
  mag_u32_t tag,
  void *buf,
  size_t nb
);
extern MAG_EXPORT mag_status_t mag_comm_rdvz_tcp_xchg(
  mag_error_t *err,
  mag_comm_rendezvous_t *rdvz,
  mag_u32_t tag,
  mag_u32_t dst,
  const void *send_buf,
  size_t send_nb,
  void *recv_buf,
  size_t recv_nb
);

#ifdef __cplusplus
}
#endif
#endif
