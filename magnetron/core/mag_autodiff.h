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

#ifndef MAG_AUTODIFF_H
#define MAG_AUTODIFF_H

#include "mag_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAG_AU_STATE_INTRUSIVE_STORAGE_NUM 4 /* How many tensors to store inline before moving to dynamic mem */

/* Autodiff state for parameters */
struct mag_au_state_t {
  MAG_RC_INJECT_HEADER; /* RC Control block must be first */

  mag_context_t *ctx;
  mag_opcode_t op;
  mag_tensor_t **in;
  mag_tensor_t *in_intrusive[MAG_AU_STATE_INTRUSIVE_STORAGE_NUM];
  mag_u32_t num_in;
  mag_u32_t cap_in;
  mag_op_params_t *params;
  mag_tensor_t *grad;
  mag_tensor_t *owner;
  mag_au_state_t **in_nodes;
  mag_au_state_t *in_nodes_intrusive[MAG_AU_STATE_INTRUSIVE_STORAGE_NUM];
  mag_u64_t *in_versions;
  mag_u64_t in_versions_intrusive[MAG_AU_STATE_INTRUSIVE_STORAGE_NUM];
  mag_u64_t owner_version;
  bool retain_grad;
  mag_atomic64_t topo_traversal_epoch; /* Epoch of the traversal that currently own node - CAS accessed */
};
MAG_RC_OBJECT_IS_VALID(mag_au_state_t);

extern mag_au_state_t *mag_au_state_lazy_alloc(mag_au_state_t **au, mag_context_t *ctx);
extern bool mag_au_state_reserve_more_input_cap(mag_au_state_t *au, mag_u32_t extra);
extern bool mag_au_state_set_op_params(mag_au_state_t *au, const mag_op_params_t *params);
extern bool mag_au_state_set_input(mag_au_state_t *au, mag_tensor_t *x);
extern void mag_au_state_clear_inputs(mag_au_state_t *au);
extern mag_u64_t mag_tensor_current_version(const mag_tensor_t *t);
extern bool mag_au_state_output_is_valid(const mag_au_state_t *node);

#ifdef __cplusplus
}
#endif

#endif
