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

#include "mag_autodiff.h"
#include "mag_context.h"
#include "mag_reduce_plan.h"
#include "mag_einsum.h"
#include "mag_u128.h"
#include "mag_alloc.h"
#include "mag_op_dispatch.h"
#include "mag_interp_plan.h"
#include "mag_op_helpers.h"
#include "mag_math.h"
#include "mag_hash.h"
#include "mag_immapi.h"

/* Create a new tensor. The must be created on the same thread as the context. */
mag_status_t mag_empty(mag_error_t *err, mag_tensor_t **out, mag_context_t *ctx, mag_dtype_t type, mag_i64_t rank, const mag_i64_t *shape, mag_device_id_t device) {
  return mag_tensor_init(err, out, ctx, NULL, type, rank, shape, device);
}

extern mag_tensor_t *mag_tensor_init_header(
  mag_context_t *ctx,
  mag_dtype_t type,
  mag_i64_t rank,
  mag_i64_t numel,
  mag_device_t *device,
  mag_storage_buffer_t *storage
);

mag_status_t mag_strided_view(mag_error_t *err, mag_tensor_t **out, mag_context_t *ctx, mag_tensor_t *base, mag_i64_t rank, const mag_i64_t *shape, const mag_i64_t *strides, mag_i64_t offset) {
  *out = NULL;
  if (mag_unlikely(!(rank >= 0 && rank <= MAG_MAX_DIMS)))
    return mag_set_error(err, MAG_ERR_RANK, "strided_view: rank must be in [0, %d], but got %" PRIi64 ".", MAG_MAX_DIMS, rank);
  if (mag_unlikely(offset < 0))
    return mag_set_error(err, MAG_ERR_INDEX, "strided_view: storage offset must be non-negative, but got %" PRIi64 ".", offset);
  if (mag_unlikely(rank > 0 && !(shape && strides)))
    return mag_set_error(err, MAG_ERR_PARAM, "strided_view: shape and strides must not be NULL when rank > 0.");
  mag_i64_t lo=offset;
  mag_i64_t hi=offset;
  mag_i64_t numel=1;
  for (mag_i64_t i=0; i < rank; ++i) {
    if (mag_unlikely(shape[i] < 0))
      return mag_set_error(err, MAG_ERR_DIM, "strided_view: invalid shape at dim %" PRIi64 " (shape=%" PRIi64 "); dimensions must be >= 0.", i, shape[i]);
    mag_i64_t span;
    if (mag_unlikely(mag_mulov64(shape[i]-1, strides[i], &span)))
      return mag_set_error(err, MAG_ERR_DIM, "strided_view: stride span overflowed at dim %" PRIi64 ".", i);
    if (mag_unlikely(mag_mulov64(shape[i], numel, &numel)))
      return mag_set_error(err, MAG_ERR_DIM, "strided_view: element count overflowed at dim %" PRIi64 " (size %" PRIi64 ").", i, shape[i]);
    if (span >= 0) hi += span;
    else lo += span;
  }
  if (numel > 0) {
    mag_i64_t numel_end = (mag_i64_t)(base->storage->size/mag_type_trait(base->meta.dtype)->size);
    if (mag_unlikely(lo < 0))
      return mag_set_error(err, MAG_ERR_BOUNDS, "strided_view: view underflows base tensor storage (start index %" PRIi64 " < 0).", lo);
    if (mag_unlikely(hi >= numel_end))
      return mag_set_error(err, MAG_ERR_BOUNDS, "strided_view: view exceeds base tensor storage (end index %" PRIi64 " >= storage capacity %" PRIi64 ").", hi, numel_end);
  }
  mag_tensor_t *tensor = mag_tensor_init_header(ctx, base->meta.dtype, rank, numel, base->meta.device, NULL); /* Alloc tensor header. */
  if (mag_unlikely(!tensor))
    return mag_set_error(err, MAG_ERR_OOM, "strided_view: failed to allocate tensor header.");
  for (mag_i32_t i=0; i < MAG_MAX_DIMS; ++i) {
    tensor->meta.coords.shape[i] = i < rank && shape ? shape[i] : 1;
    tensor->meta.coords.strides[i] = i < rank && strides ? strides[i] : 1;
  }
  tensor->storage = base->storage;
  mag_rc_incref(base->storage);
  tensor->meta.storage_offset = offset;
  mag_atomic64_store(&tensor->version, mag_atomic64_load(&base->version, MAG_MO_RELAXED), MAG_MO_RELAXED);
  if (!(base->meta.flags & MAG_TFLAG_IS_VIEW)) {
    tensor->view_meta = mag_view_meta_alloc(base);
    if (mag_unlikely(!tensor->view_meta)) {
      mag_tensor_decref(tensor);
      return mag_set_error(err, MAG_ERR_OOM, "strided_view: failed to allocate view metadata.");
    }
  } else {
    tensor->view_meta = base->view_meta;
    mag_rc_incref(tensor->view_meta);
  }
  tensor->meta.flags = base->meta.flags|MAG_TFLAG_IS_VIEW;
  mag_atomic64_fetch_add(&ctx->telemetry.num_created_views, 1, MAG_MO_RELAXED);
  if (mag_ctx_grad_recorder_is_running(ctx) && (base->meta.flags & MAG_TFLAG_REQUIRES_GRAD)) {
    mag_op_params_t params = {0};
    params.strided.rank = rank;
    params.strided.offset = offset;
    if (rank) {
      memcpy(params.strided.shape, shape, rank*sizeof(*shape));
      memcpy(params.strided.strides, strides, rank*sizeof(*strides));
    }
    mag_status_t stat = mag_dispatch(err, MAG_OP_STRIDED_VIEW, false, &base, 1, &tensor, 1, &params);
    if (mag_unlikely(mag_iserr(stat))) { mag_tensor_decref(tensor); return stat; }
  }
  *out = tensor;
  return MAG_OK;
}

mag_status_t mag_empty_like(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *like) {
  return mag_empty(err, out_result, like->ctx, like->meta.dtype, like->meta.coords.rank, like->meta.coords.shape, mag_tensor_device_id(like));
}

mag_status_t mag_empty_scalar(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_device_id_t device) {
  return mag_empty(err, out_result, ctx, type, 0, NULL, device);
}

mag_status_t mag_scalar(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_scalar_t value, mag_device_id_t device) {
  mag_status_t stat = mag_empty_scalar(err, out_result, ctx, type, device);
  if (mag_iserr(stat)) return stat;
  return mag_fill_(err, *out_result, value);
}

#define MAG_SCALAR_CONST_TAG_MASK ((uintptr_t)3)
mag_static_assert(MAG_SCALAR_TYPE_U64 <= 3 && __alignof__(mag_tensor_t) > 3); /* must fit in ptre alignment bits  */

static MAG_AINLINE mag_u64_t mag_scalar_const_key(mag_device_id_t device, mag_dtype_t dtype, mag_scalar_type_t type) {
  return (mag_u64_t)device.is_virtual|(mag_u64_t)device.device_ordinal<<1|(mag_u64_t)device.type<<16|(mag_u64_t)(mag_u8_t)dtype<<24|(mag_u64_t)(mag_u8_t)type<<32;
}

static mag_scalar_const_slot_t *mag_scalar_const_probe(mag_context_t *ctx, mag_u64_t bits, mag_device_id_t device, mag_dtype_t dtype, mag_scalar_type_t type) {
  mag_u32_t i = MAG_SCALAR_CONST_MASK&(mag_u32_t)mag_hmix64(bits^mag_hmix64(mag_scalar_const_key(device, dtype, type)));
  for (;;) {
    mag_scalar_const_slot_t *slot = ctx->scalar_consts + i;
    if (!slot->tagged) return slot;
    if (slot->bits == bits && (slot->tagged&MAG_SCALAR_CONST_TAG_MASK) == (uintptr_t)type) {
      const mag_tensor_t *t = (mag_tensor_t *)(slot->tagged&~(uintptr_t)3);
      if (t->meta.dtype == dtype && mag_device_id_eq(mag_tensor_device_id(t), device)) return slot;
    }
    i = MAG_SCALAR_CONST_MASK&(i+1);
  }
}

static mag_u32_t mag_scalar_const_take_all(mag_context_t *ctx, mag_tensor_t **dead) {
  mag_u32_t n = 0;
  for (mag_u32_t i=0; i < MAG_SCALAR_CONST_CAP; ++i) {
    if (!ctx->scalar_consts[i].tagged) continue;
    dead[n++] = (mag_tensor_t *)((ctx->scalar_consts+i)->tagged&~(uintptr_t)3);
    ctx->scalar_consts[i].tagged = 0;
  }
  ctx->scalar_const_count = 0;
  return n;
}

void mag_ctx_clear_scalar_consts(mag_context_t *ctx) {
  mag_tensor_t *dead[MAG_SCALAR_CONST_CAP];
  mag_lock_acquire(&ctx->scalar_const_lock);
  mag_u32_t n = mag_scalar_const_take_all(ctx, dead);
  mag_lock_release(&ctx->scalar_const_lock);
  for (mag_u32_t i=0; i < n; ++i) mag_tensor_decref(dead[i]);
}

mag_u32_t mag_ctx_num_scalar_consts(mag_context_t *ctx) {
  mag_lock_acquire(&ctx->scalar_const_lock);
  mag_u32_t n = ctx->scalar_const_count;
  mag_lock_release(&ctx->scalar_const_lock);
  return n;
}

mag_status_t mag_scalar_const(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_scalar_t value, mag_device_id_t device) {
  *out_result = NULL;
  mag_u64_t bits = value.value.uint64;
  mag_lock_acquire(&ctx->scalar_const_lock);
  mag_scalar_const_slot_t *slot = mag_scalar_const_probe(ctx, bits, device, type, value.type);
  if (slot->tagged) {
    mag_tensor_t *hit_ullrich = (mag_tensor_t *)(slot->tagged&~(uintptr_t)3);
    mag_tensor_incref(hit_ullrich);
    *out_result = hit_ullrich;
    mag_lock_release(&ctx->scalar_const_lock);
    return MAG_OK;
  }
  mag_lock_release(&ctx->scalar_const_lock);
  mag_tensor_t *fresh = NULL;
  mag_status_t stat = mag_scalar(err, &fresh, ctx, type, value, device);
  if (mag_iserr(stat)) return stat;
  fresh->storage->flags&=~MAG_STORAGE_FLAG_ACCESS_W;
  mag_tensor_t *dead[MAG_SCALAR_CONST_CAP];
  mag_u32_t ndead = 0;
  mag_lock_acquire(&ctx->scalar_const_lock);
  if (ctx->scalar_const_count >= MAG_SCALAR_CONST_CAP/4*3) ndead = mag_scalar_const_take_all(ctx, dead);
  slot = mag_scalar_const_probe(ctx, bits, device, type, value.type);
  if (slot->tagged) {
    dead[ndead++] = fresh;
    fresh = (mag_tensor_t *)(slot->tagged&~(uintptr_t)3);
  } else {
    *slot = (mag_scalar_const_slot_t){.tagged=(uintptr_t)fresh|(uintptr_t)value.type, .bits=bits};
    ++ctx->scalar_const_count;
  }
  mag_tensor_incref(fresh);
  mag_lock_release(&ctx->scalar_const_lock);
  for (mag_u32_t i=0; i < ndead; ++i) mag_tensor_decref(dead[i]);
  *out_result = fresh;
  return MAG_OK;
}

mag_status_t mag_full(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t rank, const mag_i64_t *shape, mag_scalar_t value, mag_device_id_t device) {
  mag_status_t stat = mag_empty(err, out_result, ctx, type, rank, shape, device);
  if (mag_iserr(stat)) return stat;
  return mag_fill_(err, *out_result, value);
}

mag_status_t mag_full_like(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *like, mag_scalar_t value) {
  mag_status_t stat = mag_empty_like(err, out_result, like);
  if (mag_iserr(stat)) return stat;
  return mag_fill_(err, *out_result, value);
}

mag_status_t mag_zeros(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t rank, const mag_i64_t *shape, mag_device_id_t device) {
  return mag_full(err, out_result, ctx, type, rank, shape, mag_scalar_from_uint64(0), device);
}

mag_status_t mag_zeros_like(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *like) {
  return mag_full_like(err, out_result, like, mag_scalar_from_uint64(0));
}

mag_status_t mag_ones(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t rank, const mag_i64_t *shape, mag_device_id_t device) {
  return mag_full(err, out_result, ctx, type, rank, shape, mag_scalar_from_uint64(1), device);
}

mag_status_t mag_ones_like(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *like) {
  return mag_full_like(err, out_result, like, mag_scalar_from_uint64(1));
}

mag_status_t mag_uniform(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t rank, const mag_i64_t *shape, mag_scalar_t min, mag_scalar_t max, mag_device_id_t device) {
  mag_status_t stat = mag_empty(err, out_result, ctx, type, rank, shape, device);
  if (mag_iserr(stat)) return stat;
  return mag_uniform_(err, *out_result, min, max);
}

mag_status_t mag_uniform_like(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *like, mag_scalar_t min, mag_scalar_t max) {
  mag_status_t stat = mag_empty_like(err, out_result, like);
  if (mag_iserr(stat)) return stat;
  return mag_uniform_(err, *out_result, min, max);
}

mag_status_t mag_normal(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t rank, const mag_i64_t *shape, mag_scalar_t mean, mag_scalar_t stddev, mag_device_id_t device) {
  mag_status_t stat = mag_empty(err, out_result, ctx, type, rank, shape, device);
  if (mag_iserr(stat)) return stat;
  return mag_normal_(err, *out_result, mean, stddev);
}

mag_status_t mag_normal_like(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *like, mag_scalar_t mean, mag_scalar_t stddev) {
  mag_status_t stat = mag_empty_like(err, out_result, like);
  if (mag_iserr(stat)) return stat;
  return mag_normal_(err, *out_result, mean, stddev);
}

mag_status_t mag_bernoulli(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_i64_t rank, const mag_i64_t *shape, mag_f64_t p, mag_device_id_t device) {
  mag_status_t stat = mag_empty(err, out_result, ctx, MAG_DTYPE_BOOLEAN, rank, shape, device);
  if (mag_iserr(stat)) return stat;
  return mag_bernoulli_(err, *out_result, p);
}

mag_status_t mag_bernoulli_like(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *like, mag_f64_t p) {
  mag_status_t stat = mag_empty(err, out_result, like->ctx, MAG_DTYPE_BOOLEAN, like->meta.coords.rank, like->meta.coords.shape, mag_tensor_device_id(like));
  if (mag_iserr(stat)) return stat;
  return mag_bernoulli_(err, *out_result, p);
}

mag_status_t mag_broadcast(mag_error_t *err, mag_tensor_t **out, mag_tensor_t *x, mag_i64_t rank, const mag_i64_t *shape) {
  mag_i64_t old_rank = x->meta.coords.rank;
  const mag_i64_t *old_shape = x->meta.coords.shape;
  const mag_i64_t *old_strides = x->meta.coords.strides;
  mag_i64_t new_strides[MAG_MAX_DIMS];
  if (mag_unlikely(rank < old_rank)) {
    return mag_set_error(err, MAG_ERR_RANK, "broadcast: target rank %" PRIi64 " must be >= source rank %" PRIi64 ".", rank, old_rank);
  }
  for (mag_i64_t i=0; i < rank; ++i) {
    mag_i64_t new_ax = rank-1-i;
    mag_i64_t old_ax = old_rank-1-i;
    mag_i64_t new_dim = shape[new_ax];
    if (old_ax < 0) {
      new_strides[new_ax] = 0;
      continue;
    }
    mag_i64_t old_dim = old_shape[old_ax];
    mag_i64_t old_stride = old_strides[old_ax];
    if (mag_unlikely(!(old_dim == new_dim || old_dim == 1))) {
      return mag_set_error(err, MAG_ERR_RANK, "broadcast: cannot broadcast dim of size %" PRIi64 " to %" PRIi64 "; only size-1 dims are broadcastable.", old_dim, new_dim);
    }
    new_strides[new_ax] = old_dim == new_dim ? old_stride : 0;
  }
  return mag_strided_view(
    err,
    out,
    mag_tensor_context(x),
    x,
    rank,
    shape,
    new_strides,
    x->meta.storage_offset
  );
}

mag_status_t mag_expand(mag_error_t *err, mag_tensor_t **out, mag_tensor_t *x, mag_i64_t rank, const mag_i64_t *shape) {
  mag_i64_t old_rank = x->meta.coords.rank;
  const mag_i64_t *old_shape = x->meta.coords.shape;
  if (mag_unlikely(rank < old_rank)) {
    return mag_set_error(
      err, MAG_ERR_RANK,
      "expand: target rank %" PRIi64 " must be >= source rank %" PRIi64 ".",
      rank, old_rank
    );
  }
  mag_i64_t resolved[MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < rank; ++i) {
    mag_i64_t new_ax = rank-1-i;
    mag_i64_t old_ax = old_rank-1-i;
    mag_i64_t dim = shape[new_ax];
    if (dim == -1) {
      if (mag_unlikely(old_ax < 0)) {
        return mag_set_error(
          err, MAG_ERR_PARAM,
          "expand: -1 is not allowed for a newly prepended dimension."
        );
      }
      resolved[new_ax] = old_shape[old_ax];
    } else {
      if (mag_unlikely(dim < 0)) {
        return mag_set_error(
          err, MAG_ERR_PARAM,
          "expand: invalid dimension size %" PRIi64 ".",
          dim
        );
      }
      resolved[new_ax] = dim;
    }
  }
  return mag_broadcast(err, out, x, rank, resolved);
}

mag_status_t mag_arange(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_scalar_t start, mag_scalar_t end, mag_scalar_t step, mag_device_id_t device) {
  *out_result = NULL;
  if (mag_unlikely(!(mag_scalar_same_type(start, end) && mag_scalar_same_type(start, step))))
      return mag_set_error(err, MAG_ERR_PARAM, "arange: start, end and step must have the same scalar type.");
  if (mag_unlikely(!(mag_dtype_bit(type) & MAG_DTYPE_MASK_NUMERIC)))
      return mag_set_error(err, MAG_ERR_PARAM, "arange: requires a numeric dtype.");
  mag_tensor_t *result;
  mag_i64_t numel = 0;
  bool ok = false;
  bool is_signed = mag_type_category_is_signed_integer(type);
  bool is_unsigned = mag_type_category_is_unsigned_integer(type);
  if (is_signed) ok = mag_arange_numel_i64(mag_scalar_as_int64(start), mag_scalar_as_int64(end), mag_scalar_as_int64(step), &numel);
  else if (is_unsigned) ok = mag_arange_numel_u64(mag_scalar_as_uint64(start), mag_scalar_as_uint64(end), mag_scalar_as_uint64(step), &numel);
  else ok = mag_arange_numel_float(mag_scalar_as_float64(start), mag_scalar_as_float64(end), mag_scalar_as_float64(step), &numel);
  if (mag_unlikely(!ok) || numel <= 0)
      return mag_set_error(err, MAG_ERR_PARAM, "arange: invalid start, end or step (produces an empty or invalid range).");
  mag_status_t stat = mag_empty(err, &result, ctx, type, 1, &numel, device);
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {
    .arange = {
      .start = start,
      .step = step
    }
  };
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_ARANGE, NULL, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_ARANGE, false, NULL, 0, &result, 1, &params);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_eye(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, mag_i64_t m, mag_device_id_t device) {
  *out_result = NULL;
  if (mag_unlikely(n < 0))
      return mag_set_error(err, MAG_ERR_PARAM, "eye: n must be >= 0, but got %" PRIi64 ".", n);
  if (mag_unlikely(m < 0))
      return mag_set_error(err, MAG_ERR_PARAM, "eye: m must be >= 0, but got %" PRIi64 ".", m);
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_empty(err, &result, ctx, type, 2, (mag_i64_t[2]){n, m}, device);
  if (mag_iserr(stat)) return stat;
  if (mag_likely(n > 0 && m > 0)) {
    stat = mag_check_dtype_and_device_compat(err, MAG_OP_EYE, NULL, 0);
    if (mag_iserr(stat)) return stat;
    stat = mag_dispatch(err, MAG_OP_EYE, false, NULL, 0, &result, 1, NULL);
    if (mag_iserr(stat)) return stat;
  }
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_linspace(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_scalar_t start, mag_scalar_t end, mag_i64_t steps, mag_device_id_t device) {
  *out_result = NULL;
  if (mag_unlikely(steps <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "linspace: steps must be > 0, but got %" PRIi64 ".", steps);
  if (mag_unlikely(!mag_scalar_same_type(start, end)))
      return mag_set_error(err, MAG_ERR_PARAM, "linspace: start and end must have the same scalar type.");
  if (mag_unlikely(!(mag_dtype_bit(type) & MAG_DTYPE_MASK_NUMERIC)))
      return mag_set_error(err, MAG_ERR_PARAM, "linspace: requires a numeric dtype.");
  if (steps == 1) return mag_full(err, out_result, ctx, type, 1, &steps, start, device);
  mag_scalar_t step = mag_scalar_from_float64((mag_scalar_as_float64(end) - mag_scalar_as_float64(start))/(mag_f64_t)(steps - 1));
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *idx = mag__arange(&s, ctx, type, 0, steps, 1, device);
  mag_tensor_t *r = mag__add(&s, mag__mul(&s, idx, mag__scalar_of(&s, ctx, type, step, device)), mag__scalar_of(&s, ctx, type, start, device));
  return mag_imm_finalize(&s, out_result, r);
}

mag_status_t mag_meshgrid(mag_error_t *err, mag_tensor_t **out_results, mag_tensor_t **tensors, size_t count) {
  if (mag_unlikely(!(out_results != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "meshgrid: out_results must not be NULL.");
  if (mag_unlikely(!(tensors != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "meshgrid: tensors must not be NULL.");
  if (mag_unlikely(count <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "meshgrid: expected at least one tensor.");
  if (mag_unlikely(!(count <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "meshgrid: tensor count %zu exceeds maximum rank %d.", count, MAG_MAX_DIMS);
  for (size_t i=0; i < count; ++i) {
    out_results[i] = NULL;
    if (mag_unlikely(!(tensors[i] != NULL)))
        return mag_set_error(err, MAG_ERR_PARAM, "meshgrid: tensors[%zu] must not be NULL.", i);
    if (mag_unlikely(!(tensors[i]->meta.coords.rank == 1)))
        return mag_set_error(err, MAG_ERR_RANK, "meshgrid: tensors[%zu] must be 1-D, but got rank %" PRIi64 ".", i, tensors[i]->meta.coords.rank);
  }
  mag_i64_t full_shape[MAG_MAX_DIMS];
  for (size_t i=0; i < count; ++i)
    full_shape[i] = tensors[i]->meta.coords.shape[0];
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *grids[MAG_MAX_DIMS];
  for (size_t i=0; i < count; ++i) {
    mag_i64_t view_shape[MAG_MAX_DIMS];
    for (size_t dim=0; dim < count; ++dim)
      view_shape[dim] = 1;
    view_shape[i] = full_shape[i];
    grids[i] = mag__expand(&s, mag__view(&s, tensors[i], view_shape, (mag_i64_t)count), (mag_i64_t)count, full_shape);
  }
  if (mag_imm_ok(&s))
    for (size_t i=0; i < count; ++i)
      mag_imm_yield(&s, out_results+i, grids[i]);
  return mag_imm_end(&s);
}

mag_status_t mag_rand_perm(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, mag_device_id_t device) {
  *out_result = NULL;
  if (mag_unlikely(!(mag_dtype_bit(type) & MAG_DTYPE_MASK_INTEGER)))
      return mag_set_error(err, MAG_ERR_PARAM, "rand_perm: requires an integer dtype.");
  mag_tensor_t *result;
  mag_status_t stat = mag_empty(err, &result, ctx, type, 1, &n, device);
  if (mag_iserr(stat)) return stat;
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_RAND_PERM, NULL, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_RAND_PERM, false, NULL, 0, &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_clone(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) {
  *out_result = NULL;
  mag_tensor_t *result;
  mag_status_t stat = mag_empty_like(err, &result, x);
  if (mag_iserr(stat)) return stat;
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_CLONE, &x, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_CLONE, false, &x, 1, &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_cast(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_dtype_t dst_type) {
  if (x->meta.dtype == dst_type) {
    mag_tensor_incref(x);
    *out_result = x;
    return MAG_OK;
  }
  *out_result = NULL;
  mag_tensor_t *result;
  mag_status_t stat = mag_empty_layout_like(err, &result, x->ctx, dst_type, x->meta.coords.rank, x->meta.coords.shape, mag_tensor_device_id(x), &x, 1);
  if (mag_iserr(stat)) return stat;
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_CAST, &x, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_CAST, false, &x, 1, &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

static mag_status_t mag_transfer_dense(
  mag_error_t *err,
  mag_tensor_t *dst,
  mag_tensor_t *src
) {
  if (mag_unlikely(!(dst->storage->flags & MAG_STORAGE_FLAG_ACCESS_W)))
    return mag_set_error(err, MAG_ERR_PARAM, "transfer: destination is read-only (a shared scalar constant or a read-only borrowed buffer).");
  mag_device_t *src_dvc = src->meta.device;
  mag_device_t *dst_dvc = dst->meta.device;
  mag_i32_t tra_flags=0;
  if (src->storage->flags&MAG_STORAGE_FLAG_HOST_VISIBLE) tra_flags|=0x1;
  if (dst->storage->flags&MAG_STORAGE_FLAG_HOST_VISIBLE) tra_flags|=0x2;
  mag_status_t stat = MAG_OK; /* Await async r/w hazard */
  if (tra_flags&0x1) stat = mag_sto_sync_barrier_r(err, src->storage);
  if (mag_isok(stat) && tra_flags&0x2) stat = mag_sto_sync_barrier_w(err, dst->storage);
  if (mag_iserr(stat)) return stat;
  if (tra_flags == 0x3) {
    memcpy((void *)mag_tensor_data_ptr_mut(dst), (const void *)mag_tensor_data_ptr(src), mag_tensor_numbytes(src));
    return MAG_OK;
  }
  mag_device_t *dvc = NULL;
  mag_transfer_dir_t transfer;
  switch (tra_flags) {
    case 0x1: dvc = dst_dvc; transfer = MAG_TRANSFER_DIR_H2D; break;
    case 0x2: dvc = src_dvc; transfer = MAG_TRANSFER_DIR_D2H; break;
    default: dvc = dst_dvc; transfer = MAG_TRANSFER_DIR_D2D; break;
  }
  if (mag_unlikely(!dvc->transfer))
    return mag_set_error(err, MAG_ERR_STATE, "transfer: target device does not implement tensor transfer.");
  return (*dvc->transfer)(err, dvc, transfer, src, dst);
}

mag_status_t mag_transfer_(mag_error_t *err, mag_tensor_t *dst, mag_tensor_t *src) {
  if (mag_unlikely(!(dst && src)))
    return mag_set_error(err, MAG_ERR_PARAM, "transfer: source and destination tensors must not be NULL.");
  if (mag_unlikely(!mag_tensor_is_shape_eq(dst, src)))
    return mag_set_error(err, MAG_ERR_PARAM, "transfer: source and destination must have the same shape.");
  if (mag_unlikely(dst->meta.dtype != src->meta.dtype))
    return mag_set_error(err, MAG_ERR_PARAM, "transfer: source and destination must have the same dtype, but got %s and %s.", mag_type_trait(src->meta.dtype)->name, mag_type_trait(dst->meta.dtype)->name);
  mag_device_id_t src_id = mag_tensor_device_id(src);
  mag_device_id_t dst_id = mag_tensor_device_id(dst);
  if (src_id.type == dst_id.type && src_id.device_ordinal == dst_id.device_ordinal)
    return mag_copy_(err, dst, src);
  mag_tensor_t *xc = NULL;
  mag_status_t stat = mag_contiguous(err, &xc, src);
  if (mag_iserr(stat)) return stat;
  if (!dst->meta.storage_offset && mag_tensor_is_contiguous(dst)) {
    stat = mag_transfer_dense(err, dst, xc);
    mag_tensor_decref(xc);
    return stat;
  }
  mag_tensor_t *tmp = NULL;
  stat = mag_empty(err, &tmp, dst->ctx, xc->meta.dtype, xc->meta.coords.rank, xc->meta.coords.shape, dst_id);
  if (mag_iserr(stat)) goto cleanup;
  stat = mag_transfer_dense(err, tmp, xc);
  if (mag_iserr(stat)) goto cleanup;
  stat = mag_copy_(err, dst, tmp);
cleanup:
  if (tmp) mag_tensor_decref(tmp);
  mag_tensor_decref(xc);
  return stat;
}

mag_status_t mag_transfer(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_device_id_t device) {
  *out_result = NULL;
  mag_device_id_t src_id = mag_tensor_device_id(x);
  if (src_id.type == device.type && src_id.device_ordinal == device.device_ordinal) {
    mag_rc_incref(x);
    *out_result = x;
    return MAG_OK;
  }
  mag_tensor_t *out = NULL;
  mag_status_t stat = mag_empty(err, &out, x->ctx, x->meta.dtype, x->meta.coords.rank, x->meta.coords.shape, device);
  if (mag_iserr(stat)) return stat;
  stat = mag_transfer_(err, out, x);
  if (mag_iserr(stat)) {
    mag_tensor_decref(out);
    return stat;
  }
  *out_result = out;
  return MAG_OK;
}

mag_status_t mag_view(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  if (mag_unlikely(!(rank >= 0 && rank <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "view: rank must be in [0, %d], but got %" PRIi64 ".", MAG_MAX_DIMS, rank);
  mag_status_t stat;
  if (rank == 0) {
    if (mag_unlikely(x->meta.numel != 1))
        return mag_set_error(err, MAG_ERR_PARAM, "view: rank-0 view is only allowed on tensors with a single element, but got %" PRIi64 " elements.", x->meta.numel);
    stat = mag_strided_view(err, &result, x->ctx, x, 0, NULL, NULL, x->meta.storage_offset);
    if (mag_iserr(stat)) return stat;
  } else {
    if (mag_unlikely(!(dims != NULL)))
        return mag_set_error(err, MAG_ERR_PARAM, "view: dims must not be NULL when rank > 0.");
    mag_i64_t oshape[MAG_MAX_DIMS] = {0};
    memcpy(oshape, dims, rank*sizeof(*dims));
    mag_i64_t shape[MAG_MAX_DIMS];
    stat = mag_infer_missing_dim(err, &shape, oshape, rank, x->meta.numel);
    if (mag_iserr(stat)) return stat;
    mag_i64_t strides[MAG_MAX_DIMS];
    if (rank == x->meta.coords.rank && !memcmp(shape, x->meta.coords.shape, rank*sizeof(*shape))) { /* Stride strategy: same shape as base */
      memcpy(strides, x->meta.coords.strides, rank*sizeof(*shape));
    } else if (rank >= 2 && rank == x->meta.coords.rank+1 && shape[rank-2]*shape[rank-1] == x->meta.coords.shape[x->meta.coords.rank-1] && !memcmp(shape, x->meta.coords.shape, (rank-2)*sizeof(*shape))) { /* Stride strategy: last dim only. Only valid when the leading dims are untouched and just the last one splits in two, else the base strides below do not carry over. */
      memcpy(strides, x->meta.coords.strides, (rank-2)*sizeof(*strides));
      strides[rank-2] = x->meta.coords.strides[x->meta.coords.rank-1]*shape[rank-1];
      strides[rank-1] = x->meta.coords.strides[x->meta.coords.rank-1];
    } else if (mag_tensor_is_contiguous(x)) { /* Stride strategy: contiguous row-major */
      strides[rank-1] = 1;
      for (mag_i64_t i=rank-2; i >= 0; --i) {
        if (mag_unlikely(mag_mulov64(shape[i+1], strides[i+1], strides+i)))
            return mag_set_error(err, MAG_ERR_DIM, "view: stride computation overflowed at dim %" PRIi64 ".", i);
      }
    } else { /* Stride strategy: solve generic strides */
      stat = mag_solve_view_strides(err, &strides, x->meta.coords.shape, x->meta.coords.strides, x->meta.coords.rank, shape, rank);
      if (mag_iserr(stat)) return stat;
    }
    stat = mag_strided_view(err, &result, x->ctx, x, rank, shape, strides, x->meta.storage_offset);
    if (mag_iserr(stat)) return stat;
  }
  *out_result = result;
  return MAG_OK;
}

static mag_status_t mag_reinterpret_cast_flat_storage_1d(mag_error_t *err, mag_tensor_t **out, mag_tensor_t *x, mag_dtype_t dtype) {
  *out = NULL;
  mag_context_t *ctx = x->ctx;
  mag_i64_t numel = (mag_i64_t)(x->storage->size/mag_type_trait(dtype)->size);
  mag_tensor_t *tensor = mag_tensor_init_header(ctx, dtype, 1, numel, x->meta.device, NULL);
  if (mag_unlikely(!tensor))
    return mag_set_error(err, MAG_ERR_OOM, "reinterpret_view: failed to allocate tensor header.");
  for (mag_i32_t i=0; i < MAG_MAX_DIMS; ++i) {
    tensor->meta.coords.shape[i] = 1;
    tensor->meta.coords.strides[i] = 1;
  }
  tensor->meta.coords.shape[0] = numel;
  tensor->storage = x->storage;
  mag_rc_incref(x->storage);
  tensor->meta.storage_offset = 0;
  mag_atomic64_store(&tensor->version, mag_atomic64_load(&x->version, MAG_MO_RELAXED), MAG_MO_RELAXED);
  if (!(x->meta.flags & MAG_TFLAG_IS_VIEW)) {
    tensor->view_meta = mag_view_meta_alloc(x);
    if (mag_unlikely(!tensor->view_meta)) {
      mag_tensor_decref(tensor);
      return mag_set_error(err, MAG_ERR_OOM, "reinterpret_view: failed to allocate view metadata.");
    }
  } else {
    tensor->view_meta = x->view_meta;
    mag_rc_incref(tensor->view_meta);
  }
  tensor->meta.flags = x->meta.flags|MAG_TFLAG_IS_VIEW;
  mag_atomic64_fetch_add(&ctx->telemetry.num_created_views, 1, MAG_MO_RELAXED);
  *out = tensor;
  return MAG_OK;
}

mag_status_t mag_reinterpret_view(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_dtype_t dtype, const mag_i64_t *dims, mag_i64_t rank) {
  *out_result = NULL;
  if (mag_unlikely((unsigned)dtype >= MAG_DTYPE__NUM))
    return mag_set_error(err, MAG_ERR_PARAM, "reinterpret_view: invalid dtype id %d.", (mag_i32_t)dtype);
  if (dtype == x->meta.dtype)
    return mag_view(err, out_result, x, dims, rank);
  if (mag_unlikely(!(rank >= 0 && rank <= MAG_MAX_DIMS)))
    return mag_set_error(err, MAG_ERR_RANK, "reinterpret_view: rank must be in [0, %d], but got %" PRIi64 ".", MAG_MAX_DIMS, rank);
  if (mag_unlikely(rank > 0 && !dims))
    return mag_set_error(err, MAG_ERR_PARAM, "reinterpret_view: dims must not be NULL when rank > 0.");
  if (mag_unlikely(x->meta.flags & MAG_TFLAG_REQUIRES_GRAD))
    return mag_set_error(err, MAG_ERR_AUTOGRAD, "reinterpret_view: cannot reinterpret the bytes of a tensor that requires grad, must be detached.");
  const mag_type_traits_t *ot = mag_type_trait(x->meta.dtype);
  const mag_type_traits_t *nt = mag_type_trait(dtype);
  mag_i64_t osz = (mag_i64_t)ot->size;
  mag_i64_t nsz = (mag_i64_t)nt->size;
  mag_i64_t xr = x->meta.coords.rank;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t strides[MAG_MAX_DIMS];
  if (xr == 0) {
    if (mag_unlikely(osz != nsz))
      return mag_set_error(err, MAG_ERR_SHAPE, "reinterpret_view: a rank-0 %s tensor is %" PRIi64 " bytes, which is not one %s element (%" PRIi64 " bytes).", ot->name, osz, nt->name, nsz);
  } else {
    if (mag_unlikely(x->meta.coords.strides[xr-1] != 1 && x->meta.coords.shape[xr-1] != 1))
      return mag_set_error(err, MAG_ERR_STRIDES, "reinterpret_view: the innermost dimension must be unit-stride, but dim %" PRIi64 " has stride %" PRIi64 "; reinterpretation regroups adjacent bytes, so call contiguous() first.", xr-1, x->meta.coords.strides[xr-1]);
    memcpy(shape, x->meta.coords.shape, (size_t)xr*sizeof(*shape));
    memcpy(strides, x->meta.coords.strides, (size_t)xr*sizeof(*strides));
    mag_i64_t inner;
    if (mag_unlikely(mag_mulov64(shape[xr-1], osz, &inner)))
      return mag_set_error(err, MAG_ERR_DIM, "reinterpret_view: innermost byte size overflowed (%" PRIi64 " elements of %" PRIi64 " bytes).", shape[xr-1], osz);
    if (mag_unlikely(inner%nsz))
      return mag_set_error(err, MAG_ERR_SHAPE, "reinterpret_view: the innermost dimension is %" PRIi64 " %s elements (%" PRIi64 " bytes), which is not a whole number of %s elements (%" PRIi64 " bytes each).", shape[xr-1], ot->name, inner, nt->name, nsz);
    shape[xr-1] = inner/nsz;
    strides[xr-1] = 1;
    for (mag_i64_t i=0; i < xr-1; ++i) {
      mag_i64_t sb;
      if (mag_unlikely(mag_mulov64(strides[i], osz, &sb)))
        return mag_set_error(err, MAG_ERR_DIM, "reinterpret_view: stride overflowed at dim %" PRIi64 ".", i);
      if (mag_unlikely(sb % nsz))
        return mag_set_error(err, MAG_ERR_STRIDES, "reinterpret_view: stride %" PRIi64 " at dim %" PRIi64 " spans %" PRIi64 " bytes, which is not a multiple of the %" PRIi64 "-byte %s element size.", strides[i], i, sb, nsz, nt->name);
      strides[i] = sb/nsz;
    }
  }
  mag_i64_t byte_off;
  if (mag_unlikely(mag_mulov64(x->meta.storage_offset, osz, &byte_off)))
    return mag_set_error(err, MAG_ERR_DIM, "reinterpret_view: storage byte offset overflowed (offset=%" PRIi64 ", element size=%" PRIi64 ").", x->meta.storage_offset, osz);
  if (mag_unlikely(byte_off%nsz))
    return mag_set_error(err, MAG_ERR_PARAM, "reinterpret_view: base starts at byte %" PRIi64 " of its storage, which is not a multiple of the %" PRIi64 "-byte %s element size.", byte_off, nsz, nt->name);
  uintptr_t addr = x->storage->base + (uintptr_t)byte_off;
  if (mag_unlikely(addr % nt->alignment))
    return mag_set_error(err, MAG_ERR_PARAM, "reinterpret_view: address 0x%" PRIxPTR " is not %zu-byte aligned for %s.", addr, nt->alignment, nt->name);
  mag_tensor_t *flat = NULL;
  mag_status_t stat = mag_reinterpret_cast_flat_storage_1d(err, &flat, x, dtype);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *geometry = NULL;
  stat = mag_strided_view(err, &geometry, x->ctx, flat, xr, xr ? shape : NULL, xr ? strides : NULL, byte_off/nsz);
  mag_tensor_decref(flat);
  if (mag_iserr(stat)) return stat;
  stat = mag_view(err, out_result, geometry, dims, rank);
  mag_tensor_decref(geometry);
  return stat;
}

mag_status_t mag_reshape(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_status_t stat = mag_infer_missing_dim(err, &shape, dims, rank, x->meta.numel);
  if (mag_iserr(stat)) return stat;
  if (x->meta.coords.rank == rank && !memcmp(x->meta.coords.shape, shape, sizeof(*dims)*rank)) {
    mag_rc_incref(x);
    *out_result = x;
    return MAG_OK;
  }
  if (mag_tensor_is_contiguous(x) || mag_tensor_can_view(x, shape, rank))
    return mag_view(err, out_result, x, shape, rank);
  stat = mag_contiguous(err, &result, x);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *reshaped = NULL;
  stat = mag_view(err, &reshaped, result, shape, rank);
  mag_rc_decref(result);
  if (mag_iserr(stat)) return stat;
  *out_result = reshaped;
  return MAG_OK;
}

mag_status_t mag_view_slice(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim, mag_i64_t start, mag_i64_t len, mag_i64_t step) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "slice: cannot slice a scalar tensor.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "slice: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  if (mag_unlikely(step <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "slice: step must be > 0, but got %" PRIi64 ".", step);
  mag_i64_t sz = x->meta.coords.shape[dim];
  mag_norm_axis(&start, sz);
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t strides[MAG_MAX_DIMS];
  memcpy(shape, x->meta.coords.shape, rank*sizeof(*shape));
  memcpy(strides, x->meta.coords.strides, rank*sizeof(*strides));
  if (len == 0) {
    if (mag_unlikely(!(0 <= start && start <= sz)))
      return mag_set_error(err, MAG_ERR_PARAM, "slice: start %" PRIi64 " is out of bounds for dim %" PRIi64 " of size %" PRIi64 ".", start, dim, sz);
    shape[dim] = 0;
    return mag_strided_view(err, out_result, x->ctx, x, rank, shape, strides, x->meta.storage_offset);
  }
  if (mag_unlikely(!(0 <= start && start < sz)))
      return mag_set_error(err, MAG_ERR_PARAM, "slice: start %" PRIi64 " is out of bounds for dim %" PRIi64 " of size %" PRIi64 ".", start, dim, sz);
  if (len < 0) len = (mag_i64_t)mag_uint128_ceildiv((mag_u64_t)(sz-start), (mag_u64_t)step);
  if (mag_unlikely(len <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "slice: length must be > 0, but got %" PRIi64 ".", len);
  mag_i64_t last = start + (len - 1)*step;
  if (mag_unlikely(!(0 <= last && last < sz)))
      return mag_set_error(err, MAG_ERR_PARAM, "slice: end index %" PRIi64 " exceeds size %" PRIi64 " on dim %" PRIi64 ".", last, sz, dim);
  shape[dim] = len;
  strides[dim] = x->meta.coords.strides[dim] * step;
  mag_i64_t offset = x->meta.storage_offset + start*x->meta.coords.strides[dim];
  return mag_strided_view(err, out_result, x->ctx, x, rank, shape, strides, offset);
}

mag_status_t mag_transpose(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim1, mag_i64_t dim2) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  if (mag_unlikely(x->meta.coords.rank < 2))
      return mag_set_error(err, MAG_ERR_PARAM, "transpose: requires rank >= 2, but got %" PRIi64 ".", x->meta.coords.rank);
  if (mag_unlikely(dim1 == dim2))
      return mag_set_error(err, MAG_ERR_PARAM, "transpose: axes must differ, but got dim1 == dim2 == %" PRIi64 ".", dim1);
  mag_i64_t ra = x->meta.coords.rank;
  mag_i64_t ax0 = dim1;
  mag_i64_t ax1 = dim2;
  mag_norm_axis(&ax0, ra);
  mag_norm_axis(&ax1, ra);
  if (mag_unlikely(!(ax0 >= 0 && ax0 < ra)))
      return mag_set_error(err, MAG_ERR_PARAM, "transpose: axis %" PRIi64 " is out of range for rank %" PRIi64 ".", dim1, ra);
  if (mag_unlikely(!(ax1 >= 0 && ax1 < ra)))
      return mag_set_error(err, MAG_ERR_PARAM, "transpose: axis %" PRIi64 " is out of range for rank %" PRIi64 ".", dim2, ra);
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t stride[MAG_MAX_DIMS];
  memcpy(shape, x->meta.coords.shape, sizeof shape);
  memcpy(stride, x->meta.coords.strides, sizeof stride);
  mag_swap(mag_i64_t, shape[ax0], shape[ax1]);
  mag_swap(mag_i64_t, stride[ax0], stride[ax1]);
  (void)result;
  return mag_strided_view(err, out_result, x->ctx, x, x->meta.coords.rank, shape, stride, x->meta.storage_offset);
}

mag_status_t mag_T(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) {
  mag_i64_t rank = mag_tensor_rank(x);
  if (rank < 2) {
    mag_rc_incref(x);
    *out_result = x;
    return MAG_OK;
  }
  if (rank == 2) return mag_transpose(err, out_result, x, 0, 1);
  mag_i64_t dims[MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < rank; ++i)
    dims[i] = rank-1-i;
  return mag_permute(err, out_result, x, dims, rank);
}

mag_status_t mag_permute(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  if (mag_unlikely(!(rank >= 0 && rank <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "permute: rank must be in [0, %d], but got %" PRIi64 ".", MAG_MAX_DIMS, rank);
  mag_i64_t axes[MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < rank; ++i) axes[i] = dims[i];

  for (mag_i64_t i=0; i < rank; ++i)
  for (mag_i64_t j=i+1; j < rank; ++j)
    if (mag_unlikely(axes[i] == axes[j]))
      return mag_set_error(err, MAG_ERR_PARAM, "permute: duplicate axis %" PRIi64 " at positions %" PRIi64 " and %" PRIi64 ".", axes[i], i, j);

  mag_i64_t shape[MAG_MAX_DIMS] = {0};
  mag_i64_t stride[MAG_MAX_DIMS] = {0};
  for (mag_i64_t i=0; i < rank; ++i) {
    shape[i] = x->meta.coords.shape[axes[i]];
    stride[i] = x->meta.coords.strides[axes[i]];
  }
  (void)result;
  return mag_strided_view(err, out_result, x->ctx, x, x->meta.coords.rank, shape, stride, x->meta.storage_offset);
}

mag_status_t mag_flip(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t ndims) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  mag_i64_t ra = x->meta.coords.rank;
  if (mag_unlikely(!(ndims >= 0 && ndims <= ra)))
      return mag_set_error(err, MAG_ERR_PARAM, "flip: number of axes must be in [0, %" PRIi64 "], but got %" PRIi64 ".", ra, ndims);
  mag_i64_t axes[MAG_MAX_DIMS];
  mag_u64_t seen=0;
  mag_static_assert(MAG_MAX_DIMS <= (sizeof(seen)<<3));
  for (mag_i64_t i=0; i < ndims; ++i) {
    mag_i64_t ax = dims[i];
    mag_norm_axis(&ax, ra);
    if (mag_unlikely(!(ax >= 0 && ax < ra)))
      return mag_set_error(err, MAG_ERR_PARAM, "flip: axis %" PRIi64 " is out of range for rank %" PRIi64 ".", dims[i], ra);
    if (mag_unlikely(seen&(1ull<<ax)))
      return mag_set_error(err, MAG_ERR_PARAM, "flip: axis %" PRIi64 " appears more than once.", ax);
    seen|=(1ull<<ax);
    axes[i] = ax;
  }
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t stride[MAG_MAX_DIMS];
  memcpy(shape, x->meta.coords.shape, sizeof shape);
  memcpy(stride, x->meta.coords.strides, sizeof stride);
  mag_i64_t offset = x->meta.storage_offset;
  for (mag_i64_t i=0; i < ndims; ++i) {
    mag_i64_t ax = axes[i];
    if (x->meta.coords.shape[ax] > 0)
      offset += (x->meta.coords.shape[ax]-1)*x->meta.coords.strides[ax];
    stride[ax] = -x->meta.coords.strides[ax];
  }
  (void)result;
  return mag_strided_view(err, out_result, x->ctx, x, ra, shape, stride, offset);
}

mag_status_t mag_contiguous(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) {
  if (!x->meta.storage_offset && mag_tensor_is_contiguous(x)) {
    mag_rc_incref(x);
    *out_result = x;
    return MAG_OK;
  }
  return mag_clone(err, out_result, x);
}

mag_status_t mag_squeeze_all(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (!rank) return mag_view(err, out_result, x, x->meta.coords.shape, 0);
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t nrank = 0;
  for (mag_i64_t i=0; i < rank; ++i) {
    mag_i64_t sz = x->meta.coords.shape[i];
    if (sz != 1) shape[nrank++] = sz;
  }
  return nrank == rank ? mag_view(err, out_result, x, x->meta.coords.shape, rank) : mag_view(err, out_result, x, shape, nrank);
}

mag_status_t mag_squeeze_dim(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "squeeze: cannot squeeze a scalar tensor.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "squeeze: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  mag_i64_t sz = x->meta.coords.shape[dim];
  if (sz != 1) return mag_view(err, out_result, x, x->meta.coords.shape, rank);
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t nrank = 0;
  for (mag_i64_t i=0; i < rank; ++i) {
    if (i == dim) continue;
    shape[nrank++] = x->meta.coords.shape[i];
  }
  return mag_view(err, out_result, x, shape, nrank);
}

mag_status_t mag_unsqueeze(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  mag_i64_t nrank = rank+1;
  if (mag_unlikely(!(nrank <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "unsqueeze: result would exceed the maximum rank of %d.", MAG_MAX_DIMS);
  mag_norm_axis(&dim, nrank);
  if (mag_unlikely(!(0 <= dim && dim < nrank)))
      return mag_set_error(err, MAG_ERR_RANK, "unsqueeze: dim %" PRIi64 " is out of range for new rank %" PRIi64 ".", dim, nrank);
  mag_i64_t shape[MAG_MAX_DIMS];
  for (mag_i64_t i=0, j=0; i < nrank; ++i)
    shape[i] = i == dim ? 1 : x->meta.coords.shape[j++];
  return mag_view(err, out_result, x, shape, nrank);
}

mag_status_t mag_flatten(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t start_dim, mag_i64_t end_dim) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (!rank) return mag_view(err, out_result, x, x->meta.coords.shape, 0);
  mag_norm_axis(&start_dim, rank);
  mag_norm_axis(&end_dim, rank);
  if (mag_unlikely(!(0 <= start_dim && start_dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "flatten: start_dim %" PRIi64 " is out of range for rank %" PRIi64 ".", start_dim, rank);
  if (mag_unlikely(!(0 <= end_dim && end_dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "flatten: end_dim %" PRIi64 " is out of range for rank %" PRIi64 ".", end_dim, rank);
  if (mag_unlikely(start_dim > end_dim))
      return mag_set_error(err, MAG_ERR_PARAM, "flatten: start_dim must be <= end_dim, but got %" PRIi64 " > %" PRIi64 ".", start_dim, end_dim);
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t nrank = 0;
  for (mag_i64_t i=0; i < start_dim; ++i) shape[nrank++] = x->meta.coords.shape[i];
  mag_i64_t sz=1;
  for (mag_i64_t i=start_dim; i <= end_dim; ++i) sz *= x->meta.coords.shape[i];
  shape[nrank++] = sz;
  for (mag_i64_t i=end_dim+1; i < rank; ++i) shape[nrank++] = x->meta.coords.shape[i];
  if (mag_unlikely(!(nrank <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "flatten: result rank %" PRIi64 " exceeds the maximum rank of %d.", nrank, MAG_MAX_DIMS);
  mag_status_t stat = mag_view(err, out_result, x, shape, nrank); /* Try view first */
  if (mag_iserr(stat))
    stat = mag_reshape(err, out_result, x, shape, nrank);
  return stat;
}

mag_status_t mag_unflatten(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim, const mag_i64_t *sizes, mag_i64_t sizes_rank) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(sizes_rank <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "unflatten: sizes must contain at least one dimension.");
  if (mag_unlikely(!(sizes != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "unflatten: sizes must not be NULL.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "unflatten: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  if (mag_unlikely(!(sizes_rank <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "unflatten: sizes rank %" PRIi64 " exceeds the maximum rank of %d.", sizes_rank, MAG_MAX_DIMS);
  mag_i64_t nr = rank-1+sizes_rank;
  if (mag_unlikely(!(nr <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "unflatten: result rank %" PRIi64 " exceeds the maximum rank of %d.", nr, MAG_MAX_DIMS);
  mag_i64_t resolved[MAG_MAX_DIMS];
  mag_status_t stat = mag_infer_missing_dim(
    err,
    &resolved,
    sizes,
    sizes_rank,
    x->meta.coords.shape[dim]
  );
  if (mag_iserr(stat)) return stat;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t k=0;
  for (mag_i64_t i=0; i < dim; ++i) shape[k++] = x->meta.coords.shape[i];
  for (mag_i64_t i=0; i < sizes_rank; ++i) shape[k++] = resolved[i];
  for (mag_i64_t i=dim+1; i < rank; ++i) shape[k++] = x->meta.coords.shape[i];
  stat = mag_view(err, out_result, x, shape, nr);
  if (mag_iserr(stat)) {
    mag_error_t ignored = {0};
    stat = mag_reshape(&ignored, out_result, x, shape, nr);
    if (mag_iserr(stat))
      stat = mag_reshape(err, out_result, x, shape, nr);
  }
  return stat;
}

mag_status_t mag_narrow(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim, mag_i64_t start, mag_i64_t length) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "narrow: cannot narrow a scalar tensor.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "narrow: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  if (mag_unlikely(length < 0))
      return mag_set_error(err, MAG_ERR_PARAM, "narrow: length must be >= 0, but got %" PRIi64 ".", length);
  mag_i64_t sz = x->meta.coords.shape[dim];
  mag_norm_axis(&start, sz);
  if (mag_unlikely(!(start >= 0 && start <= sz)))
      return mag_set_error(err, MAG_ERR_PARAM, "narrow: start %" PRIi64 " is out of bounds for dim of size %" PRIi64 ".", start, sz);
  mag_i64_t end = start+length;
  if (mag_unlikely(!(end <= sz)))
      return mag_set_error(err, MAG_ERR_PARAM, "narrow: range [%" PRIi64 ", %" PRIi64 ") exceeds dim size %" PRIi64 ".", start, end, sz);
  return mag_view_slice(err, out_result, x, dim, start, length, 1);
}

mag_status_t mag_movedim(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t src, mag_i64_t dst) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "movedim: cannot apply movedim to a scalar tensor.");
  mag_norm_axis(&src, rank);
  mag_norm_axis(&dst, rank);
  if (mag_unlikely(!(0 <= src && src < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "movedim: source dim %" PRIi64 " is out of range for rank %" PRIi64 ".", src, rank);
  if (mag_unlikely(!(0 <= dst && dst < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "movedim: destination dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dst, rank);
  if (src == dst)
    return mag_view(err, out_result, x, x->meta.coords.shape, rank);
  mag_i64_t perm[MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < rank; ++i) perm[i] = i;
  mag_i64_t tmp = perm[src];
  if (src < dst) {
    for (mag_i64_t i=src; i < dst; ++i) perm[i] = perm[i+1];
    perm[dst] = tmp;
  } else {
    for (mag_i64_t i=src; i > dst; --i) perm[i] = perm[i-1];
    perm[dst] = tmp;
  }
  return mag_permute(err, out_result, x, perm, rank);
}

mag_status_t mag_select(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim, mag_i64_t index) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "select: cannot select from a scalar tensor.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "select: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  mag_i64_t sz = x->meta.coords.shape[dim];
  mag_norm_axis(&index, sz);
  if (mag_unlikely(!(0 <= index && index < sz)))
      return mag_set_error(err, MAG_ERR_PARAM, "select: index %" PRIi64 " is out of bounds for dim of size %" PRIi64 ".", index, sz);
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_i64_t strides[MAG_MAX_DIMS];
  mag_i64_t ra=0;
  for (mag_i64_t i=0; i < rank; ++i) {
    if (i == dim) continue;
    shape[ra] = x->meta.coords.shape[i];
    strides[ra++] = x->meta.coords.strides[i];
  }
  mag_i64_t offset = x->meta.storage_offset + index*x->meta.coords.strides[dim];
  return mag_strided_view(err, out_result, x->ctx, x, ra, ra ? shape : NULL, ra ? strides : NULL, offset);
}

mag_status_t mag_split(mag_error_t *err, mag_tensor_t **outs, mag_i64_t num_splits, mag_tensor_t *x, mag_i64_t split_size, mag_i64_t dim) {
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(!(split_size > 0)))
      return mag_set_error(err, MAG_ERR_PARAM, "split: split_size must be > 0, but got %" PRIi64 ".", split_size);
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "split: cannot split a scalar tensor.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "split: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  mag_i64_t sz = x->meta.coords.shape[dim];
  mag_i64_t expected_chunks = 0;
  if (sz > 0) expected_chunks = (mag_i64_t)mag_uint128_ceildiv((mag_u64_t)sz, (mag_u64_t)split_size);
  if (mag_unlikely(!(num_splits >= 0)))
      return mag_set_error(err, MAG_ERR_PARAM, "split: number of splits must be >= 0, but got %" PRIi64 ".", num_splits);
  if (mag_unlikely(!(num_splits == expected_chunks)))
      return mag_set_error(err, MAG_ERR_PARAM, "split: number of splits (%" PRIi64 ") does not match the expected chunk count (%" PRIi64 ").", num_splits, expected_chunks);
  if (!num_splits) return MAG_OK;
  for (mag_i64_t i=0; i < num_splits; ++i) outs[i] = NULL;
  mag_i64_t start = 0;
  for (mag_i64_t i=0; i < num_splits; ++i) {
    mag_i64_t remaining = sz - start;
    mag_i64_t length = remaining < split_size ? remaining : split_size;  /* min */
    mag_status_t stat = mag_view_slice(err, outs+i, x, dim, start, length, 1);
    if (mag_iserr(stat)) {
      for (mag_i64_t j=0; j < i; ++j) {
        mag_tensor_decref(outs[j]);
        outs[j] = NULL;
      }
      return stat;
    }
    start += length;
  }
  return MAG_OK;
}

mag_status_t mag_unbind(mag_error_t *err, mag_tensor_t **outs, mag_i64_t num_outs, mag_tensor_t *x, mag_i64_t dim) {
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "unbind: cannot unbind a scalar tensor.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_RANK, "unbind: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  mag_i64_t ax = x->meta.coords.shape[dim];
  if (mag_unlikely(!(num_outs == ax)))
      return mag_set_error(err, MAG_ERR_PARAM, "unbind: number of outputs (%" PRIi64 ") does not match the size of dim (%" PRIi64 ").", num_outs, ax);
  if (!num_outs) return MAG_OK;
  memset(outs, 0, sizeof(*outs)*num_outs);
  for (mag_i64_t i=0; i < num_outs; ++i) {
    mag_status_t stat = mag_select(err, outs+i, x, dim, i);
    if (mag_iserr(stat)) {
      for (mag_i64_t j=0; j < i; ++j) {
        mag_tensor_decref(outs[j]);
        outs[j] = NULL;
      }
      return stat;
    }
  }
  return MAG_OK;
}

mag_status_t mag_mean(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return mag_op_stub_reduction(err, out_result, MAG_OP_MEAN, x, dims, rank, keepdim);
}

mag_status_t mag_minima(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return mag_op_stub_reduction(err, out_result, MAG_OP_MINIMA, x, dims, rank, keepdim);
}

mag_status_t mag_maxima(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return mag_op_stub_reduction(err, out_result, MAG_OP_MAXIMA, x, dims, rank, keepdim);
}

mag_status_t mag_argmin(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return mag_op_stub_reduction(err, out_result, MAG_OP_ARGMIN, x, dims, rank, keepdim);
}

mag_status_t mag_argmax(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return mag_op_stub_reduction(err, out_result, MAG_OP_ARGMAX, x, dims, rank, keepdim);
}

static mag_status_t reduce_cast_proxy(mag_error_t *err, mag_tensor_t **out_result, mag_opcode_t op, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  if (x->meta.dtype != MAG_DTYPE_BOOLEAN)
    return mag_op_stub_reduction(err, out_result, op, x, dims, rank, keepdim);
  mag_tensor_t *xi = NULL;
  mag_status_t stat = mag_cast(err, &xi, x, MAG_DTYPE_INT64); /* boolean tensors are reduced as int64 */
  if (mag_iserr(stat)) return stat;
  stat = mag_op_stub_reduction(err, out_result, op, xi, dims, rank, keepdim);
  mag_tensor_decref(xi);
  return stat;
}

mag_status_t mag_sum(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return reduce_cast_proxy(err, out_result, MAG_OP_SUM, x, dims, rank, keepdim);
}

mag_status_t mag_prod(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return reduce_cast_proxy(err, out_result, MAG_OP_PROD, x, dims, rank, keepdim);
}

static mag_status_t mag_minmax_dim(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t dim, bool keepdim, bool is_max) {
  *out_values = NULL;
  *out_indices = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank == 0))
    return mag_set_error(err, MAG_ERR_RANK, "%s: requires a tensor with rank > 0; use the full reduction for scalars.", is_max ? "max" : "min");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(dim >= 0 && dim < rank)))
    return mag_set_error(err, MAG_ERR_DIM, "%s: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", is_max ? "max" : "min", dim, rank);
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *idx = is_max ? mag__argmax(&s, x, &dim, 1, true) : mag__argmin(&s, x, &dim, 1, true);
  mag_tensor_t *vals = mag__gather(&s, x, dim, idx);
  if (!keepdim) {
    vals = mag__squeeze_dim(&s, vals, dim);
    idx = mag__squeeze_dim(&s, idx, dim);
  }
  if (mag_imm_ok(&s)) {
    mag_imm_yield(&s, out_values, vals);
    mag_imm_yield(&s, out_indices, idx);
  }
  return mag_imm_end(&s);
}

mag_status_t mag_max_dim(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t dim, bool keepdim) {
  return mag_minmax_dim(err, out_values, out_indices, x, dim, keepdim, true);
}

mag_status_t mag_min_dim(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t dim, bool keepdim) {
  return mag_minmax_dim(err, out_values, out_indices, x, dim, keepdim, false);
}

mag_status_t mag_all(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return mag_op_stub_reduction(err, out_result, MAG_OP_ALL, x, dims, rank, keepdim);
}

mag_status_t mag_any(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *dims, mag_i64_t rank, bool keepdim) {
  return mag_op_stub_reduction(err, out_result, MAG_OP_ANY, x, dims, rank, keepdim);
}

mag_status_t mag_topk(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t k, mag_i64_t dim, bool largest, bool sorted) {
  *out_values = NULL;
  *out_indices = NULL;
  if (mag_unlikely(!x))
      return mag_set_error(err, MAG_ERR_PARAM, "topk: input tensor must not be NULL.");
  mag_context_t *ctx = x->ctx;
  if (mag_unlikely(k <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "topk: k must be > 0, but got %" PRIi64 ".", k);
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_RANK, "topk: requires a tensor with rank > 0.");
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
      return mag_set_error(err, MAG_ERR_DIM, "topk: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  mag_i64_t dim_size = x->meta.coords.shape[dim];
  if (mag_unlikely(k > dim_size))
      return mag_set_error(err, MAG_ERR_PARAM, "topk: k (%" PRIi64 ") must be <= the size of dim %" PRIi64 " (%" PRIi64 ").", k, dim, dim_size);
  mag_i64_t shape[MAG_MAX_DIMS];
  memcpy(shape, x->meta.coords.shape, sizeof(*shape)*rank);
  shape[dim] = k;
  mag_tensor_t *values = NULL;
  mag_tensor_t *indices = NULL;
  mag_status_t stat = mag_empty(err, &values, ctx, x->meta.dtype, rank, shape, mag_tensor_device_id(x));
  if (mag_iserr(stat)) return stat;
  stat = mag_empty(err, &indices, ctx, MAG_DTYPE_INT64, rank, shape, mag_tensor_device_id(x));
  if (mag_iserr(stat)) {
    mag_tensor_decref(values);
    return stat;
  }
  mag_op_params_t params = {
    .topk = {
      .k = k,
      .dim = dim,
      .largest = largest,
      .sorted = sorted
    }
  };
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_TOPK, &x, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_TOPK, false, &x, 1, (mag_tensor_t*[2]){values, indices}, 2, &params);
  if (mag_iserr(stat)) return stat;
  *out_values = values;
  *out_indices = indices;
  return MAG_OK;
}

static mag_status_t mag_op_stub_sort(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_opcode_t op, const char *name, mag_tensor_t *x, mag_i64_t dim, bool descending, bool stable) {
  if (out_values) *out_values = NULL;
  *out_indices = NULL;
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: input tensor must not be NULL.", name);
  mag_context_t *ctx = x->ctx;
  mag_i64_t rank = x->meta.coords.rank;
  mag_status_t stat = mag_check_dtype_and_device_compat(err, op, &x, 0);
  if (mag_iserr(stat)) return stat;
  if (rank == 0) {
    if (mag_unlikely(dim != 0 && dim != -1))
      return mag_set_error(err, MAG_ERR_DIM, "%s: dim %" PRIi64 " is out of range for rank 0.", name, dim);
    mag_tensor_t *values = NULL;
    mag_tensor_t *indices = NULL;
    if (out_values) {
      stat = mag_clone(err, &values, x);
      if (mag_iserr(stat)) return stat;
    }
    stat = mag_zeros(err, &indices, ctx, MAG_DTYPE_INT64, 0, NULL, mag_tensor_device_id(x));
    if (mag_iserr(stat)) {
      if (values) mag_tensor_decref(values);
      return stat;
    }
    if (out_values) *out_values = values;
    *out_indices = indices;
    return MAG_OK;
  }
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(0 <= dim && dim < rank)))
    return mag_set_error(err, MAG_ERR_DIM, "%s: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", name, dim, rank);
  mag_tensor_t *values = NULL;
  mag_tensor_t *indices = NULL;
  if (out_values) {
    stat = mag_empty(err, &values, ctx, x->meta.dtype, rank, x->meta.coords.shape, mag_tensor_device_id(x));
    if (mag_iserr(stat)) return stat;
  }
  stat = mag_empty(err, &indices, ctx, MAG_DTYPE_INT64, rank, x->meta.coords.shape, mag_tensor_device_id(x));
  if (mag_iserr(stat)) {
    if (values) mag_tensor_decref(values);
    return stat;
  }
  mag_op_params_t params = {
    .sort = {
      .dim = dim,
      .descending = descending,
      .stable = stable
    }
  };
  mag_tensor_t *outs[2];
  mag_u32_t num_out;
  if (values) {
    outs[0] = values;
    outs[1] = indices;
    num_out = 2;
  } else {
    outs[0] = indices;
    num_out = 1;
  }
  stat = mag_dispatch(err, op, false, &x, 1, outs, num_out, &params);
  if (mag_iserr(stat)) {
    if (values) mag_tensor_decref(values);
    mag_tensor_decref(indices);
    return stat;
  }
  if (out_values) *out_values = values;
  *out_indices = indices;
  return MAG_OK;
}

mag_status_t mag_sort(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t dim, bool descending, bool stable) {
  return mag_op_stub_sort(err, out_values, out_indices, MAG_OP_SORT, "sort", x, dim, descending, stable);
}

mag_status_t mag_argsort(mag_error_t *err, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t dim, bool descending, bool stable) {
  return mag_op_stub_sort(err, NULL, out_indices, MAG_OP_ARGSORT, "argsort", x, dim, descending, stable);
}

static mag_status_t mag_bincount_range(mag_error_t *err, mag_tensor_t *x, mag_opcode_t op, mag_i64_t *out_value) {
  mag_tensor_t *red = NULL;
  mag_status_t stat = op == MAG_OP_MINIMA ? mag_minima(err, &red, x, NULL, 0, false) : mag_maxima(err, &red, x, NULL, 0, false);
  if (mag_iserr(stat)) return stat;
  mag_scalar_t sc;
  stat = mag_tensor_item(err, red, &sc);
  mag_tensor_decref(red);
  if (mag_iserr(stat)) return stat;
  *out_value = mag_scalar_as_int64(sc);
  return MAG_OK;
}

mag_status_t mag_bincount(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *weights, mag_i64_t min_len) {
  *out_result = NULL;
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "bincount: input tensor must not be NULL.");
  mag_context_t *ctx = x->ctx;
  if (mag_unlikely(x->meta.coords.rank != 1))
    return mag_set_error(err, MAG_ERR_RANK, "bincount: input must be 1D, but got rank %" PRIi64 ".", x->meta.coords.rank);
  if (mag_unlikely(!mag_type_category_is_integer(x->meta.dtype)))
    return mag_set_error(err, MAG_ERR_PARAM, "bincount: input must have an integer dtype, but got '%s'.", mag_type_trait(x->meta.dtype)->name);
  if (mag_unlikely(min_len < 0))
    return mag_set_error(err, MAG_ERR_PARAM, "bincount: minlength must be >= 0, but got %" PRIi64 ".", min_len);
  if (weights) {
    if (mag_unlikely(weights->meta.coords.rank != 1 || weights->meta.numel != x->meta.numel))
      return mag_set_error(err, MAG_ERR_SHAPE, "bincount: weights must be 1D with the same length as the input (%" PRIi64 "), but got rank %" PRIi64 " with %" PRIi64 " elements.", x->meta.numel, weights->meta.coords.rank, weights->meta.numel);
    if (mag_unlikely(!mag_device_id_eq(mag_tensor_device_id(x), mag_tensor_device_id(weights))))
      return mag_set_error(err, MAG_ERR_DEVICE, "bincount: input and weights must be on the same device.");
    if (mag_unlikely(weights->meta.dtype == MAG_DTYPE_BOOLEAN))
      return mag_set_error(err, MAG_ERR_PARAM, "bincount: weights must have a numeric dtype.");
  }
  mag_tensor_t *xi = NULL;
  mag_tensor_t *w = NULL;
  mag_tensor_t *result = NULL;
  mag_status_t stat;
  if (x->meta.dtype == MAG_DTYPE_INT64) {
    xi = x;
    mag_tensor_incref(xi);
  } else {
    stat = mag_cast(err, &xi, x, MAG_DTYPE_INT64);
    if (mag_iserr(stat)) return stat;
  }
  if (weights) {
    if (mag_type_category_is_floating_point(weights->meta.dtype)) {
      w = weights;
      mag_tensor_incref(w);
    } else {
      stat = mag_cast(err, &w, weights, MAG_DTYPE_FLOAT32);
      if (mag_iserr(stat)) goto cleanup;
    }
  }
  mag_i64_t bins = min_len;
  if (x->meta.numel > 0) {
    mag_i64_t lo, hi;
    stat = mag_bincount_range(err, xi, MAG_OP_MINIMA, &lo);
    if (mag_iserr(stat)) goto cleanup;
    if (mag_unlikely(lo < 0)) {
      stat = mag_set_error(err, MAG_ERR_PARAM, "bincount: input must be non-negative, but contains %" PRIi64 ".", lo);
      goto cleanup;
    }
    stat = mag_bincount_range(err, xi, MAG_OP_MAXIMA, &hi);
    if (mag_iserr(stat)) goto cleanup;
    bins = mag_vmax(bins, hi + 1);
  }
  mag_dtype_t out_type = w ? w->meta.dtype : MAG_DTYPE_INT64;
  stat = mag_zeros(err, &result, ctx, out_type, 1, &bins, mag_tensor_device_id(x));
  if (mag_iserr(stat)) goto cleanup;
  {
    mag_tensor_t *ins[2] = {xi, w};
    mag_u32_t num_in = w ? 2 : 1;
    mag_op_params_t params = { .bincount = { .minlength = min_len } };
    stat = mag_check_dtype_and_device_compat(err, MAG_OP_BINCOUNT, ins, num_in);
    if (mag_iserr(stat)) goto cleanup;
    stat = mag_dispatch(err, MAG_OP_BINCOUNT, false, ins, num_in, &result, 1, &params);
    if (mag_iserr(stat)) goto cleanup;
  }
  *out_result = result;
  result = NULL;
cleanup:
  if (result) mag_tensor_decref(result);
  if (w) mag_tensor_decref(w);
  if (xi) mag_tensor_decref(xi);
  return stat;
}

mag_status_t mag_nonzero(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) {
  *out_result = NULL;
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "nonzero: input tensor must not be NULL.");
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_NONZERO, &x, 0);
  if (mag_iserr(stat)) return stat;
  mag_context_t *ctx = x->ctx;
  mag_device_id_t dev = mag_tensor_device_id(x);
  mag_tensor_t *count = NULL;
  stat = mag_empty_scalar(err, &count, ctx, MAG_DTYPE_INT64, dev);
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = { .nonzero = { .count_only = true } }; /* pass 1: count NZ elements, required to allocate result tensor */
  stat = mag_dispatch(err, MAG_OP_NONZERO, false, &x, 1, &count, 1, &params);
  if (mag_iserr(stat)) {
    mag_tensor_decref(count);
    return stat;
  }
  mag_scalar_t sc;
  stat = mag_tensor_item(err, count, &sc);
  mag_tensor_decref(count);
  if (mag_iserr(stat)) return stat;
  mag_i64_t shape[2] = {mag_scalar_as_int64(sc), x->meta.coords.rank};
  mag_tensor_t *result = NULL;
  stat = mag_empty(err, &result, ctx, MAG_DTYPE_INT64, 2, shape, dev);
  if (mag_iserr(stat)) return stat;
  params.nonzero.count_only = false; /* now actually NZ get elements */
  stat = mag_dispatch(err, MAG_OP_NONZERO, false, &x, 1, &result, 1, &params);
  if (mag_iserr(stat)) {
    mag_tensor_decref(result);
    return stat;
  }
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_cusum(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim) {
  return mag_op_stub_cu(err, out_result, MAG_OP_CUSUM, "sum", x, dim);
}

mag_status_t mag_cuprod(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim) {
  return mag_op_stub_cu(err, out_result, MAG_OP_CUPROD, "prod", x, dim);
}

mag_status_t mag_cumax(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t dim) {
  return mag_op_stub_cu_ex(err, out_values, out_indices, MAG_OP_CUMAX, "max", x, dim);
}

mag_status_t mag_cumin(mag_error_t *err, mag_tensor_t **out_values, mag_tensor_t **out_indices, mag_tensor_t *x, mag_i64_t dim) {
  return mag_op_stub_cu_ex(err, out_values, out_indices, MAG_OP_CUMIN, "min", x, dim);
}

mag_status_t mag_outer(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  *out_result = NULL;
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "outer: first input tensor must not be NULL.");
  if (mag_unlikely(!y))
    return mag_set_error(err, MAG_ERR_PARAM, "outer: second input tensor must not be NULL.");
  if (mag_unlikely(x->meta.coords.rank != 1))
    return mag_set_error(err, MAG_ERR_RANK, "outer: first input must be 1D, but got rank %" PRIi64 ".", x->meta.coords.rank);
  if (mag_unlikely(y->meta.coords.rank != 1))
    return mag_set_error(err, MAG_ERR_RANK, "outer: second input must be 1D, but got rank %" PRIi64 ".", y->meta.coords.rank);
  if (mag_unlikely(!mag_device_id_eq(mag_tensor_device_id(x), mag_tensor_device_id(y))))
    return mag_set_error(err, MAG_ERR_DEVICE, "outer: input tensors must be on the same device.");
  mag_imm_t s;
  mag_imm_start(&s, err);
  return mag_imm_finalize(&s, out_result, mag__mul(&s, mag__unsqueeze(&s, x, 1), mag__unsqueeze(&s, y, 0)));
}

#define mag_impl_unary_pair(name, op) \
  mag_status_t mag_##name(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t* x) { return mag_op_stub_unary(err, out_result, MAG_OP_##op, x, NULL, false); } \
  mag_status_t mag_##name##_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t* x) { return mag_op_stub_unary(err, out_result, MAG_OP_##op, x, NULL, true); }

mag_impl_unary_pair(not, NOT)
mag_impl_unary_pair(abs, ABS)
mag_impl_unary_pair(sgn, SGN)
mag_impl_unary_pair(neg, NEG)
mag_impl_unary_pair(log, LOG)
mag_impl_unary_pair(log10, LOG10)
mag_impl_unary_pair(log1p, LOG1P)
mag_impl_unary_pair(log2, LOG2)
mag_impl_unary_pair(sqr, SQR)
mag_impl_unary_pair(rcp, RCP)
mag_impl_unary_pair(sqrt, SQRT)
mag_impl_unary_pair(rsqrt, RSQRT)
mag_impl_unary_pair(sin, SIN)
mag_impl_unary_pair(cos, COS)
mag_impl_unary_pair(tan, TAN)
mag_impl_unary_pair(sinh, SINH)
mag_impl_unary_pair(cosh, COSH)
mag_impl_unary_pair(tanh, TANH)
mag_impl_unary_pair(asin, ASIN)
mag_impl_unary_pair(acos, ACOS)
mag_impl_unary_pair(atan, ATAN)
mag_impl_unary_pair(asinh, ASINH)
mag_impl_unary_pair(acosh, ACOSH)
mag_impl_unary_pair(atanh, ATANH)
mag_impl_unary_pair(step, STEP)
mag_impl_unary_pair(erf, ERF)
mag_impl_unary_pair(erfc, ERFC)
mag_impl_unary_pair(exp, EXP)
mag_impl_unary_pair(exp2, EXP2)
mag_impl_unary_pair(expm1, EXPM1)
mag_impl_unary_pair(floor, FLOOR)
mag_impl_unary_pair(ceil, CEIL)
mag_impl_unary_pair(round, ROUND)
mag_impl_unary_pair(trunc, TRUNC)
static mag_tensor_t *mag__softmax_lastdim(mag_imm_t *s, mag_tensor_t *x) {
  if (!mag_imm_ok(s)) return NULL;
  mag_tensor_t *r = NULL;
  return mag_imm_track(s, mag_op_stub_unary(s->err_sink, &r, MAG_OP_SOFTMAX, x, NULL, false), &r);
}

mag_status_t mag_softmax_dim(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  if (rank == 0) return mag_op_stub_unary(err, out_result, MAG_OP_SOFTMAX, x, NULL, false);
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(dim >= 0 && dim < rank)))
    return mag_set_error(err, MAG_ERR_DIM, "softmax: dim %" PRIi64 " is out of range for rank %" PRIi64 ".", dim, rank);
  mag_imm_t s;
  mag_imm_start(&s, err);
  if (dim == rank-1)
    return mag_imm_finalize(&s, out_result, mag__softmax_lastdim(&s, mag__contiguous(&s, x)));
  if (mag_tensor_is_floating_point_typed(x) && mag_tensor_is_contiguous(x) && !x->meta.storage_offset
    && mag_tensor_device_id(x).type == MAG_BACKEND_TYPE_CPU
    && !(mag_ctx_grad_recorder_is_running(x->ctx) && mag_tensor_requires_grad(x))) {
    mag_imm_end(&s);
    mag_op_params_t params = {.softmax = {.dim1 = dim+1}};
    return mag_op_stub_unary(err, out_result, MAG_OP_SOFTMAX, x, &params, false);
  }
  size_t mark = mag_imm_mark(&s);
  mag_tensor_t *y = mag__softmax_lastdim(&s, mag__contiguous(&s, mag__transpose(&s, x, dim, rank-1)));
  mag_imm_collect(&s, mark, y, NULL);
  return mag_imm_finalize(&s, out_result, mag__contiguous(&s, mag__transpose(&s, y, dim, rank-1)));
}

mag_status_t mag_softmax_dim_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim) {
  *out_result = NULL;
  mag_i64_t rank = x->meta.coords.rank;
  mag_i64_t d = dim;
  if (rank > 0) mag_norm_axis(&d, rank);
  if ((rank == 0 || d == rank-1) && mag_tensor_is_contiguous(x))
    return mag_op_stub_unary(err, out_result, MAG_OP_SOFTMAX, x, NULL, true);
  mag_tensor_t *y = NULL;
  mag_status_t stat = mag_softmax_dim(err, &y, x, dim);
  if (mag_iserr(stat)) return stat;
  stat = mag_copy_(err, x, y);
  mag_tensor_decref(y);
  if (mag_iserr(stat)) return stat;
  mag_tensor_incref(x);
  *out_result = x;
  return MAG_OK;
}

mag_status_t mag_softmax(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) { return mag_softmax_dim(err, out_result, x, -1); }
mag_status_t mag_softmax_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) { return mag_softmax_dim_(err, out_result, x, -1); }

mag_impl_unary_pair(sigmoid, SIGMOID)
mag_impl_unary_pair(hard_sigmoid, HARD_SIGMOID)
mag_impl_unary_pair(silu, SILU)
mag_impl_unary_pair(softplus, SOFTPLUS)
mag_impl_unary_pair(relu, RELU)
mag_impl_unary_pair(gelu, GELU)
mag_impl_unary_pair(gelu_approx, GELU_APPROX)

#undef mag_impl_unary_pair

static mag_status_t mag_pad_nonneg(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *pad, mag_i64_t pad_len, mag_pad_mode_t mode, mag_scalar_t value);

mag_status_t mag_pad(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *pad, mag_i64_t pad_len, mag_pad_mode_t mode, mag_scalar_t value) {
  *out_result = NULL;
  if (mag_unlikely(!x))
      return mag_set_error(err, MAG_ERR_PARAM, "pad: input tensor must not be NULL.");
  bool any_neg = false;
  for (mag_i64_t i=0; i < pad_len; ++i) any_neg |= pad[i] < 0;
  if (!any_neg) return mag_pad_nonneg(err, out_result, x, pad, pad_len, mode, value);
  if (mag_unlikely(mode != MAG_PAD_MODE_CONSTANT))
      return mag_set_error(err, MAG_ERR_PARAM, "pad: negative padding (cropping) is only supported in constant mode.");
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(pad_len > (rank<<1)))
      return mag_set_error(err, MAG_ERR_PARAM, "pad: expected at most %" PRIi64 " padding values for rank %" PRIi64 ", but got %" PRIi64 ".", 2*rank, rank, pad_len);
  mag_i64_t pos[2*MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < pad_len; ++i) pos[i] = pad[i] > 0 ? pad[i] : 0;
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *src = x;
  for (mag_i64_t dx=0; dx < rank && mag_imm_ok(&s); ++dx) {
    mag_i64_t idx = (rank-1-dx)<<1;
    mag_i64_t pre = idx < pad_len ? pad[idx] : 0;
    mag_i64_t post = idx+1 < pad_len ? pad[idx+1] : 0;
    if (pre >= 0 && post >= 0) continue;
    mag_i64_t start = pre < 0 ? -pre : 0;
    mag_i64_t len = src->meta.coords.shape[dx] - start + (post < 0 ? post : 0);
    if (mag_unlikely(len < 0)) {
      mag_imm_check(&s, mag_set_error(err, MAG_ERR_PARAM, "pad: negative padding on dim %" PRIi64 " crops more than the dim size %" PRIi64 ".", dx, x->meta.coords.shape[dx]));
      break;
    }
    src = mag__narrow(&s, src, dx, start, len);
  }
  if (mag_imm_ok(&s)) mag_imm_check(&s, mag_pad_nonneg(err, out_result, src, pos, pad_len, mode, value));
  return mag_imm_end(&s);
}

static mag_status_t mag_pad_nonneg(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *pad, mag_i64_t pad_len, mag_pad_mode_t mode, mag_scalar_t value) {
  *out_result = NULL;
  if (mag_unlikely(!x))
      return mag_set_error(err, MAG_ERR_PARAM, "pad: input tensor must not be NULL.");
  if (mag_unlikely(!(pad != NULL || pad_len == 0)))
      return mag_set_error(err, MAG_ERR_PARAM, "pad: padding array must not be NULL.");
  if (mag_unlikely(pad_len < 0))
      return mag_set_error(err, MAG_ERR_PARAM, "pad: pad_len must be >= 0.");
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(pad_len > (rank<<1)))
      return mag_set_error(err, MAG_ERR_PARAM, "pad: expected at most %" PRIi64 " padding values for rank %" PRIi64 ", but got %" PRIi64 ".", 2*rank, rank, pad_len);
  mag_op_params_t params = {.pad = {
    .rank = rank,
    .mode = mode,
    .value = value,
  }};
  for (mag_i64_t dx=0; dx < rank; ++dx) {
    mag_i64_t idx = (rank-1-dx)<<1;
    params.pad.pre_pad[dx] = idx < pad_len ? pad[idx] : 0;
    params.pad.post_pad[dx] = idx+1 < pad_len ? pad[idx+1] : 0;
    if (mag_unlikely(!(params.pad.pre_pad[dx] >= 0 && params.pad.post_pad[dx] >= 0)))
        return mag_set_error(err, MAG_ERR_PARAM, "pad: padding values must be >= 0.");
    if (params.pad.mode != MAG_PAD_MODE_CONSTANT && (params.pad.pre_pad[dx] || params.pad.post_pad[dx]) && mag_unlikely(!x->meta.coords.shape[dx]))
      return mag_set_error(err, MAG_ERR_SHAPE, "pad: cannot pad empty dim %" PRIi64 " in a non-constant mode, there is nothing to copy from.", dx);
    if (params.pad.mode == MAG_PAD_MODE_REFLECT && (params.pad.pre_pad[dx] || params.pad.post_pad[dx])) {
      mag_i64_t dim = x->meta.coords.shape[dx];
      if (mag_unlikely(!(params.pad.pre_pad[dx] < dim && params.pad.post_pad[dx] < dim)))
          return mag_set_error(err, MAG_ERR_PARAM, "pad: reflect padding on dim %" PRIi64 " must be less than input size %" PRIi64 ".", dx, dim);
    }
  }
  mag_i64_t shape[MAG_MAX_DIMS];
  for (mag_i64_t dim=0; dim < rank; ++dim)
    shape[dim] = x->meta.coords.shape[dim]+params.pad.pre_pad[dim]+params.pad.post_pad[dim];
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_PAD, &x, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_empty(err, &result, x->ctx, x->meta.dtype, rank, shape, mag_tensor_device_id(x));
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_PAD, false, &x, 1, &result, 1, &params);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

static mag_status_t mag_conv_stub(
  mag_error_t *err,
  mag_tensor_t **out_result,
  mag_opcode_t op,
  const char *name,
  mag_tensor_t *x,
  mag_tensor_t *weight,
  mag_tensor_t *bias,
  mag_i64_t spatial,
  const mag_i64_t *stride,
  const mag_i64_t *padding,
  const mag_i64_t *output_padding,
  const mag_i64_t *dilation,
  mag_i64_t groups
) {
  *out_result = NULL;
  bool transposed = op == MAG_OP_CONV_T;
  if (mag_unlikely(!x || !weight))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: input and weight tensors must not be NULL.", name);
  if (mag_unlikely(spatial < 1 || spatial > 3))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: spatial dimension count must be 1, 2 or 3, but got %" PRIi64 ".", name, spatial);
  mag_i64_t rank = spatial+2;
  if (mag_unlikely(x->meta.coords.rank != rank))
    return mag_set_error(err, MAG_ERR_RANK, "%s: input must have rank %" PRIi64 " (batch, channels, spatial...), but got rank %" PRIi64 ".", name, rank, x->meta.coords.rank);
  if (mag_unlikely(weight->meta.coords.rank != rank))
    return mag_set_error(err, MAG_ERR_RANK, "%s: weight must have rank %" PRIi64 ", but got rank %" PRIi64 ".", name, rank, weight->meta.coords.rank);
  if (mag_unlikely(!mag_tensor_is_floating_point_typed(x) || x->meta.dtype != weight->meta.dtype))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: input and weight must share a floating-point dtype, but got %s and %s.", name, mag_type_trait(x->meta.dtype)->name, mag_type_trait(weight->meta.dtype)->name);
  if (mag_unlikely(groups < 1))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: groups must be >= 1, but got %" PRIi64 ".", name, groups);
  const mag_i64_t *xs = x->meta.coords.shape;
  const mag_i64_t *ws = weight->meta.coords.shape;
  mag_i64_t N = xs[0];
  mag_i64_t cin = xs[1];
  mag_i64_t cout;
  if (transposed) {
    if (mag_unlikely(ws[0] != cin))
      return mag_set_error(err, MAG_ERR_SHAPE, "%s: weight dim 0 (%" PRIi64 ") must equal input channels (%" PRIi64 ").", name, ws[0], cin);
    if (mag_unlikely(cin % groups))
      return mag_set_error(err, MAG_ERR_SHAPE, "%s: input channels (%" PRIi64 ") must be divisible by groups (%" PRIi64 ").", name, cin, groups);
    cout = ws[1]*groups;
  } else {
    if (mag_unlikely(cin % groups))
      return mag_set_error(err, MAG_ERR_SHAPE, "%s: input channels (%" PRIi64 ") must be divisible by groups (%" PRIi64 ").", name, cin, groups);
    if (mag_unlikely(ws[1] != cin/groups))
      return mag_set_error(err, MAG_ERR_SHAPE, "%s: weight dim 1 (%" PRIi64 ") must equal input channels / groups (%" PRIi64 ").", name, ws[1], cin/groups);
    cout = ws[0];
    if (mag_unlikely(cout % groups))
      return mag_set_error(err, MAG_ERR_SHAPE, "%s: output channels (%" PRIi64 ") must be divisible by groups (%" PRIi64 ").", name, cout, groups);
  }
  if (bias) {
    if (mag_unlikely(bias->meta.coords.rank != 1 || bias->meta.coords.shape[0] != cout))
      return mag_set_error(err, MAG_ERR_SHAPE, "%s: bias must be 1D with %" PRIi64 " elements.", name, cout);
    if (mag_unlikely(bias->meta.dtype != x->meta.dtype))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: bias dtype must match input dtype.", name);
  }
  mag_op_params_t params = {0};
  params.conv.spatial = spatial;
  params.conv.groups = groups;
  mag_i64_t shape[MAG_MAX_DIMS];
  shape[0] = N;
  shape[1] = cout;
  for (mag_i64_t i=0; i < spatial; ++i) {
    mag_i64_t s = stride ? stride[i] : 1;
    mag_i64_t p = padding ? padding[i] : 0;
    mag_i64_t d = dilation ? dilation[i] : 1;
    mag_i64_t opp = output_padding ? output_padding[i] : 0;
    if (mag_unlikely(s < 1))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: stride must be >= 1, but got %" PRIi64 ".", name, s);
    if (mag_unlikely(p < 0))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: padding must be >= 0, but got %" PRIi64 ".", name, p);
    if (mag_unlikely(d < 1))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: dilation must be >= 1, but got %" PRIi64 ".", name, d);
    if (mag_unlikely(opp < 0 || (transposed && opp >= mag_vmax(s, d))))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: output_padding must be >= 0 and smaller than stride or dilation, but got %" PRIi64 ".", name, opp);
    params.conv.stride[i] = s;
    params.conv.padding[i] = p;
    params.conv.dilation[i] = d;
    params.conv.output_padding[i] = opp;
    mag_i64_t in = xs[2+i];
    mag_i64_t k = ws[2+i];
    mag_i64_t out = transposed
      ? (in-1)*s - (p<<1) + d*(k-1) + opp + 1
      : (in + (p<<1) - d*(k-1) - 1)/s + 1;
    if (mag_unlikely(k < 1 || (!transposed && in + (p<<1) - d*(k-1) - 1 < 0) || out < 1))
      return mag_set_error(err, MAG_ERR_SHAPE, "%s: computed output size %" PRIi64 " for spatial dim %" PRIi64 " (input %" PRIi64 ", kernel %" PRIi64 ", stride %" PRIi64 ", padding %" PRIi64 ", dilation %" PRIi64 ") is invalid.", name, out, i, in, k, s, p, d);
    shape[2+i] = out;
  }
  mag_tensor_t *xc = NULL;
  mag_tensor_t *wc = NULL;
  mag_tensor_t *bc = NULL;
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_contiguous(err, &xc, x);
  if (mag_iserr(stat)) goto cleanup;
  stat = mag_contiguous(err, &wc, weight);
  if (mag_iserr(stat)) goto cleanup;
  if (bias) {
    stat = mag_contiguous(err, &bc, bias);
    if (mag_iserr(stat)) goto cleanup;
  }
  {
    mag_tensor_t *ins[3] = {xc, wc, bc};
    mag_u32_t num_in = bc ? 3 : 2;
    stat = mag_check_dtype_and_device_compat(err, op, ins, num_in);
    if (mag_iserr(stat)) goto cleanup;
    stat = mag_empty(err, &result, x->ctx, x->meta.dtype, rank, shape, mag_tensor_device_id(x));
    if (mag_iserr(stat)) goto cleanup;
    stat = mag_dispatch(err, op, false, ins, num_in, &result, 1, &params);
    if (mag_iserr(stat)) goto cleanup;
  }
  *out_result = result;
  result = NULL;
cleanup:
  if (result) mag_tensor_decref(result);
  if (bc) mag_tensor_decref(bc);
  if (wc) mag_tensor_decref(wc);
  if (xc) mag_tensor_decref(xc);
  return stat;
}

mag_status_t mag_conv(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *weight, mag_tensor_t *bias, mag_i64_t spatial, const mag_i64_t *stride, const mag_i64_t *padding, const mag_i64_t *dilation, mag_i64_t groups) {
  return mag_conv_stub(err, out_result, MAG_OP_CONV, "conv", x, weight, bias, spatial, stride, padding, NULL, dilation, groups);
}

mag_status_t mag_convT(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *weight, mag_tensor_t *bias, mag_i64_t spatial, const mag_i64_t *stride, const mag_i64_t *padding, const mag_i64_t *output_padding, const mag_i64_t *dilation, mag_i64_t groups) {
  return mag_conv_stub(err, out_result, MAG_OP_CONV_T, "convT", x, weight, bias, spatial, stride, padding, output_padding, dilation, groups);
}

mag_status_t mag_interpolate(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *out_size, mag_i64_t out_len, const mag_f64_t *scale_factor, mag_interp_mode_t mode, bool align_corners, bool antialias) {
  *out_result = NULL;
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "interpolate: input tensor must not be NULL.");
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank < 3 || rank > 5))
    return mag_set_error(err, MAG_ERR_RANK, "interpolate: input must have rank 3, 4 or 5 (batch, channels, spatial...), but got rank %" PRIi64 ".", rank);
  mag_i64_t spatial = rank-2;
  mag_i64_t tar_rank = 0;
  switch (mode) {
    case MAG_INTERP_MODE_LINEAR: tar_rank = 3; break;
    case MAG_INTERP_MODE_BILINEAR:
    case MAG_INTERP_MODE_BICUBIC: tar_rank = 4; break;
    case MAG_INTERP_MODE_TRILINEAR: tar_rank = 5; break;
    default: break;
  }
  if (mag_unlikely(tar_rank && rank != tar_rank))
    return mag_set_error(err, MAG_ERR_RANK, "interpolate: mode '%d' requires a rank %" PRIi64 " input, but got rank %" PRIi64 ".", mode, tar_rank, rank);
  bool nearest = mag_interp_mode_is_nearest(mode);
  if (mag_unlikely(align_corners && (nearest || mode == MAG_INTERP_MODE_AREA)))
    return mag_set_error(err, MAG_ERR_PARAM, "interpolate: align_corners can only be set with modes linear, bilinear, bicubic or trilinear.");
  if (mag_unlikely(antialias && mode != MAG_INTERP_MODE_BILINEAR && mode != MAG_INTERP_MODE_BICUBIC))
    return mag_set_error(err, MAG_ERR_PARAM, "interpolate: antialias is only supported with modes bilinear and bicubic.");
  if (mag_unlikely(!nearest && !mag_tensor_is_floating_point_typed(x)))
    return mag_set_error(err, MAG_ERR_PARAM, "interpolate: mode '%d' requires a floating-point input, but got %s.", mode, mag_type_trait(x->meta.dtype)->name);
  if (mag_unlikely(!out_size || out_len != spatial))
    return mag_set_error(err, MAG_ERR_PARAM, "interpolate: expected %" PRIi64 " output sizes, but got %" PRIi64 ".", spatial, out_len);
  mag_op_params_t params = {0};
  params.interp.spatial = spatial;
  params.interp.mode = mode;
  params.interp.align_corners = align_corners;
  params.interp.antialias = antialias;
  mag_i64_t shape[MAG_MAX_DIMS];
  shape[0] = x->meta.coords.shape[0];
  shape[1] = x->meta.coords.shape[1];
  for (mag_i64_t i=0; i < spatial; ++i) {
    if (mag_unlikely(out_size[i] < 1))
      return mag_set_error(err, MAG_ERR_SHAPE, "interpolate: output size for spatial dim %" PRIi64 " must be >= 1, but got %" PRIi64 ".", i, out_size[i]);
    if (mag_unlikely(x->meta.coords.shape[2+i] < 1))
      return mag_set_error(err, MAG_ERR_SHAPE, "interpolate: input spatial dim %" PRIi64 " must be >= 1, but got %" PRIi64 ".", i, x->meta.coords.shape[2+i]);
    mag_f64_t sf = scale_factor && mode != MAG_INTERP_MODE_AREA ? scale_factor[i] : 0.0;
    if (mag_unlikely(sf < 0.0))
      return mag_set_error(err, MAG_ERR_PARAM, "interpolate: scale_factor must be > 0.");
    params.interp.out_size[i] = out_size[i];
    params.interp.scale[i] = sf;
    shape[2+i] = out_size[i];
  }
  mag_tensor_t *xc = NULL;
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_contiguous(err, &xc, x);
  if (mag_iserr(stat)) goto cleanup;
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_INTERPOLATE, &xc, 1);
  if (mag_iserr(stat)) goto cleanup;
  stat = mag_empty(err, &result, x->ctx, x->meta.dtype, rank, shape, mag_tensor_device_id(x));
  if (mag_iserr(stat)) goto cleanup;
  stat = mag_dispatch(err, MAG_OP_INTERPOLATE, false, &xc, 1, &result, 1, &params);
  if (mag_iserr(stat)) goto cleanup;
  *out_result = result;
  result = NULL;
cleanup:
  if (result) mag_tensor_decref(result);
  if (xc) mag_tensor_decref(xc);
  return stat;
}

mag_status_t mag_tril(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor, mag_i64_t diag) {
  *out_result = NULL;
  if (mag_unlikely(tensor->meta.coords.rank < 2))
      return mag_set_error(err, MAG_ERR_PARAM, "tril: requires rank >= 2, but got %" PRIi64 ".", tensor->meta.coords.rank);
  mag_op_params_t params = {
    .trilu = {.diag = diag}
  };
  return mag_op_stub_unary(err, out_result, MAG_OP_TRIL, tensor, &params, false);
}

mag_status_t mag_tril_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor, mag_i64_t diag) {
  *out_result = NULL;
  if (mag_unlikely(tensor->meta.coords.rank < 2))
      return mag_set_error(err, MAG_ERR_PARAM, "tril_: requires rank >= 2, but got %" PRIi64 ".", tensor->meta.coords.rank);
  mag_op_params_t params = {
    .trilu = {.diag = diag}
  };
  return mag_op_stub_unary(err, out_result, MAG_OP_TRIL, tensor, &params, true);
}

mag_status_t mag_triu(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor, mag_i64_t diag) {
  *out_result = NULL;
  if (mag_unlikely(tensor->meta.coords.rank < 2))
      return mag_set_error(err, MAG_ERR_PARAM, "triu: requires rank >= 2, but got %" PRIi64 ".", tensor->meta.coords.rank);
  mag_op_params_t params = {
    .trilu = {.diag = diag}
  };
  return mag_op_stub_unary(err, out_result, MAG_OP_TRIU, tensor, &params, false);
}

mag_status_t mag_triu_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor, mag_i64_t diag) {
  *out_result = NULL;
  if (mag_unlikely(tensor->meta.coords.rank < 2))
      return mag_set_error(err, MAG_ERR_PARAM, "triu_: requires rank >= 2, but got %" PRIi64 ".", tensor->meta.coords.rank);
  mag_op_params_t params = {
    .trilu = {.diag = diag}
  };
  return mag_op_stub_unary(err, out_result, MAG_OP_TRIU, tensor, &params, true);
}

mag_status_t mag_multinomial(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor, mag_i64_t num_samples, bool replacement) {
  *out_result = NULL;
  if (mag_unlikely(!(tensor->meta.coords.rank == 1 || tensor->meta.coords.rank == 2)))
      return mag_set_error(err, MAG_ERR_PARAM, "multinomial: requires rank 1 or 2, but got %" PRIi64 ".", tensor->meta.coords.rank);
  if (mag_unlikely(!mag_tensor_is_contiguous(tensor)))
      return mag_set_error(err, MAG_ERR_PARAM, "multinomial: input tensor must be contiguous row-major.");
  if (mag_unlikely(num_samples <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "multinomial: num_samples must be > 0, but got %" PRIi64 ".", num_samples);
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_MULTINOMIAL, &tensor, 0);
  if (mag_iserr(stat)) return stat;
  mag_i64_t shape[MAG_MAX_DIMS] = {0};
  if (tensor->meta.coords.rank > 1) memcpy(shape, tensor->meta.coords.shape, (tensor->meta.coords.rank - 1)*sizeof(*shape));
  shape[tensor->meta.coords.rank-1] = num_samples;
  mag_tensor_t *result;
  stat = mag_empty(err, &result, tensor->ctx, MAG_DTYPE_INT64, tensor->meta.coords.rank, shape, mag_tensor_device_id(tensor));
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {
    .multinomial = {
      .samples = num_samples,
      .replacement = replacement
    }
  };
  stat = mag_dispatch(err, MAG_OP_MULTINOMIAL, false, &tensor, 1, &result, 1, &params);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_cat(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t **tensors, size_t count, mag_i64_t dim) {
  *out_result = NULL;
  if (mag_unlikely(!(tensors != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "cat: tensors array must not be NULL.");
  mag_tensor_t *result = NULL;
  if (mag_unlikely(count <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "cat: tensor count must be > 0.");
  mag_tensor_t *t0 = tensors[0];
  if (mag_unlikely(!(t0 != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "cat: first tensor must not be NULL.");
  mag_i64_t rank = t0->meta.coords.rank;
  mag_norm_axis(&dim, rank);
  if (mag_unlikely(!(dim >= 0 && dim < MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_PARAM, "cat: dim must be in [0, %d), but got %" PRIi64 ".", MAG_MAX_DIMS, dim);
  if (mag_unlikely(!(rank > 0 && dim < rank)))
      return mag_set_error(err, MAG_ERR_DIM, "cat: dim must be in [0, %" PRIi64 "), but got %" PRIi64 ".", rank, dim);
  mag_dtype_t dtype = t0->meta.dtype;
  mag_i64_t shape[MAG_MAX_DIMS];
  memcpy(shape, t0->meta.coords.shape, rank*sizeof(*shape));
  shape[dim] = 0;
  mag_tensor_t **tmp = (*mag_try_alloc)(NULL, count*sizeof(*tmp), 0);
  if (mag_unlikely(!tmp))
    return mag_set_error(err, MAG_ERR_OOM, "cat: failed to allocate temporary array for %zu tensors.", count);
  for (size_t i=0; i < count; ++i) {
    mag_tensor_t *tensor = tensors[i];
    if (mag_unlikely(!(tensor != NULL))) {
      for (size_t j=0; j < i; ++j) mag_tensor_decref(tmp[j]);
      (*mag_alloc)(tmp, 0, 0);
      return mag_set_error(err, MAG_ERR_PARAM, "cat: tensor at index %" PRIu64 " is NULL.", (mag_u64_t)i);
    }
    if (mag_unlikely(tensor->meta.coords.rank != rank)) {
      for (size_t j=0; j < i; ++j) mag_tensor_decref(tmp[j]);
      (*mag_alloc)(tmp, 0, 0);
      return mag_set_error(err, MAG_ERR_PARAM, "cat: all tensors must have the same rank (got %" PRIi64 " and %" PRIi64 ").", tensor->meta.coords.rank, rank);
    }
    if (mag_unlikely(tensor->meta.dtype != dtype)) {
      for (size_t j=0; j < i; ++j) mag_tensor_decref(tmp[j]);
      (*mag_alloc)(tmp, 0, 0);
      return mag_set_error(err, MAG_ERR_PARAM, "cat: all tensors must have the same dtype (got %s and %s).", mag_type_trait(tensor->meta.dtype)->name, mag_type_trait(dtype)->name);
    }
    for (mag_i64_t j=0; j < rank; ++j) {
      if (j == dim) continue;
      if (mag_unlikely(tensor->meta.coords.shape[j] != t0->meta.coords.shape[j])) {
        for (size_t k=0; k < i; ++k) mag_tensor_decref(tmp[k]);
        (*mag_alloc)(tmp, 0, 0);
        return mag_set_error(err, MAG_ERR_PARAM, "cat: shapes must match on non-concat dimensions (mismatch on axis %" PRIi64 ").", j);
      }
    }
    mag_status_t cont_status = mag_contiguous(err, tmp+i, tensor); /* TODO: kernel requires all tensors to be contiguous for now, add strided path */
    if (mag_iserr(cont_status)) {
      for (size_t j=0; j < i; ++j) mag_tensor_decref(tmp[j]);
      (*mag_alloc)(tmp, 0, 0);
      return cont_status;
    }
    shape[dim] += tensor->meta.coords.shape[dim];
  }
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_CAT, tmp, (mag_u32_t)count);
  if (mag_iserr(stat)) { for (size_t i=0; i < count; ++i) mag_tensor_decref(tmp[i]); (*mag_alloc)(tmp, 0, 0); return stat; }
  stat = mag_empty(err, &result, t0->ctx, dtype, rank, shape, mag_tensor_device_id(*tmp));
  if (mag_iserr(stat)) { for (size_t i=0; i < count; ++i) mag_tensor_decref(tmp[i]); (*mag_alloc)(tmp, 0, 0); return stat; }
  mag_op_params_t params = {
    .cat = {.dim = dim}
  };
  stat = mag_dispatch(err, MAG_OP_CAT, false, tmp, count, &result, 1, &params);
  if (mag_iserr(stat)) { for (size_t i=0; i < count; ++i) mag_tensor_decref(tmp[i]); (*mag_alloc)(tmp, 0, 0); return stat; }
  for (size_t i=0; i < count; ++i)
    mag_tensor_decref(tmp[i]);
  (*mag_alloc)(tmp, 0, 0);
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_stack(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t **tensors, size_t count, mag_i64_t dim) {
  *out_result = NULL;
  if (mag_unlikely(!(tensors != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "stack: tensors array must not be NULL.");
  if (mag_unlikely(count <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "stack: tensor count must be > 0.");
  if (mag_unlikely(!(tensors[0] != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "stack: first tensor must not be NULL.");
  mag_i64_t rank = tensors[0]->meta.coords.rank;
  if (dim < 0) dim += rank+1;
  if (mag_unlikely(!(dim >= 0 && dim <= rank)))
      return mag_set_error(err, MAG_ERR_DIM, "stack: dim must be in [-%" PRIi64 ", %" PRIi64 "], but got %" PRIi64 ".", rank+1, rank, dim);
  if (mag_unlikely(!(rank + 1 <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_DIM, "stack: result rank would exceed MAG_MAX_DIMS.");
  mag_tensor_t **tmp = (*mag_try_alloc)(NULL, count*sizeof(*tmp), 0);
  if (mag_unlikely(!tmp))
    return mag_set_error(err, MAG_ERR_OOM, "stack: failed to allocate temporary array for %zu tensors.", count);
  mag_imm_t s;
  mag_imm_start(&s, err);
  for (size_t i=0; i < count; ++i)
    tmp[i] = mag__unsqueeze(&s, tensors[i], dim);
  mag_tensor_t *r = mag__cat(&s, tmp, count, dim);
  (*mag_alloc)(tmp, 0, 0);
  return mag_imm_finalize(&s, out_result, r);
}

static mag_status_t mag_cat_atleast(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t **tensors, size_t count, mag_i64_t min_rank, mag_i64_t dim, const char *name) {
  *out_result = NULL;
  if (mag_unlikely(!tensors))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: tensors array must not be NULL.", name);
  if (mag_unlikely(!count))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: tensor count must be > 0.", name);
  for (size_t i=0; i < count; ++i)
    if (mag_unlikely(!tensors[i]))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: tensor %zu must not be NULL.", name, i);
  mag_tensor_t **tmp = (*mag_try_alloc)(NULL, count*sizeof(*tmp), 0);
  if (mag_unlikely(!tmp))
    return mag_set_error(err, MAG_ERR_OOM, "%s: failed to allocate temporary array for %zu tensors.", name, count);
  mag_status_t stat = MAG_OK;
  size_t made = 0;
  for (; made < count; ++made) {
    mag_tensor_t *t = tensors[made];
    mag_i64_t r = t->meta.coords.rank;
    if (r >= min_rank) {
      mag_tensor_incref(t);
      tmp[made] = t;
      continue;
    }
    mag_i64_t shape[3] = {1, 1, 1};
    if (r == 1) shape[min_rank == 3 ? 1 : min_rank-1] = t->meta.coords.shape[0]; /* (N) -> (1,N) or (1,N,1) */
    else if (r == 2) { shape[0] = t->meta.coords.shape[0]; shape[1] = t->meta.coords.shape[1]; } /* (M,N) -> (M,N,1) */
    stat = mag_view(err, tmp+made, t, shape, min_rank);
    if (mag_iserr(stat)) break;
  }
  if (mag_isok(stat)) {
    if (dim < 0) dim = tmp[0]->meta.coords.rank == 1 ? 0 : 1;
    stat = mag_cat(err, out_result, tmp, count, dim);
  }
  for (size_t i=0; i < made; ++i) mag_tensor_decref(tmp[i]);
  (*mag_alloc)(tmp, 0, 0);
  return stat;
}

mag_status_t mag_hstack(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t **tensors, size_t count) {
  return mag_cat_atleast(err, out_result, tensors, count, 1, -1, "hstack");
}

mag_status_t mag_vstack(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t **tensors, size_t count) {
  return mag_cat_atleast(err, out_result, tensors, count, 2, 0, "vstack");
}

mag_status_t mag_dstack(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t **tensors, size_t count) {
  return mag_cat_atleast(err, out_result, tensors, count, 3, 2, "dstack");
}

mag_status_t mag_chunk(mag_error_t *err, mag_tensor_t ***out_chunks, size_t *out_count, mag_tensor_t *x, mag_i64_t chunks, mag_i64_t dim) {
  *out_chunks = NULL;
  *out_count = 0;
  if (mag_unlikely(!x))
      return mag_set_error(err, MAG_ERR_PARAM, "chunk: input tensor must not be NULL.");
  if (mag_unlikely(!(chunks > 0)))
      return mag_set_error(err, MAG_ERR_PARAM, "chunk: chunks must be > 0.");
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank <= 0))
      return mag_set_error(err, MAG_ERR_DIM, "chunk: input rank must be > 0.");
  if (mag_unlikely(!(dim >= 0 && dim < rank)))
      return mag_set_error(err, MAG_ERR_DIM, "chunk: dim must be in [0, %" PRIi64 "), but got %" PRIi64 ".", rank, dim);
  mag_i64_t n = x->meta.coords.shape[dim];
  if (n == 0) {
    *out_chunks = NULL;
    *out_count = 0;
    return MAG_OK;
  }
  mag_i64_t chunk_size = (mag_i64_t)mag_uint128_ceildiv((mag_u64_t)n, (mag_u64_t)chunks);
  mag_i64_t actual = (mag_i64_t)mag_uint128_ceildiv((mag_u64_t)n, (mag_u64_t)chunk_size);
  mag_tensor_t **res = (*mag_try_alloc)(NULL, (size_t)actual*sizeof(*res), 0);
  if (mag_unlikely(!res))
    return mag_set_error(err, MAG_ERR_OOM, "chunk: failed to allocate result array for %" PRIi64 " chunks.", actual);
  memset(res, 0, (size_t)actual*sizeof(*res));
  for (mag_i64_t i=0; i < actual; ++i) {
    mag_i64_t start = i*chunk_size;
    mag_i64_t len = chunk_size;
    if (start+len > n) len = n-start;
    mag_status_t stat = mag_narrow(err, res+i, x, dim, start, len);
    if (stat != MAG_OK) {
      for (mag_i64_t j=0; j < actual; ++j)
        if (res[j]) mag_tensor_decref(res[j]);
      (*mag_alloc)(res, 0, 0);
      return stat;
    }
  }
  *out_chunks = res;
  *out_count = (size_t)actual;
  return MAG_OK;
}

mag_status_t mag_einsum(mag_error_t *err, mag_tensor_t **out_result, const char *equation, mag_tensor_t **args, size_t num_args) {
  return mag_einsum_eval(err, out_result, equation, (const mag_tensor_t **)args, num_args);
}

mag_status_t mag_one_hot(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *indices, mag_i64_t num_classes) {
  *out_result = NULL;
  mag_context_t *ctx = indices->ctx;
  if (mag_unlikely(indices->meta.dtype != MAG_DTYPE_INT64))
      return mag_set_error(err, MAG_ERR_PARAM, "one_hot: indices must have dtype i64, but got %s.", mag_type_trait(indices->meta.dtype)->name);
  if (mag_unlikely(num_classes < -1))
      return mag_set_error(err, MAG_ERR_PARAM, "one_hot: num_classes must be >= -1, but got %" PRIi64 ".", num_classes);
  if (num_classes == -1) {
    mag_tensor_t *maxv = NULL;
    mag_status_t stat = mag_maxima(err, &maxv, indices, NULL, 0, false);
    if (mag_iserr(stat)) return stat;
    mag_scalar_t max_scalar;
    stat = mag_tensor_item(err, maxv, &max_scalar);
    if (mag_iserr(stat)) {
      mag_tensor_decref(maxv);
      return stat;
    }
    mag_i64_t max_class = mag_scalar_as_int64(max_scalar);
    mag_tensor_decref(maxv);
    num_classes = max_class >= 0 ? 1+max_class : 0;
  }
  if (mag_unlikely(num_classes <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "one_hot: inferred num_classes must be > 0, but got %" PRIi64 ".", num_classes);
  mag_i64_t rank = indices->meta.coords.rank;
  if (mag_unlikely(!(rank + 1 <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "one_hot: result rank (rank(indices)+1) exceeds the maximum rank of %d.", MAG_MAX_DIMS);
  mag_i64_t orank = rank+1;
  mag_i64_t oshape[MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < rank; ++i)
    oshape[i] = indices->meta.coords.shape[i];
  oshape[rank] = num_classes;
  mag_tensor_t *result;
  mag_status_t stat = mag_zeros(err, &result, ctx, MAG_DTYPE_INT64, orank, oshape, mag_tensor_device_id(indices));
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {
    .one_hot = { .num_classes = num_classes }
  };
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_ONE_HOT, &indices, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_ONE_HOT, false, &indices, 1, &result, 1, &params);
  if (mag_iserr(stat)) {
    mag_tensor_decref(result);
    return stat;
  }
  *out_result = result;
  return MAG_OK;
}

#define mag_impl_binary_pair(name, op, logical) \
  mag_status_t mag_##name(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t* x, mag_tensor_t* y) { return mag_op_stub_binary(err, out_result, MAG_OP_##op, x, y, logical ? MAG_BINOP_LOGICAL : 0); } \
  mag_status_t mag_##name##_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t* x, mag_tensor_t* y) { return mag_op_stub_binary(err, out_result, MAG_OP_##op, x, y, (logical ? MAG_BINOP_LOGICAL : 0)+MAG_BINOP_INPLACE); }

mag_impl_binary_pair(add, ADD, false)
mag_impl_binary_pair(sub, SUB, false)
mag_impl_binary_pair(mul, MUL, false)
mag_impl_binary_pair(div, DIV, false)
mag_impl_binary_pair(floordiv, FLOORDIV, false)
mag_impl_binary_pair(mod, MOD, false)
mag_impl_binary_pair(and, AND, false)
mag_impl_binary_pair(or, OR, false)
mag_impl_binary_pair(xor, XOR, false)
mag_impl_binary_pair(shl, SHL, false)
mag_impl_binary_pair(shr, SHR, false)
mag_impl_binary_pair(eq, EQ, true)
mag_impl_binary_pair(ne, NE, true)
mag_impl_binary_pair(le, LE, true)
mag_impl_binary_pair(ge, GE, true)
mag_impl_binary_pair(lt, LT, true)
mag_impl_binary_pair(gt, GT, true)

#undef mag_impl_binary_pair

static bool mag_pow_scalar_exponent(mag_f64_t *out, const mag_tensor_t *x, mag_tensor_t *y) {
  if (mag_tensor_numel(y) != 1) return false;
  if (y->meta.coords.rank > x->meta.coords.rank) return false;
  if (!mag_tensor_is_host(y)) return false;
  if (mag_tensor_requires_grad(y)) return false;
  if (!mag_sto_sync_barrier_raw_query(y->storage)) return false; /* Exponent still being computed: reading it would drain the queue, so use the generic kernel */
  mag_dtype_t prom;
  if (!mag_promote_type(&prom, x->meta.dtype, y->meta.dtype)) return false;
  if (prom != x->meta.dtype) return false;
  mag_scalar_t val;
  if (mag_iserr(mag_tensor_item(NULL, y, &val))) return false;
  switch (val.type) {
    case MAG_SCALAR_TYPE_F64: *out = mag_scalar_as_float64(val); return true;
    case MAG_SCALAR_TYPE_I64: *out = (mag_f64_t)mag_scalar_as_int64(val); return true;
    case MAG_SCALAR_TYPE_U64: *out = (mag_f64_t)mag_scalar_as_uint64(val); return true;
  }
  return false;
}

static mag_status_t mag_pow_cube(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, bool inplace) {
  *out_result = NULL;
  mag_tensor_t *sq = NULL;
  mag_status_t stat = mag_sqr(err, &sq, x);
  if (mag_iserr(stat)) return stat;
  stat = inplace ? mag_mul_(err, out_result, x, sq) : mag_mul(err, out_result, sq, x);
  mag_tensor_decref(sq);
  return stat;
}

static mag_status_t mag_pow_quartic(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, bool inplace) {
  *out_result = NULL;
  if (inplace) {
    mag_tensor_t *tmp = NULL;
    mag_status_t stat = mag_sqr_(err, &tmp, x);
    if (mag_iserr(stat)) return stat;
    mag_tensor_decref(tmp);
    return mag_sqr_(err, out_result, x);
  }
  mag_imm_t s;
  mag_imm_start(&s, err);
  return mag_imm_finalize(&s, out_result, mag__sqr(&s, mag__sqr(&s, x)));
}

static mag_status_t mag_pow_quintic(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, bool inplace) {
  *out_result = NULL;
  mag_tensor_t *fourth = NULL;
  mag_status_t stat = mag_pow_quartic(err, &fourth, x, false);
  if (mag_iserr(stat)) return stat;
  stat = inplace ? mag_mul_(err, out_result, x, fourth) : mag_mul(err, out_result, fourth, x);
  mag_tensor_decref(fourth);
  return stat;
}

static bool mag_pow_rewrite(mag_status_t *stat, mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_f64_t e, bool inplace) {
  if (e >= 0.0 && e <= 5.0 && (mag_f64_t)(mag_i32_t)e == e) {
    mag_i32_t n = (mag_i32_t)e;
    if (n == 0) {
      if (inplace || mag_tensor_requires_grad(x)) return false;
      *stat = mag_ones_like(err, out_result, x);
      return true;
    }
    if (n >= 2 && !mag_tensor_is_floating_point_typed(x) && !mag_tensor_is_host(x)) return false;
    if (n == 2) {
      *stat = inplace ? mag_sqr_(err, out_result, x) : mag_sqr(err, out_result, x);
      return true;
    }
    if (inplace) {
      *stat = mag_check_inplace_grad_ok(err, x);
      if (mag_iserr(*stat)) { *out_result = NULL; return true; }
    }
    switch (n) {
      case 1:
        mag_tensor_incref(x);
        *out_result = x;
        *stat = MAG_OK;
        return true;
      case 3: *stat = mag_pow_cube(err, out_result, x, inplace); return true;
      case 4: *stat = mag_pow_quartic(err, out_result, x, inplace); return true;
      case 5: *stat = mag_pow_quintic(err, out_result, x, inplace); return true;
    }
  }
  if (mag_tensor_is_floating_point_typed(x)) {
    if (e == 0.5) { *stat = inplace ? mag_sqrt_(err, out_result, x) : mag_sqrt(err, out_result, x); return true; }
    if (e == -0.5) { *stat = inplace ? mag_rsqrt_(err, out_result, x) : mag_rsqrt(err, out_result, x); return true; }
    if (e == -1.0) { *stat = inplace ? mag_rcp_(err, out_result, x) : mag_rcp(err, out_result, x); return true; }
  }
  return false;
}

mag_status_t mag_pow(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  mag_f64_t e;
  mag_status_t stat;
  if (mag_pow_scalar_exponent(&e, x, y) && mag_pow_rewrite(&stat, err, out_result, x, e, false)) return stat;
  return mag_op_stub_binary(err, out_result, MAG_OP_POW, x, y, 0);
}

mag_status_t mag_pow_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  mag_f64_t e;
  mag_status_t stat;
  if (mag_pow_scalar_exponent(&e, x, y) && mag_pow_rewrite(&stat, err, out_result, x, e, true)) return stat;
  return mag_op_stub_binary(err, out_result, MAG_OP_POW, x, y, MAG_BINOP_INPLACE);
}

static mag_status_t mag_pow_scalar_impl(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_scalar_t y, bool inplace) {
  *out_result = NULL;
  mag_dtype_t dt = x->meta.dtype;
  if (mag_scalar_is_float64(y) && !mag_tensor_is_floating_point_typed(x)) dt = mag_ctx_default_dtype(x->ctx);
  else if (mag_scalar_is_int64(y) && dt == MAG_DTYPE_BOOLEAN) dt = MAG_DTYPE_INT64;
  mag_status_t stat;
  if (dt == x->meta.dtype) {
    mag_f64_t e = mag_scalar_is_float64(y) ? mag_scalar_as_float64(y) : mag_scalar_is_int64(y) ? (mag_f64_t)mag_scalar_as_int64(y) : (mag_f64_t)mag_scalar_as_uint64(y);
    if (mag_pow_rewrite(&stat, err, out_result, x, e, inplace)) return stat;
  }
  mag_tensor_t *yt = NULL;
  stat = mag_scalar_const(err, &yt, x->ctx, dt, y, mag_tensor_device_id(x));
  if (mag_iserr(stat)) return stat;
  stat = mag_op_stub_binary(err, out_result, MAG_OP_POW, x, yt, inplace ? MAG_BINOP_INPLACE : 0);
  mag_tensor_decref(yt);
  return stat;
}

mag_status_t mag_pow_scalar(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_scalar_t y) {
  return mag_pow_scalar_impl(err, out_result, x, y, false);
}

mag_status_t mag_pow_scalar_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_scalar_t y) {
  return mag_pow_scalar_impl(err, out_result, x, y, true);
}

mag_status_t mag_min(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  return mag_op_stub_binary(err, out_result, MAG_OP_MIN, x, y, 0);
}

mag_status_t mag_max(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  return mag_op_stub_binary(err, out_result, MAG_OP_MAX, x, y, 0);
}

mag_status_t mag_where(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *cond, mag_tensor_t *x, mag_tensor_t *y) {
  *out_result = NULL;
  if (mag_unlikely(cond->meta.dtype != MAG_DTYPE_BOOLEAN))
      return mag_set_error(err, MAG_ERR_PARAM, "where: condition tensor must have dtype bool, but got %s.", mag_type_trait(cond->meta.dtype)->name);
  if (mag_unlikely(x->meta.dtype != y->meta.dtype))
      return mag_set_error(err, MAG_ERR_PARAM, "where: x and y must have the same dtype, but got %s and %s.", mag_type_trait(x->meta.dtype)->name, mag_type_trait(y->meta.dtype)->name);
  mag_i64_t dims[MAG_MAX_DIMS];
  mag_i64_t rank;
  const mag_coords_t *coords[3] = {&cond->meta.coords, &x->meta.coords, &y->meta.coords};
  if (mag_unlikely(!mag_coords_broadcast_multi_shape(coords, sizeof(coords)/sizeof(*coords), dims, &rank))) {
    char sc[MAG_FMT_DIM_BUF_SIZE];
    char sx[MAG_FMT_DIM_BUF_SIZE];
    char sy[MAG_FMT_DIM_BUF_SIZE];
    mag_fmt_shape(&sc, &cond->meta.coords.shape, cond->meta.coords.rank);
    mag_fmt_shape(&sx, &x->meta.coords.shape, x->meta.coords.rank);
    mag_fmt_shape(&sy, &y->meta.coords.shape, y->meta.coords.rank);
    return mag_set_error(err, MAG_ERR_BROADCAST,
      "where: cannot broadcast shapes %s, %s and %s.\n"
      "    Hint: ensure that cond, x and y are broadcast-compatible.",
      sc, sx, sy);
  }
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_empty_layout_like(err, &result, x->ctx, x->meta.dtype, rank, dims, mag_tensor_device_id(cond), (mag_tensor_t *[3]){x, y, cond}, 3);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *in[3] = {cond, x, y};
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_WHERE, in, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_WHERE, false, in, sizeof(in)/sizeof(*in), &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_clamp(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *min, mag_tensor_t *max) {
  *out_result = NULL;
  if (mag_unlikely(!(x->meta.dtype == min->meta.dtype && min->meta.dtype == max->meta.dtype)))
      return mag_set_error(err, MAG_ERR_PARAM, "clamp: x, min and max must have the same dtype, but got %s, %s and %s.", mag_type_trait(x->meta.dtype)->name, mag_type_trait(min->meta.dtype)->name, mag_type_trait(max->meta.dtype)->name);
  mag_i64_t dims[MAG_MAX_DIMS];
  mag_i64_t rank;
  const mag_coords_t *coords[3] = {&x->meta.coords, &min->meta.coords, &max->meta.coords};
  if (mag_unlikely(!mag_coords_broadcast_multi_shape(coords, sizeof(coords)/sizeof(*coords), dims, &rank))) {
    char sc[MAG_FMT_DIM_BUF_SIZE];
    char sx[MAG_FMT_DIM_BUF_SIZE];
    char sy[MAG_FMT_DIM_BUF_SIZE];
    mag_fmt_shape(&sc, &x->meta.coords.shape, x->meta.coords.rank);
    mag_fmt_shape(&sx, &min->meta.coords.shape, min->meta.coords.rank);
    mag_fmt_shape(&sy, &max->meta.coords.shape, max->meta.coords.rank);
    return mag_set_error(err, MAG_ERR_BROADCAST,
      "clamp: cannot broadcast shapes %s, %s and %s.\n"
      "    Hint: ensure that x, min and max are broadcast-compatible.",
      sc, sx, sy);
  }
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_empty_layout_like(err, &result, x->ctx, x->meta.dtype, rank, dims, mag_tensor_device_id(x), (mag_tensor_t *[3]){x, min, max}, 3);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *in[3] = {x, min, max};
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_CLAMP, in, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_CLAMP, false, in, sizeof(in)/sizeof(*in), &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_clamp_min(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *min) {
  return mag_max(err, out_result, x, min);
}

mag_status_t mag_clamp_max(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *max) {
  return mag_min(err, out_result, x, max);
}

static mag_status_t mag_lerp_impl(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *start, mag_tensor_t *end, mag_tensor_t *weight, bool inplace) {
  *out_result = NULL;
  if (mag_unlikely(!mag_tensor_is_floating_point_typed(start) || !mag_tensor_is_floating_point_typed(end) || !mag_tensor_is_floating_point_typed(weight)))
    return mag_set_error(err, MAG_ERR_PARAM, "lerp: requires floating-point tensors, but got %s, %s and %s.", mag_type_trait(start->meta.dtype)->name, mag_type_trait(end->meta.dtype)->name, mag_type_trait(weight->meta.dtype)->name);
  mag_i64_t dims[MAG_MAX_DIMS];
  mag_i64_t rank;
  const mag_coords_t *coords[3] = {&start->meta.coords, &end->meta.coords, &weight->meta.coords};
  if (mag_unlikely(!mag_coords_broadcast_multi_shape(coords, sizeof(coords)/sizeof(*coords), dims, &rank))) {
    char ss[MAG_FMT_DIM_BUF_SIZE];
    char se[MAG_FMT_DIM_BUF_SIZE];
    char sw[MAG_FMT_DIM_BUF_SIZE];
    mag_fmt_shape(&ss, &start->meta.coords.shape, start->meta.coords.rank);
    mag_fmt_shape(&se, &end->meta.coords.shape, end->meta.coords.rank);
    mag_fmt_shape(&sw, &weight->meta.coords.shape, weight->meta.coords.rank);
    return mag_set_error(err, MAG_ERR_BROADCAST,
      "lerp: cannot broadcast shapes %s, %s and %s.\n"
      "    Hint: ensure that start, end and weight are broadcast-compatible.",
      ss, se, sw);
  }
  mag_status_t stat;
  mag_tensor_t *result = NULL;
  if (inplace) {
    if (mag_unlikely(rank != start->meta.coords.rank || memcmp(dims, start->meta.coords.shape, sizeof(*dims)*rank) != 0)) {
      char ss[MAG_FMT_DIM_BUF_SIZE];
      char sr[MAG_FMT_DIM_BUF_SIZE];
      mag_fmt_shape(&ss, &start->meta.coords.shape, start->meta.coords.rank);
      mag_fmt_shape(&sr, &dims, rank);
      return mag_set_error(err, MAG_ERR_PARAM, "lerp_: in-place lerp would change the shape of start from %s to %s; the broadcast result must match start.", ss, sr);
    }
    stat = mag_check_inplace_grad_ok(err, start);
    if (mag_iserr(stat)) return stat;
    result = start;
    mag_tensor_incref(result);
  } else {
    stat = mag_empty_layout_like(err, &result, start->ctx, start->meta.dtype, rank, dims, mag_tensor_device_id(start), (mag_tensor_t *[3]){start, end, weight}, 3);
    if (mag_iserr(stat)) return stat;
  }
  mag_tensor_t *e = end, *w = weight;
  mag_tensor_t *tmp_e = NULL, *tmp_w = NULL;
  if (end->meta.dtype != start->meta.dtype) {
    if (mag_iserr(stat = mag_cast(err, &tmp_e, end, start->meta.dtype))) goto cleanup;
    e = tmp_e;
  }
  if (weight->meta.dtype != start->meta.dtype) {
    if (mag_iserr(stat = mag_cast(err, &tmp_w, weight, start->meta.dtype))) goto cleanup;
    w = tmp_w;
  }
  mag_tensor_t *in[3] = {start, e, w};
  if (mag_iserr(stat = mag_check_dtype_and_device_compat(err, MAG_OP_LERP, in, 0))) goto cleanup;
  if (mag_iserr(stat = mag_dispatch(err, MAG_OP_LERP, inplace, in, sizeof(in)/sizeof(*in), &result, 1, NULL))) goto cleanup;
  if (tmp_e) mag_tensor_decref(tmp_e);
  if (tmp_w) mag_tensor_decref(tmp_w);
  *out_result = result;
  return MAG_OK;
cleanup:
  if (tmp_e) mag_tensor_decref(tmp_e);
  if (tmp_w) mag_tensor_decref(tmp_w);
  if (result) mag_tensor_decref(result);
  return stat;
}

mag_status_t mag_lerp(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *start, mag_tensor_t *end, mag_tensor_t *weight) {
  return mag_lerp_impl(err, out_result, start, end, weight, false);
}

mag_status_t mag_lerp_(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *start, mag_tensor_t *end, mag_tensor_t *weight) {
  return mag_lerp_impl(err, out_result, start, end, weight, true);
}

mag_status_t mag_matmul(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  *out_result = NULL;
  if (mag_unlikely(!(mag_tensor_is_floating_point_typed(x) && mag_tensor_is_floating_point_typed(y))))
      return mag_set_error(err, MAG_ERR_PARAM, "matmul: requires floating-point tensors, but got dtypes %s and %s.", mag_type_trait(x->meta.dtype)->name, mag_type_trait(y->meta.dtype)->name);
  if (mag_unlikely(!(x->meta.coords.rank >= 1 && y->meta.coords.rank >= 1)))
      return mag_set_error(err, MAG_ERR_PARAM, "matmul: both tensors must have rank >= 1, but got %" PRIi64 " and %" PRIi64 ".", x->meta.coords.rank, y->meta.coords.rank);
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_MATMUL, (mag_tensor_t *[]){x, y}, 0);
  if (mag_iserr(stat)) return stat;
  if ((x->meta.coords.rank == 1 && y->meta.coords.rank > 2) || (y->meta.coords.rank == 1 && x->meta.coords.rank > 2)) {
    bool vx = x->meta.coords.rank == 1;
    mag_imm_t s;
    mag_imm_start(&s, err);
    mag_tensor_t *v = mag__unsqueeze(&s, vx ? x : y, vx ? 0 : 1);
    mag_tensor_t *mm = mag__matmul(&s, vx ? v : x, vx ? y : v);
    return mag_imm_finalize(&s, out_result, mag__squeeze_dim(&s, mm, vx ? -2 : -1));
  }
  mag_tensor_t *result = NULL;
  mag_i64_t rb, xb, yb;
  stat = mag_matmul_verify_shapes(err, &rb, &xb, &yb, x, y);
  if (mag_iserr(stat)) return stat;
  stat = mag_matmul_alloc_res(err, &result, rb, &xb, &yb, x, y);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_MATMUL, false, (mag_tensor_t *[2]){x, y}, 2, &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

/* Shared by RMS norm (sum of squares scaled by 1/D) and L2 norm (unscaled), along the last dim. */
static mag_status_t mag_rms_norm_impl(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *weight, mag_tensor_t *gate, mag_f64_t eps, mag_f64_t weight_offset, bool l2) {
  *out_result = NULL;
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "rms_norm: input tensor must not be NULL.");
  if (mag_unlikely(!(mag_dtype_bit(x->meta.dtype) & MAG_DTYPE_MASK_FP)))
    return mag_set_error(err, MAG_ERR_PARAM, "rms_norm: requires a floating point input, but got %s.", mag_type_trait(x->meta.dtype)->name);
  if (mag_unlikely(x->meta.coords.rank < 1))
    return mag_set_error(err, MAG_ERR_RANK, "rms_norm: input must have rank >= 1.");
  if (mag_unlikely(!(eps >= 0.0) || !isfinite(eps) || !isfinite(weight_offset)))
    return mag_set_error(err, MAG_ERR_PARAM, "rms_norm: eps must be finite and >= 0 and weight_offset finite, but got eps=%g, weight_offset=%g.", eps, weight_offset);
  mag_i64_t dim = x->meta.coords.shape[x->meta.coords.rank-1];
  if (weight) {
    if (mag_unlikely(weight->meta.coords.rank != 1 || weight->meta.coords.shape[0] != dim))
      return mag_set_error(err, MAG_ERR_SHAPE, "rms_norm: weight must be 1D of size %" PRIi64 " (the last dim of the input).", dim);
    if (mag_unlikely(!(mag_dtype_bit(weight->meta.dtype) & MAG_DTYPE_MASK_FP)))
      return mag_set_error(err, MAG_ERR_PARAM, "rms_norm: weight must be floating point, but got %s.", mag_type_trait(weight->meta.dtype)->name);
  }
  if (gate) {
    if (mag_unlikely(!mag_tensor_is_shape_eq(gate, x)))
      return mag_set_error(err, MAG_ERR_SHAPE, "rms_norm: gate must have the same shape as the input.");
    if (mag_unlikely(!(mag_dtype_bit(gate->meta.dtype) & MAG_DTYPE_MASK_FP)))
      return mag_set_error(err, MAG_ERR_PARAM, "rms_norm: gate must be floating point, but got %s.", mag_type_trait(gate->meta.dtype)->name);
  }
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *ins[3] = {mag__contiguous(&s, x), NULL, NULL};
  mag_u32_t num_in = 1;
  if (weight) ins[num_in++] = weight->meta.dtype == x->meta.dtype ? mag__contiguous(&s, weight) : mag__cast(&s, weight, x->meta.dtype);
  if (gate) ins[num_in++] = gate->meta.dtype == x->meta.dtype ? mag__contiguous(&s, gate) : mag__cast(&s, gate, x->meta.dtype);
  if (!mag_imm_ok(&s)) return mag_imm_end(&s);
  if (!mag_imm_check(&s, mag_check_dtype_and_device_compat(err, MAG_OP_RMS_NORM, ins, num_in))) return mag_imm_end(&s);
  mag_tensor_t *r = mag__empty_like(&s, ins[0]);
  mag_op_params_t params = {.rms_norm = {.eps = eps, .weight_offset = weight ? weight_offset : 0.0, .sq_scale = l2 ? 1.0 : 1.0/(mag_f64_t)dim, .gated = gate ? 1u : 0u}};
  if (mag_imm_ok(&s) && dim > 0) mag_imm_check(&s, mag_dispatch(err, MAG_OP_RMS_NORM, false, ins, num_in, &r, 1, &params));
  return mag_imm_finalize(&s, out_result, r);
}

mag_status_t mag_rms_norm(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *weight, mag_f64_t eps, mag_f64_t weight_offset) {
  return mag_rms_norm_impl(err, out_result, x, weight, NULL, eps, weight_offset, false);
}

mag_status_t mag_rms_norm_gated(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *weight, mag_tensor_t *gate, mag_f64_t eps, mag_f64_t weight_offset) {
  return mag_rms_norm_impl(err, out_result, x, weight, gate, eps, weight_offset, false);
}

mag_status_t mag_swiglu(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  return mag_op_stub_binary(err, out_result, MAG_OP_SWIGLU, x, y, 0);
}

mag_status_t mag_l2_norm(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_i64_t dim, mag_f64_t eps) {
  *out_result = NULL;
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "l2_norm: input tensor must not be NULL.");
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank < 1))
    return mag_set_error(err, MAG_ERR_RANK, "l2_norm: input must have rank >= 1.");
  if (dim < 0) dim += rank;
  if (mag_unlikely(dim < 0 || dim >= rank))
    return mag_set_error(err, MAG_ERR_PARAM, "l2_norm: dim out of range for rank %" PRIi64 ".", rank);
  if (dim == rank-1) return mag_rms_norm_impl(err, out_result, x, NULL, NULL, eps, 0.0, true);
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *xm = mag__movedim(&s, x, dim, rank-1);
  mag_tensor_t *r = NULL;
  if (mag_imm_ok(&s)) r = mag_imm_track(&s, mag_rms_norm_impl(s.err_sink, &r, xm, NULL, NULL, eps, 0.0, true), &r);
  return mag_imm_finalize(&s, out_result, mag__movedim(&s, r, rank-1, dim));
}

mag_status_t mag_repeat_back(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, mag_tensor_t *y) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_REPEAT_BACK, (mag_tensor_t *[]) {x, y}, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_empty(err, &result, x->ctx, x->meta.dtype, y->meta.coords.rank, y->meta.coords.shape, mag_tensor_device_id(x));
  if (mag_iserr(stat)) return stat;
  /* TODO: Check for broadcastability of x and y */
  stat = mag_dispatch(err, MAG_OP_REPEAT_BACK, false, (mag_tensor_t *[2]) {x, y}, 2, &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_repeat(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, const mag_i64_t *repeats, mag_i64_t num_reps) {
  *out_result = NULL;
  if (mag_unlikely(!x))
      return mag_set_error(err, MAG_ERR_PARAM, "repeat: input tensor must not be NULL.");
  if (mag_unlikely(!(repeats != NULL && num_reps > 0)))
      return mag_set_error(err, MAG_ERR_PARAM, "repeat: repeats must be a non-empty sequence.");
  mag_i64_t in_rank = x->meta.coords.rank;
  mag_i64_t out_rank = in_rank > num_reps ? in_rank : num_reps;
  if (mag_unlikely(!(out_rank <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_PARAM, "repeat: result rank would exceed MAG_MAX_DIMS.");
  mag_op_params_t params = {0};
  params.repeat.in_rank = in_rank;
  params.repeat.rank = out_rank;
  mag_i64_t lead_x = out_rank - in_rank;
  mag_i64_t lead_r = out_rank - num_reps;
  for (mag_i64_t d=0; d < out_rank; ++d) {
    mag_i64_t is = d >= lead_x ? x->meta.coords.shape[d - lead_x] : 1;
    mag_i64_t rs = d >= lead_r ? repeats[d - lead_r] : 1;
    if (mag_unlikely(!(rs >= 0)))
        return mag_set_error(err, MAG_ERR_PARAM, "repeat: repeat counts must be >= 0.");
    params.repeat.in_shape[d] = is;
    params.repeat.out_shape[d] = is*rs;
  }
  mag_tensor_t *result = NULL;
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_REPEAT, &x, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_empty(err, &result, x->ctx, x->meta.dtype, out_rank, params.repeat.out_shape, mag_tensor_device_id(x));
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_REPEAT, false, &x, 1, &result, 1, &params);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_repeat_interleave(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x, bool flatten, mag_i64_t dim, const mag_i64_t *counts, mag_i64_t num_counts) {
  *out_result = NULL;
  if (mag_unlikely(!x))
      return mag_set_error(err, MAG_ERR_PARAM, "repeat_interleave: input tensor must not be NULL.");
  if (mag_unlikely(!(counts != NULL && num_counts > 0)))
      return mag_set_error(err, MAG_ERR_PARAM, "repeat_interleave: counts must be a non-empty sequence.");
  for (mag_i64_t i=0; i < num_counts; ++i)
    if (mag_unlikely(counts[i] < 0))
        return mag_set_error(err, MAG_ERR_PARAM, "repeat_interleave: counts must be >= 0.");
  mag_op_params_t params = {0};
  params.repeat_interleave.flatten = flatten;
  params.repeat_interleave.counts = counts;
  params.repeat_interleave.count_len = num_counts;
  mag_tensor_t *xin = NULL;
  mag_i64_t shape[MAG_MAX_DIMS];
  mag_status_t stat = MAG_OK;
  if (flatten) {
    if (mag_unlikely(!(num_counts == 1 || num_counts == x->meta.numel)))
        return mag_set_error(err, MAG_ERR_PARAM, "repeat_interleave: counts length (%" PRIi64 ") must match input numel (%" PRIi64 ") when dim is None.", num_counts, x->meta.numel);
    mag_i64_t out_n = 0;
    if (num_counts == 1)
      out_n = x->meta.numel*counts[0];
    else
      for (mag_i64_t i=0; i < num_counts; ++i) out_n += counts[i];
    params.repeat_interleave.rank = 1;
    params.repeat_interleave.out_shape[0] = out_n;
    stat = mag_contiguous(err, &xin, x);
    if (mag_iserr(stat)) return stat;
  } else {
    if (mag_unlikely(!(x->meta.coords.rank > 0)))
        return mag_set_error(err, MAG_ERR_DIM, "repeat_interleave: input must have rank >= 1.");
    mag_norm_axis(&dim, x->meta.coords.rank);
    if (mag_unlikely(!(dim >= 0 && dim < x->meta.coords.rank)))
        return mag_set_error(err, MAG_ERR_DIM, "repeat_interleave: dim must be in [0, %" PRIi64 "), but got %" PRIi64 ".", x->meta.coords.rank, dim);
    params.repeat_interleave.dim = dim;
    params.repeat_interleave.rank = x->meta.coords.rank;
    memcpy(shape, x->meta.coords.shape, params.repeat_interleave.rank*sizeof(*shape));
    mag_i64_t axis_len = x->meta.coords.shape[dim];
    if (mag_unlikely(!(num_counts == 1 || num_counts == axis_len)))
        return mag_set_error(err, MAG_ERR_PARAM, "repeat_interleave: counts length (%" PRIi64 ") must match size of dim (%" PRIi64 ").", num_counts, axis_len);
    if (num_counts == 1)
      shape[dim] *= counts[0];
    else {
      mag_i64_t sum = 0;
      for (mag_i64_t i=0; i < num_counts; ++i) sum += counts[i];
      shape[dim] = sum;
    }
    memcpy(params.repeat_interleave.out_shape, shape, params.repeat_interleave.rank*sizeof(*params.repeat_interleave.out_shape));
    stat = mag_contiguous(err, &xin, x);
    if (mag_iserr(stat)) return stat;
  }
  mag_tensor_t *result = NULL;
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_REPEAT_INTERLEAVE, &xin, 1);
  if (mag_iserr(stat)) return stat;
  stat = mag_empty(err, &result, x->ctx, x->meta.dtype, params.repeat_interleave.rank, flatten ? params.repeat_interleave.out_shape : shape, mag_tensor_device_id(xin));
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *inputs[2] = {xin, NULL};
  mag_u32_t num_in = 1;
  if (xin->meta.flags & MAG_TFLAG_REQUIRES_GRAD && mag_ctx_grad_recorder_is_running(x->ctx)) {
    mag_tensor_t *host_counts = NULL;
    stat = mag_empty(err, &host_counts, x->ctx, MAG_DTYPE_INT64, 1, &num_counts, mag_device(CPU, 0));
    if (mag_iserr(stat)) return stat;
    stat = mag_copy_raw_(err, host_counts, counts, (size_t)num_counts*sizeof(*counts));
    if (mag_isok(stat)) stat = mag_transfer(err, &inputs[1], host_counts, mag_tensor_device_id(xin));
    mag_tensor_decref(host_counts);
    if (mag_iserr(stat)) return stat;
    num_in = 2;
  }
  stat = mag_dispatch(err, MAG_OP_REPEAT_INTERLEAVE, false, inputs, num_in, &result, 1, &params);
  if (inputs[1]) mag_tensor_decref(inputs[1]);
  if (mag_iserr(stat)) return stat;
  mag_tensor_decref(xin);
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_gather(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor, mag_i64_t dim, mag_tensor_t *idx) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  if (mag_unlikely(!(idx->meta.dtype == MAG_DTYPE_INT64)))
      return mag_set_error(err, MAG_ERR_PARAM, "gather: index tensor must have dtype i64, but got %s.", mag_type_trait(idx->meta.dtype)->name);
  if (tensor->meta.coords.rank > 0) mag_norm_axis(&dim, tensor->meta.coords.rank);
  if (mag_unlikely(!(dim >= 0 && dim < tensor->meta.coords.rank)))
      return mag_set_error(err, MAG_ERR_PARAM, "gather: dim must be in [-%" PRIi64 ", %" PRIi64 "), but got %" PRIi64 ".", tensor->meta.coords.rank, tensor->meta.coords.rank, dim);
  if (mag_unlikely(!(idx->meta.coords.rank == tensor->meta.coords.rank)))
      return mag_set_error(err, MAG_ERR_PARAM, "gather: index rank (%" PRIi64 ") must equal input rank (%" PRIi64 "). Use embedding() for row-select indexing.", idx->meta.coords.rank, tensor->meta.coords.rank);
  mag_norm_axis(&dim, tensor->meta.coords.rank);
  if (mag_unlikely(!(dim >= 0 && dim < tensor->meta.coords.rank)))
      return mag_set_error(err, MAG_ERR_DIM, "gather: normalized dim %" PRIi64 " is out of range [0, %" PRIi64 ").", dim, tensor->meta.coords.rank);
  /* Output shape equals index shape (same as torch.gather). */
  mag_i64_t ork = idx->meta.coords.rank;
  mag_i64_t ax[MAG_MAX_DIMS];
  for (mag_i64_t i = 0; i < ork; ++i) ax[i] = idx->meta.coords.shape[i];
  mag_status_t stat = mag_empty(err, &result, tensor->ctx, tensor->meta.dtype, ork, ax, mag_tensor_device_id(tensor));
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {
    .gather = {.dim = dim}
  };
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_GATHER, (mag_tensor_t *[2]){tensor, idx}, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_GATHER, false, (mag_tensor_t *[2]) {tensor, idx}, 2, &result, 1, &params);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_embedding(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *weight, mag_tensor_t *indices) {
  *out_result = NULL;
  mag_tensor_t *result = NULL;
  if (indices->meta.dtype != MAG_DTYPE_INT64 && mag_tensor_is_integer_typed(indices) && indices->meta.dtype != MAG_DTYPE_BOOLEAN) {
    mag_tensor_t *idx64 = NULL;
    mag_status_t stat = mag_cast(err, &idx64, indices, MAG_DTYPE_INT64);
    if (mag_iserr(stat)) return stat;
    stat = mag_embedding(err, out_result, weight, idx64);
    mag_tensor_decref(idx64);
    return stat;
  }
  if (mag_unlikely(indices->meta.dtype != MAG_DTYPE_INT64))
      return mag_set_error(err, MAG_ERR_PARAM, "embedding: indices tensor must have dtype i64, but got %s.", mag_type_trait(indices->meta.dtype)->name);
  if (mag_unlikely(weight->meta.coords.rank < 1))
      return mag_set_error(err, MAG_ERR_PARAM, "embedding: weight must have rank >= 1.");
  mag_i64_t ork = 0;
  mag_i64_t ax[MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < indices->meta.coords.rank; ++i)
    ax[ork++] = indices->meta.coords.shape[i];
  for (mag_i64_t i=1; i < weight->meta.coords.rank; ++i)
    ax[ork++] = weight->meta.coords.shape[i];
  if (mag_unlikely(!(ork >= 0 && ork <= MAG_MAX_DIMS)))
      return mag_set_error(err, MAG_ERR_RANK, "embedding: output rank must be in [0, %d], but got %" PRIi64 ".", MAG_MAX_DIMS, ork);
  mag_status_t stat = mag_empty(err, &result, weight->ctx, weight->meta.dtype, ork, ax, mag_tensor_device_id(weight));
  if (mag_iserr(stat)) return stat;
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_EMBEDDING, (mag_tensor_t *[2]){weight, indices}, 0);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_EMBEDDING, false, (mag_tensor_t *[2]) {weight, indices}, 2, &result, 1, NULL);
  if (mag_iserr(stat)) return stat;
  *out_result = result;
  return MAG_OK;
}

static mag_status_t mag_index_add_validate(mag_error_t *err, mag_tensor_t *self, mag_i64_t *dim_io, mag_tensor_t *index, mag_tensor_t *source) {
  mag_i64_t dim = *dim_io;
  if (mag_unlikely(!(self != NULL && index != NULL && source != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "index_add_: tensors must not be NULL.");
  if (mag_unlikely(index->meta.dtype != MAG_DTYPE_INT64))
      return mag_set_error(err, MAG_ERR_PARAM, "index_add_: index must have dtype i64, but got %s.", mag_type_trait(index->meta.dtype)->name);
  if (mag_unlikely(index->meta.coords.rank != 1))
      return mag_set_error(err, MAG_ERR_PARAM, "index_add_: index must be 1-D, but got rank %" PRIi64 ".", index->meta.coords.rank);
  if (mag_unlikely(self->meta.coords.rank <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "index_add_: self must have rank >= 1.");
  if (mag_unlikely(source->meta.coords.rank != self->meta.coords.rank))
      return mag_set_error(err, MAG_ERR_PARAM, "index_add_: source rank (%" PRIi64 ") must match self rank (%" PRIi64 ").", source->meta.coords.rank, self->meta.coords.rank);
  if (mag_unlikely(self->meta.dtype != source->meta.dtype))
      return mag_set_error(err, MAG_ERR_PARAM, "index_add_: self and source must have the same dtype, but got %s and %s.", mag_type_trait(self->meta.dtype)->name, mag_type_trait(source->meta.dtype)->name);
  mag_norm_axis(&dim, self->meta.coords.rank);
  if (mag_unlikely(!(dim >= 0 && dim < self->meta.coords.rank)))
      return mag_set_error(err, MAG_ERR_DIM, "index_add_: dim must be in [0, %" PRIi64 "), but got %" PRIi64 ".", self->meta.coords.rank, dim);
  mag_i64_t idx_len = index->meta.coords.shape[0];
  for (mag_i64_t d=0; d < self->meta.coords.rank; ++d) {
    if (d == dim) {
      if (mag_unlikely(source->meta.coords.shape[d] != idx_len))
          return mag_set_error(err, MAG_ERR_PARAM, "index_add_: source size along dim (%" PRIi64 ") must match index length (%" PRIi64 ").", source->meta.coords.shape[d], idx_len);
    } else {
      if (mag_unlikely(source->meta.coords.shape[d] != self->meta.coords.shape[d]))
          return mag_set_error(err, MAG_ERR_PARAM, "index_add_: source shape must match self on non-index dimensions (mismatch on dim %" PRIi64 ").", d);
    }
  }
  *dim_io = dim;
  return MAG_OK;
}

mag_status_t mag_index_add_(mag_error_t *err, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *index, mag_tensor_t *source, mag_f64_t alpha) {
  mag_status_t stat = mag_index_add_validate(err, self, &dim, index, source);
  if (mag_iserr(stat)) return stat;
  stat = mag_check_inplace_grad_ok(err, self);
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {.index_add = {.dim = dim, .alpha = alpha}};
  mag_tensor_t *inputs[3] = {self, source, index};
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_INDEX_ADD, inputs, 0);
  if (mag_iserr(stat)) return stat;
  return mag_dispatch(err, MAG_OP_INDEX_ADD, true, inputs, 3, &self, 1, &params);
}

mag_status_t mag_index_add(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *index, mag_tensor_t *source, mag_f64_t alpha) {
  *out_result = NULL;
  mag_status_t stat = mag_index_add_validate(err, self, &dim, index, source);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *inputs[3] = {self, source, index};
  stat = mag_check_dtype_and_device_compat(err, MAG_OP_INDEX_ADD, inputs, 0);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *result = NULL;
  bool grad_was_on = mag_ctx_grad_recorder_is_running(self->ctx);
  if (grad_was_on) mag_ctx_grad_recorder_stop(self->ctx);
  stat = mag_clone(err, &result, self);
  if (grad_was_on) mag_ctx_grad_recorder_start(self->ctx);
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {.index_add = {.dim = dim, .alpha = alpha}};
  stat = mag_dispatch(err, MAG_OP_INDEX_ADD, false, inputs, 3, &result, 1, &params);
  if (mag_iserr(stat)) { mag_tensor_decref(result); return stat; }
  *out_result = result;
  return MAG_OK;
}

static mag_status_t mag_scatter_validate(mag_error_t *err, const char *name, mag_tensor_t *self, mag_i64_t *dim, mag_tensor_t *index, mag_tensor_t *src) {
  if (mag_unlikely(!(self != NULL && index != NULL && src != NULL)))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: tensors must not be NULL.", name);
  if (mag_unlikely(index->meta.dtype != MAG_DTYPE_INT64))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: index must have dtype i64, but got %s.", name, mag_type_trait(index->meta.dtype)->name);
  if (mag_unlikely(self->meta.dtype != src->meta.dtype))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: self and src must have the same dtype, but got %s and %s.", name, mag_type_trait(self->meta.dtype)->name, mag_type_trait(src->meta.dtype)->name);
  if (mag_unlikely(self->meta.coords.rank <= 0))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: self must have rank >= 1.", name);
  if (mag_unlikely(index->meta.coords.rank != self->meta.coords.rank || src->meta.coords.rank != self->meta.coords.rank))
      return mag_set_error(err, MAG_ERR_PARAM, "%s: self, index and src must have the same rank (got %" PRIi64 ", %" PRIi64 ", %" PRIi64 ").", name, self->meta.coords.rank, index->meta.coords.rank, src->meta.coords.rank);
  mag_norm_axis(dim, self->meta.coords.rank);
  if (mag_unlikely(!(*dim >= 0 && *dim < self->meta.coords.rank)))
      return mag_set_error(err, MAG_ERR_DIM, "%s: dim must be in [0, %" PRIi64 "), but got %" PRIi64 ".", name, self->meta.coords.rank, *dim);
  for (mag_i64_t d=0; d < self->meta.coords.rank; ++d) {
    if (mag_unlikely(index->meta.coords.shape[d] > src->meta.coords.shape[d]))
        return mag_set_error(err, MAG_ERR_PARAM, "%s: index size (%" PRIi64 ") must be <= src size (%" PRIi64 ") on dim %" PRIi64 ".", name, index->meta.coords.shape[d], src->meta.coords.shape[d], d);
    if (d != *dim && mag_unlikely(index->meta.coords.shape[d] > self->meta.coords.shape[d]))
        return mag_set_error(err, MAG_ERR_PARAM, "%s: index size (%" PRIi64 ") must be <= self size (%" PRIi64 ") on dim %" PRIi64 ".", name, index->meta.coords.shape[d], self->meta.coords.shape[d], d);
  }
  return MAG_OK;
}

static mag_status_t mag_scatter_impl(mag_error_t *err, mag_opcode_t op, const char *name, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *index, mag_tensor_t *src) {
  mag_status_t stat = mag_scatter_validate(err, name, self, &dim, index, src);
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {
    .scatter = {.dim = dim}
  };
  mag_tensor_t *inputs[3] = {self, src, index};
  stat = mag_check_dtype_and_device_compat(err, op, inputs, 0);
  if (mag_iserr(stat)) return stat;
  return mag_dispatch(err, op, true, inputs, 3, &self, 1, &params);
}

static mag_status_t mag_scatter_impl_out(mag_error_t *err, mag_opcode_t op, const char *name, mag_tensor_t **out_result, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *index, mag_tensor_t *src) {
  *out_result = NULL;
  mag_status_t stat = mag_scatter_validate(err, name, self, &dim, index, src);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *inputs[3] = {self, src, index};
  stat = mag_check_dtype_and_device_compat(err, op, inputs, 0);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *result = NULL;
  bool grad_was_on = mag_ctx_grad_recorder_is_running(self->ctx);
  if (grad_was_on) mag_ctx_grad_recorder_stop(self->ctx);
  stat = mag_clone(err, &result, self);
  if (grad_was_on) mag_ctx_grad_recorder_start(self->ctx);
  if (mag_iserr(stat)) return stat;
  mag_op_params_t params = {
    .scatter = {.dim = dim}
  };
  stat = mag_dispatch(err, op, false, inputs, 3, &result, 1, &params);
  if (mag_iserr(stat)) {
    mag_tensor_decref(result);
    return stat;
  }
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_scatter_(mag_error_t *err, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *index, mag_tensor_t *src) {
  mag_status_t stat = mag_check_inplace_grad_ok(err, self);
  if (mag_iserr(stat)) return stat;
  return mag_scatter_impl(err, MAG_OP_SCATTER, "scatter_", self, dim, index, src);
}

mag_status_t mag_scatter(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *index, mag_tensor_t *src) {
  return mag_scatter_impl_out(err, MAG_OP_SCATTER, "scatter", out_result, self, dim, index, src);
}

mag_status_t mag_scatter_add_(mag_error_t *err, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *idx, mag_tensor_t *src) {
  mag_status_t stat = mag_check_inplace_grad_ok(err, self);
  if (mag_iserr(stat)) return stat;
  return mag_scatter_impl(err, MAG_OP_SCATTER_ADD, "scatter_add_", self, dim, idx, src);
}

mag_status_t mag_scatter_add(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *self, mag_i64_t dim, mag_tensor_t *idx, mag_tensor_t *src) {
  return mag_scatter_impl_out(err, MAG_OP_SCATTER_ADD, "scatter_add", out_result, self, dim, idx, src);
}

mag_status_t mag_copy_(mag_error_t *err, mag_tensor_t *dst, mag_tensor_t *src) {
  if (mag_unlikely(!(dst && src)))
      return mag_set_error(err, MAG_ERR_PARAM, "copy: source and destination tensors must not be NULL.");
  if (mag_unlikely(!mag_tensor_is_shape_eq(dst, src)))
      return mag_set_error(err, MAG_ERR_PARAM, "copy: source and destination must have the same shape.");
  if (mag_unlikely(dst->meta.dtype != src->meta.dtype))
      return mag_set_error(err, MAG_ERR_PARAM,
        "copy: source and destination must have the same dtype, but got %s and %s.",
        mag_type_trait(src->meta.dtype)->name,
        mag_type_trait(dst->meta.dtype)->name
      );
  if (!mag_device_id_eq(mag_tensor_device_id(dst), mag_tensor_device_id(src)))
    return mag_transfer_(err, dst, src);
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_CLONE, (mag_tensor_t *[2]){src, dst}, 2);
  if (mag_iserr(stat)) return stat;
  stat = mag_dispatch(err, MAG_OP_CLONE, true, &src, 1, &dst, 1, NULL);
  if (mag_iserr(stat)) return stat;
  return MAG_OK;
}

mag_status_t mag_copy_raw_(mag_error_t *err, mag_tensor_t *tensor, const void *data, size_t size_bytes) {
  if (mag_unlikely(!(data != NULL && size_bytes > 0)))
      return mag_set_error(err, MAG_ERR_PARAM, "copy_raw: data pointer must not be NULL and size_bytes must be > 0.");
  if (mag_unlikely(tensor->meta.device->id.type != MAG_BACKEND_TYPE_CPU))
      return mag_set_error(err, MAG_ERR_PARAM, "copy_raw: tensor storage must reside on CPU, but got %s.", mag_backend_type_to_str(tensor->meta.device->id.type));
  if (mag_unlikely(mag_tensor_numbytes(tensor) != size_bytes))
      return mag_set_error(err, MAG_ERR_PARAM, "copy_raw: buffer size (%" PRIu64 " bytes) does not match the tensor size (%" PRIu64 " bytes).", (mag_u64_t)size_bytes, (mag_u64_t)mag_tensor_numbytes(tensor));
  if (mag_unlikely(!mag_tensor_is_contiguous(tensor)))
      return mag_set_error(err, MAG_ERR_PARAM, "copy_raw: tensor must be contiguous to load from a raw buffer.");
  if (mag_unlikely(!(tensor->storage->flags & MAG_STORAGE_FLAG_ACCESS_W)))
      return mag_set_error(err, MAG_ERR_PARAM, "copy_raw: tensor is read-only (a shared scalar constant or a read-only borrowed buffer).");
  mag_status_t stat = mag_sto_sync_barrier_w(err, tensor->storage); /* Queued commands may still read or write the tensor */
  if (mag_iserr(stat)) return stat;
  void *dst = (void *)mag_tensor_data_ptr_mut(tensor);
  memcpy(dst, data, size_bytes);
  return MAG_OK;
}

mag_status_t mag_zeros_(mag_error_t *err, mag_tensor_t *tensor) {
  return mag_fill_(err, tensor, mag_scalar_from_uint64(0));
}

mag_status_t mag_ones_(mag_error_t *err, mag_tensor_t *tensor) {
  return mag_fill_(err, tensor, mag_scalar_from_uint64(1));
}

/* Bool tensors must only ever hold 0 or 1 bytes; a raw fill of 2 would make later bitwise/byte-level ops see a non-canonical bool. */
static mag_scalar_t mag_fill_value_for(mag_dtype_t dtype, mag_scalar_t value) {
  if (dtype != MAG_DTYPE_BOOLEAN) return value;
  bool nz = mag_scalar_is_float64(value) ? mag_scalar_as_float64(value) != 0.0
          : mag_scalar_is_int64(value) ? mag_scalar_as_int64(value) != 0
          : mag_scalar_as_uint64(value) != 0;
  return mag_scalar_from_uint64(nz);
}

mag_status_t mag_fill_(mag_error_t *err, mag_tensor_t *tensor, mag_scalar_t value) {
  mag_op_params_t params = {
    .fill = {.value = mag_fill_value_for(tensor->meta.dtype, value)}
  };
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_FILL, NULL, 0);
  if (mag_iserr(stat)) return stat;
  return mag_dispatch(err, MAG_OP_FILL, false, NULL, 0, &tensor, 1, &params);
}

mag_status_t mag_masked_fill(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor, mag_tensor_t *mask, mag_scalar_t value) {
  *out_result = NULL;
  mag_op_params_t params = {
    .fill = {.value = mag_fill_value_for(tensor->meta.dtype, value)}
  };
  mag_tensor_t *inputs[2] = {tensor, mask};
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_MASKED_FILL, inputs, 2);
  if (mag_iserr(stat)) return stat;
  mag_i64_t shape[MAG_MAX_DIMS], rank = 0;
  if (mag_unlikely(!mag_coords_broadcast_shape(&tensor->meta.coords, &mask->meta.coords, shape, &rank)))
    return mag_set_error(err, MAG_ERR_SHAPE, "masked_fill: mask shape is not broadcastable with the tensor shape.");
  mag_tensor_t *x = tensor;
  if (rank != tensor->meta.coords.rank || 0!=memcmp(shape, tensor->meta.coords.shape, rank*sizeof(*shape))) {
    stat = mag_broadcast(err, &x, tensor, rank, shape);
    if (mag_iserr(stat)) return stat;
    inputs[0] = x;
  }
  mag_tensor_t *result = NULL;
  stat = mag_empty(err, &result, tensor->ctx, tensor->meta.dtype, rank, shape, mag_tensor_device_id(tensor));
  if (mag_iserr(stat)) {
    if (x != tensor) mag_tensor_decref(x);
    return stat;
  }
  stat = mag_dispatch(err, MAG_OP_MASKED_FILL, false, inputs, 2, &result, 1, &params);
  if (x != tensor) mag_tensor_decref(x);
  if (mag_iserr(stat)) {
    mag_tensor_decref(result);
    return stat;
  }
  *out_result = result;
  return MAG_OK;
}

mag_status_t mag_masked_fill_(mag_error_t *err, mag_tensor_t *tensor, mag_tensor_t *mask, mag_scalar_t value) {
  mag_op_params_t params = {
    .fill = {.value = mag_fill_value_for(tensor->meta.dtype, value)}
  };
  mag_tensor_t *inputs[2] = {tensor, mask};
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_MASKED_FILL, inputs, 2);
  if (mag_iserr(stat)) return stat;
  mag_i64_t shape[MAG_MAX_DIMS], rank = 0;
  if (mag_unlikely(!mag_coords_broadcast_shape(&tensor->meta.coords, &mask->meta.coords, shape, &rank)
    || rank != tensor->meta.coords.rank || memcmp(shape, tensor->meta.coords.shape, rank*sizeof(*shape))))
    return mag_set_error(err, MAG_ERR_SHAPE, "masked_fill_: mask must broadcast to the shape of the tensor being filled.");
  stat = mag_check_inplace_grad_ok(err, tensor);
  if (mag_iserr(stat)) return stat;
  return mag_dispatch(err, MAG_OP_MASKED_FILL, true, inputs, 2, &tensor, 1, &params);
}

mag_status_t mag_uniform_(mag_error_t *err, mag_tensor_t *tensor, mag_scalar_t low, mag_scalar_t high) {
  if (mag_unlikely(!mag_scalar_same_type(low, high)))
      return mag_set_error(err, MAG_ERR_PARAM, "uniform_: low and high must have the same scalar type.");
  if (mag_unlikely(!mag_tensor_is_numeric_typed(tensor)))
      return mag_set_error(err, MAG_ERR_PARAM, "uniform_: requires a numeric tensor dtype, but got %s.", mag_type_trait(tensor->meta.dtype)->name);
  if (mag_scalar_is_float64(low)) {
    if (mag_unlikely(mag_scalar_as_float64(low) >= mag_scalar_as_float64(high)))
        return mag_set_error(err, MAG_ERR_PARAM, "uniform_: low must be less than high (got low=%f, high=%f).", mag_scalar_as_float64(low), mag_scalar_as_float64(high));
  } else if (mag_scalar_is_int64(low)) {
    if (mag_unlikely(mag_scalar_as_int64(low) >= mag_scalar_as_int64(high)))
        return mag_set_error(err, MAG_ERR_PARAM, "uniform_: low must be less than high (got low=%" PRIi64 ", high=%" PRIi64 ").", mag_scalar_as_int64(low), mag_scalar_as_int64(high));
  } else if (mag_scalar_is_uint64(low)) {
    if (mag_unlikely(mag_scalar_as_uint64(low) >= mag_scalar_as_uint64(high)))
        return mag_set_error(err, MAG_ERR_PARAM, "uniform_: low must be less than high (got low=%" PRIu64 ", high=%" PRIu64 ").", mag_scalar_as_uint64(low), mag_scalar_as_uint64(high));
  } else {
    return mag_set_error(err, MAG_ERR_PARAM, "uniform_: unsupported scalar type for low/high.");
  }
  if (mag_tensor_is_integer_typed(tensor)) {
    if (mag_scalar_is_int64(low)) {
      high = mag_scalar_from_int64(mag_scalar_as_int64(high)-1);
    } else if (mag_scalar_is_uint64(low)) {
      high = mag_scalar_from_uint64(mag_scalar_as_uint64(high)-1);
    } else {
      mag_f64_t lo = ceil(mag_scalar_as_float64(low));
      mag_f64_t hi = ceil(mag_scalar_as_float64(high))-1.0;
      if (mag_unlikely(hi < lo))
        return mag_set_error(err, MAG_ERR_PARAM, "uniform_: no integer lies in [%f, %f).", mag_scalar_as_float64(low), mag_scalar_as_float64(high));
      low = mag_scalar_from_int64(mag_sat_cvt_f642i64(lo));
      high = mag_scalar_from_int64(mag_sat_cvt_f642i64(hi));
    }
  }
  mag_op_params_t params = {
    .uniform = {.low = low, .high = high}
  };
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_RAND_UNIFORM, NULL, 0);
  if (mag_iserr(stat)) return stat;
  return mag_dispatch(err, MAG_OP_RAND_UNIFORM, false, NULL, 0, &tensor, 1, &params);
}

mag_status_t mag_normal_(mag_error_t *err, mag_tensor_t *tensor, mag_scalar_t mean, mag_scalar_t stddev) {
  if (mag_unlikely(!(mag_scalar_is_float64(mean) && mag_scalar_is_float64(stddev))))
      return mag_set_error(err, MAG_ERR_PARAM, "normal_: mean and stddev must be floating-point scalars.");
  if (mag_unlikely(!mag_tensor_is_floating_point_typed(tensor)))
      return mag_set_error(err, MAG_ERR_PARAM, "normal_: requires a floating-point tensor dtype, but got %s.", mag_type_trait(tensor->meta.dtype)->name);
  if (mag_unlikely(!(mag_scalar_as_float64(stddev) >= 0.0)))
      return mag_set_error(err, MAG_ERR_PARAM, "normal_: stddev must be >= 0, but got %f.", mag_scalar_as_float64(stddev));
  mag_op_params_t params = {
    .normal = {.mean = mean, .std = stddev}
  };
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_RAND_NORMAL, NULL, 0);
  if (mag_iserr(stat)) return stat;
  return mag_dispatch(err, MAG_OP_RAND_NORMAL, false, NULL, 0, &tensor, 1, &params);
}

mag_status_t mag_bernoulli_(mag_error_t *err, mag_tensor_t *tensor, mag_f64_t p) {
  if (mag_unlikely(!(tensor->meta.dtype == MAG_DTYPE_BOOLEAN)))
      return mag_set_error(err, MAG_ERR_PARAM, "bernoulli_: requires a bool tensor dtype, but got %s.", mag_type_trait(tensor->meta.dtype)->name);
  if (mag_unlikely(!(p >= 0.0 && p <= 1.0)))
      return mag_set_error(err, MAG_ERR_PARAM, "bernoulli_: probability p must be in [0.0, 1.0], but got %f.", p);
  mag_op_params_t params = {
    .bernoulli = {.p = p}
  };
  mag_status_t stat = mag_check_dtype_and_device_compat(err, MAG_OP_RAND_BERNOULLI, NULL, 0);
  if (mag_iserr(stat)) return stat;
  return mag_dispatch(err, MAG_OP_RAND_BERNOULLI, false, NULL, 0, &tensor, 1, &params);
}

mag_status_t mag_detach(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *tensor) {
  *out_result = NULL;
  mag_context_t *ctx = tensor->ctx;
  bool recording = mag_ctx_grad_recorder_is_running(ctx);
  if (recording) mag_ctx_grad_recorder_stop(ctx);
  mag_status_t stat = mag_view(err, out_result, tensor, tensor->meta.coords.shape, tensor->meta.coords.rank);
  if (recording) mag_ctx_grad_recorder_start(ctx);
  if (mag_iserr(stat)) return stat;
  mag_tensor_t *target = *out_result;
  if (target->au_state) {
    mag_rc_decref(target->au_state);
    target->au_state = NULL;
  }
  target->meta.flags &= ~MAG_TFLAG_REQUIRES_GRAD;
  return MAG_OK;
}

static mag_status_t mag_dsp_require_float(mag_error_t *err, const char *name, mag_tensor_t *x) {
  if (mag_unlikely(!x))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: input tensor must not be NULL.", name);
  if (mag_unlikely(!mag_tensor_is_floating_point_typed(x)))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: requires a floating-point tensor, but got %s.", name, mag_type_trait(x->meta.dtype)->name);
  return MAG_OK;
}

mag_status_t mag_i0(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *x) { /* TODO: dedicated kernel */
  *out_result = NULL;
  mag_status_t stat = mag_dsp_require_float(err, "i0", x);
  if (mag_iserr(stat)) return stat;
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *y = mag__muls(&s, mag__sqr(&s, x), 0.25);
  mag_tensor_t *t = mag__ones_like(&s, x);
  mag_tensor_t *r = t;
  size_t mark = mag_imm_mark(&s);
  for (mag_i32_t k=1; k < MAG_BESSEL_I0_TERMS && mag_imm_ok(&s); ++k) {
    t = mag__mul(&s, t, mag__divs(&s, y, (mag_f64_t)k*(mag_f64_t)k));
    r = mag__add(&s, r, t);
    mag_imm_collect(&s, mark, t, r, NULL);
  }
  return mag_imm_finalize(&s, out_result, r);
}

static bool mag_dsp_window_trivial(mag_status_t *stat, mag_error_t *err, mag_tensor_t **out_result, const char *name, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, mag_device_id_t device) {
  *out_result = NULL;
  if (mag_unlikely(n < 0)) {
    *stat = mag_set_error(err, MAG_ERR_PARAM, "%s: window length must be >= 0, but got %" PRIi64 ".", name, n);
    return true;
  }
  if (mag_unlikely(!mag_type_category_is_floating_point(type))) {
    *stat = mag_set_error(err, MAG_ERR_PARAM, "%s: requires a floating-point dtype, but got %s.", name, mag_type_trait(type)->name);
    return true;
  }
  if (n == 0) {
    *stat = mag_empty(err, out_result, ctx, type, 1, &n, device);
    return true;
  } else if (n == 1) {
    *stat = mag_ones(err, out_result, ctx, type, 1, &n, device);
    return true;
  }
  return false;
}

static mag_status_t mag_dsp_cosine_window(
  mag_error_t *err,
  mag_tensor_t **out_result,
  const char *name,
  mag_context_t *ctx,
  mag_dtype_t type,
  mag_i64_t n,
  bool periodic,
  mag_device_id_t device,
  const mag_f64_t *coeffs,
  size_t num_coeffs
) {
  mag_status_t stat = MAG_OK;
  if (mag_dsp_window_trivial(&stat, err, out_result, name, ctx, type, n, device)) return stat;
  mag_i64_t N = periodic ? n : n-1;
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *a = mag__divs(&s, mag__muls(&s, mag__arange(&s, ctx, type, 0, n, 1, device), MAG_TAU), (mag_f64_t)N);
  mag_tensor_t *acc = mag__rsubs(&s, coeffs[0], mag__muls(&s, mag__cos(&s, a), coeffs[1]));
  for (size_t k=2; k < num_coeffs; ++k) {
    mag_tensor_t *term = mag__muls(&s, mag__cos(&s, mag__muls(&s, a, (mag_f64_t)k)), coeffs[k]);
    acc = k&1 ? mag__sub(&s, acc, term) : mag__add(&s, acc, term);
  }
  return mag_imm_finalize(&s, out_result, acc);
}

mag_status_t mag_hann_window(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, bool periodic, mag_device_id_t device) {
  static const mag_f64_t coeffs[] = {0.5, 0.5};
  return mag_dsp_cosine_window(err, out_result, "hann_window", ctx, type, n, periodic, device, coeffs, sizeof(coeffs)/sizeof(*coeffs));
}

mag_status_t mag_hamming_window(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, bool periodic, mag_f64_t alpha, mag_f64_t beta, mag_device_id_t device) {
  const mag_f64_t coeffs[] = {alpha, beta};
  return mag_dsp_cosine_window(err, out_result, "hamming_window", ctx, type, n, periodic, device, coeffs, sizeof(coeffs)/sizeof(*coeffs));
}

mag_status_t mag_blackman_window(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, bool periodic, mag_device_id_t device) {
  static const mag_f64_t coeffs[] = {0.42, 0.5, 0.08};
  return mag_dsp_cosine_window(err, out_result, "blackman_window", ctx, type, n, periodic, device, coeffs, sizeof(coeffs)/sizeof(*coeffs));
}

mag_status_t mag_bartlett_window(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, bool periodic, mag_device_id_t device) {
  mag_status_t stat = MAG_OK;
  if (mag_dsp_window_trivial(&stat, err, out_result, "bartlett_window", ctx, type, n, device)) return stat;
  mag_i64_t N = periodic ? n : n-1;
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *t = mag__arange(&s, ctx, type, 0, n, 1, device);
  mag_tensor_t *w = mag__rsubs(&s, 1.0, mag__abs(&s, mag__subs(&s, mag__divs(&s, mag__muls(&s, t, 2.0), (mag_f64_t)N), 1.0)));
  return mag_imm_finalize(&s, out_result, w);
}

mag_status_t mag_kaiser_window(mag_error_t *err, mag_tensor_t **out_result, mag_context_t *ctx, mag_dtype_t type, mag_i64_t n, mag_f64_t beta, bool periodic, mag_device_id_t device) {
  mag_status_t stat = MAG_OK;
  if (mag_dsp_window_trivial(&stat, err, out_result, "kaiser_window", ctx, type, n, device)) return stat;
  mag_i64_t N = periodic ? n+1 : n;
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *t = mag__arange(&s, ctx, type, 0, n, 1, device);
  mag_tensor_t *a = mag__subs(&s, mag__divs(&s, mag__muls(&s, t, 2.0), (mag_f64_t)(N-1)), 1.0);
  mag_tensor_t *x = mag__muls(&s, mag__sqrt(&s, mag__clamp_mins(&s, mag__rsubs(&s, 1.0, mag__sqr(&s, a)), 0.0)), beta);
  mag_tensor_t *w = mag__divs(&s, mag__i0(&s, x), mag_bessel_i0(beta, MAG_BESSEL_I0_TERMS));
  return mag_imm_finalize(&s, out_result, w);
}

static void mag_dsp_dft_basis(mag_imm_t *s, mag_tensor_t **C, mag_tensor_t **S, mag_context_t *ctx, mag_dtype_t type, mag_device_id_t device, mag_i64_t rows, mag_i64_t cols, mag_i64_t N) {
  mag_dtype_t bt = MAG_DTYPE_FLOAT32;
  mag_tensor_t *rc = mag__outer(s, mag__arange(s, ctx, bt, 0, rows, 1, device), mag__arange(s, ctx, bt, 0, cols, 1, device));
  rc = mag__mod(s, rc, mag__scalar_of(s, ctx, bt, mag_scalar_from_float64((mag_f64_t)N), device));
  mag_tensor_t *theta = mag__muls(s, rc, MAG_TAU/(mag_f64_t)N);
  *C = mag__cast(s, mag__cos(s, theta), type);
  *S = mag__cast(s, mag__sin(s, theta), type);
}

static mag_status_t mag_dsp_check_axis(mag_error_t *err, const char *name, mag_tensor_t *x, mag_i64_t *dim) {
  mag_status_t stat = mag_dsp_require_float(err, name, x);
  if (mag_iserr(stat)) return stat;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank < 1))
    return mag_set_error(err, MAG_ERR_RANK, "%s: input must have rank >= 1, but got a scalar.", name);
  mag_norm_axis(dim, rank);
  if (mag_unlikely(!(*dim >= 0 && *dim < rank)))
    return mag_set_error(err, MAG_ERR_DIM, "%s: dim is out of range for rank %" PRIi64 ".", name, rank);
  return MAG_OK;
}

static mag_status_t mag_dsp_check_imag(mag_error_t *err, const char *name, mag_tensor_t *xr, mag_tensor_t *xi) {
  if (mag_unlikely(xi->meta.dtype != xr->meta.dtype))
    return mag_set_error(err, MAG_ERR_PARAM, "%s: real and imaginary parts must have the same dtype, but got %s and %s.", name, mag_type_trait(xr->meta.dtype)->name, mag_type_trait(xi->meta.dtype)->name);
  if (mag_unlikely(!mag_device_id_eq(mag_tensor_device_id(xr), mag_tensor_device_id(xi))))
    return mag_set_error(err, MAG_ERR_DEVICE, "%s: real and imaginary parts must be on the same device.", name);
  bool same = xr->meta.coords.rank == xi->meta.coords.rank;
  for (mag_i64_t i=0; same && i < xr->meta.coords.rank; ++i)
    same = xr->meta.coords.shape[i] == xi->meta.coords.shape[i];
  if (mag_unlikely(!same)) {
    char sr[MAG_FMT_DIM_BUF_SIZE];
    char si[MAG_FMT_DIM_BUF_SIZE];
    mag_fmt_shape(&sr, &xr->meta.coords.shape, xr->meta.coords.rank);
    mag_fmt_shape(&si, &xi->meta.coords.shape, xi->meta.coords.rank);
    return mag_set_error(err, MAG_ERR_SHAPE, "%s: real and imaginary parts must have the same shape, but got %s and %s.", name, sr, si);
  }
  return MAG_OK;
}

static void mag_dsp_yield_halves(mag_imm_t *s, mag_tensor_t **out_re, mag_tensor_t **out_im, mag_tensor_t *y, mag_i64_t half, mag_i64_t dim) {
  mag_tensor_t *parts[2];
  mag__split(s, parts, 2, y, half, -1);
  mag_tensor_t *re = mag__movedim(s, parts[0], -1, dim);
  mag_tensor_t *im = mag__movedim(s, parts[1], -1, dim);
  if (mag_imm_ok(s)) {
    mag_imm_yield(s, out_re, re);
    mag_imm_yield(s, out_im, im);
  }
}

static mag_status_t mag_dsp_cfft(mag_error_t *err, mag_tensor_t **out_re, mag_tensor_t **out_im, mag_tensor_t *xr, mag_tensor_t *xi, mag_i64_t dim, bool inv) { /* TODO: dedicated kernel */
  const char *name = inv ? "ifft" : "fft";
  *out_re = *out_im = NULL;
  mag_status_t stat = mag_dsp_check_axis(err, name, xr, &dim);
  if (mag_iserr(stat)) return stat;
  if (mag_unlikely(inv && !xi))
    return mag_set_error(err, MAG_ERR_PARAM, "ifft: imaginary part must not be NULL.");
  if (xi && mag_iserr(stat = mag_dsp_check_imag(err, name, xr, xi))) return stat;
  mag_i64_t N = xr->meta.coords.shape[dim];
  if (mag_unlikely(N <= 0))
    return mag_set_error(err, MAG_ERR_DIM, "%s: transform length must be > 0, but got %" PRIi64 ".", name, N);
  mag_imm_t s;
  mag_imm_start(&s, err);
  if (!xi) xi = mag__zeros_like(&s, xr);
  mag_tensor_t *C, *S;
  mag_dsp_dft_basis(&s, &C, &S, xr->ctx, xr->meta.dtype, mag_tensor_device_id(xr), N, N, N);
  if (inv) {
    C = mag__divs(&s, C, (mag_f64_t)N);
    S = mag__divs(&s, S, (mag_f64_t)N);
  }
  mag_tensor_t *nS = mag__neg(&s, S);
  mag_tensor_t *top = mag__cat(&s, (mag_tensor_t *[]){C, inv ? nS : S}, 2, 1);
  mag_tensor_t *bot = mag__cat(&s, (mag_tensor_t *[]){inv ? S : nS, C}, 2, 1);
  mag_tensor_t *M = mag__cat(&s, (mag_tensor_t *[]){top, bot}, 2, 0);
  mag_tensor_t *xrm = mag__movedim(&s, xr, dim, -1);
  mag_tensor_t *xim = mag__movedim(&s, xi, dim, -1);
  mag_tensor_t *x = mag__cat(&s, (mag_tensor_t *[]){xrm, xim}, 2, -1);
  mag_dsp_yield_halves(&s, out_re, out_im, mag__matmul(&s, x, mag__T(&s, M)), N, dim);
  return mag_imm_end(&s);
}

mag_status_t mag_fft(mag_error_t *err, mag_tensor_t **out_re, mag_tensor_t **out_im, mag_tensor_t *xr, mag_tensor_t *xi, mag_i64_t dim) {
  return mag_dsp_cfft(err, out_re, out_im, xr, xi, dim, false);
}

mag_status_t mag_ifft(mag_error_t *err, mag_tensor_t **out_re, mag_tensor_t **out_im, mag_tensor_t *xr, mag_tensor_t *xi, mag_i64_t dim) {
  return mag_dsp_cfft(err, out_re, out_im, xr, xi, dim, true);
}

mag_status_t mag_rfft(mag_error_t *err, mag_tensor_t **out_re, mag_tensor_t **out_im, mag_tensor_t *x, mag_i64_t dim) { /* TODO: dedicated kernel */
  *out_re = *out_im = NULL;
  mag_status_t stat = mag_dsp_check_axis(err, "rfft", x, &dim);
  if (mag_iserr(stat)) return stat;
  mag_i64_t N = x->meta.coords.shape[dim];
  if (mag_unlikely(N <= 0))
    return mag_set_error(err, MAG_ERR_DIM, "rfft: transform length must be > 0, but got %" PRIi64 ".", N);
  mag_i64_t K = N/2 + 1;
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *C, *S;
  mag_dsp_dft_basis(&s, &C, &S, x->ctx, x->meta.dtype, mag_tensor_device_id(x), K, N, N);
  mag_tensor_t *M = mag__cat(&s, (mag_tensor_t *[]){C, mag__neg(&s, S)}, 2, 0); /* (2K, N) */
  mag_dsp_yield_halves(&s, out_re, out_im, mag__matmul(&s, mag__movedim(&s, x, dim, -1), mag__T(&s, M)), K, dim);
  return mag_imm_end(&s);
}

mag_status_t mag_irfft(mag_error_t *err, mag_tensor_t **out_result, mag_tensor_t *xr, mag_tensor_t *xi, mag_i64_t n, mag_i64_t dim) { /* TODO: dedicated kernel */
  *out_result = NULL;
  mag_status_t stat = mag_dsp_check_axis(err, "irfft", xr, &dim);
  if (mag_iserr(stat)) return stat;
  if (mag_unlikely(!xi))
    return mag_set_error(err, MAG_ERR_PARAM, "irfft: imaginary part must not be NULL.");
  if (mag_iserr(stat = mag_dsp_check_imag(err, "irfft", xr, xi))) return stat;
  if (mag_unlikely(n <= 0))
    return mag_set_error(err, MAG_ERR_PARAM, "irfft: output length must be > 0, but got %" PRIi64 ".", n);
  mag_i64_t N = n;
  mag_i64_t K = N/2 + 1;
  if (mag_unlikely(xr->meta.coords.shape[dim] != K))
    return mag_set_error(err, MAG_ERR_DIM, "irfft: expected %" PRIi64 " frequency bins along dim for n=%" PRIi64 ", but got %" PRIi64 ".", K, N, xr->meta.coords.shape[dim]);
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_tensor_t *C, *S;
  mag_dsp_dft_basis(&s, &C, &S, xr->ctx, xr->meta.dtype, mag_tensor_device_id(xr), K, N, N);
  mag_tensor_t *w = mag__full(&s, xr->ctx, xr->meta.dtype, 1, &K, mag_scalar_from_float64(2.0), mag_tensor_device_id(xr));
  mag__fill_(&s, mag__narrow(&s, w, 0, 0, 1), mag_scalar_from_float64(1.0));
  if (!(N & 1)) mag__fill_(&s, mag__narrow(&s, w, 0, K-1, 1), mag_scalar_from_float64(1.0));
  mag_tensor_t *wc = mag__unsqueeze(&s, w, 1);
  C = mag__divs(&s, mag__mul(&s, C, wc), (mag_f64_t)N);
  S = mag__divs(&s, mag__mul(&s, mag__neg(&s, S), wc), (mag_f64_t)N);
  mag_tensor_t *M = mag__cat(&s, (mag_tensor_t *[]){C, S}, 2, 0);
  mag_tensor_t *xrm = mag__movedim(&s, xr, dim, -1);
  mag_tensor_t *xim = mag__movedim(&s, xi, dim, -1);
  mag_tensor_t *x = mag__cat(&s, (mag_tensor_t *[]){xrm, xim}, 2, -1);
  return mag_imm_finalize(&s, out_result, mag__movedim(&s, mag__matmul(&s, x, M), -1, dim));
}

static mag_tensor_t *mag_dsp_sinc_resample_kernel(
  mag_imm_t *s,
  mag_i64_t *out_width,
  mag_context_t *ctx,
  mag_dtype_t type,
  mag_device_id_t device,
  mag_i64_t orig,
  mag_i64_t new,
  mag_i64_t lpw,
  mag_f64_t rolloff,
  mag_resample_window_t window,
  mag_f64_t beta
) {
  mag_f64_t base = (mag_f64_t)(orig < new ? orig : new)*rolloff;
  mag_i64_t width = (mag_i64_t)ceil((mag_f64_t)lpw*(mag_f64_t)orig/base);
  *out_width = width;
  mag_tensor_t *idx = mag__unsqueeze(s, mag__divs(s, mag__arange(s, ctx, type, -width, width + orig, 1, device), (mag_f64_t)orig), 0);
  mag_tensor_t *phase = mag__unsqueeze(s, mag__divs(s, mag__arange(s, ctx, type, 0, new, 1, device), -(mag_f64_t)new), 1);
  mag_tensor_t *lo = mag__scalar_of(s, ctx, type, mag_scalar_from_float64(-(mag_f64_t)lpw), device);
  mag_tensor_t *hi = mag__scalar_of(s, ctx, type, mag_scalar_from_float64((mag_f64_t)lpw), device);
  mag_tensor_t *t = mag__clamp(s, mag__muls(s, mag__add(s, phase, idx), base), lo, hi);
  mag_tensor_t *win;
  if (window == MAG_RESAMPLE_WINDOW_KAISER) {
    mag_tensor_t *r = mag__divs(s, t, (mag_f64_t)lpw);
    mag_tensor_t *arg = mag__muls(s, mag__sqrt(s, mag__clamp_mins(s, mag__rsubs(s, 1.0, mag__sqr(s, r)), 0.0)), beta);
    win = mag__divs(s, mag__i0(s, arg), mag_bessel_i0(beta, 64));
  } else {
    win = mag__sqr(s, mag__cos(s, mag__muls(s, t, MAG_PI/(mag_f64_t)lpw/2.0)));
  }
  mag_tensor_t *tp = mag__muls(s, t, MAG_PI);
  mag_tensor_t *ones = mag__ones_like(s, tp);
  mag_tensor_t *isz = mag__eqs(s, tp, 0.0);
  mag_tensor_t *sinc = mag__div(s, mag__sin(s, tp), mag__where(s, isz, ones, tp));
  sinc = mag__where(s, isz, ones, sinc);
  return mag__contiguous(s, mag__muls(s, mag__mul(s, sinc, win), base/(mag_f64_t)orig));
}

mag_status_t mag_resample(
  mag_error_t *err,
  mag_tensor_t **out_result,
  mag_tensor_t *x,
  mag_i64_t orig_freq,
  mag_i64_t new_freq,
  mag_i64_t lowpass_filter_width,
  mag_f64_t rolloff,
  mag_resample_window_t window,
  mag_f64_t beta
) { /* TODO: dedicated kernel */
  *out_result = NULL;
  mag_status_t stat = mag_dsp_require_float(err, "resample", x);
  if (mag_iserr(stat)) return stat;
  mag_i64_t rank = x->meta.coords.rank;
  if (mag_unlikely(rank < 1))
    return mag_set_error(err, MAG_ERR_RANK, "resample: input must have rank >= 1, but got a scalar.");
  if (mag_unlikely(orig_freq <= 0 || new_freq <= 0))
    return mag_set_error(err, MAG_ERR_PARAM, "resample: sample rates must be positive, but got %" PRIi64 " -> %" PRIi64 ".", orig_freq, new_freq);
  if (mag_unlikely(lowpass_filter_width <= 0))
    return mag_set_error(err, MAG_ERR_PARAM, "resample: lowpass_filter_width must be > 0, but got %" PRIi64 ".", lowpass_filter_width);
  if (mag_unlikely(!(rolloff > 0.0)))
    return mag_set_error(err, MAG_ERR_PARAM, "resample: rolloff must be > 0, but got %f.", rolloff);
  if (mag_unlikely(window != MAG_RESAMPLE_WINDOW_HANN && window != MAG_RESAMPLE_WINDOW_KAISER))
    return mag_set_error(err, MAG_ERR_PARAM, "resample: unknown window %d.", (mag_i32_t)window);
  if (orig_freq == new_freq) {
    mag_tensor_incref(x);
    *out_result = x;
    return MAG_OK;
  }
  mag_i64_t g = mag_gcd(orig_freq, new_freq);
  mag_i64_t orig = orig_freq/g;
  mag_i64_t new = new_freq/g;
  mag_i64_t length = x->meta.coords.shape[rank-1];
  mag_i64_t blocks = length/orig + 1;
  mag_i64_t target = (new*length + orig - 1)/orig;
  mag_imm_t s;
  mag_imm_start(&s, err);
  mag_i64_t width = 0;
  mag_tensor_t *kernel = mag_dsp_sinc_resample_kernel(&s, &width, x->ctx, x->meta.dtype, mag_tensor_device_id(x), orig, new, lowpass_filter_width, rolloff, window, beta);
  mag_tensor_t *xb = mag__reshape(&s, x, (mag_i64_t[2]){-1, length}, 2);
  mag_i64_t pad[2] = {width, width + orig};
  mag_tensor_t *xp = mag__contiguous(&s, mag__pad(&s, xb, pad, 2, MAG_PAD_MODE_CONSTANT, mag_scalar_from_float64(0.0)));
  if (!mag_imm_ok(&s)) return mag_imm_end(&s);
  mag_i64_t B = xb->meta.coords.shape[0];
  mag_i64_t K = kernel->meta.coords.shape[1];
  mag_i64_t fshape[3] = {B, blocks, K};
  mag_i64_t fstrides[3] = {xp->meta.coords.shape[1], orig, 1};
  mag_tensor_t *frames = mag__strided_view(&s, xp, 3, fshape, fstrides, xp->meta.storage_offset);
  mag_tensor_t *y = mag__reshape(&s, mag__matmul(&s, frames, mag__T(&s, kernel)), (mag_i64_t[2]){B, blocks*new}, 2);
  y = mag__contiguous(&s, mag__narrow(&s, y, 1, 0, target));
  mag_i64_t oshape[MAG_MAX_DIMS];
  for (mag_i64_t i=0; i < rank-1; ++i) oshape[i] = x->meta.coords.shape[i];
  oshape[rank-1] = target;
  return mag_imm_finalize(&s, out_result, mag__reshape(&s, y, oshape, rank));
}
