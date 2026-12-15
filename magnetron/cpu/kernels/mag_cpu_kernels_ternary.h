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

#define mag_gen_tern_kernel(fname, opname, RT, AT, BT, ...) \
  static mag_status_t MAG_HOTPROC fname(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *ins[3] = {payload->cmd->in[0], payload->cmd->in[1], payload->cmd->in[2]}; \
    mag_i64_t ra, rb; \
    if (!mag_cpu_thread_range(payload, r->meta.numel, &ra, &rb)) return MAG_OK; \
    mag_dense_iter_t di; \
    mag_status_t stat = mag_dense_iter_init(err, &di, opname, r, ins, 3, MAG_DENSE_ITER_AUTO, ra, rb); \
    if (mag_unlikely(stat != MAG_OK)) return stat; \
    while (mag_dense_iter_next(&di)) { \
      RT *pr = (RT *)di.ptr[0]; \
      const AT *pa = (const AT *)di.ptr[1]; \
      const BT *pb = (const BT *)di.ptr[2]; \
      const BT *pc = (const BT *)di.ptr[3]; \
      mag_i64_t n = di.n; \
      __VA_ARGS__ \
    } \
    return MAG_OK; \
  }

#define mag_gen_stub_where(TF) \
  mag_gen_tern_kernel(mag_where_##TF, "where", mag_dt(uint, TF), mag_u8_t, mag_dt(uint, TF), \
    for (mag_i64_t t=0; t < n; ++t) pr[t] = pa[t] ? pb[t] : pc[t]; \
  )

MAG_DTYPES_NUMERIC(mag_gen_stub_where)

#undef mag_gen_stub_where

#define mag_gen_stub_clamp_cvt(TF) \
  mag_gen_tern_kernel(mag_clamp_##TF, "clamp", mag_T(TF), mag_T(TF), mag_T(TF), \
    mag_i64_t t = 0; \
    for (; t+MAG_VF32_LANES <= n; t += MAG_VF32_LANES) \
      mag_vf32_storeu_##TF(pr+t, mag_vf32_clamp(mag_vf32_loadu_##TF(pa+t), mag_vf32_loadu_##TF(pb+t), mag_vf32_loadu_##TF(pc+t))); \
    for (; t < n; ++t) \
      pr[t] = mag_f32_to_##TF(mag_clampf(mag_##TF##_to_f32(pa[t]), mag_##TF##_to_f32(pb[t]), mag_##TF##_to_f32(pc[t]))); \
  )

MAG_DTYPES_FLOAT(mag_gen_stub_clamp_cvt)

#undef mag_gen_stub_clamp_cvt

#define mag_gen_stub_clamp_ord(TF) \
  mag_gen_tern_kernel(mag_clamp_##TF, "clamp", mag_T(TF), mag_T(TF), mag_T(TF), \
    for (mag_i64_t t=0; t < n; ++t) { \
      mag_T(TF) v = pa[t], lo = pb[t], hi = pc[t]; \
      v = v < lo ? lo : v; \
      pr[t] = v > hi ? hi : v; \
    } \
  )

MAG_DTYPES_INT(mag_gen_stub_clamp_ord)

#undef mag_gen_stub_clamp_ord

#define mag_gen_stub_lerp(TF) \
  mag_gen_tern_kernel(mag_lerp_##TF, "lerp", mag_T(TF), mag_T(TF), mag_T(TF), \
    mag_i64_t t = 0; \
    for (; t+MAG_VF32_LANES <= n; t += MAG_VF32_LANES) \
      mag_vf32_storeu_##TF(pr+t, mag_vf32_lerp(mag_vf32_loadu_##TF(pa+t), mag_vf32_loadu_##TF(pb+t), mag_vf32_loadu_##TF(pc+t))); \
    for (; t < n; ++t) \
      pr[t] = mag_f32_to_##TF(mag_lerpf(mag_##TF##_to_f32(pa[t]), mag_##TF##_to_f32(pb[t]), mag_##TF##_to_f32(pc[t]))); \
  )

MAG_DTYPES_FLOAT(mag_gen_stub_lerp)

#undef mag_gen_stub_lerp
#undef mag_gen_tern_kernel
