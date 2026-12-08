/*
** +---------------------------------------------------------------------+
** | (c) 2026 Mario Sieg <mario.sieg.64@gmail.com>                       |
** | Licensed under the Apache License, Version 2.0                      |
** |                                                                     |
** | Website : https://mariosieg.com                                     |
** | GitHub : https://github.com/MarioSieg                              |
** | License : https://www.apache.org/licenses/LICENSE-2.0               |
** +---------------------------------------------------------------------+
*/

typedef void (mag_vcast_fn_t)(mag_i64_t numel, void *restrict dst, const void *restrict src);

/* Cast kernels are named mag_vcast_<src>_to_<dst> by dtype name. */

#define mag_gen_sat_cast_f32_integral(TF, LOF, HIF) \
  static MAG_AINLINE mag_T(TF) mag_cast_f32_to_##TF(mag_f32_t x) { \
    if (mag_unlikely(x != x)) return 0; \
    if (mag_unlikely(x <= LOF)) return mag_dt(min, TF); \
    if (mag_unlikely(x >= HIF)) return mag_dt(max, TF); \
    return (mag_T(TF))x; \
  }

mag_gen_sat_cast_f32_integral(uint8, 0x0p+0f, 0x1.fep+7f)
mag_gen_sat_cast_f32_integral(int8, -0x1p+7f, 0x1.fcp+6f)
mag_gen_sat_cast_f32_integral(uint16, 0x0p+0f, 0x1.fffep+15f)
mag_gen_sat_cast_f32_integral(int16, -0x1p+15f, 0x1.fffcp+14f)
mag_gen_sat_cast_f32_integral(uint32, 0x0p+0f, 0x1p+32f)
mag_gen_sat_cast_f32_integral(int32, -0x1p+31f, 0x1p+31f)
mag_gen_sat_cast_f32_integral(uint64, 0x0p+0f, 0x1p+64f)
mag_gen_sat_cast_f32_integral(int64, -0x1p+63f, 0x1p+63f)

#undef mag_gen_sat_cast_f32_integral

/* scalar element casts F(TDst, x) */
#define mag_cast_fn_builtin(TDst, x) ((mag_T(TDst))x)
#define mag_cast_fn_float32_to_int(TDst, x) (mag_cast_f32_to_##TDst(x))
#define mag_cast_fn_to_lp(TDst, x) (mag_dt(from_f32, TDst)(x))

#define mag_gen_vcast(TSrc, TDst, F) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_##TDst(mag_i64_t numel, void *restrict dst, const void *restrict src) { \
    mag_T(TDst) *restrict o = (mag_T(TDst) *)dst; \
    const mag_T(TSrc) *restrict x = (const mag_T(TSrc) *)src; \
    for (mag_i64_t i=0; i < numel; ++i) \
      o[i] = F(TDst, x[i]); \
  }

#define mag_gen_vcast_float_to_bool_(TSrc) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_bool(mag_i64_t numel, void *restrict dst, const void *restrict src) { \
    mag_u8_t *restrict o = (mag_u8_t *)dst; \
    const mag_T(TSrc) *restrict x = (const mag_T(TSrc) *)src; \
    for (mag_i64_t i=0; i < numel; ++i) \
      o[i] = (mag_u8_t)(mag_dt(to_f32, TSrc)(x[i]) != 0.0f); \
  }
#define mag_gen_vcast_int_to_bool_(TSrc) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_bool(mag_i64_t numel, void *restrict dst, const void *restrict src) { \
    mag_u8_t *restrict o = (mag_u8_t *)dst; \
    const mag_T(TSrc) *restrict x = (const mag_T(TSrc) *)src; \
    for (mag_i64_t i=0; i < numel; ++i) \
      o[i] = (mag_u8_t)(x[i]!=(mag_T(TSrc))0); \
  }
MAG_DTYPES_FLOAT(mag_gen_vcast_float_to_bool_)
MAG_DTYPES_INT(mag_gen_vcast_int_to_bool_)
#undef mag_gen_vcast_float_to_bool_
#undef mag_gen_vcast_int_to_bool_

#define mag_gen_vcast_same_(TF) mag_gen_vcast(TF, TF, mag_cast_fn_builtin)
#define mag_gen_vcast_f32_to_int_(TDst) mag_gen_vcast(float32, TDst, mag_cast_fn_float32_to_int)
MAG_DTYPES_FLOAT(mag_gen_vcast_same_)
MAG_DTYPES_INT(mag_gen_vcast_f32_to_int_)
#undef mag_gen_vcast_same_
#undef mag_gen_vcast_f32_to_int_

/* Integer source: every destination. Written out because a list cannot be nested in itself. */
#define mag_gen_vcast_from_int_(TSrc) \
  mag_gen_vcast(TSrc, float32, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, float16, mag_cast_fn_to_lp) \
  mag_gen_vcast(TSrc, bfloat16, mag_cast_fn_to_lp) \
  mag_gen_vcast(TSrc, float8_e4m3fn, mag_cast_fn_to_lp) \
  mag_gen_vcast(TSrc, uint8, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, int8, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, uint16, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, int16, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, uint32, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, int32, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, uint64, mag_cast_fn_builtin) \
  mag_gen_vcast(TSrc, int64, mag_cast_fn_builtin)
MAG_DTYPES_INT(mag_gen_vcast_from_int_)
#undef mag_gen_vcast_from_int_

#undef mag_gen_vcast

/* float to float through f32 lanes */
#define mag_gen_vcast_simd(TSrc, TDst) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_##TDst(mag_i64_t numel, void *restrict dst, const void *restrict src) { \
    mag_T(TDst) *restrict o = (mag_T(TDst) *)dst; \
    const mag_T(TSrc) *restrict x = (const mag_T(TSrc) *)src; \
    mag_i64_t i=0; \
    for (; i+MAG_VF32_LANES <= numel; i += MAG_VF32_LANES) \
      mag_dt(vst, TDst)(o+i, mag_dt(vld, TSrc)(x+i)); \
    for (; i < numel; ++i) \
      o[i] = mag_dt(from_f32, TDst)(mag_dt(to_f32, TSrc)(x[i])); \
  }

mag_gen_vcast_simd(float32, float16)
mag_gen_vcast_simd(float32, bfloat16)
mag_gen_vcast_simd(float32, float8_e4m3fn)
mag_gen_vcast_simd(float16, float32)
mag_gen_vcast_simd(float16, bfloat16)
mag_gen_vcast_simd(float16, float8_e4m3fn)
mag_gen_vcast_simd(bfloat16, float32)
mag_gen_vcast_simd(bfloat16, float16)
mag_gen_vcast_simd(bfloat16, float8_e4m3fn)
mag_gen_vcast_simd(float8_e4m3fn, float32)
mag_gen_vcast_simd(float8_e4m3fn, float16)
mag_gen_vcast_simd(float8_e4m3fn, bfloat16)

#undef mag_gen_vcast_simd

/* low precision float to int: widen a block to f32, then the saturating f32 cast */
#define mag_gen_vcast_via_f32(TSrc, TDst) \
  static void MAG_HOTPROC mag_vcast_##TSrc##_to_##TDst(mag_i64_t numel, void *restrict dst, const void *restrict src) { \
    mag_T(TDst) *restrict o = (mag_T(TDst) *)dst; \
    const mag_T(TSrc) *restrict x = (const mag_T(TSrc) *)src; \
    mag_alignas(64) mag_f32_t buf[512]; \
    for (mag_i64_t i=0; i < numel; i += 512) { \
      mag_i64_t n = mag_vmin(numel-i, 512), j=0; \
      for (; j+MAG_VF32_LANES <= n; j += MAG_VF32_LANES) \
        mag_vf32_storeu(buf+j, mag_dt(vld, TSrc)(x+i+j)); \
      for (; j < n; ++j) \
        buf[j] = mag_dt(to_f32, TSrc)(x[i+j]); \
      mag_vcast_float32_to_##TDst(n, o+i, buf); \
    } \
  }

#define mag_gen_vcast_via_f32_all(TSrc) \
  mag_gen_vcast_via_f32(TSrc, uint8) \
  mag_gen_vcast_via_f32(TSrc, int8) \
  mag_gen_vcast_via_f32(TSrc, uint16) \
  mag_gen_vcast_via_f32(TSrc, int16) \
  mag_gen_vcast_via_f32(TSrc, uint32) \
  mag_gen_vcast_via_f32(TSrc, int32) \
  mag_gen_vcast_via_f32(TSrc, uint64) \
  mag_gen_vcast_via_f32(TSrc, int64)

MAG_DTYPES_FLOAT_LP(mag_gen_vcast_via_f32_all)

#undef mag_gen_vcast_via_f32_all
#undef mag_gen_vcast_via_f32
#undef mag_cast_fn_builtin
#undef mag_cast_fn_float32_to_int
#undef mag_cast_fn_to_lp

/* Cast table: [src][dst] -> mag_vcast_<src>_to_<dst>. The destination row is written out because a list cannot be nested in itself. */
#define mag_cast_row_(TSrc) \
  [MAG_DTYPE_FLOAT32] = mag_vcast_##TSrc##_to_float32, \
  [MAG_DTYPE_FLOAT16] = mag_vcast_##TSrc##_to_float16, \
  [MAG_DTYPE_BFLOAT16] = mag_vcast_##TSrc##_to_bfloat16, \
  [MAG_DTYPE_FLOAT8_E4M3FN] = mag_vcast_##TSrc##_to_float8_e4m3fn, \
  [MAG_DTYPE_BOOLEAN] = mag_vcast_##TSrc##_to_bool, \
  [MAG_DTYPE_UINT8] = mag_vcast_##TSrc##_to_uint8, \
  [MAG_DTYPE_INT8] = mag_vcast_##TSrc##_to_int8, \
  [MAG_DTYPE_UINT16] = mag_vcast_##TSrc##_to_uint16, \
  [MAG_DTYPE_INT16] = mag_vcast_##TSrc##_to_int16, \
  [MAG_DTYPE_UINT32] = mag_vcast_##TSrc##_to_uint32, \
  [MAG_DTYPE_INT32] = mag_vcast_##TSrc##_to_int32, \
  [MAG_DTYPE_UINT64] = mag_vcast_##TSrc##_to_uint64, \
  [MAG_DTYPE_INT64] = mag_vcast_##TSrc##_to_int64,
#define mag_cast_row_dt_(TF) [mag_dt(enum, TF)] = { mag_cast_row_(TF) },

static mag_vcast_fn_t *const mag_cast_table_2D[MAG_DTYPE__NUM][MAG_DTYPE__NUM] = {
  MAG_DTYPES_FLOAT(mag_cast_row_dt_)
  [MAG_DTYPE_BOOLEAN] = { mag_cast_row_(uint8) }, /* bool is stored as uint8 */
  MAG_DTYPES_INT(mag_cast_row_dt_)
};

#undef mag_cast_row_dt_
#undef mag_cast_row_

static MAG_HOTPROC mag_status_t mag_cast_generic(mag_error_t *err, const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  mag_dtype_t src = x->meta.dtype;
  mag_dtype_t dst = r->meta.dtype;
  const mag_type_traits_t *msrc = mag_type_trait(src);
  const mag_type_traits_t *mdst = mag_type_trait(dst);
  mag_vcast_fn_t *kernel = mag_cast_table_2D[src][dst];
  if (mag_unlikely(!(kernel != NULL))) {
    return mag_set_error(err, MAG_ERR_KERNEL, "cast: no kernel found for type cast from '%s' to '%s'.", msrc->name, mdst->name);
  }
  mag_u8_t *br = (mag_u8_t *)mag_tensor_data_ptr_mut(r);
  const mag_u8_t *bx = (const mag_u8_t *)mag_tensor_data_ptr(x);
  mag_i64_t nbs = (mag_i64_t)msrc->size;
  mag_i64_t nbd = (mag_i64_t)mdst->size;
  mag_i64_t total = r->meta.numel;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t ti = payload->thread_idx;
  mag_i64_t chunk = (total + tc - 1)/tc;
  mag_i64_t ra = ti*chunk;
  mag_i64_t rb = mag_vmin(ra + chunk, total);
  if (mag_unlikely(rb <= ra)) return MAG_OK;
  if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[2]){r, x}, 2)) { /* TODO: can be relaxed to non-shape equality */
    void *pr = br + ra*nbd;
    const void *px = bx + ra*nbs;
    mag_bnd_chk(px, x->storage->base, x->storage->size);
    mag_bnd_chk(pr, r->storage->base, r->storage->size);
    (*kernel)(rb-ra, pr, px);
    return MAG_OK;
  }
  /* We work in byte granularity and compute pointer offsets manually to avoid a generic for this stub function */
  mag_coords_iter_t cr, cx;
  mag_coords_iter_init(&cr, &r->meta.coords);
  mag_coords_iter_init(&cx, &x->meta.coords);
  for (mag_i64_t i=ra; i < rb; ++i) { /* TODO: Optimize - Slow with the single indirect call for each element */
    mag_i64_t ri, xi;
    mag_coords_iter_offset2(&cr, &cx, i, &ri, &xi);
    void *pr = br + ri*nbd;
    const void *px = bx + xi*nbs;
    mag_bnd_chk(px, x->storage->base, x->storage->size);
    mag_bnd_chk(pr, r->storage->base, r->storage->size);
    (*kernel)(1, pr, px);
  }
  return MAG_OK;
}
