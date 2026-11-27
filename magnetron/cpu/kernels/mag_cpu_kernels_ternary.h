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

#define mag_gen_stub_where(T, TF, U) \
  static mag_status_t MAG_HOTPROC mag_where_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *cond = payload->cmd->in[0]; \
    const mag_tensor_t *x = payload->cmd->in[1]; \
    const mag_tensor_t *y = payload->cmd->in[2]; \
    mag_assert2(cond->meta.dtype == MAG_DTYPE_BOOLEAN); \
    U *br = (U *)mag_tensor_data_ptr_mut(r); \
    const uint8_t *bc = (const uint8_t *)mag_tensor_data_ptr(cond); \
    const U *bx = (const U *)mag_tensor_data_ptr(x); \
    const U *by = (const U *)mag_tensor_data_ptr(y); \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t total = r->meta.numel; \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, cond, x, y}, 4)) { \
      for (int64_t i=ra; i < rb; ++i) br[i] = bc[i] ? bx[i] : by[i]; \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, cond, x, y)) { \
      bool cc = plan.flags & MAG_VAX_CX, cx = plan.flags & MAG_VAX_CY, cy = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, cb, xb, yb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &cb, &xb, &yb); \
        const uint8_t *pc = bc + cb + (cc ? 0 : j); \
        const U *px = bx + xb + (cx ? 0 : j); \
        const U *py = by + yb + (cy ? 0 : j); \
        U *pr = br + rbo + j; \
        if (cc) { \
          const U *src = *pc ? px : py; \
          bool csrc = *pc ? cx : cy; \
          if (csrc) { U v = *src; for (int64_t t=0; t < run; ++t) pr[t] = v; } \
          else memcpy(pr, src, (size_t)run*sizeof(U)); \
        } else if (!cx && !cy) { \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? px[t] : py[t]; \
        } else if (cx && cy) { \
          U vx = *px, vy = *py; \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? vx : vy; \
        } else if (cx) { \
          U vx = *px; \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? vx : py[t]; \
        } else { \
          U vy = *py; \
          for (int64_t t=0; t < run; ++t) pr[t] = pc[t] ? px[t] : vy; \
        } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cc, cx, cy; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cc, &cond->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cy, &y->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, ci, xi, yi; \
      mag_coords_iter_offset4(&cr, &cc, &cx, &cy, i, &ri, &ci, &xi, &yi); \
      mag_bnd_chk(bc+ci, cond->storage->base, cond->storage->size); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      mag_bnd_chk(by+yi, y->storage->base, y->storage->size); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = bc[ci] ? bx[xi] : by[yi]; \
    } \
    return MAG_OK; \
  }

mag_gen_stub_where(float, float32, uint32_t)
mag_gen_stub_where(mag_float16_t, float16, uint16_t)
mag_gen_stub_where(mag_bfloat16_t, bfloat16, uint16_t)
mag_gen_stub_where(mag_float8_e4m3fn_t, float8_e4m3fn, uint8_t)
mag_gen_stub_where(uint8_t, uint8, uint8_t)
mag_gen_stub_where(int8_t, int8, uint8_t)
mag_gen_stub_where(uint16_t, uint16, uint16_t)
mag_gen_stub_where(int16_t, int16, uint16_t)
mag_gen_stub_where(uint32_t, uint32, uint32_t)
mag_gen_stub_where(int32_t, int32, uint32_t)
mag_gen_stub_where(uint64_t, uint64, uint64_t)
mag_gen_stub_where(int64_t, int64, uint64_t)

#undef mag_gen_stub_where

static MAG_AINLINE float mag_fn_clamp_f32(float v, float lo, float hi) {
  float o = (v < lo ? lo : v) > hi ? hi : (v < lo ? lo : v);
  if (lo != lo || hi != hi) o = lo != lo ? lo : hi;
  return o;
}

static MAG_AINLINE mag_vf32_t mag_vec_clamp_f32(mag_vf32_t v, mag_vf32_t lo, mag_vf32_t hi) {
  mag_vf32_t a = mag_vf32_blend(mag_vf32_cmplt(v, lo), lo, v);
  mag_vf32_t o = mag_vf32_blend(mag_vf32_cmpgt(a, hi), hi, a);
  o = mag_vf32_blend(mag_vf32_cmpne(hi, hi), hi, o);
  return mag_vf32_blend(mag_vf32_cmpne(lo, lo), lo, o);
}

#define mag_gen_stub_clamp_cvt(T, TF, CVT, FROMF32, LOAD, STORE) \
  static mag_status_t MAG_HOTPROC mag_clamp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mn = payload->cmd->in[1]; \
    const mag_tensor_t *mx = payload->cmd->in[2]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *bmn = (const T *)mag_tensor_data_ptr(mn); \
    const T *bmx = (const T *)mag_tensor_data_ptr(mx); \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t total = r->meta.numel; \
    int64_t chunk = (total + tc - 1) / tc; \
    int64_t ra = ti * chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, x, mn, mx}, 4)) { \
      int64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) STORE(br+i, mag_vec_clamp_f32(LOAD(bx+i), LOAD(bmn+i), LOAD(bmx+i))); \
      for (; i < rb; ++i) br[i] = FROMF32(mag_fn_clamp_f32(CVT(bx[i]), CVT(bmn[i]), CVT(bmx[i]))); \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, x, mn, mx)) { \
      bool cx = plan.flags & MAG_VAX_CX, cl = plan.flags & MAG_VAX_CY, ch = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, xb, lb, hb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &xb, &lb, &hb); \
        const T *px = bx + xb + (cx ? 0 : j); \
        const T *pl = bmn + lb + (cl ? 0 : j); \
        const T *ph = bmx + hb + (ch ? 0 : j); \
        T *pr = br + rbo + j; \
        float fx = CVT(*px), fl = CVT(*pl), fh = CVT(*ph); \
        mag_vf32_t vx = mag_vf32_splat(fx), vl = mag_vf32_splat(fl), vh = mag_vf32_splat(fh); \
        int64_t t = 0; \
        if (cx && cl && ch) { \
          T v = FROMF32(mag_fn_clamp_f32(fx, fl, fh)); \
          for (; t < run; ++t) pr[t] = v; \
        } else { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_clamp_f32(cx ? vx : LOAD(px+t), cl ? vl : LOAD(pl+t), ch ? vh : LOAD(ph+t))); \
          for (; t < run; ++t) \
            pr[t] = FROMF32(mag_fn_clamp_f32(cx ? fx : CVT(px[t]), cl ? fl : CVT(pl[t]), ch ? fh : CVT(ph[t]))); \
        } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cx, cmn, cmx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cmn, &mn->meta.coords); \
    mag_coords_iter_init(&cmx, &mx->meta.coords); \
    for (int64_t i = ra; i < rb; ++i) { \
      int64_t ri, xi, mni, mxi; \
      mag_coords_iter_offset4(&cr, &cx, &cmn, &cmx, i, &ri, &xi, &mni, &mxi); \
      br[ri] = FROMF32(mag_fn_clamp_f32(CVT(bx[xi]), CVT(bmn[mni]), CVT(bmx[mxi]))); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_clamp_cvt(float, float32, mag_cvt_nop, mag_cvt_nop, mag_vf32_loadu, mag_vf32_storeu)
mag_gen_stub_clamp_cvt(mag_float16_t, float16, mag_float16_to_float32, mag_float32_to_float16, mag_vf32_loadu_f16, mag_vf32_storeu_f16)
mag_gen_stub_clamp_cvt(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_float32_to_bfloat16, mag_vf32_loadu_bf16, mag_vf32_storeu_bf16)
mag_gen_stub_clamp_cvt(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_float8_e4m3fn)

#undef mag_gen_stub_clamp_cvt

#define mag_gen_stub_clamp_ord(T, TF) \
  static mag_status_t MAG_HOTPROC mag_clamp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mn = payload->cmd->in[1]; \
    const mag_tensor_t *mx = payload->cmd->in[2]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bx = (const T *)mag_tensor_data_ptr(x); \
    const T *bmn = (const T *)mag_tensor_data_ptr(mn); \
    const T *bmx = (const T *)mag_tensor_data_ptr(mx); \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t total = r->meta.numel; \
    int64_t chunk = (total + tc - 1) / tc; \
    int64_t ra = ti * chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, x, mn, mx}, 4)) { \
      for (int64_t i=ra; i < rb; ++i) { T v = bx[i], lo = bmn[i], hi = bmx[i]; v = v < lo ? lo : v; br[i] = v > hi ? hi : v; } \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, x, mn, mx)) { \
      bool cx = plan.flags & MAG_VAX_CX, cl = plan.flags & MAG_VAX_CY, ch = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, xb, lb, hb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &xb, &lb, &hb); \
        const T *px = bx + xb + (cx ? 0 : j); \
        const T *pl = bmn + lb + (cl ? 0 : j); \
        const T *ph = bmx + hb + (ch ? 0 : j); \
        T *pr = br + rbo + j; \
        if (!cx && cl && ch) { \
          T lo = *pl, hi = *ph; \
          for (int64_t t=0; t < run; ++t) { T v = px[t]; v = v < lo ? lo : v; pr[t] = v > hi ? hi : v; } \
        } else { \
          for (int64_t t=0; t < run; ++t) { T v = px[cx ? 0 : t], lo = pl[cl ? 0 : t], hi = ph[ch ? 0 : t]; v = v < lo ? lo : v; pr[t] = v > hi ? hi : v; } \
        } \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cx, cmn, cmx; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cx, &x->meta.coords); \
    mag_coords_iter_init(&cmn, &mn->meta.coords); \
    mag_coords_iter_init(&cmx, &mx->meta.coords); \
    for (int64_t i = ra; i < rb; ++i) { \
      int64_t ri, xi, mni, mxi; \
      mag_coords_iter_offset4(&cr, &cx, &cmn, &cmx, i, &ri, &xi, &mni, &mxi); \
      T v = bx[xi]; \
      T lo = bmn[mni]; \
      T hi = bmx[mxi]; \
      br[ri] = (v < lo ? lo : v) > hi ? hi : (v < lo ? lo : v); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_clamp_ord(uint8_t, uint8)
mag_gen_stub_clamp_ord(int8_t, int8)
mag_gen_stub_clamp_ord(uint16_t, uint16)
mag_gen_stub_clamp_ord(int16_t, int16)
mag_gen_stub_clamp_ord(uint32_t, uint32)
mag_gen_stub_clamp_ord(int32_t, int32)
mag_gen_stub_clamp_ord(uint64_t, uint64)
mag_gen_stub_clamp_ord(int64_t, int64)

#undef mag_gen_stub_clamp_ord

static MAG_AINLINE float mag_fn_lerp_f32(float s, float e, float w) {
  float d = e - s;
  return fabsf(w) < .5f ? s + w*d : e - d*(1.f - w);
}

static MAG_AINLINE mag_vf32_t mag_vec_lerp_f32(mag_vf32_t s, mag_vf32_t e, mag_vf32_t w) {
  mag_vf32_t d = mag_vf32_sub(e, s);
  mag_vf32_t lo = mag_vf32_fmadd(w, d, s);
  mag_vf32_t hi = mag_vf32_fnmadd(d, mag_vf32_sub(mag_vf32_splat(1.f), w), e);
  return mag_vf32_blend(mag_vf32_cmplt(mag_vf32_abs(w), mag_vf32_splat(.5f)), lo, hi);
}

static MAG_AINLINE mag_vf32_t mag_vec_lerp_uniform_f32(mag_vf32_t s, mag_vf32_t e, mag_vf32_t w, mag_vf32_t omw, bool small) {
  mag_vf32_t d = mag_vf32_sub(e, s);
  return small ? mag_vf32_fmadd(w, d, s) : mag_vf32_fnmadd(d, omw, e);
}

#define mag_gen_stub_lerp(T, TF, CVT, FROMF32, LOAD, STORE) \
  static mag_status_t MAG_HOTPROC mag_lerp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *s = payload->cmd->in[0]; \
    const mag_tensor_t *e = payload->cmd->in[1]; \
    const mag_tensor_t *w = payload->cmd->in[2]; \
    T *br = (T *)mag_tensor_data_ptr_mut(r); \
    const T *bs = (const T *)mag_tensor_data_ptr(s); \
    const T *be = (const T *)mag_tensor_data_ptr(e); \
    const T *bw = (const T *)mag_tensor_data_ptr(w); \
    int64_t total = r->meta.numel; \
    int64_t tc = payload->thread_num; \
    int64_t ti = payload->thread_idx; \
    int64_t chunk = (total + tc - 1)/tc; \
    int64_t ra = ti*chunk; \
    int64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, s, e, w}, 4)) { \
      int64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) \
        STORE(br+i, mag_vec_lerp_f32(LOAD(bs+i), LOAD(be+i), LOAD(bw+i))); \
      for (; i < rb; ++i) br[i] = FROMF32(mag_fn_lerp_f32(CVT(bs[i]), CVT(be[i]), CVT(bw[i]))); \
      return MAG_OK; \
    } \
    if (w->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r, s, e}, 3)) { \
      float ws = CVT(*bw); \
      bool small = fabsf(ws) < .5f; \
      mag_vf32_t vw = mag_vf32_splat(ws); \
      mag_vf32_t vomw = mag_vf32_splat(1.f - ws); \
      int64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) \
        STORE(br+i, mag_vec_lerp_uniform_f32(LOAD(bs+i), LOAD(be+i), vw, vomw, small)); \
      for (; i < rb; ++i) br[i] = FROMF32(mag_fn_lerp_f32(CVT(bs[i]), CVT(be[i]), ws)); \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, s, e, w)) { \
      bool cs = plan.flags & MAG_VAX_CX, ce = plan.flags & MAG_VAX_CY, cw = plan.flags & MAG_VAX_CZ; \
      for (int64_t i=ra; i < rb; ) { \
        int64_t o = i/plan.inner; \
        int64_t j = i - o*plan.inner; \
        int64_t run = mag_vmin(plan.inner-j, rb-i); \
        int64_t rbo, sb, eb, wb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &sb, &eb, &wb); \
        const T *ps = bs + sb + (cs ? 0 : j); \
        const T *pe = be + eb + (ce ? 0 : j); \
        const T *pw = bw + wb + (cw ? 0 : j); \
        T *pr = br + rbo + j; \
        float fs = CVT(*ps), fe = CVT(*pe), fw = CVT(*pw); \
        mag_vf32_t vs = mag_vf32_splat(fs), ve = mag_vf32_splat(fe), vw = mag_vf32_splat(fw); \
        int64_t t = 0; \
        if (cs && ce && cw) { \
          T v = FROMF32(mag_fn_lerp_f32(fs, fe, fw)); \
          for (; t < run; ++t) pr[t] = v; \
        } else if (!cs && !ce && !cw) { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_lerp_f32(LOAD(ps+t), LOAD(pe+t), LOAD(pw+t))); \
        } else if (cw) { \
          bool small = fabsf(fw) < .5f; \
          mag_vf32_t vomw = mag_vf32_splat(1.f - fw); \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_lerp_uniform_f32(cs ? vs : LOAD(ps+t), ce ? ve : LOAD(pe+t), vw, vomw, small)); \
        } else { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            STORE(pr+t, mag_vec_lerp_f32(cs ? vs : LOAD(ps+t), ce ? ve : LOAD(pe+t), LOAD(pw+t))); \
        } \
        for (; t < run; ++t) \
          pr[t] = FROMF32(mag_fn_lerp_f32(cs ? fs : CVT(ps[t]), ce ? fe : CVT(pe[t]), cw ? fw : CVT(pw[t]))); \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cs_, ce_, cw_; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cs_, &s->meta.coords); \
    mag_coords_iter_init(&ce_, &e->meta.coords); \
    mag_coords_iter_init(&cw_, &w->meta.coords); \
    for (int64_t i=ra; i < rb; ++i) { \
      int64_t ri, si, ei, wi; \
      mag_coords_iter_offset4(&cr, &cs_, &ce_, &cw_, i, &ri, &si, &ei, &wi); \
      br[ri] = FROMF32(mag_fn_lerp_f32(CVT(bs[si]), CVT(be[ei]), CVT(bw[wi]))); \
    } \
    return MAG_OK; \
  }

mag_gen_stub_lerp(float, float32, mag_cvt_nop, mag_cvt_nop, mag_vf32_loadu_f32, mag_vf32_storeu_f32)
mag_gen_stub_lerp(mag_float16_t, float16, mag_float16_to_float32, mag_float32_to_float16, mag_vf32_loadu_f16, mag_vf32_storeu_f16)
mag_gen_stub_lerp(mag_bfloat16_t, bfloat16, mag_bfloat16_to_float32, mag_float32_to_bfloat16, mag_vf32_loadu_bf16, mag_vf32_storeu_bf16)
mag_gen_stub_lerp(mag_float8_e4m3fn_t, float8_e4m3fn, mag_float8_e4m3fn_to_float32, mag_float32_to_float8_e4m3fn, mag_vf32_loadu_float8_e4m3fn, mag_vf32_storeu_float8_e4m3fn)

#undef mag_gen_stub_lerp
