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

#define mag_gen_stub_where(TF) \
  static mag_status_t MAG_HOTPROC mag_where_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *cond = payload->cmd->in[0]; \
    const mag_tensor_t *x = payload->cmd->in[1]; \
    const mag_tensor_t *y = payload->cmd->in[2]; \
    mag_assert2(cond->meta.dtype == MAG_DTYPE_BOOLEAN); \
    mag_dt(uint, TF) *br = (mag_dt(uint, TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_u8_t *bc = (const mag_u8_t *)mag_tensor_data_ptr(cond); \
    const mag_dt(uint, TF) *bx = (const mag_dt(uint, TF) *)mag_tensor_data_ptr(x); \
    const mag_dt(uint, TF) *by = (const mag_dt(uint, TF) *)mag_tensor_data_ptr(y); \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t chunk = (total + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, cond, x, y}, 4)) { \
      for (mag_i64_t i=ra; i < rb; ++i) br[i] = bc[i] ? bx[i] : by[i]; \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, cond, x, y)) { \
      bool cc = plan.flags & MAG_VAX_CX, cx = plan.flags & MAG_VAX_CY, cy = plan.flags & MAG_VAX_CZ; \
      for (mag_i64_t i=ra; i < rb; ) { \
        mag_i64_t o = i/plan.inner; \
        mag_i64_t j = i - o*plan.inner; \
        mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
        mag_i64_t rbo, cb, xb, yb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &cb, &xb, &yb); \
        const mag_u8_t *pc = bc + cb + (cc ? 0 : j); \
        const mag_dt(uint, TF) *px = bx + xb + (cx ? 0 : j); \
        const mag_dt(uint, TF) *py = by + yb + (cy ? 0 : j); \
        mag_dt(uint, TF) *pr = br + rbo + j; \
        if (cc) { \
          const mag_dt(uint, TF) *src = *pc ? px : py; \
          bool csrc = *pc ? cx : cy; \
          if (csrc) { mag_dt(uint, TF) v = *src; for (mag_i64_t t=0; t < run; ++t) pr[t] = v; } \
          else memcpy(pr, src, (size_t)run*sizeof(mag_dt(uint, TF))); \
        } else if (!cx && !cy) { \
          for (mag_i64_t t=0; t < run; ++t) pr[t] = pc[t] ? px[t] : py[t]; \
        } else if (cx && cy) { \
          mag_dt(uint, TF) vx = *px, vy = *py; \
          for (mag_i64_t t=0; t < run; ++t) pr[t] = pc[t] ? vx : vy; \
        } else if (cx) { \
          mag_dt(uint, TF) vx = *px; \
          for (mag_i64_t t=0; t < run; ++t) pr[t] = pc[t] ? vx : py[t]; \
        } else { \
          mag_dt(uint, TF) vy = *py; \
          for (mag_i64_t t=0; t < run; ++t) pr[t] = pc[t] ? px[t] : vy; \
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
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri, ci, xi, yi; \
      mag_coords_iter_offset4(&cr, &cc, &cx, &cy, i, &ri, &ci, &xi, &yi); \
      mag_bnd_chk(bc+ci, cond->storage->base, cond->storage->size); \
      mag_bnd_chk(bx+xi, x->storage->base, x->storage->size); \
      mag_bnd_chk(by+yi, y->storage->base, y->storage->size); \
      mag_bnd_chk(br+ri, r->storage->base, r->storage->size); \
      br[ri] = bc[ci] ? bx[xi] : by[yi]; \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_NUMERIC(mag_gen_stub_where)

#undef mag_gen_stub_where

#define mag_gen_stub_clamp_cvt(TF) \
  static mag_status_t MAG_HOTPROC mag_clamp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mn = payload->cmd->in[1]; \
    const mag_tensor_t *mx = payload->cmd->in[2]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *bmn = (const mag_T(TF) *)mag_tensor_data_ptr(mn); \
    const mag_T(TF) *bmx = (const mag_T(TF) *)mag_tensor_data_ptr(mx); \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t chunk = (total + tc - 1) / tc; \
    mag_i64_t ra = ti * chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, x, mn, mx}, 4)) { \
      mag_i64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) mag_vf32_storeu_##TF(br+i, mag_vf32_clamp(mag_vf32_loadu_##TF(bx+i), mag_vf32_loadu_##TF(bmn+i), mag_vf32_loadu_##TF(bmx+i))); \
      for (; i < rb; ++i) br[i] = mag_f32_to_##TF(mag_clampf(mag_##TF##_to_f32(bx[i]), mag_##TF##_to_f32(bmn[i]), mag_##TF##_to_f32(bmx[i]))); \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, x, mn, mx)) { \
      bool cx = plan.flags & MAG_VAX_CX, cl = plan.flags & MAG_VAX_CY, ch = plan.flags & MAG_VAX_CZ; \
      for (mag_i64_t i=ra; i < rb; ) { \
        mag_i64_t o = i/plan.inner; \
        mag_i64_t j = i - o*plan.inner; \
        mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
        mag_i64_t rbo, xb, lb, hb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &xb, &lb, &hb); \
        const mag_T(TF) *px = bx + xb + (cx ? 0 : j); \
        const mag_T(TF) *pl = bmn + lb + (cl ? 0 : j); \
        const mag_T(TF) *ph = bmx + hb + (ch ? 0 : j); \
        mag_T(TF) *pr = br + rbo + j; \
        mag_f32_t fx = mag_##TF##_to_f32(*px), fl = mag_##TF##_to_f32(*pl), fh = mag_##TF##_to_f32(*ph); \
        mag_vf32_t vx = mag_vf32_splat(fx), vl = mag_vf32_splat(fl), vh = mag_vf32_splat(fh); \
        mag_i64_t t = 0; \
        if (cx && cl && ch) { \
          mag_T(TF) v = mag_f32_to_##TF(mag_clampf(fx, fl, fh)); \
          for (; t < run; ++t) pr[t] = v; \
        } else { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            mag_vf32_storeu_##TF(pr+t, mag_vf32_clamp(cx ? vx : mag_vf32_loadu_##TF(px+t), cl ? vl : mag_vf32_loadu_##TF(pl+t), ch ? vh : mag_vf32_loadu_##TF(ph+t))); \
          for (; t < run; ++t) \
            pr[t] = mag_f32_to_##TF(mag_clampf(cx ? fx : mag_##TF##_to_f32(px[t]), cl ? fl : mag_##TF##_to_f32(pl[t]), ch ? fh : mag_##TF##_to_f32(ph[t]))); \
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
    for (mag_i64_t i = ra; i < rb; ++i) { \
      mag_i64_t ri, xi, mni, mxi; \
      mag_coords_iter_offset4(&cr, &cx, &cmn, &cmx, i, &ri, &xi, &mni, &mxi); \
      br[ri] = mag_f32_to_##TF(mag_clampf(mag_##TF##_to_f32(bx[xi]), mag_##TF##_to_f32(bmn[mni]), mag_##TF##_to_f32(bmx[mxi]))); \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_clamp_cvt)

#undef mag_gen_stub_clamp_cvt

#define mag_gen_stub_clamp_ord(TF) \
  static mag_status_t MAG_HOTPROC mag_clamp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *mn = payload->cmd->in[1]; \
    const mag_tensor_t *mx = payload->cmd->in[2]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *bmn = (const mag_T(TF) *)mag_tensor_data_ptr(mn); \
    const mag_T(TF) *bmx = (const mag_T(TF) *)mag_tensor_data_ptr(mx); \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t chunk = (total + tc - 1) / tc; \
    mag_i64_t ra = ti * chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, x, mn, mx}, 4)) { \
      for (mag_i64_t i=ra; i < rb; ++i) { mag_T(TF) v = bx[i], lo = bmn[i], hi = bmx[i]; v = v < lo ? lo : v; br[i] = v > hi ? hi : v; } \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, x, mn, mx)) { \
      bool cx = plan.flags & MAG_VAX_CX, cl = plan.flags & MAG_VAX_CY, ch = plan.flags & MAG_VAX_CZ; \
      for (mag_i64_t i=ra; i < rb; ) { \
        mag_i64_t o = i/plan.inner; \
        mag_i64_t j = i - o*plan.inner; \
        mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
        mag_i64_t rbo, xb, lb, hb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &xb, &lb, &hb); \
        const mag_T(TF) *px = bx + xb + (cx ? 0 : j); \
        const mag_T(TF) *pl = bmn + lb + (cl ? 0 : j); \
        const mag_T(TF) *ph = bmx + hb + (ch ? 0 : j); \
        mag_T(TF) *pr = br + rbo + j; \
        if (!cx && cl && ch) { \
          mag_T(TF) lo = *pl, hi = *ph; \
          for (mag_i64_t t=0; t < run; ++t) { mag_T(TF) v = px[t]; v = v < lo ? lo : v; pr[t] = v > hi ? hi : v; } \
        } else { \
          for (mag_i64_t t=0; t < run; ++t) { mag_T(TF) v = px[cx ? 0 : t], lo = pl[cl ? 0 : t], hi = ph[ch ? 0 : t]; v = v < lo ? lo : v; pr[t] = v > hi ? hi : v; } \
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
    for (mag_i64_t i = ra; i < rb; ++i) { \
      mag_i64_t ri, xi, mni, mxi; \
      mag_coords_iter_offset4(&cr, &cx, &cmn, &cmx, i, &ri, &xi, &mni, &mxi); \
      mag_T(TF) v = bx[xi]; \
      mag_T(TF) lo = bmn[mni]; \
      mag_T(TF) hi = bmx[mxi]; \
      br[ri] = (v < lo ? lo : v) > hi ? hi : (v < lo ? lo : v); \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_INT(mag_gen_stub_clamp_ord)

#undef mag_gen_stub_clamp_ord

#define mag_gen_stub_lerp(TF) \
  static mag_status_t MAG_HOTPROC mag_lerp_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    (void)err; \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *s = payload->cmd->in[0]; \
    const mag_tensor_t *e = payload->cmd->in[1]; \
    const mag_tensor_t *w = payload->cmd->in[2]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bs = (const mag_T(TF) *)mag_tensor_data_ptr(s); \
    const mag_T(TF) *be = (const mag_T(TF) *)mag_tensor_data_ptr(e); \
    const mag_T(TF) *bw = (const mag_T(TF) *)mag_tensor_data_ptr(w); \
    mag_i64_t total = r->meta.numel; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (total + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, total); \
    if (mag_unlikely(rb <= ra)) return MAG_OK; \
    if (mag_all_shapes_equal_and_contig((const mag_tensor_t *[4]){r, s, e, w}, 4)) { \
      mag_i64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) \
        mag_vf32_storeu_##TF(br+i, mag_vf32_lerp(mag_vf32_loadu_##TF(bs+i), mag_vf32_loadu_##TF(be+i), mag_vf32_loadu_##TF(bw+i))); \
      for (; i < rb; ++i) br[i] = mag_f32_to_##TF(mag_lerpf(mag_##TF##_to_f32(bs[i]), mag_##TF##_to_f32(be[i]), mag_##TF##_to_f32(bw[i]))); \
      return MAG_OK; \
    } \
    if (w->meta.numel == 1 && mag_all_shapes_equal_and_contig((const mag_tensor_t *[3]){r, s, e}, 3)) { \
      mag_f32_t ws = mag_##TF##_to_f32(*bw); \
      bool small = fabsf(ws) < .5f; \
      mag_vf32_t vw = mag_vf32_splat(ws); \
      mag_vf32_t vomw = mag_vf32_splat(1.f - ws); \
      mag_i64_t i = ra; \
      for (; i+MAG_VF32_LANES <= rb; i += MAG_VF32_LANES) \
        mag_vf32_storeu_##TF(br+i, mag_vf32_lerp_uniform(mag_vf32_loadu_##TF(bs+i), mag_vf32_loadu_##TF(be+i), vw, vomw, small)); \
      for (; i < rb; ++i) br[i] = mag_f32_to_##TF(mag_lerpf(mag_##TF##_to_f32(bs[i]), mag_##TF##_to_f32(be[i]), ws)); \
      return MAG_OK; \
    } \
    mag_ternary_vectorization_plan_t plan; \
    if (mag_ternary_vectorization_plan_init(&plan, r, s, e, w)) { \
      bool cs = plan.flags & MAG_VAX_CX, ce = plan.flags & MAG_VAX_CY, cw = plan.flags & MAG_VAX_CZ; \
      for (mag_i64_t i=ra; i < rb; ) { \
        mag_i64_t o = i/plan.inner; \
        mag_i64_t j = i - o*plan.inner; \
        mag_i64_t run = mag_vmin(plan.inner-j, rb-i); \
        mag_i64_t rbo, sb, eb, wb; \
        mag_ternary_vectorization_plan_step(&plan, o, &rbo, &sb, &eb, &wb); \
        const mag_T(TF) *ps = bs + sb + (cs ? 0 : j); \
        const mag_T(TF) *pe = be + eb + (ce ? 0 : j); \
        const mag_T(TF) *pw = bw + wb + (cw ? 0 : j); \
        mag_T(TF) *pr = br + rbo + j; \
        mag_f32_t fs = mag_##TF##_to_f32(*ps), fe = mag_##TF##_to_f32(*pe), fw = mag_##TF##_to_f32(*pw); \
        mag_vf32_t vs = mag_vf32_splat(fs), ve = mag_vf32_splat(fe), vw = mag_vf32_splat(fw); \
        mag_i64_t t = 0; \
        if (cs && ce && cw) { \
          mag_T(TF) v = mag_f32_to_##TF(mag_lerpf(fs, fe, fw)); \
          for (; t < run; ++t) pr[t] = v; \
        } else if (!cs && !ce && !cw) { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            mag_vf32_storeu_##TF(pr+t, mag_vf32_lerp(mag_vf32_loadu_##TF(ps+t), mag_vf32_loadu_##TF(pe+t), mag_vf32_loadu_##TF(pw+t))); \
        } else if (cw) { \
          bool small = fabsf(fw) < .5f; \
          mag_vf32_t vomw = mag_vf32_splat(1.f - fw); \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            mag_vf32_storeu_##TF(pr+t, mag_vf32_lerp_uniform(cs ? vs : mag_vf32_loadu_##TF(ps+t), ce ? ve : mag_vf32_loadu_##TF(pe+t), vw, vomw, small)); \
        } else { \
          for (; t+MAG_VF32_LANES <= run; t += MAG_VF32_LANES) \
            mag_vf32_storeu_##TF(pr+t, mag_vf32_lerp(cs ? vs : mag_vf32_loadu_##TF(ps+t), ce ? ve : mag_vf32_loadu_##TF(pe+t), mag_vf32_loadu_##TF(pw+t))); \
        } \
        for (; t < run; ++t) \
          pr[t] = mag_f32_to_##TF(mag_lerpf(cs ? fs : mag_##TF##_to_f32(ps[t]), ce ? fe : mag_##TF##_to_f32(pe[t]), cw ? fw : mag_##TF##_to_f32(pw[t]))); \
        i += run; \
      } \
      return MAG_OK; \
    } \
    mag_coords_iter_t cr, cs_, ce_, cw_; \
    mag_coords_iter_init(&cr, &r->meta.coords); \
    mag_coords_iter_init(&cs_, &s->meta.coords); \
    mag_coords_iter_init(&ce_, &e->meta.coords); \
    mag_coords_iter_init(&cw_, &w->meta.coords); \
    for (mag_i64_t i=ra; i < rb; ++i) { \
      mag_i64_t ri, si, ei, wi; \
      mag_coords_iter_offset4(&cr, &cs_, &ce_, &cw_, i, &ri, &si, &ei, &wi); \
      br[ri] = mag_f32_to_##TF(mag_lerpf(mag_##TF##_to_f32(bs[si]), mag_##TF##_to_f32(be[ei]), mag_##TF##_to_f32(bw[wi]))); \
    } \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_lerp)

#undef mag_gen_stub_lerp
