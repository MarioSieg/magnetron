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

typedef struct mag_conv_geom_t {
  mag_i64_t N;
  mag_i64_t cin;
  mag_i64_t cout;
  mag_i64_t groups;
  mag_i64_t big[3];
  mag_i64_t small[3];
  mag_i64_t k[3];
  mag_i64_t s[3];
  mag_i64_t p[3];
  mag_i64_t d[3];
} mag_conv_geom_t;

static void mag_conv_geom_init(mag_conv_geom_t *g, const mag_op_params_t *params, const mag_i64_t *big, const mag_i64_t *small, const mag_i64_t *k) {
  mag_i64_t spatial = params->conv.spatial;
  mag_i64_t off = 3 - spatial;
  g->groups = params->conv.groups;
  for (mag_i64_t i=0; i < 3; ++i) {
    g->big[i] = 1;
    g->small[i] = 1;
    g->k[i] = 1;
    g->s[i] = 1;
    g->p[i] = 0;
    g->d[i] = 1;
  }
  for (mag_i64_t i=0; i < spatial; ++i) {
    g->big[off+i] = big[i];
    g->small[off+i] = small[i];
    g->k[off+i] = k[i];
    g->s[off+i] = params->conv.stride[i];
    g->p[off+i] = params->conv.padding[i];
    g->d[off+i] = params->conv.dilation[i];
  }
}

static MAG_AINLINE void mag_conv_small_range(mag_i64_t big, mag_i64_t small, mag_i64_t s, mag_i64_t p, mag_i64_t kd, mag_i64_t *lo, mag_i64_t *hi) {
  mag_i64_t a = p - kd;
  mag_i64_t b = big + p - kd;
  *lo = a <= 0 ? 0 : (a + s - 1)/s;
  *hi = b <= 0 ? 0 : mag_vmin(small, (b + s - 1)/s);
}

#define mag_gen_stub_conv(TF) \
  static mag_status_t MAG_HOTPROC mag_conv_direct_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *w = payload->cmd->in[1]; \
    const mag_tensor_t *b = payload->cmd->num_in > 2 ? payload->cmd->in[2] : NULL; \
    if (mag_unlikely(r->meta.numel == 0)) return MAG_OK; \
    mag_conv_geom_t g; \
    mag_conv_geom_init(&g, payload->cmd->params, x->meta.coords.shape+2, r->meta.coords.shape+2, w->meta.coords.shape+2); \
    g.N = x->meta.coords.shape[0]; \
    g.cin = x->meta.coords.shape[1]; \
    g.cout = r->meta.coords.shape[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *bw = (const mag_T(TF) *)mag_tensor_data_ptr(w); \
    const mag_T(TF) *bb = b ? (const mag_T(TF) *)mag_tensor_data_ptr(b) : NULL; \
    mag_i64_t cinG = g.cin/g.groups; \
    mag_i64_t coutG = g.cout/g.groups; \
    mag_i64_t Id = g.big[0], Ih = g.big[1], Iw = g.big[2]; \
    mag_i64_t Od = g.small[0], Oh = g.small[1], Ow = g.small[2]; \
    mag_i64_t Kd = g.k[0], Kh = g.k[1], Kw = g.k[2]; \
    mag_i64_t rows = g.N*g.cout*Od*Oh; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (rows + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, rows); \
    if (ra >= rb) return MAG_OK; \
    const mag_i64_t LANES = MAG_VF32_LANES; \
    size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
    mag_f32_t *acc = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)Ow*sizeof(mag_f32_t)); \
    if (mag_unlikely(!acc)) return mag_set_error(err, MAG_ERR_OOM, "conv: failed to allocate %" PRIi64 " f32 accumulators.", Ow); \
    for (mag_i64_t row=ra; row < rb; ++row) { \
      mag_i64_t tmp = row; \
      mag_i64_t oh = tmp % Oh; tmp /= Oh; \
      mag_i64_t od = tmp % Od; tmp /= Od; \
      mag_i64_t co = tmp % g.cout; tmp /= g.cout; \
      mag_i64_t n = tmp; \
      mag_i64_t grp = co/coutG; \
      mag_f32_t bias = bb ? mag_##TF##_to_f32(bb[co]) : .0f; \
      for (mag_i64_t ow=0; ow < Ow; ++ow) acc[ow] = bias; \
      for (mag_i64_t cig=0; cig < cinG; ++cig) { \
        mag_i64_t ci = grp*cinG + cig; \
        const mag_T(TF) *xplane = bx + (n*g.cin + ci)*Id*Ih*Iw; \
        const mag_T(TF) *wplane = bw + (co*cinG + cig)*Kd*Kh*Kw; \
        for (mag_i64_t kd=0; kd < Kd; ++kd) { \
          mag_i64_t id = od*g.s[0] - g.p[0] + kd*g.d[0]; \
          if (id < 0 || id >= Id) continue; \
          for (mag_i64_t kh=0; kh < Kh; ++kh) { \
            mag_i64_t ih = oh*g.s[1] - g.p[1] + kh*g.d[1]; \
            if (ih < 0 || ih >= Ih) continue; \
            const mag_T(TF) *xrow = xplane + (id*Ih + ih)*Iw; \
            const mag_T(TF) *wrow = wplane + (kd*Kh + kh)*Kw; \
            for (mag_i64_t kw=0; kw < Kw; ++kw) { \
              mag_f32_t wv = mag_##TF##_to_f32(wrow[kw]); \
              mag_i64_t lo, hi; \
              mag_conv_small_range(Iw, Ow, g.s[2], g.p[2], kw*g.d[2], &lo, &hi); \
              if (lo >= hi) continue; \
              if (g.s[2] == 1) { \
                const mag_T(TF) *xp = xrow + lo - g.p[2] + kw*g.d[2]; \
                mag_vf32_t vw = mag_vf32_splat(wv); \
                mag_i64_t ow = lo; \
                for (; ow + LANES <= hi; ow += LANES) mag_vf32_storeu(acc+ow, mag_vf32_fmadd(vw, mag_vf32_loadu_##TF(xp + ow - lo), mag_vf32_loadu(acc+ow))); \
                for (; ow < hi; ++ow) acc[ow] += wv*mag_##TF##_to_f32(xp[ow-lo]); \
              } else { \
                for (mag_i64_t ow=lo; ow < hi; ++ow) acc[ow] += wv*mag_##TF##_to_f32(xrow[ow*g.s[2] - g.p[2] + kw*g.d[2]]); \
              } \
            } \
          } \
        } \
      } \
      mag_T(TF) *rrow = br + row*Ow; \
      for (mag_i64_t ow=0; ow < Ow; ++ow) rrow[ow] = mag_f32_to_##TF(acc[ow]); \
    } \
    mag_scratch_arena_reset(&mag_tls_arena, mark); \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_conv)

#undef mag_gen_stub_conv

#define mag_gen_stub_conv_transpose(TF) \
  static mag_status_t MAG_HOTPROC mag_conv_transpose_direct_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *w = payload->cmd->in[1]; \
    const mag_tensor_t *b = payload->cmd->num_in > 2 ? payload->cmd->in[2] : NULL; \
    if (mag_unlikely(r->meta.numel == 0)) return MAG_OK; \
    mag_conv_geom_t g; \
    mag_conv_geom_init(&g, payload->cmd->params, r->meta.coords.shape+2, x->meta.coords.shape+2, w->meta.coords.shape+2); \
    g.N = x->meta.coords.shape[0]; \
    g.cin = x->meta.coords.shape[1]; \
    g.cout = r->meta.coords.shape[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *bx = (const mag_T(TF) *)mag_tensor_data_ptr(x); \
    const mag_T(TF) *bw = (const mag_T(TF) *)mag_tensor_data_ptr(w); \
    const mag_T(TF) *bb = b ? (const mag_T(TF) *)mag_tensor_data_ptr(b) : NULL; \
    mag_i64_t cinG = g.cin/g.groups; \
    mag_i64_t coutG = g.cout/g.groups; \
    mag_i64_t Id = g.small[0], Ih = g.small[1], Iw = g.small[2]; \
    mag_i64_t Od = g.big[0], Oh = g.big[1], Ow = g.big[2]; \
    mag_i64_t Kd = g.k[0], Kh = g.k[1], Kw = g.k[2]; \
    mag_i64_t planes = g.N*g.cout; \
    mag_i64_t plane_numel = Od*Oh*Ow; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (planes + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, planes); \
    if (ra >= rb) return MAG_OK; \
    const mag_i64_t LANES = MAG_VF32_LANES; \
    size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
    mag_f32_t *acc = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)plane_numel*sizeof(mag_f32_t)); \
    if (mag_unlikely(!acc)) return mag_set_error(err, MAG_ERR_OOM, "conv_transpose: failed to allocate %" PRIi64 " f32 accumulators.", plane_numel); \
    for (mag_i64_t plane=ra; plane < rb; ++plane) { \
      mag_i64_t co = plane % g.cout; \
      mag_i64_t n = plane / g.cout; \
      mag_i64_t grp = co/coutG; \
      mag_i64_t cog = co - grp*coutG; \
      mag_f32_t bias = bb ? mag_##TF##_to_f32(bb[co]) : .0f; \
      for (mag_i64_t i=0; i < plane_numel; ++i) acc[i] = bias; \
      for (mag_i64_t cig=0; cig < cinG; ++cig) { \
        mag_i64_t ci = grp*cinG + cig; \
        const mag_T(TF) *xplane = bx + (n*g.cin + ci)*Id*Ih*Iw; \
        const mag_T(TF) *wplane = bw + (ci*coutG + cog)*Kd*Kh*Kw; \
        for (mag_i64_t id=0; id < Id; ++id) { \
          for (mag_i64_t kd=0; kd < Kd; ++kd) { \
            mag_i64_t od = id*g.s[0] - g.p[0] + kd*g.d[0]; \
            if (od < 0 || od >= Od) continue; \
            for (mag_i64_t ih=0; ih < Ih; ++ih) { \
              const mag_T(TF) *xrow = xplane + (id*Ih + ih)*Iw; \
              for (mag_i64_t kh=0; kh < Kh; ++kh) { \
                mag_i64_t oh = ih*g.s[1] - g.p[1] + kh*g.d[1]; \
                if (oh < 0 || oh >= Oh) continue; \
                mag_f32_t *arow = acc + (od*Oh + oh)*Ow; \
                const mag_T(TF) *wrow = wplane + (kd*Kh + kh)*Kw; \
                for (mag_i64_t kw=0; kw < Kw; ++kw) { \
                  mag_f32_t wv = mag_##TF##_to_f32(wrow[kw]); \
                  mag_i64_t lo, hi; \
                  mag_conv_small_range(Ow, Iw, g.s[2], g.p[2], kw*g.d[2], &lo, &hi); \
                  if (lo >= hi) continue; \
                  if (g.s[2] == 1) { \
                    mag_f32_t *ap = arow + lo - g.p[2] + kw*g.d[2]; \
                    mag_vf32_t vw = mag_vf32_splat(wv); \
                    mag_i64_t iw = lo; \
                    for (; iw + LANES <= hi; iw += LANES) mag_vf32_storeu(ap + iw - lo, mag_vf32_fmadd(vw, mag_vf32_loadu_##TF(xrow+iw), mag_vf32_loadu(ap + iw - lo))); \
                    for (; iw < hi; ++iw) ap[iw-lo] += wv*mag_##TF##_to_f32(xrow[iw]); \
                  } else { \
                    for (mag_i64_t iw=lo; iw < hi; ++iw) arow[iw*g.s[2] - g.p[2] + kw*g.d[2]] += wv*mag_##TF##_to_f32(xrow[iw]); \
                  } \
                } \
              } \
            } \
          } \
        } \
      } \
      mag_T(TF) *rplane = br + plane*plane_numel; \
      for (mag_i64_t i=0; i < plane_numel; ++i) rplane[i] = mag_f32_to_##TF(acc[i]); \
    } \
    mag_scratch_arena_reset(&mag_tls_arena, mark); \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_conv_transpose)

#undef mag_gen_stub_conv_transpose

#define mag_gen_stub_conv_wgrad(TF) \
  static mag_status_t MAG_HOTPROC mag_conv_wgrad_direct_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *a = payload->cmd->in[0]; \
    const mag_tensor_t *b = payload->cmd->in[1]; \
    if (mag_unlikely(r->meta.numel == 0)) return MAG_OK; \
    mag_conv_geom_t g; \
    mag_conv_geom_init(&g, payload->cmd->params, a->meta.coords.shape+2, b->meta.coords.shape+2, r->meta.coords.shape+2); \
    g.N = a->meta.coords.shape[0]; \
    g.cin = a->meta.coords.shape[1]; \
    g.cout = b->meta.coords.shape[1]; \
    mag_T(TF) *br = (mag_T(TF) *)mag_tensor_data_ptr_mut(r); \
    const mag_T(TF) *ba = (const mag_T(TF) *)mag_tensor_data_ptr(a); \
    const mag_T(TF) *bbp = (const mag_T(TF) *)mag_tensor_data_ptr(b); \
    mag_i64_t caG = g.cin/g.groups; \
    mag_i64_t cbG = g.cout/g.groups; \
    mag_i64_t Id = g.big[0], Ih = g.big[1], Iw = g.big[2]; \
    mag_i64_t Od = g.small[0], Oh = g.small[1], Ow = g.small[2]; \
    mag_i64_t Kd = g.k[0], Kh = g.k[1], Kw = g.k[2]; \
    mag_i64_t items = g.cout*caG*Kd; \
    mag_i64_t tc = payload->thread_num; \
    mag_i64_t ti = payload->thread_idx; \
    mag_i64_t chunk = (items + tc - 1)/tc; \
    mag_i64_t ra = ti*chunk; \
    mag_i64_t rb = mag_vmin(ra + chunk, items); \
    if (ra >= rb) return MAG_OK; \
    const mag_i64_t LANES = MAG_VF32_LANES; \
    size_t mark = mag_scratch_arena_mark(&mag_tls_arena); \
    mag_f32_t *acc = mag_scratch_arena_alloc(&mag_tls_arena, (size_t)Kh*Kw*sizeof(mag_f32_t)); \
    if (mag_unlikely(!acc)) return mag_set_error(err, MAG_ERR_OOM, "conv_wgrad: failed to allocate %" PRIi64 " f32 accumulators.", Kh*Kw); \
    for (mag_i64_t item=ra; item < rb; ++item) { \
      mag_i64_t tmp = item; \
      mag_i64_t kd = tmp % Kd; tmp /= Kd; \
      mag_i64_t cag = tmp % caG; tmp /= caG; \
      mag_i64_t cb = tmp; \
      mag_i64_t grp = cb/cbG; \
      mag_i64_t ca = grp*caG + cag; \
      for (mag_i64_t i=0; i < Kh*Kw; ++i) acc[i] = .0f; \
      for (mag_i64_t n=0; n < g.N; ++n) { \
        const mag_T(TF) *aplane = ba + (n*g.cin + ca)*Id*Ih*Iw; \
        const mag_T(TF) *bplane = bbp + (n*g.cout + cb)*Od*Oh*Ow; \
        for (mag_i64_t od=0; od < Od; ++od) { \
          mag_i64_t id = od*g.s[0] - g.p[0] + kd*g.d[0]; \
          if (id < 0 || id >= Id) continue; \
          for (mag_i64_t oh=0; oh < Oh; ++oh) { \
            const mag_T(TF) *brow = bplane + (od*Oh + oh)*Ow; \
            for (mag_i64_t kh=0; kh < Kh; ++kh) { \
              mag_i64_t ih = oh*g.s[1] - g.p[1] + kh*g.d[1]; \
              if (ih < 0 || ih >= Ih) continue; \
              const mag_T(TF) *arow = aplane + (id*Ih + ih)*Iw; \
              for (mag_i64_t kw=0; kw < Kw; ++kw) { \
                mag_i64_t lo, hi; \
                mag_conv_small_range(Iw, Ow, g.s[2], g.p[2], kw*g.d[2], &lo, &hi); \
                if (lo >= hi) continue; \
                mag_f32_t sum = .0f; \
                if (g.s[2] == 1) { \
                  const mag_T(TF) *ap = arow + lo - g.p[2] + kw*g.d[2]; \
                  mag_vf32_t vacc = mag_vf32_zero(); \
                  mag_i64_t ow = lo; \
                  for (; ow + LANES <= hi; ow += LANES) vacc = mag_vf32_fmadd(mag_vf32_loadu_##TF(brow+ow), mag_vf32_loadu_##TF(ap + ow - lo), vacc); \
                  sum = mag_vf32_reduce_add(vacc); \
                  for (; ow < hi; ++ow) sum += mag_##TF##_to_f32(brow[ow])*mag_##TF##_to_f32(ap[ow-lo]); \
                } else { \
                  for (mag_i64_t ow=lo; ow < hi; ++ow) sum += mag_##TF##_to_f32(brow[ow])*mag_##TF##_to_f32(arow[ow*g.s[2] - g.p[2] + kw*g.d[2]]); \
                } \
                acc[kh*Kw + kw] += sum; \
              } \
            } \
          } \
        } \
      } \
      mag_T(TF) *rrow = br + ((cb*caG + cag)*Kd + kd)*Kh*Kw; \
      for (mag_i64_t i=0; i < Kh*Kw; ++i) rrow[i] = mag_f32_to_##TF(acc[i]); \
    } \
    mag_scratch_arena_reset(&mag_tls_arena, mark); \
    return MAG_OK; \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_conv_wgrad)

#undef mag_gen_stub_conv_wgrad

#ifndef MAG_CONV_GEMM_MIN_M
  #define MAG_CONV_GEMM_MIN_M 4
#endif
#ifndef MAG_CONV_GEMM_MIN_K
  #define MAG_CONV_GEMM_MIN_K 4
#endif

static MAG_AINLINE void mag_conv_kcol_decode(mag_i64_t kk, mag_i64_t Kd, mag_i64_t Kh, mag_i64_t Kw, mag_i64_t *cig, mag_i64_t *kd, mag_i64_t *kh, mag_i64_t *kw) {
  *kw = kk % Kw; kk /= Kw;
  *kh = kk % Kh; kk /= Kh;
  *kd = kk % Kd; kk /= Kd;
  *cig = kk;
}

static MAG_AINLINE void mag_conv_kcol_next(mag_i64_t Kd, mag_i64_t Kh, mag_i64_t Kw, mag_i64_t *cig, mag_i64_t *kd, mag_i64_t *kh, mag_i64_t *kw) {
  if (++*kw < Kw) return;
  *kw = 0;
  if (++*kh < Kh) return;
  *kh = 0;
  if (++*kd < Kd) return;
  *kd = 0;
  ++*cig;
}

static MAG_AINLINE void mag_conv_clip_range(mag_i64_t i0, mag_i64_t s, mag_i64_t len, mag_i64_t lim, mag_i64_t *lo, mag_i64_t *hi) {
  mag_i64_t l = i0 < 0 ? (-i0 + s-1)/s : 0;
  mag_i64_t h = lim > i0 ? (lim - i0 + s-1)/s : 0;
  if (l > len) l = len;
  if (h > len) h = len;
  if (h < l) h = l;
  *lo = l;
  *hi = h;
}

static void mag_conv_col_table(const mag_conv_geom_t *g, const mag_i64_t *sp, mag_i64_t n0, mag_i64_t nct, mag_i32_t *o0, mag_i32_t *o1, mag_i32_t *o2) {
  mag_i64_t W = sp[2], H = sp[1];
  for (mag_i64_t c=0; c < nct; ++c) {
    mag_i64_t n = n0 + c;
    mag_i64_t w = n % W; n /= W;
    mag_i64_t h = n % H; n /= H;
    o0[c] = (mag_i32_t)(n*g->s[0] - g->p[0]);
    o1[c] = (mag_i32_t)(h*g->s[1] - g->p[1]);
    o2[c] = (mag_i32_t)(w*g->s[2] - g->p[2]);
  }
}

static MAG_AINLINE void mag_conv_ukernel_sweep(mag_i64_t mbt, mag_i64_t nct, mag_i64_t kct, const mag_f32_t *ap, const mag_f32_t *bp, mag_f32_t *cc, mag_i64_t ldc) {
  for (mag_i64_t jr=0; jr < nct; jr += MAG_GEMM_NR) {
    const mag_f32_t *bpp = bp + jr/MAG_GEMM_NR*kct*MAG_GEMM_NR;
    for (mag_i64_t ir=0; ir < mbt; ir += MAG_GEMM_MR)
      mag_gemm_ukernel(kct, ap + ir/MAG_GEMM_MR*kct*MAG_GEMM_MR, bpp, cc + ir*ldc + jr, ldc);
  }
}

typedef mag_f32_t (mag_conv_ld_t)(const void *p, mag_i64_t i);
#define mag_conv_ld_impl(TF) \
  static mag_f32_t mag_conv_ld_##TF(const void *p, mag_i64_t i) { return mag_##TF##_to_f32(((const mag_T(TF) *)p)[i]); }
MAG_DTYPES_FLOAT(mag_conv_ld_impl)
#undef mag_conv_ld_impl

typedef void (mag_conv_im2col_b_t)(mag_f32_t *restrict bp, const void *pxg, const mag_conv_geom_t *g, mag_i64_t pc, mag_i64_t kct, mag_i64_t nct, const mag_i32_t *od0, const mag_i32_t *oh0, const mag_i32_t *ow0);
#define mag_conv_im2col_b_impl(TF) \
  static MAG_HOTPROC void mag_conv_im2col_b_##TF(mag_f32_t *restrict bp, const void *pxg, const mag_conv_geom_t *g, mag_i64_t pc, mag_i64_t kct, mag_i64_t nct, const mag_i32_t *od0, const mag_i32_t *oh0, const mag_i32_t *ow0) { \
    const mag_T(TF) *xg = (const mag_T(TF) *)pxg; \
    mag_i64_t Id = g->big[0], Ih = g->big[1], Iw = g->big[2]; \
    mag_i64_t Kd = g->k[0], Kh = g->k[1], Kw = g->k[2]; \
    mag_i64_t Isp = Id*Ih*Iw; \
    mag_i64_t s2 = g->s[2]; \
    for (mag_i64_t p=0; p < nct; p += MAG_GEMM_NR) { \
      mag_i64_t nn = mag_vmin((mag_i64_t)MAG_GEMM_NR, nct-p); \
      const mag_i32_t *cod = od0+p, *coh = oh0+p, *cow = ow0+p; \
      bool same_row = cod[0] == cod[nn-1] && coh[0] == coh[nn-1]; \
      mag_i64_t cig, kd, kh, kw; \
      mag_conv_kcol_decode(pc, Kd, Kh, Kw, &cig, &kd, &kh, &kw); \
      for (mag_i64_t k=0; k < kct; ++k) { \
        const mag_T(TF) *xplane = xg + cig*Isp; \
        mag_i64_t kdd = kd*g->d[0], khd = kh*g->d[1], kwd = kw*g->d[2]; \
        mag_f32_t *dst = bp + k*MAG_GEMM_NR; \
        if (same_row) { \
          mag_i64_t id = cod[0]+kdd, ih = coh[0]+khd; \
          if ((mag_u64_t)id >= (mag_u64_t)Id || (mag_u64_t)ih >= (mag_u64_t)Ih) { \
            for (mag_i64_t c=0; c < nn; ++c) dst[c] = 0.f; \
          } else { \
            const mag_T(TF) *xrow = xplane + (id*Ih + ih)*Iw; \
            mag_i64_t iw0 = cow[0]+kwd; \
            if (s2 == 1) { \
              if (iw0 >= 0 && iw0+nn <= Iw) { \
                const mag_T(TF) *src = xrow + iw0; \
                if (nn == MAG_GEMM_NR) for (mag_i64_t c=0; c < MAG_GEMM_NR; c += MAG_VF32_LANES) mag_vf32_storeu(dst+c, mag_vf32_loadu_##TF(src+c)); \
                else for (mag_i64_t c=0; c < nn; ++c) dst[c] = mag_##TF##_to_f32(src[c]); \
              } else { \
                for (mag_i64_t c=0; c < nn; ++c) { mag_i64_t iw = iw0+c; dst[c] = (mag_u64_t)iw < (mag_u64_t)Iw ? mag_##TF##_to_f32(xrow[iw]) : 0.f; } \
              } \
            } else { \
              mag_i64_t lo, hi; \
              mag_conv_clip_range(iw0, s2, nn, Iw, &lo, &hi); \
              for (mag_i64_t c=0; c < lo; ++c) dst[c] = 0.f; \
              for (mag_i64_t c=lo; c < hi; ++c) dst[c] = mag_##TF##_to_f32(xrow[iw0+c*s2]); \
              for (mag_i64_t c=hi; c < nn; ++c) dst[c] = 0.f; \
            } \
          } \
        } else { \
          for (mag_i64_t c=0; c < nn; ++c) { \
            mag_i64_t id = cod[c]+kdd, ih = coh[c]+khd, iw = cow[c]+kwd; \
            bool in = (mag_u64_t)id < (mag_u64_t)Id && (mag_u64_t)ih < (mag_u64_t)Ih && (mag_u64_t)iw < (mag_u64_t)Iw; \
            dst[c] = in ? mag_##TF##_to_f32(xplane[(id*Ih + ih)*Iw + iw]) : 0.f; \
          } \
        } \
        for (mag_i64_t c=nn; c < MAG_GEMM_NR; ++c) dst[c] = 0.f; \
        mag_conv_kcol_next(Kd, Kh, Kw, &cig, &kd, &kh, &kw); \
      } \
      bp += kct*MAG_GEMM_NR; \
    } \
  }
MAG_DTYPES_FLOAT(mag_conv_im2col_b_impl)
#undef mag_conv_im2col_b_impl

typedef struct mag_conv_runs_t {
  mag_i64_t n;
  mag_i32_t *k0;
  mag_i32_t *len;
  mag_i32_t *img;
  mag_i32_t *sp;
  mag_i32_t *od0;
  mag_i32_t *oh0;
  mag_i32_t *ow0;
} mag_conv_runs_t;

static void mag_conv_runs_build(mag_conv_runs_t *r, const mag_conv_geom_t *g, mag_i64_t Osp, mag_i64_t pc, mag_i64_t kct) {
  mag_i64_t Ow = g->small[2], Oh = g->small[1];
  mag_i64_t nr = 0;
  mag_i64_t k = 0;
  while (k < kct) {
    mag_i64_t kk = pc + k;
    mag_i64_t n = kk/Osp;
    mag_i64_t sp = kk%Osp;
    mag_i64_t ow = sp%Ow;
    mag_i64_t t = sp/Ow;
    mag_i64_t oh = t%Oh;
    mag_i64_t od = t/Oh;
    mag_i64_t len = mag_vmin(Ow-ow, kct-k);
    r->k0[nr] = (mag_i32_t)k;
    r->len[nr] = (mag_i32_t)len;
    r->img[nr] = (mag_i32_t)n;
    r->sp[nr] = (mag_i32_t)sp;
    r->od0[nr] = (mag_i32_t)(od*g->s[0] - g->p[0]);
    r->oh0[nr] = (mag_i32_t)(oh*g->s[1] - g->p[1]);
    r->ow0[nr] = (mag_i32_t)(ow*g->s[2] - g->p[2]);
    ++nr;
    k += len;
  }
  r->n = nr;
}

typedef void (mag_conv_wgrad_pack_a_t)(mag_f32_t *restrict ap, const void *pdy, mag_i64_t mbt, mag_i64_t kct, mag_i64_t cout, mag_i64_t Osp, mag_i64_t co0, const mag_conv_runs_t *runs);
#define mag_conv_wgrad_pack_a_impl(TF) \
  static MAG_HOTPROC void mag_conv_wgrad_pack_a_##TF(mag_f32_t *restrict ap, const void *pdy, mag_i64_t mbt, mag_i64_t kct, mag_i64_t cout, mag_i64_t Osp, mag_i64_t co0, const mag_conv_runs_t *runs) { \
    const mag_T(TF) *dy = (const mag_T(TF) *)pdy; \
    for (mag_i64_t q=0; q < mbt; q += MAG_GEMM_MR) { \
      mag_i64_t mm = mag_vmin((mag_i64_t)MAG_GEMM_MR, mbt-q); \
      mag_f32_t *dst = ap + q*kct; \
      mag_i64_t i=0; \
      for (; i < mm; ++i) { \
        mag_i64_t co = co0 + q + i; \
        for (mag_i64_t r=0; r < runs->n; ++r) { \
          const mag_T(TF) *src = dy + ((mag_i64_t)runs->img[r]*cout + co)*Osp + runs->sp[r]; \
          mag_f32_t *d = dst + (mag_i64_t)runs->k0[r]*MAG_GEMM_MR + i; \
          mag_i64_t len = runs->len[r]; \
          for (mag_i64_t j=0; j < len; ++j) d[j*MAG_GEMM_MR] = mag_##TF##_to_f32(src[j]); \
        } \
      } \
      for (; i < MAG_GEMM_MR; ++i) for (mag_i64_t k=0; k < kct; ++k) dst[k*MAG_GEMM_MR + i] = 0.f; \
    } \
  }
MAG_DTYPES_FLOAT(mag_conv_wgrad_pack_a_impl)
#undef mag_conv_wgrad_pack_a_impl

typedef void (mag_conv_wgrad_pack_b_t)(mag_f32_t *restrict bp, const void *pxg, const mag_conv_geom_t *g, mag_i64_t kct, mag_i64_t nct, mag_i64_t cin, const mag_conv_runs_t *runs, const mag_i32_t *ccig, const mag_i32_t *ckdd, const mag_i32_t *ckhd, const mag_i32_t *ckwd);
#define mag_conv_wgrad_pack_b_impl(TF) \
  static MAG_HOTPROC void mag_conv_wgrad_pack_b_##TF(mag_f32_t *restrict bp, const void *pxg, const mag_conv_geom_t *g, mag_i64_t kct, mag_i64_t nct, mag_i64_t cin, const mag_conv_runs_t *runs, const mag_i32_t *ccig, const mag_i32_t *ckdd, const mag_i32_t *ckhd, const mag_i32_t *ckwd) { \
    const mag_T(TF) *xg = (const mag_T(TF) *)pxg; \
    mag_i64_t Id = g->big[0], Ih = g->big[1], Iw = g->big[2]; \
    mag_i64_t Isp = Id*Ih*Iw; \
    mag_i64_t s2 = g->s[2]; \
    for (mag_i64_t p=0; p < nct; p += MAG_GEMM_NR) { \
      mag_i64_t nn = mag_vmin((mag_i64_t)MAG_GEMM_NR, nct-p); \
      mag_i64_t c=0; \
      for (; c < nn; ++c) { \
        mag_i64_t cig = ccig[p+c], kdd = ckdd[p+c], khd = ckhd[p+c], kwd = ckwd[p+c]; \
        const mag_T(TF) *xplane = xg + cig*Isp; \
        for (mag_i64_t r=0; r < runs->n; ++r) { \
          mag_f32_t *d = bp + (mag_i64_t)runs->k0[r]*MAG_GEMM_NR + c; \
          mag_i64_t len = runs->len[r]; \
          mag_i64_t id = runs->od0[r]+kdd, ih = runs->oh0[r]+khd; \
          if ((mag_u64_t)id >= (mag_u64_t)Id || (mag_u64_t)ih >= (mag_u64_t)Ih) { \
            for (mag_i64_t j=0; j < len; ++j) d[j*MAG_GEMM_NR] = 0.f; \
            continue; \
          } \
          const mag_T(TF) *xrow = xplane + (mag_i64_t)runs->img[r]*cin*Isp + (id*Ih + ih)*Iw; \
          mag_i64_t iw0 = runs->ow0[r]+kwd; \
          mag_i64_t lo, hi; \
          mag_conv_clip_range(iw0, s2, len, Iw, &lo, &hi); \
          for (mag_i64_t j=0; j < lo; ++j) d[j*MAG_GEMM_NR] = 0.f; \
          if (s2 == 1) for (mag_i64_t j=lo; j < hi; ++j) d[j*MAG_GEMM_NR] = mag_##TF##_to_f32(xrow[iw0+j]); \
          else for (mag_i64_t j=lo; j < hi; ++j) d[j*MAG_GEMM_NR] = mag_##TF##_to_f32(xrow[iw0+j*s2]); \
          for (mag_i64_t j=hi; j < len; ++j) d[j*MAG_GEMM_NR] = 0.f; \
        } \
      } \
      for (; c < MAG_GEMM_NR; ++c) for (mag_i64_t k=0; k < kct; ++k) bp[k*MAG_GEMM_NR + c] = 0.f; \
      bp += kct*MAG_GEMM_NR; \
    } \
  }
MAG_DTYPES_FLOAT(mag_conv_wgrad_pack_b_impl)
#undef mag_conv_wgrad_pack_b_impl

static mag_conv_ld_t *const mag_conv_lut_ld[4] = {
  MAG_LUT_FLOAT(mag_conv_ld)
};
static mag_conv_im2col_b_t *const mag_conv_lut_im2col_b[4] = {
  MAG_LUT_FLOAT(mag_conv_im2col_b)
};
static mag_conv_wgrad_pack_a_t *const mag_conv_lut_wgrad_pack_a[4] = {
  MAG_LUT_FLOAT(mag_conv_wgrad_pack_a)
};
static mag_conv_wgrad_pack_b_t *const mag_conv_lut_wgrad_pack_b[4] = {
  MAG_LUT_FLOAT(mag_conv_wgrad_pack_b)
};

static MAG_HOTPROC mag_status_t mag_conv_gemm_forward(mag_error_t *err, const mag_kernel_payload_t *payload, mag_dtype_t dtype, const mag_conv_geom_t *g, void *pr, const void *px, const void *pw, const void *pb) {
  mag_i64_t el = (mag_i64_t)mag_type_trait(dtype)->size;
  mag_i64_t cinG = g->cin/g->groups, coutG = g->cout/g->groups;
  mag_i64_t Isp = g->big[0]*g->big[1]*g->big[2];
  mag_i64_t Osp = g->small[0]*g->small[1]*g->small[2];
  mag_i64_t Kcol = cinG*g->k[0]*g->k[1]*g->k[2];
  mag_i64_t M = coutG, N = Osp, K = Kcol;
  mag_i64_t batch = g->N*g->groups;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t mt, nt;
  mag_gemm_pick_tiles(tc, batch, M, N, K, el, true, &mt, &nt);
  mag_i64_t tiles_m = (M + mt-1)/mt;
  mag_i64_t tiles_n = (N + nt-1)/nt;
  mag_i64_t tiles_per_batch = tiles_m*tiles_n;
  mag_i64_t total = batch*tiles_per_batch;
  mag_i64_t KC = mag_vmin((mag_i64_t)MAG_GEMM_KC, K);
  mag_i64_t apad = mag_gemm_round_up(mt, MAG_GEMM_MR);
  mag_i64_t ldc_max = mag_gemm_round_up(nt, MAG_GEMM_NR);
  size_t ap_nb = mag_gemm_align_up((size_t)(apad*KC)*sizeof(mag_f32_t));
  size_t bp_nb = mag_gemm_align_up((size_t)(ldc_max*KC)*sizeof(mag_f32_t));
  size_t cc_nb = mag_gemm_align_up((size_t)(apad*ldc_max)*sizeof(mag_f32_t));
  size_t tab_nb = mag_gemm_align_up((size_t)ldc_max*sizeof(mag_i32_t));
  size_t mark = mag_scratch_arena_mark(&mag_tls_arena);
  mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, ap_nb + bp_nb + cc_nb + 3*tab_nb);
  if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "conv: failed to allocate gemm scratch.");
  mag_f32_t *ap = (mag_f32_t *)blk;
  mag_f32_t *bp = (mag_f32_t *)(blk + ap_nb);
  mag_f32_t *cc = (mag_f32_t *)(blk + ap_nb + bp_nb);
  mag_i32_t *od0 = (mag_i32_t *)(blk + ap_nb + bp_nb + cc_nb);
  mag_i32_t *oh0 = (mag_i32_t *)((mag_u8_t *)od0 + tab_nb);
  mag_i32_t *ow0 = (mag_i32_t *)((mag_u8_t *)oh0 + tab_nb);
  mag_gemm_pack_a_t *pack_a = mag_gemm_lut_pack_a[dtype];
  mag_conv_im2col_b_t *im2col = mag_conv_lut_im2col_b[dtype];
  mag_gemm_store_c_t *store_c = mag_gemm_lut_store_c[dtype];
  mag_conv_ld_t *ld = mag_conv_lut_ld[dtype];
  const mag_u8_t *xb = px;
  const mag_u8_t *wb = pw;
  mag_u8_t *rb = pr;
  for (mag_i64_t t=payload->thread_idx; t < total; t = tc + mag_tile_sched_acquire_next(payload->tile_sched)) {
    mag_i64_t b = t/tiles_per_batch;
    mag_i64_t rem = t%tiles_per_batch;
    mag_i64_t jc = rem/tiles_m;
    mag_i64_t ic = rem%tiles_m;
    mag_i64_t n = b/g->groups;
    mag_i64_t grp = b%g->groups;
    mag_i64_t m0 = ic*mt, m1 = mag_vmin(M, m0+mt);
    mag_i64_t n0 = jc*nt, n1 = mag_vmin(N, n0+nt);
    mag_i64_t mbt = m1-m0, nct = n1-n0;
    mag_i64_t ldc = mag_gemm_round_up(nct, MAG_GEMM_NR);
    mag_i64_t mpad = mag_gemm_round_up(mbt, MAG_GEMM_MR);
    mag_conv_col_table(g, g->small, n0, nct, od0, oh0, ow0);
    for (mag_i64_t i=0; i < mbt; ++i) {
      mag_f32_t bias = pb ? (*ld)(pb, grp*coutG + m0 + i) : 0.f;
      mag_f32_t *row = cc + i*ldc;
      for (mag_i64_t j=0; j < ldc; ++j) row[j] = bias;
    }
    if (mpad > mbt) memset(cc + mbt*ldc, 0, (size_t)((mpad-mbt)*ldc)*sizeof(mag_f32_t));
    const mag_u8_t *wg = wb + (grp*coutG + m0)*Kcol*el;
    const mag_u8_t *xg = xb + (n*g->cin + grp*cinG)*Isp*el;
    for (mag_i64_t pc=0; pc < K; pc += KC) {
      mag_i64_t kct = mag_vmin(KC, K-pc);
      (*pack_a)(ap, wg + pc*el, mbt, kct, Kcol, 1);
      (*im2col)(bp, xg, g, pc, kct, nct, od0, oh0, ow0);
      mag_conv_ukernel_sweep(mbt, nct, kct, ap, bp, cc, ldc);
    }
    (*store_c)(rb + ((n*g->cout + grp*coutG + m0)*Osp + n0)*el, Osp, cc, ldc, mbt, nct);
  }
  mag_scratch_arena_reset(&mag_tls_arena, mark);
  return MAG_OK;
}

static MAG_HOTPROC mag_status_t mag_conv_gemm_wgrad(mag_error_t *err, const mag_kernel_payload_t *payload, mag_dtype_t dtype, const mag_conv_geom_t *g, void *pr, const void *px, const void *pdy) {
  mag_i64_t el = (mag_i64_t)mag_type_trait(dtype)->size;
  mag_i64_t cinG = g->cin/g->groups, coutG = g->cout/g->groups;
  mag_i64_t Kd = g->k[0], Kh = g->k[1], Kw = g->k[2];
  mag_i64_t Kvol = Kd*Kh*Kw;
  mag_i64_t Isp = g->big[0]*g->big[1]*g->big[2];
  mag_i64_t Osp = g->small[0]*g->small[1]*g->small[2];
  mag_i64_t Kcol = cinG*Kvol;
  mag_i64_t M = coutG, N = Kcol, K = g->N*Osp;
  mag_i64_t batch = g->groups;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t mt, nt;
  mag_gemm_pick_tiles(tc, batch, M, N, K, el, true, &mt, &nt);
  mag_i64_t tiles_m = (M + mt-1)/mt;
  mag_i64_t tiles_n = (N + nt-1)/nt;
  mag_i64_t tiles_per_batch = tiles_m*tiles_n;
  mag_i64_t total = batch*tiles_per_batch;
  mag_i64_t KC = mag_vmin((mag_i64_t)MAG_GEMM_KC, K);
  mag_i64_t apad = mag_gemm_round_up(mt, MAG_GEMM_MR);
  mag_i64_t ldc_max = mag_gemm_round_up(nt, MAG_GEMM_NR);
  size_t ap_nb = mag_gemm_align_up((size_t)(apad*KC)*sizeof(mag_f32_t));
  size_t bp_nb = mag_gemm_align_up((size_t)(ldc_max*KC)*sizeof(mag_f32_t));
  size_t cc_nb = mag_gemm_align_up((size_t)(apad*ldc_max)*sizeof(mag_f32_t));
  size_t ktab_nb = mag_gemm_align_up((size_t)KC*sizeof(mag_i32_t));
  size_t ctab_nb = mag_gemm_align_up((size_t)ldc_max*sizeof(mag_i32_t));
  size_t mark = mag_scratch_arena_mark(&mag_tls_arena);
  mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, ap_nb + bp_nb + cc_nb + 7*ktab_nb + 4*ctab_nb);
  if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "conv_wgrad: failed to allocate gemm scratch.");
  mag_f32_t *ap = (mag_f32_t *)blk;
  mag_f32_t *bp = (mag_f32_t *)(blk + ap_nb);
  mag_f32_t *cc = (mag_f32_t *)(blk + ap_nb + bp_nb);
  mag_u8_t *tp = blk + ap_nb + bp_nb + cc_nb;
  mag_conv_runs_t runs;
  runs.k0 = (mag_i32_t *)tp; tp += ktab_nb;
  runs.len = (mag_i32_t *)tp; tp += ktab_nb;
  runs.img = (mag_i32_t *)tp; tp += ktab_nb;
  runs.sp = (mag_i32_t *)tp; tp += ktab_nb;
  runs.od0 = (mag_i32_t *)tp; tp += ktab_nb;
  runs.oh0 = (mag_i32_t *)tp; tp += ktab_nb;
  runs.ow0 = (mag_i32_t *)tp; tp += ktab_nb;
  mag_i32_t *ccig = (mag_i32_t *)tp; tp += ctab_nb;
  mag_i32_t *ckdd = (mag_i32_t *)tp; tp += ctab_nb;
  mag_i32_t *ckhd = (mag_i32_t *)tp; tp += ctab_nb;
  mag_i32_t *ckwd = (mag_i32_t *)tp;
  mag_conv_wgrad_pack_a_t *pack_a = mag_conv_lut_wgrad_pack_a[dtype];
  mag_conv_wgrad_pack_b_t *pack_b = mag_conv_lut_wgrad_pack_b[dtype];
  mag_gemm_store_c_t *store_c = mag_gemm_lut_store_c[dtype];
  const mag_u8_t *xb = px;
  const mag_u8_t *dyb = pdy;
  mag_u8_t *rb = pr;
  for (mag_i64_t t=payload->thread_idx; t < total; t = tc + mag_tile_sched_acquire_next(payload->tile_sched)) {
    mag_i64_t grp = t/tiles_per_batch;
    mag_i64_t rem = t%tiles_per_batch;
    mag_i64_t jc = rem/tiles_m;
    mag_i64_t ic = rem%tiles_m;
    mag_i64_t m0 = ic*mt, m1 = mag_vmin(M, m0+mt);
    mag_i64_t n0 = jc*nt, n1 = mag_vmin(N, n0+nt);
    mag_i64_t mbt = m1-m0, nct = n1-n0;
    mag_i64_t ldc = mag_gemm_round_up(nct, MAG_GEMM_NR);
    mag_i64_t mpad = mag_gemm_round_up(mbt, MAG_GEMM_MR);
    for (mag_i64_t c=0; c < nct; ++c) {
      mag_i64_t cig, kd, kh, kw;
      mag_conv_kcol_decode(n0+c, Kd, Kh, Kw, &cig, &kd, &kh, &kw);
      ccig[c] = (mag_i32_t)cig;
      ckdd[c] = (mag_i32_t)(kd*g->d[0]);
      ckhd[c] = (mag_i32_t)(kh*g->d[1]);
      ckwd[c] = (mag_i32_t)(kw*g->d[2]);
    }
    memset(cc, 0, (size_t)(mpad*ldc)*sizeof(mag_f32_t));
    const mag_u8_t *xg = xb + grp*cinG*Isp*el;
    const mag_u8_t *dyg = dyb + grp*coutG*Osp*el;
    for (mag_i64_t pc=0; pc < K; pc += KC) {
      mag_i64_t kct = mag_vmin(KC, K-pc);
      mag_conv_runs_build(&runs, g, Osp, pc, kct);
      (*pack_a)(ap, dyg, mbt, kct, g->cout, Osp, m0, &runs);
      (*pack_b)(bp, xg, g, kct, nct, g->cin, &runs, ccig, ckdd, ckhd, ckwd);
      mag_conv_ukernel_sweep(mbt, nct, kct, ap, bp, cc, ldc);
    }
    (*store_c)(rb + ((grp*coutG + m0)*Kcol + n0)*el, Kcol, cc, ldc, mbt, nct);
  }
  mag_scratch_arena_reset(&mag_tls_arena, mark);
  return MAG_OK;
}

static MAG_HOTPROC mag_status_t mag_conv_gemm_transpose(mag_error_t *err, const mag_kernel_payload_t *payload, mag_dtype_t dtype, const mag_conv_geom_t *g, void *pr, const void *px, const void *pw, const void *pb) {
  mag_i64_t el = (mag_i64_t)mag_type_trait(dtype)->size;
  mag_i64_t cinG = g->cin/g->groups, coutG = g->cout/g->groups;
  mag_i64_t Kd = g->k[0], Kh = g->k[1], Kw = g->k[2];
  mag_i64_t Kvol = Kd*Kh*Kw;
  mag_i64_t Od = g->big[0], Oh = g->big[1], Ow = g->big[2];
  mag_i64_t Isp = g->small[0]*g->small[1]*g->small[2];
  mag_i64_t Osp = Od*Oh*Ow;
  mag_i64_t N = Isp, K = cinG;
  mag_i64_t batch = g->N*g->groups;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t cpt = mag_vmax((mag_i64_t)1, mag_vmin((mag_i64_t)MAG_GEMM_MC/Kvol, coutG));
  mag_i64_t want = (coutG*batch + 4*tc-1)/(4*tc);
  if (tc > 1 && want < cpt) cpt = mag_vmax((mag_i64_t)1, want);
  mag_i64_t cblocks = (coutG + cpt-1)/cpt;
  mag_i64_t total = batch*cblocks;
  mag_i64_t mt = cpt*Kvol;
  mag_i64_t nt = mag_vmin((mag_i64_t)MAG_GEMM_NC, mag_gemm_round_up(N, MAG_GEMM_NR));
  mag_i64_t KC = mag_vmin((mag_i64_t)MAG_GEMM_KC, K);
  mag_i64_t apad = mag_gemm_round_up(mt, MAG_GEMM_MR);
  mag_i64_t ldc_max = mag_gemm_round_up(nt, MAG_GEMM_NR);
  size_t ap_nb = mag_gemm_align_up((size_t)(apad*KC)*sizeof(mag_f32_t));
  size_t bp_nb = mag_gemm_align_up((size_t)(ldc_max*KC)*sizeof(mag_f32_t));
  size_t cc_nb = mag_gemm_align_up((size_t)(apad*ldc_max)*sizeof(mag_f32_t));
  size_t acc_nb = mag_gemm_align_up((size_t)(cpt*Osp)*sizeof(mag_f32_t));
  size_t tab_nb = mag_gemm_align_up((size_t)ldc_max*sizeof(mag_i32_t));
  size_t mark = mag_scratch_arena_mark(&mag_tls_arena);
  mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, ap_nb + bp_nb + cc_nb + acc_nb + 3*tab_nb);
  if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "conv_transpose: failed to allocate gemm scratch.");
  mag_f32_t *ap = (mag_f32_t *)blk;
  mag_f32_t *bp = (mag_f32_t *)(blk + ap_nb);
  mag_f32_t *cc = (mag_f32_t *)(blk + ap_nb + bp_nb);
  mag_f32_t *acc = (mag_f32_t *)(blk + ap_nb + bp_nb + cc_nb);
  mag_i32_t *id0 = (mag_i32_t *)(blk + ap_nb + bp_nb + cc_nb + acc_nb);
  mag_i32_t *ih0 = (mag_i32_t *)((mag_u8_t *)id0 + tab_nb);
  mag_i32_t *iw0 = (mag_i32_t *)((mag_u8_t *)ih0 + tab_nb);
  mag_gemm_pack_a_t *pack_a = mag_gemm_lut_pack_a[dtype];
  mag_gemm_pack_b_t *pack_b = mag_gemm_lut_pack_b[dtype];
  mag_gemm_store_c_t *store_c = mag_gemm_lut_store_c[dtype];
  mag_conv_ld_t *ld = mag_conv_lut_ld[dtype];
  const mag_u8_t *xb = px;
  const mag_u8_t *wb = pw;
  mag_u8_t *rb = pr;
  mag_i64_t sx1 = coutG*Kvol;
  for (mag_i64_t t=payload->thread_idx; t < total; t = tc + mag_tile_sched_acquire_next(payload->tile_sched)) {
    mag_i64_t b = t/cblocks;
    mag_i64_t cb = t%cblocks;
    mag_i64_t n = b/g->groups;
    mag_i64_t grp = b%g->groups;
    mag_i64_t co0 = cb*cpt;
    mag_i64_t cpt_t = mag_vmin(cpt, coutG-co0);
    mag_i64_t mbt = cpt_t*Kvol;
    mag_i64_t mpad = mag_gemm_round_up(mbt, MAG_GEMM_MR);
    for (mag_i64_t c=0; c < cpt_t; ++c) {
      mag_f32_t bias = pb ? (*ld)(pb, grp*coutG + co0 + c) : 0.f;
      mag_f32_t *plane = acc + c*Osp;
      for (mag_i64_t i=0; i < Osp; ++i) plane[i] = bias;
    }
    const mag_u8_t *wg = wb + ((grp*cinG)*coutG + co0)*Kvol*el;
    const mag_u8_t *xg = xb + (n*g->cin + grp*cinG)*Isp*el;
    for (mag_i64_t n0=0; n0 < N; n0 += nt) {
      mag_i64_t n1 = mag_vmin(N, n0+nt);
      mag_i64_t nct = n1-n0;
      mag_i64_t ldc = mag_gemm_round_up(nct, MAG_GEMM_NR);
      mag_conv_col_table(g, g->small, n0, nct, id0, ih0, iw0);
      memset(cc, 0, (size_t)(mpad*ldc)*sizeof(mag_f32_t));
      for (mag_i64_t pc=0; pc < K; pc += KC) {
        mag_i64_t kct = mag_vmin(KC, K-pc);
        (*pack_a)(ap, wg + pc*sx1*el, mbt, kct, 1, sx1);
        (*pack_b)(bp, xg + (pc*Isp + n0)*el, kct, nct, Isp, 1);
        mag_conv_ukernel_sweep(mbt, nct, kct, ap, bp, cc, ldc);
      }
      for (mag_i64_t i=0; i < mbt; ++i) {
        mag_i64_t c = i/Kvol;
        mag_i64_t kk = i%Kvol;
        mag_i64_t kw = kk%Kw; kk /= Kw;
        mag_i64_t kh = kk%Kh; kk /= Kh;
        mag_i64_t kd = kk;
        mag_i64_t kdd = kd*g->d[0], khd = kh*g->d[1], kwd = kw*g->d[2];
        mag_f32_t *plane = acc + c*Osp;
        const mag_f32_t *src = cc + i*ldc;
        for (mag_i64_t j=0; j < nct; ++j) {
          mag_i64_t od = id0[j]+kdd, oh = ih0[j]+khd, ow = iw0[j]+kwd;
          if ((mag_u64_t)od >= (mag_u64_t)Od || (mag_u64_t)oh >= (mag_u64_t)Oh || (mag_u64_t)ow >= (mag_u64_t)Ow) continue;
          plane[(od*Oh + oh)*Ow + ow] += src[j];
        }
      }
    }
    (*store_c)(rb + (n*g->cout + grp*coutG + co0)*Osp*el, Osp, acc, Osp, cpt_t, Osp);
  }
  mag_scratch_arena_reset(&mag_tls_arena, mark);
  return MAG_OK;
}


#ifndef MAG_CONV_ACCEL_SCRATCH_BYTES
  #define MAG_CONV_ACCEL_SCRATCH_BYTES (8<<20)
#endif
#ifndef MAG_CONV_ACCEL_MIN_FLOPS
  #define MAG_CONV_ACCEL_MIN_FLOPS (1<<22)
#endif

static MAG_HOTPROC void mag_conv_im2col_rows_f32(mag_f32_t *restrict dst, mag_i64_t ld, const mag_f32_t *xg, const mag_conv_geom_t *g, mag_i64_t k0, mag_i64_t k1, mag_i64_t n0, mag_i64_t nct, const mag_i32_t *od0, const mag_i32_t *oh0, const mag_i32_t *ow0) {
  mag_i64_t Id = g->big[0], Ih = g->big[1], Iw = g->big[2];
  mag_i64_t Kd = g->k[0], Kh = g->k[1], Kw = g->k[2];
  mag_i64_t Isp = Id*Ih*Iw;
  mag_i64_t Ow = g->small[2];
  mag_i64_t s2 = g->s[2];
  mag_i64_t cig, kd, kh, kw;
  mag_conv_kcol_decode(k0, Kd, Kh, Kw, &cig, &kd, &kh, &kw);
  for (mag_i64_t k=k0; k < k1; ++k) {
    const mag_f32_t *xplane = xg + cig*Isp;
    mag_i64_t kdd = kd*g->d[0], khd = kh*g->d[1], kwd = kw*g->d[2];
    mag_f32_t *row = dst + (k-k0)*ld;
    mag_i64_t c = 0;
    while (c < nct) {
      mag_i64_t ow = (n0+c)%Ow;
      mag_i64_t len = mag_vmin(Ow-ow, nct-c);
      mag_i64_t id = od0[c]+kdd, ih = oh0[c]+khd;
      if ((mag_u64_t)id >= (mag_u64_t)Id || (mag_u64_t)ih >= (mag_u64_t)Ih) {
        memset(row+c, 0, (size_t)len*sizeof(mag_f32_t));
      } else {
        const mag_f32_t *xrow = xplane + (id*Ih + ih)*Iw;
        mag_i64_t iw0 = ow0[c]+kwd;
        mag_i64_t lo, hi;
        mag_conv_clip_range(iw0, s2, len, Iw, &lo, &hi);
        if (lo > 0) memset(row+c, 0, (size_t)lo*sizeof(mag_f32_t));
        if (s2 == 1) {
          if (hi > lo) memcpy(row+c+lo, xrow+iw0+lo, (size_t)(hi-lo)*sizeof(mag_f32_t));
        } else {
          for (mag_i64_t j=lo; j < hi; ++j) row[c+j] = xrow[iw0 + j*s2];
        }
        if (len > hi) memset(row+c+hi, 0, (size_t)(len-hi)*sizeof(mag_f32_t));
      }
      c += len;
    }
    mag_conv_kcol_next(Kd, Kh, Kw, &cig, &kd, &kh, &kw);
  }
}

static MAG_HOTPROC void mag_conv_col2im_rows_f32(mag_f32_t *restrict plane, mag_i64_t Osp, const mag_f32_t *cols, mag_i64_t ld, const mag_conv_geom_t *g, mag_i64_t mbt, const mag_i32_t *id0, const mag_i32_t *ih0, const mag_i32_t *iw0) {
  mag_i64_t Od = g->big[0], Oh = g->big[1], Ow = g->big[2];
  mag_i64_t Kd = g->k[0], Kh = g->k[1], Kw = g->k[2];
  mag_i64_t Kvol = Kd*Kh*Kw;
  mag_i64_t Isp = g->small[0]*g->small[1]*g->small[2];
  mag_i64_t Iw = g->small[2];
  mag_i64_t s2 = g->s[2];
  for (mag_i64_t i=0; i < mbt; ++i) {
    mag_i64_t c = i/Kvol;
    mag_i64_t kk = i%Kvol;
    mag_i64_t kw = kk%Kw; kk /= Kw;
    mag_i64_t kh = kk%Kh; kk /= Kh;
    mag_i64_t kd = kk;
    mag_i64_t kdd = kd*g->d[0], khd = kh*g->d[1], kwd = kw*g->d[2];
    mag_f32_t *out = plane + c*Osp;
    const mag_f32_t *src = cols + i*ld;
    mag_i64_t j = 0;
    while (j < Isp) {
      mag_i64_t iw = j%Iw;
      mag_i64_t len = mag_vmin(Iw-iw, Isp-j);
      mag_i64_t od = id0[j]+kdd, oh = ih0[j]+khd;
      if ((mag_u64_t)od < (mag_u64_t)Od && (mag_u64_t)oh < (mag_u64_t)Oh) {
        mag_f32_t *orow = out + (od*Oh + oh)*Ow;
        mag_i64_t ow0 = iw0[j]+kwd;
        mag_i64_t lo, hi;
        mag_conv_clip_range(ow0, s2, len, Ow, &lo, &hi);
        if (s2 == 1) for (mag_i64_t jj=lo; jj < hi; ++jj) orow[ow0+jj] += src[j+jj];
        else for (mag_i64_t jj=lo; jj < hi; ++jj) orow[ow0+jj*s2] += src[j+jj];
      }
      j += len;
    }
  }
}

static MAG_HOTPROC mag_status_t mag_conv_accel_forward(mag_error_t *err, const mag_kernel_payload_t *payload, const mag_conv_geom_t *g, mag_f32_t *pr, const mag_f32_t *px, const mag_f32_t *pw, const mag_f32_t *pb) {
  mag_i64_t cinG = g->cin/g->groups, coutG = g->cout/g->groups;
  mag_i64_t Isp = g->big[0]*g->big[1]*g->big[2];
  mag_i64_t Osp = g->small[0]*g->small[1]*g->small[2];
  mag_i64_t Kcol = cinG*g->k[0]*g->k[1]*g->k[2];
  mag_i64_t batch = g->N*g->groups;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t nt = mag_vmax((mag_i64_t)64, mag_vmin(Osp, (mag_i64_t)(MAG_CONV_ACCEL_SCRATCH_BYTES/((size_t)Kcol*sizeof(mag_f32_t)))));
  mag_i64_t nblocks = (Osp + nt-1)/nt;
  if (tc > 1 && batch*nblocks < tc) {
    nblocks = mag_vmin(Osp, (tc + batch-1)/batch);
    nt = (Osp + nblocks-1)/nblocks;
    nblocks = (Osp + nt-1)/nt;
  }
  mag_i64_t total = batch*nblocks;
  size_t col_nb = mag_gemm_align_up((size_t)(Kcol*nt)*sizeof(mag_f32_t));
  size_t tab_nb = mag_gemm_align_up((size_t)nt*sizeof(mag_i32_t));
  size_t mark = mag_scratch_arena_mark(&mag_tls_arena);
  mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, col_nb + 3*tab_nb);
  if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "conv: failed to allocate im2col scratch.");
  mag_f32_t *col = (mag_f32_t *)blk;
  mag_i32_t *od0 = (mag_i32_t *)(blk + col_nb);
  mag_i32_t *oh0 = (mag_i32_t *)((mag_u8_t *)od0 + tab_nb);
  mag_i32_t *ow0 = (mag_i32_t *)((mag_u8_t *)oh0 + tab_nb);
  for (mag_i64_t t=payload->thread_idx; t < total; t = tc + mag_tile_sched_acquire_next(payload->tile_sched)) {
    mag_i64_t b = t/nblocks;
    mag_i64_t jc = t%nblocks;
    mag_i64_t n = b/g->groups;
    mag_i64_t grp = b%g->groups;
    mag_i64_t n0 = jc*nt;
    mag_i64_t nct = mag_vmin(nt, Osp-n0);
    mag_conv_col_table(g, g->small, n0, nct, od0, oh0, ow0);
    const mag_f32_t *xg = px + (n*g->cin + grp*cinG)*Isp;
    mag_conv_im2col_rows_f32(col, nct, xg, g, 0, Kcol, n0, nct, od0, oh0, ow0);
    mag_f32_t *C = pr + (n*g->cout + grp*coutG)*Osp + n0;
    mag_f32_t beta = 0.f;
    if (pb) {
      for (mag_i64_t i=0; i < coutG; ++i) {
        mag_f32_t bias = pb[grp*coutG + i];
        mag_f32_t *row = C + i*Osp;
        for (mag_i64_t j=0; j < nct; ++j) row[j] = bias;
      }
      beta = 1.f;
    }
    mag_accel_sgemm_ex(false, false, coutG, nct, Kcol, 1.f, pw + grp*coutG*Kcol, Kcol, col, nct, beta, C, Osp);
  }
  mag_scratch_arena_reset(&mag_tls_arena, mark);
  return MAG_OK;
}

static MAG_HOTPROC mag_status_t mag_conv_accel_wgrad(mag_error_t *err, const mag_kernel_payload_t *payload, const mag_conv_geom_t *g, mag_f32_t *pr, const mag_f32_t *px, const mag_f32_t *pdy) {
  mag_i64_t cinG = g->cin/g->groups, coutG = g->cout/g->groups;
  mag_i64_t Isp = g->big[0]*g->big[1]*g->big[2];
  mag_i64_t Osp = g->small[0]*g->small[1]*g->small[2];
  mag_i64_t Kcol = cinG*g->k[0]*g->k[1]*g->k[2];
  mag_i64_t tc = payload->thread_num;
  mag_i64_t nblocks = tc > 1 ? mag_vmin(Kcol, mag_vmax((mag_i64_t)1, (2*tc + g->groups-1)/g->groups)) : 1;
  mag_i64_t nt = (Kcol + nblocks-1)/nblocks;
  mag_i64_t max_nt = mag_vmax((mag_i64_t)1, (mag_i64_t)(MAG_CONV_ACCEL_SCRATCH_BYTES/((size_t)Osp*sizeof(mag_f32_t))));
  nt = mag_vmin(nt, max_nt);
  nblocks = (Kcol + nt-1)/nt;
  mag_i64_t total = g->groups*nblocks;
  size_t col_nb = mag_gemm_align_up((size_t)(nt*Osp)*sizeof(mag_f32_t));
  size_t tab_nb = mag_gemm_align_up((size_t)Osp*sizeof(mag_i32_t));
  size_t mark = mag_scratch_arena_mark(&mag_tls_arena);
  mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, col_nb + 3*tab_nb);
  if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "conv_wgrad: failed to allocate im2col scratch.");
  mag_f32_t *col = (mag_f32_t *)blk;
  mag_i32_t *od0 = (mag_i32_t *)(blk + col_nb);
  mag_i32_t *oh0 = (mag_i32_t *)((mag_u8_t *)od0 + tab_nb);
  mag_i32_t *ow0 = (mag_i32_t *)((mag_u8_t *)oh0 + tab_nb);
  mag_conv_col_table(g, g->small, 0, Osp, od0, oh0, ow0);
  for (mag_i64_t t=payload->thread_idx; t < total; t = tc + mag_tile_sched_acquire_next(payload->tile_sched)) {
    mag_i64_t grp = t/nblocks;
    mag_i64_t k0 = (t%nblocks)*nt;
    mag_i64_t k1 = mag_vmin(Kcol, k0+nt);
    mag_i64_t kn = k1-k0;
    mag_f32_t *C = pr + (grp*coutG)*Kcol + k0;
    for (mag_i64_t n=0; n < g->N; ++n) {
      const mag_f32_t *xg = px + (n*g->cin + grp*cinG)*Isp;
      const mag_f32_t *dy = pdy + (n*g->cout + grp*coutG)*Osp;
      mag_conv_im2col_rows_f32(col, Osp, xg, g, k0, k1, 0, Osp, od0, oh0, ow0);
      mag_accel_sgemm_ex(false, true, coutG, kn, Osp, 1.f, dy, Osp, col, Osp, n ? 1.f : 0.f, C, Kcol);
    }
  }
  mag_scratch_arena_reset(&mag_tls_arena, mark);
  return MAG_OK;
}

static MAG_HOTPROC mag_status_t mag_conv_accel_transpose(mag_error_t *err, const mag_kernel_payload_t *payload, const mag_conv_geom_t *g, mag_f32_t *pr, const mag_f32_t *px, const mag_f32_t *pw, const mag_f32_t *pb) {
  mag_i64_t cinG = g->cin/g->groups, coutG = g->cout/g->groups;
  mag_i64_t Kvol = g->k[0]*g->k[1]*g->k[2];
  mag_i64_t Isp = g->small[0]*g->small[1]*g->small[2];
  mag_i64_t Osp = g->big[0]*g->big[1]*g->big[2];
  mag_i64_t batch = g->N*g->groups;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t cpt = mag_vmax((mag_i64_t)1, mag_vmin((mag_i64_t)(MAG_CONV_ACCEL_SCRATCH_BYTES/((size_t)(Kvol*Isp)*sizeof(mag_f32_t))), coutG));
  mag_i64_t want = (coutG*batch + 2*tc-1)/(2*tc);
  if (tc > 1 && want < cpt) cpt = mag_vmax((mag_i64_t)1, want);
  mag_i64_t cblocks = (coutG + cpt-1)/cpt;
  mag_i64_t total = batch*cblocks;
  mag_i64_t sx1 = coutG*Kvol;
  size_t col_nb = mag_gemm_align_up((size_t)(cpt*Kvol*Isp)*sizeof(mag_f32_t));
  size_t tab_nb = mag_gemm_align_up((size_t)Isp*sizeof(mag_i32_t));
  size_t mark = mag_scratch_arena_mark(&mag_tls_arena);
  mag_u8_t *blk = mag_scratch_arena_alloc(&mag_tls_arena, col_nb + 3*tab_nb);
  if (mag_unlikely(!blk)) return mag_set_error(err, MAG_ERR_OOM, "conv_transpose: failed to allocate col2im scratch.");
  mag_f32_t *cols = (mag_f32_t *)blk;
  mag_i32_t *id0 = (mag_i32_t *)(blk + col_nb);
  mag_i32_t *ih0 = (mag_i32_t *)((mag_u8_t *)id0 + tab_nb);
  mag_i32_t *iw0 = (mag_i32_t *)((mag_u8_t *)ih0 + tab_nb);
  mag_conv_col_table(g, g->small, 0, Isp, id0, ih0, iw0);
  for (mag_i64_t t=payload->thread_idx; t < total; t = tc + mag_tile_sched_acquire_next(payload->tile_sched)) {
    mag_i64_t b = t/cblocks;
    mag_i64_t cb = t%cblocks;
    mag_i64_t n = b/g->groups;
    mag_i64_t grp = b%g->groups;
    mag_i64_t co0 = cb*cpt;
    mag_i64_t cpt_t = mag_vmin(cpt, coutG-co0);
    mag_i64_t mbt = cpt_t*Kvol;
    const mag_f32_t *wg = pw + ((grp*cinG)*coutG + co0)*Kvol;
    const mag_f32_t *xg = px + (n*g->cin + grp*cinG)*Isp;
    mag_accel_sgemm_ex(true, false, mbt, Isp, cinG, 1.f, wg, sx1, xg, Isp, 0.f, cols, Isp);
    mag_f32_t *plane = pr + (n*g->cout + grp*coutG + co0)*Osp;
    for (mag_i64_t c=0; c < cpt_t; ++c) {
      mag_f32_t bias = pb ? pb[grp*coutG + co0 + c] : 0.f;
      mag_f32_t *out = plane + c*Osp;
      for (mag_i64_t i=0; i < Osp; ++i) out[i] = bias;
    }
    mag_conv_col2im_rows_f32(plane, Osp, cols, Isp, g, mbt, id0, ih0, iw0);
  }
  mag_scratch_arena_reset(&mag_tls_arena, mark);
  return MAG_OK;
}

static MAG_AINLINE bool mag_conv_use_accel(mag_dtype_t dtype, mag_i64_t M, mag_i64_t N, mag_i64_t K, mag_i64_t batch) {
  if (dtype != MAG_DTYPE_FLOAT32 || !mag_accel_sgemm_available()) return false;
  return 2.0*(mag_f64_t)M*(mag_f64_t)N*(mag_f64_t)K*(mag_f64_t)batch >= (mag_f64_t)MAG_CONV_ACCEL_MIN_FLOPS;
}

#define mag_gen_stub_conv_entry(TF) \
  static mag_status_t MAG_HOTPROC mag_conv_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *w = payload->cmd->in[1]; \
    const mag_tensor_t *b = payload->cmd->num_in > 2 ? payload->cmd->in[2] : NULL; \
    if (mag_unlikely(r->meta.numel == 0)) return MAG_OK; \
    mag_conv_geom_t g; \
    mag_conv_geom_init(&g, payload->cmd->params, x->meta.coords.shape+2, r->meta.coords.shape+2, w->meta.coords.shape+2); \
    g.N = x->meta.coords.shape[0]; \
    g.cin = x->meta.coords.shape[1]; \
    g.cout = r->meta.coords.shape[1]; \
    mag_i64_t coutG = g.cout/g.groups; \
    mag_i64_t Kcol = g.cin/g.groups*g.k[0]*g.k[1]*g.k[2]; \
    if (coutG < MAG_CONV_GEMM_MIN_M || Kcol < MAG_CONV_GEMM_MIN_K) return mag_conv_direct_##TF(err, payload); \
    if (mag_conv_use_accel(r->meta.dtype, coutG, g.small[0]*g.small[1]*g.small[2], Kcol, g.N*g.groups)) \
      return mag_conv_accel_forward(err, payload, &g, (mag_f32_t *)mag_tensor_data_ptr_mut(r), (const mag_f32_t *)mag_tensor_data_ptr(x), (const mag_f32_t *)mag_tensor_data_ptr(w), b ? (const mag_f32_t *)mag_tensor_data_ptr(b) : NULL); \
    return mag_conv_gemm_forward(err, payload, r->meta.dtype, &g, (void *)mag_tensor_data_ptr_mut(r), (const void *)mag_tensor_data_ptr(x), (const void *)mag_tensor_data_ptr(w), b ? (const void *)mag_tensor_data_ptr(b) : NULL); \
  } \
  static mag_status_t MAG_HOTPROC mag_conv_transpose_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *x = payload->cmd->in[0]; \
    const mag_tensor_t *w = payload->cmd->in[1]; \
    const mag_tensor_t *b = payload->cmd->num_in > 2 ? payload->cmd->in[2] : NULL; \
    if (mag_unlikely(r->meta.numel == 0)) return MAG_OK; \
    mag_conv_geom_t g; \
    mag_conv_geom_init(&g, payload->cmd->params, r->meta.coords.shape+2, x->meta.coords.shape+2, w->meta.coords.shape+2); \
    g.N = x->meta.coords.shape[0]; \
    g.cin = x->meta.coords.shape[1]; \
    g.cout = r->meta.coords.shape[1]; \
    mag_i64_t cinG = g.cin/g.groups; \
    mag_i64_t M = g.cout/g.groups*g.k[0]*g.k[1]*g.k[2]; \
    if (cinG < MAG_CONV_GEMM_MIN_K || M < MAG_CONV_GEMM_MIN_M) return mag_conv_transpose_direct_##TF(err, payload); \
    if (mag_conv_use_accel(r->meta.dtype, M, g.small[0]*g.small[1]*g.small[2], cinG, g.N*g.groups)) \
      return mag_conv_accel_transpose(err, payload, &g, (mag_f32_t *)mag_tensor_data_ptr_mut(r), (const mag_f32_t *)mag_tensor_data_ptr(x), (const mag_f32_t *)mag_tensor_data_ptr(w), b ? (const mag_f32_t *)mag_tensor_data_ptr(b) : NULL); \
    return mag_conv_gemm_transpose(err, payload, r->meta.dtype, &g, (void *)mag_tensor_data_ptr_mut(r), (const void *)mag_tensor_data_ptr(x), (const void *)mag_tensor_data_ptr(w), b ? (const void *)mag_tensor_data_ptr(b) : NULL); \
  } \
  static mag_status_t MAG_HOTPROC mag_conv_wgrad_##TF(mag_error_t *err, const mag_kernel_payload_t *payload) { \
    mag_tensor_t *r = payload->cmd->out[0]; \
    const mag_tensor_t *a = payload->cmd->in[0]; \
    const mag_tensor_t *bt = payload->cmd->in[1]; \
    if (mag_unlikely(r->meta.numel == 0)) return MAG_OK; \
    mag_conv_geom_t g; \
    mag_conv_geom_init(&g, payload->cmd->params, a->meta.coords.shape+2, bt->meta.coords.shape+2, r->meta.coords.shape+2); \
    g.N = a->meta.coords.shape[0]; \
    g.cin = a->meta.coords.shape[1]; \
    g.cout = bt->meta.coords.shape[1]; \
    mag_i64_t coutG = g.cout/g.groups; \
    mag_i64_t Kcol = g.cin/g.groups*g.k[0]*g.k[1]*g.k[2]; \
    if (coutG < MAG_CONV_GEMM_MIN_M || Kcol < MAG_CONV_GEMM_MIN_K) return mag_conv_wgrad_direct_##TF(err, payload); \
    if (mag_conv_use_accel(r->meta.dtype, coutG, Kcol, g.small[0]*g.small[1]*g.small[2], g.N*g.groups)) \
      return mag_conv_accel_wgrad(err, payload, &g, (mag_f32_t *)mag_tensor_data_ptr_mut(r), (const mag_f32_t *)mag_tensor_data_ptr(a), (const mag_f32_t *)mag_tensor_data_ptr(bt)); \
    return mag_conv_gemm_wgrad(err, payload, r->meta.dtype, &g, (void *)mag_tensor_data_ptr_mut(r), (const void *)mag_tensor_data_ptr(a), (const void *)mag_tensor_data_ptr(bt)); \
  }

MAG_DTYPES_FLOAT(mag_gen_stub_conv_entry)

#undef mag_gen_stub_conv_entry
