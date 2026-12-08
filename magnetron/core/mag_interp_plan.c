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

#include "mag_interp_plan.h"
#include "mag_math.h"

typedef enum mag_interp_kind_t {
  MAG_INTERP_KIND_NEAREST,
  MAG_INTERP_KIND_NEAREST_EXACT,
  MAG_INTERP_KIND_LINEAR,
  MAG_INTERP_KIND_CUBIC,
  MAG_INTERP_KIND_AREA,
} mag_interp_kind_t;

bool mag_interp_mode_is_nearest(mag_interp_mode_t mode) {
  return mode == MAG_INTERP_MODE_NEAREST || mode == MAG_INTERP_MODE_NEAREST_EXACT;
}

static mag_interp_kind_t mag_interp_kind_of(mag_interp_mode_t mode) {
  switch (mode) {
    case MAG_INTERP_MODE_NEAREST: return MAG_INTERP_KIND_NEAREST;
    case MAG_INTERP_MODE_NEAREST_EXACT: return MAG_INTERP_KIND_NEAREST_EXACT;
    case MAG_INTERP_MODE_LINEAR:
    case MAG_INTERP_MODE_BILINEAR:
    case MAG_INTERP_MODE_TRILINEAR: return MAG_INTERP_KIND_LINEAR;
    case MAG_INTERP_MODE_BICUBIC: return MAG_INTERP_KIND_CUBIC;
    case MAG_INTERP_MODE_AREA: return MAG_INTERP_KIND_AREA;
    default: return MAG_INTERP_KIND_NEAREST;
  }
}

static mag_f32_t mag_interp_scale(mag_i64_t in, mag_i64_t out, mag_f64_t sf, bool align) {
  if (align) return out > 1 ? (mag_f32_t)(in-1)/(mag_f32_t)(out-1) : 0.f;
  return sf > 0.0 ? (mag_f32_t)(1.0/sf) : (mag_f32_t)in/(mag_f32_t)out;
}
static mag_f32_t mag_interp_source_index(mag_f32_t scale, mag_i64_t dst, bool align, bool cubic) {
  if (align) return scale*(mag_f32_t)dst;
  mag_f32_t src = scale*((mag_f32_t)dst + 0.5f) - 0.5f;
  return !cubic && src < 0.f ? 0.f : src;
}
static mag_f32_t mag_cubic_conv1(mag_f32_t x, mag_f32_t a) { return ((a + 2.f)*x - (a + 3.f))*x*x + 1.f; }
static mag_f32_t mag_cubic_conv2(mag_f32_t x, mag_f32_t a) { return ((a*x - 5.f*a)*x + 8.f*a)*x - 4.f*a; }
static mag_f32_t mag_aa_filter_linear(mag_f32_t x) { x = fabsf(x); return x < 1.f ? 1.f - x : 0.f; }
static mag_f32_t mag_aa_filter_cubic(mag_f32_t x) {
  mag_f32_t a = -0.5f;
  x = fabsf(x);
  if (x < 1.f) return ((a + 2.f)*x - (a + 3.f))*x*x + 1.f;
  if (x < 2.f) return (((x - 5.f)*x + 8.f)*x - 4.f)*a;
  return 0.f;
}

static bool mag_interp_axis_alloc(mag_interp_axis_t *ax, mag_i64_t in, mag_i64_t out, mag_i64_t max_taps, mag_interp_alloc_fn *alloc, void *ud) {
  ax->in = in;
  ax->out = out;
  ax->max_taps = max_taps;
  ax->ntaps = (*alloc)(ud, (size_t)out*sizeof(*ax->ntaps));
  ax->idx = (*alloc)(ud, (size_t)(out*max_taps)*sizeof(*ax->idx));
  ax->w = (*alloc)(ud, (size_t)(out*max_taps)*sizeof(*ax->w));
  return ax->ntaps && ax->idx && ax->w;
}

static bool mag_interp_axis_build_forward(
  mag_interp_axis_t *ax,
  mag_interp_kind_t kind,
  mag_i64_t in,
  mag_i64_t out,
  mag_f64_t scale_factor,
  bool align_corners,
  bool antialias,
  mag_interp_alloc_fn alloc,
  void *ud
) {
  mag_f32_t scale = mag_interp_scale(in, out, scale_factor, align_corners);
  mag_i64_t interp_size = kind == MAG_INTERP_KIND_CUBIC ? 4 : 2;
  mag_f32_t support = scale >= 1.f ? (mag_f32_t)interp_size*0.5f*scale : (mag_f32_t)interp_size*0.5f;
  mag_i64_t max_taps;
  switch (kind) {
    case MAG_INTERP_KIND_NEAREST:
    case MAG_INTERP_KIND_NEAREST_EXACT: max_taps = 1; break;
    case MAG_INTERP_KIND_LINEAR: max_taps = antialias ? ((mag_i64_t)ceilf(support)<<1) + 1 : 2; break;
    case MAG_INTERP_KIND_CUBIC: max_taps = antialias ? ((mag_i64_t)ceilf(support)<<1) + 1 : 4; break;
    case MAG_INTERP_KIND_AREA: max_taps = (in + out - 1)/out + 1; break;
    default: return false;
  }
  if (!mag_interp_axis_alloc(ax, in, out, max_taps, alloc, ud)) return false;
  for (mag_i64_t o=0; o < out; ++o) {
    mag_i64_t *idx = ax->idx + o*max_taps;
    mag_f32_t *w = ax->w + o*max_taps;
    mag_i64_t n = 0;
    switch (kind) {
      case MAG_INTERP_KIND_NEAREST: {
        mag_i64_t src;
        if (out == in) src = o;
        else if (out == in<<1) src = o>>1;
        else src = (mag_i64_t)floorf((mag_f32_t)o*scale);
        idx[0] = src < in-1 ? src : in-1;
        w[0] = 1.f;
        n = 1;
      } break;
      case MAG_INTERP_KIND_NEAREST_EXACT: {
        mag_i64_t src = (mag_i64_t)floorf(((mag_f32_t)o + 0.5f)*scale);
        idx[0] = src < in-1 ? src : in-1;
        w[0] = 1.f;
        n = 1;
      } break;
      case MAG_INTERP_KIND_LINEAR:
      case MAG_INTERP_KIND_CUBIC: {
        if (antialias) {
          mag_f32_t center = scale*((mag_f32_t)o + 0.5f);
          mag_f32_t invscale = scale >= 1.f ? 1.f/scale : 1.f;
          mag_i64_t xmin = (mag_i64_t)(center - support + 0.5f);
          if (xmin < 0) xmin = 0;
          mag_i64_t xmax = (mag_i64_t)(center + support + 0.5f);
          if (xmax > in) xmax = in;
          mag_i64_t xsize = xmax - xmin;
          if (xsize > max_taps) xsize = max_taps;
          mag_f32_t total = 0.f;
          for (mag_i64_t j=0; j < xsize; ++j) {
            mag_f32_t arg = ((mag_f32_t)(j + xmin) - center + 0.5f)*invscale;
            mag_f32_t wj = kind == MAG_INTERP_KIND_CUBIC ? mag_aa_filter_cubic(arg) : mag_aa_filter_linear(arg);
            idx[j] = xmin + j;
            w[j] = wj;
            total += wj;
          }
          if (total != 0.f)
            for (mag_i64_t j=0; j < xsize; ++j) w[j] /= total;
          n = xsize;
        } else if (kind == MAG_INTERP_KIND_LINEAR) {
          if (in == out) {
            idx[0] = o;
            w[0] = 1.f;
            n = 1;
          } else {
            mag_f32_t real = mag_interp_source_index(scale, o, align_corners, false);
            mag_i64_t i0 = (mag_i64_t)real;
            if (i0 > in-1) i0 = in-1;
            mag_f32_t l1 = real - (mag_f32_t)i0;
            l1 = l1 < 0.f ? 0.f : (l1 > 1.f ? 1.f : l1);
            mag_i64_t i1 = i0 + (i0 < in-1 ? 1 : 0);
            idx[0] = i0;
            w[0] = 1.f - l1;
            idx[1] = i1;
            w[1] = l1;
            n = 2;
          }
        } else {
          const mag_f32_t a = -0.75f;
          mag_f32_t real = mag_interp_source_index(scale, o, align_corners, true);
          mag_f32_t fx = floorf(real);
          mag_i64_t ix = (mag_i64_t)fx;
          mag_f32_t t = real - fx;
          mag_f32_t coeffs[4];
          coeffs[0] = mag_cubic_conv2(t + 1.f, a);
          coeffs[1] = mag_cubic_conv1(t, a);
          coeffs[2] = mag_cubic_conv1(1.f - t, a);
          coeffs[3] = mag_cubic_conv2(2.f - t, a);
          for (mag_i64_t k=0; k < 4; ++k) {
            idx[k] = mag_vclamp(ix - 1 + k, 0, in-1);
            w[k] = coeffs[k];
          }
          n = 4;
        }
      } break;
      case MAG_INTERP_KIND_AREA: {
        mag_i64_t start = o*in/out;
        mag_i64_t end = ((o+1)*in + out - 1)/out;
        mag_f32_t wv = 1.f/(mag_f32_t)(end - start);
        for (mag_i64_t i=start; i < end; ++i) {
          idx[n] = i;
          w[n] = wv;
          ++n;
        }
      } break;
      default: return false;
    }
    ax->ntaps[o] = n;
  }
  return true;
}

static bool mag_interp_axis_transpose(mag_interp_axis_t *dst, const mag_interp_axis_t *src, mag_interp_alloc_fn alloc, void *ud) {
  mag_i64_t in = src->out;
  mag_i64_t out = src->in;
  mag_i64_t *counts = (*alloc)(ud, (size_t)out*sizeof(mag_i64_t));
  if (!counts) return false;
  for (mag_i64_t i=0; i < out; ++i) counts[i] = 0;
  for (mag_i64_t o=0; o < src->out; ++o)
    for (mag_i64_t k=0; k < src->ntaps[o]; ++k)
      ++counts[src->idx[o*src->max_taps + k]];
  mag_i64_t max_taps = 1;
  for (mag_i64_t i=0; i < out; ++i) if (counts[i] > max_taps) max_taps = counts[i];
  if (!mag_interp_axis_alloc(dst, in, out, max_taps, alloc, ud)) return false;
  for (mag_i64_t i=0; i < out; ++i) dst->ntaps[i] = 0;
  for (mag_i64_t o=0; o < src->out; ++o) {
    for (mag_i64_t k=0; k < src->ntaps[o]; ++k) {
      mag_i64_t i = src->idx[o*src->max_taps + k];
      mag_i64_t slot = dst->ntaps[i]++;
      dst->idx[i*max_taps + slot] = o;
      dst->w[i*max_taps + slot] = src->w[o*src->max_taps + k];
    }
  }
  return true;
}

bool mag_interp_plan_build(
  mag_interp_plan_t *plan,
  const mag_op_params_t *params,
  const mag_i64_t *small_shape,
  const mag_i64_t *big_shape,
  mag_i64_t rank,
  bool transposed,
  mag_interp_alloc_fn *alloc,
  void *ud
) {
  mag_i64_t spatial = rank-2;
  mag_i64_t off = 3-spatial;
  plan->planes = small_shape[0]*small_shape[1];
  mag_interp_kind_t kind = mag_interp_kind_of(params->interp.mode);
  for (mag_i64_t d=0; d < 3; ++d) {
    mag_i64_t in = 1;
    mag_i64_t out = 1;
    mag_f64_t sf = 0.0;
    mag_interp_kind_t kd = MAG_INTERP_KIND_NEAREST;
    bool aa = false;
    bool ac = false;
    if (d >= off) {
      mag_i64_t i = d - off;
      in = small_shape[2+i];
      out = big_shape[2+i];
      sf = params->interp.scale[i];
      kd = kind;
      aa = params->interp.antialias;
      ac = params->interp.align_corners;
    }
    mag_interp_axis_t fwd;
    if (!mag_interp_axis_build_forward(&fwd, kd, in, out, sf, ac, aa, alloc, ud)) return false;
    if (transposed) {
      if (!mag_interp_axis_transpose(&plan->axes[d], &fwd, alloc, ud)) return false;
    } else {
      plan->axes[d] = fwd;
    }
  }
  return true;
}
