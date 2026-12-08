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

#include "mag_cpu_vectorize_plan.h"

bool mag_unary_vectorization_plan_init(mag_unary_vectorization_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x) {
  p->flags = 0;
  mag_i64_t rank = r->meta.coords.rank;
  mag_i64_t xr = x->meta.coords.rank;
  if (xr > rank) return false;
  const mag_i64_t *rs = r->meta.coords.shape;
  const mag_i64_t *rt = r->meta.coords.strides;
  mag_i64_t xs[MAG_MAX_DIMS], xt[MAG_MAX_DIMS];
  mag_i64_t ax = rank - xr;
  for (mag_i64_t dim=0; dim < rank; ++dim) {
    xs[dim] = dim < ax ? 1 : x->meta.coords.shape[dim-ax];
    xt[dim] = dim < ax ? 0 : x->meta.coords.strides[dim-ax];
  }
  for (mag_i64_t dim = 0; dim < rank; ++dim)
    if (!(xs[dim] == rs[dim] || xs[dim] == 1))
      return false;
  p->flags = MAG_VAX_CX|MAG_VAX_FX;
  mag_i64_t inner = 1;
  mag_i64_t dim = rank-1;
  for (; dim >= 0; --dim) {
    if (rs[dim] == 1) continue;
    if (rt[dim] != inner) break;
    mag_vectorize_flags_t nf = p->flags;
    nf &= xs[dim] == 1 || xt[dim] == 0 ? ~MAG_VAX_FX : ~MAG_VAX_CX;
    if (xt[dim] != inner) nf &= ~MAG_VAX_FX;
    if (!(nf & (MAG_VAX_FX|MAG_VAX_CX))) break;
    p->flags = nf;
    inner *= rs[dim];
  }
  if (inner <= 1) return false;
  p->inner = inner;
  p->outer_rank = dim+1;
  for (mag_i64_t kax = 0; kax <= dim; ++kax) {
    p->shape[kax] = rs[kax];
    p->rstr[kax] = rs[kax] == 1 ? 0 : rt[kax];
    p->xstr[kax] = xs[kax] == 1 ? 0 : xt[kax];
  }
  return true;
}

void mag_unary_vectorization_plan_step(const mag_unary_vectorization_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *xb) {
  mag_i64_t ri=0, xi=0;
  for (mag_i64_t dim=p->outer_rank-1; dim >= 0; --dim) {
    mag_i64_t ax = o%p->shape[dim];
    o /= p->shape[dim];
    ri += ax*p->rstr[dim];
    xi += ax*p->xstr[dim];
  }
  *rb = ri;
  *xb = xi;
}

bool mag_binary_vectorization_plan_init(mag_binary_vectorization_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x, const mag_tensor_t *y) {
  mag_i64_t rank = r->meta.coords.rank;
  mag_i64_t xr = x->meta.coords.rank;
  mag_i64_t yr = y->meta.coords.rank;
  if (xr > rank || yr > rank) return false;
  const mag_i64_t *rs = r->meta.coords.shape;
  const mag_i64_t *rt = r->meta.coords.strides;
  mag_i64_t xs[MAG_MAX_DIMS], ys[MAG_MAX_DIMS];
  mag_i64_t xst[MAG_MAX_DIMS], yst[MAG_MAX_DIMS];
  mag_i64_t dx = rank - xr;
  mag_i64_t dy = rank - yr;
  for (mag_i64_t dim=0; dim < rank; ++dim) {
    xs[dim] = dim < dx ? 1 : x->meta.coords.shape[dim-dx];
    xst[dim] = dim < dx ? 0 : x->meta.coords.strides[dim-dx];
    ys[dim] = dim < dy ? 1 : y->meta.coords.shape[dim-dy];
    yst[dim] = dim < dy ? 0 : y->meta.coords.strides[dim-dy];
  }
  for (mag_i64_t dim=0; dim < rank; ++dim)
    if (!((xs[dim] == rs[dim] || xs[dim] == 1) && (ys[dim] == rs[dim] || ys[dim] == 1)))
      return false;
  mag_vectorize_flags_t flags = MAG_VAX_CX|MAG_VAX_CY|MAG_VAX_FX|MAG_VAX_FY;
  mag_i64_t inner = 1;
  mag_i64_t dim=rank-1;
  for (; dim >= 0; --dim) {
    if (rs[dim] == 1) continue;
    if (rt[dim] != inner) break;
    mag_vectorize_flags_t nf = flags;
    nf&=xs[dim] == 1 || xst[dim] == 0 ?~MAG_VAX_FX:~MAG_VAX_CX;
    nf&=ys[dim] == 1 || yst[dim] == 0 ?~MAG_VAX_FY:~MAG_VAX_CY;
    if (xst[dim] != inner) nf&=~MAG_VAX_FX;
    if (yst[dim] != inner) nf&=~MAG_VAX_FY;
    if (!(nf & (MAG_VAX_CX|MAG_VAX_FX)) || !(nf & (MAG_VAX_CY|MAG_VAX_FY))) break;
    flags = nf;
    inner *= rs[dim];
  }
  if (inner <= 1) return false;
  p->inner = inner;
  p->flags = flags;
  p->outer_rank = dim + 1;
  for (mag_i64_t kax=0; kax <= dim; ++kax) {
    p->shape[kax] = rs[kax];
    p->rstr[kax] = rs[kax] == 1 ? 0 : rt[kax];
    p->xstr[kax] = xs[kax] == 1 ? 0 : xst[kax];
    p->ystr[kax] = ys[kax] == 1 ? 0 : yst[kax];
  }
  return true;
}

void mag_binary_vectorization_plan_step(const mag_binary_vectorization_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *xb, mag_i64_t *yb) {
  mag_i64_t ri=0, xi=0, yi=0;
  for (mag_i64_t dim=p->outer_rank-1; dim >= 0; --dim) {
    mag_i64_t ax = o%p->shape[dim];
    o /= p->shape[dim];
    ri += ax*p->rstr[dim];
    xi += ax*p->xstr[dim];
    yi += ax*p->ystr[dim];
  }
  *rb = ri;
  *xb = xi;
  *yb = yi;
}

bool mag_ternary_vectorization_plan_init(mag_ternary_vectorization_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *x, const mag_tensor_t *y, const mag_tensor_t *z) {
  mag_i64_t rank = r->meta.coords.rank;
  const mag_tensor_t *ops[3] = {x, y, z};
  for (mag_i32_t k=0; k < 3; ++k)
    if (ops[k]->meta.coords.rank > rank) return false;
  const mag_i64_t *rs = r->meta.coords.shape;
  const mag_i64_t *rt = r->meta.coords.strides;
  mag_i64_t sh[3][MAG_MAX_DIMS], st[3][MAG_MAX_DIMS];
  for (mag_i32_t k=0; k < 3; ++k) {
    mag_i64_t d = rank - ops[k]->meta.coords.rank;
    for (mag_i64_t dim=0; dim < rank; ++dim) {
      sh[k][dim] = dim < d ? 1 : ops[k]->meta.coords.shape[dim-d];
      st[k][dim] = dim < d ? 0 : ops[k]->meta.coords.strides[dim-d];
      if (!(sh[k][dim] == rs[dim] || sh[k][dim] == 1)) return false;
    }
  }
  static const mag_vectorize_flags_t cf[3] = {MAG_VAX_CX, MAG_VAX_CY, MAG_VAX_CZ};
  static const mag_vectorize_flags_t ff[3] = {MAG_VAX_FX, MAG_VAX_FY, MAG_VAX_FZ};
  mag_vectorize_flags_t flags = MAG_VAX_CX|MAG_VAX_CY|MAG_VAX_CZ|MAG_VAX_FX|MAG_VAX_FY|MAG_VAX_FZ;
  mag_i64_t inner = 1;
  mag_i64_t dim = rank-1;
  for (; dim >= 0; --dim) {
    if (rs[dim] == 1) continue;
    if (rt[dim] != inner) break;
    mag_vectorize_flags_t nf = flags;
    bool ok = true;
    for (mag_i32_t k=0; k < 3; ++k) {
      nf &= sh[k][dim] == 1 || st[k][dim] == 0 ? ~ff[k] : ~cf[k];
      if (st[k][dim] != inner) nf &= ~ff[k];
      if (!(nf & (cf[k]|ff[k]))) { ok = false; break; }
    }
    if (!ok) break;
    flags = nf;
    inner *= rs[dim];
  }
  if (inner <= 1) return false;
  p->inner = inner;
  p->flags = flags;
  p->outer_rank = dim+1;
  for (mag_i64_t kax=0; kax <= dim; ++kax) {
    p->shape[kax] = rs[kax];
    p->rstr[kax] = rs[kax] == 1 ? 0 : rt[kax];
    p->xstr[kax] = sh[0][kax] == 1 ? 0 : st[0][kax];
    p->ystr[kax] = sh[1][kax] == 1 ? 0 : st[1][kax];
    p->zstr[kax] = sh[2][kax] == 1 ? 0 : st[2][kax];
  }
  return true;
}

void mag_ternary_vectorization_plan_step(const mag_ternary_vectorization_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *xb, mag_i64_t *yb, mag_i64_t *zb) {
  mag_i64_t ri=0, xi=0, yi=0, zi=0;
  for (mag_i64_t dim=p->outer_rank-1; dim >= 0; --dim) {
    mag_i64_t ax = o%p->shape[dim];
    o /= p->shape[dim];
    ri += ax*p->rstr[dim];
    xi += ax*p->xstr[dim];
    yi += ax*p->ystr[dim];
    zi += ax*p->zstr[dim];
  }
  *rb = ri;
  *xb = xi;
  *yb = yi;
  *zb = zi;
}

bool mag_tile_plan_init(mag_tile_plan_t *p, const mag_tensor_t *r, const mag_i64_t *rt, const mag_i64_t *xt, const mag_i64_t *yt, mag_i64_t tile) {
  mag_i64_t rank = r->meta.coords.rank;
  const mag_i64_t *rs = r->meta.coords.shape;
  mag_i64_t a = -1, b = -1;
  for (mag_i64_t d=0; d < rank; ++d) {
    if (rs[d] <= 1) continue;
    if (a < 0 || labs(rt[d]) < labs(rt[a])) a = d;
  }
  if (a < 0) return false;
  for (mag_i64_t d=0; d < rank; ++d) {
    if (rs[d] <= 1 || d == a) continue;
    if (labs(xt[d]) == 1 || (yt && labs(yt[d]) == 1)) { b = d; break; }
  }
  if (b < 0) {
    for (mag_i64_t d=0; d < rank; ++d) {
      if (rs[d] <= 1 || d == a) continue;
      if (b < 0 || labs(rt[d]) < labs(rt[b])) b = d;
    }
  }
  if (b < 0) return false;
  p->rank = rank;
  p->a = a;
  p->b = b;
  p->tile = tile;
  mag_i64_t n = 1, c = 1;
  for (mag_i64_t d=rank-1; d >= 0; --d) {
    p->cstr[d] = c;
    c *= rs[d];
  }
  for (mag_i64_t d=0; d < rank; ++d) {
    p->grid[d] = d == a || d == b ? (rs[d]+tile-1)/tile : rs[d];
    n *= p->grid[d];
  }
  p->ntiles = n;
  return true;
}

void mag_tile_plan_origin(const mag_tile_plan_t *p, mag_i64_t i, mag_i64_t *o) {
  for (mag_i64_t d=p->rank-1; d >= 0; --d) {
    mag_i64_t c = i%p->grid[d];
    i /= p->grid[d];
    o[d] = d == p->a || d == p->b ? c*p->tile : c;
  }
}

bool mag_strided_plan_init(mag_strided_plan_t *p, const mag_tensor_t *r, const mag_tensor_t *const *ins, mag_i32_t nin) {
  mag_i64_t rank = r->meta.coords.rank;
  if (nin < 1 || nin > MAG_STRIDED_PLAN_MAX_IN) return false;
  const mag_i64_t *rs = r->meta.coords.shape;
  const mag_i64_t *rt = r->meta.coords.strides;
  mag_i64_t st[MAG_STRIDED_PLAN_MAX_IN][MAG_MAX_DIMS];
  for (mag_i32_t k=0; k < nin; ++k) {
    const mag_tensor_t *t = ins[k];
    mag_i64_t tr = t->meta.coords.rank;
    if (tr > rank) return false;
    mag_i64_t d0 = rank - tr;
    for (mag_i64_t dim=0; dim < rank; ++dim) {
      mag_i64_t sz = dim < d0 ? 1 : t->meta.coords.shape[dim-d0];
      if (sz != 1 && sz != rs[dim]) return false;
      st[k][dim] = sz == 1 ? 0 : t->meta.coords.strides[dim-d0];
    }
  }
  mag_i64_t step[MAG_STRIDED_PLAN_MAX_IN] = {0};
  bool init = false;
  mag_i64_t inner = 1;
  mag_i64_t dim = rank-1;
  for (; dim >= 0; --dim) {
    if (rs[dim] == 1) continue;
    if (rt[dim] != inner) break;
    if (!init) {
      for (mag_i32_t k=0; k < nin; ++k) step[k] = st[k][dim];
      init = true;
    } else {
      bool ok = true;
      for (mag_i32_t k=0; k < nin; ++k) if (st[k][dim] != step[k]*inner) { ok = false; break; }
      if (!ok) break;
    }
    inner *= rs[dim];
  }
  if (inner < 16) return false;
  bool strided = false;
  for (mag_i32_t k=0; k < nin; ++k) {
    if (step[k] < 0 || step[k] > 16) return false;
    strided |= step[k] > 1;
  }
  if (!strided) return false;
  p->inner = inner;
  p->nin = nin;
  p->outer_rank = dim+1;
  for (mag_i32_t k=0; k < MAG_STRIDED_PLAN_MAX_IN; ++k) p->step[k] = k < nin ? step[k] : 0;
  for (mag_i64_t kax=0; kax <= dim; ++kax) {
    p->shape[kax] = rs[kax];
    p->rstr[kax] = rs[kax] == 1 ? 0 : rt[kax];
    for (mag_i32_t k=0; k < MAG_STRIDED_PLAN_MAX_IN; ++k) p->istr[k][kax] = k < nin ? st[k][kax] : 0;
  }
  return true;
}

void mag_strided_plan_step(const mag_strided_plan_t *p, mag_i64_t o, mag_i64_t *rb, mag_i64_t *ib) {
  mag_i64_t ri = 0, i0 = 0, i1 = 0, i2 = 0;
  for (mag_i64_t dim=p->outer_rank-1; dim >= 0; --dim) {
    mag_i64_t ax = o%p->shape[dim];
    o /= p->shape[dim];
    ri += ax*p->rstr[dim];
    i0 += ax*p->istr[0][dim];
    i1 += ax*p->istr[1][dim];
    i2 += ax*p->istr[2][dim];
  }
  *rb = ri;
  ib[0] = i0; ib[1] = i1; ib[2] = i2;
}
