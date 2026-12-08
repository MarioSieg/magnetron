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

static void mag_bmm_compute_result_idx(mag_i64_t br, mag_i64_t batch, mag_i64_t (*out)[MAG_MAX_DIMS], const mag_coords_t *co) {
  memset(*out, 0, sizeof(*out));
  for (mag_i64_t dim=br-1, tb=batch; dim >= 0; --dim) {
    mag_i64_t ax = co->shape[dim];
    (*out)[dim] = tb%ax;
    tb /= ax;
  }
}

static mag_i64_t mag_bmm_flattened_batch_offset(mag_i64_t br, mag_i64_t bb, const mag_i64_t (*idx)[MAG_MAX_DIMS], const mag_coords_t *co) {
  mag_i64_t moff=0;
  for (mag_i64_t dim=0; dim < bb; ++dim)
    moff += (co->shape[dim] == 1 ? 0 : (*idx)[br-bb+dim])*co->strides[dim];
  return moff;
}

static mag_i64_t mag_bmm_batch_total(mag_i64_t br, const mag_coords_t *co) {
  mag_i64_t bt=1;
  for (mag_i64_t dim=0; dim < br; ++dim) bt*=co->shape[dim];
  return bt;
}

static MAG_HOTPROC void mag_matmul_bmm_dot(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  mag_i64_t xr = x->meta.coords.rank;
  mag_i64_t yr = y->meta.coords.rank;
  mag_i64_t rr = r->meta.coords.rank;
  mag_i64_t K = x->meta.coords.shape[xr-1];
  mag_i64_t sx = x->meta.coords.strides[xr-1];
  mag_i64_t sy = y->meta.coords.strides[yr-2];
  mag_i64_t bx = xr-2;
  mag_i64_t by = yr-2;
  mag_i64_t br = rr-2;
  mag_i64_t batch_tot = mag_bmm_batch_total(br, &r->meta.coords);
  mag_i64_t ti = payload->thread_idx;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t chunk = (batch_tot+tc-1)/tc;
  mag_i64_t start = ti*chunk;
  mag_i64_t end = mag_vmin(batch_tot, start+chunk);
  if (mag_unlikely(start >= end)) return;
  mag_i64_t el = (mag_i64_t)mag_type_trait(r->meta.dtype)->size;
  mag_u8_t *pr = (mag_u8_t *)mag_tensor_data_ptr_mut(r);
  const mag_u8_t *px = (const mag_u8_t *)mag_tensor_data_ptr(x);
  const mag_u8_t *py = (const mag_u8_t *)mag_tensor_data_ptr(y);
  for (mag_i64_t batch=start; batch < end; ++batch) {
    mag_i64_t idx[MAG_MAX_DIMS];
    mag_bmm_compute_result_idx(br, batch, &idx, &r->meta.coords);
    mag_i64_t mox = mag_bmm_flattened_batch_offset(br, bx, &idx, &x->meta.coords);
    mag_i64_t moy = mag_bmm_flattened_batch_offset(br, by, &idx, &y->meta.coords);
    void *ppr = pr + batch*el;
    const void *ppx = px + mox*el;
    const void *ppy = py + moy*el;
    mag_matmul_dot_impl(r->meta.dtype, 0, K, ppr, ppx, sx, ppy, sy);
  }
}

static MAG_HOTPROC void mag_matmul_bmm_vec_mat(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  mag_i64_t xr = x->meta.coords.rank;
  mag_i64_t yr = y->meta.coords.rank;
  mag_i64_t rr = r->meta.coords.rank;
  mag_i64_t K = x->meta.coords.shape[xr-1];
  mag_i64_t N = y->meta.coords.shape[yr-1];
  mag_i64_t sx = x->meta.coords.strides[xr-1];
  mag_i64_t sy0 = y->meta.coords.strides[yr-2];
  mag_i64_t sy1 = y->meta.coords.strides[yr-1];
  mag_i64_t bx = xr-2;
  mag_i64_t by = yr-2;
  mag_i64_t br = rr-2;
  mag_i64_t batch_tot = mag_bmm_batch_total(br, &r->meta.coords);
  mag_i64_t ti = payload->thread_idx;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t cols_tot = batch_tot*N;
  mag_i64_t chunk = (cols_tot+tc-1)/tc;
  mag_i64_t start = ti*chunk;
  mag_i64_t end = mag_vmin(cols_tot, start+chunk);
  if (mag_unlikely(start >= end)) return;
  mag_i64_t el = (mag_i64_t)mag_type_trait(r->meta.dtype)->size;
  mag_u8_t *pr = (mag_u8_t *)mag_tensor_data_ptr_mut(r);
  const mag_u8_t *px = (const mag_u8_t *)mag_tensor_data_ptr(x);
  const mag_u8_t *py = (const mag_u8_t *)mag_tensor_data_ptr(y);
  for (mag_i64_t i=start; i < end;) {
    mag_i64_t batch = i/N;
    mag_i64_t n0 = i%N;
    mag_i64_t Nt = mag_vmin(N-n0, end-i);
    mag_i64_t idx[MAG_MAX_DIMS];
    mag_bmm_compute_result_idx(br, batch, &idx, &r->meta.coords);
    mag_i64_t mox = mag_bmm_flattened_batch_offset(br, bx, &idx, &x->meta.coords);
    mag_i64_t moy = mag_bmm_flattened_batch_offset(br, by, &idx, &y->meta.coords);
    void *ppr = pr + (batch*N + n0)*el;
    const void *ppx = px + mox*el;
    const void *ppy = py + (moy + n0*sy1)*el;
    mag_matmul_gemv_vec_mat_impl(r->meta.dtype, 0, 1, Nt, K, ppr, ppx, sx, ppy, sy0, sy1);
    i += Nt;
  }
}

static MAG_HOTPROC void mag_matmul_bmm_mat_vec(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  mag_i64_t xr = x->meta.coords.rank;
  mag_i64_t yr = y->meta.coords.rank;
  mag_i64_t rr = r->meta.coords.rank;
  mag_i64_t M = x->meta.coords.shape[xr-2];
  mag_i64_t K = x->meta.coords.shape[xr-1];
  mag_i64_t sx0 = x->meta.coords.strides[xr-2];
  mag_i64_t sx1 = x->meta.coords.strides[xr-1];
  mag_i64_t sy  = y->meta.coords.strides[yr-2];
  mag_i64_t bx = xr-2;
  mag_i64_t by = yr-2;
  mag_i64_t br = rr-2;
  mag_i64_t batch_tot = mag_bmm_batch_total(br, &r->meta.coords);
  mag_i64_t ti = payload->thread_idx;
  mag_i64_t tc = payload->thread_num;
  mag_i64_t rows_tot = batch_tot*M;
  mag_i64_t chunk = (rows_tot+tc-1)/tc;
  mag_i64_t start = ti*chunk;
  mag_i64_t end = mag_vmin(rows_tot, start+chunk);
  if (mag_unlikely(start >= end)) return;
  mag_i64_t el = (mag_i64_t)mag_type_trait(r->meta.dtype)->size;
  mag_u8_t *pr = (mag_u8_t *)mag_tensor_data_ptr_mut(r);
  const mag_u8_t *px = (const mag_u8_t *)mag_tensor_data_ptr(x);
  const mag_u8_t *py = (const mag_u8_t *)mag_tensor_data_ptr(y);
  for (mag_i64_t i=start; i < end;) {
    mag_i64_t batch = i/M;
    mag_i64_t m0 = i%M;
    mag_i64_t Mt = mag_vmin(M-m0, end-i);
    mag_i64_t idx[MAG_MAX_DIMS];
    mag_bmm_compute_result_idx(br, batch, &idx, &r->meta.coords);
    mag_i64_t mox = mag_bmm_flattened_batch_offset(br, bx, &idx, &x->meta.coords);
    mag_i64_t moy = mag_bmm_flattened_batch_offset(br, by, &idx, &y->meta.coords);
    void *ppr = pr + (batch*M + m0)*el;
    const void *ppx = px + (mox + m0*sx0)*el;
    const void *ppy = py + moy*el;
    mag_matmul_gemv_mat_vec_impl(r->meta.dtype, 0,1, Mt, K, ppr, ppx, sx0, sx1, ppy, sy);
    i += Mt;
  }
}

typedef struct mag_bmm_gemm_batch_t {
  const mag_coords_t *cr;
  const mag_coords_t *cx;
  const mag_coords_t *cy;
  mag_i64_t br;
  mag_i64_t bx;
  mag_i64_t by;
  mag_i64_t M;
  mag_i64_t N;
  mag_i64_t el;
  mag_u8_t *pr;
  const mag_u8_t *px;
  const mag_u8_t *py;
} mag_bmm_gemm_batch_t;

static void mag_bmm_gemm_resolve(const void *user, mag_i64_t batch, void **pr, const void **px, const void **py) {
  const mag_bmm_gemm_batch_t *b = user;
  mag_i64_t idx[MAG_MAX_DIMS];
  mag_bmm_compute_result_idx(b->br, batch, &idx, b->cr);
  mag_i64_t mox = mag_bmm_flattened_batch_offset(b->br, b->bx, &idx, b->cx);
  mag_i64_t moy = mag_bmm_flattened_batch_offset(b->br, b->by, &idx, b->cy);
  *pr = b->pr + batch*b->M*b->N*b->el;
  *px = b->px + mox*b->el;
  *py = b->py + moy*b->el;
}

static MAG_HOTPROC void mag_matmul_bmm_gemm(const mag_kernel_payload_t *payload) {
  mag_tensor_t *r = payload->cmd->out[0];
  const mag_tensor_t *x = payload->cmd->in[0];
  const mag_tensor_t *y = payload->cmd->in[1];
  mag_i64_t xr = x->meta.coords.rank;
  mag_i64_t yr = y->meta.coords.rank;
  mag_i64_t rr = r->meta.coords.rank;
  mag_i64_t M = x->meta.coords.shape[xr-2];
  mag_i64_t K = x->meta.coords.shape[xr-1];
  mag_i64_t N = y->meta.coords.shape[yr-1];
  mag_i64_t sx0 = x->meta.coords.strides[xr-2];
  mag_i64_t sx1 = x->meta.coords.strides[xr-1];
  mag_i64_t sy0 = y->meta.coords.strides[yr-2];
  mag_i64_t sy1 = y->meta.coords.strides[yr-1];
  mag_i64_t br = rr-2;
  mag_bmm_gemm_batch_t batch = {
    .cr = &r->meta.coords,
    .cx = &x->meta.coords,
    .cy = &y->meta.coords,
    .br = br,
    .bx = xr-2,
    .by = yr-2,
    .M = M,
    .N = N,
    .el = (mag_i64_t)mag_type_trait(r->meta.dtype)->size,
    .pr = (mag_u8_t *)mag_tensor_data_ptr_mut(r),
    .px = (const mag_u8_t *)mag_tensor_data_ptr(x),
    .py = (const mag_u8_t *)mag_tensor_data_ptr(y),
  };
  mag_i64_t batch_tot = mag_bmm_batch_total(br, &r->meta.coords);
  mag_matmul_gemm_impl(payload, r->meta.dtype, M, N, K, batch_tot, &mag_bmm_gemm_resolve, &batch, batch.pr, batch.px, sx0, sx1, batch.py, sy0, sy1);
}

static MAG_HOTPROC void mag_matmul_bmm(const mag_kernel_payload_t *payload, mag_matmul_type_t type) {
  switch (type) {
    case MAG_MATMUL_TYPE_BMM_DOT: mag_matmul_bmm_dot(payload); return;
    case MAG_MATMUL_TYPE_BMM_GEMV_VEC_MAT: mag_matmul_bmm_vec_mat(payload); return;
    case MAG_MATMUL_TYPE_BMM_GEMV_MAT_VEC: mag_matmul_bmm_mat_vec(payload); return;
    case MAG_MATMUL_TYPE_BMM_GEMM: mag_matmul_bmm_gemm(payload); return;
    default: mag_panic("matmul: invalid BMM matmul type '%s'.", mag_matmul_type_name(type)); return;
  }
}
