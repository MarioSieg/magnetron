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

#include "mag_cuda_conv.cuh"
#include "mag_cuda_gemm.cuh"

#include <cuda_runtime.h>

#include <algorithm>

namespace mag {
  constexpr unsigned CONV_BLOCK_SIZE = 256;

  struct conv_geom final {
    mag_i32_t N;
    mag_i32_t cin;
    mag_i32_t cout;
    mag_i32_t groups;
    mag_i32_t big[3];
    mag_i32_t small[3];
    mag_i32_t k[3];
    mag_i32_t s[3];
    mag_i32_t p[3];
    mag_i32_t d[3];
  };

  static conv_geom make_conv_geom(const mag_op_params_t &params, const mag_i64_t *big, const mag_i64_t *small, const mag_i64_t *k) {
    conv_geom g {};
    mag_i32_t spatial = static_cast<mag_i32_t>(params.conv.spatial);
    mag_i32_t off = 3 - spatial;
    g.groups = static_cast<mag_i32_t>(params.conv.groups);
    for (mag_i32_t i=0; i < 3; ++i) {
      g.big[i] = 1;
      g.small[i] = 1;
      g.k[i] = 1;
      g.s[i] = 1;
      g.p[i] = 0;
      g.d[i] = 1;
    }
    for (mag_i32_t i=0; i < spatial; ++i) {
      g.big[off+i] = static_cast<mag_i32_t>(big[i]);
      g.small[off+i] = static_cast<mag_i32_t>(small[i]);
      g.k[off+i] = static_cast<mag_i32_t>(k[i]);
      g.s[off+i] = static_cast<mag_i32_t>(params.conv.stride[i]);
      g.p[off+i] = static_cast<mag_i32_t>(params.conv.padding[i]);
      g.d[off+i] = static_cast<mag_i32_t>(params.conv.dilation[i]);
    }
    return g;
  }

  template <typename T>
  __global__ static void conv_kernel(mag_i64_t total, conv_geom g, T *__restrict__ br, const T *__restrict__ bx, const T *__restrict__ bw, const T *__restrict__ bb) {
    mag_i64_t idx = static_cast<mag_i64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    mag_i64_t step = static_cast<mag_i64_t>(blockDim.x)*gridDim.x;
    mag_i32_t cinG = g.cin/g.groups;
    mag_i32_t coutG = g.cout/g.groups;
    mag_i32_t Id = g.big[0], Ih = g.big[1], Iw = g.big[2];
    mag_i32_t Od = g.small[0], Oh = g.small[1], Ow = g.small[2];
    mag_i32_t Kd = g.k[0], Kh = g.k[1], Kw = g.k[2];
    for (; idx < total; idx += step) {
      mag_i64_t tmp = idx;
      mag_i32_t ow = static_cast<mag_i32_t>(tmp % Ow); tmp /= Ow;
      mag_i32_t oh = static_cast<mag_i32_t>(tmp % Oh); tmp /= Oh;
      mag_i32_t od = static_cast<mag_i32_t>(tmp % Od); tmp /= Od;
      mag_i32_t co = static_cast<mag_i32_t>(tmp % g.cout); tmp /= g.cout;
      mag_i32_t n = static_cast<mag_i32_t>(tmp);
      mag_i32_t grp = co/coutG;
      mag_f32_t acc = bb ? static_cast<mag_f32_t>(bb[co]) : 0.0f;
      for (mag_i32_t cig=0; cig < cinG; ++cig) {
        mag_i32_t ci = grp*cinG + cig;
        const T *xplane = bx + (static_cast<mag_i64_t>(n)*g.cin + ci)*Id*Ih*Iw;
        const T *wplane = bw + (static_cast<mag_i64_t>(co)*cinG + cig)*Kd*Kh*Kw;
        for (mag_i32_t kd=0; kd < Kd; ++kd) {
          mag_i32_t id = od*g.s[0] - g.p[0] + kd*g.d[0];
          if (id < 0 || id >= Id) continue;
          for (mag_i32_t kh=0; kh < Kh; ++kh) {
            mag_i32_t ih = oh*g.s[1] - g.p[1] + kh*g.d[1];
            if (ih < 0 || ih >= Ih) continue;
            const T *xrow = xplane + (static_cast<mag_i64_t>(id)*Ih + ih)*Iw;
            const T *wrow = wplane + (kd*Kh + kh)*Kw;
            for (mag_i32_t kw=0; kw < Kw; ++kw) {
              mag_i32_t iw = ow*g.s[2] - g.p[2] + kw*g.d[2];
              if (iw < 0 || iw >= Iw) continue;
              acc += static_cast<mag_f32_t>(wrow[kw])*static_cast<mag_f32_t>(xrow[iw]);
            }
          }
        }
      }
      br[idx] = static_cast<T>(acc);
    }
  }

  template <typename T>
  __device__ static mag_f32_t conv_transpose_at(mag_i64_t idx, const conv_geom &g, const T *__restrict__ bx, const T *__restrict__ bw, const T *__restrict__ bb) {
    mag_i32_t cinG = g.cin/g.groups;
    mag_i32_t coutG = g.cout/g.groups;
    mag_i32_t Id = g.small[0], Ih = g.small[1], Iw = g.small[2];
    mag_i32_t Od = g.big[0], Oh = g.big[1], Ow = g.big[2];
    mag_i32_t Kd = g.k[0], Kh = g.k[1], Kw = g.k[2];
    mag_i64_t tmp = idx;
    mag_i32_t ow = static_cast<mag_i32_t>(tmp % Ow); tmp /= Ow;
    mag_i32_t oh = static_cast<mag_i32_t>(tmp % Oh); tmp /= Oh;
    mag_i32_t od = static_cast<mag_i32_t>(tmp % Od); tmp /= Od;
    mag_i32_t co = static_cast<mag_i32_t>(tmp % g.cout); tmp /= g.cout;
    mag_i32_t n = static_cast<mag_i32_t>(tmp);
    mag_i32_t grp = co/coutG;
    mag_i32_t cog = co - grp*coutG;
    mag_f32_t acc = bb ? static_cast<mag_f32_t>(bb[co]) : 0.0f;
    for (mag_i32_t cig=0; cig < cinG; ++cig) {
      mag_i32_t ci = grp*cinG + cig;
      const T *xplane = bx + (static_cast<mag_i64_t>(n)*g.cin + ci)*Id*Ih*Iw;
      const T *wplane = bw + (static_cast<mag_i64_t>(ci)*coutG + cog)*Kd*Kh*Kw;
      for (mag_i32_t kd=0; kd < Kd; ++kd) {
        mag_i32_t td = od + g.p[0] - kd*g.d[0];
        if (td < 0 || td % g.s[0]) continue;
        mag_i32_t id = td/g.s[0];
        if (id >= Id) continue;
        for (mag_i32_t kh=0; kh < Kh; ++kh) {
          mag_i32_t th = oh + g.p[1] - kh*g.d[1];
          if (th < 0 || th % g.s[1]) continue;
          mag_i32_t ih = th/g.s[1];
          if (ih >= Ih) continue;
          const T *xrow = xplane + (static_cast<mag_i64_t>(id)*Ih + ih)*Iw;
          const T *wrow = wplane + (kd*Kh + kh)*Kw;
          for (mag_i32_t kw=0; kw < Kw; ++kw) {
            mag_i32_t tw = ow + g.p[2] - kw*g.d[2];
            if (tw < 0 || tw % g.s[2]) continue;
            mag_i32_t iw = tw/g.s[2];
            if (iw >= Iw) continue;
            acc += static_cast<mag_f32_t>(wrow[kw])*static_cast<mag_f32_t>(xrow[iw]);
          }
        }
      }
    }
    return acc;
  }

  template <typename T>
  __global__ static void conv_transpose_kernel(mag_i64_t total, conv_geom g, T *__restrict__ br, const T *__restrict__ bx, const T *__restrict__ bw, const T *__restrict__ bb) {
    mag_i64_t step = static_cast<mag_i64_t>(blockDim.x)*gridDim.x;
    for (mag_i64_t idx = static_cast<mag_i64_t>(blockIdx.x)*blockDim.x + threadIdx.x; idx < total; idx += step)
      br[idx] = static_cast<T>(conv_transpose_at(idx, g, bx, bw, bb));
  }

  template <typename T>
  __global__ static void conv_transpose_fixup_kernel(mag_i64_t total, conv_geom g, T *__restrict__ br, const T *__restrict__ bx, const T *__restrict__ bw, const T *__restrict__ bb) {
    mag_i64_t step = static_cast<mag_i64_t>(blockDim.x)*gridDim.x;
    for (mag_i64_t idx = static_cast<mag_i64_t>(blockIdx.x)*blockDim.x + threadIdx.x; idx < total; idx += step)
      if (!isfinite(static_cast<mag_f32_t>(br[idx])))
        br[idx] = static_cast<T>(conv_transpose_at(idx, g, bx, bw, bb));
  }

  template <typename T>
  __global__ static void conv_wgrad_kernel(conv_geom g, T *__restrict__ br, const T *__restrict__ ba, const T *__restrict__ bb) {
    __shared__ mag_f32_t red[CONV_BLOCK_SIZE];
    mag_i32_t caG = g.cin/g.groups;
    mag_i32_t cbG = g.cout/g.groups;
    mag_i32_t Id = g.big[0], Ih = g.big[1], Iw = g.big[2];
    mag_i32_t Od = g.small[0], Oh = g.small[1], Ow = g.small[2];
    mag_i32_t Kd = g.k[0], Kh = g.k[1], Kw = g.k[2];
    mag_i64_t item = blockIdx.x;
    mag_i64_t tmp = item;
    mag_i32_t kw = static_cast<mag_i32_t>(tmp % Kw); tmp /= Kw;
    mag_i32_t kh = static_cast<mag_i32_t>(tmp % Kh); tmp /= Kh;
    mag_i32_t kd = static_cast<mag_i32_t>(tmp % Kd); tmp /= Kd;
    mag_i32_t cag = static_cast<mag_i32_t>(tmp % caG); tmp /= caG;
    mag_i32_t cb = static_cast<mag_i32_t>(tmp);
    mag_i32_t grp = cb/cbG;
    mag_i32_t ca = grp*caG + cag;
    mag_i64_t plane = static_cast<mag_i64_t>(Od)*Oh*Ow;
    mag_i64_t positions = g.N*plane;
    mag_f32_t acc = 0.0f;
    for (mag_i64_t pos = threadIdx.x; pos < positions; pos += blockDim.x) {
      mag_i64_t t = pos;
      mag_i32_t ow = static_cast<mag_i32_t>(t % Ow); t /= Ow;
      mag_i32_t oh = static_cast<mag_i32_t>(t % Oh); t /= Oh;
      mag_i32_t od = static_cast<mag_i32_t>(t % Od); t /= Od;
      mag_i32_t n = static_cast<mag_i32_t>(t);
      mag_i32_t id = od*g.s[0] - g.p[0] + kd*g.d[0];
      mag_i32_t ih = oh*g.s[1] - g.p[1] + kh*g.d[1];
      mag_i32_t iw = ow*g.s[2] - g.p[2] + kw*g.d[2];
      if (id < 0 || id >= Id || ih < 0 || ih >= Ih || iw < 0 || iw >= Iw) continue;
      const T *bv = bb + (static_cast<mag_i64_t>(n)*g.cout + cb)*plane + (static_cast<mag_i64_t>(od)*Oh + oh)*Ow + ow;
      const T *av = ba + ((static_cast<mag_i64_t>(n)*g.cin + ca)*Id + id)*Ih*Iw + static_cast<mag_i64_t>(ih)*Iw + iw;
      acc += static_cast<mag_f32_t>(*bv)*static_cast<mag_f32_t>(*av);
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned off = blockDim.x>>1; off > 0; off >>= 1) {
      if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
      __syncthreads();
    }
    if (threadIdx.x == 0) br[item] = static_cast<T>(red[0]);
  }

  static mag_i64_t grid_for(mag_i64_t total) {
    mag_i64_t blocks = (total + CONV_BLOCK_SIZE - 1)/CONV_BLOCK_SIZE;
    return blocks < 1 ? 1 : (blocks > 65535*16 ? 65535*16 : blocks);
  }

  template <typename T>
  static mag_status_t launch_conv(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream, bool transposed) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *w = cmd.in[1];
    const mag_tensor_t *b = cmd.num_in > 2 ? cmd.in[2] : nullptr;
    mag_i64_t total = mag_tensor_numel(r);
    if (!total) return MAG_OK;
    conv_geom g = transposed
      ? make_conv_geom(*cmd.params, r->meta.coords.shape+2, x->meta.coords.shape+2, w->meta.coords.shape+2)
      : make_conv_geom(*cmd.params, x->meta.coords.shape+2, r->meta.coords.shape+2, w->meta.coords.shape+2);
    g.N = static_cast<mag_i32_t>(x->meta.coords.shape[0]);
    g.cin = static_cast<mag_i32_t>(x->meta.coords.shape[1]);
    g.cout = static_cast<mag_i32_t>(r->meta.coords.shape[1]);
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    const auto *bw = reinterpret_cast<const T *>(mag_tensor_data_ptr(w));
    const auto *bb = b ? reinterpret_cast<const T *>(mag_tensor_data_ptr(b)) : nullptr;
    mag_i64_t blocks = grid_for(total);
    if (transposed) conv_transpose_kernel<T><<<blocks, CONV_BLOCK_SIZE, 0, stream>>>(total, g, br, bx, bw, bb);
    else conv_kernel<T><<<blocks, CONV_BLOCK_SIZE, 0, stream>>>(total, g, br, bx, bw, bb);
    mag_cu_rt_check(err, cudaGetLastError(), transposed ? "conv_transpose" : "conv");
    return MAG_OK;
  }

  template <typename T>
  static mag_status_t launch_conv_wgrad(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *a = cmd.in[0];
    const mag_tensor_t *b = cmd.in[1];
    mag_i64_t total = mag_tensor_numel(r);
    if (!total) return MAG_OK;
    conv_geom g = make_conv_geom(*cmd.params, a->meta.coords.shape+2, b->meta.coords.shape+2, r->meta.coords.shape+2);
    g.N = static_cast<mag_i32_t>(a->meta.coords.shape[0]);
    g.cin = static_cast<mag_i32_t>(a->meta.coords.shape[1]);
    g.cout = static_cast<mag_i32_t>(b->meta.coords.shape[1]);
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *ba = reinterpret_cast<const T *>(mag_tensor_data_ptr(a));
    const auto *bb = reinterpret_cast<const T *>(mag_tensor_data_ptr(b));
    conv_wgrad_kernel<T><<<static_cast<unsigned>(total), CONV_BLOCK_SIZE, 0, stream>>>(g, br, ba, bb);
    mag_cu_rt_check(err, cudaGetLastError(), "conv_wgrad");
    return MAG_OK;
  }

  struct im2col_params final {
    conv_geom g;
    mag_i32_t Kp;
    mag_i32_t Kpad;
    mag_i32_t P;
    mag_i32_t p0;
    mag_i32_t pcount;
    mag_i32_t pitch;
    mag_i32_t n0;
    mag_i32_t nb;
    mag_i32_t grp;
  };

  template <typename T, bool TRANSPOSED>
  __global__ static void im2col_kernel(im2col_params p, const T *__restrict__ x, T *__restrict__ col) {
    const conv_geom &g = p.g;
    const mag_i32_t cinG = g.cin/g.groups;
    const mag_i32_t Id = TRANSPOSED ? g.small[0] : g.big[0], Ih = TRANSPOSED ? g.small[1] : g.big[1], Iw = TRANSPOSED ? g.small[2] : g.big[2];
    const mag_i32_t Oh = TRANSPOSED ? g.big[1] : g.small[1], Ow = TRANSPOSED ? g.big[2] : g.small[2];
    const mag_i32_t Kd = g.k[0], Kh = g.k[1], Kw = g.k[2];
    const mag_i32_t Kprod = Kd*Kh*Kw;
    const mag_i64_t total = static_cast<mag_i64_t>(p.nb)*p.Kpad*p.pcount;
    for (mag_i64_t idx = static_cast<mag_i64_t>(blockIdx.x)*blockDim.x + threadIdx.x; idx < total; idx += static_cast<mag_i64_t>(blockDim.x)*gridDim.x) {
      mag_i32_t pos = static_cast<mag_i32_t>(idx % p.pcount);
      mag_i64_t t = idx / p.pcount;
      mag_i32_t kp = static_cast<mag_i32_t>(t % p.Kpad);
      mag_i32_t nbi = static_cast<mag_i32_t>(t / p.Kpad);
      mag_f32_t v = 0.0f;
      T tv = static_cast<T>(v);
      if (kp < p.Kp) {
        mag_i32_t cig = kp / Kprod;
        mag_i32_t kk = kp - cig*Kprod;
        mag_i32_t kw = kk % Kw;
        mag_i32_t kh = (kk / Kw) % Kh;
        mag_i32_t kd = kk / (Kw*Kh);
        mag_i32_t pidx = p.p0 + pos;
        mag_i32_t ow = pidx % Ow;
        mag_i32_t oh = (pidx / Ow) % Oh;
        mag_i32_t od = pidx / (Ow*Oh);
        mag_i32_t ci = p.grp*cinG + cig;
        mag_i32_t n = p.n0 + nbi;
        mag_i32_t id, ih, iw;
        bool ok;
        if constexpr (!TRANSPOSED) {
          id = od*g.s[0] - g.p[0] + kd*g.d[0];
          ih = oh*g.s[1] - g.p[1] + kh*g.d[1];
          iw = ow*g.s[2] - g.p[2] + kw*g.d[2];
          ok = id >= 0 && id < Id && ih >= 0 && ih < Ih && iw >= 0 && iw < Iw;
        } else {
          mag_i32_t td = od + g.p[0] - kd*g.d[0];
          mag_i32_t th = oh + g.p[1] - kh*g.d[1];
          mag_i32_t tw = ow + g.p[2] - kw*g.d[2];
          ok = td >= 0 && th >= 0 && tw >= 0 && !(td % g.s[0]) && !(th % g.s[1]) && !(tw % g.s[2]);
          id = td/g.s[0];
          ih = th/g.s[1];
          iw = tw/g.s[2];
          ok = ok && id < Id && ih < Ih && iw < Iw;
        }
        if (ok) tv = x[((static_cast<mag_i64_t>(n)*g.cin + ci)*Id + id)*Ih*Iw + static_cast<mag_i64_t>(ih)*Iw + iw];
      }
      col[(static_cast<mag_i64_t>(nbi)*p.Kpad + kp)*p.pitch + pos] = tv;
    }
  }

  /* wp[cout][Kpad] <- w, zero padded past Kp. TRANSPOSED_W reads the conv-transpose weight layout [cin][coutG][k]. */
  template <typename T, bool TRANSPOSED_W>
  __global__ static void pack_weights_kernel(mag_i32_t cout, mag_i32_t coutG, mag_i32_t cinG, mag_i32_t Kprod, mag_i32_t Kp, mag_i32_t Kpad, const T *__restrict__ w, T *__restrict__ wp) {
    const mag_i64_t total = static_cast<mag_i64_t>(cout)*Kpad;
    for (mag_i64_t idx = static_cast<mag_i64_t>(blockIdx.x)*blockDim.x + threadIdx.x; idx < total; idx += static_cast<mag_i64_t>(blockDim.x)*gridDim.x) {
      mag_i32_t kp = static_cast<mag_i32_t>(idx % Kpad);
      mag_i32_t co = static_cast<mag_i32_t>(idx / Kpad);
      T v = static_cast<T>(0.0f);
      if (kp < Kp) {
        mag_i32_t cig = kp / Kprod;
        mag_i32_t kk = kp - cig*Kprod;
        if constexpr (!TRANSPOSED_W) {
          v = w[(static_cast<mag_i64_t>(co)*cinG + cig)*Kprod + kk];
        } else {
          mag_i32_t grp = co / coutG;
          mag_i32_t cog = co - grp*coutG;
          mag_i32_t ci = grp*cinG + cig;
          v = w[(static_cast<mag_i64_t>(ci)*coutG + cog)*Kprod + kk];
        }
      }
      wp[idx] = v;
    }
  }

  [[nodiscard]] static size_t conv_scratch_budget(const physical_device &dev) noexcept {
    size_t budget = dev.vram()/8;
    budget = std::max<size_t>(budget, size_t{64}<<20);
    budget = std::min<size_t>(budget, size_t{2}<<30);
    return budget;
  }

  [[nodiscard]] static mag_i64_t round_up(mag_i64_t v, mag_i64_t m) noexcept { return (v + m - 1)/m*m; }

  template <typename T>
  [[nodiscard]] static constexpr bool conv_gemm_dtype() noexcept {
    return std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, half>;
  }

  template <typename T>
  static mag_status_t launch_conv_gemm(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream, bool transposed, bool &handled) {
    handled = false;
    if constexpr (!conv_gemm_dtype<T>()) return MAG_OK;
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *x = cmd.in[0];
    const mag_tensor_t *w = cmd.in[1];
    const mag_tensor_t *b = cmd.num_in > 2 ? cmd.in[2] : nullptr;
    physical_device &dev = device_of(r);
    conv_geom g = transposed
      ? make_conv_geom(*cmd.params, r->meta.coords.shape+2, x->meta.coords.shape+2, w->meta.coords.shape+2)
      : make_conv_geom(*cmd.params, x->meta.coords.shape+2, r->meta.coords.shape+2, w->meta.coords.shape+2);
    g.N = static_cast<mag_i32_t>(x->meta.coords.shape[0]);
    g.cin = static_cast<mag_i32_t>(x->meta.coords.shape[1]);
    g.cout = static_cast<mag_i32_t>(r->meta.coords.shape[1]);
    if (g.groups < 1 || g.cin % g.groups || g.cout % g.groups) return MAG_OK;
    const mag_i32_t cinG = g.cin/g.groups;
    const mag_i32_t coutG = g.cout/g.groups;
    const mag_i64_t Kprod = static_cast<mag_i64_t>(g.k[0])*g.k[1]*g.k[2];
    const mag_i64_t Kp = cinG*Kprod;
    const mag_i64_t Kpad = round_up(Kp, 8);
    const mag_i64_t P = transposed
      ? static_cast<mag_i64_t>(g.big[0])*g.big[1]*g.big[2]
      : static_cast<mag_i64_t>(g.small[0])*g.small[1]*g.small[2];
    if (Kp < 1 || P < 1 || Kpad > MAG_I32_MAX || P > MAG_I32_MAX) return MAG_OK;
    const bool pack_w = transposed || Kpad != Kp;

    /* Scratch: [packed weights][im2col chunk] */
    const size_t budget = conv_scratch_budget(dev);
    const size_t w_bytes = pack_w ? round_up(static_cast<mag_i64_t>(g.cout)*Kpad*sizeof(T), 256) : 0;
    if (w_bytes >= budget) return MAG_OK;
    const mag_i64_t max_pos = static_cast<mag_i64_t>((budget - w_bytes)/(Kpad*sizeof(T)));
    if (max_pos < 8) return MAG_OK;
    mag_i64_t p_chunk = std::min<mag_i64_t>(round_up(P, 64), max_pos/64*64);
    if (p_chunk < 64) p_chunk = max_pos/8*8;
    if (p_chunk < 8) return MAG_OK;
    mag_i64_t nb = p_chunk >= P ? std::clamp<mag_i64_t>(max_pos/p_chunk, 1, g.N) : 1;
    const size_t col_bytes = static_cast<size_t>(nb)*Kpad*p_chunk*sizeof(T);
    if (mag_status_t st = dev.reserve_scratch(err, w_bytes + col_bytes); mag_iserr(st)) return st;
    auto *scratch = static_cast<mag_u8_t *>(dev.scratch());
    auto *wp = reinterpret_cast<T *>(scratch);
    auto *col = reinterpret_cast<T *>(scratch + w_bytes);

    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
    const auto *bw = reinterpret_cast<const T *>(mag_tensor_data_ptr(w));
    const auto *bb = b ? reinterpret_cast<const T *>(mag_tensor_data_ptr(b)) : nullptr;

    if (pack_w) {
      mag_i64_t total = static_cast<mag_i64_t>(g.cout)*Kpad;
      unsigned blocks = static_cast<unsigned>(grid_for(total));
      if (transposed) pack_weights_kernel<T, true><<<blocks, CONV_BLOCK_SIZE, 0, stream>>>(g.cout, coutG, cinG, static_cast<mag_i32_t>(Kprod), static_cast<mag_i32_t>(Kp), static_cast<mag_i32_t>(Kpad), bw, wp);
      else pack_weights_kernel<T, false><<<blocks, CONV_BLOCK_SIZE, 0, stream>>>(g.cout, coutG, cinG, static_cast<mag_i32_t>(Kprod), static_cast<mag_i32_t>(Kp), static_cast<mag_i32_t>(Kpad), bw, wp);
      mag_cu_rt_check(err, cudaGetLastError(), "conv: weight packing");
    }
    const T *a_base = pack_w ? wp : bw;
    const mag_i64_t lda = pack_w ? Kpad : Kp;

    for (mag_i64_t n0=0; n0 < g.N; n0 += nb) {
      const mag_i64_t nbc = std::min<mag_i64_t>(nb, g.N - n0);
      for (mag_i64_t p0=0; p0 < P; p0 += p_chunk) {
        const mag_i64_t pc = std::min<mag_i64_t>(p_chunk, P - p0);
        for (mag_i32_t grp=0; grp < g.groups; ++grp) {
          im2col_params ip {};
          ip.g = g;
          ip.Kp = static_cast<mag_i32_t>(Kp);
          ip.Kpad = static_cast<mag_i32_t>(Kpad);
          ip.P = static_cast<mag_i32_t>(P);
          ip.p0 = static_cast<mag_i32_t>(p0);
          ip.pcount = static_cast<mag_i32_t>(pc);
          ip.pitch = static_cast<mag_i32_t>(p_chunk);
          ip.n0 = static_cast<mag_i32_t>(n0);
          ip.nb = static_cast<mag_i32_t>(nbc);
          ip.grp = grp;
          unsigned blocks = static_cast<unsigned>(grid_for(nbc*Kpad*pc));
          if (transposed) im2col_kernel<T, true><<<blocks, CONV_BLOCK_SIZE, 0, stream>>>(ip, bx, col);
          else im2col_kernel<T, false><<<blocks, CONV_BLOCK_SIZE, 0, stream>>>(ip, bx, col);
          mag_cu_rt_check(err, cudaGetLastError(), "conv: im2col");

          gemm_desc d {};
          d.dtype = r->meta.dtype;
          d.a = a_base + static_cast<mag_i64_t>(grp)*coutG*lda;
          d.a_kmajor = true;
          d.lda = lda;
          d.b = col;
          d.b_kmajor = false;
          d.ldb = p_chunk;
          d.c = br + (n0*g.cout + static_cast<mag_i64_t>(grp)*coutG)*P + p0;
          d.ldc = P;
          d.bias = bb ? bb + static_cast<mag_i64_t>(grp)*coutG : nullptr;
          d.M = coutG;
          d.N = pc;
          d.K = Kpad;
          d.batch = nbc;
          d.a_bstride = 0;
          d.b_bstride = Kpad*p_chunk;
          d.c_bstride = static_cast<mag_i64_t>(g.cout)*P;
          if (mag_status_t st = gemm(err, dev, d, stream); mag_iserr(st)) return st;
        }
      }
    }
    if (transposed) {
      mag_i64_t total = static_cast<mag_i64_t>(g.N)*g.cout*P;
      conv_transpose_fixup_kernel<T><<<static_cast<unsigned>(grid_for(total)), CONV_BLOCK_SIZE, 0, stream>>>(total, g, br, bx, bw, bb);
      mag_cu_rt_check(err, cudaGetLastError(), "conv_transpose: fixup");
    }
    handled = true;
    return MAG_OK;
  }

  template <typename T>
  static mag_status_t launch_conv_wgrad_gemm(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream, bool &handled) {
    handled = false;
    if constexpr (!conv_gemm_dtype<T>()) return MAG_OK;
    mag_tensor_t *r = cmd.out[0];
    const mag_tensor_t *a = cmd.in[0];
    const mag_tensor_t *b = cmd.in[1];
    physical_device &dev = device_of(r);
    conv_geom g = make_conv_geom(*cmd.params, a->meta.coords.shape+2, b->meta.coords.shape+2, r->meta.coords.shape+2);
    g.N = static_cast<mag_i32_t>(a->meta.coords.shape[0]);
    g.cin = static_cast<mag_i32_t>(a->meta.coords.shape[1]);
    g.cout = static_cast<mag_i32_t>(b->meta.coords.shape[1]);
    if (g.groups < 1 || g.cin % g.groups || g.cout % g.groups || g.N < 1) return MAG_OK;
    const mag_i32_t cinG = g.cin/g.groups;
    const mag_i32_t coutG = g.cout/g.groups;
    const mag_i64_t Kprod = static_cast<mag_i64_t>(g.k[0])*g.k[1]*g.k[2];
    const mag_i64_t Kp = cinG*Kprod;
    const mag_i64_t P = static_cast<mag_i64_t>(g.small[0])*g.small[1]*g.small[2];
    if (Kp < 1 || P < 1 || Kp > MAG_I32_MAX || P > MAG_I32_MAX) return MAG_OK;
    if (P & 7) return MAG_OK;
    const size_t col_bytes = static_cast<size_t>(g.N)*Kp*P*sizeof(T);
    if (col_bytes > conv_scratch_budget(dev)) return MAG_OK;
    if (mag_status_t st = dev.reserve_scratch(err, col_bytes); mag_iserr(st)) return st;
    auto *col = static_cast<T *>(dev.scratch());
    auto *br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
    const auto *ba = reinterpret_cast<const T *>(mag_tensor_data_ptr(a));
    const auto *bb = reinterpret_cast<const T *>(mag_tensor_data_ptr(b));
    for (mag_i32_t grp=0; grp < g.groups; ++grp) {
      im2col_params ip {};
      ip.g = g;
      ip.Kp = static_cast<mag_i32_t>(Kp);
      ip.Kpad = static_cast<mag_i32_t>(Kp);
      ip.P = static_cast<mag_i32_t>(P);
      ip.p0 = 0;
      ip.pcount = static_cast<mag_i32_t>(P);
      ip.pitch = static_cast<mag_i32_t>(P);
      ip.n0 = 0;
      ip.nb = g.N;
      ip.grp = grp;
      unsigned blocks = static_cast<unsigned>(grid_for(static_cast<mag_i64_t>(g.N)*Kp*P));
      im2col_kernel<T, false><<<blocks, CONV_BLOCK_SIZE, 0, stream>>>(ip, ba, col);
      mag_cu_rt_check(err, cudaGetLastError(), "conv_wgrad: im2col");

      gemm_desc d {};
      d.dtype = r->meta.dtype;
      d.a = bb + static_cast<mag_i64_t>(grp)*coutG*P;   /* dY[n][coutG][P]: K-major rows of length P */
      d.a_kmajor = true;
      d.lda = P;
      d.b = col;                                       /* col[n][Kp][P]: B^T rows of length P */
      d.b_kmajor = true;
      d.ldb = P;
      d.c = br + static_cast<mag_i64_t>(grp)*coutG*Kp;
      d.ldc = Kp;
      d.M = coutG;
      d.N = Kp;
      d.K = P;
      d.batch = 1;
      d.k_batch = g.N;
      d.a_kbstride = static_cast<mag_i64_t>(g.cout)*P;
      d.b_kbstride = Kp*P;
      if (mag_status_t st = gemm(err, dev, d, stream); mag_iserr(st)) return st;
    }
    handled = true;
    return MAG_OK;
  }

  [[nodiscard]] static bool conv_is_depthwise(const mag_command_t &cmd) noexcept {
    mag_i64_t groups = cmd.params->conv.groups;
    return groups > 1 && cmd.in[0]->meta.coords.shape[1] == groups;
  }

  template <typename T>
  static mag_status_t conv_dispatch_typed(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream, mag_i32_t which) {
    if (!mag_tensor_numel(cmd.out[0])) return MAG_OK;
    bool handled = false;
    if (which != 2 && !mag_tensor_numel(cmd.in[0])) return launch_conv<T>(err, cmd, stream, which == 1);
    if (conv_is_depthwise(cmd))
      return which == 2 ? launch_conv_wgrad<T>(err, cmd, stream) : launch_conv<T>(err, cmd, stream, which == 1);
    mag_status_t st = which == 2
      ? launch_conv_wgrad_gemm<T>(err, cmd, stream, handled)
      : launch_conv_gemm<T>(err, cmd, stream, which == 1, handled);
    if (mag_iserr(st) || handled) return st;
    return which == 2 ? launch_conv_wgrad<T>(err, cmd, stream) : launch_conv<T>(err, cmd, stream, which == 1);
  }

  static mag_status_t conv_dispatch(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream, mag_i32_t which) {
    const mag_tensor_t *x = cmd.in[0];
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT32: return conv_dispatch_typed<mag_f32_t>(err, cmd, stream, which);
      case MAG_DTYPE_FLOAT16: return conv_dispatch_typed<half>(err, cmd, stream, which);
      case MAG_DTYPE_BFLOAT16: return conv_dispatch_typed<__nv_bfloat16>(err, cmd, stream, which);
      case MAG_DTYPE_FLOAT8_E4M3FN: return conv_dispatch_typed<__nv_fp8_e4m3>(err, cmd, stream, which);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: conv: unsupported dtype: %s.", mag_type_trait(x->meta.dtype)->name);
    }
  }

  mag_status_t conv_op_conv(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    return conv_dispatch(err, cmd, stream, 0);
  }

  mag_status_t conv_op_conv_transpose(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    return conv_dispatch(err, cmd, stream, 1);
  }

  mag_status_t conv_op_conv_wgrad(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    return conv_dispatch(err, cmd, stream, 2);
  }
}
