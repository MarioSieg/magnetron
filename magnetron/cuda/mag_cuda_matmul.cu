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

#include "mag_cuda_matmul.cuh"
#include "mag_cuda_gemm.cuh"
#include "mag_cuda_tma.cuh"
#include "mag_cuda_unary.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <numeric>

namespace mag {
  struct gemm_kargs final {
    mag_i32_t M, N, K;
    mag_i32_t batch;
    mag_i32_t k_batch;
    mag_i32_t a_bcast, b_bcast;
    mag_i64_t lda, ldb, ldc;
    mag_i64_t a_bs, b_bs, c_bs;
    mag_i64_t a_kbs, b_kbs;
    const void *a;
    const void *b;
    void *c;
    const void *bias;
  };

  [[nodiscard]] static gemm_kargs make_kargs(const gemm_desc &d) noexcept {
    gemm_kargs k {};
    k.M = static_cast<mag_i32_t>(d.M);
    k.N = static_cast<mag_i32_t>(d.N);
    k.K = static_cast<mag_i32_t>(d.K);
    k.batch = static_cast<mag_i32_t>(d.batch);
    k.k_batch = static_cast<mag_i32_t>(d.k_batch);
    k.a_bcast = d.a_bstride == 0;
    k.b_bcast = d.b_bstride == 0;
    k.lda = d.lda;
    k.ldb = d.ldb;
    k.ldc = d.ldc;
    k.a_bs = d.a_bstride;
    k.b_bs = d.b_bstride;
    k.c_bs = d.c_bstride;
    k.a_kbs = d.a_kbstride;
    k.b_kbs = d.b_kbstride;
    k.a = d.a;
    k.b = d.b;
    k.c = d.c;
    k.bias = d.bias;
    return k;
  }

  [[nodiscard]] static mag_i64_t tensor_batch_total(const mag_tensor_t *tensor) noexcept {
    mag_i64_t ra = tensor->meta.coords.rank;
    if (ra <= 2) return 1;
    mag_i64_t batch = 1;
    for (mag_i64_t i=0; i < ra-2; ++i)
      batch *= tensor->meta.coords.shape[i];
    return batch;
  }

  bool tcgen05_disabled() noexcept {
    static const bool disabled = [] {
      const char *v = std::getenv("MAG_CUDA_DISABLE_TCGEN05");
      return v && *v && !(v[0] == '0' && !v[1]);
    }();
    return disabled;
  }

  template <typename T>
  static __device__ __forceinline__ void store_f32x2(T *o, mag_f32_t x, mag_f32_t y);

  template <>
  __device__ __forceinline__ void store_f32x2<half>(half *o, mag_f32_t x, mag_f32_t y) {
    *reinterpret_cast<half2 *>(o) = __floats2half2_rn(x, y);
  }

  template <>
  __device__ __forceinline__ void store_f32x2<__nv_bfloat16>(__nv_bfloat16 *o, mag_f32_t x, mag_f32_t y) {
    *reinterpret_cast<__nv_bfloat162 *>(o) = __floats2bfloat162_rn(x, y);
  }

  /* One warp writes a 16x16 fp32 accumulator tile (row-major in shared memory) to C. */
  template <typename T>
  static __device__ __forceinline__ void store_tile_16x16(
    T *__restrict__ c,
    const T *__restrict__ bias,
    mag_i32_t M, mag_i32_t N, mag_i64_t ldc,
    mag_i32_t base_row, mag_i32_t base_col,
    const mag_f32_t *__restrict__ c_ptr,
    mag_i32_t lane
  ) {
    #pragma unroll
    for (mag_i32_t i=lane<<1; i < 256; i += 64) {
      mag_i32_t row = i>>4;
      mag_i32_t col = i&15;
      mag_i32_t g_row = base_row + row;
      mag_i32_t g_col = base_col + col;
      if (g_row >= M || g_col >= N) continue;
      mag_f32_t b = bias ? static_cast<mag_f32_t>(bias[g_row]) : 0.0f;
      T *dst = c + static_cast<mag_i64_t>(g_row)*ldc + g_col;
      mag_f32_t v0 = c_ptr[i] + b;
      mag_f32_t v1 = c_ptr[i+1] + b;
      if (g_col+1 < N && !(3 & reinterpret_cast<uintptr_t>(dst))) {
        store_f32x2<T>(dst, v0, v1);
      } else {
        dst[0] = static_cast<T>(v0);
        if (g_col+1 < N) dst[1] = static_cast<T>(v1);
      }
    }
  }

  /* ---- TMA + WMMA kernel (sm_90+) ------------------------------------------------------------ */

  struct barrier final {
    mag_u64_t bar;

    __device__ void init(const mag_u32_t &count) {
      asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(static_cast<mag_u32_t>(__cvta_generic_to_shared(this))), "r"(count) : "memory");
    }

    __device__ static void fence_proxy_async_shared_cta() {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }

    __device__ void cp_async_bulk_tensor_3d(void *dst, const void *tmap, const mag_i32_t (&coords)[3]) {
      asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(static_cast<mag_u32_t>(__cvta_generic_to_shared(dst))),
        "l"(tmap),
        "r"(coords[0]), "r"(coords[1]), "r"(coords[2]),
        "r"(static_cast<mag_u32_t>(__cvta_generic_to_shared(this)))
        : "memory"
      );
    }

    __device__ void arrive_expect_tx(const mag_u32_t &tx) {
      [[maybe_unused]] mag_u64_t state;
      asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;"
        : "=l"(state)
        : "r"(static_cast<mag_u32_t>(__cvta_generic_to_shared(this))), "r"(tx)
        : "memory"
      );
    }

    [[nodiscard]] __device__ bool try_wait_parity(const mag_u32_t &phase_parity){
      mag_u32_t wait_completed;
      asm volatile(
        "{\n"
        ".reg .pred PROT;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 PROT, [%1], %2;\n"
        "selp.b32 %0, 1, 0, PROT;\n"
        "}"
        : "=r"(wait_completed)
        : "r"(static_cast<mag_u32_t>(__cvta_generic_to_shared(this))), "r"(phase_parity)
        : "memory"
      );
      return static_cast<bool>(wait_completed);
    }

    __device__ void arrive(){
      [[maybe_unused]] mag_u64_t state;
      asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 %0, [%1];"
        : "=l"(state)
        : "r"(static_cast<mag_u32_t>(__cvta_generic_to_shared(this)))
        : "memory"
      );
    }
  };
  static_assert(sizeof(barrier) == sizeof(mag_u64_t));

  /* TA: A stored [K][M] (MN-major), TB: B stored [N][K] (K-major). Grid (n_tiles, m_tiles, batch). */
  template <typename T, bool TA, bool TB, mag_i32_t BM, mag_i32_t BN, mag_i32_t BK, mag_i32_t WT_M, mag_i32_t WT_N, mag_i32_t STAGES>
  __global__ static void matmul_kernel_wmma(
    const __grid_constant__ gemm_kargs args,
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b
  ) {
    using namespace nvcuda;

    static_assert(BK % 16 == 0, "BK must be a multiple of 16 for wmma 16x16x16");
    static_assert((BM&15) == 0);
    static_assert((BN&15) == 0);
    static constexpr mag_i32_t TM = BM>>4;  /* 16x16 accumulator tiles spanning the block tile */
    static constexpr mag_i32_t TN = BN>>4;
    static_assert(TM%WT_M == 0 && TN%WT_N == 0, "warp tile must divide the block tile");
    static constexpr mag_i32_t WARPS_M = TM/WT_M;
    static constexpr mag_i32_t WARPS_N = TN/WT_N;
    static constexpr mag_i32_t PRODUCER_WARPS = 1;
    static constexpr mag_i32_t CONSUMER_WARPS = WARPS_M*WARPS_N;
    static constexpr mag_i32_t TOTAL_WARPS = PRODUCER_WARPS + CONSUMER_WARPS;
    static constexpr mag_i32_t BLOCK_THREADS = TOTAL_WARPS<<5;
    static constexpr mag_i32_t A_SIZE = BM*BK;
    static constexpr mag_i32_t B_SIZE = BK*BN;

    static_assert(BLOCK_THREADS <= 1024);
    static_assert(CONSUMER_WARPS > 0);

    /* Each warp owns a WT_M x WT_N grid of 16x16 accumulators, so one k-step costs
       WT_M+WT_N fragment loads and yields WT_M*WT_N mma ops. Keeping that ratio well
       above 1 is what keeps the tensor cores fed instead of the shared memory pipe. */
    using a_layout = std::conditional_t<TA, wmma::col_major, wmma::row_major>;
    using b_layout = std::conditional_t<TB, wmma::col_major, wmma::row_major>;

    mag_i32_t batch = blockIdx.z;
    if (batch >= args.batch) return;
    const mag_i32_t M = args.M, N = args.N, K = args.K;

    mag_i32_t tile_m = blockIdx.y*BM;
    mag_i32_t tile_n = blockIdx.x*BN;
    mag_i32_t tid = threadIdx.x;
    mag_i32_t lane = tid&31;
    mag_i32_t warp_id = tid>>5;
    bool is_producer = warp_id == 0;
    mag_i32_t consumer_warp = warp_id-1;

    T *__restrict__ c_batch = static_cast<T *>(args.c) + static_cast<mag_i64_t>(batch)*args.c_bs;
    extern __shared__ __align__(128) mag_u8_t smem_raw[];
    __shared__ barrier a_bar[STAGES];
    __shared__ barrier b_bar[STAGES];
    __shared__ barrier done_bar[STAGES];
    auto *a_smem = reinterpret_cast<T *>(smem_raw);
    auto *b_smem = a_smem + STAGES*A_SIZE;

    if (tid == 0) {
      #pragma unroll
      for (mag_i32_t s=0; s < STAGES; ++s) {
        a_bar[s].init(1);
        b_bar[s].init(1);
        done_bar[s].init(CONSUMER_WARPS);
      }
      barrier::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    const mag_i32_t k_tiles = (K + BK - 1)/BK;
    const mag_i32_t k_iters = k_tiles*args.k_batch;

    auto init_tma_coords = [=](mag_i32_t it, mag_i32_t (&ca)[3], mag_i32_t (&cb)[3]) -> void {
      mag_i32_t kb = it / k_tiles;
      mag_i32_t k0 = (it - kb*k_tiles)*BK;
      mag_i32_t zsel = args.k_batch > 1 ? kb : batch;
      mag_i32_t za = args.a_bcast ? 0 : zsel;
      mag_i32_t zb = args.b_bcast ? 0 : zsel;
      if constexpr (!TA) { ca[0] = k0; ca[1] = tile_m; ca[2] = za; }  /* dims {K, M, batch}, box {BK, BM, 1} */
      else { ca[0] = tile_m; ca[1] = k0; ca[2] = za; }                 /* dims {M, K, batch}, box {BM, BK, 1} */
      if constexpr (!TB) { cb[0] = tile_n; cb[1] = k0; cb[2] = zb; }  /* dims {N, K, batch}, box {BN, BK, 1} */
      else { cb[0] = k0; cb[1] = tile_n; cb[2] = zb; }                 /* dims {K, N, batch}, box {BK, BN, 1} */
    };

    auto issue_tma_stage = [&](mag_i32_t stage, mag_i32_t it) -> void {
      if (!is_producer || lane != 0) return;
      auto *a_buf = a_smem + stage*A_SIZE;
      auto *b_buf = b_smem + stage*B_SIZE;
      mag_i32_t a_coords[3];
      mag_i32_t b_coords[3];
      init_tma_coords(it, a_coords, b_coords);
      a_bar[stage].cp_async_bulk_tensor_3d(a_buf, &map_a, a_coords);
      a_bar[stage].arrive_expect_tx(sizeof(T)*A_SIZE);
      b_bar[stage].cp_async_bulk_tensor_3d(b_buf, &map_b, b_coords);
      b_bar[stage].arrive_expect_tx(sizeof(T)*B_SIZE);
    };
    auto wait_stage_ready = [&](mag_i32_t stage, mag_i32_t phase) -> void {
      while (!a_bar[stage].try_wait_parity(phase));
      while (!b_bar[stage].try_wait_parity(phase));
    };
    auto producer_wait_stage_reusable = [&](mag_i32_t stage, mag_i32_t phase) -> void {
      if (!is_producer || lane != 0) return;
      while (!done_bar[stage].try_wait_parity(phase));
    };
    auto consumer_mark_stage_done = [&](mag_i32_t stage) -> void {
      if (is_producer || lane != 0) return;
      done_bar[stage].arrive();
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, mag_f32_t> c_frag[WT_M][WT_N];
    #pragma unroll
    for (mag_i32_t i=0; i < WT_M; ++i)
      #pragma unroll
      for (mag_i32_t j=0; j < WT_N; ++j)
        wmma::fill_fragment(c_frag[i][j], 0.0f);
    mag_i32_t warp_m0 = is_producer ? 0 : (consumer_warp/WARPS_N)*WT_M;
    mag_i32_t warp_n0 = is_producer ? 0 : (consumer_warp%WARPS_N)*WT_N;

    auto compute_stage = [&](mag_i32_t stage) -> void {
      if (is_producer) return;
      auto *a_buf = a_smem + stage*A_SIZE;
      auto *b_buf = b_smem + stage*B_SIZE;
      #pragma unroll
      for (mag_i32_t kk = 0; kk < BK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, a_layout> a_frag[WT_M];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, b_layout> b_frag[WT_N];
        #pragma unroll
        for (mag_i32_t i=0; i < WT_M; ++i) {
          mag_i32_t mt = (warp_m0 + i)<<4;
          if constexpr (!TA) wmma::load_matrix_sync(a_frag[i], a_buf + mt*BK + kk, BK);
          else wmma::load_matrix_sync(a_frag[i], a_buf + kk*BM + mt, BM);
        }
        #pragma unroll
        for (mag_i32_t j=0; j < WT_N; ++j) {
          mag_i32_t nt = (warp_n0 + j)<<4;
          if constexpr (!TB) wmma::load_matrix_sync(b_frag[j], b_buf + kk*BN + nt, BN);
          else wmma::load_matrix_sync(b_frag[j], b_buf + nt*BK + kk, BK);
        }
        #pragma unroll
        for (mag_i32_t i=0; i < WT_M; ++i)
          #pragma unroll
          for (mag_i32_t j=0; j < WT_N; ++j)
            wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
      }
    };

    mag_i32_t prefetch = k_iters < STAGES ? k_iters : STAGES;
    if (is_producer && lane == 0) {
      #pragma unroll
      for (mag_i32_t s=0; s < STAGES; ++s) {
        if (s < prefetch) issue_tma_stage(s, s);
      }
    }
    for (mag_i32_t it=0; it < k_iters; ++it) {
      mag_i32_t stage = it % STAGES;
      mag_i32_t phase = (it / STAGES) & 1;
      mag_i32_t next_it = it + STAGES;
      if (!is_producer) {
        wait_stage_ready(stage, phase);
        compute_stage(stage);
        __syncwarp();
        consumer_mark_stage_done(stage);
      }
      if (is_producer && lane == 0 && next_it < k_iters) {
        producer_wait_stage_reusable(stage, phase);
        issue_tma_stage(stage, next_it);
      }
    }
    __syncthreads();
    auto *c_smem = reinterpret_cast<mag_f32_t *>(smem_raw);
    if (!is_producer) {
      auto *c_ptr = c_smem + (consumer_warp<<8);
      const auto *bias = static_cast<const T *>(args.bias);
      #pragma unroll
      for (mag_i32_t i=0; i < WT_M; ++i) {
        #pragma unroll
        for (mag_i32_t j=0; j < WT_N; ++j) {
          wmma::store_matrix_sync(c_ptr, c_frag[i][j], 16, wmma::mem_row_major);
          __syncwarp();
          store_tile_16x16<T>(c_batch, bias, M, N, args.ldc, tile_m + ((warp_m0 + i)<<4), tile_n + ((warp_n0 + j)<<4), c_ptr, lane);
          __syncwarp();
        }
      }
    }
  }

  template <typename T>
  static mag_status_t launch_matmul_kernel_wmma(mag_error_t *err, const gemm_desc &d, cudaStream_t stream) {
    static_assert(std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, half>);
    static constexpr mag_i32_t BM = 128;
    static constexpr mag_i32_t BN = 128;
    static constexpr mag_i32_t BK = 32;
    static constexpr mag_i32_t WT_M = 4;  /* 4x2 accumulators per warp: 8 mma per 6 fragment loads */
    static constexpr mag_i32_t WT_N = 2;
    static constexpr mag_i32_t STAGES = 3;
    static constexpr mag_i32_t CONSUMER_WARPS = ((BM>>4)/WT_M)*((BN>>4)/WT_N);
    static constexpr mag_i32_t BLOCK_THREADS = (1 + CONSUMER_WARPS)*32;
    mag_i32_t max_smem_real;
    mag_i32_t device;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&max_smem_real, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    /* The epilogue aliases the A/B staging buffer, so the block only pays for the larger of the two. */
    size_t smem = std::max(sizeof(T)*STAGES*(BM*BK + BN*BK), sizeof(mag_f32_t)*(CONSUMER_WARPS<<8));
    if (smem > (unsigned)max_smem_real)
      return mag_set_error(err, MAG_ERR_OP, "cuda: matmul shared memory requirement (%u bytes) exceeds device limit (%d bytes).", static_cast<unsigned>(smem), max_smem_real);

    const bool kb = d.k_batch > 1;
    const mag_i64_t nb = kb ? d.k_batch : d.batch;
    const mag_i64_t a_bs = kb ? d.a_kbstride : d.a_bstride;
    const mag_i64_t b_bs = kb ? d.b_kbstride : d.b_bstride;
    const mag_i64_t a_batch = a_bs ? nb : 1;
    const mag_i64_t b_batch = b_bs ? nb : 1;
    const bool TA = !d.a_kmajor;
    const bool TB = d.b_kmajor;
    CUtensorMap map_a {}, map_b {};
    bool ok_a = !TA
      ? tma::encode_operand_3d<T>(map_a, d.a, d.M, d.K, d.lda, a_batch, a_bs, BK, BM, CU_TENSOR_MAP_SWIZZLE_NONE)
      : tma::encode_operand_3d<T>(map_a, d.a, d.K, d.M, d.lda, a_batch, a_bs, BM, BK, CU_TENSOR_MAP_SWIZZLE_NONE);
    bool ok_b = !TB
      ? tma::encode_operand_3d<T>(map_b, d.b, d.K, d.N, d.ldb, b_batch, b_bs, BN, BK, CU_TENSOR_MAP_SWIZZLE_NONE)
      : tma::encode_operand_3d<T>(map_b, d.b, d.N, d.K, d.ldb, b_batch, b_bs, BK, BN, CU_TENSOR_MAP_SWIZZLE_NONE);
    if (mag_unlikely(!ok_a || !ok_b))
      return mag_set_error(err, MAG_ERR_BACKEND, "cuda: matmul: failed to encode TMA descriptors.");

    gemm_kargs args = make_kargs(d);
    args.a_bcast = a_batch == 1;
    args.b_bcast = b_batch == 1;
    dim3 grid_dim(static_cast<unsigned>((d.N + BN-1)/BN), static_cast<unsigned>((d.M + BM-1)/BM), static_cast<unsigned>(d.batch));
    dim3 block_dim(BLOCK_THREADS, 1, 1);
    auto launch = [&](auto *kernel) -> void {
      mag_assert2(smem <= MAG_I32_MAX);
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<mag_i32_t>(smem));
      kernel<<<grid_dim, block_dim, smem, stream>>>(args, map_a, map_b);
    };
    if (!TA && !TB) launch(matmul_kernel_wmma<T, false, false, BM, BN, BK, WT_M, WT_N, STAGES>);
    else if (!TA && TB) launch(matmul_kernel_wmma<T, false, true, BM, BN, BK, WT_M, WT_N, STAGES>);
    else if (TA && !TB) launch(matmul_kernel_wmma<T, true, false, BM, BN, BK, WT_M, WT_N, STAGES>);
    else launch(matmul_kernel_wmma<T, true, true, BM, BN, BK, WT_M, WT_N, STAGES>);
    mag_cu_rt_check(err, cudaGetLastError(), "matmul: wmma kernel launch failed");
    return MAG_OK;
  }

  /* ---- Scalar fallback (fp32 and unaligned corner cases) ------------------------------------- */

  template <typename T, bool TA, bool TB, mag_i32_t BM, mag_i32_t BN, mag_i32_t BK, mag_i32_t TM, mag_i32_t TN>
  __global__ static void matmul_kernel_fallback(const __grid_constant__ gemm_kargs args) {
    static constexpr mag_i32_t A_SIZE = BM*BK;
    static constexpr mag_i32_t B_SIZE = BK*BN;
    static constexpr mag_i32_t STAGES = 2;
    extern __shared__ mag_u8_t smem[];
    auto *a_smem = reinterpret_cast<T *>(smem);
    auto *b_smem = reinterpret_cast<T *>(smem) + STAGES*A_SIZE;
    mag_i32_t batch = blockIdx.z;
    if (batch >= args.batch) return;
    const mag_i32_t M = args.M, N = args.N, K = args.K;
    const auto *bx = static_cast<const T *>(args.a) + static_cast<mag_i64_t>(batch)*args.a_bs;
    const auto *by = static_cast<const T *>(args.b) + static_cast<mag_i64_t>(batch)*args.b_bs;
    auto *br = static_cast<T *>(args.c) + static_cast<mag_i64_t>(batch)*args.c_bs;
    const auto *bias = static_cast<const T *>(args.bias);
    const mag_i64_t a_row_stride = TA ? 1 : args.lda;
    const mag_i64_t a_col_stride = TA ? args.lda : 1;
    const mag_i64_t b_row_stride = TB ? 1 : args.ldb;
    const mag_i64_t b_col_stride = TB ? args.ldb : 1;
    mag_i32_t tile_m = blockIdx.y * BM;
    mag_i32_t tile_n = blockIdx.x * BN;
    mag_i32_t tx = threadIdx.x;
    mag_i32_t ty = threadIdx.y;
    mag_i32_t tid = threadIdx.y*blockDim.x + threadIdx.x;
    mag_i32_t nthreads = blockDim.x*blockDim.y;
    mag_i32_t local_m0 = ty * TM;
    mag_i32_t local_n0 = tx * TN;
    mag_f32_t acc[TM][TN] = {};
    auto load_stage = [&](mag_i32_t stage, mag_i32_t k0, const T *ax, const T *bxx) {
      auto *a_buf = a_smem + stage*A_SIZE;
      auto *b_buf = b_smem + stage*B_SIZE;
      #pragma unroll
      for (mag_i32_t i=tid; i < A_SIZE; i += nthreads) {
        mag_i32_t row = i / BK;
        mag_i32_t col = i % BK;
        mag_i32_t g_row = tile_m + row;
        mag_i32_t g_col = k0 + col;
        a_buf[i] = g_row < M && g_col < K ? ax[g_row*a_row_stride + g_col*a_col_stride] : T{};
      }
      #pragma unroll
      for (mag_i32_t i=tid; i < B_SIZE; i += nthreads) {
        mag_i32_t row = i / BN;
        mag_i32_t col = i % BN;
        mag_i32_t g_row = k0 + row;
        mag_i32_t g_col = tile_n + col;
        b_buf[i] = g_row < K && g_col < N ? bxx[g_row*b_row_stride + g_col*b_col_stride] : T{};
      }
    };

    auto compute_stage = [&](mag_i32_t stage) {
      auto *a_buf = a_smem + stage*A_SIZE;
      auto *b_buf = b_smem + stage*B_SIZE;
      #pragma unroll
      for (mag_i32_t kk=0; kk < BK; ++kk) {
        mag_f32_t a_frag[TM];
        mag_f32_t b_frag[TN];
        #pragma unroll
        for (mag_i32_t i=0; i < TM; ++i) a_frag[i] = static_cast<mag_f32_t>(a_buf[(local_m0 + i)*BK + kk]);
        #pragma unroll
        for (mag_i32_t i=0; i < TN; ++i) b_frag[i] = static_cast<mag_f32_t>(b_buf[kk*BN + (local_n0 + i)]);
        #pragma unroll
        for (mag_i32_t i=0; i < TM; ++i)
          #pragma unroll
          for (mag_i32_t j=0; j < TN; ++j)
            acc[i][j] += a_frag[i] * b_frag[j];
      }
    };

    for (mag_i32_t kb=0; kb < args.k_batch; ++kb) {
      const T *ax = bx + static_cast<mag_i64_t>(kb)*args.a_kbs;
      const T *bxx = by + static_cast<mag_i64_t>(kb)*args.b_kbs;
      mag_i32_t k0 = 0;
      mag_i32_t stage = 0;
      load_stage(stage, k0, ax, bxx);
      __syncthreads();
      for (; k0 < K; k0 += BK) {
        mag_i32_t next_k0 = k0 + BK;
        mag_i32_t next_stage = stage^1;
        if (next_k0 < K)
          load_stage(next_stage, next_k0, ax, bxx);
        compute_stage(stage);
        __syncthreads();
        stage = next_stage;
      }
    }

    #pragma unroll
    for (mag_i32_t i=0; i < TM; ++i) {
      mag_i32_t g_row = tile_m + local_m0 + i;
      if (g_row >= M) continue;
      mag_f32_t b = bias ? static_cast<mag_f32_t>(bias[g_row]) : 0.0f;
      #pragma unroll
      for (mag_i32_t j=0; j < TN; ++j) {
        mag_i32_t g_col = tile_n + local_n0 + j;
        if (g_col >= N) continue;
        br[static_cast<mag_i64_t>(g_row)*args.ldc + g_col] = static_cast<T>(acc[i][j] + b);
      }
    }
  }

  /* ---- WMMA kernel with plain vectorized global loads (any alignment) ----------------------- */

  template <typename T, bool TA, bool TB, mag_i32_t BM, mag_i32_t BN, mag_i32_t BK, mag_i32_t WARPS_M, mag_i32_t WARPS_N>
  __global__ static void matmul_kernel_fallback_mma(const __grid_constant__ gemm_kargs args) {
    using namespace nvcuda;
    static_assert(std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, half>);
    static_assert(BM % (16*WARPS_M) == 0 && BN % (16*WARPS_N) == 0 && BK % 16 == 0);
    static constexpr mag_i32_t WT_M = BM/(16*WARPS_M);
    static constexpr mag_i32_t WT_N = BN/(16*WARPS_N);
    static constexpr mag_i32_t NTHREADS = WARPS_M*WARPS_N*32;
    static constexpr mag_i32_t A_SIZE = BM*BK;
    static constexpr mag_i32_t B_SIZE = BK*BN;
    static constexpr mag_i32_t STAGES = 2;
    using a_layout = std::conditional_t<TA, wmma::col_major, wmma::row_major>;
    using b_layout = std::conditional_t<TB, wmma::col_major, wmma::row_major>;
    extern __shared__ __align__(128) mag_u8_t smem_raw[];
    auto *a_smem = reinterpret_cast<T *>(smem_raw);
    auto *b_smem = a_smem + STAGES*A_SIZE;
    mag_i32_t batch = blockIdx.z;
    if (batch >= args.batch) return;
    const mag_i32_t M = args.M, N = args.N, K = args.K;
    const auto *bx = static_cast<const T *>(args.a) + static_cast<mag_i64_t>(batch)*args.a_bs;
    const auto *by = static_cast<const T *>(args.b) + static_cast<mag_i64_t>(batch)*args.b_bs;
    T *c_batch = static_cast<T *>(args.c) + static_cast<mag_i64_t>(batch)*args.c_bs;
    mag_i32_t tile_m = blockIdx.y*BM;
    mag_i32_t tile_n = blockIdx.x*BN;
    mag_i32_t tid = threadIdx.x;
    mag_i32_t lane = tid&31;
    mag_i32_t warp = tid>>5;
    mag_i32_t warp_m0 = (warp / WARPS_N)*WT_M;
    mag_i32_t warp_n0 = (warp % WARPS_N)*WT_N;
    const mag_i64_t a_pitch = args.lda;
    const mag_i32_t a_rows_total = TA ? K : M;
    const mag_i32_t a_cols_total = TA ? M : K;
    const mag_i64_t b_pitch = args.ldb;
    const mag_i32_t b_rows_total = TB ? N : K;
    const mag_i32_t b_cols_total = TB ? K : N;
    auto vec_width = [](mag_i64_t pitch, const void *base) -> mag_i32_t {
      if (!(pitch & 7) && !(reinterpret_cast<uintptr_t>(base) & 15)) return 8;
      if (!(pitch & 1) && !(reinterpret_cast<uintptr_t>(base) & 3)) return 2;
      return 1;
    };
    auto load_tile = [&]<mag_i32_t ROWS, mag_i32_t COLS, mag_i32_t V>(T *dst, const T *src, mag_i64_t pitch, mag_i32_t row0, mag_i32_t col0, mag_i32_t rows_total, mag_i32_t cols_total) {
      static_assert(COLS % V == 0 && (ROWS*COLS/V) % NTHREADS == 0);
      using vec_t = std::conditional_t<V == 8, uint4, std::conditional_t<V == 2, mag_u32_t, T>>;
      static constexpr mag_i32_t PER_THREAD = ROWS*COLS/V/NTHREADS;
      static constexpr mag_i32_t VEC_COLS = COLS/V;
      vec_t v[PER_THREAD];
      #pragma unroll
      for (mag_i32_t t=0; t < PER_THREAD; ++t) {
        mag_i32_t i = tid + t*NTHREADS;
        mag_i32_t row = i / VEC_COLS;
        mag_i32_t col = (i % VEC_COLS)*V;
        mag_i32_t grow = row0 + row;
        mag_i32_t gcol = col0 + col;
        v[t] = vec_t {};
        if (grow < rows_total && gcol < cols_total)
          v[t] = *reinterpret_cast<const vec_t *>(src + static_cast<mag_i64_t>(grow)*pitch + gcol);
      }
      #pragma unroll
      for (mag_i32_t t=0; t < PER_THREAD; ++t) {
        mag_i32_t i = tid + t*NTHREADS;
        mag_i32_t row = i / VEC_COLS;
        mag_i32_t col = (i % VEC_COLS)*V;
        *reinterpret_cast<vec_t *>(dst + row*COLS + col) = v[t];
      }
    };
    auto load_tile_any = [&]<mag_i32_t ROWS, mag_i32_t COLS>(T *dst, const T *src, mag_i64_t pitch, mag_i32_t row0, mag_i32_t col0, mag_i32_t rows_total, mag_i32_t cols_total, mag_i32_t vec) {
      if (vec == 8) load_tile.template operator()<ROWS, COLS, 8>(dst, src, pitch, row0, col0, rows_total, cols_total);
      else if (vec == 2) load_tile.template operator()<ROWS, COLS, 2>(dst, src, pitch, row0, col0, rows_total, cols_total);
      else load_tile.template operator()<ROWS, COLS, 1>(dst, src, pitch, row0, col0, rows_total, cols_total);
    };

    auto load_stage = [&](mag_i32_t stage, mag_i32_t k0, const T *ax, const T *bxx, mag_i32_t a_vec, mag_i32_t b_vec) {
      T *a_buf = a_smem + stage*A_SIZE;
      T *b_buf = b_smem + stage*B_SIZE;
      if constexpr (!TA) load_tile_any.template operator()<BM, BK>(a_buf, ax, a_pitch, tile_m, k0, a_rows_total, a_cols_total, a_vec);
      else load_tile_any.template operator()<BK, BM>(a_buf, ax, a_pitch, k0, tile_m, a_rows_total, a_cols_total, a_vec);
      if constexpr (!TB) load_tile_any.template operator()<BK, BN>(b_buf, bxx, b_pitch, k0, tile_n, b_rows_total, b_cols_total, b_vec);
      else load_tile_any.template operator()<BN, BK>(b_buf, bxx, b_pitch, tile_n, k0, b_rows_total, b_cols_total, b_vec);
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, mag_f32_t> c_frag[WT_M][WT_N];
    #pragma unroll
    for (mag_i32_t i=0; i < WT_M; ++i) {
      #pragma unroll
      for (mag_i32_t j=0; j < WT_N; ++j)
        wmma::fill_fragment(c_frag[i][j], 0.0f);
    }

    auto compute_stage = [&](mag_i32_t stage) {
      const T *a_buf = a_smem + stage*A_SIZE;
      const T *b_buf = b_smem + stage*B_SIZE;
      #pragma unroll
      for (mag_i32_t kk=0; kk < BK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, a_layout> a_frag[WT_M];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, b_layout> b_frag[WT_N];
        #pragma unroll
        for (mag_i32_t i=0; i < WT_M; ++i) {
          mag_i32_t mt = (warp_m0 + i)<<4;
          if constexpr (!TA) wmma::load_matrix_sync(a_frag[i], a_buf + mt*BK + kk, BK);
          else wmma::load_matrix_sync(a_frag[i], a_buf + kk*BM + mt, BM);
        }
        #pragma unroll
        for (mag_i32_t j=0; j < WT_N; ++j) {
          mag_i32_t nt = (warp_n0 + j)<<4;
          if constexpr (!TB) wmma::load_matrix_sync(b_frag[j], b_buf + kk*BN + nt, BN);
          else wmma::load_matrix_sync(b_frag[j], b_buf + nt*BK + kk, BK);
        }
        #pragma unroll
        for (mag_i32_t i=0; i < WT_M; ++i) {
          #pragma unroll
          for (mag_i32_t j=0; j < WT_N; ++j)
            wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
        }
      }
    };

    for (mag_i32_t kb=0; kb < args.k_batch; ++kb) {
      const T *ax = bx + static_cast<mag_i64_t>(kb)*args.a_kbs;
      const T *bxx = by + static_cast<mag_i64_t>(kb)*args.b_kbs;
      const mag_i32_t a_vec = vec_width(a_pitch, ax);
      const mag_i32_t b_vec = vec_width(b_pitch, bxx);
      mag_i32_t stage = 0;
      load_stage(stage, 0, ax, bxx, a_vec, b_vec);
      __syncthreads();
      for (mag_i32_t k0=0; k0 < K; k0 += BK) {
        mag_i32_t next_k0 = k0 + BK;
        mag_i32_t next_stage = stage^1;
        if (next_k0 < K)
          load_stage(next_stage, next_k0, ax, bxx, a_vec, b_vec);
        compute_stage(stage);
        __syncthreads();
        stage = next_stage;
      }
    }
    auto *c_ptr = reinterpret_cast<mag_f32_t *>(smem_raw) + (warp<<8);
    const auto *bias = static_cast<const T *>(args.bias);
    #pragma unroll
    for (mag_i32_t i=0; i < WT_M; ++i) {
      #pragma unroll
      for (mag_i32_t j=0; j < WT_N; ++j) {
        wmma::store_matrix_sync(c_ptr, c_frag[i][j], 16, wmma::mem_row_major);
        __syncwarp();
        store_tile_16x16<T>(c_batch, bias, M, N, args.ldc, tile_m + ((warp_m0 + i)<<4), tile_n + ((warp_n0 + j)<<4), c_ptr, lane);
        __syncwarp();
      }
    }
  }

  template <typename T>
  static mag_status_t launch_matmul_kernel_fallback_mma(mag_error_t *err, const gemm_desc &d, cudaStream_t stream) {
    static constexpr mag_i32_t BM = 128;
    static constexpr mag_i32_t BN = 128;
    static constexpr mag_i32_t BK = 32;
    static constexpr mag_i32_t WARPS_M = 4;
    static constexpr mag_i32_t WARPS_N = 2;
    static constexpr mag_i32_t STAGES = 2;
    static constexpr mag_i32_t BLOCK_THREADS = WARPS_M*WARPS_N*32;
    dim3 grid_dim(static_cast<unsigned>((d.N + BN-1)/BN), static_cast<unsigned>((d.M + BM-1)/BM), static_cast<unsigned>(d.batch));
    dim3 block_dim(BLOCK_THREADS, 1, 1);
    mag_i32_t max_smem_real;
    mag_i32_t device;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&max_smem_real, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    size_t smem = std::max(sizeof(T)*STAGES*(BM*BK + BK*BN), sizeof(mag_f32_t)*(WARPS_M*WARPS_N<<8));
    if (smem > (unsigned)max_smem_real)
      return mag_set_error(err, MAG_ERR_OP, "cuda: matmul shared memory requirement (%u bytes) exceeds device limit (%d bytes).", static_cast<unsigned>(smem), max_smem_real);
    gemm_kargs args = make_kargs(d);
    const bool TA = !d.a_kmajor;
    const bool TB = d.b_kmajor;
    auto launch = [&](auto *kernel) -> void {
      mag_assert2(smem <= MAG_I32_MAX);
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<mag_i32_t>(smem));
      kernel<<<grid_dim, block_dim, smem, stream>>>(args);
    };
    if (!TA && !TB) launch(matmul_kernel_fallback_mma<T, false, false, BM, BN, BK, WARPS_M, WARPS_N>);
    else if (!TA && TB) launch(matmul_kernel_fallback_mma<T, false, true, BM, BN, BK, WARPS_M, WARPS_N>);
    else if (TA && !TB) launch(matmul_kernel_fallback_mma<T, true, false, BM, BN, BK, WARPS_M, WARPS_N>);
    else launch(matmul_kernel_fallback_mma<T, true, true, BM, BN, BK, WARPS_M, WARPS_N>);
    mag_cu_rt_check(err, cudaGetLastError(), "matmul: wmma fallback kernel launch failed");
    return MAG_OK;
  }

  template <typename T>
  static mag_status_t launch_matmul_kernel_fallback(mag_error_t *err, const gemm_desc &d, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, half>)
      return launch_matmul_kernel_fallback_mma<T>(err, d, stream);
    static constexpr mag_i32_t BM = 64;
    static constexpr mag_i32_t BN = 64;
    static constexpr mag_i32_t BK = 32;
    static constexpr mag_i32_t TM = 4;
    static constexpr mag_i32_t TN = 4;
    static constexpr mag_i32_t STAGES = 2;
    static constexpr mag_i32_t TRX = BN/TN;
    static constexpr mag_i32_t TRY = BM/TM;
    static_assert(TRX*TRY <= 1024);

    dim3 grid_dim(static_cast<unsigned>((d.N + BN-1)/BN), static_cast<unsigned>((d.M + BM-1)/BM), static_cast<unsigned>(d.batch));
    dim3 block_dim(TRX, TRY, 1);

    mag_i32_t max_smem_real;
    mag_i32_t device;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&max_smem_real, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    size_t smem = STAGES * (BM*BK + BN*BK) * sizeof(T);
    if (smem > (unsigned)max_smem_real)
      return mag_set_error(err, MAG_ERR_OP, "cuda: matmul shared memory requirement (%u bytes) exceeds device limit (%d bytes).", static_cast<unsigned>(smem), max_smem_real);
    gemm_kargs args = make_kargs(d);
    const bool TA = !d.a_kmajor;
    const bool TB = d.b_kmajor;
    auto launch = [&](auto *kernel) -> void {
      mag_assert2(smem <= MAG_I32_MAX);
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<mag_i32_t>(smem));
      kernel<<<grid_dim, block_dim, smem, stream>>>(args);
    };
    if (!TA && !TB) launch(matmul_kernel_fallback<T, false, false, BM, BN, BK, TM, TN>);
    else if (!TA && TB) launch(matmul_kernel_fallback<T, false, true, BM, BN, BK, TM, TN>);
    else if (TA && !TB) launch(matmul_kernel_fallback<T, true, false, BM, BN, BK, TM, TN>);
    else launch(matmul_kernel_fallback<T, true, true, BM, BN, BK, TM, TN>);
    mag_cu_rt_check(err, cudaGetLastError(), "matmul: fallback kernel launch failed");
    return MAG_OK;
  }

  bool gemm_supported(const gemm_desc &d) noexcept {
    if (d.dtype != MAG_DTYPE_FLOAT32 && d.dtype != MAG_DTYPE_FLOAT16 && d.dtype != MAG_DTYPE_BFLOAT16) return false;
    if (!d.a || !d.b || !d.c) return false;
    if (d.M < 0 || d.N < 0 || d.K < 0 || d.batch < 0 || d.k_batch < 1) return false;
    if (d.M > MAG_I32_MAX || d.N > MAG_I32_MAX || d.K > MAG_I32_MAX || d.batch > MAG_I32_MAX || d.k_batch > MAG_I32_MAX) return false;
    if (d.k_batch > 1 && d.batch != 1) return false;
    if (d.lda < (d.a_kmajor ? d.K : d.M) || d.ldb < (d.b_kmajor ? d.K : d.N) || d.ldc < d.N) return false;
    return true;
  }

  template <typename T>
  [[nodiscard]] static bool tma_compatible(const gemm_desc &d) noexcept {
    auto aligned = [](const void *p) noexcept -> bool { return !(15 & reinterpret_cast<uintptr_t>(p)); };
    auto pitch_ok = [](mag_i64_t n) noexcept -> bool { return !(15 & (n*static_cast<mag_i64_t>(sizeof(T)))); };
    return aligned(d.a) && aligned(d.b) && pitch_ok(d.lda) && pitch_ok(d.ldb)
      && pitch_ok(d.a_bstride) && pitch_ok(d.b_bstride) && pitch_ok(d.a_kbstride) && pitch_ok(d.b_kbstride)
      && d.M <= MAG_I32_MAX && d.N <= MAG_I32_MAX && d.K <= MAG_I32_MAX;
  }

  template <typename T>
  static mag_status_t gemm_dtype(mag_error_t *err, const physical_device &dev, const gemm_desc &d, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, __nv_bfloat16> || std::is_same_v<T, half>) {
#ifdef MAG_HAVE_CUDA_SM_100
      if (!tcgen05_disabled() && dev.has_features(device_features::tcgen05) && sm_100::gemm_supported(d, dev.compute_capability()))
        return sm_100::gemm(err, d, stream, dev.num_sms());
#endif
      if (dev.has_features(device_features::tma) && tma_compatible<T>(d))
        return launch_matmul_kernel_wmma<T>(err, d, stream);
    }
    return launch_matmul_kernel_fallback<T>(err, d, stream);
  }

  mag_status_t gemm(mag_error_t *err, const physical_device &dev, const gemm_desc &d, cudaStream_t stream) {
    if (mag_unlikely(!gemm_supported(d)))
      return mag_set_error(err, MAG_ERR_OP, "cuda: gemm: unsupported problem (dtype %s, M=%lld N=%lld K=%lld batch=%lld k_batch=%lld).",
        mag_type_trait(d.dtype)->name, static_cast<long long>(d.M), static_cast<long long>(d.N), static_cast<long long>(d.K),
        static_cast<long long>(d.batch), static_cast<long long>(d.k_batch));
    if (d.M == 0 || d.N == 0 || d.batch == 0) return MAG_OK;
    switch (d.dtype) {
      case MAG_DTYPE_FLOAT32: return gemm_dtype<mag_f32_t>(err, dev, d, stream);
      case MAG_DTYPE_FLOAT16: return gemm_dtype<half>(err, dev, d, stream);
      case MAG_DTYPE_BFLOAT16: return gemm_dtype<__nv_bfloat16>(err, dev, d, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: gemm: unsupported dtype %s.", mag_type_trait(d.dtype)->name);
    }
  }

  /* ---- GEMV (thin M, memory bound) ------------------------------------------------------------ */

  static constexpr mag_i64_t GEMV_MAX_THIN_M = 8;

  template <typename T>
  [[nodiscard]] static __device__ __forceinline__ mag_f32_t dot_vec16(const uint4 &a, const uint4 &b) {
    mag_f32_t s0 = 0.0f;
    mag_f32_t s1 = 0.0f;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const auto *p = reinterpret_cast<const __nv_bfloat162 *>(&a);
      const auto *q = reinterpret_cast<const __nv_bfloat162 *>(&b);
      #pragma unroll
      for (mag_i32_t i=0; i < 4; ++i) {
        float2 u = __bfloat1622float2(p[i]);
        float2 v = __bfloat1622float2(q[i]);
        s0 = __fmaf_rn(u.x, v.x, s0);
        s1 = __fmaf_rn(u.y, v.y, s1);
      }
    } else if constexpr (std::is_same_v<T, half>) {
      const auto *p = reinterpret_cast<const half2 *>(&a);
      const auto *q = reinterpret_cast<const half2 *>(&b);
      #pragma unroll
      for (mag_i32_t i=0; i < 4; ++i) {
        float2 u = __half22float2(p[i]);
        float2 v = __half22float2(q[i]);
        s0 = __fmaf_rn(u.x, v.x, s0);
        s1 = __fmaf_rn(u.y, v.y, s1);
      }
    } else {
      const auto *p = reinterpret_cast<const mag_f32_t *>(&a);
      const auto *q = reinterpret_cast<const mag_f32_t *>(&b);
      #pragma unroll
      for (mag_i32_t i=0; i < 4; i += 2) {
        s0 = __fmaf_rn(p[i], q[i], s0);
        s1 = __fmaf_rn(p[i+1], q[i+1], s1);
      }
    }
    return s0 + s1;
  }

  template <typename T>
  static __device__ __forceinline__ void unpack_vec16(const uint4 &v, mag_f32_t *o) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const auto *p = reinterpret_cast<const __nv_bfloat162 *>(&v);
      #pragma unroll
      for (mag_i32_t i=0; i < 4; ++i) {
        float2 u = __bfloat1622float2(p[i]);
        o[i<<1] = u.x;
        o[(i<<1)+1] = u.y;
      }
    } else if constexpr (std::is_same_v<T, half>) {
      const auto *p = reinterpret_cast<const half2 *>(&v);
      #pragma unroll
      for (mag_i32_t i=0; i < 4; ++i) {
        float2 u = __half22float2(p[i]);
        o[i<<1] = u.x;
        o[(i<<1)+1] = u.y;
      }
    } else {
      const auto *p = reinterpret_cast<const mag_f32_t *>(&v);
      #pragma unroll
      for (mag_i32_t i=0; i < 4; ++i) o[i] = p[i];
    }
  }

  /* One warp owns ROWS consecutive weight rows: 32 lanes sweep K in 16-byte strides, so a
     warp-step pulls ROWS*512 contiguous bytes with ROWS independent loads in flight, and the
     x fragment is fetched once and reused across all ROWS*MTILE dot products. The tail rows
     are clamped instead of predicated - they read live memory and are dropped at store time,
     which keeps the inner loop branch free. */
  template <typename T, mag_i32_t MTILE, mag_i32_t WARPS, mag_i32_t ROWS, bool VEC>
  static __global__ void __launch_bounds__(WARPS*32) gemv_wt_kernel(
    mag_i32_t M, mag_i32_t N, mag_i32_t K, mag_i32_t batch_total,
    mag_i64_t x_bs, mag_i64_t w_bs,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const T *__restrict__ bw
  ) {
    static constexpr mag_i32_t E = 16/sizeof(T);
    mag_i32_t batch = blockIdx.y;
    if (batch >= batch_total) return;
    bx += static_cast<mag_i64_t>(batch)*x_bs;
    bw += static_cast<mag_i64_t>(batch)*w_bs;
    br += static_cast<mag_i64_t>(batch)*M*N;
    mag_i32_t lane = threadIdx.x&31;
    mag_i32_t row0 = (blockIdx.x*WARPS + static_cast<mag_i32_t>(threadIdx.x>>5))*ROWS;
    if (row0 >= N) return;
    const T *wr[ROWS];
    #pragma unroll
    for (mag_i32_t r=0; r < ROWS; ++r)
      wr[r] = bw + static_cast<mag_i64_t>(::min(row0 + r, N-1))*K;
    const T *xr[MTILE];
    #pragma unroll
    for (mag_i32_t m=0; m < MTILE; ++m)
      xr[m] = bx + static_cast<mag_i64_t>(::min(m, M-1))*K;
    mag_f32_t acc[MTILE][ROWS] = {};
    if constexpr (VEC) {
      mag_i32_t kv = K/E;
      #pragma unroll 2
      for (mag_i32_t i=lane; i < kv; i += 32) {
        uint4 xv[MTILE];
        #pragma unroll
        for (mag_i32_t m=0; m < MTILE; ++m)
          xv[m] = __ldg(reinterpret_cast<const uint4 *>(xr[m]) + i);
        uint4 wv[ROWS];
        #pragma unroll
        for (mag_i32_t r=0; r < ROWS; ++r)
          wv[r] = __ldcs(reinterpret_cast<const uint4 *>(wr[r]) + i); /* streamed once, keep it out of L1 */
        #pragma unroll
        for (mag_i32_t m=0; m < MTILE; ++m)
          #pragma unroll
          for (mag_i32_t r=0; r < ROWS; ++r)
            acc[m][r] += dot_vec16<T>(xv[m], wv[r]);
      }
    } else {
      for (mag_i32_t k=lane; k < K; k += 32) {
        mag_f32_t xv[MTILE];
        #pragma unroll
        for (mag_i32_t m=0; m < MTILE; ++m) xv[m] = static_cast<mag_f32_t>(xr[m][k]);
        #pragma unroll
        for (mag_i32_t r=0; r < ROWS; ++r) {
          mag_f32_t w = static_cast<mag_f32_t>(wr[r][k]);
          #pragma unroll
          for (mag_i32_t m=0; m < MTILE; ++m) acc[m][r] = __fmaf_rn(xv[m], w, acc[m][r]);
        }
      }
    }
    #pragma unroll
    for (mag_i32_t m=0; m < MTILE; ++m) {
      #pragma unroll
      for (mag_i32_t r=0; r < ROWS; ++r) {
        mag_f32_t s = acc[m][r];
        #pragma unroll
        for (mag_i32_t off=16; off > 0; off >>= 1)
          s += __shfl_down_sync(0xffffffff, s, off);
        acc[m][r] = s;
      }
    }
    if (lane) return;
    #pragma unroll
    for (mag_i32_t m=0; m < MTILE; ++m) {
      if (m >= M) break;
      #pragma unroll
      for (mag_i32_t r=0; r < ROWS; ++r)
        if (row0 + r < N) br[static_cast<mag_i64_t>(m)*N + row0 + r] = static_cast<T>(acc[m][r]);
    }
  }

  template <typename T, mag_i32_t MTILE, mag_i32_t BLOCK, bool VEC>
  static __global__ void __launch_bounds__(BLOCK) gemv_wn_kernel(
    mag_i32_t M, mag_i32_t N, mag_i32_t K, mag_i32_t batch_total,
    mag_i64_t x_bs, mag_i64_t w_bs,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const T *__restrict__ bw
  ) {
    static constexpr mag_i32_t CPT = VEC ? 16/sizeof(T) : 1;
    mag_i32_t batch = blockIdx.y;
    if (batch >= batch_total) return;
    bx += static_cast<mag_i64_t>(batch)*x_bs;
    bw += static_cast<mag_i64_t>(batch)*w_bs;
    br += static_cast<mag_i64_t>(batch)*M*N;
    mag_i32_t col0 = (blockIdx.x*BLOCK + static_cast<mag_i32_t>(threadIdx.x))*CPT;
    if (col0 >= N) return;
    const T *xr[MTILE];
    #pragma unroll
    for (mag_i32_t m=0; m < MTILE; ++m)
      xr[m] = bx + static_cast<mag_i64_t>(::min(m, M-1))*K;
    mag_f32_t acc[MTILE][CPT] = {};
    bool vectorized = VEC && col0 + CPT <= N;
    if constexpr (VEC) {
      if (vectorized) {
        #pragma unroll 4
        for (mag_i32_t k=0; k < K; ++k) {
          uint4 wv = __ldcs(reinterpret_cast<const uint4 *>(bw + static_cast<mag_i64_t>(k)*N + col0));
          mag_f32_t w[CPT];
          unpack_vec16<T>(wv, w);
          #pragma unroll
          for (mag_i32_t m=0; m < MTILE; ++m) {
            mag_f32_t xv = static_cast<mag_f32_t>(__ldg(xr[m] + k));
            #pragma unroll
            for (mag_i32_t e=0; e < CPT; ++e) acc[m][e] = __fmaf_rn(xv, w[e], acc[m][e]);
          }
        }
      }
    }
    if (!vectorized) {
      for (mag_i32_t k=0; k < K; ++k) {
        mag_f32_t w[CPT];
        #pragma unroll
        for (mag_i32_t e=0; e < CPT; ++e)
          w[e] = col0 + e < N ? static_cast<mag_f32_t>(bw[static_cast<mag_i64_t>(k)*N + col0 + e]) : 0.0f;
        #pragma unroll
        for (mag_i32_t m=0; m < MTILE; ++m) {
          mag_f32_t xv = static_cast<mag_f32_t>(__ldg(xr[m] + k));
          #pragma unroll
          for (mag_i32_t e=0; e < CPT; ++e) acc[m][e] = __fmaf_rn(xv, w[e], acc[m][e]);
        }
      }
    }
    #pragma unroll
    for (mag_i32_t m=0; m < MTILE; ++m) {
      if (m >= M) break;
      #pragma unroll
      for (mag_i32_t e=0; e < CPT; ++e)
        if (col0 + e < N) br[static_cast<mag_i64_t>(m)*N + col0 + e] = static_cast<T>(acc[m][e]);
    }
  }

  static constexpr mag_i32_t GEMV_SK_BLOCK = 256;

  template <typename T, mag_i32_t MTILE, bool VEC>
  static __global__ void __launch_bounds__(GEMV_SK_BLOCK) gemv_wn_splitk_kernel(
    mag_i32_t M, mag_i32_t N, mag_i32_t K, mag_i32_t batch_total,
    mag_i64_t x_bs, mag_i64_t w_bs,
    mag_i32_t ct, mag_i32_t k_chunk,
    mag_f32_t *__restrict__ part,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const T *__restrict__ bw
  ) {
    static constexpr mag_i32_t CPT = VEC ? 16/sizeof(T) : 1;
    __shared__ mag_f32_t red[GEMV_SK_BLOCK*CPT];
    mag_i32_t tid = static_cast<mag_i32_t>(threadIdx.x);
    mag_i32_t ks = GEMV_SK_BLOCK/ct;
    mag_i32_t cidx = tid % ct;
    mag_i32_t kslot = tid / ct;
    mag_i32_t batch = blockIdx.y;
    mag_i32_t split = blockIdx.z;
    bx += static_cast<mag_i64_t>(batch)*x_bs;
    bw += static_cast<mag_i64_t>(batch)*w_bs;
    mag_i32_t col0 = (static_cast<mag_i32_t>(blockIdx.x)*ct + cidx)*CPT;
    mag_i32_t k0 = split*k_chunk;
    mag_i32_t k1 = ::min(K, k0 + k_chunk);
    const T *xr[MTILE];
    #pragma unroll
    for (mag_i32_t m=0; m < MTILE; ++m)
      xr[m] = bx + static_cast<mag_i64_t>(::min(m, M-1))*K;
    mag_f32_t acc[MTILE][CPT] = {};
    if (col0 < N) {
      if (VEC && col0 + CPT <= N) {
        if constexpr (VEC) {
          #pragma unroll 4
          for (mag_i32_t k=k0 + kslot; k < k1; k += ks) {
            uint4 wv = *reinterpret_cast<const uint4 *>(bw + static_cast<mag_i64_t>(k)*N + col0);
            mag_f32_t w[CPT];
            unpack_vec16<T>(wv, w);
            #pragma unroll
            for (mag_i32_t m=0; m < MTILE; ++m) {
              mag_f32_t xv = static_cast<mag_f32_t>(__ldg(xr[m] + k));
              #pragma unroll
              for (mag_i32_t e=0; e < CPT; ++e) acc[m][e] = __fmaf_rn(xv, w[e], acc[m][e]);
            }
          }
        }
      } else {
        for (mag_i32_t k=k0 + kslot; k < k1; k += ks) {
          mag_f32_t w[CPT];
          #pragma unroll
          for (mag_i32_t e=0; e < CPT; ++e)
            w[e] = col0 + e < N ? static_cast<mag_f32_t>(bw[static_cast<mag_i64_t>(k)*N + col0 + e]) : 0.0f;
          #pragma unroll
          for (mag_i32_t m=0; m < MTILE; ++m) {
            mag_f32_t xv = static_cast<mag_f32_t>(__ldg(xr[m] + k));
            #pragma unroll
            for (mag_i32_t e=0; e < CPT; ++e) acc[m][e] = __fmaf_rn(xv, w[e], acc[m][e]);
          }
        }
      }
    }
    mag_i64_t out_base = static_cast<mag_i64_t>(batch)*M*N;
    mag_i64_t part_base = (static_cast<mag_i64_t>(split)*batch_total + batch)*M*N;
    #pragma unroll
    for (mag_i32_t m=0; m < MTILE; ++m) {
      if (m >= M) break;
      #pragma unroll
      for (mag_i32_t e=0; e < CPT; ++e) red[(kslot*ct + cidx)*CPT + e] = acc[m][e];
      __syncthreads();
      if (kslot == 0 && col0 < N) {
        #pragma unroll
        for (mag_i32_t e=0; e < CPT; ++e) {
          mag_f32_t s = 0.f;
          for (mag_i32_t j=0; j < ks; ++j) s += red[(j*ct + cidx)*CPT + e];
          if (col0 + e < N) {
            mag_i64_t o = static_cast<mag_i64_t>(m)*N + col0 + e;
            if (gridDim.z == 1) br[out_base + o] = static_cast<T>(s);
            else part[part_base + o] = s;
          }
        }
      }
      __syncthreads();
    }
  }

  template <typename T>
  static __global__ void gemv_wn_splitk_combine_kernel(mag_i64_t total, mag_i32_t splits, T *__restrict__ br, const mag_f32_t *__restrict__ part) {
    mag_i64_t i = static_cast<mag_i64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= total) return;
    mag_f32_t s = 0.f;
    for (mag_i32_t j=0; j < splits; ++j) s += part[static_cast<mag_i64_t>(j)*total + i];
    br[i] = static_cast<T>(s);
  }

  template <typename T, mag_i32_t MTILE>
  static bool try_launch_gemv_wn_splitk(
    physical_device *dvc,
    mag_i32_t M, mag_i32_t N, mag_i32_t K, mag_i64_t batch_total,
    mag_i64_t x_bs, mag_i64_t w_bs,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const T *__restrict__ bw,
    bool vec, cudaStream_t stream
  ) {
    static constexpr mag_i32_t MIN_K = 256;
    static constexpr mag_i32_t MIN_K_PER_THREAD = 8;
    static constexpr mag_i32_t MAX_SPLITS = 64;
    if (!dvc || K < MIN_K || batch_total > 65535) return false;
    mag_i32_t cpt = vec ? 16/static_cast<mag_i32_t>(sizeof(T)) : 1;
    mag_i64_t col_threads = (N + cpt - 1)/cpt;
    mag_i64_t sms = std::max<mag_i64_t>(dvc->num_sms(), 1);
    if (col_threads*batch_total >= sms*GEMV_SK_BLOCK) return false;
    mag_i32_t ct = static_cast<mag_i32_t>(std::min<mag_u32_t>(mag_next_pow2_u32(static_cast<mag_u32_t>(col_threads)), GEMV_SK_BLOCK));
    mag_i32_t ks = GEMV_SK_BLOCK/ct;
    mag_i64_t col_blocks = (col_threads + ct - 1)/ct;
    mag_i64_t blocks_xy = col_blocks*batch_total;
    mag_i64_t splits = std::clamp<mag_i64_t>((2*sms + blocks_xy - 1)/blocks_xy, 1, MAX_SPLITS);
    splits = std::min<mag_i64_t>(splits, std::max<mag_i64_t>(1, K/(static_cast<mag_i64_t>(ks)*MIN_K_PER_THREAD)));
    mag_i32_t k_chunk = static_cast<mag_i32_t>((K + splits - 1)/splits);
    splits = (K + k_chunk - 1)/k_chunk;
    mag_i64_t total = batch_total*M*N;
    mag_f32_t *part = nullptr;
    if (splits > 1) {
      if (mag_iserr(dvc->reserve_scratch(nullptr, sizeof(mag_f32_t)*static_cast<size_t>(total*splits)))) {
        splits = 1;
        k_chunk = K;
      } else {
        part = static_cast<mag_f32_t *>(dvc->scratch());
      }
    }
    dim3 grid_dim(static_cast<unsigned>(col_blocks), static_cast<unsigned>(batch_total), static_cast<unsigned>(splits));
    mag_i32_t bt = static_cast<mag_i32_t>(batch_total);
    if (vec) gemv_wn_splitk_kernel<T, MTILE, true><<<grid_dim, GEMV_SK_BLOCK, 0, stream>>>(M, N, K, bt, x_bs, w_bs, ct, k_chunk, part, br, bx, bw);
    else gemv_wn_splitk_kernel<T, MTILE, false><<<grid_dim, GEMV_SK_BLOCK, 0, stream>>>(M, N, K, bt, x_bs, w_bs, ct, k_chunk, part, br, bx, bw);
    if (splits > 1) {
      static constexpr unsigned CB = 256;
      gemv_wn_splitk_combine_kernel<T><<<static_cast<unsigned>((total + CB - 1)/CB), CB, 0, stream>>>(total, static_cast<mag_i32_t>(splits), br, part);
    }
    return true;
  }

  template <typename T, mag_i32_t MTILE, mag_i32_t ROWS>
  static void launch_gemv_wt(
    mag_i32_t M, mag_i32_t N, mag_i32_t K, mag_i64_t batch_total,
    mag_i64_t x_bs, mag_i64_t w_bs,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const T *__restrict__ bw,
    bool vec, cudaStream_t stream
  ) {
    static constexpr mag_i32_t WARPS = 4;
    dim3 block_dim(WARPS<<5, 1, 1);
    dim3 grid_dim(static_cast<unsigned>((N + WARPS*ROWS - 1)/(WARPS*ROWS)), static_cast<unsigned>(batch_total), 1);
    if (vec) gemv_wt_kernel<T, MTILE, WARPS, ROWS, true><<<grid_dim, block_dim, 0, stream>>>(M, N, K, batch_total, x_bs, w_bs, br, bx, bw);
    else gemv_wt_kernel<T, MTILE, WARPS, ROWS, false><<<grid_dim, block_dim, 0, stream>>>(M, N, K, batch_total, x_bs, w_bs, br, bx, bw);
  }

  template <typename T, mag_i32_t MTILE>
  static void launch_gemv_mtile(
    mag_i64_t M, mag_i64_t N, mag_i64_t K, mag_i64_t batch_total,
    mag_i64_t x_bs, mag_i64_t w_bs,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const T *__restrict__ bw,
    bool wT, physical_device *dvc, cudaStream_t stream
  ) {
    static constexpr mag_i64_t ALIGN = 15;
    bool w_aligned = !(ALIGN & reinterpret_cast<uintptr_t>(bw)) && !(ALIGN & (w_bs*static_cast<mag_i64_t>(sizeof(T))));
    bool base_aligned = w_aligned && !(ALIGN & reinterpret_cast<uintptr_t>(bx)) && !(ALIGN & (x_bs*static_cast<mag_i64_t>(sizeof(T))));
    mag_i32_t Mi = static_cast<mag_i32_t>(M);
    mag_i32_t Ni = static_cast<mag_i32_t>(N);
    mag_i32_t Ki = static_cast<mag_i32_t>(K);
    if (wT) {
      bool vec = base_aligned && !(ALIGN & (K*static_cast<mag_i64_t>(sizeof(T))));
      if (N >= 4096) launch_gemv_wt<T, MTILE, 4>(Mi, Ni, Ki, batch_total, x_bs, w_bs, br, bx, bw, vec, stream);
      else if (N >= 1024) launch_gemv_wt<T, MTILE, 2>(Mi, Ni, Ki, batch_total, x_bs, w_bs, br, bx, bw, vec, stream);
      else launch_gemv_wt<T, MTILE, 1>(Mi, Ni, Ki, batch_total, x_bs, w_bs, br, bx, bw, vec, stream);
    } else {
      static constexpr mag_i32_t BLOCK = 128;
      static constexpr mag_i32_t E = 16/sizeof(T);
      bool vec = w_aligned && !(ALIGN & (N*static_cast<mag_i64_t>(sizeof(T)))); // Only W is loaded as 16B vectors, x is read per element
      if (try_launch_gemv_wn_splitk<T, MTILE>(dvc, Mi, Ni, Ki, batch_total, x_bs, w_bs, br, bx, bw, vec, stream)) return;
      mag_i32_t cpt = vec ? E : 1;
      dim3 block_dim(BLOCK, 1, 1);
      dim3 grid_dim(static_cast<unsigned>((N + BLOCK*cpt - 1)/(BLOCK*cpt)), static_cast<unsigned>(batch_total), 1);
      if (vec) gemv_wn_kernel<T, MTILE, BLOCK, true><<<grid_dim, block_dim, 0, stream>>>(Mi, Ni, Ki, batch_total, x_bs, w_bs, br, bx, bw);
      else gemv_wn_kernel<T, MTILE, BLOCK, false><<<grid_dim, block_dim, 0, stream>>>(Mi, Ni, Ki, batch_total, x_bs, w_bs, br, bx, bw);
    }
  }
  template <typename T>
  static void launch_gemv(
    mag_i64_t M, mag_i64_t N, mag_i64_t K, mag_i64_t batch_total,
    mag_i64_t x_bs, mag_i64_t w_bs,
    T *__restrict__ br,
    const T *__restrict__ bx,
    const T *__restrict__ bw,
    bool wT, physical_device *dvc, cudaStream_t stream
  ) {
    if (N == 1) wT = true;
    if (M <= 1) launch_gemv_mtile<T, 1>(M, N, K, batch_total, x_bs, w_bs, br, bx, bw, wT, dvc, stream);
    else if (M <= 2) launch_gemv_mtile<T, 2>(M, N, K, batch_total, x_bs, w_bs, br, bx, bw, wT, dvc, stream);
    else if (M <= 4) launch_gemv_mtile<T, 4>(M, N, K, batch_total, x_bs, w_bs, br, bx, bw, wT, dvc, stream);
    else launch_gemv_mtile<T, 8>(M, N, K, batch_total, x_bs, w_bs, br, bx, bw, wT, dvc, stream);
  }

  static mag_status_t materialize_batch_broadcast(mag_error_t *err, mag_tensor_t **out, mag_tensor_t *t, const mag_tensor_t *r) {
    mag_i64_t rb = r->meta.coords.rank > 2 ? r->meta.coords.rank-2 : 0;
    mag_i64_t tr = t->meta.coords.rank;
    mag_i64_t shape[MAG_MAX_DIMS] = {};
    for (mag_i64_t i=0; i < rb; ++i) shape[i] = r->meta.coords.shape[i];
    shape[rb] = t->meta.coords.shape[tr-2];
    shape[rb+1] = t->meta.coords.shape[tr-1];
    mag_tensor_t *expanded = nullptr;
    if (mag_status_t st = mag_broadcast(err, &expanded, t, rb+2, shape); mag_iserr(st)) return st;
    mag_status_t st = mag_contiguous(err, out, expanded);
    mag_tensor_decref(expanded);
    return st;
  }

  template <typename T>
  static mag_status_t launch_matmul(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    mag_tensor_t *x = cmd.in[0];
    mag_tensor_t *y = cmd.in[1];
    mag_assert2(mag_tensor_is_contiguous(r));
    physical_device &dev = device_of(r);
    bool x_batch_packed, y_batch_packed;
    mag_mat_layout_type_t x_layout = mag_mat_layout_detect(&x->meta.coords, &x_batch_packed);
    mag_mat_layout_type_t y_layout = mag_mat_layout_detect(&y->meta.coords, &y_batch_packed);
    bool x_ok = x_layout != MAG_MAT_LAYOUT_TYPE_OTHER && x_batch_packed;
    bool y_ok = y_layout != MAG_MAT_LAYOUT_TYPE_OTHER && y_batch_packed;
    bool xT = x_ok && x_layout == MAG_MAT_LAYOUT_TYPE_TRANSPOSED;
    bool yT = y_ok && y_layout == MAG_MAT_LAYOUT_TYPE_TRANSPOSED;
    bool cloned_x = false;
    bool cloned_y = false;
    mag_status_t st = MAG_OK;
    if (!x_ok) {
      if (st = mag_contiguous(err, &x, x); mag_iserr(st)) return st;
      xT = false;
      cloned_x = true;
    }
    if (!y_ok) {
      if (st = mag_contiguous(err, &y, y); mag_iserr(st)) goto end;
      yT = false;
      cloned_y = true;
    }
    {
      mag_i64_t batch_rank = r->meta.coords.rank > 2 ? r->meta.coords.rank-2 : 0;
      mag_i64_t batch_total = std::accumulate(r->meta.coords.shape, r->meta.coords.shape + batch_rank, mag_i64_t{1}, std::multiplies<mag_i64_t>());
      if (mag_i64_t xb = tensor_batch_total(x); xb != 1 && xb != batch_total) {
        mag_tensor_t *xm = nullptr;
        if (st = materialize_batch_broadcast(err, &xm, x, r); mag_iserr(st)) goto end;
        if (cloned_x) mag_tensor_decref(x);
        x = xm;
        xT = false;
        cloned_x = true;
      }
      if (mag_i64_t yb = tensor_batch_total(y); yb != 1 && yb != batch_total) {
        mag_tensor_t *ym = nullptr;
        if (st = materialize_batch_broadcast(err, &ym, y, r); mag_iserr(st)) goto end;
        if (cloned_y) mag_tensor_decref(y);
        y = ym;
        yT = false;
        cloned_y = true;
      }
      mag_i64_t M = x->meta.coords.rank == 1 ? 1 : x->meta.coords.shape[x->meta.coords.rank - 2];
      mag_i64_t Kx = x->meta.coords.shape[x->meta.coords.rank - 1];
      mag_i64_t N = y->meta.coords.rank == 1 ? 1 : y->meta.coords.shape[y->meta.coords.rank - 1];
      mag_i64_t Ky = y->meta.coords.rank == 1 ? y->meta.coords.shape[0] : y->meta.coords.shape[y->meta.coords.rank - 2];
      mag_assert2(Kx == Ky);
      mag_i64_t K = Kx;
      if (!K) {
        if (cudaError_t ce = cudaMemsetAsync(reinterpret_cast<void *>(mag_tensor_data_ptr_mut(r)), 0, static_cast<size_t>(mag_tensor_numel(r))*sizeof(T), stream); ce != cudaSuccess)
          st = mag_set_error(err, MAG_ERR_BACKEND, "cuda: matmul: memset failed: %s", cudaGetErrorString(ce));
        goto end;
      }
      mag_i64_t a_bs = tensor_batch_total(x) == 1 ? 0 : M*K;
      mag_i64_t b_bs = tensor_batch_total(y) == 1 ? 0 : K*N;
      mag_i64_t c_bs = M*N;
      auto *__restrict__ br = reinterpret_cast<T *>(mag_tensor_data_ptr_mut(r));
      const auto *__restrict__ bx = reinterpret_cast<const T *>(mag_tensor_data_ptr(x));
      const auto *__restrict__ by = reinterpret_cast<const T *>(mag_tensor_data_ptr(y));
      mag_matmul_type_t mm_type = mag_matmul_type_detect(x, y);
      switch (mm_type) {
        case MAG_MATMUL_TYPE_DOT:
        case MAG_MATMUL_TYPE_BMM_DOT:
        case MAG_MATMUL_TYPE_GEMV_VEC_MAT:
        case MAG_MATMUL_TYPE_BMM_GEMV_VEC_MAT:
          launch_gemv(1, N, K, batch_total, a_bs, b_bs, br, bx, by, yT, &dev, stream);
          goto end;
        case MAG_MATMUL_TYPE_GEMV_MAT_VEC:
        case MAG_MATMUL_TYPE_BMM_GEMV_MAT_VEC:
          launch_gemv(1, M, K, batch_total, b_bs, a_bs, br, by, bx, !xT, &dev, stream);
          goto end;
        default: break;
      }
      if (N == 1) {
        launch_gemv(1, M, K, batch_total, b_bs, a_bs, br, by, bx, !xT, &dev, stream);
        goto end;
      }
      if (M <= GEMV_MAX_THIN_M && !xT) {
        launch_gemv(M, N, K, batch_total, a_bs, b_bs, br, bx, by, yT, &dev, stream);
        goto end;
      }
      gemm_desc d {};
      d.dtype = r->meta.dtype;
      d.a = bx;
      d.b = by;
      d.c = br;
      d.M = M;
      d.N = N;
      d.K = K;
      d.a_kmajor = !xT;
      d.lda = xT ? M : K;
      d.b_kmajor = yT;
      d.ldb = yT ? K : N;
      d.ldc = N;
      d.batch = batch_total;
      d.a_bstride = a_bs;
      d.b_bstride = b_bs;
      d.c_bstride = c_bs;
      st = gemm(err, dev, d, stream);
    }
    end:
      if (cloned_x) mag_tensor_decref(x);
      if (cloned_y) mag_tensor_decref(y);
    return st;
  }

  static mag_status_t launch_matmul_fp8(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    mag_tensor_t *r = cmd.out[0];
    mag_tensor_t *xf = nullptr, *yf = nullptr, *rf = nullptr;
    mag_status_t st = mag_cast(err, &xf, cmd.in[0], MAG_DTYPE_FLOAT32);
    if (mag_isok(st)) st = mag_cast(err, &yf, cmd.in[1], MAG_DTYPE_FLOAT32);
    if (mag_isok(st)) st = mag_empty(err, &rf, r->ctx, MAG_DTYPE_FLOAT32, r->meta.coords.rank, r->meta.coords.shape, mag_tensor_device_id(r));
    if (mag_isok(st)) {
      mag_tensor_t *mm_in[2] = {xf, yf};
      mag_tensor_t *mm_out[1] = {rf};
      mag_command_t mm = cmd;
      mm.in = mm_in;
      mm.out = mm_out;
      st = launch_matmul<mag_f32_t>(err, mm, stream);
      if (mag_isok(st)) {
        mag_tensor_t *cast_in[1] = {rf};
        mag_command_t cc = cmd;
        cc.op = MAG_OP_CAST;
        cc.in = cast_in;
        cc.num_in = 1;
        st = unary_op_cast(err, cc, stream);
      }
    }
    if (xf) mag_tensor_decref(xf);
    if (yf) mag_tensor_decref(yf);
    if (rf) mag_tensor_decref(rf);
    return st;
  }

  mag_status_t misc_op_matmul(mag_error_t *err, const mag_command_t &cmd, cudaStream_t stream) {
    const mag_tensor_t *x = cmd.in[0];
    switch (x->meta.dtype) {
      case MAG_DTYPE_FLOAT8_E4M3FN: return launch_matmul_fp8(err, cmd, stream);
      case MAG_DTYPE_FLOAT32: return launch_matmul<mag_f32_t>(err, cmd, stream);
      case MAG_DTYPE_FLOAT16: return launch_matmul<half>(err, cmd, stream);
      case MAG_DTYPE_BFLOAT16: return launch_matmul<__nv_bfloat16>(err, cmd, stream);
      default: return mag_set_error(err, MAG_ERR_KERNEL, "cuda: matmul: unsupported dtype %s.", mag_type_trait(x->meta.dtype)->name);
    }
  }
}
