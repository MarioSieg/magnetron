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

#include "../mag_cpu.h"
#include "../mag_cpu_tls_arena.h"
#include "../mag_cpu_acc.h"

#include <core/mag_alloc.h>
#include <core/mag_float16.h>
#include <core/mag_bfloat16.h>
#include <core/mag_float8_e4m3fn.h>
#include <core/mag_coords.h>
#include <core/mag_coords_iter.h>
#include <core/mag_context.h>
#include <core/mag_cpuid.h>
#include <core/mag_float16.h>
#include <core/mag_tensor.h>
#include <core/mag_u128.h>

#ifdef _MSC_VER
#include <intrin.h>
#else
#ifdef __aarch64__
#include <arm_neon.h>
#include <arm_acle.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <cpuid.h>
#endif
#endif

#define mag_cvt_nop(x) (x)
#define mag_cvt_int_to_bool(x) (!!(x))
#define mag_cvt_int32_to_int64(x) ((mag_i32_t)(x))

extern MAG_THREAD_LOCAL mag_scratch_arena_t mag_tls_arena; /* 4 MiB keep before decay */

#ifdef __AVX512F__ /* Vector register width in bytes */
#define MAG_VREG_WIDTH 64
#elif defined(__AVX__)
#define MAG_VREG_WIDTH 32
#elif defined(__SSE2__)
#define MAG_VREG_WIDTH 16
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON))
#define MAG_VREG_WIDTH 16
#else
#define MAG_VREG_WIDTH 16
#endif


#define mag_float32_to_bfloat16(x) (mag_bfloat16_from_float32_soft_fp(x)) /* No hardware acceleration here, use soft-fp conversions */
#define mag_bfloat16_to_float32(x) (mag_bfloat16_to_float32_soft_fp(x)) /* No hardware acceleration here, use soft-fp conversions */
#define mag_float32_to_float8_e4m3fn(x) (mag_float8_e4m3fn_from_float32_soft_fp(x)) /* No hardware acceleration here, use soft-fp conversions */
#define mag_float8_e4m3fn_to_float32(x) (mag_float8_e4m3fn_to_float32_soft_fp(x)) /* No hardware acceleration here, use soft-fp conversions */

#define mag_scalar_to_float32(s) ((mag_f32_t)mag_scalar_as_float64(s))
#define mag_scalar_to_float16(s) mag_float32_to_float16((mag_f32_t)mag_scalar_as_float64(s))
#define mag_scalar_to_bfloat16(s) mag_float32_to_bfloat16((mag_f32_t)mag_scalar_as_float64(s))
#define mag_scalar_to_float8_e4m3fn(s) mag_float32_to_float8_e4m3fn((mag_f32_t)mag_scalar_as_float64(s))
#define mag_scalar_to_uint8(s) ((mag_u8_t)mag_scalar_as_uint64(s))
#define mag_scalar_to_int8(s) ((mag_i8_t)mag_scalar_as_int64(s))
#define mag_scalar_to_uint16(s) ((mag_u16_t)mag_scalar_as_uint64(s))
#define mag_scalar_to_int16(s) ((mag_i16_t)mag_scalar_as_int64(s))
#define mag_scalar_to_uint32(s) ((mag_u32_t)mag_scalar_as_uint64(s))
#define mag_scalar_to_int32(s) ((mag_i32_t)mag_scalar_as_int64(s))
#define mag_scalar_to_uint64(s) ((mag_u64_t)mag_scalar_as_uint64(s))
#define mag_scalar_to_int64(s) ((mag_i64_t)mag_scalar_as_int64(s))

#define mag_index_wrap_or_fail(name, g, size) \
  do { \
    mag_i64_t mag_idx_raw_ = (g); \
    mag_i64_t mag_idx_size_ = (size); \
    if ((g) < 0) (g) += mag_idx_size_; \
    if (mag_unlikely((mag_u64_t)(g) >= (mag_u64_t)mag_idx_size_)) \
      return mag_set_error(err, MAG_ERR_BOUNDS, name ": index %" PRIi64 " is out of bounds for dimension with size %" PRIi64 ".", mag_idx_raw_, mag_idx_size_); \
  } while (0)

#include "mag_cpu_simd.h"
#include "mag_cpu_simd_functions.h"
#include "mag_cpu_dtype_gen.h"
#include "mag_cpu_simd_philox4x32.h"

/* Order matters, do not touch */
#include "mag_cpu_crc32c.h"
#include "mag_cpu_kernels_unary.h"
#include "mag_cpu_kernels_cast.h"
#include "mag_cpu_kernels_binary.h"
#include "mag_cpu_kernels_fill.h"
#include "mag_cpu_kernels_rand.h"
#include "mag_cpu_kernels_matmul_traits.h"
#include "mag_cpu_kernels_matmul_dot.h"
#include "mag_cpu_kernels_matmul_gemv_vec_mat.h"
#include "mag_cpu_kernels_matmul_gemv_mat_vec.h"
#include "mag_cpu_kernels_matmul_gemm.h"
#include "mag_cpu_kernels_matmul_bmm.h"
#include "mag_cpu_kernels_matmul_core.h"
#include "mag_cpu_kernels_shape.h"
#include "mag_cpu_kernels_sort.h"
#include "mag_cpu_kernels_count.h"
#include "mag_cpu_kernels_ternary.h"
#include "mag_cpu_kernels_reduction.h"
#include "mag_cpu_kernels_scan.h"
#include "mag_cpu_kernels_repeat.h"
#include "mag_cpu_kernels_index.h"
#include "mag_cpu_kernels_conv.h"
#include "mag_cpu_kernels_interp.h"
#include "mag_cpu_kernels_norm.h"

static mag_status_t mag_nop(mag_error_t *err, const mag_kernel_payload_t *payload) {
  (void)err, (void)payload;
  return MAG_OK;
}

static mag_status_t (*const mag_lut_eval_kernels[MAG_OP__NUM][MAG_DTYPE__NUM])(mag_error_t *, const mag_kernel_payload_t *) = {
  [MAG_OP_NOP] = { MAG_LUT_ALL_SAME(mag_nop) },
  [MAG_OP_FILL] = { MAG_LUT_ALL(mag_fill) },
  [MAG_OP_MASKED_FILL] = { MAG_LUT_ALL(mag_masked_fill) },
  [MAG_OP_RAND_UNIFORM] = { MAG_LUT_NUMERIC(mag_fill_rand_uniform) },
  [MAG_OP_RAND_NORMAL] = { MAG_LUT_FLOAT(mag_fill_rand_normal) },
  [MAG_OP_RAND_BERNOULLI] = { MAG_LUT_BOOL(mag_fill_rand_bernoulli) },
  [MAG_OP_RAND_PERM] = { MAG_LUT_INT(mag_rand_perm) },
  [MAG_OP_ARANGE] = { MAG_LUT_NUMERIC(mag_arange) },
  [MAG_OP_ONE_HOT] = { [MAG_DTYPE_INT64] = &mag_one_hot_int64, },
  [MAG_OP_CAST] = { MAG_LUT_ALL_SAME(mag_cast_generic) },
  [MAG_OP_CLONE] = { MAG_LUT_ALL(mag_clone) },
  [MAG_OP_MEAN] = { MAG_LUT_FLOAT(mag_mean) },
  [MAG_OP_MINIMA] = { MAG_LUT_NUMERIC(mag_minima) },
  [MAG_OP_MAXIMA] = { MAG_LUT_NUMERIC(mag_maxima) },
  [MAG_OP_ARGMIN] = { MAG_LUT_NUMERIC(mag_argmin) },
  [MAG_OP_ARGMAX] = { MAG_LUT_NUMERIC(mag_argmax) },
  [MAG_OP_SUM] = { MAG_LUT_NUMERIC(mag_sum) },
  [MAG_OP_PROD] = { MAG_LUT_NUMERIC(mag_prod) },
  [MAG_OP_ALL] = { MAG_LUT_ALL(mag_all) },
  [MAG_OP_ANY] = { MAG_LUT_ALL(mag_any) },
  [MAG_OP_TOPK] = { MAG_LUT_NUMERIC(mag_topk) },
  [MAG_OP_SORT] = { MAG_LUT_ALL(mag_sort) },
  [MAG_OP_ARGSORT] = { MAG_LUT_ALL(mag_argsort) },
  [MAG_OP_BINCOUNT] = { MAG_LUT_FLOAT(mag_bincount) [MAG_DTYPE_INT64] = &mag_bincount_int64, },
  [MAG_OP_NONZERO] = { MAG_LUT_ALL(mag_nonzero) },
  [MAG_OP_CONV] = { MAG_LUT_FLOAT(mag_conv) },
  [MAG_OP_CONV_T] = { MAG_LUT_FLOAT(mag_conv_transpose) },
  [MAG_OP_CONV_WGRAD] = { MAG_LUT_FLOAT(mag_conv_wgrad) },
  [MAG_OP_INTERPOLATE] = { MAG_LUT_ALL(mag_interpolate) },
  [MAG_OP_INTERPOLATE_BACK] = { MAG_LUT_FLOAT(mag_interpolate_back) },
  [MAG_OP_ABS] = { MAG_LUT_NUMERIC(mag_abs) },
  [MAG_OP_SGN] = { MAG_LUT_NUMERIC(mag_sgn) },
  [MAG_OP_NEG] = { MAG_LUT_NUMERIC(mag_neg) },
  [MAG_OP_LOG] = { MAG_LUT_FLOAT(mag_log) },
  [MAG_OP_LOG10] = { MAG_LUT_FLOAT(mag_log10) },
  [MAG_OP_LOG1P] = { MAG_LUT_FLOAT(mag_log1p) },
  [MAG_OP_LOG2] = { MAG_LUT_FLOAT(mag_log2) },
  [MAG_OP_SQR] = { MAG_LUT_ALL(mag_sqr) },
  [MAG_OP_RCP] = { MAG_LUT_FLOAT(mag_rcp) },
  [MAG_OP_SQRT] = { MAG_LUT_FLOAT(mag_sqrt) },
  [MAG_OP_RSQRT] = { MAG_LUT_FLOAT(mag_rsqrt) },
  [MAG_OP_SIN] = { MAG_LUT_FLOAT(mag_sin) },
  [MAG_OP_COS] = { MAG_LUT_FLOAT(mag_cos) },
  [MAG_OP_TAN] = { MAG_LUT_FLOAT(mag_tan) },
  [MAG_OP_SINH] = { MAG_LUT_FLOAT(mag_sinh) },
  [MAG_OP_COSH] = { MAG_LUT_FLOAT(mag_cosh) },
  [MAG_OP_TANH] = { MAG_LUT_FLOAT(mag_tanh) },
  [MAG_OP_ASIN] = { MAG_LUT_FLOAT(mag_asin) },
  [MAG_OP_ACOS] = { MAG_LUT_FLOAT(mag_acos) },
  [MAG_OP_ATAN] = { MAG_LUT_FLOAT(mag_atan) },
  [MAG_OP_ASINH] = { MAG_LUT_FLOAT(mag_asinh) },
  [MAG_OP_ACOSH] = { MAG_LUT_FLOAT(mag_acosh) },
  [MAG_OP_ATANH] = { MAG_LUT_FLOAT(mag_atanh) },
  [MAG_OP_STEP] = { MAG_LUT_FLOAT(mag_step) },
  [MAG_OP_ERF] = { MAG_LUT_FLOAT(mag_erf) },
  [MAG_OP_ERFC] = { MAG_LUT_FLOAT(mag_erfc) },
  [MAG_OP_EXP] = { MAG_LUT_FLOAT(mag_exp) },
  [MAG_OP_EXP2] = { MAG_LUT_FLOAT(mag_exp2) },
  [MAG_OP_EXPM1] = { MAG_LUT_FLOAT(mag_expm1) },
  [MAG_OP_FLOOR] = { MAG_LUT_FLOAT(mag_floor) },
  [MAG_OP_CEIL] = { MAG_LUT_FLOAT(mag_ceil) },
  [MAG_OP_ROUND] = { MAG_LUT_FLOAT(mag_round) },
  [MAG_OP_TRUNC] = { MAG_LUT_FLOAT(mag_trunc) },
  [MAG_OP_SOFTMAX] = { MAG_LUT_FLOAT(mag_softmax) },
  [MAG_OP_SWIGLU] = { MAG_LUT_FLOAT(mag_swiglu) },
  [MAG_OP_RMS_NORM] = { MAG_LUT_FLOAT(mag_rms_norm) },
  [MAG_OP_SIGMOID] = { MAG_LUT_FLOAT(mag_sigmoid) },
  [MAG_OP_HARD_SIGMOID] = { MAG_LUT_FLOAT(mag_hard_sigmoid) },
  [MAG_OP_SOFTPLUS] = { MAG_LUT_FLOAT(mag_softplus) },
  [MAG_OP_SILU] = { MAG_LUT_FLOAT(mag_silu) },
  [MAG_OP_RELU] = { MAG_LUT_FLOAT(mag_relu) },
  [MAG_OP_GELU] = { MAG_LUT_FLOAT(mag_gelu) },
  [MAG_OP_GELU_APPROX] = { MAG_LUT_FLOAT(mag_gelu_approx) },
  [MAG_OP_TRIL] = { MAG_LUT_ALL(mag_tril) },
  [MAG_OP_TRIU] = { MAG_LUT_ALL(mag_triu) },
  [MAG_OP_MULTINOMIAL] = { MAG_LUT_FLOAT(mag_multinomial) },
  [MAG_OP_CAT] = { MAG_LUT_ALL(mag_cat) },
  [MAG_OP_ADD] = { MAG_LUT_NUMERIC(mag_add) },
  [MAG_OP_SUB] = { MAG_LUT_NUMERIC(mag_sub) },
  [MAG_OP_MUL] = { MAG_LUT_NUMERIC(mag_mul) },
  [MAG_OP_DIV] = { MAG_LUT_NUMERIC(mag_div) },
  [MAG_OP_FLOORDIV] = { MAG_LUT_NUMERIC(mag_floordiv) },
  [MAG_OP_MOD] = { MAG_LUT_NUMERIC(mag_mod) },
  [MAG_OP_POW] = { MAG_LUT_NUMERIC(mag_pow) },
  [MAG_OP_MATMUL] = { MAG_LUT_FLOAT_SAME(mag_matmul_generic) },
  [MAG_OP_REPEAT_BACK] = { MAG_LUT_FLOAT(mag_repeat_back) },
  [MAG_OP_GATHER] = { MAG_LUT_ALL(mag_gather) },
  [MAG_OP_AND] = { MAG_LUT_BOOL_AS_UINT8(mag_and) MAG_LUT_INT(mag_and) },
  [MAG_OP_OR] = { MAG_LUT_BOOL_AS_UINT8(mag_or) MAG_LUT_INT(mag_or) },
  [MAG_OP_XOR] = { MAG_LUT_BOOL_AS_UINT8(mag_xor) MAG_LUT_INT(mag_xor) },
  [MAG_OP_NOT] = { MAG_LUT_BOOL(mag_not) MAG_LUT_INT(mag_not) },
  [MAG_OP_SHL] = { MAG_LUT_INT(mag_shl) },
  [MAG_OP_SHR] = { MAG_LUT_INT(mag_shr) },
  [MAG_OP_EQ] = { MAG_LUT_ALL(mag_eq) },
  [MAG_OP_NE] = { MAG_LUT_ALL(mag_ne) },
  [MAG_OP_LE] = { MAG_LUT_ALL(mag_le) },
  [MAG_OP_GE] = { MAG_LUT_ALL(mag_ge) },
  [MAG_OP_LT] = { MAG_LUT_ALL(mag_lt) },
  [MAG_OP_GT] = { MAG_LUT_ALL(mag_gt) },
  [MAG_OP_WHERE] = { MAG_LUT_ALL(mag_where) },
  [MAG_OP_MIN] = { MAG_LUT_ALL(mag_min) },
  [MAG_OP_MAX] = { MAG_LUT_ALL(mag_max) },
  [MAG_OP_CLAMP] = { MAG_LUT_ALL(mag_clamp) },
  [MAG_OP_LERP] = { MAG_LUT_FLOAT(mag_lerp) },
  [MAG_OP_PAD] = { MAG_LUT_ALL(mag_pad) },
  [MAG_OP_EYE] = { MAG_LUT_ALL(mag_eye) },
  [MAG_OP_CUSUM] = { MAG_LUT_NUMERIC(mag_cusum) },
  [MAG_OP_CUPROD] = { MAG_LUT_NUMERIC(mag_cuprod) },
  [MAG_OP_CUMAX] = { MAG_LUT_NUMERIC(mag_cumax) },
  [MAG_OP_CUMIN] = { MAG_LUT_NUMERIC(mag_cumin) },
  [MAG_OP_REPEAT] = { MAG_LUT_ALL(mag_repeat) },
  [MAG_OP_REPEAT_INTERLEAVE] = { MAG_LUT_ALL(mag_repeat_interleave) },
  [MAG_OP_INDEX_ADD] = { MAG_LUT_NUMERIC(mag_index_add) },
  [MAG_OP_EMBEDDING] = { MAG_LUT_ALL(mag_embedding) },
  [MAG_OP_SCATTER] = { MAG_LUT_ALL(mag_scatter) },
  [MAG_OP_SCATTER_ADD] = { MAG_LUT_NUMERIC(mag_scatter_add) },
  [MAG_OP_STRIDED_VIEW] = { MAG_LUT_ALL_SAME(mag_nop) },
};

static size_t mag_vreg_width(void) {
  return MAG_VREG_WIDTH;
}

static void mag_impl_init(void) {

}

static void mag_impl_deinit(void) {
  mag_scratch_arena_destroy(&mag_tls_arena);
}

void MAG_BLAS_SPECIALIZATION(mag_kernel_registry_t *registry) {
  registry->init = &mag_impl_init;
  registry->deinit = &mag_impl_deinit;
  for (mag_i32_t i=0; i < MAG_OP__NUM; ++i) {
    for (mag_i32_t j=0; j < MAG_DTYPE__NUM; ++j) {
      registry->operators[i][j] = mag_lut_eval_kernels[i][j];
    }
  }
  registry->vreg_width = &mag_vreg_width;
  registry->crc32c = &mag_crc32c;
}

#ifndef MAG_BLAS_SPECIALIZATION
#error "BLAS specialization undefined"
#endif
#ifndef MAG_BLAS_SPECIALIZATION_FEAT_REQUEST
#error "Feature request routine undefined"
#endif

#if defined(__x86_64__) || defined(_M_X64)
/*
** x86-64 specific feature detection.
** This function is always called, so it must run down to SSE2 at least.
** This means that there should be no fancy instructions or extensions.
** There was a bug where the backend with Intel APX enabled used
** the instruction: pushp %rbp (d5 08 55) for function prologue, whis is Intel APX and crashes on older CPUs.
** This is why this function should really only return one single integer scalar in the return register, according to the calling convention,
** and NO other code or logic. The function is marked naked to supress the prologue/epilogue generation and associated extension instructions.
*/
mag_amd64_cap_bitset_t MAG_BLAS_SPECIALIZATION_FEAT_REQUEST() {
  mag_amd64_cap_bitset_t caps = 0;
#ifdef __SSE__
  caps|=mag_amd64_cap(SSE);
#endif
#ifdef __SSE2__
  caps|=mag_amd64_cap(SSE2);
#endif
#ifdef __SSE3__
  caps|=mag_amd64_cap(SSE3);
#endif
#ifdef __SSSE3__
  caps|=mag_amd64_cap(SSSE3);
#endif
#ifdef __SSE4_1__
  caps|=mag_amd64_cap(SSE41);
#endif
#ifdef __SSE4_2__
  caps|=mag_amd64_cap(SSE42);
#endif
#ifdef __SSE4A__
  caps|=mag_amd64_cap(SSE4A);
#endif

#ifdef __AVX__
  caps|=mag_amd64_cap(AVX);
#endif
#ifdef __FMA__
  caps|=mag_amd64_cap(FMA);
#endif
#ifdef __AVX2__
  caps|=mag_amd64_cap(AVX2);
#endif
#ifdef __F16C__
  caps|=mag_amd64_cap(F16C);
#endif
#ifdef __AVXVNNI__
  caps|=mag_amd64_cap(AVX_VNNI);
#endif
#ifdef __AVXVNNIINT8__
  caps|=mag_amd64_cap(AVX_VNNI_INT8);
#endif
#ifdef __AVXNECONVERT__
  caps|=mag_amd64_cap(AVX_NE_CONVERT);
#endif
#ifdef __AVXIFMA__
  caps|=mag_amd64_cap(AVX_IFMA);
#endif
#ifdef __AVXVNNIINT16__
  caps|=mag_amd64_cap(AVX_VNNI_INT16);
#endif
#ifdef __AVX10__
  caps|=mag_amd64_cap(AVX10);
#endif
#if defined(__PCLMUL__) || defined(__PCLMULQDQ__)
  caps|=mag_amd64_cap(PCLMULQDQ);
#endif
#ifdef __VPCLMULQDQ__
  caps|=mag_amd64_cap(VPCLMULQDQ);
#endif


#ifdef __AVX512F__
  caps|=mag_amd64_cap(AVX512_F);
#endif
#ifdef __AVX512DQ__
  caps|=mag_amd64_cap(AVX512_DQ);
#endif
#ifdef __AVX512IFMA__
  caps|=mag_amd64_cap(AVX512_IFMA);
#endif
#ifdef __AVX512PF__
  caps|=mag_amd64_cap(AVX512_PF);
#endif
#ifdef __AVX512ER__
  caps|=mag_amd64_cap(AVX512_ER);
#endif
#ifdef __AVX512CD__
  caps|=mag_amd64_cap(AVX512_CD);
#endif
#ifdef __AVX512BW__
  caps|=mag_amd64_cap(AVX512_BW);
#endif
#ifdef __AVX512VL__
  caps|=mag_amd64_cap(AVX512_VL);
#endif
#ifdef __AVX512VBMI__
  caps|=mag_amd64_cap(AVX512_VBMI);
#endif
#ifdef __AVX5124VNNIW__
  caps|=mag_amd64_cap(AVX512_4VNNIW);
#endif
#ifdef __AVX5124FMAPS__
  caps|=mag_amd64_cap(AVX512_4FMAPS);
#endif
#ifdef __AVX512VBMI2__
  caps|=mag_amd64_cap(AVX512_VBMI2);
#endif
#ifdef __AVX512VNNI__
  caps|=mag_amd64_cap(AVX512_VNNI);
#endif
#ifdef __AVX512BITALG__
  caps|=mag_amd64_cap(AVX512_BITALG);
#endif
#ifdef __AVX512VPOPCNTDQ__
  caps|=mag_amd64_cap(AVX512_VPOPCNTDQ);
#endif
#ifdef __AVX512BF16__
  caps|=mag_amd64_cap(AVX512_BF16);
#endif
#ifdef __AVX512VP2INTERSECT__
  caps|=mag_amd64_cap(AVX512_VP2INTERSECT);
#endif
#ifdef __AVX512FP16__
  caps|=mag_amd64_cap(AVX512_FP16);
#endif

#ifdef __AMX_TILE__
  caps|=mag_amd64_cap(AMX_TILE);
#endif
#ifdef __AMX_INT8__
  caps|=mag_amd64_cap(AMX_INT8);
#endif
#ifdef __AMX_BF16__
  caps|=mag_amd64_cap(AMX_BF16);
#endif
#ifdef __AMX_FP16__
  caps|=mag_amd64_cap(AMX_FP16);
#endif
#ifdef __AMX_TRANSPOSE__
  caps|=mag_amd64_cap(AMX_TRANSPOSE);
#endif
#ifdef __AMX_TF32__
  caps|=mag_amd64_cap(AMX_TF32);
#endif
#ifdef __AMX_AVX512__
  caps|=mag_amd64_cap(AMX_AVX512);
#endif
#ifdef __AMX_MOVRS__
  caps|=mag_amd64_cap(AMX_MOVRS);
#endif
#ifdef __AMX_FP8__
  caps|=mag_amd64_cap(AMX_FP8);
#endif


#ifdef __BMI__
  caps|=mag_amd64_cap(BMI1);
#endif
#ifdef __BMI2__
  caps|=mag_amd64_cap(BMI2);
#endif

#ifdef __GFNI__
  caps|=mag_amd64_cap(GFNI);
#endif
#ifdef __APXF__
  caps|=mag_amd64_cap(APX_F);
#endif

  return caps;
}

#elif defined(__aarch64__) || defined(_M_ARM64)

mag_arm64_cap_bitset_t MAG_BLAS_SPECIALIZATION_FEAT_REQUEST(void) {
  mag_arm64_cap_bitset_t caps = 0;
#ifdef __ARM_NEON
  caps|=mag_arm64_cap(NEON);
#endif
#ifdef __ARM_FEATURE_DOTPROD
  caps|=mag_arm64_cap(DOTPROD);
#endif
#ifdef __ARM_FEATURE_MATMUL_INT8
  caps|=mag_arm64_cap(I8MM);
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  caps|=mag_arm64_cap(F16VECTOR);
  caps|=mag_arm64_cap(F16SCALAR);
  caps|=mag_arm64_cap(F16CVT);
#elif defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
  caps|=mag_arm64_cap(F16SCALAR);
  caps|=mag_arm64_cap(F16CVT);
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_BF16)
  caps|=mag_arm64_cap(BF16);
#endif
#ifdef __ARM_FEATURE_CRC32
  caps|=mag_arm64_cap(CRC32);
#endif
#ifdef __ARM_FEATURE_CRYPTO
  caps|=mag_arm64_cap(PMULL);
#endif
#ifdef __ARM_FEATURE_SVE
  caps|=mag_arm64_cap(SVE);
#endif
#ifdef __ARM_FEATURE_SVE2
  caps|=mag_arm64_cap(SVE2);
#endif
  return caps;
}

#elif defined(__loongarch64) /* Loongson / Godson */

mag_loongarch64_cap_bitset_t MAG_BLAS_SPECIALIZATION_FEAT_REQUEST(void) {
  mag_loongarch64_cap_bitset_t caps = 0;
#ifdef __loongarch_sx
  caps|=mag_loongarch64_cap(LSX);
#endif
#ifdef __loongarch_asx
  caps|=mag_loongarch64_cap(LASX);
#endif
  return caps;
}

#endif
