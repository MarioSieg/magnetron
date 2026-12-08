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

#ifndef MAG_OPERATOR_H
#define MAG_OPERATOR_H

#include "mag_def.h"
#include "mag_reduce_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mag_opflags_t {
  MAG_OP_FLAG_NONE = 0,
  MAG_OP_FLAG_SUPPORTS_INPLACE = 1<<0,            /* Allows to be executed inplace on the input tensor. */
  MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING = 1<<1,  /* Supports multithreading on CPU. */
  MAG_OP_FLAG_GRAD_READS_IN = 1<<2,               /* Gradients of this op read inputs */
  MAG_OP_FLAG_GRAD_READS_OUT = 1<<3,              /* Gradients of this op reads outputs */
  MAG_OP_FLAG_META = 1<<4,                        /* Metadata op only, never touches storage mem */
  MAG_OP_FLAG_VALIDATES_INPUT = 1<<5,             /* Kernel validates input data  (for example indices) so its runs even it output is empty */
} mag_opflags_t;

#define MAG_OP_FLAGS_COMMON (MAG_OP_FLAG_SUPPORTS_INPLACE+MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING)
#define MAG_OP_INOUT_DYN (MAG_U32_MAX-1) /* Flags flexible input/output count. Used for operations that can have arbitrary number of inputs/outputs such as split or cat. */

typedef union mag_op_params_t {
  struct {
    mag_i64_t rank;
    mag_i64_t shape[MAG_MAX_DIMS];
    mag_i64_t strides[MAG_MAX_DIMS];
    mag_i64_t offset;
  } strided;
  struct {
    mag_i64_t original_axes[MAG_MAX_DIMS];
  } transpose;
  struct {
    mag_i64_t rank;
    mag_i64_t axes[MAG_MAX_DIMS];
  } permute;
  struct {
    mag_i64_t ndims;
    mag_i64_t dims[MAG_MAX_DIMS];
  } flip;
  struct {
    mag_i64_t diag;
  } trilu;
  struct {
    mag_scalar_t start;
    mag_scalar_t step;
  } arange;
  struct {
    mag_reduce_plan_t red_plan;
  } reduction;
  struct {
    mag_i64_t k;
    mag_i64_t dim;
    bool largest : 1;
    bool sorted : 1;
  } topk;
  struct {
    mag_i64_t dim;
    bool descending : 1;
    bool stable : 1;
  } sort;
  struct {
    mag_i64_t minlength;
  } bincount;
  struct {
    bool count_only;
  } nonzero;
  struct {
    mag_i64_t spatial;
    mag_i64_t stride[3]; /* Spatial=3 is max dim for conv */
    mag_i64_t padding[3];
    mag_i64_t dilation[3];
    mag_i64_t output_padding[3];
    mag_i64_t groups;
  } conv;
  struct {
    mag_i64_t spatial;
    mag_i64_t out_size[3];
    mag_f64_t scale[3];
    mag_interp_mode_t mode : 8;
    bool align_corners : 1;
    bool antialias : 1;
  } interp;
  struct {
    mag_i64_t dim;
  } cumu;
  struct {
    mag_i64_t dim1;
  } softmax;
  struct {
    mag_i64_t rank;
    mag_i64_t pre_pad[MAG_MAX_DIMS];
    mag_i64_t post_pad[MAG_MAX_DIMS];
    mag_pad_mode_t mode;
    mag_scalar_t value;
  } pad;
  struct {
    mag_i64_t samples;
    bool replacement;
  } multinomial;
  struct {
    mag_i64_t dim;
  } cat;
  struct {
    mag_i64_t dim;
    mag_i64_t start;
    mag_i64_t len;
    mag_i64_t step;
  } slice;
  struct {
    mag_i64_t num_classes;
  } one_hot;
  struct {
    mag_i64_t rank;
    mag_i64_t in_rank;
    mag_i64_t in_shape[MAG_MAX_DIMS];
    mag_i64_t out_shape[MAG_MAX_DIMS];
  } repeat;
  struct {
    bool flatten;
    mag_i64_t dim;
    mag_i64_t rank;
    mag_i64_t out_shape[MAG_MAX_DIMS];
    const mag_i64_t *counts;
    mag_i64_t count_len;
  } repeat_interleave;
  struct {
    mag_i64_t dim;
  } gather;
  struct {
    mag_i64_t dim;
    mag_f64_t alpha;
  } index_add;
  struct {
    mag_i64_t dim;
  } scatter;
  struct {
    mag_scalar_t value;
  } fill;
  struct {
    mag_scalar_t low;
    mag_scalar_t high;
  } uniform;
  struct {
    mag_scalar_t mean;
    mag_scalar_t std;
  } normal;
  struct {
    mag_f64_t p;
  } bernoulli;
  struct {
    mag_f64_t eps;
    mag_f64_t weight_offset;
    mag_f64_t sq_scale;
    mag_u32_t gated;
  } rms_norm;
} mag_op_params_t;

#define mag_opdef(_, __)\
  _(NOP, 0, 0, NONE, MAG_OP_FLAG_NONE, NULL)__\
  _(FILL, 0, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(MASKED_FILL, 2, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, masked_fill)__\
  _(RAND_UNIFORM, 0, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(RAND_NORMAL, 0, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(RAND_BERNOULLI, 0, 1, BOOL, MAG_OP_FLAG_NONE, NULL)__\
  _(RAND_PERM, 0, 1, INTEGER, MAG_OP_FLAG_NONE, NULL)__\
  _(ARANGE, 0, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(ONE_HOT, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_VALIDATES_INPUT, NULL)__\
  _(CLONE, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, clone)__\
  _(CAST, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, cast)__\
  _(MEAN, 1, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, mean)__\
  _(MINIMA, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, minima)__\
  _(MAXIMA, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, maxima)__\
  _(ARGMIN, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(ARGMAX, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(SUM, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, sum)__\
  _(PROD, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, prod)__\
  _(ALL, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(ANY, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(TOPK, 1, 2, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, topk)__\
  _(SORT, 1, 2, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, sort)__\
  _(ARGSORT, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(BINCOUNT, MAG_OP_INOUT_DYN, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(NONZERO, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(ABS, 1, 1, NUMERIC, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, abs)__\
  _(SGN, 1, 1, NUMERIC, MAG_OP_FLAGS_COMMON, zero_unary)__\
  _(NEG, 1, 1, NUMERIC, MAG_OP_FLAGS_COMMON, neg)__\
  _(LOG, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, log)__\
  _(LOG10, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, log10)__\
  _(LOG1P, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, log1p)__\
  _(LOG2, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, log2)__\
  _(SQR, 1, 1, NUMERIC, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, sqr)__\
  _(RCP, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, rcp)__\
  _(SQRT, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_OUT, sqrt)__\
  _(RSQRT, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_OUT, rsqrt)__\
  _(SIN, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, sin)__\
  _(COS, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, cos)__\
  _(TAN, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, tan)__\
  _(SINH, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, sinh)__\
  _(COSH, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, cosh)__\
  _(TANH, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_OUT, tanh)__\
  _(ASIN, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, asin)__\
  _(ACOS, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, acos)__\
  _(ATAN, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, atan)__\
  _(ASINH, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, asinh)__\
  _(ACOSH, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, acosh)__\
  _(ATANH, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, atanh)__\
  _(STEP, 1, 1, FP, MAG_OP_FLAGS_COMMON, zero_unary)__\
  _(ERF, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, erf)__\
  _(ERFC, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, erfc)__\
  _(EXP, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_OUT, exp)__\
  _(EXP2, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, exp2)__\
  _(EXPM1, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, expm1)__\
  _(FLOOR, 1, 1, FP, MAG_OP_FLAGS_COMMON, zero_unary)__\
  _(CEIL, 1, 1, FP, MAG_OP_FLAGS_COMMON, zero_unary)__\
  _(ROUND, 1, 1, FP, MAG_OP_FLAGS_COMMON, zero_unary)__\
  _(TRUNC, 1, 1, FP, MAG_OP_FLAGS_COMMON, zero_unary)__\
  _(SOFTMAX, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_OUT, softmax)__\
  _(SIGMOID, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_OUT, sigmoid)__\
  _(HARD_SIGMOID, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, hard_sigmoid)__\
  _(SILU, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, silu)__\
  _(RELU, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_OUT, relu)__\
  _(GELU, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, gelu)__\
  _(GELU_APPROX, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, gelu_approx)__\
  _(TRIL, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, tril)__\
  _(TRIU, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, triu)__\
  _(MULTINOMIAL, 1, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(CAT, MAG_OP_INOUT_DYN, 1, ALL, MAG_OP_FLAGS_COMMON, cat)__\
  _(ADD, 2, 1, NUMERIC, MAG_OP_FLAGS_COMMON, add)__\
  _(SUB, 2, 1, NUMERIC, MAG_OP_FLAGS_COMMON, sub)__\
  _(MUL, 2, 1, NUMERIC, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, mul)__\
  _(DIV, 2, 1, NUMERIC, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, div)__\
  _(FLOORDIV, 2, 1, NUMERIC, MAG_OP_FLAGS_COMMON, zero_binary)__\
  _(MOD, 2, 1, NUMERIC, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, mod)__\
  _(POW, 2, 1, NUMERIC, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, pow)__\
  _(MATMUL, 2, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, matmul)__\
  _(REPEAT_BACK, 2, 1, FP, MAG_OP_FLAGS_COMMON, NULL)__\
  _(GATHER, 2, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN|MAG_OP_FLAG_VALIDATES_INPUT, gather)__\
  _(AND, 2, 1, INTEGRAL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(OR, 2, 1, INTEGRAL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(XOR, 2, 1, INTEGRAL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(NOT, 1, 1, INTEGRAL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(SHL, 2, 1, INTEGER, MAG_OP_FLAGS_COMMON, NULL)__\
  _(SHR, 2, 1, INTEGER, MAG_OP_FLAGS_COMMON, NULL)__\
  _(EQ, 2, 1, ALL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(NE, 2, 1, ALL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(LE, 2, 1, ALL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(GE, 2, 1, ALL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(LT, 2, 1, ALL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(GT, 2, 1, ALL, MAG_OP_FLAGS_COMMON, NULL)__\
  _(WHERE, 3, 1, ALL, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, where)__\
  _(MIN, 2, 1, ALL, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, min)__\
  _(MAX, 2, 1, ALL, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, max)__\
  _(CLAMP, 3, 1, ALL, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, clamp)__\
  _(LERP, 3, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, lerp)__\
  _(PAD, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, pad)__\
  _(EYE, 0, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(CUSUM, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, cusum)__\
  _(CUPROD, 1, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, cuprod)__\
  _(CUMAX, 1, 2, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, cumax)__\
  _(CUMIN, 1, 2, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, cumin)__\
  _(REPEAT, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, repeat)__\
  _(REPEAT_INTERLEAVE, MAG_OP_INOUT_DYN, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, repeat_interleave)__\
  _(INDEX_ADD, 3, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN|MAG_OP_FLAG_VALIDATES_INPUT, index_add)__\
  _(EMBEDDING, 2, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN|MAG_OP_FLAG_VALIDATES_INPUT, embedding)__\
  _(SCATTER, 3, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN|MAG_OP_FLAG_VALIDATES_INPUT, scatter)__\
  _(SCATTER_ADD, 3, 1, NUMERIC, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN|MAG_OP_FLAG_VALIDATES_INPUT, scatter_add)__\
  _(CONV, MAG_OP_INOUT_DYN, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, conv)__\
  _(CONV_T, MAG_OP_INOUT_DYN, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, convT)__\
  _(CONV_WGRAD, 2, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(INTERPOLATE, 1, 1, ALL, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, interpolate)__\
  _(INTERPOLATE_BACK, 1, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING, NULL)__\
  _(RMS_NORM, MAG_OP_INOUT_DYN, 1, FP, MAG_OP_FLAG_SUPPORT_CPU_MULTITHREADING|MAG_OP_FLAG_GRAD_READS_IN, rms_norm)__\
  _(SOFTPLUS, 1, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, softplus)__\
  _(SWIGLU, 2, 1, FP, MAG_OP_FLAGS_COMMON|MAG_OP_FLAG_GRAD_READS_IN, swiglu)__\
  _(STRIDED_VIEW, 1, 1, ALL, MAG_OP_FLAG_META, strided_view)__

/* Standard opcodes, not including initialization operators. */
typedef enum mag_opcode_t {
#define _(enu, in, out, dtm, flags, diff) MAG_OP_##enu
  mag_opdef(_, MAG_SEP)
#undef _
  MAG_OP__NUM
} mag_opcode_t;
mag_static_assert(MAG_OP_NOP == 0);
mag_static_assert(MAG_OP_STRIDED_VIEW+1 == MAG_OP__NUM);
mag_static_assert(MAG_OP__NUM <= 0xff); /* Must fit in one byte */

typedef mag_u16_t mag_dtype_mask_t; /* Bitmask of supported dtypes, 1 bit per dtype. */
mag_static_assert(MAG_DTYPE__NUM <= 16); /* Must fit in 8 bits, if this fails increase the type of dtpe_mask. */
#define mag_dtype_bit(x) (((mag_dtype_mask_t)1)<<((x)&((sizeof(mag_dtype_mask_t)<<3)-1)))
#define mag_dtype_mask(enume) mag_dtype_bit(MAG_DTYPE_##enume)
#define MAG_DTYPE_MASK_NONE 0
#define MAG_DTYPE_MASK_FP (mag_dtype_mask(FLOAT32)|mag_dtype_mask(FLOAT16)|mag_dtype_mask(BFLOAT16)|mag_dtype_mask(FLOAT8_E4M3FN))
#define MAG_DTYPE_MASK_UINT (mag_dtype_mask(UINT8)|mag_dtype_mask(UINT16)|mag_dtype_mask(UINT32)|mag_dtype_mask(UINT64))
#define MAG_DTYPE_MASK_SINT (mag_dtype_mask(INT8)|mag_dtype_mask(INT16)|mag_dtype_mask(INT32)|mag_dtype_mask(INT64))
#define MAG_DTYPE_MASK_INTEGER (MAG_DTYPE_MASK_UINT|MAG_DTYPE_MASK_SINT)
#define MAG_DTYPE_MASK_INTEGRAL (mag_dtype_mask(BOOLEAN)|MAG_DTYPE_MASK_INTEGER)
#define MAG_DTYPE_MASK_NUMERIC (MAG_DTYPE_MASK_INTEGER|MAG_DTYPE_MASK_FP)
#define MAG_DTYPE_MASK_BOOL (mag_dtype_mask(BOOLEAN))
#define MAG_DTYPE_MASK_ALL (MAG_DTYPE_MASK_NUMERIC|MAG_DTYPE_MASK_BOOL)

typedef struct mag_au_state_t mag_au_state_t;

/* Stores operator metadata such as operation type, number of inputs and parameters, and the types of the parameters. */
typedef struct mag_op_traits_t {
  const char *const mnemonic;
  const mag_u32_t in;
  const mag_u32_t out;
  const mag_dtype_mask_t dtype_mask;
  const mag_opflags_t flags;
  mag_status_t (*const backward)(mag_error_t *, mag_au_state_t *, mag_tensor_t **);
} mag_op_traits_t;

extern MAG_EXPORT const mag_op_traits_t *mag_op_trait(mag_opcode_t op); /* Get operation metadata for a specific opcode. */

#ifdef __cplusplus
}
#endif

#endif
