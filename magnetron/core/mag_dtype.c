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

#include "mag_context.h"
#include "mag_alloc.h"
#include "mag_tensor.h"
#include "mag_float16.h"
#include "mag_bfloat16.h"
#include "mag_float8_e4m3fn.h"

const mag_type_traits_t *mag_type_trait(mag_dtype_t type) {
  static const mag_type_traits_t infos[MAG_DTYPE__NUM] = {
    [MAG_DTYPE_FLOAT32] = {
      .name = "f32",
      .size = sizeof(mag_f32_t),
      .alignment = __alignof(mag_f32_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = -MAG_F32_MAX}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = MAG_F32_MAX}
      },
    },
    [MAG_DTYPE_FLOAT16] = {
      .name = "f16",
      .size = sizeof(mag_float16_t),
      .alignment = __alignof(mag_float16_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = -65504.0}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = 65504.0}
      },
    },
    [MAG_DTYPE_BFLOAT16] = {
      .name = "bf16",
      .size = sizeof(mag_bfloat16_t),
      .alignment = __alignof(mag_bfloat16_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = -3.3895313892515355e38}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = 3.3895313892515355e38}
      },
    },
    [MAG_DTYPE_FLOAT8_E4M3FN] = {
      .name = "f8e4m3fn",
      .size = sizeof(mag_float8_e4m3fn_t),
      .alignment = __alignof(mag_float8_e4m3fn_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = -448.0}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_F64,
        .value = {.float64 = 448.0}
      },
    },
    [MAG_DTYPE_BOOLEAN] = {
      .name = "bool",
      .size = sizeof(mag_u8_t),
      .alignment = __alignof(mag_u8_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = 0}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = 1}
      },
    },
    [MAG_DTYPE_UINT8] = {
      .name = "u8",
      .size = sizeof(mag_u8_t),
      .alignment = __alignof(mag_u8_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = 0}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = MAG_U8_MAX}
      },
    },
    [MAG_DTYPE_INT8] = {
      .name = "i8",
      .size = sizeof(mag_i8_t),
      .alignment = __alignof(mag_i8_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = INT8_MIN}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = MAG_I8_MAX}
      },
    },
    [MAG_DTYPE_UINT16] = {
      .name = "u16",
      .size = sizeof(mag_u16_t),
      .alignment = __alignof(mag_u16_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = 0}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = MAG_U16_MAX}
      },
    },
    [MAG_DTYPE_INT16] = {
      .name = "i16",
      .size = sizeof(mag_i16_t),
      .alignment = __alignof(mag_i16_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = INT16_MIN}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = MAG_I16_MAX}
      },
    },
    [MAG_DTYPE_UINT32] = {
      .name = "u32",
      .size = sizeof(mag_u32_t),
      .alignment = __alignof(mag_u32_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = 0}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = MAG_U32_MAX}
      },
    },
    [MAG_DTYPE_INT32] = {
      .name = "i32",
      .size = sizeof(mag_i32_t),
      .alignment = __alignof(mag_i32_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = INT32_MIN}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = MAG_I32_MAX}
      },
    },
    [MAG_DTYPE_UINT64] = {
      .name = "u64",
      .size = sizeof(mag_u64_t),
      .alignment = __alignof(mag_u64_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = 0}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_U64,
        .value = {.uint64 = MAG_U64_MAX}
      },
    },
    [MAG_DTYPE_INT64] = {
      .name = "i64",
      .size = sizeof(mag_i64_t),
      .alignment = __alignof(mag_i64_t),
      .min_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = INT64_MIN}
      },
      .max_val = (mag_scalar_t) {
        .type = MAG_SCALAR_TYPE_I64,
        .value = {.int64 = MAG_I64_MAX}
      },
    },
  };
  return &infos[type];
}

bool mag_type_category_is_floating_point(mag_dtype_t type) {
  return mag_dtype_bit(type) & MAG_DTYPE_MASK_FP;
}

bool mag_type_category_is_unsigned_integer(mag_dtype_t type) {
  return mag_dtype_bit(type) & MAG_DTYPE_MASK_UINT;
}

bool mag_type_category_is_signed_integer(mag_dtype_t type) {
  return mag_dtype_bit(type) & MAG_DTYPE_MASK_SINT;
}

bool mag_type_category_is_integer(mag_dtype_t type) {
  return mag_dtype_bit(type) & MAG_DTYPE_MASK_INTEGER;
}

bool mag_type_category_is_integral(mag_dtype_t type) {
  return mag_dtype_bit(type) & MAG_DTYPE_MASK_INTEGRAL;
}

bool mag_type_category_is_numeric(mag_dtype_t type) {
  return mag_dtype_bit(type) & MAG_DTYPE_MASK_NUMERIC;
}

bool mag_promote_type(mag_dtype_t *out, mag_dtype_t lhs, mag_dtype_t rhs) {
  static const mag_u8_t mag_type_promotion_rules[MAG_DTYPE__NUM][MAG_DTYPE__NUM] = {
    [MAG_DTYPE_FLOAT32] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_INT8] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_INT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_INT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_INT64] = MAG_DTYPE_FLOAT32,
    },
    [MAG_DTYPE_FLOAT16] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_INT8] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_INT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_INT32] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_INT64] = MAG_DTYPE_FLOAT16,
    },
    [MAG_DTYPE_BFLOAT16] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_INT8] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_INT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_INT32] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_INT64] = MAG_DTYPE_BFLOAT16,
    },
    [MAG_DTYPE_FLOAT8_E4M3FN] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT8_E4M3FN,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_FLOAT8_E4M3FN,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_INT8] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_INT16] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_INT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_INT64] = MAG_DTYPE_FLOAT32,
    },
    [MAG_DTYPE_BOOLEAN] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT8_E4M3FN,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_BOOLEAN,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_UINT8,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT8,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_UINT16,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT16,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_UINT32,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_UINT8] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_UINT8,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_UINT8,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT16,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_UINT16,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT16,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_UINT32,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_INT8] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_INT8,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_INT16,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT8,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_INT32,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT16,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_UINT16] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_UINT16,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_UINT16,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT32, /* lossless, and symmetric with the INT8 row */
      [MAG_DTYPE_UINT16] = MAG_DTYPE_UINT16,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_UINT32,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_INT16] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_INT16,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_INT16,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT16,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_INT32,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT16,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_UINT32] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_UINT32,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_UINT32,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT64, /* lossless, and symmetric with the INT8 row */
      [MAG_DTYPE_UINT16] = MAG_DTYPE_UINT32,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT64, /* lossless, and symmetric with the INT16 row */
      [MAG_DTYPE_UINT32] = MAG_DTYPE_UINT32,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_INT32] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_INT32,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_INT32,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT32,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_UINT64] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_UINT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
    [MAG_DTYPE_INT64] = {
      [MAG_DTYPE_FLOAT32] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_FLOAT16] = MAG_DTYPE_FLOAT16,
      [MAG_DTYPE_BFLOAT16] = MAG_DTYPE_BFLOAT16,
      [MAG_DTYPE_FLOAT8_E4M3FN] = MAG_DTYPE_FLOAT32,
      [MAG_DTYPE_BOOLEAN] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT8] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT8] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT16] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT16] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT32] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT32] = MAG_DTYPE_INT64,
      [MAG_DTYPE_UINT64] = MAG_DTYPE_INT64,
      [MAG_DTYPE_INT64] = MAG_DTYPE_INT64,
    },
  };
  if (mag_unlikely(lhs >= MAG_DTYPE__NUM || rhs >= MAG_DTYPE__NUM)) return false;
  *out = (mag_dtype_t)mag_type_promotion_rules[lhs][rhs];
  return *out < MAG_DTYPE__NUM;
}