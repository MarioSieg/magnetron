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

#include <prelude.hpp>

#include <vector>

namespace {
  struct ctx_guard final {
    mag_context_t *ctx = nullptr;
    ctx_guard() { mag_ctx_create(nullptr, &ctx); }
    ~ctx_guard() { mag_ctx_destroy(ctx, false); }
  };

  mag_tensor_t *make_const(mag_context_t *ctx, mag_dtype_t dt, mag_scalar_t v) {
    mag_tensor_t *t = nullptr;
    EXPECT_EQ(MAG_OK, mag_scalar_const(nullptr, &t, ctx, dt, v, mag_device(CPU, 0)));
    return t;
  }

  double item(mag_tensor_t *t) {
    mag_scalar_t v {};
    EXPECT_EQ(MAG_OK, mag_tensor_item(nullptr, t, &v));
    return mag_scalar_is_float64(v) ? mag_scalar_as_float64(v) : static_cast<double>(mag_scalar_as_int64(v));
  }
}

TEST(scalar_const, identical_constants_are_shared) {
  ctx_guard g;
  mag_tensor_t *a = make_const(g.ctx, MAG_DTYPE_FLOAT32, mag_scalar_from_float64(0.5));
  mag_tensor_t *b = make_const(g.ctx, MAG_DTYPE_FLOAT32, mag_scalar_from_float64(0.5));
  mag_tensor_t *other_value = make_const(g.ctx, MAG_DTYPE_FLOAT32, mag_scalar_from_float64(0.25));
  mag_tensor_t *other_dtype = make_const(g.ctx, MAG_DTYPE_BFLOAT16, mag_scalar_from_float64(0.5));
  EXPECT_EQ(a, b);
  EXPECT_NE(a, other_value);
  EXPECT_NE(a, other_dtype);
  EXPECT_EQ(0.5, item(a));
  EXPECT_EQ(0.25, item(other_value));
  EXPECT_EQ(0.5, item(other_dtype));
  for (mag_tensor_t *t : {a, b, other_value, other_dtype}) mag_tensor_decref(t);
}

TEST(scalar_const, same_bits_other_scalar_type_is_another_constant) {
  ctx_guard g;
  mag_scalar_t f = mag_scalar_from_float64(1.0);
  mag_scalar_t i = mag_scalar_from_int64(f.value.int64); /* Bit pattern of 1.0 as an integer */
  mag_tensor_t *a = make_const(g.ctx, MAG_DTYPE_FLOAT32, f);
  mag_tensor_t *b = make_const(g.ctx, MAG_DTYPE_FLOAT32, i);
  EXPECT_NE(a, b);
  EXPECT_EQ(1.0, item(a));
  EXPECT_EQ(static_cast<double>(static_cast<float>(f.value.int64)), item(b));
  mag_tensor_decref(a);
  mag_tensor_decref(b);
}

TEST(scalar_const, constants_are_immutable) {
  ctx_guard g;
  mag_tensor_t *c = make_const(g.ctx, MAG_DTYPE_FLOAT32, mag_scalar_from_float64(2.0));
  mag_tensor_t *x = nullptr;
  ASSERT_EQ(MAG_OK, mag_scalar(nullptr, &x, g.ctx, MAG_DTYPE_FLOAT32, mag_scalar_from_float64(3.0), mag_device(CPU, 0)));
  mag_error_t err {};
  EXPECT_NE(MAG_OK, mag_fill_(&err, c, mag_scalar_from_float64(7.0)));
  mag_tensor_t *out = nullptr;
  EXPECT_NE(MAG_OK, mag_add_(&err, &out, c, x));
  EXPECT_EQ(2.0, item(c)); /* Untouched by the refused writes */
  ASSERT_EQ(MAG_OK, mag_add_(&err, &out, x, c)); /* Reading a constant is fine, mag_scalar tensors stay writable */
  EXPECT_EQ(5.0, item(x));
  mag_tensor_decref(out);
  mag_tensor_decref(x);
  mag_tensor_decref(c);
}

TEST(scalar_const, overflow_keeps_handed_out_tensors_valid) {
  ctx_guard g;
  std::vector<mag_tensor_t *> held;
  for (int i=0; i < 3000; ++i) /* More than the cache holds: it is flushed several times */
    held.push_back(make_const(g.ctx, MAG_DTYPE_INT64, mag_scalar_from_int64(i)));
  for (int i=0; i < 3000; ++i) EXPECT_EQ(static_cast<double>(i), item(held[i]));
  for (mag_tensor_t *t : held) mag_tensor_decref(t);
}

TEST(scalar_const, cached_constants_are_not_counted_as_alive) {
  ctx_guard g;
  mag_tensor_t *c = make_const(g.ctx, MAG_DTYPE_FLOAT32, mag_scalar_from_float64(1.0));
  mag_tensor_t *user = nullptr;
  ASSERT_EQ(MAG_OK, mag_scalar(nullptr, &user, g.ctx, MAG_DTYPE_FLOAT32, mag_scalar_from_float64(1.0), mag_device(CPU, 0)));
  mag_tensor_decref(c); /* Only the cache holds the constant now */
  EXPECT_TRUE(mag_ctx_tensors_alive(g.ctx)); /* A user tensor keeps the context busy */
  mag_tensor_decref(user);
  ASSERT_EQ(MAG_OK, mag_ctx_sync(nullptr, g.ctx)); /* Queued async commands hold references until they ran */
  EXPECT_FALSE(mag_ctx_tensors_alive(g.ctx)); /* Cached constants alone do not: the context can be destroyed, no leak is reported */
}
