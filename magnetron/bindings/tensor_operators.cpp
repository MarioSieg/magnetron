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

#include "prelude.hpp"
#include "op_recorder.hpp"

#include <core/mag_operator.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>

namespace mag::bindings {
  [[nodiscard]] static std::array<mag_i64_t, 3> parse_conv_param(nb::handle h, mag_i64_t spatial, const char *what) {
    std::array<mag_i64_t, 3> out {};
    if (nb::isinstance<nb::int_>(h)) {
      auto ax = nb::cast<mag_i64_t>(h);
      for (mag_i64_t i=0; i < spatial; ++i) out[i] = ax;
      return out;
    }
    std::vector<mag_i64_t> v = parse_i64_list_handle(h, what);
    if (static_cast<mag_i64_t>(v.size()) != spatial)
      throw nb::value_error((std::string(what) + ": expected an mag_i32_t or a sequence of " + std::to_string(spatial) + " ints").c_str());
    std::copy(v.begin(), v.end(), out.begin());
    return out;
  }

  [[nodiscard]] static mag_interp_mode_t parse_interp_mode(std::string_view mode) {
    if (mode == "nearest") return MAG_INTERP_MODE_NEAREST;
    if (mode == "nearest-exact") return MAG_INTERP_MODE_NEAREST_EXACT;
    if (mode == "linear") return MAG_INTERP_MODE_LINEAR;
    if (mode == "bilinear") return MAG_INTERP_MODE_BILINEAR;
    if (mode == "bicubic") return MAG_INTERP_MODE_BICUBIC;
    if (mode == "trilinear") return MAG_INTERP_MODE_TRILINEAR;
    if (mode == "area") return MAG_INTERP_MODE_AREA;
    throw nb::value_error(("interpolate: unknown mode '" + std::string(mode) + "', expected one of nearest, nearest-exact, linear, bilinear, bicubic, trilinear, area").c_str());
  }

  [[nodiscard]] static mag_pad_mode_t parse_pad_mode(std::string_view mode) {
    if (mode == "constant") return MAG_PAD_MODE_CONSTANT;
    if (mode == "reflect") return MAG_PAD_MODE_REFLECT;
    if (mode == "replicate") return MAG_PAD_MODE_REPLICATE;
    if (mode == "circular") return MAG_PAD_MODE_CIRCULAR;
    throw nb::value_error(("pad: unknown mode '" + std::string(mode) + "', expected one of constant, reflect, replicate, circular").c_str());
  }

  template <const bool T>
  [[nodiscard]] static tensor_wrapper conv_impl(
    const tensor_wrapper &self,
    const tensor_wrapper &weight,
    nb::handle bias_h,
    mag_i64_t spatial,
    nb::handle stride_h,
    nb::handle padding_h,
    nb::handle output_padding_h,
    nb::handle dilation_h,
    mag_i64_t groups
  ) {
    const char *name = T ? "convT" : "conv";
    tensor_wrapper bias;
    if (!bias_h.is_none()) {
      if (!nb::isinstance<tensor_wrapper>(bias_h))
        throw nb::type_error((std::string(name) + ": bias must be a Tensor or None").c_str());
      bias = nb::cast<tensor_wrapper>(bias_h);
    }
    mag_tensor_t *b = bias ? *bias : nullptr;
    std::array<mag_i64_t, 3> stride = parse_conv_param(stride_h, spatial, "stride");
    std::array<mag_i64_t, 3> padding = parse_conv_param(padding_h, spatial, "padding");
    std::array<mag_i64_t, 3> dilation = parse_conv_param(dilation_h, spatial, "dilation");
    std::array<mag_i64_t, 3> output_padding = T ? parse_conv_param(output_padding_h, spatial, "output_padding") : std::array<mag_i64_t, 3>{};
    mag_tensor_t *out = nullptr;
    mag_error_t err {};
    auto invoke = [&]() -> mag_status_t {
      return T
        ? mag_convT(&err, &out, *self, *weight, b, spatial, stride.data(), padding.data(), output_padding.data(), dilation.data(), groups)
        : mag_conv(&err, &out, *self, *weight, b, spatial, stride.data(), padding.data(), dilation.data(), groups);
    };
    if constexpr (enable_op_recorder) {
      std::vector<mag_tensor_t *> ins {*self, *weight};
      if (b) ins.emplace_back(b);
      op_recorder::singleton().profile(T ? MAG_OP_CONV_T : MAG_OP_CONV, [&] {
        throw_if_error(invoke_auto_gil(invoke), err);
      }, ins);
    } else {
      throw_if_error(invoke_no_gil(invoke), err);
    }
    return tensor_wrapper{out};
  }

  template <const bool Inplace>
  [[nodiscard]] static mag_tensor_t *pow_impl(const tensor_wrapper &a, nb::handle rhs) {
    mag_tensor_t *out = nullptr;
    mag_error_t err {};
    if (nb::isinstance<nb::int_>(rhs) || nb::isinstance<nb::float_>(rhs)) {
      mag_scalar_t e = scalar_from_py_number(rhs);
      auto invoke = [&] { return Inplace ? mag_pow_scalar_(&err, &out, *a, e) : mag_pow_scalar(&err, &out, *a, e); };
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_POW, [&] { throw_if_error(invoke_auto_gil(a, invoke), err); }, {*a});
      } else {
        throw_if_error(invoke_auto_gil(a, invoke), err);
      }
      return out;
    }
    tensor_wrapper b = normalize_rhs_to_tensor(a, rhs);
    auto invoke = [&] { return Inplace ? mag_pow_(&err, &out, *a, *b) : mag_pow(&err, &out, *a, *b); };
    if constexpr (enable_op_recorder) {
      op_recorder::singleton().profile(MAG_OP_POW, [&] { throw_if_error(invoke_auto_gil(a, b, invoke), err); }, {*a, *b});
    } else {
      throw_if_error(invoke_auto_gil(a, b, invoke), err);
    }
    return out;
  }

  [[nodiscard]] static tensor_wrapper clamp_bound_to_tensor(const tensor_wrapper &self, nb::handle h) {
    mag_dtype_t dt = mag_tensor_type(*self);
    if (nb::isinstance<nb::int_>(h) && !nb::isinstance<nb::bool_>(h) && mag_type_category_is_integer(dt)) {
      size_t bits = mag_type_trait(dt)->size<<3;
      bool is_signed = mag_type_category_is_signed_integer(dt);
      auto lo = is_signed ? nb::int_(bits == 64 ? std::numeric_limits<mag_i64_t>::min() : -(static_cast<mag_i64_t>(1)<<(bits-1))) : nb::int_(0);
      auto hi = is_signed ? nb::int_(bits == 64 ? std::numeric_limits<mag_i64_t>::max() : ((static_cast<mag_i64_t>(1)<<(bits-1))-1))
        : nb::steal(PyLong_FromUnsignedLongLong(bits == 64 ? std::numeric_limits<mag_u64_t>::max() : ((1ull<<bits)-1)));
      if (h < lo) return normalize_rhs_to_tensor(self, lo);
      if (h > hi) return normalize_rhs_to_tensor(self, hi);
    }
    return normalize_rhs_to_tensor(self, h);
  }

  [[nodiscard]] static std::optional<tensor_wrapper> clamp_widen(const tensor_wrapper &self, std::initializer_list<nb::handle> bounds) {
    mag_dtype_t dt = mag_tensor_type(*self);
    if (!mag_type_category_is_integer(dt) || dt == MAG_DTYPE_INT64 || dt == MAG_DTYPE_UINT64) return std::nullopt;
    size_t bits = mag_type_trait(dt)->size<<3;
    bool is_signed = mag_type_category_is_signed_integer(dt);
    auto lo = is_signed ? nb::int_(-(static_cast<mag_i64_t>(1)<<(bits-1))) : nb::int_(0);
    auto hi = nb::int_(is_signed ? ((static_cast<mag_i64_t>(1)<<(bits-1))-1) : static_cast<mag_i64_t>((1ull<<bits)-1));
    for (auto&& handle : bounds)
      if (nb::isinstance<nb::int_>(handle) && !nb::isinstance<nb::bool_>(handle) && (handle < lo || handle > hi))
        return call_op(mag_cast, *self, MAG_DTYPE_INT64);
    return std::nullopt;
  }
}

#define bind_unary_pair(cls, name, opcode, doc) bind_unary_pair_named(cls, name, name, opcode, doc)

#define bind_unary_pair_named(cls, py_name, c_name, opcode, doc) \
  cls \
    .def(#py_name, [](const tensor_wrapper &self) -> tensor_wrapper { \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(self, [&] { return mag_##c_name(&err, &out, *self); }), err); \
        }, {*self}); \
      } else { \
        throw_if_error(invoke_auto_gil(self, [&] { return mag_##c_name(&err, &out, *self); }), err); \
      } \
      return tensor_wrapper {out}; \
    }, doc) \
    .def(#py_name "_", [](tensor_wrapper &self) -> tensor_wrapper& { \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(self, [&] { return mag_##c_name##_(&err, &out, *self); }), err); \
        }, {*self}); \
      } else { \
        throw_if_error(invoke_auto_gil(self, [&] { return mag_##c_name##_(&err, &out, *self); }), err); \
      } \
      if (self) mag_tensor_decref(*self); \
      *self = out; \
      return self; \
    }, "In-place version.", nb::rv_policy::reference)

#define bind_binary_full_named(cls, dunder_name, c_name, named_name, opcode, doc) \
  cls.def("__" #dunder_name "__", \
    [](const tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper { \
      tensor_wrapper b = normalize_rhs_to_tensor(a, rhs); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
        }, {*a, *b}); \
      } else { \
        throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
      } \
      return tensor_wrapper{out}; \
    }, "rhs"_a, doc); \
  cls.def("__r" #dunder_name "__", \
    [](const tensor_wrapper &a, nb::handle lhs) -> tensor_wrapper { \
      tensor_wrapper l = normalize_rhs_to_tensor(a, lhs); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(l, a, [&] { return mag_##c_name(&err, &out, *l, *a); }), err); \
        }, {*l, *a}); \
      } else { \
        throw_if_error(invoke_auto_gil(l, a, [&] { return mag_##c_name(&err, &out, *l, *a); }), err); \
      } \
      return tensor_wrapper{out}; \
    }, "lhs"_a, "Right-hand side of " #named_name " (reflected)."); \
  cls.def("__i" #dunder_name "__", \
    [](tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper& { \
      tensor_wrapper b = normalize_rhs_to_tensor(a, rhs); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name##_(&err, &out, *a, *b); }), err); \
        }, {*a, *b}); \
      } else { \
        throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name##_(&err, &out, *a, *b); }), err); \
      } \
      if (a) mag_tensor_decref(*a); \
      *a = out; \
      return a; \
    }, "rhs"_a, "In-place " #named_name ".", nb::rv_policy::reference); \
  cls.def(#named_name, \
    [](const tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper { \
      tensor_wrapper b = normalize_rhs_to_tensor(a, rhs); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
        }, {*a, *b}); \
      } else { \
        throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
      } \
      return tensor_wrapper{out}; \
    }, "rhs"_a, doc); \
  cls.def(#named_name "_", \
    [](tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper& { \
      tensor_wrapper b = normalize_rhs_to_tensor(a, rhs); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name##_(&err, &out, *a, *b); }), err); \
      if (a) mag_tensor_decref(*a); \
      *a = out; \
      return a; \
    }, "rhs"_a, "In-place version.", nb::rv_policy::reference)

#define bind_compare(cls, dunder_name, c_name, named_name, opcode, doc) \
  cls.def("__" #dunder_name "__", \
    [](const tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper { \
      tensor_wrapper b = normalize_rhs_to_tensor(a, rhs); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
        }, {*a, *b}); \
      } else { \
        throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
      } \
      return tensor_wrapper{out}; \
    }, "rhs"_a, doc); \
  cls.def(#named_name, \
    [](const tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper { \
      tensor_wrapper b = normalize_rhs_to_tensor(a, rhs); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      if constexpr (enable_op_recorder) { \
        op_recorder::singleton().profile(opcode, [&] { \
          throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
        }, {*a, *b}); \
      } else { \
        throw_if_error(invoke_auto_gil(a, b, [&] { return mag_##c_name(&err, &out, *a, *b); }), err); \
      } \
      return tensor_wrapper{out}; \
    }, "rhs"_a, doc)

#define bind_stack_alias(py_name, c_fn, doc) \
  cls.attr(py_name) = nb::cpp_function( \
    [](nb::handle tensors_h) -> tensor_wrapper { \
      auto tensors = parse_tensor_sequence(tensors_h, py_name); \
      auto ptrs = tensor_ptrs(tensors); \
      mag_tensor_t *out = nullptr; \
      mag_error_t err {}; \
      throw_if_error(invoke_no_gil([&] { return c_fn(&err, &out, ptrs.data(), ptrs.size()); }), err); \
      return tensor_wrapper{out}; \
    }, \
    "tensors"_a, \
    doc \
  )

#undef MAG_BIND_STACK_ALIAS

namespace mag::bindings {
  [[nodiscard]] static std::pair<tensor_wrapper, tensor_wrapper> normalize_where_operands(const tensor_wrapper &cond, nb::handle xh, nb::handle yh) {
    if (mag_tensor_type(*cond) != MAG_DTYPE_BOOLEAN)
      throw nb::type_error("where: condition must have dtype boolean");
    bool x_is_tensor = nb::isinstance<tensor_wrapper>(xh);
    bool y_is_tensor = nb::isinstance<tensor_wrapper>(yh);
    tensor_wrapper x;
    tensor_wrapper y;
    if (x_is_tensor && y_is_tensor) {
      x = nb::cast<tensor_wrapper>(xh);
      y = nb::cast<tensor_wrapper>(yh);
    } else if (x_is_tensor) {
      x = nb::cast<tensor_wrapper>(xh);
      y = normalize_rhs_to_tensor(x, yh);
    } else if (y_is_tensor) {
      y = nb::cast<tensor_wrapper>(yh);
      x = normalize_rhs_to_tensor(y, xh);
    } else {
      dtype_wrapper dx = deduce_dtype_from_py_scalar(xh);
      dtype_wrapper dy = deduce_dtype_from_py_scalar(yh);
      mag_dtype_t promoted {};
      if (!mag_promote_type(&promoted, dx.v, dy.v))
        throw nb::type_error("where: could not promote scalar dtypes for x and y");
      x = tensor_from_py_scalar(xh, promoted, mag_tensor_device_id(*cond));
      y = tensor_from_py_scalar(yh, promoted, mag_tensor_device_id(*cond));
    }
    if (!x || !y) throw nb::value_error("where: x and y must not be null");
    promote_ops({&x, &y});
    return {x, y};
  }

  [[nodiscard]] static std::vector<tensor_wrapper> parse_tensor_sequence(nb::handle tensors_h, const char *op) {
    if (nb::isinstance<tensor_wrapper>(tensors_h))
      throw nb::type_error((std::string{op} + ": expected sequence of Tensor, got single Tensor").c_str());
    if (!nb::isinstance<nb::sequence>(tensors_h))
      throw nb::type_error((std::string{op} + ": 'tensors' must be a sequence of Tensor").c_str());
    auto seq = nb::cast<nb::sequence>(tensors_h);
    size_t n = nb::len(seq);
    if (n == 0)
      throw nb::value_error((std::string{op} + ": at least one tensor is required").c_str());
    std::vector<tensor_wrapper> tensors {};
    tensors.reserve(n);
    for (auto &&handle : seq) {
      auto wrapper = nb::cast<tensor_wrapper>(handle);
      if (!wrapper)
        throw nb::value_error((std::string{op} + ": encountered a null Tensor").c_str());
      tensors.emplace_back(wrapper);
    }
    return tensors;
  }

  [[nodiscard]] static std::vector<mag_tensor_t *> tensor_ptrs(std::vector<tensor_wrapper> &tensors) {
    std::vector<mag_tensor_t *> ptrs {};
    ptrs.reserve(tensors.size());
    for (auto &t : tensors)
      ptrs.emplace_back(*t);
    return ptrs;
  }

  void init_tensor_class_operators(nb::class_<tensor_wrapper> &cls) {
    cls
    .def("fill_",
      [](tensor_wrapper &self, nb::handle value) -> tensor_wrapper& {
        mag_error_t err {};
        mag_scalar_t s = scalar_from_py_number(value);
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_FILL, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_fill_(&err, *self, s); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_fill_(&err, *self, s); }), err);
        }
        return self;
      },
      "value"_a,
      "Fill the tensor with a scalar value."
    )
    .def("zero_",
      [](tensor_wrapper &self) -> tensor_wrapper& {
        mag_error_t err {};
        throw_if_error(invoke_auto_gil(self, [&] { return mag_zeros_(&err, *self); }), err);
        return self;
      },
      "Fill the tensor with 0."
    )
    .def("one_",
      [](tensor_wrapper &self) -> tensor_wrapper& {
        mag_error_t err {};
        throw_if_error(invoke_auto_gil(self, [&] { return mag_ones_(&err, *self); }), err);
        return self;
      },
      "Fill the tensor with 1."
    )
    .def("masked_fill",
      [](tensor_wrapper &self, const tensor_wrapper &mask, nb::handle value) -> tensor_wrapper {
        if (mag_tensor_type(*mask) != MAG_DTYPE_BOOLEAN)
          throw nb::type_error("masked_fill_: mask must have dtype boolean");
        mag_error_t err {};
        mag_tensor_t *result = nullptr;
        mag_scalar_t s = scalar_from_py_number(value);
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_MASKED_FILL, [&] {
            throw_if_error(invoke_auto_gil(self, mask, [&] { return mag_masked_fill(&err, &result, *self, *mask, s); }), err);
          }, {*self, *mask});
        } else {
          throw_if_error(invoke_auto_gil(self, mask, [&] { return mag_masked_fill(&err, &result, *self, *mask, s); }), err);
        }
        return tensor_wrapper{result};
      },
      "mask"_a, "value"_a,
      "Fill elements where mask is True with value - out of place version of masked_fill_."
    )
    .def("masked_fill_",
      [](tensor_wrapper &self, const tensor_wrapper &mask, nb::handle value) -> tensor_wrapper& {
        if (mag_tensor_type(*mask) != MAG_DTYPE_BOOLEAN)
          throw nb::type_error("masked_fill_: mask must have dtype boolean");
        mag_error_t err {};
        mag_scalar_t s = scalar_from_py_number(value);
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_MASKED_FILL, [&] {
            throw_if_error(invoke_auto_gil(self, mask, [&] { return mag_masked_fill_(&err, *self, *mask, s); }), err);
          }, {*self, *mask});
        } else {
          throw_if_error(invoke_auto_gil(self, mask, [&] { return mag_masked_fill_(&err, *self, *mask, s); }), err);
        }
        return self;
      },
      "mask"_a, "value"_a,
      "Fill elements where mask is True with value."
    )
    .def("uniform_",
      [](tensor_wrapper &self, nb::handle low_h = nb::none(), nb::handle high_h = nb::none()) -> tensor_wrapper& {
        mag_scalar_t low = low_h.is_none() ? mag_scalar_from_float64(0.0) : scalar_from_py_number(low_h);
        mag_scalar_t high = high_h.is_none() ? mag_scalar_from_float64(1.0) : scalar_from_py_number(high_h);
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_RAND_UNIFORM, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_uniform_(&err, *self, low, high); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_uniform_(&err, *self, low, high); }), err);
        }
        return self;
      },
      "low"_a = nb::none(),
      "high"_a = nb::none(),
      "Fill with samples from uniform(low, high). Default [0, 1)."
    )
    .def("normal_",
      [](tensor_wrapper &self, nb::handle mean = nb::float_(0.0), nb::handle stdd = nb::float_(1.0)) -> tensor_wrapper& {
        mag_scalar_t m = scalar_from_py_number(mean);
        mag_scalar_t s = scalar_from_py_number(stdd);
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_RAND_NORMAL, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_normal_(&err, *self, m, s); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_normal_(&err, *self, m, s); }), err);
        }
        return self;
      },
      "mean"_a = 0.0,
      "std"_a = 1.0,
      "Fill with samples from normal(mean, std)."
    )
    .def("bernoulli_",
      [](tensor_wrapper &self, nb::handle p = nb::float_(0.5)) -> tensor_wrapper& {
        auto pv = nb::cast<mag_f64_t>(p);
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_RAND_BERNOULLI, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_bernoulli_(&err, *self, pv); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_bernoulli_(&err, *self, pv); }), err);
        }
        return self;
      },
      "p"_a = 0.5,
      "Fill with 0/1 from Bernoulli(p)."
    )
    .def("clone", [](const tensor_wrapper &self) -> tensor_wrapper {
      mag_tensor_t *out = nullptr;
      mag_error_t err {};
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_CLONE, [&] {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_clone(&err, &out, *self); }), err);
        }, {*self});
      } else {
        throw_if_error(invoke_auto_gil(self, [&] { return mag_clone(&err, &out, *self); }), err);
      }
      return tensor_wrapper{out};
    }, "Return a copy with the same data and dtype.")
    .def("copy_", [](tensor_wrapper &self, const tensor_wrapper &src) -> tensor_wrapper& {
      mag_error_t err {};
      throw_if_error(invoke_auto_gil(self, src, [&] { return mag_copy_(&err, *self, *src); }), err);
      return self;
    }, "src"_a, "Copy data from src into this tensor in-place.")
    .def("cast", [](const tensor_wrapper &self, dtype_wrapper dt) -> tensor_wrapper {
      mag_tensor_t *out = nullptr;
      mag_error_t err {};
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_CAST, [&] {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_cast(&err, &out, *self, dt.v); }), err);
        }, {*self});
      } else {
        throw_if_error(invoke_auto_gil(self, [&] { return mag_cast(&err, &out, *self, dt.v); }), err);
      }
      return tensor_wrapper{out};
    }, "dtype"_a, "Return a copy with the given dtype.")
    .def("transfer", [](const tensor_wrapper &self, const std::string &device_str) -> tensor_wrapper {
      std::optional<mag_device_id_t> device_id = resolve_device_id_str(std::string{device_str});
      if (!device_id) throw std::runtime_error {"Invalid device id"};
      return call_op_maybe_without_gil(self, mag_transfer, *self, *device_id);
    }, "device"_a, "Return a tensor on the given device (e.g. 'cpu', 'cuda', 'cuda:1'). A backend without an ordinal selects its best device. Same device returns self (shared).")
    .def("view", [](const tensor_wrapper &self, nb::args args) -> tensor_wrapper {
      fixed_dim_vec shape = parse_i64_dims(args, "view");
      validate_shape_infer_one(shape, "view");
      return call_op(mag_view, *self, shape.data(), static_cast<mag_i64_t>(shape.size()));
    }, "shape"_a, "View with new shape (same storage).")
    .def("reinterpret_view", [](const tensor_wrapper &self, dtype_wrapper dt, nb::args args) -> tensor_wrapper {
      fixed_dim_vec shape {};
      bool empty_seq = args.size() == 1 && nb::isinstance<nb::sequence>(args[0]) && !nb::isinstance<nb::str>(args[0]) && nb::len(nb::cast<nb::sequence>(args[0])) == 0;
      if (empty_seq) {
        shape.clear();
      } else if (!args.empty()) {
        shape = parse_i64_dims(args, "reinterpret_view");
        validate_shape_infer_one(shape, "reinterpret_view");
      } else {
        mag_i64_t rank = mag_tensor_rank(*self);
        const auto *dims = mag_tensor_shape_ptr(*self);
        shape.assign(dims, rank);
        if (rank) shape.back() = -1;
      }
      return call_op(mag_reinterpret_view, *self, dt.v, shape.data(), static_cast<mag_i64_t>(shape.size()));
    }, "dtype"_a, "shape"_a, "View with new dtype and shape (same storage).")
    .def("view_slice", [](const tensor_wrapper &self, mag_i64_t dim, mag_i64_t start, mag_i64_t len, mag_i64_t step) -> tensor_wrapper {
      return call_op(mag_view_slice, *self, dim, start, len, step);
    }, "dim"_a, "start"_a, "len"_a, "step"_a, "View a slice along one dimension.")
    .def("reshape",
      [](const tensor_wrapper &self, nb::args dims_args) -> tensor_wrapper {
        fixed_dim_vec dims = parse_i64_dims(dims_args, "reshape");
        mag_i32_t neg_ones = static_cast<mag_i32_t>(std::count(dims.begin(), dims.end(), -1));
        if (neg_ones > 1) throw nb::value_error("reshape: only one -1 is allowed");
        return call_op_maybe_without_gil(self, mag_reshape, *self, dims.data(), static_cast<mag_i64_t>(dims.size()));
      },
      "shape"_a,
      "Return a view with the given shape. Use -1 for one inferred dimension."
    )
    .def("transpose",
      [](const tensor_wrapper &self, mag_i64_t dim0 = 0, mag_i64_t dim1 = 1) -> tensor_wrapper {
        if (dim0 == dim1)
          throw nb::value_error("transpose: dim0 and dim1 must be different");
        return call_op(mag_transpose, *self, dim0, dim1);
      },
      "dim0"_a = 0, "dim1"_a = 1,
      "Swap two dimensions."
    )
    .def_prop_ro("T", [](const tensor_wrapper &self) -> tensor_wrapper {
      return call_op(mag_T, *self);
    }, "Transpose of the tensor (dims 0 and 1 swapped).")
    .def("permute",
      [](const tensor_wrapper &self, nb::args dims_args) -> tensor_wrapper {
        fixed_dim_vec dims = parse_i64_dims(dims_args, "permute");
        mag_i64_t r = mag_tensor_rank(*self);
        if (static_cast<mag_i64_t>(dims.size()) != r)
          throw nb::value_error("permute: number of dims must match tensor rank");

        return call_op(mag_permute, *self, dims.data(), static_cast<mag_i64_t>(dims.size()));
      },
      "dims"_a,
      "Reorder dimensions by the given permutation."
    )
    .def("flip",
      [](const tensor_wrapper &self, nb::args dims_args) -> tensor_wrapper {
        fixed_dim_vec dims = parse_i64_dims(dims_args, "flip");
        return call_op_maybe_without_gil(self, mag_flip, *self, dims.data(), static_cast<mag_i64_t>(dims.size()));
      },
      "dims"_a,
      "Reverse the order of elements along the given dimensions (a negative-strided view)."
    )
    .def("broadcast", [](const tensor_wrapper &self, nb::args shape_args) -> tensor_wrapper {
        fixed_dim_vec shape = parse_i64_dims(shape_args, "broadcast");
        if (shape.empty())
          throw nb::value_error("broadcast: shape must not be empty");
        mag_i64_t self_rank = mag_tensor_rank(*self);
        if (static_cast<mag_i64_t>(shape.size()) < self_rank)
          throw nb::value_error("broadcast: target shape must have rank >= tensor rank");
        return call_op(mag_broadcast, *self, static_cast<mag_i64_t>(shape.size()), shape.data());
      },
      "shape"_a,
      "Broadcast tensor to a target shape without copying when possible."
    )
    .def("contiguous",
      [](const tensor_wrapper &self) -> tensor_wrapper {
        return call_op_maybe_without_gil(self, mag_contiguous, *self);
      },
      "Return a contiguous copy if needed; otherwise self."
    )
    .def("squeeze",
      [](const tensor_wrapper &self, nb::handle dim_h = nb::none()) -> tensor_wrapper {
        if (dim_h.is_none()) return call_op(mag_squeeze_all, *self);
        return call_op(mag_squeeze_dim, *self, nb::cast<mag_i64_t>(dim_h));
      },
      "dim"_a = nb::none(),
      "Remove size-1 dimensions (all or only dim)."
    )
    .def("unsqueeze",
      [](const tensor_wrapper &self, mag_i64_t dim) -> tensor_wrapper {
        return call_op(mag_unsqueeze, *self, dim);
      },
      "dim"_a,
      "Insert a size-1 dimension at dim."
    )
    .def("flatten",
      [](const tensor_wrapper &self, mag_i64_t start_dim = 0, mag_i64_t end_dim = -1) -> tensor_wrapper {
        return call_op(mag_flatten, *self, start_dim, end_dim);
      },
      "start_dim"_a = 0, "end_dim"_a = -1,
      "Flatten dimensions from start_dim to end_dim (inclusive)."
    )
    .def("unflatten",
      [](const tensor_wrapper &self, mag_i64_t dim, nb::handle sizes_h) -> tensor_wrapper {
        std::vector<mag_i64_t> sizes = parse_i64_list_handle(sizes_h, "unflatten(sizes)");
        return call_op(mag_unflatten, *self, dim, sizes.data(), static_cast<mag_i64_t>(sizes.size()));
      },
      "dim"_a, "sizes"_a,
      "Expand dim into multiple dimensions with sizes."
    )
    .def("narrow",
      [](const tensor_wrapper &self, mag_i64_t dim, mag_i64_t start, mag_i64_t length) -> tensor_wrapper {
        return call_op(mag_narrow, *self, dim, start, length);
      },
      "dim"_a, "start"_a, "length"_a,
      "View a slice of length along dim starting at start."
    )
    .def("movedim",
      [](const tensor_wrapper &self, mag_i64_t src, mag_i64_t dst) -> tensor_wrapper {
        return call_op(mag_movedim, *self, src, dst);
      },
      "src"_a, "dst"_a,
      "Move dimension src to position dst."
    )
    .def("select",
      [](const tensor_wrapper &self, mag_i64_t dim, mag_i64_t index) -> tensor_wrapper {
        return call_op(mag_select, *self, dim, index);
      },
      "dim"_a, "index"_a,
      "Select a slice at index along dim (reduces rank by 1)."
    )
    .def("split",
      [](const tensor_wrapper &self, nb::handle split_h, mag_i64_t dim = 0) -> nb::tuple {
        mag_i64_t rank = mag_tensor_rank(*self);
        if (rank == 0) throw std::runtime_error("split is not defined for 0-dim tensors");
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw nb::index_error("split: dim out of range");
        mag_i64_t size = mag_tensor_shape_ptr(*self)[dim];
        if (!nb::isinstance<nb::int_>(split_h)) {
          std::vector<mag_i64_t> sections = parse_i64_list_handle(split_h, "split");
          mag_i64_t total = 0;
          for (mag_i64_t len : sections) {
            if (len < 0) throw nb::value_error("split: section sizes must be non-negative");
            total += len;
          }
          if (total != size) {
            std::ostringstream oss;
            oss << "split: section sizes sum to " << total << " but dim " << dim << " has size " << size;
            throw nb::value_error(oss.str().c_str());
          }
          nb::list parts {};
          mag_i64_t start = 0;
          for (mag_i64_t len : sections) {
            parts.append(call_op(mag_narrow, *self, dim, start, len));
            start += len;
          }
          return nb::tuple(parts);
        }
        mag_i64_t split_size = nb::cast<mag_i64_t>(split_h);
        if (split_size <= 0) throw nb::value_error("split: split_size must be > 0");
        if (size == 0) return nb::make_tuple(call_op(mag_narrow, *self, dim, 0, 0)); /* torch: one empty chunk */
        mag_i64_t n_chunks = (size + split_size - 1)/split_size;
        std::vector<mag_tensor_t*> outs(static_cast<size_t>(n_chunks), nullptr);
        mag_error_t err {};
        throw_if_error(mag_split(&err, outs.data(), n_chunks, *self, split_size, dim), err);
        PyObject *t = PyTuple_New(n_chunks);
        if (!t) throw nb::python_error();
        for (mag_i64_t i=0; i < n_chunks; ++i) {
          tensor_wrapper tw{outs[static_cast<size_t>(i)]};
          nb::object obj = nb::cast(tw);
          PyTuple_SET_ITEM(t, i, obj.release().ptr());
        }
        return nb::steal<nb::tuple>(t);
      },
      "split_size"_a, "dim"_a = 0,
      "Split into chunks of split_size along dim, or into sections when given a list of sizes. Returns tuple of tensors."
    )
    .def("unbind",
      [](const tensor_wrapper &self, mag_i64_t dim = 0) -> nb::tuple {
        mag_i64_t rank = mag_tensor_rank(*self);
        if (rank == 0) throw std::runtime_error("unbind is not defined for 0-dim tensors");
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw nb::index_error("unbind: dim out of range");
        mag_i64_t n = mag_tensor_shape_ptr(*self)[dim];
        if (n == 0) return nb::steal<nb::tuple>(PyTuple_New(0));
        std::vector<mag_tensor_t*> outs(static_cast<size_t>(n), nullptr);
        mag_error_t err {};
        throw_if_error(mag_unbind(&err, outs.data(), n, *self, dim), err);
        PyObject *t = PyTuple_New(n);
        if (!t) throw nb::python_error();
        for (mag_i64_t i=0; i < n; ++i) {
          tensor_wrapper tw{outs[static_cast<size_t>(i)]};
          nb::object obj = nb::cast(tw);
          PyTuple_SET_ITEM(t, i, obj.release().ptr());
        }
        return nb::steal<nb::tuple>(t);
      },
      "dim"_a = 0,
      "Remove dim and return a tuple of views, one per index along it."
    )
    .def("mean",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_MEAN, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_mean(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_mean(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Mean over dim(s). None = all dims."
    )
    .def("max",
      [](const tensor_wrapper &self, nb::handle arg = nb::none(), bool keepdim = false) -> nb::object {
        mag_tensor_t *out = nullptr;
        mag_error_t err{};
        if (!arg.is_none() && nb::isinstance<tensor_wrapper>(arg)) {
          auto rhs = nb::cast<tensor_wrapper>(arg);
          if constexpr (enable_op_recorder) {
            op_recorder::singleton().profile(MAG_OP_MAX, [&] {
              throw_if_error(invoke_auto_gil(self, rhs, [&] { return mag_max(&err, &out, *self, *rhs); }), err);
            }, {*self, *rhs});
          } else {
            throw_if_error(invoke_auto_gil(self, rhs, [&] { return mag_max(&err, &out, *self, *rhs); }), err);
          }
          return nb::cast(tensor_wrapper{out});
        }
        if (!arg.is_none()) {
          if (!nb::isinstance<nb::int_>(arg))
            throw nb::type_error("max: dim must be an mag_i32_t; use amax() to reduce over several dims");
          mag_i64_t dim = nb::cast<mag_i64_t>(arg);
          mag_tensor_t *values = nullptr;
          mag_tensor_t *indices = nullptr;
          throw_if_error(invoke_auto_gil(self, [&] { return mag_max_dim(&err, &values, &indices, *self, dim, keepdim); }), err);
          return nb::make_tuple(tensor_wrapper{values}, tensor_wrapper{indices});
        }
        auto ax = parse_reduction_axes(arg);
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_MAXIMA, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_maxima(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_maxima(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return nb::cast(tensor_wrapper{out});
      },
      "dim_or_other"_a = nb::none(),
      "keepdim"_a = false,
      "Elementwise maximum with another tensor, or reduction maximum over dim(s)."
    )
    .def("min",
      [](const tensor_wrapper &self, nb::handle arg = nb::none(), bool keepdim = false) -> nb::object {
        mag_tensor_t *out = nullptr;
        mag_error_t err{};
        if (!arg.is_none() && nb::isinstance<tensor_wrapper>(arg)) {
          auto rhs = nb::cast<tensor_wrapper>(arg);
          if constexpr (enable_op_recorder) {
            op_recorder::singleton().profile(MAG_OP_MIN, [&] {
              throw_if_error(invoke_auto_gil(self, rhs, [&] { return mag_min(&err, &out, *self, *rhs); }), err);
            }, {*self, *rhs});
          } else {
            throw_if_error(invoke_auto_gil(self, rhs, [&] { return mag_min(&err, &out, *self, *rhs); }), err);
          }
          return nb::cast(tensor_wrapper{out});
        }
        if (!arg.is_none()) {
          if (!nb::isinstance<nb::int_>(arg))
            throw nb::type_error("min: dim must be an mag_i32_t; use amin() to reduce over several dims");
          mag_i64_t dim = nb::cast<mag_i64_t>(arg);
          mag_tensor_t *values = nullptr;
          mag_tensor_t *indices = nullptr;
          throw_if_error(invoke_auto_gil(self, [&] { return mag_min_dim(&err, &values, &indices, *self, dim, keepdim); }), err);
          return nb::make_tuple(tensor_wrapper{values}, tensor_wrapper{indices});
        }
        auto ax = parse_reduction_axes(arg);
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_MINIMA, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_minima(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_minima(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return nb::cast(tensor_wrapper{out});
      },
      "dim_or_other"_a = nb::none(),
      "keepdim"_a = false,
      "Elementwise minimum with another tensor, or reduction minimum over dim(s)."
    )
    .def("amax",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        return call_op_maybe_without_gil(self, mag_maxima, *self, ax.ptr, ax.rank, keepdim);
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Maximum over dim(s) without indices; ties share the gradient evenly."
    )
    .def("amin",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        return call_op_maybe_without_gil(self, mag_minima, *self, ax.ptr, ax.rank, keepdim);
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Minimum over dim(s) without indices; ties share the gradient evenly."
    )
    .def("argmin",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_ARGMIN, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_argmin(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_argmin(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Indices of minimum over dim(s)."
    )
    .def("argmax",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_ARGMAX, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_argmax(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_argmax(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Indices of maximum over dim(s)."
    )
    .def("sum",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SUM, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_sum(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_sum(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Sum over dim(s). None = all dims."
    )
    .def("prod",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_PROD, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_prod(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_prod(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Product over dim(s). None = all dims."
    )
    .def("cusum",
      [](const tensor_wrapper &self, mag_i64_t dim) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_CUSUM, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_cusum(&err, &out, *self, dim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_cusum(&err, &out, *self, dim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a,
      "Cumulative sum along dim."
    )
    .def("cuprod",
      [](const tensor_wrapper &self, mag_i64_t dim) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_CUPROD, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_cuprod(&err, &out, *self, dim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_cuprod(&err, &out, *self, dim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a,
      "Cumulative product along dim."
    )
    .def("cumax",
      [](const tensor_wrapper &self, mag_i64_t dim) -> nb::tuple {
        mag_tensor_t *values = nullptr;
        mag_tensor_t *indices = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_CUMAX, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_cumax(&err, &values, &indices, *self, dim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_cumax(&err, &values, &indices, *self, dim); }), err);
        }
        tensor_wrapper v_tw{values};
        tensor_wrapper i_tw{indices};
        PyObject *t = PyTuple_New(2);
        if (!t) throw nb::python_error();
        nb::object v = nb::cast(v_tw);
        nb::object i = nb::cast(i_tw);
        PyTuple_SET_ITEM(t, 0, v.release().ptr());
        PyTuple_SET_ITEM(t, 1, i.release().ptr());
        return nb::steal<nb::tuple>(t);
      },
      "dim"_a,
      "Cumulative maximum along dim. Returns (values, indices)."
    )
    .def("cumin",
      [](const tensor_wrapper &self, mag_i64_t dim) -> nb::tuple {
        mag_tensor_t *values = nullptr;
        mag_tensor_t *indices = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_CUMIN, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_cumin(&err, &values, &indices, *self, dim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_cumin(&err, &values, &indices, *self, dim); }), err);
        }
        tensor_wrapper v_tw{values};
        tensor_wrapper i_tw{indices};
        PyObject *t = PyTuple_New(2);
        if (!t) throw nb::python_error();
        nb::object v = nb::cast(v_tw);
        nb::object i = nb::cast(i_tw);
        PyTuple_SET_ITEM(t, 0, v.release().ptr());
        PyTuple_SET_ITEM(t, 1, i.release().ptr());
        return nb::steal<nb::tuple>(t);
      },
      "dim"_a,
      "Cumulative minimum along dim. Returns (values, indices)."
    )
    .def("outer",
      [](const tensor_wrapper &self, const tensor_wrapper &rhs) -> tensor_wrapper {
        mag_tensor_t *result = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_CUMIN, [&] {
            throw_if_error(invoke_auto_gil(self, rhs, [&] { return mag_outer(&err, &result, *self, *rhs); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, rhs, [&] { return mag_outer(&err, &result, *self, *rhs); }), err);
        }
        return tensor_wrapper{result};
      },
      "rhs"_a
    )
    .def("all",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_ALL, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_all(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_all(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Logical AND over dim(s). Boolean tensor."
    )
    .def("any",
      [](const tensor_wrapper &self, nb::handle dim = nb::none(), bool keepdim = false) -> tensor_wrapper {
        auto ax = parse_reduction_axes(dim);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_ANY, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_any(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_any(&err, &out, *self, ax.ptr, ax.rank, keepdim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = nb::none(), "keepdim"_a = false,
      "Logical OR over dim(s). Boolean tensor."
    )
    .def("topk",
      [](const tensor_wrapper &self, mag_i64_t k, mag_i64_t dim = -1, bool largest = true, bool sorted = true) -> nb::tuple {
        mag_tensor_t *values = nullptr;
        mag_tensor_t *indices = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_TOPK, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_topk(&err, &values, &indices, *self, k, dim, largest, sorted); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_topk(&err, &values, &indices, *self, k, dim, largest, sorted); }), err);
        }
        tensor_wrapper v_tw{values};
        tensor_wrapper i_tw{indices};
        PyObject *t = PyTuple_New(2);
        if (!t) throw nb::python_error();
        nb::object v = nb::cast(v_tw);
        nb::object i = nb::cast(i_tw);
        PyTuple_SET_ITEM(t, 0, v.release().ptr());
        PyTuple_SET_ITEM(t, 1, i.release().ptr());
        return nb::steal<nb::tuple>(t);
      },
      "k"_a, "dim"_a = -1, "largest"_a = true, "sorted"_a = true,
      "Return (values, indices) of the k largest or smallest elements along dim."
    )
    .def("sort",
      [](const tensor_wrapper &self, mag_i64_t dim = -1, bool descending = false, bool stable = false) -> nb::tuple {
        mag_tensor_t *values = nullptr;
        mag_tensor_t *indices = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SORT, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_sort(&err, &values, &indices, *self, dim, descending, stable); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_sort(&err, &values, &indices, *self, dim, descending, stable); }), err);
        }
        tensor_wrapper v_tw{values};
        tensor_wrapper i_tw{indices};
        PyObject *t = PyTuple_New(2);
        if (!t) throw nb::python_error();
        nb::object v = nb::cast(v_tw);
        nb::object i = nb::cast(i_tw);
        PyTuple_SET_ITEM(t, 0, v.release().ptr());
        PyTuple_SET_ITEM(t, 1, i.release().ptr());
        return nb::steal<nb::tuple>(t);
      },
      "dim"_a = -1, "descending"_a = false, "stable"_a = false,
      "Return (values, indices) of the elements sorted along dim."
    )
    .def("argsort",
      [](const tensor_wrapper &self, mag_i64_t dim = -1, bool descending = false, bool stable = false) -> tensor_wrapper {
        mag_tensor_t *indices = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_ARGSORT, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_argsort(&err, &indices, *self, dim, descending, stable); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_argsort(&err, &indices, *self, dim, descending, stable); }), err);
        }
        return tensor_wrapper{indices};
      },
      "dim"_a = -1, "descending"_a = false, "stable"_a = false,
      "Return the indices that sort the elements along dim."
    )
    .def("bincount",
      [](const tensor_wrapper &self, nb::handle weights_h = nb::none(), mag_i64_t minlength = 0) -> tensor_wrapper {
        tensor_wrapper weights;
        if (!weights_h.is_none()) {
          if (!nb::isinstance<tensor_wrapper>(weights_h))
            throw nb::type_error("bincount: weights must be a Tensor or None");
          weights = nb::cast<tensor_wrapper>(weights_h);
        }
        mag_tensor_t *w = weights ? *weights : nullptr;
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          std::vector<mag_tensor_t *> ins {*self};
          if (w) ins.emplace_back(w);
          op_recorder::singleton().profile(MAG_OP_BINCOUNT, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_bincount(&err, &out, *self, w, minlength); }), err);
          }, ins);
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_bincount(&err, &out, *self, w, minlength); }), err);
        }
        return tensor_wrapper{out};
      },
      "weights"_a = nb::none(), "minlength"_a = 0,
      "Count occurrences of each non-negative integer in a 1D tensor, optionally weighted."
    )
    .def("nonzero",
      [](const tensor_wrapper &self) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_NONZERO, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_nonzero(&err, &out, *self); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_nonzero(&err, &out, *self); }), err);
        }
        return tensor_wrapper{out};
      },
      "Return an int64 tensor of shape (N, rank) holding the row-major multi-index of every non-zero element."
    )
    .def("conv1D",
      [](const tensor_wrapper &self, const tensor_wrapper &weight, nb::handle bias, nb::handle stride, nb::handle padding, nb::handle dilation, mag_i64_t groups) -> tensor_wrapper {
        return conv_impl<false>(self, weight, bias, 1, stride, padding, nb::none(), dilation, groups);
      },
      "weight"_a, "bias"_a = nb::none(), "stride"_a = 1, "padding"_a = 0, "dilation"_a = 1, "groups"_a = 1,
      "1D convolution over an input of shape [N, C, L] with weight [C_out, C_in/groups, K]."
    )
    .def("conv2D",
      [](const tensor_wrapper &self, const tensor_wrapper &weight, nb::handle bias, nb::handle stride, nb::handle padding, nb::handle dilation, mag_i64_t groups) -> tensor_wrapper {
        return conv_impl<false>(self, weight, bias, 2, stride, padding, nb::none(), dilation, groups);
      },
      "weight"_a, "bias"_a = nb::none(), "stride"_a = 1, "padding"_a = 0, "dilation"_a = 1, "groups"_a = 1,
      "2D convolution over an input of shape [N, C, H, W] with weight [C_out, C_in/groups, KH, KW]."
    )
    .def("conv3D",
      [](const tensor_wrapper &self, const tensor_wrapper &weight, nb::handle bias, nb::handle stride, nb::handle padding, nb::handle dilation, mag_i64_t groups) -> tensor_wrapper {
        return conv_impl<false>(self, weight, bias, 3, stride, padding, nb::none(), dilation, groups);
      },
      "weight"_a, "bias"_a = nb::none(), "stride"_a = 1, "padding"_a = 0, "dilation"_a = 1, "groups"_a = 1,
      "3D convolution over an input of shape [N, C, D, H, W] with weight [C_out, C_in/groups, KD, KH, KW]."
    )
    .def("convT1D",
      [](const tensor_wrapper &self, const tensor_wrapper &weight, nb::handle bias, nb::handle stride, nb::handle padding, nb::handle output_padding, mag_i64_t groups, nb::handle dilation) -> tensor_wrapper {
        return conv_impl<true>(self, weight, bias, 1, stride, padding, output_padding, dilation, groups);
      },
      "weight"_a, "bias"_a = nb::none(), "stride"_a = 1, "padding"_a = 0, "output_padding"_a = 0, "groups"_a = 1, "dilation"_a = 1,
      "Transposed 1D convolution over an input of shape [N, C, L] with weight [C_in, C_out/groups, K]."
    )
    .def("convT2D",
      [](const tensor_wrapper &self, const tensor_wrapper &weight, nb::handle bias, nb::handle stride, nb::handle padding, nb::handle output_padding, mag_i64_t groups, nb::handle dilation) -> tensor_wrapper {
        return conv_impl<true>(self, weight, bias, 2, stride, padding, output_padding, dilation, groups);
      },
      "weight"_a, "bias"_a = nb::none(), "stride"_a = 1, "padding"_a = 0, "output_padding"_a = 0, "groups"_a = 1, "dilation"_a = 1,
      "Transposed 2D convolution over an input of shape [N, C, H, W] with weight [C_in, C_out/groups, KH, KW]."
    )
    .def("convT3D",
      [](const tensor_wrapper &self, const tensor_wrapper &weight, nb::handle bias, nb::handle stride, nb::handle padding, nb::handle output_padding, mag_i64_t groups, nb::handle dilation) -> tensor_wrapper {
        return conv_impl<true>(self, weight, bias, 3, stride, padding, output_padding, dilation, groups);
      },
      "weight"_a, "bias"_a = nb::none(), "stride"_a = 1, "padding"_a = 0, "output_padding"_a = 0, "groups"_a = 1, "dilation"_a = 1,
      "Transposed 3D convolution over an input of shape [N, C, D, H, W] with weight [C_in, C_out/groups, KD, KH, KW]."
    )
    .def("interpolate",
      [](const tensor_wrapper &self, nb::handle size_h, nb::handle scale_h, const std::string &mode, bool align_corners, bool antialias) -> tensor_wrapper {
        mag_interp_mode_t interp_mode = parse_interp_mode(mode);
        mag_i64_t rank = mag_tensor_rank(*self);
        if (rank < 3 || rank > 5)
          throw nb::value_error("interpolate: input must have rank 3, 4 or 5 (batch, channels, spatial...)");
        mag_i64_t spatial = rank-2;
        const mag_i64_t *dims = mag_tensor_shape_ptr(*self);
        std::array<mag_i64_t, 3> out {};
        std::array<mag_f64_t, 3> scale {};
        bool has_scale = false;
        if (size_h.is_none() == scale_h.is_none())
          throw nb::value_error("interpolate: exactly one of size or scale_factor must be given");
        if (!size_h.is_none()) {
          out = parse_conv_param(size_h, spatial, "size");
        } else {
          has_scale = true;
          if (nb::isinstance<nb::float_>(scale_h) || nb::isinstance<nb::int_>(scale_h)) {
            mag_f64_t f = nb::cast<mag_f64_t>(scale_h);
            for (mag_i64_t i=0; i < spatial; ++i) scale[i] = f;
          } else {
            std::vector<mag_f64_t> v {};
            for (auto &&item : nb::cast<nb::sequence>(scale_h)) v.emplace_back(nb::cast<mag_f64_t>(item));
            if (static_cast<mag_i64_t>(v.size()) != spatial)
              throw nb::value_error(("interpolate: scale_factor must be a number or a sequence of " + std::to_string(spatial) + " numbers").c_str());
            std::copy(v.begin(), v.end(), scale.begin());
          }
          for (mag_i64_t i=0; i < spatial; ++i) {
            if (!(scale[i] > 0.0))
              throw nb::value_error("interpolate: scale_factor must be > 0");
            out[i] = static_cast<mag_i64_t>(std::floor(static_cast<mag_f64_t>(dims[2+i])*scale[i]));
          }
        }
        mag_tensor_t *result = nullptr;
        mag_error_t err {};
        auto invoke = [&]() -> mag_status_t {
          return mag_interpolate(&err, &result, *self, out.data(), spatial, has_scale ? scale.data() : nullptr, interp_mode, align_corners, antialias);
        };
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_INTERPOLATE, [&] {
            throw_if_error(invoke_no_gil(invoke), err);
          }, {*self});
        } else {
          throw_if_error(invoke_no_gil(invoke), err);
        }
        return tensor_wrapper{result};
      },
      "size"_a = nb::none(), "scale_factor"_a = nb::none(), "mode"_a = "nearest", "align_corners"_a = false, "antialias"_a = false,
      "Resample the spatial dims of an input of shape [N, C, *spatial] to size or by scale_factor. Modes: nearest, nearest-exact, linear, bilinear, bicubic, trilinear, area."
    )
    .def("tril",
      [](const tensor_wrapper &self, mag_i32_t diagonal = 0) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_TRIL, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_tril(&err, &out, *self, diagonal); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_tril(&err, &out, *self, diagonal); }), err);
        }
        return tensor_wrapper{out};
      },
      "diagonal"_a = 0,
      "Lower triangular part; elements above diagonal set to 0."
    )
    .def("triu",
      [](const tensor_wrapper &self, mag_i32_t diagonal = 0) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_TRIU, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_triu(&err, &out, *self, diagonal); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_triu(&err, &out, *self, diagonal); }), err);
        }
        return tensor_wrapper{out};
      },
      "diagonal"_a = 0,
      "Upper triangular part; elements below diagonal set to 0."
    )
    .def("tril_",
      [](tensor_wrapper &self, mag_i32_t diagonal = 0) -> tensor_wrapper& {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_TRIL, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_tril_(&err, &out, *self, diagonal); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_tril_(&err, &out, *self, diagonal); }), err);
        }
        if (self) mag_tensor_decref(*self);
        *self = out;
        return self;
      },
      "diagonal"_a = 0,
      "In-place lower triangular.",
      nb::rv_policy::reference
    )
    .def("triu_",
      [](tensor_wrapper &self, mag_i32_t diagonal = 0) -> tensor_wrapper& {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_TRIU, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_triu_(&err, &out, *self, diagonal); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_triu_(&err, &out, *self, diagonal); }), err);
        }
        if (self) mag_tensor_decref(*self);
        *self = out;
        return self;
      },
      "diagonal"_a = 0,
      "In-place upper triangular.",
      nb::rv_policy::reference
    )
    .def("multinomial",
      [](const tensor_wrapper &self, mag_i64_t num_samples = 1, bool replacement = false) -> tensor_wrapper {
        if (num_samples <= 0)
          throw nb::value_error("multinomial: num_samples must be > 0");
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_MULTINOMIAL, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_multinomial(&err, &out, *self, num_samples, replacement); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_multinomial(&err, &out, *self, num_samples, replacement); }), err);
        }
        return tensor_wrapper{out};
      },
      "num_samples"_a = 1, "replacement"_a = false,
      "Sample indices from probabilities (last dim). Returns shape (..., num_samples)."
    )
    .def("one_hot",
      [](const tensor_wrapper &self, mag_i64_t num_classes) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_ONE_HOT, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_one_hot(&err, &out, *self, num_classes); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_one_hot(&err, &out, *self, num_classes); }), err);
        }
        return tensor_wrapper{out};
      },
      "num_classes"_a = -1,
      "Return one-hot encoding of int64 class indices. If num_classes is -1, infer it from max(input)+1."
    )
    .def("gather",
      [](const tensor_wrapper &self, mag_i64_t dim, const tensor_wrapper &index) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_GATHER, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_gather(&err, &out, *self, dim, *index); }), err);
          }, {*self, *index});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_gather(&err, &out, *self, dim, *index); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a,
      "index"_a,
      "Gather values along dim using index. index must have the same rank as self (torch.gather semantics)."
    )
    .def("embedding",
      [](const tensor_wrapper &self, const tensor_wrapper &indices) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_EMBEDDING, [&] {
            throw_if_error(invoke_auto_gil(self, indices, [&] { return mag_embedding(&err, &out, *self, *indices); }), err);
          }, {*self, *indices});
        } else {
          throw_if_error(invoke_auto_gil(self, indices, [&] { return mag_embedding(&err, &out, *self, *indices); }), err);
        }
        return tensor_wrapper{out};
      },
      "indices"_a,
      "Embedding lookup: self is the weight matrix [vocab_size, ...], indices is an int64 tensor of any shape. Returns indices.shape + self.shape[1:]."
    )
    .def("index_add",
      [](const tensor_wrapper &self, mag_i64_t dim, const tensor_wrapper &index, const tensor_wrapper &source, mag_f64_t alpha = 1.0) -> tensor_wrapper {
        return call_op_maybe_without_gil(self, mag_index_add, *self, dim, *index, *source, alpha);
      },
      "dim"_a,
      "index"_a,
      "source"_a,
      "alpha"_a = 1.0,
      "Out-of-place index_add: returns a copy of self with source accumulated along dim at the given indices."
    )
    .def("index_add_",
      [](tensor_wrapper &self, mag_i64_t dim, const tensor_wrapper &index, const tensor_wrapper &source, mag_f64_t alpha = 1.0) -> tensor_wrapper& {
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_INDEX_ADD, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_index_add_(&err, *self, dim, *index, *source, alpha); }), err);
          }, {*self, *index, *source});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_index_add_(&err, *self, dim, *index, *source, alpha); }), err);
        }
        return self;
      },
      "dim"_a,
      "index"_a,
      "source"_a,
      "alpha"_a = 1.0,
      "Accumulate source into self along dim at the given indices."
    )
    .def("scatter",
      [](const tensor_wrapper &self, mag_i64_t dim, const tensor_wrapper &index, const tensor_wrapper &src) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SCATTER, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter(&err, &out, *self, dim, *index, *src); }), err);
          }, {*self, *index, *src});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter(&err, &out, *self, dim, *index, *src); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a,
      "index"_a,
      "src"_a,
      "Out-of-place scatter: write src into a copy of self along dim at the given indices (torch.Tensor.scatter)."
    )
    .def("scatter_",
      [](tensor_wrapper &self, mag_i64_t dim, const tensor_wrapper &index, const tensor_wrapper &src) -> tensor_wrapper& {
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SCATTER, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter_(&err, *self, dim, *index, *src); }), err);
          }, {*self, *index, *src});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter_(&err, *self, dim, *index, *src); }), err);
        }
        return self;
      },
      "dim"_a,
      "index"_a,
      "src"_a,
      "In-place scatter: write src into self along dim at the given indices (torch.Tensor.scatter_)."
    )
    .def("scatter_add",
      [](const tensor_wrapper &self, mag_i64_t dim, const tensor_wrapper &index, const tensor_wrapper &src) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SCATTER_ADD, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter_add(&err, &out, *self, dim, *index, *src); }), err);
          }, {*self, *index, *src});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter_add(&err, &out, *self, dim, *index, *src); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a,
      "index"_a,
      "src"_a,
      "Out-of-place scatter-add: accumulate src into a copy of self along dim at the given indices (torch.Tensor.scatter_add)."
    )
    .def("scatter_add_",
      [](tensor_wrapper &self, mag_i64_t dim, const tensor_wrapper &index, const tensor_wrapper &src) -> tensor_wrapper& {
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SCATTER_ADD, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter_add_(&err, *self, dim, *index, *src); }), err);
          }, {*self, *index, *src});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_scatter_add_(&err, *self, dim, *index, *src); }), err);
        }
        return self;
      },
      "dim"_a,
      "index"_a,
      "src"_a,
      "In-place scatter-add: accumulate src into self along dim at the given indices (torch.Tensor.scatter_add_)."
    )
    .def("clamp",
      [](const tensor_wrapper &self, nb::handle min_h, nb::handle max_h) -> tensor_wrapper {
        if (auto wide = clamp_widen(self, {min_h, max_h})) {
          tensor_wrapper r = nb::cast<tensor_wrapper>(nb::cast(*wide).attr("clamp")(min_h, max_h));
          return call_op(mag_cast, *r, mag_tensor_type(*self));
        }
        tensor_wrapper x = self;
        tensor_wrapper mn = clamp_bound_to_tensor(self, min_h);
        tensor_wrapper mx = clamp_bound_to_tensor(self, max_h);
        promote_ops({&x, &mn, &mx});
        mag_tensor_t *out = nullptr;
        mag_error_t err{};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_CLAMP, [&] {
            throw_if_error(invoke_auto_gil(x, mn, [&] { return mag_clamp(&err, &out, *x, *mn, *mx); }), err);
          }, {*x, *mn, *mx});
        } else {
          throw_if_error(invoke_auto_gil(x, mn, [&] { return mag_clamp(&err, &out, *x, *mn, *mx); }), err);
        }
        return tensor_wrapper{out};
      },
      "min"_a,
      "max"_a,
      "Clamp tensor values elementwise into the interval [min, max]."
    )
    .def("clamp_min",
      [](const tensor_wrapper &self, nb::handle min_h) -> tensor_wrapper {
        if (auto wide = clamp_widen(self, {min_h})) {
          tensor_wrapper r = nb::cast<tensor_wrapper>(nb::cast(*wide).attr("clamp_min")(min_h));
          return call_op(mag_cast, *r, mag_tensor_type(*self));
        }
        tensor_wrapper x = self;
        tensor_wrapper min = clamp_bound_to_tensor(self, min_h);
        promote_ops({&x, &min});
        mag_tensor_t *out = nullptr;
        mag_error_t err{};
        throw_if_error(invoke_auto_gil(x, min, [&] { return mag_clamp_min(&err, &out, *x, *min); }), err);
        return tensor_wrapper{out};
      },
      "min"_a,
      "Clamp tensor values elementwise to be at least min."
    )
    .def("clamp_max",
      [](const tensor_wrapper &self, nb::handle max_h) -> tensor_wrapper {
        if (auto wide = clamp_widen(self, {max_h})) {
          tensor_wrapper r = nb::cast<tensor_wrapper>(nb::cast(*wide).attr("clamp_max")(max_h));
          return call_op(mag_cast, *r, mag_tensor_type(*self));
        }
        tensor_wrapper x = self;
        tensor_wrapper max = clamp_bound_to_tensor(self, max_h);
        promote_ops({&x, &max});
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        throw_if_error(invoke_auto_gil(x, max, [&] { return mag_clamp_max(&err, &out, *x, *max); }), err);
        return tensor_wrapper{out};
      },
      "max"_a,
      "Clamp tensor values elementwise to be at most max."
    )
    .def("lerp",
      [](const tensor_wrapper &self, const tensor_wrapper &end, nb::handle weight_h) -> tensor_wrapper {
        tensor_wrapper weight = normalize_rhs_to_tensor(self, weight_h);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        throw_if_error(invoke_auto_gil(self, end, [&] { return mag_lerp(&err, &out, *self, *end, *weight); }), err);
        return tensor_wrapper{out};
      },
      "end"_a,
      "weight"_a,
      "Linearly interpolate between this tensor and end by weight."
    )
    .def("lerp_",
      [](tensor_wrapper &self, const tensor_wrapper &end, nb::handle weight_h) -> tensor_wrapper {
        tensor_wrapper weight = normalize_rhs_to_tensor(self, weight_h);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        throw_if_error(invoke_auto_gil(self, end, [&] { return mag_lerp_(&err, &out, *self, *end, *weight); }), err);
        return tensor_wrapper{out};
      },
      "end"_a,
      "weight"_a,
      "In-place linear interpolation between this tensor and end by weight."
    )
    .def("expand",
      [](const tensor_wrapper &self, nb::args dims_args) -> tensor_wrapper {
        fixed_dim_vec dims = parse_i64_dims(dims_args, "expand");
        if (dims.empty())
          throw nb::value_error("expand: shape must not be empty");
        return call_op(mag_expand, *self, static_cast<mag_i64_t>(dims.size()), dims.data());
      },
      "shape"_a,
      "Return a view of this tensor expanded to the given shape."
    )
    .def("pad",
      [](const tensor_wrapper &self, nb::handle pad_h, const std::string &mode = "constant", nb::handle value = nb::float_{0.0}) -> tensor_wrapper {
        std::vector<mag_i64_t> pad = parse_i64_list_handle(pad_h, "pad");
        mag_pad_mode_t pad_mode = parse_pad_mode(mode);
        mag_scalar_t sv = scalar_from_py_number(value);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_PAD, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_pad(&err, &out, *self, pad.data(), static_cast<mag_i64_t>(pad.size()), pad_mode, sv); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_pad(&err, &out, *self, pad.data(), static_cast<mag_i64_t>(pad.size()), pad_mode, sv); }), err);
        }
        return tensor_wrapper{out};
      },
      "pad"_a,
      "mode"_a = "constant",
      "value"_a = 0.0,
      "Pad tensor with the given padding."
    )
    .def("repeat",
      [](const tensor_wrapper &self, nb::args repeats_args) -> tensor_wrapper {
        fixed_dim_vec repeats = parse_i64_dims(repeats_args, "repeat");
        if (repeats.empty())
          throw nb::value_error("repeat: expected at least one repeat count");
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_REPEAT, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_repeat(&err, &out, *self, repeats.data(), static_cast<mag_i64_t>(repeats.size())); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_repeat(&err, &out, *self, repeats.data(), static_cast<mag_i64_t>(repeats.size())); }), err);
        }
        return tensor_wrapper{out};
      },
      "*repeats"_a,
      "Repeat this tensor along each dimension."
    )
    .def("repeat_interleave",
      [](const tensor_wrapper &self, nb::handle repeats_h, nb::object dim_o = nb::none()) -> tensor_wrapper {
        bool flatten = dim_o.is_none();
        mag_i64_t dim = 0;
        if (!flatten)
          dim = nb::cast<mag_i64_t>(dim_o);
        std::vector<mag_i64_t> counts {};
        if (nb::isinstance<tensor_wrapper>(repeats_h)) {
          auto repeats_tensor = nb::cast<tensor_wrapper>(repeats_h);
          mag_tensor_t *tensor = *repeats_tensor;
          if (!tensor || tensor->meta.dtype != MAG_DTYPE_INT64 || tensor->meta.coords.rank != 1)
            throw nb::type_error("repeat_interleave: tensor repeats must be 1-D int64");
          mag_tensor_t *contig = nullptr, *host = nullptr;
          mag_error_t err {};
          throw_if_error(invoke_no_gil([&] { return mag_contiguous(&err, &contig, tensor); }), err);
          throw_if_error(invoke_no_gil([&] { return mag_transfer(&err, &host, contig, mag_device(CPU, 0)); }), err);
          throw_if_error(invoke_no_gil([&] { return mag_tensor_sync(&err, host); }), err);
          const auto *data_ptr = reinterpret_cast<const mag_i64_t *>(mag_tensor_data_ptr(host));
          counts.assign(data_ptr, data_ptr + host->meta.numel);
          mag_tensor_decref(host);
          mag_tensor_decref(contig);
        } else if (nb::isinstance<nb::int_>(repeats_h) || PyLong_Check(repeats_h.ptr())) {
          counts = { nb::cast<mag_i64_t>(repeats_h) };
        } else {
          counts = parse_i64_list_handle(repeats_h, "repeat_interleave");
        }
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_REPEAT_INTERLEAVE, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_repeat_interleave(&err, &out, *self, flatten, dim, counts.data(), static_cast<mag_i64_t>(counts.size())); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_repeat_interleave(&err, &out, *self, flatten, dim, counts.data(), static_cast<mag_i64_t>(counts.size())); }), err);
        }
        return tensor_wrapper{out};
      },
      "repeats"_a,
      "dim"_a = nb::none(),
      "Repeat elements of this tensor interleaved along a dimension."
    );

    cls.attr("cat") = nb::cpp_function(
     [](nb::handle tensors_h, mag_i64_t dim = 0) -> tensor_wrapper {
       auto tensors = parse_tensor_sequence(tensors_h, "cat");
       auto ptrs = tensor_ptrs(tensors);
       mag_tensor_t *out = nullptr;
       mag_error_t err {};
       if constexpr (enable_op_recorder) {
         op_recorder::singleton().profile(MAG_OP_CAT, [&] {
           throw_if_error(invoke_no_gil([&] { return mag_cat(&err, &out, ptrs.data(), ptrs.size(), dim); }), err);
         }, ptrs);
       } else {
         throw_if_error(invoke_no_gil([&] { return mag_cat(&err, &out, ptrs.data(), ptrs.size(), dim); }), err);
       }
       return tensor_wrapper{out};
     },
     "tensors"_a,
     "dim"_a = 0,
     "Concatenate tensors along the given dimension."
    );

    cls.attr("stack") = nb::cpp_function(
      [](nb::handle tensors_h, mag_i64_t dim = 0) -> tensor_wrapper {
        auto tensors = parse_tensor_sequence(tensors_h, "stack");
        auto ptrs = tensor_ptrs(tensors);
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        throw_if_error(invoke_no_gil([&] { return mag_stack(&err, &out, ptrs.data(), ptrs.size(), dim); }), err);
        return tensor_wrapper{out};
      },
      "tensors"_a,
      "dim"_a = 0,
      "Stack tensors along a new dimension."
    );

    bind_stack_alias("hstack", mag_hstack, "Stack tensors horizontally.");
    bind_stack_alias("vstack", mag_vstack, "Stack tensors vertically.");
    bind_stack_alias("dstack", mag_dstack, "Stack tensors depthwise.");

    cls.attr("where") = nb::cpp_function([](const tensor_wrapper &cond, nb::handle xh, nb::handle yh) -> tensor_wrapper {
        auto operands = normalize_where_operands(cond, xh, yh);
        const tensor_wrapper &x = operands.first;
        const tensor_wrapper &y = operands.second;
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_WHERE, [&] {
            throw_if_error(invoke_auto_gil(cond, x, [&] { return mag_where(&err, &out, *cond, *x, *y); }), err);
          }, {*cond, *x, *y});
        } else {
          throw_if_error(invoke_auto_gil(cond, x, [&] { return mag_where(&err, &out, *cond, *x, *y); }), err);
        }
        return tensor_wrapper{out};
      },
      "condition"_a, "x"_a, "y"_a,
      "Return elements from x where condition is True, otherwise from y."
    );

    cls.def_static("einsum", [](const std::string &equation, nb::args operands) -> tensor_wrapper {
        size_t n = operands.size();
        if (n == 0)
          throw nb::value_error("einsum: at least one tensor is required");
        std::vector<tensor_wrapper> tensors {};
        tensors.reserve(n);
        std::vector<mag_tensor_t *> ptrs {};
        ptrs.reserve(n);
        for (auto &&handle : operands) {
          auto wrapper = nb::cast<tensor_wrapper>(handle);
          if (!wrapper)
            throw nb::value_error("einsum: encountered a null Tensor");
          ptrs.emplace_back(*tensors.emplace_back(wrapper));
        }
        mag_error_t err {};
        mag_tensor_t *out = nullptr;
        throw_if_error(invoke_no_gil([&] { return mag_einsum(&err, &out, equation.c_str(), ptrs.data(), ptrs.size()); }), err);
        return tensor_wrapper{out};
      },
      "equation"_a,
      "*operands"_a,
      "Einstein summation over the given operands."
    );

    // Unary operators
    bind_unary_pair(cls, abs, MAG_OP_ABS, "Element-wise absolute value.");
    bind_unary_pair(cls, sgn, MAG_OP_SGN, "Element-wise sign (-1, 0, or 1).");
    bind_unary_pair(cls, neg, MAG_OP_NEG, "Element-wise negation.");
    bind_unary_pair(cls, log, MAG_OP_LOG, "Natural logarithm.");
    bind_unary_pair(cls, log10, MAG_OP_LOG10, "Base-10 logarithm.");
    bind_unary_pair(cls, log1p, MAG_OP_LOG1P, "log(1 + x).");
    bind_unary_pair(cls, log2, MAG_OP_LOG2, "Base-2 logarithm.");
    bind_unary_pair(cls, sqr, MAG_OP_SQR, "Element-wise square.");
    bind_unary_pair(cls, rcp, MAG_OP_RCP, "Reciprocal 1/x.");
    bind_unary_pair(cls, sqrt, MAG_OP_SQRT, "Element-wise square root.");
    bind_unary_pair(cls, rsqrt, MAG_OP_RSQRT, "Reciprocal square root 1/sqrt(x).");
    bind_unary_pair(cls, sin, MAG_OP_SIN, "Element-wise sine.");
    bind_unary_pair(cls, cos, MAG_OP_COS, "Element-wise cosine.");
    bind_unary_pair(cls, tan, MAG_OP_TAN, "Element-wise tangent.");
    bind_unary_pair(cls, sinh, MAG_OP_SINH, "Element-wise hyperbolic sine.");
    bind_unary_pair(cls, cosh, MAG_OP_COSH, "Element-wise hyperbolic cosine.");
    bind_unary_pair(cls, tanh, MAG_OP_TANH, "Element-wise hyperbolic tangent.");
    bind_unary_pair(cls, asin, MAG_OP_ASIN, "Element-wise arc sine.");
    bind_unary_pair(cls, acos, MAG_OP_ACOS, "Element-wise arc cosine.");
    bind_unary_pair(cls, atan, MAG_OP_ATAN, "Element-wise arc tangent.");
    bind_unary_pair(cls, asinh, MAG_OP_ASINH, "Element-wise inverse hyperbolic sine.");
    bind_unary_pair(cls, acosh, MAG_OP_ACOSH, "Element-wise inverse hyperbolic cosine.");
    bind_unary_pair(cls, atanh, MAG_OP_ATANH, "Element-wise inverse hyperbolic tangent.");
    bind_unary_pair(cls, step, MAG_OP_STEP, "Heaviside step (0 if x < 0 else 1).");
    bind_unary_pair(cls, erf, MAG_OP_ERF, "Error function.");
    bind_unary_pair(cls, erfc, MAG_OP_ERFC, "Complementary error function.");
    bind_unary_pair(cls, exp, MAG_OP_EXP, "Element-wise exp(x).");
    bind_unary_pair(cls, exp2, MAG_OP_EXP2, "Element-wise base-2 exponential.");
    bind_unary_pair(cls, expm1, MAG_OP_EXPM1, "exp(x) - 1.");
    bind_unary_pair(cls, floor, MAG_OP_FLOOR, "Round down to integer.");
    bind_unary_pair(cls, ceil, MAG_OP_CEIL, "Round up to integer.");
    bind_unary_pair(cls, round, MAG_OP_ROUND, "Round to nearest integer.");
    bind_unary_pair(cls, trunc, MAG_OP_TRUNC, "Truncate toward zero.");

    // Softmax has params and required a specialized binding
    cls.def("softmax",
      [](const tensor_wrapper &self, mag_i64_t dim) -> tensor_wrapper {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SOFTMAX, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_softmax_dim(&err, &out, *self, dim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_softmax_dim(&err, &out, *self, dim); }), err);
        }
        return tensor_wrapper{out};
      },
      "dim"_a = -1,
      "Softmax over dim (normalizes to sum to 1)."
    );
    cls.def("softmax_",
      [](tensor_wrapper &self, mag_i64_t dim) -> tensor_wrapper& {
        mag_tensor_t *out = nullptr;
        mag_error_t err {};
        if constexpr (enable_op_recorder) {
          op_recorder::singleton().profile(MAG_OP_SOFTMAX, [&] {
            throw_if_error(invoke_auto_gil(self, [&] { return mag_softmax_dim_(&err, &out, *self, dim); }), err);
          }, {*self});
        } else {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_softmax_dim_(&err, &out, *self, dim); }), err);
        }
        if (self) mag_tensor_decref(*self);
        *self = out;
        return self;
      },
      "dim"_a = -1,
      "In-place softmax.",
      nb::rv_policy::reference
    );

    bind_unary_pair(cls, sigmoid, MAG_OP_SIGMOID, "Sigmoid 1/(1+exp(-x)).");
    bind_unary_pair(cls, hard_sigmoid, MAG_OP_HARD_SIGMOID, "Hard sigmoid approximation.");
    bind_unary_pair(cls, silu, MAG_OP_SILU, "SiLU (Swish) x*sigmoid(x).");
    bind_unary_pair(cls, softplus, MAG_OP_SOFTPLUS, "Softplus log(1 + exp(x)).");
    bind_unary_pair(cls, relu, MAG_OP_RELU, "ReLU max(0, x).");
    bind_unary_pair(cls, gelu, MAG_OP_GELU, "GELU activation.");
    bind_unary_pair(cls, gelu_approx, MAG_OP_GELU_APPROX, "GELU approximate form.");
    cls
    .def("__neg__", [](const tensor_wrapper &self) -> tensor_wrapper {
      return call_op_maybe_without_gil(self, mag_neg, *self);
    }, "Element-wise negation (unary -).")
    .def("__pos__", [](const tensor_wrapper &self) -> tensor_wrapper {
      return self;
    }, "Unary + (returns self).")
    .def("__abs__", [](const tensor_wrapper &self) -> tensor_wrapper {
      return call_op_maybe_without_gil(self, mag_abs, *self);
    }, "Element-wise absolute value.");

    // Binary operators
    bind_binary_full_named(cls, add, add, add, MAG_OP_ADD, "Element-wise addition.");
    bind_binary_full_named(cls, sub, sub, sub, MAG_OP_SUB, "Element-wise subtraction.");
    bind_binary_full_named(cls, mul, mul, mul, MAG_OP_MUL, "Element-wise multiplication.");
    bind_binary_full_named(cls, mod, mod, mod, MAG_OP_MOD, "Element-wise modulo.");

    cls.def("__pow__", [](const tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper {
      return tensor_wrapper{pow_impl<false>(a, rhs)};
    }, "rhs"_a, "Element-wise exponentiation.");
    cls.def("__rpow__", [](const tensor_wrapper &a, nb::handle lhs) -> tensor_wrapper {
      tensor_wrapper l = normalize_rhs_to_tensor(a, lhs);
      mag_tensor_t *out = nullptr;
      mag_error_t err {};
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_POW, [&] {
          throw_if_error(invoke_auto_gil(l, a, [&] { return mag_pow(&err, &out, *l, *a); }), err);
        }, {*l, *a});
      } else {
        throw_if_error(invoke_auto_gil(l, a, [&] { return mag_pow(&err, &out, *l, *a); }), err);
      }
      return tensor_wrapper{out};
    }, "lhs"_a, "Right-hand side of pow (reflected).");
    cls.def("__ipow__", [](tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper& {
      mag_tensor_t *out = pow_impl<true>(a, rhs);
      if (a) mag_tensor_decref(*a);
      *a = out;
      return a;
    }, "rhs"_a, "In-place pow.", nb::rv_policy::reference);
    cls.def("pow", [](const tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper {
      return tensor_wrapper{pow_impl<false>(a, rhs)};
    }, "rhs"_a, "Element-wise exponentiation.");
    cls.def("pow_", [](tensor_wrapper &a, nb::handle rhs) -> tensor_wrapper& {
      mag_tensor_t *out = pow_impl<true>(a, rhs);
      if (a) mag_tensor_decref(*a);
      *a = out;
      return a;
    }, "rhs"_a, "In-place version.", nb::rv_policy::reference);
    bind_binary_full_named(cls, truediv, div, truediv, MAG_OP_DIV, "Element-wise true division.");
    bind_binary_full_named(cls, floordiv, floordiv, floordiv, MAG_OP_FLOORDIV, "Element-wise floor division.");
    bind_unary_pair_named(cls, logical_not, not, MAG_OP_NOT, "Element-wise bitwise NOT (logical NOT for boolean tensors).");
    cls.def("__invert__", [](const tensor_wrapper &self) -> tensor_wrapper {
      mag_tensor_t *out = nullptr;
      mag_error_t err {};
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_NOT, [&] {
          throw_if_error(invoke_auto_gil(self, [&] { return mag_not(&err, &out, *self); }), err);
        }, {*self});
      } else {
        throw_if_error(invoke_auto_gil(self, [&] { return mag_not(&err, &out, *self); }), err);
      }
      return tensor_wrapper {out};
    }, "Element-wise bitwise NOT (logical NOT for boolean tensors).");
    bind_binary_full_named(cls, and, and, logical_and, MAG_OP_AND, "Element-wise logical AND.");
    bind_binary_full_named(cls, or, or, logical_or, MAG_OP_OR, "Element-wise logical OR.");
    bind_binary_full_named(cls, xor, xor, logical_xor, MAG_OP_XOR, "Element-wise logical XOR.");
    bind_binary_full_named(cls, lshift, shl, lshift, MAG_OP_SHL, "Element-wise left shift.");
    bind_binary_full_named(cls, rshift, shr, rshift, MAG_OP_SHR, "Element-wise right shift.");
    bind_compare(cls, lt, lt, lt, MAG_OP_LT, "Element-wise less than. Returns boolean tensor.");
    bind_compare(cls, le, le, le, MAG_OP_LE, "Element-wise less or equal.");
    bind_compare(cls, gt, gt, gt, MAG_OP_GT, "Element-wise greater than.");
    bind_compare(cls, ge, ge, ge, MAG_OP_GE, "Element-wise greater or equal.");
    bind_compare(cls, eq, eq, eq, MAG_OP_EQ, "Element-wise equality.");
    bind_compare(cls, ne, ne, ne, MAG_OP_NE, "Element-wise not equal.");

    auto matmul_impl = [](const tensor_wrapper &self, nb::handle rhs) -> tensor_wrapper {
      tensor_wrapper b = normalize_rhs_to_tensor(self, rhs);
      mag_tensor_t *out = nullptr;
      mag_error_t err{};
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_MATMUL, [&] () -> void {
          throw_if_error(invoke_auto_gil(self, b, [&] { return mag_matmul(&err, &out, *self, *b); }), err);
        }, {*self, *b});
      } else {
        throw_if_error(invoke_auto_gil(self, b, [&] { return mag_matmul(&err, &out, *self, *b); }), err);
      }
      return tensor_wrapper{out};
    };

    cls.def("__matmul__", matmul_impl,
      "rhs"_a,
      "Matrix multiplication. Supports @ operator."
    );
    cls.def("matmul", matmul_impl,
      "rhs"_a,
      "Matrix multiplication."
    );

    cls.def("rms_norm", [](const tensor_wrapper &self, const std::optional<tensor_wrapper> &weight, mag_f64_t eps, mag_f64_t weight_offset, const std::optional<tensor_wrapper> &gate) -> tensor_wrapper {
      mag_tensor_t *out = nullptr;
      mag_error_t err {};
      mag_tensor_t *w = weight ? **weight : nullptr;
      mag_tensor_t *g = gate ? **gate : nullptr;
      auto invoke = [&] { return g ? mag_rms_norm_gated(&err, &out, *self, w, g, eps, weight_offset) : mag_rms_norm(&err, &out, *self, w, eps, weight_offset); };
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_RMS_NORM, [&] { throw_if_error(invoke_auto_gil(self, invoke), err); }, {*self});
      } else {
        throw_if_error(invoke_auto_gil(self, invoke), err);
      }
      return tensor_wrapper{out};
    }, "weight"_a = nb::none(), "eps"_a = 1e-6, "weight_offset"_a = 0.0, "gate"_a = nb::none(),
    "Fused RMS norm over the last dim: x / sqrt(mean(x**2) + eps) * (weight_offset + weight), times silu(gate) if a gate of the shape of x is given. Float32 accumulation, returns the dtype of x.");

    cls.def("swiglu", [](const tensor_wrapper &self, nb::handle other) -> tensor_wrapper {
      tensor_wrapper b = normalize_rhs_to_tensor(self, other);
      mag_tensor_t *out = nullptr;
      mag_error_t err {};
      auto invoke = [&] { return mag_swiglu(&err, &out, *self, *b); };
      if constexpr (enable_op_recorder) {
        op_recorder::singleton().profile(MAG_OP_SWIGLU, [&] { throw_if_error(invoke_auto_gil(self, b, invoke), err); }, {*self, *b});
      } else {
        throw_if_error(invoke_auto_gil(self, b, invoke), err);
      }
      return tensor_wrapper{out};
    }, "other"_a,
    "Fused SwiGLU silu(self) * other, element-wise with broadcasting.");

    cls.def("l2_norm", [](const tensor_wrapper &self, mag_i64_t dim, mag_f64_t eps) -> tensor_wrapper {
      return call_op_maybe_without_gil(self, mag_l2_norm, *self, dim, eps);
    }, "dim"_a = -1, "eps"_a = 1e-6,
    "L2 norm along dim: x * rsqrt(sum(x**2) + eps).");

    // Special / DSP stuff

    cls.def("i0", [](const tensor_wrapper &self) -> tensor_wrapper {
      return call_op_maybe_without_gil(self, mag_i0, *self);
    }, "Zeroth-order modified Bessel function of the first kind, element-wise.");

    auto cmpl_pair = [](mag_tensor_t *re, mag_tensor_t *im) -> nb::tuple { // Pack real and imaginary parts
      tensor_wrapper r {re};
      tensor_wrapper i {im};
      return nb::make_tuple(std::move(r), std::move(i));
    };

    cls.def("fft", [cmpl_pair](const tensor_wrapper &self, const std::optional<tensor_wrapper> &imag, mag_i64_t dim) -> nb::tuple {
      mag_tensor_t *re = nullptr, *im = nullptr;
      mag_error_t err {};
      throw_if_error(invoke_auto_gil(self, [&] { return mag_fft(&err, &re, &im, *self, imag ? **imag : nullptr, dim); }), err);
      return cmpl_pair(re, im);
    }, "imag"_a = nb::none(), "dim"_a = -1,
    "Complex DFT along dim; self is the real part, imag the optional imaginary part (None treats the input as real). Returns (re, im).");
    cls.def("ifft", [cmpl_pair](const tensor_wrapper &self, const std::optional<tensor_wrapper> &imag, mag_i64_t dim) -> nb::tuple {
      mag_tensor_t *re = nullptr, *im = nullptr;
      mag_error_t err {};
      throw_if_error(invoke_auto_gil(self, [&] { return mag_ifft(&err, &re, &im, *self, imag ? **imag : nullptr, dim); }), err);
      return cmpl_pair(re, im);
    }, "imag"_a = nb::none(), "dim"_a = -1,
    "Inverse complex DFT along dim; self is the real part, imag the imaginary part. Returns (re, im).");
    cls.def("rfft", [cmpl_pair](const tensor_wrapper &self, mag_i64_t dim) -> nb::tuple {
      mag_tensor_t *re = nullptr, *im = nullptr;
      mag_error_t err {};
      throw_if_error(invoke_auto_gil(self, [&] { return mag_rfft(&err, &re, &im, *self, dim); }), err);
      return cmpl_pair(re, im);
    }, "dim"_a = -1,
    "Real-input DFT along dim, keeping the n//2+1 non-negative frequency bins. Returns (re, im).");
    cls.def("irfft", [](const tensor_wrapper &self, const tensor_wrapper &imag, mag_i64_t n, mag_i64_t dim) -> tensor_wrapper {
      return call_op_maybe_without_gil(self, mag_irfft, *self, *imag, n, dim);
    }, "imag"_a, "n"_a, "dim"_a = -1,
    "Inverse of rfft: real signal of length n along dim from n//2+1 frequency bins; self is the real part.");
    cls.def("resample", [](const tensor_wrapper &self, mag_i64_t orig_freq, mag_i64_t new_freq, mag_i64_t lowpass_filter_width, mag_f64_t rolloff, std::optional<mag_f64_t> beta) -> nb::object {
      if (orig_freq <= 0 || new_freq <= 0) {
        std::ostringstream oss;
        oss << "Sample rates must be positive, got " << orig_freq << " -> " << new_freq;
        throw nb::value_error(oss.str().c_str());
      }
      if (orig_freq == new_freq) return nb::find(self);
      mag_resample_window_t window = beta ? MAG_RESAMPLE_WINDOW_KAISER : MAG_RESAMPLE_WINDOW_HANN;
      return nb::cast(call_op_maybe_without_gil(self, mag_resample, *self, orig_freq, new_freq, lowpass_filter_width, rolloff, window, beta.value_or(0.0)));
    },
      "orig_freq"_a,
      "new_freq"_a,
      "lowpass_filter_width"_a = 64,
      "rolloff"_a = 0.9475937167399596,
      "beta"_a.none() = 14.769656459379492,
    "Resample along the last dim with a windowed-sinc polyphase filter. beta=None uses a Hann window, otherwise a Kaiser window with that beta.");
  }
}
