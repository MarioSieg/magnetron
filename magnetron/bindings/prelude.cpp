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

#include <string_view>
#include <sstream>
#include <charconv>
#include <algorithm>

namespace mag::bindings {
  // Helper to convert a C array of mag_i64_t to a Python tuple of ints.
  // Nanobind doesn't have a built-in way to do this and would require allocating a list and then conerting it to a tuple, which sucks.
  nb::tuple tuple_from_i64_span(const mag_i64_t *p, Py_ssize_t n) {
    PyObject *t = PyTuple_New(n);
    if (!t) throw nb::python_error {};
    for (Py_ssize_t i=0; i < n; ++i) {
      PyObject *v = PyLong_FromLongLong(static_cast<long long int>(p[i]));
      if (!v) {
        Py_DECREF(t);
        throw nb::python_error {};
      }
      PyTuple_SET_ITEM(t, i, v);
    }
    return nb::steal<nb::tuple>(t);
  }

  tensor_wrapper tensor_from_py_scalar(nb::handle obj, mag_dtype_t dt, mag_device_id_t device) {
    mag_context_t *ctx = get_ctx();
    if (nb::isinstance<nb::bool_>(obj)) {
      auto val = nb::cast<bool>(obj);
      mag_scalar_t scalar = mag_scalar_from_uint64(!!val);
      return call_op(mag_scalar, ctx, dt, scalar, device);
    }
    if (nb::isinstance<nb::int_>(obj))
      return call_op(mag_scalar, ctx, dt, scalar_from_py_number(obj), device);
    if (nb::isinstance<nb::float_>(obj)) {
      auto val = nb::cast<mag_f64_t>(obj);
      mag_scalar_t scalar = mag_scalar_from_float64(val);
      return call_op(mag_scalar, ctx, dt, scalar, device);
    }
    throw nb::type_error("rhs must be Tensor, mag_i32_t, mag_f32_t, or bool");
  }

  tensor_wrapper normalize_rhs_to_tensor(const tensor_wrapper &lhs, nb::handle rhs) {
    if (nb::isinstance<tensor_wrapper>(rhs)) return nb::cast<tensor_wrapper>(rhs);
    mag_dtype_t dt = mag_tensor_type(*lhs);
    if (nb::isinstance<nb::float_>(rhs) && !mag_tensor_is_floating_point_typed(*lhs)) dt = mag_ctx_default_dtype(get_ctx());
    else if (nb::isinstance<nb::int_>(rhs) && !nb::isinstance<nb::bool_>(rhs) && dt == MAG_DTYPE_BOOLEAN) dt = MAG_DTYPE_INT64;
    mag_scalar_t scalar {};
    if (nb::isinstance<nb::bool_>(rhs)) scalar = mag_scalar_from_uint64(nb::cast<bool>(rhs) ? 1 : 0);
    else if (nb::isinstance<nb::int_>(rhs)) scalar = scalar_from_py_number(rhs);
    else if (nb::isinstance<nb::float_>(rhs)) scalar = mag_scalar_from_float64(nb::cast<mag_f64_t>(rhs));
    else throw nb::type_error("rhs must be Tensor, mag_i32_t, mag_f32_t, or bool");
    return call_op(mag_scalar_const, get_ctx(), dt, scalar, mag_tensor_device_id(*lhs));
  }

  void promote_ops(std::initializer_list<tensor_wrapper *> ops) {
    mag_dtype_t common = mag_tensor_type(**ops.begin()[0]);
    for (auto *t : ops)
      if (!mag_promote_type(&common, common, mag_tensor_type(**t)))
        throw nb::type_error("could not promote operand dtypes to a common dtype");
    for (tensor_wrapper *t : ops) {
      if (mag_tensor_type(**t) == common) continue;
      *t = call_op(mag_cast, **t, common);
    }
  }

  static void flatten_i64_handle(nb::handle h, fixed_dim_vec &out) {
    if (PyLong_CheckExact(h.ptr())) {
      mag_i64_t v = PyLong_AsLongLong(h.ptr());
      if (v == -1 && PyErr_Occurred()) throw nb::python_error();
      out.emplace_back(v);
      return;
    }
    if (PyTuple_CheckExact(h.ptr()) || PyList_CheckExact(h.ptr())) {
      Py_ssize_t n = PySequence_Fast_GET_SIZE(h.ptr());
      PyObject **items = PySequence_Fast_ITEMS(h.ptr());
      for (Py_ssize_t i=0; i < n; ++i)
        flatten_i64_handle(nb::handle(items[i]), out);
    } else if (nb::isinstance<nb::sequence>(h) && !nb::isinstance<nb::str>(h) && !nb::isinstance<tensor_wrapper>(h)) {
      auto seq = nb::cast<nb::sequence>(h);
      for (auto &&child : seq)
        flatten_i64_handle(child, out);
    } else {
      mag_i64_t v;
      if (!nb::try_cast<mag_i64_t>(h, v))
        throw nb::type_error("expected integer dimensions (or a sequence of integers)");
      out.emplace_back(v);
    }
  }

  fixed_dim_vec parse_shape_from_args(const nb::args &args) {
    fixed_dim_vec shape {};
    Py_ssize_t n = PyTuple_GET_SIZE(args.ptr());
    PyObject **items = &PyTuple_GET_ITEM(args.ptr(), 0);
    if (n == 1 && !PyLong_CheckExact(items[0])) {
      PyObject *h0 = items[0];
      if (PyTuple_CheckExact(h0) || PyList_CheckExact(h0)) {
        n = PySequence_Fast_GET_SIZE(h0);
        items = PySequence_Fast_ITEMS(h0);
      } else if (nb::isinstance<nb::sequence>(args[0])) {
        auto seq = nb::cast<nb::sequence>(args[0]);
        for (auto &&h : seq)
          shape.emplace_back(nb::cast<mag_i64_t>(h));
        return shape;
      }
    }
    for (Py_ssize_t i=0; i < n; ++i) {
      PyObject *h = items[i];
      if (PyLong_CheckExact(h)) {
        mag_i64_t v = PyLong_AsLongLong(h);
        if (v == -1 && PyErr_Occurred()) throw nb::python_error();
        shape.emplace_back(v);
      } else {
        shape.emplace_back(nb::cast<mag_i64_t>(nb::handle(h)));
      }
    }
    return shape;
  }

  void validate_shape(const std::vector<mag_i64_t> &shape) {
    if (shape.size() > MAG_MAX_DIMS)
      throw nb::value_error(("Invalid number of dimensions, must be <= " + std::to_string(MAG_MAX_DIMS)).c_str());
    if (std::any_of(shape.begin(), shape.end(), [](mag_i64_t d) { return d < 0; }))
      throw nb::value_error("Invalid dimension size (must be >= 0)");
  }

  void validate_shape(const fixed_dim_vec &shape) {
    if (std::any_of(shape.begin(), shape.end(), [](mag_i64_t d) { return d < 0; }))
      throw nb::value_error("Invalid dimension size (must be >= 0)");
  }

  void validate_shape_infer_one(const fixed_dim_vec &shape, const char *op) {
    mag_i32_t infer = 0;
    for (mag_i64_t d : shape) {
      if (d == -1) {
        ++infer;
        if (infer > 1) {
          auto msg = std::string(op) + ": only one dimension can be inferred";
          throw nb::value_error(msg.c_str());
        }
      } else if (d < 0) {
        auto msg = std::string(op) + ": dimensions must be >= 0 or -1";
        throw nb::value_error(msg.c_str());
      }
    }
  }

  fixed_dim_vec parse_i64_dims(const nb::args &args, const char *what) {
    fixed_dim_vec out {};
    Py_ssize_t n = PyTuple_GET_SIZE(args.ptr());
    if (n == 1 && !PyLong_CheckExact(PyTuple_GET_ITEM(args.ptr(), 0)) && nb::isinstance<nb::sequence>(args[0])) {
      flatten_i64_handle(args[0], out);
    } else {
      for (Py_ssize_t i=0; i < n; ++i)
        flatten_i64_handle(nb::handle(PyTuple_GET_ITEM(args.ptr(), i)), out);
    }
    if (out.empty())
      throw nb::value_error((std::string(what) + ": expected at least one dimension").c_str());
    return out;
  }

  std::vector<mag_i64_t> parse_i64_list_handle(nb::handle h, const char *what) {
    auto seq = nb::cast<nb::sequence>(h);
    std::vector<mag_i64_t> out {};
    out.reserve(nb::len(seq));
    for (auto &&x : seq)
      out.emplace_back(nb::cast<mag_i64_t>(x));
    if (out.empty())
      throw nb::value_error((std::string(what) + ": empty sequence").c_str());
    return out;
  }

  reduction_axes parse_reduction_axes(nb::handle dim_h) {
    reduction_axes ax{};
    if (dim_h.is_none()) {
      ax.ptr = nullptr;
      ax.rank = 0;
      return ax;
    }
    if (nb::isinstance<nb::int_>(dim_h)) {
      ax.storage = { nb::cast<mag_i64_t>(dim_h) };
      ax.ptr = ax.storage.data();
      ax.rank = 1;
      return ax;
    }
    if (nb::isinstance<nb::sequence>(dim_h)) {
      auto seq = nb::cast<nb::sequence>(dim_h);
      ax.storage.reserve(nb::len(seq));
      for (auto &&h : seq)
        ax.storage.emplace_back(nb::cast<mag_i64_t>(h));
      ax.ptr = ax.storage.data();
      ax.rank = static_cast<mag_i64_t>(ax.storage.size());
      return ax;
    }
    throw nb::type_error("dim must be None, mag_i32_t, or a sequence of ints");
  }

  [[nodiscard]] static bool py_int_is_large_unsigned(nb::handle h) {
    mag_i32_t overflow = 0;
    (void)PyLong_AsLongLongAndOverflow(h.ptr(), &overflow);
    if (!overflow) return false;
    if (overflow < 0) throw nb::value_error("integer scalar is out of range for int64");
    (void)PyLong_AsUnsignedLongLong(h.ptr());
    if (PyErr_Occurred()) {
      PyErr_Clear();
      throw nb::value_error("integer scalar is out of range for uint64");
    }
    return true;
  }

  mag_scalar_t scalar_from_py_number(nb::handle h) {
    if (nb::isinstance<nb::bool_>(h)) return mag_scalar_from_uint64(nb::cast<bool>(h));
    if (nb::isinstance<nb::int_>(h)) {
      if (py_int_is_large_unsigned(h)) return mag_scalar_from_uint64(PyLong_AsUnsignedLongLong(h.ptr()));
      return mag_scalar_from_int64(nb::cast<mag_i64_t>(h));
    }
    if (nb::isinstance<nb::float_>(h)) return mag_scalar_from_float64(nb::cast<mag_f64_t>(h));
    throw nb::type_error("Expected scalar (bool|mag_i32_t|mag_f32_t)");
  }

  nb::object py_scalar_from_mag_scalar(const mag_scalar_t &scalar) {
    switch (scalar.type) {
      case MAG_SCALAR_TYPE_I64: return nb::cast<mag_i64_t>(mag_scalar_as_int64(scalar));
      case MAG_SCALAR_TYPE_U64: return nb::cast<mag_u64_t>(mag_scalar_as_uint64(scalar));
      case MAG_SCALAR_TYPE_F64: return nb::cast<mag_f64_t>(mag_scalar_as_float64(scalar));
      default: throw nb::type_error("Unsupported scalar type");
    }
  }

  dtype_wrapper deduce_dtype_from_py_scalar(nb::handle h) {
    if (nb::isinstance<nb::bool_>(h)) return dtype_wrapper{MAG_DTYPE_BOOLEAN};
    if (nb::isinstance<nb::int_>(h)) return dtype_wrapper{py_int_is_large_unsigned(h) ? MAG_DTYPE_UINT64 : MAG_DTYPE_INT64};
    if (nb::isinstance<nb::float_>(h)) return dtype_wrapper{MAG_DTYPE_FLOAT32};
    throw nb::type_error("Cannot deduce dtype from this object");
  }

  std::string format_error_msg(const mag_error_t &err) {
    std::stringstream ss {};
    const char *name = mag_status_get_name(err.code);
    ss << "MagnetronError[" << (name ? name : "UNKNOWN") << "]: ";
    ss << (err.message[0] ? err.message : "unknown error");
    if (err.file) {
      ss << " (" << err.file << ":" << err.line;
      if (err.func)
        ss << " in " << err.func;
      ss << ")";
    }
    return ss.str();
  }
  std::optional<mag_device_id_t> parse_device_id_str(const std::string &str, bool *out_has_ordinal) {
    if (out_has_ordinal) *out_has_ordinal = false;
    std::string_view input{str};
    if (input.empty()) return std::nullopt;
    size_t sep = input.find(':');
    std::string_view name = input.substr(0, sep);
    if (name.empty() || name.size() >= 32) return std::nullopt;
    const auto name_eq = [&name](const char *rhs) noexcept -> bool {
      size_t i=0;
      for (; i < name.size() && rhs[i] != '\0'; ++i)
        if (std::tolower(static_cast<unsigned char>(name[i])) != std::tolower(static_cast<unsigned char>(rhs[i])))
          return false;
      return i == name.size() && rhs[i] == '\0';
    };

    if (name_eq("virtual")) return mag_device_id_t { // virtual device
      .is_virtual = true,
      .device_ordinal = 0,
      .type = MAG_BACKEND_TYPE_CPU
    };

    mag_backend_type_t type = MAG_BACKEND_TYPE__COUNT;
    static_assert(static_cast<std::underlying_type_t<mag_backend_type_t>>(MAG_BACKEND_TYPE_CPU) == 0);
    for (std::underlying_type_t<mag_backend_type_t> type_idx = MAG_BACKEND_TYPE_CPU; type_idx < MAG_BACKEND_TYPE__COUNT; ++type_idx) {
      if (name_eq(mag_backend_type_to_str(static_cast<mag_backend_type_t>(type_idx)))) {
        type = static_cast<mag_backend_type_t>(type_idx);
        break;
      }
    }

    if (type == MAG_BACKEND_TYPE__COUNT) return std::nullopt;
    mag_u32_t ordinal = 0;
    if (sep != std::string_view::npos) {
      // "cpu:0" is rejected rather than normalized: a host has one CPU device, so an ordinal there is
      // either redundant or a request for a device that cannot exist. Spell it "cpu".
      if (!mag_backend_type_has_device_ordinals(type)) return std::nullopt;
      std::string_view ord = input.substr(sep + 1);
      if (ord.empty()) return std::nullopt;
      const char *first = ord.data();
      const char *last = ord.data() + ord.size();
      if (auto [ptr, ec] = std::from_chars(first, last, ordinal); ec != std::errc{} || ptr != last)
        return std::nullopt;
      if (ordinal > MAG_DEVICE_ORDINAL_MAX) // device ordinal out of range for 15-bit field
        return std::nullopt;
      if (out_has_ordinal) *out_has_ordinal = true;
    }
    return mag_device_id_t{
      .is_virtual = false,
      .device_ordinal = ordinal,
      .type = type,
    };
  }

  std::optional<mag_device_id_t> resolve_device_id_str(const std::string &str) {
    bool has_ordinal = false;
    std::optional<mag_device_id_t> id = parse_device_id_str(str, &has_ordinal);
    if (!id || has_ordinal || id->is_virtual) return id;
    mag_device_id_t best {};
    mag_error_t err {};
    if (mag_iserr(mag_ctx_best_device(&err, get_ctx(), id->type, &best))) return id;
    return best;
  }
}
