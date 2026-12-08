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

#include "prelude.hpp"

#include <algorithm>
#include <numeric>

#include <core/mag_operator.h>

#include "core/mag_context.h"

namespace mag::bindings {
    #define intern_key(name) ([]() -> nb::handle { static PyObject *k = PyUnicode_InternFromString(#name); return k; }())

  /** Map nanobind ndarray dtype to mag_dtype_t. Returns MAG_DTYPE__NUM if unsupported. */
  template <typename... Args>
  [[nodiscard]] static mag_dtype_t ndarray_dtype_to_mag_dtype(const nb::ndarray<Args...> &arr) {
    /* MAG_DTYPE_FLOAT64 not yet in magnetron; float64 arrays rejected below */
    if (arr.dtype() == nb::dtype<mag_f32_t>()) return MAG_DTYPE_FLOAT32;
    if (arr.dtype() == nb::dtype<mag_float16_t>()) return MAG_DTYPE_FLOAT16;
    if (arr.dtype() == nb::dtype<mag_bfloat16_t>()) return MAG_DTYPE_BFLOAT16;
    if (arr.dtype() == nb::dtype<mag_float8_e4m3fn_t>()) return MAG_DTYPE_FLOAT8_E4M3FN;
    if (arr.dtype() == nb::dtype<bool>()) return MAG_DTYPE_BOOLEAN;
    if (arr.dtype() == nb::dtype<mag_u8_t>()) return MAG_DTYPE_UINT8;
    if (arr.dtype() == nb::dtype<mag_i8_t>()) return MAG_DTYPE_INT8;
    if (arr.dtype() == nb::dtype<mag_u16_t>()) return MAG_DTYPE_UINT16;
    if (arr.dtype() == nb::dtype<mag_i16_t>()) return MAG_DTYPE_INT16;
    if (arr.dtype() == nb::dtype<mag_u32_t>()) return MAG_DTYPE_UINT32;
    if (arr.dtype() == nb::dtype<mag_i32_t>()) return MAG_DTYPE_INT32;
    if (arr.dtype() == nb::dtype<mag_u64_t>()) return MAG_DTYPE_UINT64;
    if (arr.dtype() == nb::dtype<mag_i64_t>()) return MAG_DTYPE_INT64;
    return MAG_DTYPE__NUM;
  }

  static mag_i32_t mag_borrow_release_pending(void *usr) {
    Py_DECREF(static_cast<PyObject *>(usr));
    return 0;
  }

  /**
  ** Async devices drop command references on whichever thread reclaims them, possibly while holding the device stream lock.
  ** Blocking on the GIL there can deadlock against a thread that holds the GIL
  */
  static void mag_borrow_release_cb(void *usr) {
    if (!usr) return;
    if (PyGILState_Check()) {
      Py_DECREF(static_cast<PyObject *>(usr));
      return;
    }
    if (!Py_AddPendingCall(&mag_borrow_release_pending, usr)) return;
    PyGILState_STATE g = PyGILState_Ensure();
    Py_DECREF(static_cast<PyObject *>(usr));
    PyGILState_Release(g);
  }

  [[nodiscard]] static dtype_wrapper kw_dtype_or(nb::kwargs &kwargs, dtype_wrapper def) {
    if (kwargs.contains(intern_key(dtype)))
      return nb::cast<dtype_wrapper>(kwargs[intern_key(dtype)]);
    return def;
  }

  [[nodiscard]] static bool kw_requires_grad_or(nb::kwargs &kwargs, bool def = false) {
    if (kwargs.contains(intern_key(requires_grad)))
      return nb::cast<bool>(kwargs[intern_key(requires_grad)]);
    return def;
  }

  [[nodiscard]] static std::optional<mag_device_id_t> kw_device_id_or_default(nb::kwargs &kwargs) {
    if (kwargs.contains(intern_key(device)))
      return resolve_device_id_str(nb::cast<std::string>(kwargs[intern_key(device)]));
    return mag_ctx_default_device(get_ctx());
  }

  static void maybe_set_requires_grad(mag_context_t *ctx, mag_tensor_t *t, bool requires_grad) {
    if (!requires_grad) return;
    mag_error_t err {};
    throw_if_error(mag_tensor_set_requires_grad(&err, t, true), err);
  }

  static void check_kwargs(const char *fn, const nb::kwargs &kwargs, std::initializer_list<std::string_view> allowed) {
    for (auto&& [key_h, _] : kwargs) {
      Py_ssize_t len = 0;
      const char *s = PyUnicode_AsUTF8AndSize(key_h.ptr(), &len);
      if (!s) throw nb::python_error();
      std::string_view key {s, static_cast<size_t>(len)};
      if (std::find(allowed.begin(), allowed.end(), key) != allowed.end()) continue;
      std::ostringstream oss;
      oss << fn << "() got an unexpected keyword argument '" << key << "'. Accepted keyword arguments:";
      for (std::string_view a : allowed) oss << ' ' << a;
      throw nb::type_error(oss.str().c_str());
    }
  }

  [[nodiscard]] static fixed_dim_vec shape_from_args_or_kw(const char *fn, const nb::args &args, const nb::kwargs &kwargs) {
    if (!kwargs.contains(intern_key(shape)))
      return parse_shape_from_args(args);
    if (!args.empty()) {
      std::ostringstream oss;
      oss << fn << "() got shape both positionally and as keyword argument 'shape'";
      throw nb::type_error(oss.str().c_str());
    }
    return parse_shape_from_args(nb::cast<nb::args>(nb::make_tuple(kwargs[intern_key(shape)])));
  }

   // Create a tensor from a Python scalar, list or Numpy/Pytorch CPU tensor.
  [[nodiscard]] static tensor_wrapper tensor_from_data(nb::handle handle, nb::kwargs &kwargs) {
    check_kwargs("Tensor", kwargs, {"dtype", "requires_grad", "device", "copy", "is_writeable"});
    dtype_wrapper dtype = kwargs.contains(intern_key(dtype)) ? nb::cast<dtype_wrapper>(kwargs[intern_key(dtype)]) : dtype_wrapper{MAG_DTYPE__NUM};
    bool requires_grad = kw_requires_grad_or(kwargs, false);
    std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
    if (!device_id) throw std::runtime_error {"Invalid device id"};
    mag_device_id_t cpu_dvc_id = mag_device(CPU, 0);
    nb::object numpy_item;
    if (!nb::isinstance<nb::int_>(handle) && !nb::isinstance<nb::float_>(handle) && !nb::isinstance<nb::bool_>(handle)
        && !nb::isinstance<nb::sequence>(handle) && !nb::isinstance<tensor_wrapper>(handle)
        && nb::hasattr(handle, "dtype") && nb::hasattr(handle, "item") && nb::hasattr(handle, "ndim")
        && nb::cast<mag_i64_t>(handle.attr("ndim")) == 0
        && ![&] {
             nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> probe;
             return nb::try_cast(handle, probe);
           }()) {
      if (dtype.v == MAG_DTYPE__NUM) {
        std::string name = nb::borrow<nb::str>(handle.attr("dtype").attr("name")).c_str();
        static const std::pair<const char *, mag_dtype_t> names[] = {
          {"float16", MAG_DTYPE_FLOAT16}, {"float32", MAG_DTYPE_FLOAT32}, {"float64", MAG_DTYPE_FLOAT32}, {"bfloat16", MAG_DTYPE_BFLOAT16},
          {"int8", MAG_DTYPE_INT8}, {"int16", MAG_DTYPE_INT16}, {"int32", MAG_DTYPE_INT32}, {"int64", MAG_DTYPE_INT64},
          {"uint8", MAG_DTYPE_UINT8}, {"uint16", MAG_DTYPE_UINT16}, {"uint32", MAG_DTYPE_UINT32}, {"uint64", MAG_DTYPE_UINT64},
          {"bool", MAG_DTYPE_BOOLEAN},
        };
        for (auto &[n, d] : names) if (name == n) { dtype = dtype_wrapper{d}; break; }
        if (dtype.v == MAG_DTYPE__NUM) throw nb::type_error(("Tensor(): unsupported scalar dtype " + name).c_str());
      }
      numpy_item = handle.attr("item")();
      handle = numpy_item;
    }
    if (nb::isinstance<nb::int_>(handle) || nb::isinstance<nb::float_>(handle) || nb::isinstance<nb::bool_>(handle)) {
      if (dtype.v == MAG_DTYPE__NUM)
        dtype = deduce_dtype_from_py_scalar(handle);
      mag_context_t *ctx = get_ctx();
      mag_tensor_t *raw = nullptr;
      mag_scalar_t scalar = scalar_from_py_number(handle);
      mag_error_t err {};
      throw_if_error(mag_scalar(&err, &raw, ctx, dtype.v, scalar, cpu_dvc_id), err);
      on_scope_exit defer_raw([raw] { mag_tensor_decref(raw); });
      maybe_set_requires_grad(ctx, raw, requires_grad);
      if (!mag_device_id_eq(*device_id, cpu_dvc_id)) {
        mag_tensor_t *tmp = nullptr;
        throw_if_error(mag_transfer(&err, &tmp, raw, *device_id), err);
        return tensor_wrapper{tmp};
      }
      mag_tensor_incref(raw);
      return tensor_wrapper{raw};
    }
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> arr {}; // Allow read only too (CoW Pandas array for example )
    if (nb::try_cast(handle, arr)) {
      bool copy = true;
      if (kwargs.contains(intern_key(copy)))
        copy = nb::cast<bool>(kwargs[intern_key(copy)]);
      mag_dtype_t elem_dtype = ndarray_dtype_to_mag_dtype(arr);
      if (elem_dtype == MAG_DTYPE__NUM) {
        std::stringstream types {};
        for (std::underlying_type_t<mag_dtype_t> type=0; type < MAG_DTYPE__NUM; ++type) {
          types << mag_type_trait(static_cast<mag_dtype_t>(type))->name;
          if (type != MAG_DTYPE__NUM-1) types << ", ";
        }
        std::string msg = "Tensor() from array: unsupported dtype. Supported: " + types.str();
        throw nb::type_error(msg.c_str());
      }
      mag_dtype_t target_dtype = dtype.v != MAG_DTYPE__NUM ? dtype.v : elem_dtype;
      fixed_dim_vec shape {};
      for (size_t i=0; i < arr.ndim(); ++i)
        shape.emplace_back(static_cast<mag_i64_t>(arr.shape(i)));
      mag_context_t *ctx = get_ctx();
      mag_error_t err {};
      if (!copy) {
        if (target_dtype != elem_dtype)
          throw nb::value_error("Tensor(..., copy=False) cannot cast dtype; use copy=True or match the array dtype");
        bool src_writable = [&] {
          nb::ndarray<nb::c_contig, nb::device::cpu> probe;
          return nb::try_cast(handle, probe);
        }();
        bool host_writable = src_writable;
        if (kwargs.contains(intern_key(is_writeable)))
          host_writable = nb::cast<bool>(kwargs[intern_key(is_writeable)]);
        if (host_writable && !src_writable)
          throw nb::value_error("Tensor(..., copy=False, is_writeable=True) cannot borrow a read-only array; use copy=True or is_writeable=False");
        Py_INCREF(handle.ptr());
        mag_tensor_t *borrowed = nullptr;
        if (shape.empty()) {
          throw_if_error(
            mag_borrow_host_buffer(
              &err,
              &borrowed,
              ctx,
              const_cast<void *>(arr.data()), /* Writes are prevented via host_writable for read-only sources */
              arr.nbytes(),
              elem_dtype,
              0,
              nullptr,
              host_writable,
              &mag_borrow_release_cb,
              handle.ptr()
            ),
            err
          );
        } else {
          throw_if_error(
            mag_borrow_host_buffer(
              &err,
              &borrowed,
              ctx,
              const_cast<void *>(arr.data()), /* Writes are prevented via host_writable for read-only sources */
              arr.nbytes(),
              elem_dtype,
              static_cast<mag_i64_t>(shape.size()),
              shape.data(),
              host_writable,
              &mag_borrow_release_cb,
              handle.ptr()
            ),
            err
          );
        }
        on_scope_exit defer_borrowed([borrowed] { mag_tensor_decref(borrowed); });
        throw_if_error(mag_tensor_mark_host_aliased(&err, borrowed), err); /* NumPy can mutate the memory at any time keep cmds reading/writing sync */
        maybe_set_requires_grad(ctx, borrowed, requires_grad);
        if (!mag_device_id_eq(*device_id, cpu_dvc_id)) {
          return call_op(mag_transfer, borrowed, *device_id);
        }
        mag_tensor_incref(borrowed);
        return tensor_wrapper{borrowed};
      }
      mag_tensor_t *raw = nullptr;
      if (shape.empty()) throw_if_error(mag_empty_scalar(&err, &raw, ctx, elem_dtype, cpu_dvc_id), err);
      else throw_if_error(mag_empty(&err, &raw, ctx, elem_dtype, static_cast<mag_i64_t>(shape.size()), shape.data(), cpu_dvc_id), err);
      on_scope_exit defer_raw([raw] { mag_tensor_decref(raw); });
      maybe_set_requires_grad(ctx, raw, requires_grad);
      size_t numel = std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<>());
      size_t item_size = mag_type_trait(elem_dtype)->size;
      throw_if_error(mag_copy_raw_(&err, raw, arr.data(), numel * item_size), err);
      mag_tensor_t *typed_cpu = nullptr;
      if (target_dtype == elem_dtype) {
        mag_tensor_incref(raw);
        typed_cpu = raw;
      } else {
        throw_if_error(mag_cast(&err, &typed_cpu, raw, target_dtype), err);
      }
      on_scope_exit defer_typed_cpu([typed_cpu] { mag_tensor_decref(typed_cpu); });
      if (!mag_device_id_eq(*device_id, cpu_dvc_id)) {
        return call_op(mag_transfer, typed_cpu, *device_id);
      }
      mag_tensor_incref(typed_cpu);
      return tensor_wrapper{typed_cpu};
    }
    if (!nb::isinstance<nb::sequence>(handle))
      throw nb::type_error("Tensor() requires scalar, array (NumPy/torch CPU contiguous), or nested sequence");
    fixed_dim_vec shape {};
    std::vector<nb::object> stack {};
    fixed_dim_vec idx_stack {};
    std::vector<nb::object> flat_h {};
    nb::object cur = nb::borrow(handle);
    {
      nb::object tmp = cur;
      while (nb::isinstance<nb::sequence>(tmp) && !nb::isinstance<nb::str>(tmp) && !nb::isinstance<tensor_wrapper>(tmp)) {
        auto seq = nb::cast<nb::sequence>(tmp);
        size_t n = nb::len(seq);
        if (n == 0)
          throw nb::value_error("Tensor() does not support empty lists; use Tensor.empty(shape, ...)");
        shape.emplace_back(static_cast<mag_i64_t>(n));
        tmp = seq[0];
      }
      stack.emplace_back(cur);
      idx_stack.emplace_back(0);
      while (!stack.empty()) {
        nb::object top = stack.back();
        auto &i = idx_stack.back();
        if (nb::isinstance<nb::sequence>(top) && !nb::isinstance<nb::str>(top) && !nb::isinstance<tensor_wrapper>(top)) {
          auto s = nb::cast<nb::sequence>(top);
          auto n = static_cast<mag_i64_t>(nb::len(s));
          mag_i64_t depth = static_cast<mag_i64_t>(stack.size()) - 1;
          if (mag_unlikely(depth < static_cast<mag_i64_t>(shape.size()) && n != shape[static_cast<size_t>(depth)])) {
            std::ostringstream ss;
            ss << "Tensor(): inconsistent (ragged) nested sequence length at depth "
               << depth << ": expected " << shape[static_cast<size_t>(depth)]
               << ", got " << n;
            throw nb::value_error(ss.str().c_str());
          }
          if (i >= n) {
            stack.pop_back();
            idx_stack.pop_back();
            if (!idx_stack.empty())
              idx_stack.back() += 1;
            continue;
          }
          stack.emplace_back(s[i]);
          idx_stack.emplace_back(0);
          continue;
        }
        flat_h.emplace_back(std::move(top));
        stack.pop_back();
        idx_stack.pop_back();
        if (!idx_stack.empty())
          idx_stack.back() += 1;
      }
    }
    if (flat_h.empty())
      throw nb::value_error("Tensor(): empty data");
    if (dtype.v == MAG_DTYPE__NUM)
      dtype = deduce_dtype_from_py_scalar(flat_h[0]);
    enum class Kind { Float, SInt, UInt, Bool };
    Kind kind {};
    mag_dtype_t wide = MAG_DTYPE_FLOAT32;
    mag_dtype_mask_t mask = mag_dtype_bit(dtype.v);
    if (mask & MAG_DTYPE_MASK_FP) {
      kind = Kind::Float;
      wide = MAG_DTYPE_FLOAT32;
    } else if (mask & MAG_DTYPE_MASK_SINT) {
      kind = Kind::SInt;
      wide = MAG_DTYPE_INT64;
    } else if (mask & MAG_DTYPE_MASK_UINT) {
      kind = Kind::UInt;
      wide = MAG_DTYPE_UINT64;
    } else if (dtype.v == MAG_DTYPE_BOOLEAN) {
      kind = Kind::Bool;
      wide = MAG_DTYPE_UINT8;
    } else {
      throw nb::type_error("Tensor(): unsupported dtype");
    }
    mag_context_t *ctx = get_ctx();
    mag_tensor_t *raw = nullptr;
    mag_error_t err {};
    if (shape.empty()) throw_if_error(mag_empty_scalar(&err, &raw, ctx, wide, cpu_dvc_id), err);
    else throw_if_error(mag_empty(&err, &raw, ctx, wide, static_cast<mag_i64_t>(shape.size()), shape.data(), cpu_dvc_id), err);
    on_scope_exit defer_raw([raw] { mag_tensor_decref(raw); });
    maybe_set_requires_grad(ctx, raw, requires_grad);
    size_t n = flat_h.size();
    if (kind == Kind::Float) {
      std::vector<mag_f32_t> buf(n);
      std::transform(flat_h.begin(), flat_h.end(), buf.begin(), [](const nb::object &h) { return static_cast<mag_f32_t>(nb::cast<mag_f64_t>(h)); });
      throw_if_error(mag_copy_raw_(&err, raw, buf.data(), buf.size() * sizeof(mag_f32_t)), err);
    } else if (kind == Kind::SInt) {
      std::vector<mag_i64_t> buf(n);
      std::transform(flat_h.begin(), flat_h.end(), buf.begin(), [](const nb::object &h) { return nb::cast<mag_i64_t>(h); });
      throw_if_error(mag_copy_raw_(&err, raw, buf.data(), buf.size() * sizeof(mag_i64_t)), err);
    } else if (kind == Kind::UInt) {
      std::vector<mag_u64_t> buf(n);
      std::transform(flat_h.begin(), flat_h.end(), buf.begin(), [](const nb::object &h) { return nb::cast<mag_u64_t>(h); });
      throw_if_error(mag_copy_raw_(&err, raw, buf.data(), buf.size() * sizeof(mag_u64_t)), err);
    } else {
      std::vector<mag_u8_t> buf(n);
      std::transform(flat_h.begin(), flat_h.end(), buf.begin(), [](const nb::object &h) { return static_cast<mag_u8_t>(nb::cast<bool>(h) ? 1 : 0); });
      throw_if_error(mag_copy_raw_(&err, raw, buf.data(), buf.size() * sizeof(mag_u8_t)), err);
    }
    mag_tensor_t *typed_cpu = nullptr;
    if (wide == dtype.v) {
      mag_tensor_incref(raw);
      typed_cpu = raw;
    } else {
      throw_if_error(mag_cast(&err, &typed_cpu, raw, dtype.v), err);
    }
    on_scope_exit defer_typed_cpu([typed_cpu] { mag_tensor_decref(typed_cpu); });
    if (!mag_device_id_eq(*device_id, cpu_dvc_id)) {
      return call_op(mag_transfer, typed_cpu, *device_id);
    }
    mag_tensor_incref(typed_cpu);
    return tensor_wrapper{typed_cpu};
  }

  [[nodiscard]] static std::pair<mag_dtype_t, mag_device_id_t> resolve_window_opts(const std::optional<dtype_wrapper> &dtype, const std::optional<std::string> &device) {
    mag_context_t *ctx = get_ctx();
    mag_dtype_t dt = dtype ? dtype->v : mag_ctx_default_dtype(ctx);
    std::optional<mag_device_id_t> dev = device ? resolve_device_id_str(*device) : std::optional{mag_ctx_default_device(ctx)};
    if (!dev) throw std::runtime_error {"Invalid device id"};
    return {dt, *dev};
  }

  using window_fn = mag_status_t (mag_error_t *, mag_tensor_t **, mag_context_t *, mag_dtype_t, mag_i64_t, bool, mag_device_id_t);

  template <window_fn *Fn>
  [[nodiscard]] static tensor_wrapper simple_window(mag_i64_t n, bool periodic, const std::optional<dtype_wrapper> &dtype, const std::optional<std::string> &device, bool requires_grad) {
    auto [dt, dev] = resolve_window_opts(dtype, device);
    mag_context_t *ctx = get_ctx();
    tensor_wrapper out = call_op(Fn, ctx, dt, n, periodic, dev);
    maybe_set_requires_grad(ctx, *out, requires_grad);
    return out;
  }

  void init_tensor_class_factories(nb::class_<tensor_wrapper> &cls) {
    cls.def("__init__",
      [](tensor_wrapper *self, const tensor_wrapper &other) {
        new (self) tensor_wrapper(other);
        mag_error_t err {};
        throw_if_error(mag_tensor_set_requires_grad(&err, **self, true), err);
      },
      "other"_a,
      "Wrap an existing tensor (e.g. for Parameter). Sets requires_grad=True."
    );
    cls.def("__init__",
      [](tensor_wrapper *self, nb::handle data_h, nb::kwargs kwargs) {
        new (self) tensor_wrapper {tensor_from_data(data_h, kwargs)};
      },
      "data"_a, "kwargs"_a,
      "Create tensor from scalar, array (NumPy/PyTorch), or nested list. Kwargs: dtype, requires_grad."
    );
    cls.attr("empty") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("empty", kwargs, {"shape", "dtype", "device", "requires_grad"});
        mag_context_t *ctx = get_ctx();
        dtype_wrapper dt {mag_ctx_default_dtype(ctx)};
        bool requires_grad = false;
        if (kwargs.contains(intern_key(dtype)))
          dt = nb::cast<dtype_wrapper>(kwargs[intern_key(dtype)]);
        if (kwargs.contains(intern_key(requires_grad)))
          requires_grad = nb::cast<bool>(kwargs[intern_key(requires_grad)]);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        fixed_dim_vec shape = shape_from_args_or_kw("empty", args, kwargs);
        tensor_wrapper out = shape.empty() ? call_op(mag_empty_scalar, ctx, dt.v, *device_id) : call_op(mag_empty, ctx, dt.v, static_cast<mag_i64_t>(shape.size()), shape.data(), *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Create an uninitialized tensor. Args: shape (ints or sequence). Kwargs: dtype, requires_grad."
    );
    cls.attr("empty_like") = nb::cpp_function(
      [](const tensor_wrapper &like, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("empty_like", kwargs, {"requires_grad"});
        tensor_wrapper out = call_op(mag_empty_like, *like);
        mag_context_t *ctx = get_ctx();
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Uninitialized tensor with same shape and dtype as like."
    );
    cls.attr("scalar") = nb::cpp_function(
      [](nb::handle value, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("scalar", kwargs, {"dtype", "device", "requires_grad"});
        dtype_wrapper dt = kw_dtype_or(kwargs, deduce_dtype_from_py_scalar(value));
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        mag_context_t *ctx = get_ctx();
        mag_scalar_t s = scalar_from_py_number(value);
        tensor_wrapper out = call_op(mag_scalar, ctx, dt.v, s, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Create a 0-dim tensor from a Python scalar. Kwargs: dtype, requires_grad."
    );
    cls.attr("full") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("full", kwargs, {"shape", "fill_value", "dtype", "device", "requires_grad"});
        mag_context_t *ctx = get_ctx();
        if (!kwargs.contains(intern_key(fill_value)))
          throw nb::type_error("full() missing keyword argument 'fill_value'");
        nb::handle fill_value = kwargs[intern_key(fill_value)];
        dtype_wrapper dt = kw_dtype_or(kwargs, {mag_ctx_default_dtype(ctx)});
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        fixed_dim_vec shape = shape_from_args_or_kw("full", args, kwargs);
        validate_shape(shape);
        mag_scalar_t s = scalar_from_py_number(fill_value);
        tensor_wrapper out = call_op(mag_full, ctx, dt.v, static_cast<mag_i64_t>(shape.size()), shape.data(), s, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Tensor of shape filled with fill_value. Kwargs: dtype, fill_value, requires_grad."
    );
    cls.attr("full_like") = nb::cpp_function(
      [](const tensor_wrapper &like, nb::handle fill_value, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("full_like", kwargs, {"requires_grad"});
        mag_scalar_t fill_val = scalar_from_py_number(fill_value);
        tensor_wrapper out = call_op(mag_full_like, *like, fill_val);
        mag_context_t *ctx = get_ctx();
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Tensor like input filled with fill_value. Kwargs: requires_grad."
    );
    cls.attr("zeros") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("zeros", kwargs, {"shape", "dtype", "device", "requires_grad"});
        mag_context_t *ctx = get_ctx();
        dtype_wrapper dt = kw_dtype_or(kwargs, {mag_ctx_default_dtype(ctx)});
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        fixed_dim_vec shape = shape_from_args_or_kw("zeros", args, kwargs);
        validate_shape(shape);
        tensor_wrapper out = call_op(mag_zeros, ctx, dt.v, static_cast<mag_i64_t>(shape.size()), shape.data(), *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Tensor of shape filled with zeros. Kwargs: dtype, requires_grad."
    );
    cls.attr("zeros_like") = nb::cpp_function(
      [](const tensor_wrapper &like, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("zeros_like", kwargs, {"requires_grad"});
        tensor_wrapper out = call_op(mag_zeros_like, *like);
        mag_context_t *ctx = get_ctx();
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Zeros with same shape and dtype as like. Kwargs: requires_grad."
    );
    cls.attr("ones") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("ones", kwargs, {"shape", "dtype", "device", "requires_grad"});
        mag_context_t *ctx = get_ctx();
        dtype_wrapper dt = kw_dtype_or(kwargs, {mag_ctx_default_dtype(ctx)});
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        fixed_dim_vec shape = shape_from_args_or_kw("ones", args, kwargs);
        validate_shape(shape);
        tensor_wrapper out = call_op(mag_ones, ctx, dt.v, static_cast<mag_i64_t>(shape.size()), shape.data(), *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Tensor of shape filled with ones. Kwargs: dtype, requires_grad."
    );
    cls.attr("ones_like") = nb::cpp_function(
      [](const tensor_wrapper &like, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("ones_like", kwargs, {"requires_grad"});
        tensor_wrapper out = call_op(mag_ones_like, *like);
        mag_context_t *ctx = get_ctx();
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Ones with same shape and dtype as like. Kwargs: requires_grad."
    );
    cls.attr("uniform") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("uniform", kwargs, {"shape", "low", "high", "dtype", "device", "requires_grad"});
        mag_context_t *ctx = get_ctx();
        dtype_wrapper dt = kw_dtype_or(kwargs, {mag_ctx_default_dtype(ctx)});
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        mag_scalar_t low = kwargs.contains(intern_key(low)) ? scalar_from_py_number(kwargs[intern_key(low)]) : mag_scalar_from_float64(0.0);
        mag_scalar_t high = kwargs.contains(intern_key(high)) ? scalar_from_py_number(kwargs[intern_key(high)]) : mag_scalar_from_float64(1.0);
        fixed_dim_vec shape = shape_from_args_or_kw("uniform", args, kwargs);
        validate_shape(shape);
        tensor_wrapper out = call_op(mag_uniform, ctx, dt.v, static_cast<mag_i64_t>(shape.size()), shape.data(), low, high, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Tensor of shape with values from uniform(low, high). Integer dtypes sample the half-open range [low, high), like torch.randint. Args: shape (ints, a sequence, or shape=...). Kwargs: dtype, low, high, device, requires_grad."
    );
    cls.attr("uniform_like") = nb::cpp_function(
      [](const tensor_wrapper &like, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("uniform_like", kwargs, {"low", "high", "requires_grad"});
        mag_scalar_t low = kwargs.contains(intern_key(low)) ? scalar_from_py_number(kwargs[intern_key(low)]) : mag_scalar_from_float64(0.0);
        mag_scalar_t high = kwargs.contains(intern_key(high)) ? scalar_from_py_number(kwargs[intern_key(high)]) : mag_scalar_from_float64(1.0);
        tensor_wrapper out = call_op(mag_uniform_like, *like, low, high);
        mag_context_t *ctx = get_ctx();
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Like input, filled with uniform(low, high); [low, high) for integer dtypes. Kwargs: low, high, requires_grad."
    );
    cls.attr("normal") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("normal", kwargs, {"shape", "mean", "std", "dtype", "device", "requires_grad"});
        mag_context_t *ctx = get_ctx();
        dtype_wrapper dt = kw_dtype_or(kwargs, {mag_ctx_default_dtype(ctx)});
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        mag_scalar_t mean = kwargs.contains(intern_key(mean)) ? scalar_from_py_number(kwargs[intern_key(mean)]) : mag_scalar_from_float64(0.0);
        mag_scalar_t std = kwargs.contains(intern_key(std)) ? scalar_from_py_number(kwargs[intern_key(std)]) : mag_scalar_from_float64(1.0);
        fixed_dim_vec shape = shape_from_args_or_kw("normal", args, kwargs);
        validate_shape(shape);
        tensor_wrapper out = call_op(mag_normal, ctx, dt.v, static_cast<mag_i64_t>(shape.size()), shape.data(), mean, std, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Tensor of shape with values from normal(mean, std). Kwargs: dtype, mean, std, requires_grad."
    );
    cls.attr("normal_like") = nb::cpp_function(
      [](const tensor_wrapper &like, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("normal_like", kwargs, {"mean", "std", "requires_grad"});
        mag_scalar_t mean = kwargs.contains(intern_key(mean)) ? scalar_from_py_number(kwargs[intern_key(mean)]) : mag_scalar_from_float64(0.0);
        mag_scalar_t std = kwargs.contains(intern_key(std)) ? scalar_from_py_number(kwargs[intern_key(std)]) : mag_scalar_from_float64(1.0);
        tensor_wrapper out = call_op(mag_normal_like, *like, mean, std);
        mag_context_t *ctx = get_ctx();
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Like input, filled with normal(mean, std). Kwargs: mean, std, requires_grad."
    );
    cls.attr("bernoulli") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("bernoulli", kwargs, {"shape", "p", "device", "requires_grad"});
        auto p = kwargs.contains(intern_key(p)) ? nb::cast<mag_f64_t>(kwargs[intern_key(p)]) : 0.5;
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        fixed_dim_vec shape = shape_from_args_or_kw("bernoulli", args, kwargs);
        validate_shape(shape);
        mag_context_t *ctx = get_ctx();
        tensor_wrapper out = call_op(mag_bernoulli, ctx, static_cast<mag_i64_t>(shape.size()), shape.data(), p, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Binary tensor of shape from Bernoulli(p). Kwargs: p."
    );
    cls.attr("bernoulli_like") = nb::cpp_function(
      [](const tensor_wrapper &like, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("bernoulli_like", kwargs, {"p"});
        mag_f64_t p = kwargs.contains(intern_key(p)) ? nb::cast<mag_f64_t>(kwargs[intern_key(p)]) : 0.5;
        return call_op(mag_bernoulli_like, *like, p);
      },
      "Binary tensor like input from Bernoulli(p). Kwargs: p."
    );
    cls.attr("arange") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("arange", kwargs, {"start", "stop", "end", "step", "dtype", "device", "requires_grad"});
        nb::handle start_h{};
        nb::handle stop_h{};
        nb::handle step_h{};
        if (args.empty()) {
          if (!kwargs.contains(intern_key(stop)) && !kwargs.contains(intern_key(end)))
            throw nb::type_error("arange() missing 'stop' or 'end'");
          stop_h= kwargs.contains(intern_key(stop)) ? kwargs[intern_key(stop)] : kwargs[intern_key(end)];
          start_h = kwargs.contains(intern_key(start))? kwargs[intern_key(start)] : nb::handle{};
          step_h = kwargs.contains(intern_key(step))? kwargs[intern_key(step)] : nb::handle{};
        } else {
          if (args.size() > 3) {
            std::ostringstream oss;
            oss << "arange() takes 1 to 3 positional args, got " << args.size();
            throw nb::type_error(oss.str().c_str());
          }
          if (args.size() == 1) {
            stop_h = args[0];
          } else if (args.size() == 2) {
            start_h= args[0];
            stop_h= args[1];
          } else {
            start_h= args[0];
            stop_h= args[1];
            step_h= args[2];
          }
        }
        bool any_float = nb::isinstance<nb::float_>(stop_h) || (start_h.is_valid() && nb::isinstance<nb::float_>(start_h)) || (step_h.is_valid()  && nb::isinstance<nb::float_>(step_h));
        auto start_obj = start_h.is_valid() ? nb::borrow<nb::object>(start_h) : (any_float ? nb::object{nb::float_{0.0}} : nb::object{nb::int_{0}});
        auto step_obj = step_h.is_valid() ? nb::borrow<nb::object>(step_h) : (any_float ? nb::object{nb::float_{1.0}} : nb::object{nb::int_{1}});
        auto stop_obj = nb::borrow<nb::object>(stop_h);
        dtype_wrapper dtype = kwargs.contains(intern_key(dtype)) ? nb::cast<dtype_wrapper>(kwargs[intern_key(dtype)]) : deduce_dtype_from_py_scalar(any_float ? nb::object{nb::float_{0.0}} : nb::object{nb::int_{0}});
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        mag_scalar_t start = scalar_from_py_number(start_obj);
        mag_scalar_t stop = scalar_from_py_number(stop_obj);
        mag_scalar_t step = scalar_from_py_number(step_obj);
        mag_context_t *ctx = get_ctx();
        tensor_wrapper out = call_op(mag_arange, ctx, dtype.v, start, stop, step, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "1D tensor of values [start, stop) with step. Use stop only, or start/stop, or start/stop/step. Kwargs: dtype, requires_grad."
    );
    cls.attr("linspace") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("linspace", kwargs, {"start", "end", "stop", "steps", "dtype", "device", "requires_grad"});
        if (args.size() > 3) {
          std::ostringstream oss;
          oss << "linspace() takes at most 3 positional args, got " << args.size();
          throw nb::type_error(oss.str().c_str());
        }
        nb::handle start_h {};
        nb::handle end_h {};
        nb::handle steps_h {};
        if (args.size() >= 1) start_h = args[0];
        if (args.size() >= 2) end_h = args[1];
        if (args.size() >= 3) steps_h = args[2];
        if (!start_h.is_valid()) {
          if (!kwargs.contains(intern_key(start)))
            throw nb::type_error("linspace() missing required argument 'start'");
          start_h = kwargs[intern_key(start)];
        }
        if (!end_h.is_valid()) {
          if (!kwargs.contains(intern_key(end)) && !kwargs.contains(intern_key(stop)))
            throw nb::type_error("linspace() missing required argument 'end'");
          end_h = kwargs.contains(intern_key(end)) ? kwargs[intern_key(end)] : kwargs[intern_key(stop)];
        }
        mag_i64_t steps = 100;
        if (steps_h.is_valid())
          steps = nb::cast<mag_i64_t>(steps_h);
        else if (kwargs.contains(intern_key(steps)))
          steps = nb::cast<mag_i64_t>(kwargs[intern_key(steps)]);
        dtype_wrapper dtype = kwargs.contains(intern_key(dtype)) ? nb::cast<dtype_wrapper>(kwargs[intern_key(dtype)]) : dtype_wrapper{mag_ctx_default_dtype(get_ctx())};
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id)
          throw std::runtime_error {"Invalid device id"};
        mag_scalar_t start = scalar_from_py_number(start_h);
        mag_scalar_t end = scalar_from_py_number(end_h);
        mag_context_t *ctx = get_ctx();
        tensor_wrapper out = call_op(mag_linspace, ctx, dtype.v, start, end, steps, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "1D tensor of evenly spaced values from start to end inclusive. Args: start, end, steps=100. Kwargs: dtype, device, requires_grad."
    );
    cls.attr("eye") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("eye", kwargs, {"n", "m", "dtype", "device", "requires_grad"});
        if (args.size() > 2) {
          std::ostringstream oss;
          oss << "eye() takes 1 or 2 positional args, got " << args.size();
          throw nb::type_error(oss.str().c_str());
        }
        if (args.size() == 0 && !kwargs.contains(intern_key(n)))
          throw nb::type_error("eye() missing required argument 'n'");
        mag_i64_t n = args.size() >= 1 ? nb::cast<mag_i64_t>(args[0]) : nb::cast<mag_i64_t>(kwargs[intern_key(n)]);
        mag_i64_t m = args.size() >= 2 ? nb::cast<mag_i64_t>(args[1]) : (kwargs.contains(intern_key(m)) ? nb::cast<mag_i64_t>(kwargs[intern_key(m)]) : n);
        if (n < 0 || m < 0)
          throw nb::value_error("eye(): n and m must be >= 0");
        dtype_wrapper dtype = kwargs.contains(intern_key(dtype)) ? nb::cast<dtype_wrapper>(kwargs[intern_key(dtype)]) : dtype_wrapper{mag_ctx_default_dtype(get_ctx())};
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id)
          throw std::runtime_error {"Invalid device id"};
        mag_context_t *ctx = get_ctx();
        tensor_wrapper out = call_op(mag_eye, ctx, dtype.v, n, m, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "2D identity matrix with ones on the diagonal and zeros elsewhere. Args: n, m=None. Kwargs: dtype, device, requires_grad."
    );
    cls.attr("meshgrid") = nb::cpp_function(
      [](nb::args args, nb::kwargs kwargs) -> nb::tuple {
        check_kwargs("meshgrid", kwargs, {"tensors", "indexing"});
        std::string indexing = "ij";
        if (kwargs.contains(intern_key(indexing)))
          indexing = nb::cast<std::string>(kwargs[intern_key(indexing)]);
        if (indexing != "ij" && indexing != "xy")
          throw nb::value_error("meshgrid: indexing must be 'ij' or 'xy'");
        std::vector<tensor_wrapper> tensors {};
        if (args.size() == 0) {
          if (!kwargs.contains(intern_key(tensors)))
            throw nb::type_error("meshgrid() missing tensors");
          nb::handle tensors_h = kwargs[intern_key(tensors)];
          if (nb::isinstance<tensor_wrapper>(tensors_h))
            throw nb::type_error("meshgrid: expected sequence of Tensor, got single Tensor");
          if (!nb::isinstance<nb::sequence>(tensors_h))
            throw nb::type_error("meshgrid: 'tensors' must be a sequence of Tensor");
          auto seq = nb::cast<nb::sequence>(tensors_h);
          size_t len = nb::len(seq);
          tensors.reserve(len);
          for (auto &&handle : seq) {
            auto tensor = nb::cast<tensor_wrapper>(handle);
            if (!tensor) throw nb::value_error("meshgrid: encountered a null Tensor");
            tensors.emplace_back(tensor);
          }
        } else if (args.size() == 1 && nb::isinstance<nb::sequence>(args[0]) && !nb::isinstance<tensor_wrapper>(args[0])) {
          auto seq = nb::cast<nb::sequence>(args[0]);
          size_t n = nb::len(seq);
          tensors.reserve(n);
          for (auto &&handle : seq) {
            auto tensor = nb::cast<tensor_wrapper>(handle);
            if (!tensor) throw nb::value_error("meshgrid: encountered a null Tensor");
            tensors.emplace_back(tensor);
          }
        } else {
          tensors.reserve(args.size());
          for (auto &&handle : args) {
            auto tensor = nb::cast<tensor_wrapper>(handle);
            if (!tensor) throw nb::value_error("meshgrid: encountered a null Tensor");
            tensors.emplace_back(tensor);
          }
        }
        size_t nt = tensors.size();
        if (nt == 0)
          throw nb::value_error("meshgrid: expected at least one tensor");
        if (nt > MAG_MAX_DIMS)
          throw nb::value_error("meshgrid: too many tensors");
        std::vector<mag_tensor_t *> ptrs {};
        ptrs.reserve(nt);
        for (auto &tensor : tensors)
          ptrs.emplace_back(*tensor);
        std::vector<mag_tensor_t *> outs(nt, nullptr);
        mag_error_t err {};
        bool xy = indexing == "xy" && nt >= 2;
        if (xy) std::swap(ptrs[0], ptrs[1]);
        throw_if_error(mag_meshgrid(&err, outs.data(), ptrs.data(), nt), err);
        if (xy) std::swap(outs[0], outs[1]);
        nb::list ret {};
        for (auto *tensor : outs)
          ret.append(tensor_wrapper{tensor});
        return nb::tuple(ret);
      },
      "Create coordinate grids from 1D tensors. Supports Tensor.meshgrid(x, y), Tensor.meshgrid([x, y]), or Tensor.meshgrid(tensors=[x, y]). Kwargs: indexing='ij'."
    );
    cls.attr("rand_perm") = nb::cpp_function(
      [](mag_i64_t n, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("rand_perm", kwargs, {"dtype", "device", "requires_grad"});
        dtype_wrapper dt = kw_dtype_or(kwargs, dtype_wrapper{MAG_DTYPE_INT64});
        bool requires_grad = kw_requires_grad_or(kwargs, false);
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        mag_context_t *ctx = get_ctx();
        tensor_wrapper out = call_op(mag_rand_perm, ctx, dt.v, n, *device_id);
        maybe_set_requires_grad(ctx, *out, requires_grad);
        return out;
      },
      "Random permutation of [0, n). Kwargs: dtype, requires_grad."
    );
    cls.attr("load_image") = nb::cpp_function([](const std::string &path, nb::kwargs kwargs) -> tensor_wrapper {
        check_kwargs("load_image", kwargs, {"channels", "resize_to", "device"});
        std::string channels = "RGB";
        mag_u32_t rw = 0, rh = 0;
        if (kwargs.contains(intern_key(channels)))
          channels = nb::cast<std::string>(kwargs[intern_key(channels)]);
        std::transform(channels.begin(), channels.end(), channels.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (channels != "GRAY" && channels != "GRAY_ALPHA" && channels != "RGB" && channels != "RGBA") {
          std::ostringstream oss;
          oss << "Invalid channels: " << channels << ". Must be one of GRAY, GRAY_ALPHA, RGB, RGBA.";
          throw nb::value_error(oss.str().c_str());
        }
        if (kwargs.contains(intern_key(resize_to))) {
          nb::handle rt = kwargs[intern_key(resize_to)];
          auto t = nb::cast<nb::tuple>(rt);
          if (t.size() != 2) {
            std::ostringstream oss;
            oss << "resize_to must be (w, h), got tuple of size " << t.size();
            throw nb::value_error(oss.str().c_str());
          }
          rw = static_cast<mag_u32_t>(nb::cast<mag_i64_t>(t[0]));
          rh = static_cast<mag_u32_t>(nb::cast<mag_i64_t>(t[1]));
        }
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        mag_context_t *ctx = get_ctx();
        return call_op(mag_load_image, ctx, path.c_str(), channels.c_str(), rw, rh, *device_id);
      },
      "Load image from path. Kwargs: channels (e.g. 'RGB'), resize_to (w, h)."
    );
    cls.attr("load_audio") = nb::cpp_function([](const std::string &path, nb::kwargs kwargs) -> nb::tuple {
        for (auto [handle, _] : kwargs) {
          auto key = nb::cast<std::string>(handle);
          if (key != "device") {
            std::ostringstream oss;
            oss << "Unexpected keyword argument: " << key;
            throw nb::value_error(oss.str().c_str());
          }
        }
        std::optional<mag_device_id_t> device_id = kw_device_id_or_default(kwargs);
        if (!device_id) throw std::runtime_error {"Invalid device id"};
        mag_context_t *ctx = get_ctx();
        mag_u32_t sample_rate = 0;
        tensor_wrapper out = call_op(mag_load_audio, ctx, path.c_str(), &sample_rate, *device_id);
        return nb::make_tuple(out, sample_rate);
      },
      "Load audio from path. Kwargs: device. "
      "Returns (audio, sample_rate), where audio is float32 with shape (C, T)."
    );
    cls.def(
     "strided_view", [](const tensor_wrapper &base, nb::handle shape_h, nb::handle strides_h, nb::kwargs kwargs) -> tensor_wrapper {
       check_kwargs("strided_view", kwargs, {"offset", "storage_offset"});
       auto shape_seq = nb::cast<nb::sequence>(shape_h);
       auto strides_seq = nb::cast<nb::sequence>(strides_h);
       if (nb::len(shape_seq) != nb::len(strides_seq))
         throw nb::value_error("shape and strides length mismatch");
       fixed_dim_vec shape, strides;
       for (auto &&h : shape_seq) shape.emplace_back(nb::cast<mag_i64_t>(h));
       for (auto &&h : strides_seq) strides.emplace_back(nb::cast<mag_i64_t>(h));
       validate_shape(shape);
       mag_i64_t offset = 0;
       if (kwargs.contains(intern_key(offset)))
         offset = nb::cast<mag_i64_t>(kwargs[intern_key(offset)]);
       if (kwargs.contains(intern_key(storage_offset)))
         offset = nb::cast<mag_i64_t>(kwargs[intern_key(storage_offset)]);
       mag_context_t *ctx = get_ctx();
       return call_op(mag_strided_view, ctx, *base, static_cast<mag_i64_t>(shape.size()), shape.data(), strides.data(), offset);
     },
     "View of base with given shape and strides. Kwargs: offset/storage_offset."
   );
    cls.def_static("hann_window", &simple_window<mag_hann_window>,
      "n"_a, "periodic"_a = true, nb::kw_only(), "dtype"_a = nb::none(), "device"_a = nb::none(), "requires_grad"_a = false,
      "1-D Hann window of length n. periodic=True for spectral analysis, False for a symmetric filter window.");
    cls.def_static("hamming_window", [](mag_i64_t n, bool periodic, mag_f64_t alpha, mag_f64_t beta, const std::optional<dtype_wrapper> &dtype, const std::optional<std::string> &device, bool requires_grad) -> tensor_wrapper {
      auto [dt, dev] = resolve_window_opts(dtype, device);
      mag_context_t *ctx = get_ctx();
      tensor_wrapper out = call_op(mag_hamming_window, ctx, dt, n, periodic, alpha, beta, dev);
      maybe_set_requires_grad(ctx, *out, requires_grad);
      return out;
    }, "n"_a, "periodic"_a = true, "alpha"_a = 0.54, "beta"_a = 0.46, nb::kw_only(), "dtype"_a = nb::none(), "device"_a = nb::none(), "requires_grad"_a = false,
    "1-D generalized Hamming window alpha - beta*cos(2*pi*t/N) of length n. periodic=True for spectral analysis, False for a symmetric filter window.");
    cls.def_static("blackman_window", &simple_window<mag_blackman_window>,
      "n"_a, "periodic"_a = true, nb::kw_only(), "dtype"_a = nb::none(), "device"_a = nb::none(), "requires_grad"_a = false,
      "1-D Blackman window of length n. periodic=True for spectral analysis, False for a symmetric filter window.");
    cls.def_static("bartlett_window", &simple_window<mag_bartlett_window>,
      "n"_a, "periodic"_a = true, nb::kw_only(), "dtype"_a = nb::none(), "device"_a = nb::none(), "requires_grad"_a = false,
      "1-D Bartlett (triangular) window of length n. periodic=True for spectral analysis, False for a symmetric filter window.");
    cls.def_static("kaiser_window", [](mag_i64_t n, mag_f64_t beta, bool periodic, const std::optional<dtype_wrapper> &dtype, const std::optional<std::string> &device, bool requires_grad) -> tensor_wrapper {
      auto [dt, dev] = resolve_window_opts(dtype, device);
      mag_context_t *ctx = get_ctx();
      tensor_wrapper out = call_op(mag_kaiser_window, ctx, dt, n, beta, periodic, dev);
      maybe_set_requires_grad(ctx, *out, requires_grad);
      return out;
    }, "n"_a, "beta"_a = 12.0, "periodic"_a = true, nb::kw_only(), "dtype"_a = nb::none(), "device"_a = nb::none(), "requires_grad"_a = false,
    "1-D Kaiser window of length n with shape parameter beta.");
  }
}
