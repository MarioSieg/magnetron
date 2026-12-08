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
#include "core/mag_tensor.h"

namespace mag::bindings {
  template <typename T>
  [[nodiscard]] static nb::object ndarray_to_obj(nb::ndarray<nb::numpy, T> &&arr) { return nb::cast(std::move(arr)); }


  [[nodiscard]] static nb::object ndarray_f32(void *base, mag_i64_t rank, const fixed_dim_vec &shape, const fixed_dim_vec &strides, const nb::object &owner) {
    if (!rank) return ndarray_to_obj(nb::ndarray<nb::numpy, mag_f32_t>(base, {}, owner, {}, nb::dtype<mag_f32_t>()));
    auto np_shape = shape.to_vec<size_t>();
    auto np_strides = strides.to_vec<mag_i64_t>();
    return ndarray_to_obj(nb::ndarray<nb::numpy, mag_f32_t>(base, static_cast<size_t>(rank), np_shape.data(), owner, np_strides.data(), nb::dtype<mag_f32_t>()));
  }

  [[nodiscard]] static nb::object ndarray_f16(void *base, mag_i64_t rank, const fixed_dim_vec &shape, const fixed_dim_vec &strides, const nb::object &owner) {
    if (!rank) return ndarray_to_obj(nb::ndarray<nb::numpy, mag_float16_t>(base, {}, owner, {}, nb::dtype<mag_float16_t>()));
    auto np_shape = shape.to_vec<size_t>();
    auto np_strides = strides.to_vec<mag_i64_t>();
    return ndarray_to_obj(nb::ndarray<nb::numpy, mag_float16_t>(base, static_cast<size_t>(rank), np_shape.data(), owner, np_strides.data(), nb::dtype<mag_float16_t>()));
  }

  [[nodiscard]] static nb::object ndarray_bf16(void *base, mag_i64_t rank, const fixed_dim_vec &shape, const fixed_dim_vec &strides, const nb::object &owner) {
    if (!rank) return ndarray_to_obj(nb::ndarray<nb::numpy, mag_bfloat16_t>(base, {}, owner, {}, nb::dtype<mag_bfloat16_t>()));
    auto np_shape = shape.to_vec<size_t>();
    auto np_strides = strides.to_vec<mag_i64_t>();
    return ndarray_to_obj(nb::ndarray<nb::numpy, mag_bfloat16_t>(base, static_cast<size_t>(rank), np_shape.data(), owner, np_strides.data(), nb::dtype<mag_bfloat16_t>()));
  }

  template <typename T>
  [[nodiscard]] static nb::object ndarray_int(void *base, mag_i64_t rank, const fixed_dim_vec &shape, const fixed_dim_vec &strides, const nb::object &owner) {
    if (!rank) return ndarray_to_obj(nb::ndarray<nb::numpy, T>(static_cast<T *>(base), {}, owner, {}, nb::dtype<T>()));
    auto np_shape = shape.to_vec<size_t>();
    auto np_strides = strides.to_vec<mag_i64_t>();
    return ndarray_to_obj(nb::ndarray<nb::numpy, T>(static_cast<T *>(base), static_cast<size_t>(rank), np_shape.data(), owner, np_strides.data(), nb::dtype<T>()));
  }

  [[nodiscard]] static nb::object ndarray_bool(void *base, mag_i64_t rank, const fixed_dim_vec &shape, const fixed_dim_vec &strides, const nb::object &owner) {
    if (!rank) return ndarray_to_obj(nb::ndarray<nb::numpy, mag_u8_t>(base, {}, owner, {}, nb::dtype<bool>()));
    auto np_shape = shape.to_vec<size_t>();
    auto np_strides = strides.to_vec<mag_i64_t>();
    return ndarray_to_obj(nb::ndarray<nb::numpy, mag_u8_t>(base, static_cast<size_t>(rank), np_shape.data(), owner, np_strides.data(), nb::dtype<bool>()));
  }

  static void expose_raw_storage_mem(const tensor_wrapper &self) {
    mag_error_t err {};
    if (mag_tensor_is_host(*self)) throw_if_error(invoke_no_gil([&] { return mag_tensor_mark_host_aliased(&err, *self); }), err);
    else throw_if_error(invoke_no_gil([&] { return mag_tensor_sync(&err, *self); }), err);
  }

  [[nodiscard]] static nb::object tensor_from_numpy(const tensor_wrapper &self) {
    mag_error_t err {};
    mag_device_id_t cpu = mag_device(CPU, 0);
    mag_tensor_t *tensor = *self;
    tensor_wrapper host {};
    if (!mag_device_id_eq(mag_tensor_device_id(tensor), cpu)) {
      mag_tensor_t *host_ptr = nullptr;
      throw_if_error(mag_transfer(&err, &host_ptr, tensor, cpu), err);
      host = tensor_wrapper{host_ptr};
      tensor = host_ptr;
    }
    throw_if_error(invoke_no_gil([&] { return mag_tensor_mark_host_aliased(&err, tensor); }), err); /* The ndarray shares the storage */
    mag_i64_t rank = mag_tensor_rank(tensor);
    const mag_i64_t *p_shape = mag_tensor_shape_ptr(tensor);
    const mag_i64_t *p_strides = mag_tensor_strides_ptr(tensor);
    void *base = reinterpret_cast<void *>(mag_tensor_data_ptr(tensor));
    fixed_dim_vec shape(static_cast<size_t>(std::max<mag_i64_t>(0, rank)));
    fixed_dim_vec strides(static_cast<size_t>(std::max<mag_i64_t>(0, rank)));
    for (size_t i=0; i < static_cast<size_t>(rank); ++i) {
      shape[i] = static_cast<size_t>(p_shape[i]);
      strides[i] = p_strides[i];
    }
    mag_dtype_t dtype = mag_tensor_type(tensor);
    nb::object owner = *host ? nb::cast(host) : nb::cast(self);
    switch (dtype) {
      /* MAG_DTYPE_FLOAT64 not yet in magnetron; float64 arrays rejected below */
      case MAG_DTYPE_FLOAT32: return ndarray_f32(base, rank, shape, strides, owner);
      case MAG_DTYPE_FLOAT16: return ndarray_f16(base, rank, shape, strides, owner);
      case MAG_DTYPE_BFLOAT16: return ndarray_bf16(base, rank, shape, strides, owner);
      case MAG_DTYPE_BOOLEAN: return ndarray_bool(base, rank, shape, strides, owner);
      case MAG_DTYPE_UINT8: return ndarray_int<mag_u8_t>(base, rank, shape, strides, owner);
      case MAG_DTYPE_INT8: return ndarray_int<mag_i8_t>(base, rank, shape, strides, owner);
      case MAG_DTYPE_UINT16: return ndarray_int<mag_u16_t>(base, rank, shape, strides, owner);
      case MAG_DTYPE_INT16: return ndarray_int<mag_i16_t>(base, rank, shape, strides, owner);
      case MAG_DTYPE_UINT32: return ndarray_int<mag_u32_t>(base, rank, shape, strides, owner);
      case MAG_DTYPE_INT32: return ndarray_int<mag_i32_t>(base, rank, shape, strides, owner);
      case MAG_DTYPE_UINT64: return ndarray_int<mag_u64_t>(base, rank, shape, strides, owner);
      case MAG_DTYPE_INT64: return ndarray_int<mag_i64_t>(base, rank, shape, strides, owner);
      default: throw nb::type_error("Tensor.numpy(): unsupported dtype");
    }
  }

  template <typename T, typename PT>
  [[nodiscard]] static nb::object build_list_recursive(
    const T *data,
    const mag_i64_t *shape,
    const mag_i64_t *strides,
    mag_i64_t rank,
    mag_i64_t offset,
    mag_i64_t dim
  ) {
    if (dim == rank) return PT(data[offset]);
    mag_i64_t size = shape[dim];
    PyObject *raw = PyList_New(size); // We use the raw Python API to preallocate the list's capacity
    if (!raw) throw std::runtime_error {"Failed to allocate list for tolist()"};
    for (mag_i64_t i=0; i < size; ++i) {
      nb::object item = build_list_recursive<T, PT>(
        data,
        shape,
        strides,
        rank,
        offset + i*strides[dim],
        dim + 1
      );
      PyList_SET_ITEM(raw, i, item.release().ptr());
    }
    return nb::steal<nb::object>(raw);
  }

  static void init_tensor_class_base(nb::class_<tensor_wrapper> &cls) {
    cls
    .def_prop_ro("rank", [](const tensor_wrapper &self) -> mag_i64_t {
      return mag_tensor_rank(*self);
    }, "Number of dimensions.")
    .def_prop_ro("numel", [](const tensor_wrapper &self) -> mag_i64_t {
       return mag_tensor_numel(*self);
    }, "Total number of elements.")
    .def_prop_ro("numbytes", [](const tensor_wrapper &self) -> size_t {
       return mag_tensor_numbytes(*self);
    }, "Bytes this tensor spans: numel * itemsize. For a view this is less than storage_numbytes.")
    .def_prop_ro("storage_numbytes", [](const tensor_wrapper &self) -> size_t {
       return mag_tensor_storage_numbytes(*self);
    }, "Bytes of the whole storage buffer behind this tensor, which a view shares with its base.")
    .def_prop_ro("dtype", [](const tensor_wrapper &self) -> dtype_wrapper {
      return dtype_wrapper{ mag_tensor_type(*self) };
    }, "Data type of the tensor (e.g. float32, int64).")
    .def_prop_ro("is_transposed", [](const tensor_wrapper &self) -> bool {
       return mag_tensor_is_transposed(*self);
    }, "True if this tensor is a transpose of another.")
    .def_prop_ro("is_permuted", [](const tensor_wrapper &self) -> bool {
       return mag_tensor_is_permuted(*self);
    }, "True if dimensions have been permuted.")
    .def_prop_ro("is_view", [](const tensor_wrapper &self) -> bool {
       return mag_tensor_is_view(*self);
    }, "True if this tensor shares storage with another.")
    .def_prop_ro("view_base", [](const tensor_wrapper &self) -> nb::object {
      mag_tensor_t *base = mag_tensor_view_base(*self);
      if (!base) return nb::none();
      return nb::cast(tensor_wrapper {base});
    }, "Base tensor this view was derived from, or None if this tensor is not a view.")
    .def_prop_ro("is_host", [](const tensor_wrapper &self) -> bool {
       return mag_tensor_is_host(*self);
    }, "True if this tensor lives on the CPU (host) machine.")
    .def_prop_ro("is_contiguous", [](const tensor_wrapper &self) -> bool {
       return mag_tensor_is_contiguous(*self);
    }, "True if elements are stored in contiguous memory order.")
    .def_prop_ro("shape",
    [](const tensor_wrapper &self) -> nb::tuple {
      return tuple_from_i64_span(mag_tensor_shape_ptr(*self), mag_tensor_rank(*self));
    }, "Tuple of dimension sizes.")
    .def_prop_ro("strides",
    [](const tensor_wrapper &self) -> nb::tuple {
      return tuple_from_i64_span(mag_tensor_strides_ptr(*self), mag_tensor_rank(*self));
    }, "Tuple of strides (in elements) per dimension.")
    .def_prop_ro("device", [](const tensor_wrapper &self) -> std::string {
      auto id = mag_tensor_device_id(*self);
      char fmt[32] = {0};
      mag_device_id_to_str(id, &fmt);
      return fmt;
    }, "Device where the tensor is stored (e.g. 'cpu', 'cuda:0').")
    .def_prop_ro("data_ptr", [](const tensor_wrapper &self) -> uintptr_t {
      expose_raw_storage_mem(self);
      return mag_tensor_data_ptr(*self);
    }, "Raw pointer to the first element (read-only). Awaits pending async work.")
    .def_prop_ro("data_ptr_mut", [](const tensor_wrapper &self) -> uintptr_t {
      if (!mag_tensor_is_writable(*self)) throw std::runtime_error {"tensor memory is read-only"};
      expose_raw_storage_mem(self);
      return mag_tensor_data_ptr_mut(*self);
    }, "Raw pointer to the first element (mutable). Awaits pending async work.")
    .def_prop_ro("data_storage_ptr", [](const tensor_wrapper &self) -> uintptr_t {
      expose_raw_storage_mem(self);
       return mag_tensor_data_storage_ptr(*self);
    }, "Pointer to the underlying storage block. Awaits pending async work.")
    .def_prop_ro("data_storage_ptr_mut", [](const tensor_wrapper &self) -> uintptr_t {
      if (!mag_tensor_is_writable(*self)) throw std::runtime_error {"tensor memory is read-only"};
      expose_raw_storage_mem(self);
       return mag_tensor_data_storage_ptr_mut(*self);
    }, "Mutable pointer to the underlying storage block. Awaits pending async work.")
    .def("sync", [](const tensor_wrapper &self) -> const tensor_wrapper & {
       mag_error_t err {};
       throw_if_error(invoke_no_gil([&] { return mag_tensor_sync(&err, *self); }), err);
       return self;
     }, nb::rv_policy::reference_internal, "Wait for all pending async work on this tensor to complete.")
    .def("can_broadcast", [](const tensor_wrapper &self, const tensor_wrapper &rhs) -> bool {
       return mag_tensor_can_broadcast(*self, *rhs);
    }, "rhs"_a, "Return True if this tensor can broadcast with rhs.")
    .def_prop_rw("requires_grad", [](const tensor_wrapper &self) -> bool {
      return mag_tensor_requires_grad(*self);
    }, [](const tensor_wrapper &self, bool req) {
      mag_error_t err {};
      throw_if_error(mag_tensor_set_requires_grad(&err, *self, req), err);
    }, "If True, gradients are recorded for autodiff.")
   .def_prop_rw("grad", [](const tensor_wrapper &self) -> nb::object {
        mag_tensor_t *grad = mag_tensor_grad(*self);
        if (!grad) return nb::none();
        return nb::cast(tensor_wrapper {grad});
      }, [](tensor_wrapper &self, nb::handle value) -> void {
        mag_error_t err {};
        if (value.is_none()) {
          throw_if_error(mag_tensor_set_grad(&err, *self, nullptr), err);
          return;
        }
        auto grad = nb::cast<tensor_wrapper>(value);
        throw_if_error(mag_tensor_set_grad(&err, *self, *grad), err);
      },
      "Gradient accumulated for this tensor."
    )
    .def("backward", [](const tensor_wrapper &self) -> void {
      mag_error_t err {};
      throw_if_error(mag_tensor_backward(&err, *self), err);
    }, "Compute gradients for all tensors that contributed to this one.")
    .def("retain_grad", [](const tensor_wrapper &self) -> void {
      mag_error_t err {};
      throw_if_error(mag_tensor_retain_grad(&err, *self), err);
    }, "Keep the gradient of this non-leaf tensor after backward().")
    .def_prop_ro("is_leaf", [](const tensor_wrapper &self) -> bool { return mag_tensor_is_leaf(*self); })
    .def("zero_grad", [](const tensor_wrapper &self) -> void {
      mag_error_t err {};
      throw_if_error(mag_tensor_zero_grad(&err, *self), err);
    }, "Set stored gradient to zero.")
    .def("_replace", [](tensor_wrapper *self, const tensor_wrapper &other) -> void {
      self->replace_shared(other);
    }, "other"_a, "Replace this tensor's storage with another.")
    .def("item", [](const tensor_wrapper &self) -> nb::object {
      if (mag_tensor_numel(*self) != 1)
        throw nb::value_error("Tensor must have exactly one element to retrieve an item");
      mag_scalar_t s {};
      mag_error_t err {};
      throw_if_error(invoke_no_gil([&] { return mag_tensor_item(&err, *self, &s); }), err); /* May wait for the device */
      if (mag_scalar_is_float64(s)) return nb::float_(mag_scalar_as_float64(s));
      if (mag_scalar_is_int64(s)) return nb::int_(mag_scalar_as_int64(s));
      if (mag_scalar_is_uint64(s)) {
        mag_u64_t v = mag_scalar_as_uint64(s);
        if (mag_tensor_type(*self) == MAG_DTYPE_BOOLEAN)
          return nb::bool_{v != 0};
        return nb::int_{v};
      }
      throw nb::type_error("Unsupported scalar type for item()");
    }, "Return the value of a single-element tensor as a Python scalar.")
    .def("detach", [](const tensor_wrapper &self) -> tensor_wrapper {
      mag_error_t err {};
      mag_tensor_t *result = nullptr;
      throw_if_error(mag_detach(&err, &result, *self), err);
      return tensor_wrapper{result};
    }, "Return a new tensor detached from the autodiff graph.")
    .def("tolist", [](const tensor_wrapper &self) -> nb::object {
      if (!mag_tensor_numel(*self)) {
        const mag_i64_t *shape = mag_tensor_shape_ptr(*self);
        mag_i64_t rank = mag_tensor_rank(*self);
        auto build = [&](auto &&self_fn, mag_i64_t d) -> nb::list {
          nb::list l {};
          if (shape[d] == 0 || d+1 >= rank) return l;
          for (mag_i64_t i=0; i < shape[d]; ++i) l.append(self_fn(self_fn, d+1));
          return l;
        };
        return build(build, 0);
      }
      mag_error_t err {};
      mag_tensor_t *host = nullptr;
      throw_if_error(mag_transfer(&err, &host, *self, mag_device(CPU, 0)), err);
      on_scope_exit defer_host {[host] { mag_tensor_decref(host); }};
      mag_tensor_t *tensor = host;
      enum class CastedTypeFamily { F64, I64, U64, Bool };
      CastedTypeFamily casted_type {};
      mag_tensor_t *contig = nullptr;
      {
        mag_tensor_t *casted = nullptr;
        if (mag_tensor_is_floating_point_typed(tensor)) {
          throw_if_error(mag_cast(&err, &casted, tensor, MAG_DTYPE_FLOAT32), err);
          casted_type = CastedTypeFamily::F64;
        } else if (mag_tensor_is_signed_integer_typed(tensor)) {
          throw_if_error(mag_cast(&err, &casted, tensor, MAG_DTYPE_INT64), err);
          casted_type = CastedTypeFamily::I64;
        } else if (mag_tensor_is_unsigned_integer_typed(tensor)) {
          throw_if_error(mag_cast(&err, &casted, tensor, MAG_DTYPE_UINT64), err);
          casted_type = CastedTypeFamily::U64;
        } else if (mag_tensor_type(tensor) == MAG_DTYPE_BOOLEAN) {
          throw_if_error(mag_cast(&err, &casted, tensor, MAG_DTYPE_UINT8), err);
          casted_type = CastedTypeFamily::Bool;
        } else {
          throw nb::type_error("Unsupported dtype for tolist()");
        }
        on_scope_exit defer_decref {[casted] { mag_tensor_decref(casted); }};
        throw_if_error(mag_contiguous(&err, &contig, casted), err);
      }
      on_scope_exit defer_decref2 {[contig] { mag_tensor_decref(contig); }};
      throw_if_error(invoke_no_gil([&] { return mag_tensor_sync(&err, contig); }), err);
      const auto *ptr = reinterpret_cast<const void *>(mag_tensor_data_ptr(contig));
      mag_i64_t rank = mag_tensor_rank(contig);
      if (rank == 0) {
        switch (casted_type) {
          case CastedTypeFamily::F64: return nb::float_{*static_cast<const mag_f32_t *>(ptr)};
          case CastedTypeFamily::I64: return nb::int_{*static_cast<const mag_i64_t *>(ptr)};
          case CastedTypeFamily::U64: return nb::int_{*static_cast<const mag_u64_t *>(ptr)};
          case CastedTypeFamily::Bool: return nb::bool_{static_cast<bool>(*static_cast<const mag_u8_t *>(ptr))};
          default: throw nb::value_error("Unsupported dtype for tolist()");
        }
      }
      const mag_i64_t *shape = mag_tensor_shape_ptr(contig);
      fixed_dim_vec strides(rank);
      strides[rank-1] = 1;
      for (mag_i64_t i=rank-2; i >= 0; --i) // RowMaj strides
        strides[i] = strides[i+1]*shape[i+1];
      nb::object result {};
      switch (casted_type) {
        case CastedTypeFamily::F64: result = build_list_recursive<mag_f32_t, nb::float_>(static_cast<const mag_f32_t *>(ptr), shape, strides.data(), rank, 0, 0); break;
        case CastedTypeFamily::I64: result = build_list_recursive<mag_i64_t, nb::int_>(static_cast<const mag_i64_t *>(ptr), shape, strides.data(), rank, 0, 0); break;
        case CastedTypeFamily::U64: result = build_list_recursive<mag_u64_t, nb::int_>(static_cast<const mag_u64_t *>(ptr), shape, strides.data(), rank, 0, 0); break;
        case CastedTypeFamily::Bool: result = build_list_recursive<mag_u8_t, nb::bool_>(static_cast<const mag_u8_t *>(ptr), shape, strides.data(), rank, 0, 0); break;
        default: throw nb::value_error("Unsupported dtype for tolist()");
      }
      return result;
    }, "Convert tensor to a nested Python list.")
    .def("tobytes", [](const tensor_wrapper &self) -> nb::bytes {
      mag_error_t err {};
      mag_tensor_t *host = nullptr;
      throw_if_error(mag_transfer(&err, &host, *self, mag_device(CPU, 0)), err);
      on_scope_exit defer_host {[host] { mag_tensor_decref(host); }};
      mag_tensor_t *contig = nullptr;
      throw_if_error(mag_contiguous(&err, &contig, host), err);
      on_scope_exit defer_contig {[contig] { mag_tensor_decref(contig); }};
      throw_if_error(invoke_no_gil([&] { return mag_tensor_sync(&err, contig); }), err);
      const auto *p = reinterpret_cast<const char *>(mag_tensor_data_ptr(contig));
      return nb::bytes{p, mag_tensor_numbytes(contig)};
    },  "Copy the raw element bytes out, in row major and in this tensor's dtype.")
    .def("save_image", [](const tensor_wrapper &self, const std::string &file_name) -> void {
      mag_error_t err {};
      throw_if_error(mag_save_image(&err, *self, file_name.c_str()), err);
    })
    .def("save_audio", [](const tensor_wrapper &self, const std::string &path, mag_u32_t sample_rate) -> void {
      mag_error_t err {};
      throw_if_error(mag_save_audio(&err, *self, path.c_str(), sample_rate), err);
    })
    .def("numpy", [](const tensor_wrapper &self) {
      return tensor_from_numpy(self);
    }, "Return a NumPy ndarray sharing CPU storage when possible. Non-CPU tensors are copied to the host first.")
    .def("visualize_backprop_graph", [](const tensor_wrapper &self, const std::string &graphviz_dot_file_name) -> void {
      mag_error_t err {};
      throw_if_error(mag_tensor_visualize_backprop_graph(&err, *self, graphviz_dot_file_name.c_str()), err);
    });
  }

  extern void init_tensor_special_methods(nb::class_<tensor_wrapper> &cls);
  extern void init_tensor_class_factories(nb::class_<tensor_wrapper> &cls);
  extern void init_tensor_class_operators(nb::class_<tensor_wrapper> &cls);

  void init_bindings_tensor(nb::module_ &m) {
    auto cls = nb::class_<tensor_wrapper>{m, "Tensor",
      "A multi-dimensional array with for automatic differentiation. "
      "Supports CPU, CUDA and custom backends, dtypes, and in-place or out-of-place ops."
    };
    init_tensor_class_base(cls);
    init_tensor_special_methods(cls);
    init_tensor_class_factories(cls);
    init_tensor_class_operators(cls);
  }
}
