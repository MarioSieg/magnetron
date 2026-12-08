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

#include <atomic>
#include <mutex>

#include <core/mag_context.h>

namespace mag::bindings {
  static std::once_flag g_ctx_once;
  static std::atomic<mag_context_t*> g_ctx = nullptr;
  static std::atomic<bool> g_ctx_shutdown_pending = false;

  mag_context_t *get_ctx() {
    std::call_once(g_ctx_once, [] {
      mag_context_t *ctx = nullptr;
      mag_error_t err {};
      throw_if_error(mag_ctx_create(&err, &ctx), err);
      g_ctx.store(ctx, std::memory_order_release);
    });
    return g_ctx.load(std::memory_order_acquire);
  }

  std::string get_default_device() {
    char buf[32];
    mag_device_id_to_str(mag_ctx_default_device(get_ctx()), &buf);
    return std::string {buf};
  }

  static bool ctx_is_idle(mag_context_t *ctx) noexcept {
    return !mag_ctx_tensors_alive(ctx);
  }

  static void destroy_ctx_now(mag_context_t *ctx) noexcept {
    if (!g_ctx.compare_exchange_strong(ctx, nullptr, std::memory_order_acq_rel)) return;
    g_ctx_shutdown_pending.store(false, std::memory_order_release);
    mag_ctx_destroy(ctx, false);
  }

  static void destroy_ctx(void *) noexcept {
    auto *ctx = g_ctx.load(std::memory_order_acquire);
    if (!ctx) return;
    g_ctx_shutdown_pending.store(true, std::memory_order_release);
    if (ctx_is_idle(ctx)) destroy_ctx_now(ctx);
  }

  void release_ctx_if_pending() noexcept {
    if (!g_ctx_shutdown_pending.load(std::memory_order_acquire)) return;
    auto *ctx = g_ctx.load(std::memory_order_acquire);
    if (ctx && ctx_is_idle(ctx)) destroy_ctx_now(ctx);
  }

  static void destroy_ctx_at_exit() noexcept {
    auto *ctx = g_ctx.exchange(nullptr, std::memory_order_acq_rel);
    if (!ctx) return;
    g_ctx_shutdown_pending.store(false, std::memory_order_release);
    mag_ctx_destroy(ctx, true);
  }

  void init_bindings_context(nb::module_ &m) {
    m.attr("_ctx_guard") = nb::capsule {reinterpret_cast<const void *>(1), &destroy_ctx};
    if (Py_AtExit(&destroy_ctx_at_exit) != 0)
      PyErr_WarnEx(PyExc_RuntimeWarning, "magnetron: could not register context shutdown handler", 1);
    m.def("sync", [](const std::optional<std::string>& device) -> void {
      mag_error_t err {};
      if (!device) {
        throw_if_error(invoke_no_gil([&]() -> mag_status_t { return mag_ctx_sync(&err, get_ctx()); }), err);
        return;
      }
      std::optional<mag_device_id_t> dvc_id = resolve_device_id_str(*device);
      if (!dvc_id) throw std::invalid_argument {"Invalid device id: '" + *device + "'"};
      throw_if_error(invoke_no_gil([&]() -> mag_status_t { return mag_device_sync(&err, get_ctx(), *dvc_id); }), err);
    }, "device"_a = nb::none(),
    "Block until all pending work in async device queues is completed and the queues are drained. Async errors are reported here."
    );

    auto context = m.def_submodule(
      "context",
      "Global runtime controls (errors, RNG, CPU info, backend, etc.)."
    );
    context.def("start_grad_recorder", []() -> void {
      mag_ctx_grad_recorder_start(get_ctx());
    }, "Start recording ops for autodiff.");
    context.def("stop_grad_recorder", []() -> void {
      mag_ctx_grad_recorder_stop(get_ctx());
    }, "Stop recording ops for autodiff.");
    context.def("is_grad_recording", []() -> bool {
      return mag_ctx_grad_recorder_is_running(get_ctx());
    }, "True if gradient recording is active.");
    context.def("manual_seed", [](mag_u64_t seed) -> void {
      mag_ctx_manual_seed(get_ctx(), seed);
    }, "seed"_a, "Set RNG seed for reproducibility.");
    context.def("is_device_available", [](const std::string &device) -> bool {
      std::optional<mag_device_id_t> device_id = resolve_device_id_str(std::string {device});
      if (!device_id) return false;
      return mag_ctx_is_device_available(get_ctx(), *device_id);
    });
    context.def("get_default_device", []() -> std::string {
      return get_default_device();
    }, "Get the default device string, with the ordinal resolved for backends that have one (e.g., 'cpu', 'cuda:1').");
    context.def("set_default_device", [](const std::string &device) -> void {
      std::optional<mag_device_id_t> device_id = resolve_device_id_str(device);
      if (!device_id) throw std::invalid_argument {"Invalid device id: '" + device + "'"};
      mag_error_t err {};
      throw_if_error(mag_ctx_set_default_device(&err, get_ctx(), *device_id), err);
    }, "device"_a, "Set the default device (e.g., 'cpu', 'cuda', 'cuda:1'). A backend without an ordinal selects its best device.");
    context.def("best_device", [](const std::string &backend) -> std::string {
      std::optional<mag_device_id_t> device_id = parse_device_id_str(backend);
      if (!device_id) throw std::invalid_argument {"Invalid backend: '" + backend + "'"};
      mag_device_id_t best {};
      mag_error_t err {};
      throw_if_error(mag_ctx_best_device(&err, get_ctx(), device_id->type, &best), err);
      char buf[32];
      mag_device_id_to_str(best, &buf);
      return std::string {buf};
    }, "backend"_a, "Fastest device of a backend, ranked by peak compute and memory bandwidth (e.g. best_device('cuda') -> 'cuda:1').");
    context.def("get_default_dtype", []() -> dtype_wrapper {
      return dtype_wrapper{mag_ctx_default_dtype(get_ctx())};
    });
    context.def("set_default_dtype", [](const dtype_wrapper &dtype) -> void {
      if (!mag_ctx_set_default_dtype(get_ctx(), *dtype))
        throw std::logic_error {"Only floating-point types are supported as the default type"};
    });
  }
}
