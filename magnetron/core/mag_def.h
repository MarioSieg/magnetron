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

#ifndef MAG_DEF_H
#define MAG_DEF_H

#include <inttypes.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <math.h>

#include <magnetron/magnetron.h>

#if defined(__GLIBC__) || defined(__GNU_LIBRARY__) || defined(__ANDROID__)
#include <endian.h>
#elif defined(__APPLE__) && defined(__MACH__)
#include <machine/endian.h>
#elif defined(BSD) || defined(_SYSTYPE_BSD)
#if defined(__OpenBSD__)
#include <machine/endian.h>
#else
#include <sys/endian.h>
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(NDEBUG) || !NDEBUG
#define MAG_DEBUG
#endif


/* Type aliases for magnetron, these simplify kernel X macros by having an unified naming scheme unlike C builtin types*/

/* UGROUP 1 (Integer Hierarchy) */
typedef uint8_t  mag_u8_t;
typedef uint16_t mag_u16_t;
typedef uint32_t mag_u32_t;
typedef uint64_t mag_u64_t;
#define MAG_U8_MIN 0
#define MAG_U8_MAX UINT8_MAX
#define MAG_U16_MIN 0
#define MAG_U16_MAX UINT16_MAX
#define MAG_U32_MIN 0
#define MAG_U32_MAX UINT32_MAX
#define MAG_U64_MIN 0
#define MAG_U64_MAX UINT64_MAX

/* SGROUP 1 (Integer Hierarchy) */
typedef int8_t  mag_i8_t;
typedef int16_t mag_i16_t;
typedef int32_t mag_i32_t;
typedef int64_t mag_i64_t;
#define MAG_I8_MIN INT8_MIN
#define MAG_I8_MAX INT8_MAX
#define MAG_I16_MIN INT16_MIN
#define MAG_I16_MAX INT16_MAX
#define MAG_I32_MIN INT32_MIN
#define MAG_I32_MAX INT32_MAX
#define MAG_I64_MIN INT64_MIN
#define MAG_I64_MAX INT64_MAX

/* FGROUP 1 (IEEE 754 Binary */
typedef float  mag_f32_t;
typedef double mag_f64_t;
#define MAG_F32_MIN FLT_MIN
#define MAG_F32_MAX FLT_MAX
#define MAG_F64_MIN DBL_MIN
#define MAG_F64_MAX DBL_MAX

#define MAG_SEP ,
#define MAG_MAX_CPU_TOPO_DEPTH 2
#define MAG_MAX_CPU_CACHE_DEPTH 10

/* Allows compiling code for host and cuda */
#if defined(__CUDA_ARCH__) && !defined(MAG_CUDA_DEVICE)
#define MAG_CUDA_DEVICE __device__
#else
#define MAG_CUDA_DEVICE
#endif

#ifdef __cplusplus
#define restrict __restrict__
#endif

/* Compiler specific macros and utils for GCC and CLang. */
#if defined(__GNUC__) || defined(__clang__)

#define MAG_NORET __attribute__((noreturn))
#define mag_alignas(x) __attribute__((aligned(x)))
#define MAG_AINLINE inline __attribute__((always_inline))
#define MAG_NOINLINE __attribute__((noinline))
#define MAG_HOTPROC __attribute__((hot))
#define MAG_COLDPROC __attribute__((cold))
#define MAG_PACKED __attribute__((packed))
#define MAG_FALLTHROUGH __attribute__((fallthrough))
#define MAG_UNUSED __attribute__((unused))
#ifdef __clang__
#define MAG_IVDEP _Pragma("clang loop vectorize(assume_safety)")
#else
#define MAG_IVDEP _Pragma("GCC ivdep")
#endif
#define MAG_UNROLL(n) _Pragma(MAG_STRINGIZE(GCC unroll n))
#define MAG_THREAD_LOCAL __thread
#define mag_likely(x) __builtin_expect(!!(x), 1)
#define mag_unlikely(x) __builtin_expect(!!(x), 0)
#define mag_ffs(x) ((mag_u32_t)__builtin_ctz(x))
#define mag_fls(x) ((mag_u32_t)(__builtin_clz(x)^31))
#define mag_ffs64(x) ((mag_u32_t)__builtin_ctzll(x))
#define mag_fls64(x) ((mag_u32_t)(__builtin_clzll(x)^63))
#define mag_printf_fmt(str, idx) __attribute__((format(printf, str, idx)))

/* Memory order for atomic operations. */
typedef enum mag_memory_order_t {
  MAG_MO_RELAXED = __ATOMIC_RELAXED,
  MAG_MO_CONSUME = __ATOMIC_CONSUME,
  MAG_MO_ACQUIRE = __ATOMIC_ACQUIRE,
  MAG_MO_RELEASE = __ATOMIC_RELEASE,
  MAG_MO_ACQ_REL = __ATOMIC_ACQ_REL,
  MAG_MO_SEQ_CST = __ATOMIC_SEQ_CST
} mag_memory_order_t;

typedef mag_i64_t mag_atomic64_t;
static MAG_AINLINE void mag_atomic64_store(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  __atomic_store_n(o, x, order);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_load(const volatile mag_atomic64_t *o, mag_memory_order_t order) {
  return __atomic_load_n(o, order);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_add(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  return __atomic_fetch_add(o, x, order);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_sub(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  return __atomic_fetch_sub(o, x, order);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_and(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  return __atomic_fetch_and(o, x, order);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_or(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  return __atomic_fetch_or(o, x, order);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_xor(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  return __atomic_fetch_xor(o, x, order);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_exchange(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  return __atomic_exchange_n(o, x, order);
}
static MAG_AINLINE bool mag_atomic64_compare_exchange_weak(volatile mag_atomic64_t *o, mag_atomic64_t *exp, mag_atomic64_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  return __atomic_compare_exchange(o, exp, des, true, order_succ, order_fail);
}
static MAG_AINLINE bool mag_atomic64_compare_exchange_strong(volatile mag_atomic64_t *o, mag_atomic64_t *exp, mag_atomic64_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  return __atomic_compare_exchange(o, exp, des, false, order_succ, order_fail);
}

typedef mag_i32_t mag_atomic32_t;
static MAG_AINLINE void mag_atomic32_store(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  __atomic_store_n(o, x, order);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_load(const volatile mag_atomic32_t *o, mag_memory_order_t order) {
  return __atomic_load_n(o, order);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_add(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  return __atomic_fetch_add(o, x, order);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_sub(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  return __atomic_fetch_sub(o, x, order);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_and(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  return __atomic_fetch_and(o, x, order);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_or(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  return __atomic_fetch_or(o, x, order);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_xor(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  return __atomic_fetch_xor(o, x, order);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_exchange(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  return __atomic_exchange_n(o, x, order);
}
static MAG_AINLINE bool mag_atomic32_compare_exchange_weak(volatile mag_atomic32_t *o, mag_atomic32_t *exp, mag_atomic32_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  return __atomic_compare_exchange(o, exp, des, true, order_succ, order_fail);
}
static MAG_AINLINE bool mag_atomic32_compare_exchange_strong(volatile mag_atomic32_t *o, mag_atomic32_t *exp, mag_atomic32_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  return __atomic_compare_exchange(o, exp, des, false, order_succ, order_fail);
}

/* Compiler specific macros and utils for MSVC. */
#elif defined(_MSC_VER)

unsigned char _BitScanForward64(unsigned long *, unsigned __int64);
unsigned char _BitScanReverse64(unsigned long *, unsigned __int64);
#pragma intrinsic(_BitScanForward64)
#pragma intrinsic(_BitScanReverse64)
#define MAG_NORET __declspec(noreturn)
#define mag_alignas(x) __declspec(align(x))
#define MAG_AINLINE inline __forceinline
#define MAG_NOINLINE __declspec(noinline)
#define MAG_HOTPROC
#define MAG_COLDPROC
#define MAG_PACKED __declspec(align(1))
#define MAG_FALLTHROUGH
#define MAG_UNUSED
#define MAG_IVDEP __pragma(loop(ivdep))
#define MAG_UNROLL(n)
#define MAG_THREAD_LOCAL __declspec(thread)
#define mag_likely(x) (x)
#define mag_unlikely(x) (x)
static MAG_AINLINE mag_u32_t mag_ffs(mag_u32_t x) {
  unsigned long r;
  _BitScanForward(&r, x);
  return (mag_u32_t)r;
}
static MAG_AINLINE mag_u32_t mag_fls(mag_u32_t x) {
  unsigned long r;
  _BitScanReverse(&r, x);
  return (mag_u32_t)r;
}
static MAG_AINLINE mag_u32_t mag_ffs64(mag_u64_t x) {
  unsigned long r;
  _BitScanForward64(&r, x);
  return (mag_u32_t)r;
}
static MAG_AINLINE mag_u32_t mag_fls64(mag_u64_t x) {
  unsigned long r;
  _BitScanReverse64(&r, x);
  return (mag_u32_t)r;
}
#define mag_printf_fmt(str, idx)

typedef enum mag_memory_order_t { /* Atomic memory order. Has no effect with MSVC for now, all operations are sequencial consistent. */
  MAG_MO_RELAXED,
  MAG_MO_CONSUME,
  MAG_MO_ACQUIRE,
  MAG_MO_RELEASE,
  MAG_MO_ACQ_REL,
  MAG_MO_SEQ_CST
} mag_memory_order_t;

typedef long long mag_atomic64_t;
static MAG_AINLINE void mag_atomic64_store(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  (void)order;
  _InterlockedExchange64(o, x);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_load(volatile mag_atomic64_t *o, mag_memory_order_t order) {
  (void)order;
  mag_atomic64_t r;
  _InterlockedExchange64(&r, *o);
  return r;
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_add(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedExchangeAdd64(o, x);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_sub(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedExchangeAdd64(o, -x);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_and(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedAnd64(o, x);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_or(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedOr64(o, x);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_fetch_xor(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedXor64(o, x);
}
static MAG_AINLINE mag_atomic64_t mag_atomic64_exchange(volatile mag_atomic64_t *o, mag_atomic64_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedExchange64(o, x);
}
static MAG_AINLINE bool mag_atomic64_compare_exchange_weak(volatile mag_atomic64_t *o, mag_atomic64_t *exp, mag_atomic64_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  (void)order_succ;
  (void)order_fail;
  mag_atomic64_t old = _InterlockedCompareExchange64(o, *des, *exp);
  if (old == *exp) return true; /* Emulate GCC's weak compare exchange. */
  else {
    *exp = old;
    return false;
  }
}
static MAG_AINLINE bool mag_atomic64_compare_exchange_strong(volatile mag_atomic64_t *o, mag_atomic64_t *exp, mag_atomic64_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  (void)order_succ;
  (void)order_fail;
  mag_atomic64_t old = _InterlockedCompareExchange64(o, *des, *exp);
  if (old == *exp) return true; /* Emulate GCC's weak compare exchange. */
  else {
    *exp = old;
    return false;
  }
}

#define restrict __restrict

typedef long mag_atomic32_t;
static MAG_AINLINE void mag_atomic32_store(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  (void)order;
  _InterlockedExchange(o, x);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_load(volatile mag_atomic32_t *o, mag_memory_order_t order) {
  (void)order;
  mag_atomic32_t r;
  _InterlockedExchange(&r, *o);
  return r;
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_add(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedExchangeAdd(o, x);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_sub(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedExchangeAdd(o, -x);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_and(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedAnd(o, x);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_or(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedOr(o, x);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_fetch_xor(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedXor(o, x);
}
static MAG_AINLINE mag_atomic32_t mag_atomic32_exchange(volatile mag_atomic32_t *o, mag_atomic32_t x, mag_memory_order_t order) {
  (void)order;
  return _InterlockedExchange(o, x);
}
static MAG_AINLINE bool mag_atomic32_compare_exchange_weak(volatile mag_atomic32_t *o, mag_atomic32_t *exp, mag_atomic32_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  (void)order_succ;
  (void)order_fail;
  mag_atomic32_t old = _InterlockedCompareExchange(o, *des, *exp);
  if (old == *exp) return true; /* Emulate GCC's weak compare exchange. */
  else {
    *exp = old;
    return false;
  }
}
static MAG_AINLINE bool mag_atomic32_compare_exchange_strong(volatile mag_atomic32_t *o, mag_atomic32_t *exp, mag_atomic32_t *des, mag_memory_order_t order_succ, mag_memory_order_t order_fail) {
  (void)order_succ;
  (void)order_fail;
  mag_atomic32_t old = _InterlockedCompareExchange(o, *des, *exp);
  if (old == *exp) return true; /* Emulate GCC's weak compare exchange. */
  else {
    *exp = old;
    return false;
  }
}

#endif

mag_static_assert(sizeof(0u) == 4);     /* u literal suffix must infer to uint32. */
mag_static_assert(sizeof(0ull) == 8);   /* ull literal suffix must infer to uint64. */

/* Endianness detection. */
#ifdef __BYTE_ORDER
#if defined(__BIG_ENDIAN) && (__BYTE_ORDER == __BIG_ENDIAN)
#define MAG_BIG_ENDIAN
#elif defined(__LITTLE_ENDIAN) && (__BYTE_ORDER == __LITTLE_ENDIAN)
#define MAG_LITTLE_ENDIAN
#endif
#elif defined(_BYTE_ORDER)
#if defined(_BIG_ENDIAN) && (_BYTE_ORDER == _BIG_ENDIAN)
#define MAG_BIG_ENDIAN
#elif defined(_LITTLE_ENDIAN) && (_BYTE_ORDER == _LITTLE_ENDIAN)
#define MAG_LITTLE_ENDIAN
#endif
#elif defined(__BIG_ENDIAN__)
#define MAG_BIG_ENDIAN
#elif defined(__LITTLE_ENDIAN__)
#define MAG_LITTLE_ENDIAN
#else
#if defined(__ARMEL__) || defined(__THUMBEL__) || defined(__AARCH64EL__) || \
defined(_MIPSEL) || defined(__MIPSEL) || defined(__MIPSEL__) || \
defined(__ia64__) || defined(_IA64) || defined(__IA64__) || defined(__ia64) || \
defined(_M_IA64) || defined(__itanium__) || defined(i386) || defined(__i386__) || \
defined(__i486__) || defined(__i586__) || defined(__i686__) || defined(__i386) || \
defined(_M_IX86) || defined(_X86_) || defined(__THW_INTEL__) || defined(__I86__) || \
defined(__INTEL__) || defined(__x86_64) || defined(__x86_64__) || \
defined(__amd64__) || defined(__amd64) || defined(_M_X64) || \
defined(__bfin__) || defined(__BFIN__) || defined(bfin) || defined(BFIN)
#define MAG_LITTLE_ENDIAN
#elif defined(__m68k__) || defined(M68000) || defined(__hppa__) || defined(__hppa) || defined(__HPPA__) || \
defined(__sparc__) || defined(__sparc) || defined(__370__) || defined(__THW_370__) || \
defined(__s390__) || defined(__s390x__) || defined(__SYSC_ZARCH__)
#define MAG_BIG_ENDIAN
#elif defined(__arm__) || defined(__arm64) || defined(__thumb__) || \
defined(__TARGET_ARCH_ARM) || defined(__TARGET_ARCH_THUMB) || defined(__ARM_ARCH) || \
defined(_M_ARM) || defined(_M_ARM64)
#if defined(_WIN32) || defined(_WIN64) || \
defined(__WIN32__) || defined(__TOS_WIN__) || defined(__WINDOWS__)
#define MAG_LITTLE_ENDIAN
#else
#error "Unknown endianness"
#endif
#endif
#endif

/* Cache line buf_size. Used for alignment to avoid destructive interference (false sharing). */
#if defined(__APPLE__) && defined(__aarch64__)
#define MAG_DESTRUCTIVE_INTERFERENCE_SIZE 128
#else
#define MAG_DESTRUCTIVE_INTERFERENCE_SIZE 64
#endif
#define MAG_PAGE_SIZE_4K 0x1000                                     /* 4 KiB page buf_size */
#define MAG_PAGE_SIZE_2M 0x200000                                   /* 2 MiB page buf_size */
#define MAG_CPU_BUF_MIN_REQ_ALIGN 16                                /* Guaranteed minimum alignment of ANY CPU storage (heap, intrusive, borrowed) */
#define MAG_CPU_HEAP_BUF_ALIGN MAG_DESTRUCTIVE_INTERFERENCE_SIZE    /* Actual alignment of owned heap CPU storage (cache line; perf only, not a guarantee) */
#define MAG_CPU_BUF_INTRUSIVE_CAP 32                                /* Number of bytes to be allocated in the storage header itself, (small storage optimization) */
mag_static_assert(MAG_CPU_BUF_MIN_REQ_ALIGN >= 8 && !(MAG_CPU_BUF_MIN_REQ_ALIGN&(MAG_CPU_BUF_MIN_REQ_ALIGN-1)));
mag_static_assert(MAG_CPU_HEAP_BUF_ALIGN >= MAG_CPU_BUF_MIN_REQ_ALIGN && !(MAG_CPU_HEAP_BUF_ALIGN&(MAG_CPU_HEAP_BUF_ALIGN-1)));
mag_static_assert(MAG_CPU_BUF_INTRUSIVE_CAP >= sizeof(void *) && !(MAG_CPU_BUF_INTRUSIVE_CAP&(MAG_CPU_BUF_INTRUSIVE_CAP-1)));

/* Logging and panic utilities. */

extern MAG_EXPORT MAG_NORET MAG_COLDPROC void mag_panic(const char *fmt, ...) mag_printf_fmt(1, 2); /* Print error message and abort. */
extern MAG_EXPORT void mag_log_fmt(mag_log_level_t level, const char *fmt, ...) mag_printf_fmt(2, 3); /* Log message to stdout if below log level. */

/* Logging and debugging macros. */
#define MAG_CC_RED "\x1b[31m"
#define MAG_CC_GREEN "\x1b[32m"
#define MAG_CC_YELLOW "\x1b[33m"
#define MAG_CC_BLUE "\x1b[34m"
#define MAG_CC_MAGENTA "\x1b[35m"
#define MAG_CC_CYAN "\x1b[36m"
#define MAG_CC_RESET "\x1b[0m"
#define MAG_STRINGIZE2(x) #x
#define MAG_STRINGIZE(x) MAG_STRINGIZE2(x)
#ifdef __FILE_NAME__
#   define MAG_SRC_NAME __FILE_NAME__
#else
#   define MAG_SRC_NAME __FILE__
#endif
#define mag_log_debug(msg, ...) do { mag_log_fmt(MAG_LOG_LEVEL_DEBUG, MAG_SRC_NAME ":" MAG_STRINGIZE(__LINE__) " " msg, ## __VA_ARGS__); } while (0)
#define mag_log_info(msg, ...) do { mag_log_fmt(MAG_LOG_LEVEL_INFO, MAG_SRC_NAME ":" MAG_STRINGIZE(__LINE__) " " msg, ## __VA_ARGS__); } while (0)
#define mag_log_warn(msg, ...) do { mag_log_fmt(MAG_LOG_LEVEL_WARN, MAG_SRC_NAME ":" MAG_STRINGIZE(__LINE__) " " msg, ## __VA_ARGS__);  } while (0)
#define mag_log_error(msg, ...) do { mag_log_fmt(MAG_LOG_LEVEL_ERROR, MAG_SRC_NAME ":" MAG_STRINGIZE(__LINE__) " " msg, ## __VA_ARGS__); } while (0)

/* Panic and print 'msg' if 'expr' is false. */
#define mag_assert(expr, msg, ...) \
  if (mag_unlikely(!(expr))) { \
    mag_panic("%s:%d Assertion failed: " #expr " <- " msg, __FILE__, __LINE__, ## __VA_ARGS__);\
  }

/* Panic if 'expr' is false. */
#define mag_assert2(expr) mag_assert(expr, "")

#if defined(MAG_DEBUG)
/* Panics if ptr ∉ [base, base+N). */
#define mag_bnd_chk(ptr, base, N) \
  mag_assert((char*)(ptr) >= (char*)(base) && (char*)(ptr) < (char*)(base)+(N), \
    "bnd_chk: %p not in [%p, %p), base+0x%x, end+0x%x.", \
    (void *)(ptr), \
    (void *)(base), \
    (void *)((char *)(base)+(N)), \
    abs((mag_i32_t)((intptr_t)(ptr)-(intptr_t)(base))), /* Allow +-2G delta */ \
    abs((mag_i32_t)(((intptr_t)(base)+(N))-(intptr_t)(ptr))) \
  )

/* Same as mag_assert but only activated in debug builds. */
#define mag_dassert mag_assert

/* Same as mag_assert2 but only activated in debug builds. */
#define mag_dassert2 mag_assert2
#else
#define mag_bnd_chk(ptr, base, nb_src)
#define mag_dassert(...)
#define mag_dassert2(...)
#endif

#define mag_iserr(stat) (mag_unlikely((stat) != MAG_OK))
#define mag_isok(stat) (!mag_iserr((stat)))

extern MAG_EXPORT MAG_COLDPROC mag_printf_fmt(6,7) mag_status_t mag_set_error_impl(
  mag_error_t *err,
  mag_status_t code,
  const char *file,
  mag_i32_t line,
  const char *func,
  const char *fmt,
  ...
);
#define mag_set_error(err, code, fmt, ...) mag_set_error_impl((err), (code), MAG_SRC_NAME, __LINE__, __func__, (fmt), ##__VA_ARGS__)

extern void MAG_COLDPROC mag_print_separator(FILE *f); /* Print a separator line. */
extern MAG_EXPORT void mag_humanize_memory_size(size_t n, mag_f64_t *out, const char **unit); /* 1024 -> 1KiB */
extern MAG_EXPORT void mag_humanize_amount(size_t n, mag_f64_t *out, const char **unit); /* 1000 -> 1K (SI) */
extern MAG_EXPORT uintptr_t mag_thread_id(void); /* Get current native thread ID. */
extern MAG_EXPORT FILE *mag_fopen(const char *file, const char *mode);
extern MAG_EXPORT mag_u64_t mag_hpc_clock_ns(void); /* Get high precision clock in nanoseconds. */
extern MAG_EXPORT mag_u64_t mag_hpc_clock_elapsed_ns(mag_u64_t start);
extern MAG_EXPORT mag_f64_t mag_hpc_clock_elapsed_ms(mag_u64_t start);
extern MAG_EXPORT mag_u64_t mag_cycles(void); /* Get current CPU cycles. */
extern MAG_EXPORT bool mag_utf8_validate(const mag_u8_t *str, size_t len);
extern MAG_EXPORT char *mag_strdup(const char *s);
extern MAG_EXPORT void mag_path_split_dir_inplace(char *path, char **out_dir, char **out_file);
extern MAG_EXPORT mag_i32_t mag_casecmp(const char *a, const char *b);
extern MAG_EXPORT bool mag_fsync_stream(FILE *f);
extern MAG_EXPORT bool mag_fsync_parent_dir(const char *path);

static inline void *mag_pincr(void **p, size_t sz, size_t align) {
  void *pp = (void *)(((uintptr_t)*p+align-1)&-align);
  *p = (void *)((mag_u8_t *)pp+sz);
  return pp;
}

#ifdef __cplusplus
}
#endif

#endif
