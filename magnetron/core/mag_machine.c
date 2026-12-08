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

#include "mag_machine.h"
#include "mag_cpuid.h"
#include "mag_math.h"
#include "mag_alloc.h"

#include <string.h>
#include <ctype.h>
#include <errno.h>

#ifdef _WIN32
#else
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <mach/mach.h>
#endif
#include <unistd.h>
#endif

#ifdef __APPLE__
static bool mag_sysctl_mib01(mag_u8_t (*out)[256], size_t *o_len, mag_i32_t mib0, mag_i32_t mib1) { /* Get sysctl data */
  memset(out, 0, sizeof(*out));
  *o_len = 0;
  mag_i32_t name[2] = {mib0, mib1};
  size_t len = 0;
  if (mag_unlikely(sysctl(name, sizeof(name) / sizeof(*name), NULL, &len, NULL, 0))) return false; /* Get length */
  if (mag_unlikely(len >= sizeof(*out))) return false; /* Buffer too small */
  if (mag_unlikely(sysctl(name, sizeof(name) / sizeof(*name), *out, &len, NULL, 0))) return false; /* Get data */
  *o_len = len;
  return true;
}
static bool mag_sysctl_key(mag_u8_t (*out)[256], size_t *o_len, const char *key) { /* Get sysctl data */
  memset(out, 0, sizeof(*out));
  *o_len = 0;
  size_t len = 0;
  if (mag_unlikely(sysctlbyname(key, NULL, &len, NULL, 0))) return false; /* Get length */
  if (mag_unlikely(len >= sizeof(*out))) return false; /* Buffer too small */
  if (mag_unlikely(sysctlbyname(key, *out, &len, NULL, 0))) return false; /* Get data */
  *o_len = len;
  return true;
}
static mag_u64_t mag_sysctl_unpack_int(const mag_u8_t (*in)[256], size_t len) { /* Unpack sysctl data */
  switch (len) {
  case sizeof(mag_u16_t): {
    mag_u16_t r;
    memcpy(&r, *in, sizeof(r));
    return r;
  }
  case sizeof(mag_u32_t): {
    mag_u32_t r;
    memcpy(&r, *in, sizeof(r));
    return r;
  }
  case sizeof(mag_u64_t): {
    mag_u64_t r;
    memcpy(&r, *in, sizeof(r));
    return r;
  }
  default:
    return 0;
  }
}
#else
static bool mag_cpuinfo_parse_value(const char *key, char (*out)[128]) {
  FILE *cpuinfo = mag_fopen("/proc/cpuinfo", "rt");
  if (mag_unlikely(!cpuinfo)) return false;
  size_t key_len = strlen(key);
  char line[128];
  while (fgets(line, sizeof(line), cpuinfo)) {
    size_t line_len = strlen(line);
    if (line_len > 0 && line[line_len-1] == '\n') line[line_len-1] = '\0';
    if (strncmp(line, key, key_len) == 0 && (isspace((unsigned char)line[key_len]) || line[key_len] == ':')) {
      char *colon = strchr(line, ':');
      if (!colon) continue;
      char *value = colon+1;
      while (isspace((unsigned char)*value)) ++value;
      char *end = value + strlen(value);
      for (; end > value && isspace((unsigned char)*(end-1)); --end);
      *end = '\0';
      size_t value_len = llabs(end-value);
      if (mag_unlikely(!value_len || value_len >= sizeof(*out))) {
        fclose(cpuinfo);
        return false;
      }
      snprintf(*out, sizeof(*out), "%s", value);
      fclose(cpuinfo);
      return true;
    }
  }
  fclose(cpuinfo);
  return false;
}
static mag_u64_t mag_parse_meminfo_value(const char *line) {
  const char *p = strchr(line, ':');
  if (mag_unlikely(!p)) return 0;
  ++p;
  p += strspn(p, " \t");
  errno = 0;
  char *end;
  mag_u64_t value = strtoull(p, &end, 10);
  if (mag_unlikely(errno != 0 || p == end)) return 0;
  return value<<10;
}
#endif

#ifdef __linux__
static void mag_trim_quotes(char *in) {
  if (in == NULL || *in == '\0') return;
  size_t len = strlen(in);
  if (in[len - 1] == '"') {
    in[len - 1] = '\0';
    len--;
  }
  if (in[0] == '"') {
    memmove(in, in + 1, len);
  }
}
#endif

static void mag_machine_probe_os_name(char (*out_os_name)[128]) { /* Get OS name */
#ifdef _WIN32

#elif defined(__APPLE__)
  size_t len;
  mag_u8_t tmp[256];
  if (mag_likely(mag_sysctl_mib01(&tmp, &len, CTL_KERN, KERN_VERSION) && len && *tmp)) {
    char *colon = strchr((const char *)tmp, ':');
    if (colon) *colon = '\0';
    snprintf(*out_os_name, sizeof(*out_os_name), "%s", (const char *)tmp);
  }
#elif defined (__linux__)
  FILE *f = mag_fopen("/etc/os-release", "r");
  if (!f) {
    f = mag_fopen("/usr/lib/os-release", "r");
    if (!f) {
      f = mag_fopen("/etc/lsb-release", "r");
      if (mag_unlikely(!f)) return;
      char line[256];
      while (fgets(line, sizeof(line), f) != NULL) {
        size_t len = strlen(line);
        if (len > 0 && line[len-1] == '\n') line[len-1] = '\0';
        if (strncmp(line, "DISTRIB_ID", sizeof("DISTRIB_ID")-1) == 0) {
          char *equals_sign = strchr(line, '=');
          if (equals_sign && *(equals_sign+1)) {
            strncpy(*out_os_name, equals_sign+1, sizeof(*out_os_name)-1);
            (*out_os_name)[sizeof(*out_os_name)-1] = '\0';
          }
        } else if (strncmp(line, "DISTRIB_DESCRIPTION", sizeof("DISTRIB_DESCRIPTION")-1) == 0) {
          char *equals_sign = strchr(line, '=');
          if (equals_sign && *(equals_sign+1)) {
            char *start_quote = strchr(equals_sign+1, '"');
            if (start_quote) {
              char *end_quote = strchr(start_quote+1, '"');
              if (end_quote) {
                size_t desc_len = end_quote-start_quote-1;
                if (desc_len >= sizeof(*out_os_name)) desc_len = sizeof(*out_os_name)-1;
                strncpy(*out_os_name, start_quote+1, desc_len);
                (*out_os_name)[desc_len] = '\0';
              } else {
                strncpy(*out_os_name, start_quote+1, sizeof(*out_os_name)-1);
                (*out_os_name)[sizeof(*out_os_name)-1] = '\0';
              }
            } else {
              strncpy(*out_os_name, equals_sign+1, sizeof(*out_os_name)-1);
              (*out_os_name)[sizeof(*out_os_name)-1] = '\0';
            }
          }
        }
      }
      fclose(f);
      return;
    }
  }
  char line[256];
  while (fgets(line, sizeof(line), f) != NULL) {
    size_t len = strlen(line);
    if (len > 0 && line[len-1] == '\n') line[len-1] = '\0';
    if (strncmp(line, "NAME", sizeof("NAME")-1) == 0) {
      char *equals_sign = strchr(line, '=');
      if (equals_sign && *(equals_sign+1)) {
        strncpy(*out_os_name, equals_sign + 1, sizeof(*out_os_name)-1);
        (*out_os_name)[sizeof(*out_os_name)-1] = '\0';
      }
    } else if (strncmp(line, "PRETTY_NAME", sizeof("PRETTY_NAME")-1) == 0) {
      char *equals_sign = strchr(line, '=');
      if (equals_sign && *(equals_sign+1)) {
        strncpy(*out_os_name, equals_sign+1, sizeof(*out_os_name)-1);
        (*out_os_name)[sizeof(*out_os_name)-1] = '\0';
      }
    }
  }
  fclose(f);
  mag_trim_quotes(*out_os_name);
#endif
}

#if defined(__aarch64__) && defined(__linux__)
typedef struct mag_arm64_cpu_part_t {
  mag_u16_t implementer;
  mag_u16_t part;
  const char *name;
} mag_arm64_cpu_part_t;

static const mag_arm64_cpu_part_t mag_arm64_cpu_parts[] = {
  {0x41, 0xd03, "ARM Cortex-A53"},
  {0x41, 0xd04, "ARM Cortex-A35"},
  {0x41, 0xd05, "ARM Cortex-A55"},
  {0x41, 0xd06, "ARM Cortex-A65"},
  {0x41, 0xd07, "ARM Cortex-A57"},
  {0x41, 0xd08, "ARM Cortex-A72"},
  {0x41, 0xd09, "ARM Cortex-A73"},
  {0x41, 0xd0a, "ARM Cortex-A75"},
  {0x41, 0xd0b, "ARM Cortex-A76"},
  {0x41, 0xd0c, "ARM Neoverse-N1"},
  {0x41, 0xd0d, "ARM Cortex-A77"},
  {0x41, 0xd0e, "ARM Cortex-A76AE"},
  {0x41, 0xd40, "ARM Neoverse-V1"},
  {0x41, 0xd41, "ARM Cortex-A78"},
  {0x41, 0xd42, "ARM Cortex-A78AE"},
  {0x41, 0xd43, "ARM Cortex-A65AE"},
  {0x41, 0xd44, "ARM Cortex-X1"},
  {0x41, 0xd46, "ARM Cortex-A510"},
  {0x41, 0xd47, "ARM Cortex-A710"},
  {0x41, 0xd48, "ARM Cortex-X2"},
  {0x41, 0xd49, "ARM Neoverse-N2"},
  {0x41, 0xd4a, "ARM Neoverse-E1"},
  {0x41, 0xd4b, "ARM Cortex-A78C"},
  {0x41, 0xd4c, "ARM Cortex-X1C"},
  {0x41, 0xd4d, "ARM Cortex-A715"},
  {0x41, 0xd4e, "ARM Cortex-X3"},
  {0x41, 0xd4f, "ARM Neoverse-V2"},
  {0x41, 0xd80, "ARM Cortex-A520"},
  {0x41, 0xd81, "ARM Cortex-A720"},
  {0x41, 0xd82, "ARM Cortex-X4"},
  {0x41, 0xd83, "ARM Neoverse-V3AE"},
  {0x41, 0xd84, "ARM Neoverse-V3"},
  {0x41, 0xd85, "ARM Cortex-X925"},
  {0x41, 0xd87, "ARM Cortex-A725"},
  {0x41, 0xd8e, "ARM Neoverse-N3"},
  {0x43, 0x0a1, "Cavium ThunderX"},
  {0x43, 0x0af, "Cavium ThunderX2"},
  {0x46, 0x001, "Fujitsu A64FX"},
  {0x48, 0xd01, "HiSilicon Kunpeng-920"},
  {0x4e, 0x004, "NVIDIA Carmel"},
  {0x51, 0x001, "Qualcomm Oryon"},
  {0xc0, 0xac3, "Ampere AmpereOne"},
  {0xc0, 0xac4, "Ampere AmpereOne"},
};

static void mag_machine_probe_arm64_cpu_name(char (*out_cpu_name)[128]) {
  char implementer[128], part[128];
  if (!mag_cpuinfo_parse_value("CPU implementer", &implementer) || !mag_cpuinfo_parse_value("CPU part", &part)) return;
  unsigned long impl = strtoul(implementer, NULL, 0);
  unsigned long prt = strtoul(part, NULL, 0);
  for (size_t i=0; i < sizeof(mag_arm64_cpu_parts)/sizeof(*mag_arm64_cpu_parts); ++i) {
    const mag_arm64_cpu_part_t *e = mag_arm64_cpu_parts+i;
    if (e->implementer == impl && e->part == prt) {
      snprintf(*out_cpu_name, sizeof(*out_cpu_name), "%s", e->name);
      return;
    }
  }
  snprintf(*out_cpu_name, sizeof(*out_cpu_name), "ARM64 implementer 0x%02lx part 0x%03lx", impl, prt);
}
#endif

static void mag_machine_probe_cpu_name(char (*out_cpu_name)[128]) { /* Get CPU name */
#ifdef _WIN32
  HKEY key;
  if (mag_unlikely(RegOpenKeyExA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0, KEY_READ, &key))) return;
  char tmp[64+1] = {0};
  DWORD len = sizeof(tmp);
  if (mag_unlikely(RegQueryValueExA(key, "ProcessorNameString", NULL, NULL, (LPBYTE)tmp, &len))) return;
  if (mag_likely(strlen(tmp))) tmp[strlen(tmp)-1] = '\0';
  snprintf(*out_cpu_name, sizeof(*out_cpu_name), "%s", tmp);
#elif defined(__APPLE__)
  size_t len;
  mag_u8_t tmp[256];
  if (mag_likely(mag_sysctl_key(&tmp, &len, "machdep.cpu.brand_string") && len && *tmp))
    snprintf(*out_cpu_name, sizeof(*out_cpu_name), "%s", (const char *)tmp);
#else
  char cpu_name[128];
  if (mag_likely((mag_cpuinfo_parse_value("model name", &cpu_name) && *cpu_name) || (mag_cpuinfo_parse_value("Model", &cpu_name) && *cpu_name)))
    snprintf(*out_cpu_name, sizeof(*out_cpu_name), "%s", cpu_name);
#if defined(__aarch64__) && defined(__linux__)
  else mag_machine_probe_arm64_cpu_name(out_cpu_name);
#endif
#endif
}

#ifdef __APPLE__
static mag_u32_t mag_machine_probe_apple_throughput_cpus(void) {
  mag_u8_t tmp[256];
  size_t len;
  if (!mag_sysctl_key(&tmp, &len, "hw.nperflevels") || !len) return 0;
  mag_u32_t levels = (mag_u32_t)mag_sysctl_unpack_int(&tmp, len);
  if (levels <= 1) return 0;
  mag_u32_t fast = 0;
  bool ecores = false;
  for (mag_u32_t i=0; i < levels; ++i) {
    char key[64];
    snprintf(key, sizeof(key), "hw.perflevel%u.logicalcpu", i);
    if (!mag_sysctl_key(&tmp, &len, key) || !len) return 0;
    mag_u32_t cpus = (mag_u32_t)mag_sysctl_unpack_int(&tmp, len);
    snprintf(key, sizeof(key), "hw.perflevel%u.name", i);
    bool named = mag_sysctl_key(&tmp, &len, key) && len && *tmp;
    bool efficiency = named ? !strcmp((const char *)tmp, "Efficiency") : i > 0;
    if (efficiency) ecores = true;
    else fast += cpus;
  }
  return ecores ? fast : 0;
}
#elif defined(__linux__)
static mag_u32_t mag_machine_count_cpulist(const char *path) {
  FILE *f = mag_fopen(path, "r");
  if (!f) return 0;
  char buf[1024];
  bool ok = fgets(buf, sizeof(buf), f) != NULL;
  fclose(f);
  if (!ok) return 0;
  mag_u32_t n = 0;
  for (char *p = buf; *p && *p != '\n';) {
    char *end;
    unsigned long lo = strtoul(p, &end, 10);
    if (end == p) return 0;
    unsigned long hi = lo;
    p = end;
    if (*p == '-') {
      hi = strtoul(p+1, &end, 10);
      if (end == p+1 || hi < lo) return 0;
      p = end;
    }
    n += (mag_u32_t)(hi-lo+1);
    if (*p == ',') ++p;
  }
  return n;
}
#endif

static void mag_machine_probe_cpu_cores(mag_u32_t *out_virtual, mag_u32_t *out_perf_virtual, mag_u32_t *out_physical, mag_u32_t *out_sockets) { /* Get CPU virtual (logical) cores. */
  *out_perf_virtual = 0;
#ifdef _WIN32
  DWORD size = 0;
  GetLogicalProcessorInformation(NULL, &size);
  if (mag_unlikely(!size)) return;
  SYSTEM_LOGICAL_PROCESSOR_INFORMATION *info = (*mag_try_alloc)(NULL, size, 0);
  if (mag_unlikely(!info)) return;
  if (mag_unlikely(!GetLogicalProcessorInformation(info, &size))) goto end;
  for (DWORD i=0; i < size/sizeof(*info); ++i) {
    switch (info[i].Relationship) {
    default:
      continue;
    case RelationProcessorPackage:
      ++*out_sockets;
      continue;
    case RelationProcessorCore: {
      ++*out_physical;
      uintptr_t m = (uintptr_t)info[i].ProcessorMask;
      m = m - ((m>>1) & 0x5555555555555555);
      m = (m & 0x3333333333333333) + ((m>>2) & 0x3333333333333333);
      *out_virtual += (((m + (m>>4)) & 0xf0f0f0f0f0f0f0f) * 0x101010101010101)>>56;
    }
    continue;
    }
  }
end:
  (*mag_alloc)(info, 0, 0);
#elif defined(__APPLE__)
  mag_u8_t tmp[256];
  size_t len;
  if (mag_likely(mag_sysctl_key(&tmp, &len, "machdep.cpu.thread_count") && len))
    *out_virtual = mag_sysctl_unpack_int(&tmp, len);
  *out_perf_virtual = mag_machine_probe_apple_throughput_cpus();
  if (mag_likely(mag_sysctl_key(&tmp, &len, "machdep.cpu.core_count") && len))
    *out_physical = mag_sysctl_unpack_int(&tmp, len);
  if (mag_likely(mag_sysctl_key(&tmp, &len, "hw.packages") && len))
    *out_sockets = mag_sysctl_unpack_int(&tmp, len);
#else
  long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
  FILE *cpuinfo = mag_fopen("/proc/cpuinfo", "r");
  if (mag_unlikely(!cpuinfo)) return;
  mag_u32_t *physical_ids = NULL;
  mag_u32_t *core_ids = NULL;
  mag_u32_t *package_ids = NULL;
  mag_u32_t cpu_cap = 0;
  mag_u32_t pkg_cap = 0;
  mag_u32_t cpu_len = 0;
  mag_u32_t package_count = 0;
  mag_u32_t current_physical_id = 0;
  mag_u32_t current_core_id = 0;
  bool got_physical_id = false;
  bool got_core_id = false;
  char line[256];
  while (fgets(line, sizeof(line), cpuinfo) != NULL) {
    if (strncmp(line, "physical id", sizeof("physical id")-1) == 0) {
      char *ptr = strchr(line, ':');
      if (ptr) {
        ++ptr;
        for (; *ptr && !isdigit((unsigned char)*ptr); ++ptr);
        if (*ptr) {
          current_physical_id = (mag_u32_t)strtoul(ptr, NULL, 10);
          got_physical_id = true;
        }
      }
    } else if (strncmp(line, "core id", sizeof("core id")-1) == 0) {
      char *ptr = strchr(line, ':');
      if (ptr) {
        ++ptr;
        for (; *ptr && !isdigit((unsigned char)*ptr); ++ptr);
        if (*ptr) {
          current_core_id = (mag_u32_t)strtoul(ptr, NULL, 10);
          got_core_id = true;
        }
      }
    } else if (*line == '\n') {
      if (got_physical_id && got_core_id) {
        bool is_unique = true;
        for (mag_i32_t i=0; i < cpu_len; ++i) if (physical_ids[i] == current_physical_id && core_ids[i] == current_core_id) {
            is_unique = false;
            break;
          }
        if (is_unique) {
          if (cpu_len == cpu_cap) {
            mag_u32_t new_cap = cpu_cap ? cpu_cap<<1 : mag_vmax(16u, nprocs > 0 ? (mag_u32_t)nprocs : 0u);
            mag_u32_t *new_physical = (*mag_try_alloc)(physical_ids, new_cap*sizeof(*physical_ids), 0);
            if (mag_unlikely(!new_physical)) break;
            physical_ids = new_physical;
            mag_u32_t *new_core = (*mag_try_alloc)(core_ids, new_cap*sizeof(*core_ids), 0);
            if (mag_unlikely(!new_core)) break;
            core_ids = new_core;
            cpu_cap = new_cap;
          }
          physical_ids[cpu_len] = current_physical_id;
          core_ids[cpu_len] = current_core_id;
          ++cpu_len;
        }
        is_unique = true;
        for (mag_i32_t i=0; i < package_count; ++i) if (package_ids[i] == current_physical_id) {
            is_unique = false;
            break;
          }
        if (is_unique) {
          if (package_count == pkg_cap) {
            mag_u32_t new_cap = pkg_cap ? pkg_cap<<1 : 4u;
            mag_u32_t *new_package = (*mag_try_alloc)(package_ids, new_cap*sizeof(*package_ids), 0);
            if (mag_unlikely(!new_package)) break;
            package_ids = new_package;
            pkg_cap = new_cap;
          }
          package_ids[package_count++] = current_physical_id;
        }
      }
      got_physical_id = false;
      got_core_id = false;
    }
  }
  fclose(cpuinfo);
  if (physical_ids) (*mag_try_alloc)(physical_ids, 0, 0);
  if (core_ids) (*mag_try_alloc)(core_ids, 0, 0);
  if (package_ids) (*mag_try_alloc)(package_ids, 0, 0);
  *out_virtual = nprocs > 0 ? (mag_u32_t)nprocs : 0;
  if (!cpu_len && *out_virtual) cpu_len = *out_virtual;
  *out_physical = mag_vmax(1, cpu_len);
  *out_virtual = nprocs > 0 ? (mag_u32_t)nprocs : *out_physical;
  *out_sockets = mag_vmax(1, package_count);
#ifdef __linux__
  if (mag_machine_count_cpulist("/sys/devices/cpu_atom/cpus")) /* Intel hybrid (Alder Lake+) the kernel exposes one PMU per core type */
    *out_perf_virtual = mag_machine_count_cpulist("/sys/devices/cpu_core/cpus");
#endif
#endif
}

static void mag_machine_probe_memory(size_t *out_phys_mem_total, size_t *out_phys_mem_free) { /* Get physical memory */
#ifdef _WIN32
  MEMORYSTATUSEX mem;
  mem.dwLength = sizeof(mem);
  if (mag_likely(GlobalMemoryStatusEx(&mem))) {
    *out_phys_mem_total = mem.ullTotalPhys;
    *out_phys_mem_free = mem.ullAvailPhys;
  }
#elif defined(__APPLE__)
  mag_u8_t tmp[256];
  size_t len;
  if (mag_likely(mag_sysctl_mib01(&tmp, &len, CTL_HW, HW_MEMSIZE) && len))
    *out_phys_mem_total = mag_sysctl_unpack_int(&tmp, len);
  struct vm_statistics64 stats;
  natural_t count = HOST_VM_INFO64_COUNT;
  if (mag_likely(host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)(&stats), &count) == KERN_SUCCESS))
    *out_phys_mem_free = stats.free_count * getpagesize();
#else
  FILE *meminfo = mag_fopen("/proc/meminfo", "r");
  if (mag_unlikely(!meminfo)) return;
  char line[256];
  while (fgets(line, sizeof(line), meminfo)) {
    if (strncmp(line, "MemTotal:", sizeof("MemTotal:")-1) == 0)
      *out_phys_mem_total = mag_parse_meminfo_value(line);
    else if (strncmp(line, "MemAvailable:", sizeof("MemAvailable:")-1) == 0)
      *out_phys_mem_free = mag_parse_meminfo_value(line);
  }
  fclose(meminfo);
#endif
}

void mag_machine_info_probe(mag_machine_info_t *ma) {
  mag_machine_probe_os_name(&ma->os_name);
  mag_machine_probe_cpu_name(&ma->cpu_name);
  mag_machine_probe_cpu_cores(&ma->cpu_virtual_cores, &ma->cpu_perf_virtual_cores, &ma->cpu_physical_cores, &ma->cpu_sockets);
  mag_machine_probe_memory(&ma->phys_mem_total, &ma->phys_mem_free);
  mag_u64_t caps = 0;
  (void)caps;
#if defined(__x86_64__) || defined(_M_X64)
  mag_probe_cpu_amd64(&ma->amd64_cpu_caps, &ma->amd64_avx10_ver);
  caps = ma->amd64_cpu_caps;
#elif defined(__aarch64__)
  mag_probe_cpu_arm64(&ma->arm64_cpu_caps, &ma->arm64_cpu_sve_width);
  caps = ma->arm64_cpu_caps;
  #ifdef __APPLE__
    ma->arm64_bf16_dot_slow = true;
  #else
    ma->arm64_bf16_dot_slow = strstr(ma->cpu_name, "Apple") != NULL;
  #endif
#elif defined(__loongarch64) /* Loongson / Godson */
  mag_probe_cpu_loongarch64(&ma->loongarch64_cpu_caps);
  caps = ma->loongarch64_cpu_caps;
#endif
  mag_probe_cpu_cache_topology(caps, &ma->cpu_l1_size, &ma->cpu_l2_size, &ma->cpu_l3_size);
  if (mag_unlikely(!*ma->os_name)) snprintf(ma->os_name, sizeof(ma->os_name), "Unknown");
  if (mag_unlikely(!*ma->cpu_name)) snprintf(ma->cpu_name, sizeof(ma->cpu_name), "Unknown");
}
