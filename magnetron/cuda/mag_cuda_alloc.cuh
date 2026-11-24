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

#pragma once

#include <mutex>
#include <unordered_map>
#include <vector>

namespace mag {
  class block_cache final {
  public:
    static constexpr size_t small_limit = 1ull<<20;
    static constexpr size_t small_gran = 512;
    static constexpr size_t large_gran = 64ull<<10;
    static constexpr size_t max_block = 512ull<<20;
    static constexpr size_t default_limit = 2ull<<30;

    [[nodiscard]] static constexpr size_t round(size_t n) noexcept {
      size_t gra = n <= small_limit ? small_gran : large_gran;
      return n ? (n+gra-1)&~(gra-1):gra;
    }

    [[nodiscard]] static constexpr bool cacheable(size_t rounded) noexcept { return rounded <= max_block; }

    [[nodiscard]] void *take(size_t rounded) {
      std::scoped_lock lock {m_mtx};
      auto it = m_free.find(rounded);
      if (it == m_free.end() || it->second.empty()) return nullptr;
      void *p = it->second.back();
      it->second.pop_back();
      m_cached -= rounded;
      return p;
    }

    [[nodiscard]] bool put(void *p, size_t rounded) {
      std::scoped_lock lock {m_mtx};
      if (!m_enabled || m_cached + rounded > m_limit) return false;
      m_free[rounded].push_back(p);
      m_cached += rounded;
      return true;
    }

    [[nodiscard]] std::vector<void *> drain() {
      std::scoped_lock lock {m_mtx};
      std::vector<void *> out {};
      out.reserve(m_free.size());
      for (auto &&[_, blocks] : m_free) {
        out.insert(out.end(), blocks.begin(), blocks.end());
        blocks.clear();
      }
      m_cached = 0;
      return out;
    }

    void configure(bool enabled, size_t limit) {
      std::scoped_lock lock {m_mtx};
      m_enabled = enabled;
      m_limit = limit;
    }

    [[nodiscard]] bool enabled() const {
      std::scoped_lock lock {m_mtx};
      return m_enabled;
    }

    [[nodiscard]] size_t cached_bytes() const {
      std::scoped_lock lock {m_mtx};
      return m_cached;
    }

  private:
    mutable std::mutex m_mtx {};
    std::unordered_map<size_t, std::vector<void *>> m_free {};
    size_t m_cached = 0;
    size_t m_limit = default_limit;
    bool m_enabled = true;
  };
}
