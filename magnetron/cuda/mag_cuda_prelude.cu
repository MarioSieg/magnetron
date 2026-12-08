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

#include "mag_cuda_prelude.cuh"

namespace mag {
  bool can_use_i32_indexes(const mag_tensor_t *tensor) noexcept {
    constexpr mag_i64_t lim = std::numeric_limits<mag_i32_t>::max();
    if (tensor->meta.numel > lim) return false;
    const mag_coords_t &co = tensor->meta.coords;
    mag_i64_t span = 0;
    for (mag_i64_t k=0; k < co.rank; ++k) {
      mag_i64_t s = std::abs(co.strides[k]);
      if (co.shape[k] > 0) span += (co.shape[k]-1)*s;
      if (span > lim) return false;
    }
    return true;
  }
}
