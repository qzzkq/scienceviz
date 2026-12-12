#pragma once

#include <algorithm>
#include <cmath>

#ifdef __CUDACC__
#define SV_HYDRO_HD __host__ __device__
#else
#define SV_HYDRO_HD
#endif

namespace svcore {

// Monotonized central (MC) slope limiter.
SV_HYDRO_HD inline double mc_slope(double left, double right) {
    if (left * right <= 0) return 0;
    return std::copysign(std::min({2 * std::abs(left), 2 * std::abs(right),
                                   0.5 * std::abs(left + right)}), left + right);
}

}  // namespace svcore
