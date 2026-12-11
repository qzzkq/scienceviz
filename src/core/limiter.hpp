#pragma once

#include <algorithm>
#include <cmath>

namespace svcore {

// Monotonized central (MC) slope limiter.
inline double mc_slope(double left, double right) {
    if (left * right <= 0) return 0;
    return std::copysign(std::min({2 * std::abs(left), 2 * std::abs(right),
                                   0.5 * std::abs(left + right)}), left + right);
}

}  // namespace svcore
