#include "core/cosmology.hpp"

#include <cmath>
#include <stdexcept>

namespace svcore {

Cosmology::Cosmology(double omega_m) : omega_m_(omega_m), omega_l_(1 - omega_m) {
    if (!(omega_m > 0 && omega_m <= 1))
        throw std::invalid_argument("Cosmology: omega_m должен быть в (0, 1]");
}

double Cosmology::hubble(double a) const {
    if (!std::isfinite(a) || a <= 0) throw std::invalid_argument("Cosmology: неверный a");
    return std::sqrt(omega_m_ / (a * a * a) + omega_l_);
}

double Cosmology::a_of_t(double t) const {
    if (!std::isfinite(t) || t < 0) throw std::invalid_argument("Cosmology: неверное время");
    if (omega_l_ == 0) return std::pow(1.5 * t, 2.0 / 3.0);
    const double root = std::sqrt(omega_l_);
    return std::cbrt(omega_m_ / omega_l_) * std::pow(std::sinh(1.5 * root * t), 2.0 / 3.0);
}

double Cosmology::t_of_a(double a) const {
    if (!std::isfinite(a) || a < 0) throw std::invalid_argument("Cosmology: неверный a");
    const double a32 = a * std::sqrt(a);
    if (omega_l_ == 0) return (2.0 / 3.0) * a32;
    const double root = std::sqrt(omega_l_);
    return (2.0 / (3.0 * root)) * std::asinh(root / std::sqrt(omega_m_) * a32);
}

}  // namespace svcore
