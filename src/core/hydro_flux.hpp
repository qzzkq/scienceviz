#pragma once
#include "core/hydro3d.hpp"
#include "core/limiter.hpp"

namespace svcore::hydro_detail {
enum Component { Density, X, Y, Z, Energy, Entropy, Components };
constexpr int Pressure = Energy;
using State = HydroSlabExchange::State;
SV_HYDRO_HD inline double kinetic(const State& u) {
    return 0.5 * (u[X] * u[X] + u[Y] * u[Y] + u[Z] * u[Z]) / u[Density];
}

SV_HYDRO_HD inline double sound_speed(const State& w, const HydroConfig3D& c) {
    if (c.gas == GasKind3D::Dust) return 0;
    if (c.gas == GasKind3D::Isothermal) return c.sound_speed;
    return std::sqrt(c.gamma * w[Pressure] / w[Density]);
}

SV_HYDRO_HD inline State reconstruct(const State& left, const State& center, const State& right, double side) {
    State w{};
    for (int k = 0; k < Components; ++k) {
        w[k] = center[k] + side * mc_slope(center[k] - left[k], right[k] - center[k]);
    }
    return w;
}

SV_HYDRO_HD inline State conserved(const State& w, const HydroConfig3D& c) {
    const double rho = w[Density];
    State u{rho, rho * w[X], rho * w[Y], rho * w[Z], 0, 0};
    if (c.gas == GasKind3D::Adiabatic) u[Energy] = w[Pressure] / (c.gamma - 1) + kinetic(u);
    return u;
}

SV_HYDRO_HD inline State physical_flux(const State& u, const State& w, int normal) {
    State f{};
    for (int k = Density; k < Energy; ++k) f[k] = u[k] * w[normal];
    f[normal] += w[Pressure];
    f[Energy] = (u[Energy] + w[Pressure]) * w[normal];
    return f;
}

SV_HYDRO_HD inline State hll(const State& left, const State& right, int normal, const HydroConfig3D& c) {
    const double cl = sound_speed(left, c);
    const double cr = sound_speed(right, c);
    const double sl = std::min({left[normal] - cl, right[normal] - cr, 0.0});
    const double sr = std::max({left[normal] + cl, right[normal] + cr, 0.0});
    if (sr == sl) return {};

    const State ul = conserved(left, c);
    const State ur = conserved(right, c);
    const State fl = physical_flux(ul, left, normal);
    const State fr = physical_flux(ur, right, normal);
    State flux{};
    const int hll_count = c.gas == GasKind3D::Adiabatic ? Entropy : Energy;
    for (int k = 0; k < hll_count; ++k) {
        flux[k] = (sr * fl[k] - sl * fr[k] + sl * sr * (ur[k] - ul[k])) / (sr - sl);
    }
    // Удельную энтропию переносит поток массы с наветренной стороны.
    flux[Entropy] = flux[Density] * (flux[Density] > 0 ? left[Entropy] : right[Entropy]);
    return flux;
}


SV_HYDRO_HD inline State face_flux(const State* w, std::size_t i, std::size_t step,
                                   int extent, bool halo_axis, int axis, const HydroConfig3D& c) {
    const auto coord = i / step % extent;
    const auto wrap = step * (extent - 1);
    const auto next = !halo_axis && coord + 1 == static_cast<std::size_t>(extent) ? i-wrap : i+step;
    State left = w[i], right = w[next];
    if (c.order == 2) {
        const auto prev = !halo_axis && coord == 0 ? i+wrap : i-step;
        const auto after = !halo_axis && (next/step)%extent+1 == static_cast<std::size_t>(extent)
                           ? next-wrap : next+step;
        left = reconstruct(w[prev], w[i], w[next], 0.5);
        right = reconstruct(w[i], w[next], w[after], -0.5);
    }
    return hll(left, right, X + axis, c);
}
} // namespace svcore::hydro_detail
