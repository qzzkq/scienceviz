#pragma once

#include "core/hydro_flux.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace svcore::hydro_detail {

using Cells = std::vector<State>;

constexpr std::array<Field, Components> kGasFields = {
    Field::Rho, Field::MomX, Field::MomY, Field::MomZ, Field::Energy, Field::Entropy,
};

struct PeriodicBlock {
    PeriodicBlock(const Grid3D& grid, const HydroSlabExchange* halo)
        : size{grid.nx(), grid.ny(), grid.nz()},
          stride{1, static_cast<std::size_t>(grid.nx()),
                 static_cast<std::size_t>(grid.nx()) * grid.ny()},
          exchange(halo), begin(halo ? 2 * stride[2] : 0), end(begin + grid.own_count()) {
        if (halo && (grid.nz() < 2 || grid.halo() < 2))
            throw std::invalid_argument("distributed hydro needs two z planes and two halo layers");
    }

    void sync(Cells& values, int depth) const {
        if (exchange) exchange->exchange(values.data() + begin, stride[2], size[2], depth);
    }

    std::pair<std::size_t, std::size_t> neighbors(std::size_t i, int axis) const {
        const auto step = stride[axis];
        if (exchange && axis == 2) return {i - step, i + step};
        const auto extent = static_cast<std::size_t>(size[axis]);
        const auto coord = i / step % extent;
        const auto wrap = step * (extent - 1);
        return {coord == 0 ? i + wrap : i - step,
                coord + 1 == extent ? i - wrap : i + step};
    }

    std::array<int, 3> size;
    std::array<std::size_t, 3> stride;
    const HydroSlabExchange* exchange;
    std::size_t begin, end;
};

inline double pressure(const Cells& cells, std::size_t i, const PeriodicBlock& block,
                       const HydroConfig3D& c, double entropy_to_pressure) {
    const State& u = cells[i];
    if (c.gas == GasKind3D::Dust) return 0;
    if (c.gas == GasKind3D::Isothermal) return c.sound_speed * c.sound_speed * u[Density];

    const double gm1 = c.gamma - 1;
    const double p_energy = gm1 * (u[Energy] - kinetic(u));
    const double p_floor = gm1 * u[Density] * c.e_floor;
    if (!c.dual_energy) return std::max(p_energy, p_floor);

    double e_max = u[Energy];
    for (int axis = 0; axis < 3; ++axis) {
        const auto [left, right] = block.neighbors(i, axis);
        e_max = std::max({e_max, cells[left][Energy], cells[right][Energy]});
    }
    if (p_energy > gm1 * c.eta * e_max) return p_energy;
    return std::max(u[Entropy] * std::pow(u[Density], gm1) * entropy_to_pressure, p_floor);
}

inline State primitive_at(const Cells& cells, std::size_t i, const PeriodicBlock& block,
                          const HydroConfig3D& c, double entropy_to_pressure) {
    const State& u = cells[i];
    const double rho = u[Density];
    return {rho, u[X] / rho, u[Y] / rho, u[Z] / rho,
            pressure(cells, i, block, c, entropy_to_pressure), u[Entropy] / rho};
}

}  // namespace svcore::hydro_detail
