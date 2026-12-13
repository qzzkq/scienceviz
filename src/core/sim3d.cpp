#include "core/sim3d.hpp"
#include "core/cosmological_step.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace svcore {

Sim3D::Sim3D(Grid3D grid, HydroConfig3D config, Cosmology cosmology, double a_start, bool use_cufft)
    : grid_(std::move(grid)), hydro_(config), cosmology_(cosmology), poisson_(grid_, config.dx, use_cufft),
      cell_volume_(config.dx * config.dx * config.dx), time_(cosmology_.t_of_a(a_start)) {
    if (!(a_start > 0 && std::isfinite(time_) && time_ > 0))
        throw std::invalid_argument("Sim3D: неверный начальный масштабный фактор");
    poisson_.solve(grid_, cosmology_.four_pi_g() / a_start);
}

void Sim3D::step_towards(double time_limit) {
    next_ = grid_;
    const double end = cosmological_step(next_, hydro_, cosmology_, time_, time_limit,
        [](double dt) { return dt; },
        [this](Grid3D& grid, double factor) { poisson_.solve(grid, factor); });
    std::swap(grid_, next_);
    time_ = end;
    ++steps_;
}

double Sim3D::mass() const {
    return grid_.sum_own(Field::Rho) * cell_volume_;
}

}  // namespace svcore
