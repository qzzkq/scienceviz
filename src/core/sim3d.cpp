#include "core/sim3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace svcore {

Sim3D::Sim3D(Grid3D grid, HydroConfig3D config, Cosmology cosmology, double a_start)
    : grid_(std::move(grid)), hydro_(config), cosmology_(cosmology), poisson_(grid_, config.dx),
      cell_volume_(config.dx * config.dx * config.dx), time_(cosmology_.t_of_a(a_start)) {
    if (!(a_start > 0 && std::isfinite(time_) && time_ > 0))
        throw std::invalid_argument("Sim3D: неверный начальный масштабный фактор");
    poisson_.solve(grid_, cosmology_.four_pi_g() / a_start);
}

void Sim3D::step_towards(double time_limit) {
    if (!std::isfinite(time_limit) || time_limit <= time_)
        throw std::invalid_argument("Sim3D: конечное время должно быть позже текущего");
    const double a_start = scale_factor();
    const double dt_max = hydro_.timestep(grid_, a_start, cosmology_.hubble(a_start));
    const double end = std::min(time_limit, time_ + dt_max);
    const double dt = end - time_;
    if (!(dt > 0)) throw std::runtime_error("Sim3D: шаг по времени слишком мал");
    const double a_mid = cosmology_.a_of_t(time_ + dt / 2);
    const double a_end = cosmology_.a_of_t(end);

    next_ = grid_;
    hydro_.gravity_kick(next_, dt / 2, a_start, a_mid);
    hydro_.step(next_, dt, {a_mid, a_mid, a_mid});
    poisson_.solve(next_, cosmology_.four_pi_g() / a_end);
    hydro_.gravity_kick(next_, dt / 2, a_mid, a_end);
    std::swap(grid_, next_);
    time_ = end;
    ++steps_;
}

double Sim3D::mass() const {
    return grid_.sum_own(Field::Rho) * cell_volume_;
}

}  // namespace svcore
