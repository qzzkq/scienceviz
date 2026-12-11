#pragma once

#include "core/cosmology.hpp"
#include "core/hydro3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace svcore {

// Both solvers advance at the same three epochs. The distributed caller
// supplies the collective CFL reduction and the global potential solve.
template<class ReduceDt, class Solve>
double cosmological_step(Grid3D& grid, const Hydro3D& hydro, const Cosmology& cosmology,
                         double time, double limit, ReduceDt reduce_dt, Solve solve) {
    if (!std::isfinite(limit) || limit <= time)
        throw std::invalid_argument("end time must be finite and later than the current time");
    const double a = cosmology.a_of_t(time);
    const double end = std::min(limit, time + reduce_dt(hydro.timestep(grid, a, cosmology.hubble(a))));
    const double dt = end - time;
    if (!(dt > 0)) throw std::runtime_error("cosmological timestep too small");
    const double mid = cosmology.a_of_t(time + dt / 2);
    const double last = cosmology.a_of_t(end);
    hydro.gravity_kick(grid, dt / 2, a, mid);
    hydro.step(grid, dt, {mid, mid, mid});
    solve(grid, cosmology.four_pi_g() / last);
    hydro.gravity_kick(grid, dt / 2, mid, last);
    return end;
}

} // namespace svcore
