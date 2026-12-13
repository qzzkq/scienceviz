#pragma once

#include "core/cosmology.hpp"
#include "core/hydro3d.hpp"
#include "core/poisson3d.hpp"

namespace svcore {

class Sim3D {
public:
    Sim3D(Grid3D grid, HydroConfig3D config, Cosmology cosmology, double a_start, bool use_cufft = false);

    // Один шаг с ограничениями CFL и dln(a), при необходимости до точного time_limit.
    void step_towards(double time_limit);

    const Grid3D& grid() const { return grid_; }
    double time() const { return time_; }
    double scale_factor() const { return cosmology_.a_of_t(time_); }
    std::size_t steps() const { return steps_; }
    double mass() const;

private:
    Grid3D grid_;
    Grid3D next_;
    Hydro3D hydro_;
    Cosmology cosmology_;
    Poisson3D poisson_;
    double cell_volume_;
    double time_;
    std::size_t steps_ = 0;
};

}  // namespace svcore
