#pragma once
#include "core/hydro3d.hpp"

namespace svcore {
void cuda_periodic_step(HydroSlabExchange::State* cells, std::array<int, 3> dims,
                        std::size_t count, HydroConfig3D config, double dt, ScaleFactors3D scale);
void cuda_add_fluxes(HydroSlabExchange::State* target, const HydroSlabExchange::State* primitive,
                     std::array<int, 3> dims, std::size_t begin, std::size_t end,
                     HydroConfig3D config, double weight);
}
