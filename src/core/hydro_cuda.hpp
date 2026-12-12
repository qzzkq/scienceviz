#pragma once
#include "core/hydro3d.hpp"

namespace svcore {
void cuda_add_fluxes(HydroSlabExchange::State* target, const HydroSlabExchange::State* primitive,
                     std::array<int, 3> dims, std::size_t begin, std::size_t end,
                     HydroConfig3D config, double weight);
}
