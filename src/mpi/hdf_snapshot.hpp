#pragma once

#include "core/grid.hpp"
#include <mpi.h>
#include <string>

namespace svmpi {
void write_hdf_density(const std::string& path, const svcore::Grid3D& grid,
                       int global_nz, double epoch, MPI_Comm comm);
}
