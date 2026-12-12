#pragma once
#include "core/grid.hpp"
#include <mpi.h>

namespace svmpi {
struct PoissonConvergence {
    int iterations;
    double relative_residual;
};

// Conjugate gradients for the positive semi-definite periodic operator -L.
// The source and solution have zero global mean.
PoissonConvergence iterative_poisson(svcore::Grid3D& grid, int global_nz, double dx,
                                    double factor, MPI_Comm comm);
PoissonConvergence multigrid_poisson(svcore::Grid3D& grid, int global_nz, double dx,
                                    double factor, MPI_Comm comm);
}
