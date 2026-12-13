#include "mpi/phase_timer.hpp"
#include "mpi/iterative_poisson.hpp"
#include "mpi/halo.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace svmpi {

PoissonConvergence iterative_poisson(svcore::Grid3D& grid, int global_nz, double dx,
                                    double factor, MPI_Comm comm) {
    const int nx = grid.nx(), ny = grid.ny(), nz = grid.nz();
    const int plane = nx * ny;
    const auto count = grid.own_count();
    const double global_count = static_cast<double>(plane) * global_nz;
    int rank, size;
    check(MPI_Comm_rank(comm, &rank), "CG rank");
    check(MPI_Comm_size(comm, &size), "CG size");
    const int lower = (rank + size - 1) % size, upper = (rank + 1) % size;
    auto sum = [&](double partial) {
        PhaseScope reduction(Phase::exchange);
        double total;
        check(MPI_Allreduce(&partial, &total, 1, MPI_DOUBLE, MPI_SUM, comm), "CG reduction");
        return total;
    };
    const double mean = sum(grid.sum_own(svcore::Field::Rho)) / global_count;
    std::vector<double> phi(count), residual(count), product(count), padded(count + 2ULL*plane);
    double* direction = padded.data() + plane;
    std::size_t i = 0;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x, ++i)
                residual[i] = -factor * dx * dx * (grid.at(svcore::Field::Rho,x,y,z) - mean);
    std::copy(residual.begin(), residual.end(), direction);
    auto norm2 = [&] {
        return sum(std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.0));
    };
    const double initial = norm2();
    double current = initial;
    int iter = 0;
    constexpr double tolerance = 1e-8;
    const int limit = 12 * std::max({nx, ny, global_nz});
    while (current > tolerance*tolerance*initial) {
        if (iter == limit) throw std::runtime_error("periodic CG did not converge");
        {
            PhaseScope halos(Phase::exchange);
            check(MPI_Sendrecv(direction, plane, MPI_DOUBLE, lower, 0, direction + count, plane,
                               MPI_DOUBLE, upper, 0, comm, MPI_STATUS_IGNORE), "CG upper halo");
            check(MPI_Sendrecv(direction + count - plane, plane, MPI_DOUBLE, upper, 1, padded.data(),
                               plane, MPI_DOUBLE, lower, 1, comm, MPI_STATUS_IGNORE), "CG lower halo");
        }
        i = 0;
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x, ++i) {
                    const double* p = direction + i;
                    product[i] = 6 * p[0] - p[x ? -1 : nx-1] - p[x+1 < nx ? 1 : 1-nx]
                        - p[y ? -nx : (ny-1)*nx] - p[y+1 < ny ? nx : (1-ny)*nx]
                        - p[-plane] - p[plane];
                }
        const double denominator = sum(std::inner_product(product.begin(), product.end(), direction, 0.0));
        if (!(denominator > 0)) throw std::runtime_error("periodic CG lost positive curvature");
        const double alpha = current / denominator;
        for (i = 0; i < count; ++i) {
            phi[i] += alpha * direction[i];
            residual[i] -= alpha * product[i];
        }
        const double next = norm2();
        if (!std::isfinite(next)) throw std::runtime_error("nonfinite CG residual");
        const double beta = next / current;
        for (i = 0; i < count; ++i) direction[i] = residual[i] + beta * direction[i];
        current = next;
        ++iter;
    }
    const double gauge = sum(std::accumulate(phi.begin(), phi.end(), 0.0)) / global_count;
    i = 0;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x, ++i)
                grid.at(svcore::Field::Phi,x,y,z) = static_cast<svcore::GridScalar>(phi[i] - gauge);
    return {iter, initial > 0 ? std::sqrt(current / initial) : 0};
}
}
