#include "mpi/iterative_poisson.hpp"
#include "mpi/halo.hpp"
#include "mpi/phase_timer.hpp"
#include "mpi/slab.hpp"
#include "core/poisson3d.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace svmpi {

namespace {
// Recursive cell-centred V-cycle. Fine-grid Jacobi sweeps run on the slabs.
// Only the coarse residual and correction cross the rank-zero solver boundary.
PoissonConvergence solve_level(svcore::Grid3D& grid, int global_nz, double dx,
                                    double factor, MPI_Comm comm, bool correction) {
    using svcore::Field;
    const int nx = grid.nx(), ny = grid.ny(), nz = grid.nz();
    if (nx % 2 || ny % 2 || global_nz % 2)
        throw std::invalid_argument("multigrid requires even global grid dimensions");
    int rank, ranks;
    check(MPI_Comm_rank(comm, &rank), "multigrid rank");
    check(MPI_Comm_size(comm, &ranks), "multigrid size");
    const auto slab = split_z(global_nz, ranks, rank, 2);
    const int plane = nx * ny;
    const int count = plane * nz;
    const double cells = double(plane) * global_nz;
    auto sum = [&](double value) {
        double total;
        PhaseScope timer(Phase::exchange);
        check(MPI_Allreduce(&value, &total, 1, MPI_DOUBLE, MPI_SUM, comm), "multigrid norm");
        return total;
    };
    const int cx = nx/2, cy = ny/2, cz = global_nz/2;
    std::vector<double> coarse(cx*cy*cz), reduced(rank == 0 ? coarse.size() : 0);
    svcore::Grid3D coarse_grid;
    std::unique_ptr<svcore::Poisson3D> coarse_solver;
    if (rank == 0) {
        coarse_grid = svcore::Grid3D(cx, cy, cz, 1);
        // The discrete operator on each level is scaled by its cell width squared.
        // Stop at the smallest even subdivision or a small direct solve.
        if (std::min({cx, cy, cz}) <= 4 || cx%2 || cy%2 || cz%2)
            coarse_solver = std::make_unique<svcore::Poisson3D>(coarse_grid, 2.0);
    }
    const double mean = sum(grid.sum_own(Field::Rho)) / cells;
    std::vector<double> rhs(count), residual(count), padded(grid.own_count() + 2ULL*plane);
    double* phi = padded.data() + plane;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                rhs[(z*ny+y)*nx+x] = -factor*dx*dx*(grid.at(Field::Rho,x,y,z)-mean);

    auto compute_residual = [&] {
        {
            PhaseScope timer(Phase::exchange);
            const int lower = (rank+ranks-1)%ranks, upper = (rank+1)%ranks;
            check(MPI_Sendrecv(phi, plane, MPI_DOUBLE, lower, 0, phi+count, plane,
                               MPI_DOUBLE, upper, 0, comm, MPI_STATUS_IGNORE), "multigrid upper halo");
            check(MPI_Sendrecv(phi+count-plane, plane, MPI_DOUBLE, upper, 1, phi-plane, plane,
                               MPI_DOUBLE, lower, 1, comm, MPI_STATUS_IGNORE), "multigrid lower halo");
        }
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    const int i = (z*ny+y)*nx+x;
                    const double* p = phi+i;
                    residual[i] = rhs[i] - 6*p[0] + p[x ? -1 : nx-1] + p[x+1<nx ? 1 : 1-nx]
                        + p[y ? -nx : (ny-1)*nx] + p[y+1<ny ? nx : (1-ny)*nx] + p[-plane] + p[plane];
                }
    };
    auto smooth = [&] {
        for (int sweep = 0; sweep < 3; ++sweep) {
            for (int i = 0; i < count; ++i) phi[i] += residual[i]/9.0;
            compute_residual();
        }
    };
    residual = rhs;
    auto norm = [&] {
        return std::sqrt(sum(std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.0)));
    };
    const double initial = norm();
    if (!std::isfinite(initial)) throw std::runtime_error("invalid multigrid source");
    double relative = initial > 0 ? 1 : 0;
    int cycles = 0;
    while (relative > 1e-8) {
        if (++cycles > 100) throw std::runtime_error("multigrid Poisson did not converge");
        smooth();
        std::fill(coarse.begin(), coarse.end(), 0);
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                    coarse[(((slab.z0+z)/2)*cy+y/2)*cx+x/2] += residual[(z*ny+y)*nx+x]/8;
        {
            PhaseScope timer(Phase::exchange);
            check(MPI_Reduce(coarse.data(), reduced.data(), coarse.size(), MPI_DOUBLE, MPI_SUM, 0, comm),
                  "restrict fine residual");
        }
        if (rank == 0) {
            for (int z = 0; z < cz; ++z)
                for (int y = 0; y < cy; ++y)
                    for (int x = 0; x < cx; ++x)
                        coarse_grid.at(Field::Rho,x,y,z) = reduced[(z*cy+y)*cx+x];
            if (coarse_solver)
                coarse_solver->solve(coarse_grid, -1.0);
            else
                solve_level(coarse_grid, cz, 2.0, -1.0, MPI_COMM_SELF, true);
            for (int z = 0; z < cz; ++z)
                for (int y = 0; y < cy; ++y)
                    for (int x = 0; x < cx; ++x)
                        coarse[(z*cy+y)*cx+x] = coarse_grid.at(Field::Phi,x,y,z);
        }
        {
            PhaseScope timer(Phase::exchange);
            check(MPI_Bcast(coarse.data(), coarse.size(), MPI_DOUBLE, 0, comm), "coarse correction");
        }
        // A fine centre lies 1/4 of a coarse spacing toward the adjacent centre.
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    const int gz = slab.z0+z;
                    const int xs[] = {x/2, (x/2 + (x%2 ? 1 : -1) + cx)%cx};
                    const int ys[] = {y/2, (y/2 + (y%2 ? 1 : -1) + cy)%cy};
                    const int zs[] = {gz/2, (gz/2 + (gz%2 ? 1 : -1) + cz)%cz};
                    constexpr double w[] = {0.75, 0.25};
                    double correction = 0;
                    for (int k = 0; k < 2; ++k)
                        for (int j = 0; j < 2; ++j)
                            for (int i = 0; i < 2; ++i)
                                correction += w[k]*w[j]*w[i]*coarse[(zs[k]*cy+ys[j])*cx+xs[i]];
                    phi[(z*ny+y)*nx+x] += correction;
                }
        compute_residual();
        smooth();
        relative = norm()/initial;
        if (!std::isfinite(relative)) throw std::runtime_error("nonfinite multigrid residual");
        if (correction) break;
    }
    const double gauge = sum(std::accumulate(phi, phi+count, 0.0))/cells;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                grid.at(Field::Phi,x,y,z) = phi[(z*ny+y)*nx+x] - gauge;
    return {cycles, relative};
}
} // namespace

PoissonConvergence multigrid_poisson(svcore::Grid3D& grid, int global_nz, double dx,
                                    double factor, MPI_Comm comm) {
    return solve_level(grid, global_nz, dx, factor, comm, false);
}
} // namespace svmpi
