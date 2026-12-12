#include "core/sim3d.hpp"
#include "mpi/cosmology.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
using svcore::Field;
using svcore::Grid3D;
constexpr int nx = 10, ny = 8;

Grid3D initial_grid(int nz) {
    Grid3D grid(nx, ny, nz, 2);
    const double tau = 2 * std::acos(-1.0);
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                const double phase = tau * ((x + 0.5)/nx + (y + 0.5)/ny + 2*(z + 0.5)/nz);
                const double rho = 1 + 0.07 * std::sin(phase);
                const double v = 0.2 * std::cos(phase);
                const double p = 0.01 * rho;
                grid.at(Field::Rho, x, y, z) = rho;
                grid.at(Field::MomX, x, y, z) = grid.at(Field::MomY, x, y, z) = rho*v;
                grid.at(Field::MomZ, x, y, z) = 2*rho*v;
                grid.at(Field::Energy, x, y, z) = 1.5*p + 3*rho*v*v;
                grid.at(Field::Entropy, x, y, z) = p * std::pow(rho, -2.0/3) * 0.1*0.1;
            }
    return grid;
}

bool compare(int rank, int size, svmpi::GravityMode mode) {
    const int nz = mode == svmpi::GravityMode::multigrid ? 16 : 17;
    svcore::Cosmology cosmo;
    svcore::HydroConfig3D config;
    config.dx = 2;
    svcore::Sim3D reference(initial_grid(nz), config, cosmo, 0.1);
    svmpi::DistributedCosmology sim(rank == 0 ? initial_grid(nz) : Grid3D{},
                                    config, cosmo, 0.1, MPI_COMM_WORLD, mode);
    const auto slab = svmpi::split_z(nz, size, rank, 2);
    const double limit = cosmo.t_of_a(0.13);
    const double mass0 = reference.mass();
    std::array<double, 4> err{};
    auto update = [&](int metric, double value) {
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite cosmology diagnostic");
        err[metric] = std::max(err[metric], std::abs(value));
    };
    do {
        update(2, sim.mass()/mass0 - reference.mass()/mass0);
        const auto& local = sim.local_grid();
        for (int z = -1; z <= slab.nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                    for (int f = 0; f < svcore::kFieldCount; ++f) {
                        auto field = static_cast<Field>(f);
                        if ((z < 0 || z >= slab.nz) && field != Field::Phi) continue;
                        const int global_z = (slab.z0 + z + nz) % nz;
                        update((z <= 0 || z >= slab.nz-1) ? 1 : 0,
                               double(local.at(field,x,y,z)) - reference.grid().at(field,x,y,global_z));
                    }
        if (sim.time() >= limit) break;
        reference.step_towards(limit);
        sim.step_towards(limit);
        update(3, sim.time() - reference.time());
        if (sim.steps() > 100) throw std::runtime_error("failed to reach target epoch");
    } while (true);
    std::array<double, 4> maxima{};
    MPI_Allreduce(err.data(), maxima.data(), 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0) {
        std::cout << size << ',' << sim.steps() << std::setprecision(12);
        for (double value : maxima) std::cout << ',' << value;
        std::cout << '\n';
    }
    return sim.steps() == reference.steps() && maxima[0] <= 1e-6 && maxima[1] <= 1e-6
           && maxima[2] <= 1e-12 && maxima[3] <= 1e-13;
}
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        const bool fftw = compare(rank, size, svmpi::GravityMode::fftw);
        const bool cg = compare(rank, size, svmpi::GravityMode::cg);
        const bool mg = compare(rank, size, svmpi::GravityMode::multigrid);
        bool ok = fftw && cg && mg;
        MPI_Finalize();
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
