#include "core/hydro3d.hpp"
#include "mpi/halo.hpp"
#include "mpi/slab.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using svcore::Field;
using svcore::Grid3D;

namespace {
constexpr int nx = 4, ny = 4, nz = 32;
const std::vector<Field> gas_fields = {Field::Rho, Field::MomX, Field::MomY,
                                       Field::MomZ, Field::Energy, Field::Entropy};

void initialize(Grid3D& grid, int z0) {
    constexpr double gamma = 5.0 / 3.0, speed = 0.3;
    for (int z = 0; z < grid.nz(); ++z) {
        const double phase = 2 * std::acos(-1.0) * (z0 + z + 0.5) / nz;
        const double rho = 1 + 0.1 * std::sin(phase);
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                grid.at(Field::Rho, x, y, z) = rho;
                grid.at(Field::MomZ, x, y, z) = rho * speed;
                grid.at(Field::Energy, x, y, z) = 1 / (gamma - 1) + 0.5 * rho * speed * speed;
                grid.at(Field::Entropy, x, y, z) = std::pow(rho, 1 - gamma);
            }
    }
}

bool compare(int rank, int ranks) {
    const auto slab = svmpi::split_z(nz, ranks, rank, 2);
    Grid3D local(nx, ny, slab.nz, 2), serial(nx, ny, nz, 2);
    initialize(local, slab.z0);
    initialize(serial, 0);
    svmpi::HaloExchange exchange(local, gas_fields);
    exchange.exchange();
    svcore::Hydro3D gas;
    const double dt = svmpi::global_time_step(gas.timestep(local));
    gas.step(serial, dt);
    gas.step(local, dt);
    double local_errors[2]{};
    for (int z = 0; z < slab.nz; ++z) {
        const int boundary = z == 0 || z + 1 == slab.nz;
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                const double err = std::abs(double(local.at(Field::Rho, x, y, z)) -
                                            serial.at(Field::Rho, x, y, slab.z0 + z));
                local_errors[boundary] = std::isfinite(err) ? std::max(local_errors[boundary], err)
                                                           : std::numeric_limits<double>::infinity();
            }
    }
    double errors[2]{};
    MPI_Allreduce(local_errors, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0) std::cout << ranks << ',' << dt << ',' << errors[0] << ',' << errors[1] << '\n';
    return std::max(errors[0], errors[1]) <= 1e-6;
}
}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    bool ok = false;
    try {
        ok = compare(rank, ranks);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    MPI_Finalize();
    return ok ? 0 : 1;
}
