#include "core/hydro3d.hpp"
#include "mpi/gas_exchange.hpp"
#include "mpi/slab.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <iostream>
#include <limits>
#include <vector>

using svcore::Field;
using svcore::Grid3D;

namespace {
constexpr int nx = 4, ny = 4, nz = 32;
const std::vector<Field> gas_fields = {Field::Rho, Field::MomX, Field::MomY,
                                       Field::MomZ, Field::Energy, Field::Entropy};

void initialize(Grid3D& grid, int z0, bool cold) {
    constexpr double gamma = 5.0 / 3.0, speed = 0.3;
    for (int z = 0; z < grid.nz(); ++z) {
        const double phase = 2 * std::acos(-1.0) * (z0 + z + 0.5) / nz;

        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                const double angle = cold ? phase + 0.5 * std::acos(-1.0) * (x + y) : phase;
                const double rho = 1 + 0.1 * std::sin(angle);
                const double vx = cold ? 0.05 * std::cos(angle) : 0;
                const double vy = cold ? -0.07 * std::sin(angle) : 0;
                const double pressure = cold ? 1e-5 * rho : 1;
                grid.at(Field::MomX, x, y, z) = rho * vx;
                grid.at(Field::MomY, x, y, z) = rho * vy;
                grid.at(Field::Rho, x, y, z) = rho;
                grid.at(Field::MomZ, x, y, z) = rho * speed;
                grid.at(Field::Energy, x, y, z) = pressure / (gamma - 1) +
                    0.5 * rho * (vx * vx + vy * vy + speed * speed);
                grid.at(Field::Entropy, x, y, z) = pressure * std::pow(rho, 1 - gamma);
            }
    }
}

bool compare(int rank, int ranks, bool cold) {
    const auto slab = svmpi::split_z(nz, ranks, rank, 2);
    Grid3D local(nx, ny, slab.nz, 2), serial(nx, ny, nz, 2);
    initialize(local, slab.z0, cold);
    initialize(serial, 0, cold);
    svmpi::GasExchange exchange(local);
    svcore::Hydro3D distributed({}, &exchange), reference;
    const double mass0 = serial.sum_own(Field::Rho);
    double dt = 0;
    for (int step = 0; step < 8; ++step) {
        dt = svmpi::global_time_step(distributed.timestep(local));
        if (std::abs(reference.timestep(serial) - dt) > 1e-10)
            throw std::runtime_error("distributed CFL differs from serial");
        reference.step(serial, dt);
        distributed.step(local, dt);
    }
    double local_errors[2]{};
    for (int z = 0; z < slab.nz; ++z) {
        const int boundary = z == 0 || z + 1 == slab.nz;
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                for (auto field : gas_fields) {
                    const double err = std::abs(double(local.at(field, x, y, z)) -
                                                serial.at(field, x, y, slab.z0 + z));
                    local_errors[boundary] = std::isfinite(err) ? std::max(local_errors[boundary], err)
                                                               : std::numeric_limits<double>::infinity();
                }
            }
    }
    double errors[2]{};
    MPI_Allreduce(local_errors, errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double mass = local.sum_own(Field::Rho);
    double total_mass;
    MPI_Allreduce(&mass, &total_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double drift = std::abs(total_mass / mass0 - 1);
    if (rank == 0)
        std::cout << std::setprecision(12) << ranks << ',' << (cold ? "cold_oblique" : "axial")
                  << ",8," << dt << ',' << errors[0] << ',' << errors[1] << ',' << drift << '\n';
    return std::max(errors[0], errors[1]) <= 1e-6 && drift < 1e-6;

}
}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    bool ok = false;
    try {
        const bool axial = compare(rank, ranks, false);
        const bool oblique = compare(rank, ranks, true);
        ok = axial && oblique;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    MPI_Finalize();
    return ok ? 0 : 1;
}
