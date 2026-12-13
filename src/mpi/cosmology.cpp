#include "mpi/phase_timer.hpp"
#include "mpi/cosmology.hpp"
#include "core/cosmological_step.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace svmpi {
using svcore::Field;
using svcore::Grid3D;

namespace {
void copy_rows(Grid3D& grid, Field field, svcore::GridScalar* packed, bool pack) {
    const auto nx = grid.nx();
    for (int z = 0; z < grid.nz(); ++z)
        for (int y = 0; y < grid.ny(); ++y) {
            svcore::GridScalar* row = grid.data(field) + grid.index(0, y, z);
            if (pack) std::copy_n(row, nx, packed);
            else std::copy_n(packed, nx, row);
            packed += nx;
        }
}
}

DistributedCosmology::DistributedCosmology(Grid3D root_input, svcore::HydroConfig3D config,
                                           svcore::Cosmology cosmology, double a_start, MPI_Comm comm, bool iterative,
                                           const RestartState* restart)
    : DistributedCosmology(std::move(root_input), config, cosmology, a_start, comm,
                           iterative ? GravityMode::cg : GravityMode::fftw, restart) {}

DistributedCosmology::DistributedCosmology(Grid3D root_input, svcore::HydroConfig3D config,
                                           svcore::Cosmology cosmology, double a_start, MPI_Comm comm,
                                           GravityMode mode, const RestartState* restart)
    : comm_(comm), mode_(mode), dx_(config.dx), full_(std::move(root_input)), cosmology_(cosmology),
      volume_(config.dx * config.dx * config.dx), time_(cosmology.t_of_a(a_start)) {
    if (!std::isfinite(time_) || time_ <= 0) throw std::invalid_argument("invalid start epoch");
    int size;
    check(MPI_Comm_size(comm_, &size), "cosmology ranks");
    check(MPI_Comm_rank(comm_, &rank_), "cosmology rank");
    int dims[] = {full_.nx(), full_.ny(), full_.nz()};
    check(MPI_Bcast(dims, 3, MPI_INT, 0, comm_), "global grid dimensions");
    global_nz_ = dims[2];
    const auto plane = static_cast<long long>(dims[0]) * dims[1];
    if (plane <= 0 || dims[2] <= 0 || plane > std::numeric_limits<int>::max() / dims[2])
        throw std::invalid_argument("global grid exceeds MPI int displacement range");
    for (int r = 0; r < size; ++r) {
        const auto slab = split_z(dims[2], size, r, 2);
        counts_.push_back(static_cast<int>(plane * slab.nz));
        offsets_.push_back(static_cast<int>(plane * slab.z0));
    }
    const auto slab = split_z(dims[2], size, rank_, 2);
    local_ = Grid3D(dims[0], dims[1], slab.nz, 2);
    local_buffer_.resize(counts_[rank_]);
    if (rank_ == 0) {
        packed_.resize(full_.own_count());
        if (mode_ == GravityMode::fftw) poisson_ = std::make_unique<svcore::Poisson3D>(full_, config.dx);
    }
    for (auto f : {Field::Rho, Field::MomX, Field::MomY, Field::MomZ, Field::Energy, Field::Entropy})
        transfer(f, false);
    gas_exchange_ = std::make_unique<GasExchange>(local_, comm_);
    phi_exchange_ = std::make_unique<HaloExchange>(local_, std::vector<Field>{Field::Phi}, comm_);
    hydro_ = std::make_unique<svcore::Hydro3D>(config, gas_exchange_.get());
    if (restart) {
        time_ = restart->time;
        steps_ = restart->steps;
        convergence_ = restart->convergence;
        transfer(Field::Phi, false);
        phi_exchange_->exchange();
    } else {
        solve(cosmology_.four_pi_g() / a_start);
    }
}

void DistributedCosmology::transfer(Field field, bool gather) {
    PhaseScope timer(Phase::exchange);
    const int count = counts_[rank_];
    if (gather) {
        copy_rows(local_, field, local_buffer_.data(), true);
        check(MPI_Gatherv(local_buffer_.data(), count, grid_datatype(), packed_.data(), counts_.data(),
                          offsets_.data(), grid_datatype(), 0, comm_), "gather slabs");
        if (rank_ == 0) copy_rows(full_, field, packed_.data(), false);
    } else {
        if (rank_ == 0) copy_rows(full_, field, packed_.data(), true);
        check(MPI_Scatterv(packed_.data(), counts_.data(), offsets_.data(), grid_datatype(),
                           local_buffer_.data(), count, grid_datatype(), 0, comm_), "scatter slabs");
        copy_rows(local_, field, local_buffer_.data(), false);
    }
}

const Grid3D& DistributedCosmology::gather_field(Field field) {
    transfer(field, true);
    return full_;
}

void DistributedCosmology::solve(double factor) {
    PhaseScope timer(Phase::poisson);
    if (mode_ == GravityMode::multigrid) {
        convergence_ = multigrid_poisson(local_, global_nz_, dx_, factor, comm_);
    } else if (mode_ == GravityMode::cg) {
        convergence_ = iterative_poisson(local_, global_nz_, dx_, factor, comm_);
    } else {
        gather_field(Field::Rho);
        if (rank_ == 0) poisson_->solve(full_, factor);
        transfer(Field::Phi, false);
    }
    phi_exchange_->exchange();
}

void DistributedCosmology::step_towards(double limit) {
    PhaseScope timer(Phase::hydro);
    time_ = svcore::cosmological_step(local_, *hydro_, cosmology_, time_, limit,
        [this](double dt) { return global_time_step(dt, comm_); },
        [this](Grid3D&, double factor) { solve(factor); });
    ++steps_;
}

double DistributedCosmology::mass() const {
    const double partial = local_.sum_own(Field::Rho);
    double total;
    PhaseScope timer(Phase::exchange);
    check(MPI_Allreduce(&partial, &total, 1, MPI_DOUBLE, MPI_SUM, comm_), "total mass");
    return total * volume_;
}
} // namespace svmpi
