#pragma once
#include "core/cosmology.hpp"
#include "core/poisson3d.hpp"
#include "mpi/gas_exchange.hpp"
#include "mpi/iterative_poisson.hpp"
#include "mpi/slab.hpp"

#include <memory>
#include <vector>

namespace svmpi {

// Rank zero owns the full input cube and FFTW workspace. Every rank owns its
// integration slab. Collective methods must be called in the same order.
enum class GravityMode { fftw, cg, multigrid };

struct RestartState {
    double time;
    std::size_t steps;
    PoissonConvergence convergence;
};

class DistributedCosmology {
public:
    DistributedCosmology(svcore::Grid3D root_input, svcore::HydroConfig3D config,
                         svcore::Cosmology cosmology, double a_start, MPI_Comm comm, bool iterative = false,
                         const RestartState* restart = nullptr);
    DistributedCosmology(svcore::Grid3D root_input, svcore::HydroConfig3D config,
                         svcore::Cosmology cosmology, double a_start, MPI_Comm comm, GravityMode mode,
                         const RestartState* restart = nullptr);
    DistributedCosmology(const DistributedCosmology&) = delete;
    DistributedCosmology& operator=(const DistributedCosmology&) = delete;

    void step_towards(double limit);
    double time() const { return time_; }
    double scale_factor() const { return cosmology_.a_of_t(time_); }
    std::size_t steps() const { return steps_; }
    double mass() const;
    PoissonConvergence convergence() const { return convergence_; }
    const svcore::Grid3D& local_grid() const { return local_; }
    const svcore::Grid3D& gather_density() { return gather_field(svcore::Field::Rho); }
    const svcore::Grid3D& gather_field(svcore::Field field);

private:
    void transfer(svcore::Field field, bool gather);
    void solve(double factor);

    MPI_Comm comm_;
    int rank_, global_nz_;
    GravityMode mode_;
    double dx_;
    PoissonConvergence convergence_{};
    svcore::Grid3D full_, local_;
    std::vector<int> counts_, offsets_;
    std::vector<svcore::GridScalar> packed_, local_buffer_;
    svcore::Cosmology cosmology_;
    double volume_, time_;
    std::size_t steps_ = 0;
    std::unique_ptr<svcore::Poisson3D> poisson_;
    std::unique_ptr<GasExchange> gas_exchange_;
    std::unique_ptr<HaloExchange> phi_exchange_;
    std::unique_ptr<svcore::Hydro3D> hydro_;
};

} // namespace svmpi
