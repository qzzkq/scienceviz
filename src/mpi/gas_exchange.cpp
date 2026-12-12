#include "mpi/phase_timer.hpp"
#include "mpi/gas_exchange.hpp"

#include <limits>
#include <stdexcept>

namespace svmpi {

using svcore::Field;

GasExchange::GasExchange(svcore::Grid3D& grid, MPI_Comm comm)
    : grid_(grid), fields_(grid, {Field::Rho, Field::MomX, Field::MomY, Field::MomZ,
                                  Field::Energy, Field::Entropy}, comm) {
    const std::size_t plane = static_cast<std::size_t>(grid.nx()) * grid.ny();
    int valid = grid.nz() >= 2 && grid.halo() >= 2 &&
                plane <= static_cast<std::size_t>(std::numeric_limits<int>::max()) / (2 * State{}.size());
    int all_valid;
    check(MPI_Allreduce(&valid, &all_valid, 1, MPI_INT, MPI_MIN, comm), "gas slab dimensions");
    if (!all_valid) throw std::invalid_argument("invalid distributed gas slab dimensions");
    check(MPI_Comm_dup(comm, &comm_), "gas communicator");
    int rank, size;
    check(MPI_Comm_rank(comm_, &rank), "gas rank");
    check(MPI_Comm_size(comm_, &size), "gas ranks");
    lower_ = (rank + size - 1) % size;
    upper_ = (rank + 1) % size;
}

GasExchange::~GasExchange() {
    MPI_Comm_free(&comm_);
}

void GasExchange::exchange(State* owned, std::size_t plane, int nz, int depth) const {
    PhaseScope timer(Phase::exchange);
    static_assert(sizeof(State) == 6 * sizeof(double));
    const auto cells = plane * depth;
    const int count = static_cast<int>(cells * State{}.size());
    State* end = owned + plane * nz;
    check(MPI_Sendrecv(owned, count, MPI_DOUBLE, lower_, 0, end, count, MPI_DOUBLE, upper_, 0,
                       comm_, MPI_STATUS_IGNORE), "gas stage lower planes");
    check(MPI_Sendrecv(end - cells, count, MPI_DOUBLE, upper_, 1, owned - cells, count, MPI_DOUBLE,
                       lower_, 1, comm_, MPI_STATUS_IGNORE), "gas stage upper planes");
}

void GasExchange::refresh_gas_halo(svcore::Grid3D& grid) const {
    PhaseScope timer(Phase::exchange);
    if (&grid != &grid_) throw std::invalid_argument("gas exchange bound to a different grid");
    fields_.exchange();
}

} // namespace svmpi
