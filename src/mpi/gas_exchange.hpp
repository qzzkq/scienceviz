#pragma once

#include "core/hydro3d.hpp"
#include "mpi/halo.hpp"

namespace svmpi {

// All ranks advance the same gas model in the same order. The grid passed
// here is the slab on which Hydro3D::step updates the conserved fields.
class GasExchange final : public svcore::HydroSlabExchange {
public:
    explicit GasExchange(svcore::Grid3D& grid, MPI_Comm comm = MPI_COMM_WORLD);
    ~GasExchange() override;
    void exchange(State* first_owned, std::size_t plane, int nz, int depth) const override;
    void refresh_gas_halo(svcore::Grid3D& grid) const override;

private:
    svcore::Grid3D& grid_;
    mutable HaloExchange fields_;
    MPI_Comm comm_ = MPI_COMM_NULL;
    int lower_, upper_;
};

} // namespace svmpi
