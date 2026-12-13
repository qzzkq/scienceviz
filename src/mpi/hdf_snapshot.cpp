#include "mpi/hdf_snapshot.hpp"
#include "mpi/halo.hpp"
#include "mpi/slab.hpp"

#include <hdf5.h>
#include <stdexcept>

#ifndef H5_HAVE_PARALLEL
#error "Distributed snapshot output requires parallel HDF5 built for the same MPI implementation"
#endif

namespace {
void require(long long result, const char* operation) {
    if (result < 0) throw std::runtime_error(std::string("HDF5: ") + operation);
}
}

// A failed collective write terminates the MPI job through the CLI exception handler.
// Publish the filename only after every rank has closed the complete file.
void svmpi::write_hdf_density(const std::string& path, const svcore::Grid3D& grid,
                             int global_nz, double epoch, MPI_Comm comm) {
    int rank, ranks;
    check(MPI_Comm_rank(comm, &rank), "snapshot rank");
    check(MPI_Comm_size(comm, &ranks), "snapshot size");
    const auto slab = split_z(global_nz, ranks, rank, grid.halo());
    if (grid.nz() != slab.nz) throw std::invalid_argument("snapshot slab size mismatch");
    const auto nx = static_cast<hsize_t>(grid.nx()), ny = static_cast<hsize_t>(grid.ny());
    const hsize_t shape[] = {static_cast<hsize_t>(global_nz), ny, nx};
    const hsize_t count[] = {static_cast<hsize_t>(slab.nz), ny, nx};
    const hsize_t start[] = {static_cast<hsize_t>(slab.z0), 0, 0};
    const hsize_t local_shape[] = {static_cast<hsize_t>(grid.sz()), static_cast<hsize_t>(grid.sy()),
                                   static_cast<hsize_t>(grid.sx())};
    const hsize_t halo = grid.halo();
    const hsize_t local_start[] = {halo, halo, halo};

    hid_t access = H5Pcreate(H5P_FILE_ACCESS);
    require(H5Pset_fapl_mpio(access, comm, MPI_INFO_NULL), "MPI file access");
    hid_t file = H5Fcreate(path.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, access);
    require(file, "create snapshot");
    require(H5Pclose(access), "close file properties");
    hid_t global = H5Screate_simple(3, shape, nullptr);
    hid_t density = H5Dcreate2(file, "density", H5T_IEEE_F32LE, global, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    require(density, "create density");
    hid_t local = H5Screate_simple(3, local_shape, nullptr);
    require(H5Sselect_hyperslab(local, H5S_SELECT_SET, local_start, nullptr, count, nullptr), "select owned cells");
    require(H5Sselect_hyperslab(global, H5S_SELECT_SET, start, nullptr, count, nullptr), "select output slab");
    hid_t transfer = H5Pcreate(H5P_DATASET_XFER);
    require(H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE), "collective transfer");
    require(H5Dwrite(density, sizeof(svcore::GridScalar) == 8 ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT, local, global, transfer, grid.data(svcore::Field::Rho)), "write slab");
    hid_t scalar = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(file, "a", H5T_IEEE_F64LE, scalar, H5P_DEFAULT, H5P_DEFAULT);
    require(H5Awrite(a, H5T_NATIVE_DOUBLE, &epoch), "write epoch");
    require(H5Aclose(a), "close epoch");
    require(H5Sclose(scalar), "close scalar space");
    require(H5Pclose(transfer), "close transfer properties");
    require(H5Sclose(local), "close local space");
    require(H5Dclose(density), "close density");
    require(H5Sclose(global), "close global space");
    require(H5Fclose(file), "close snapshot");
}
