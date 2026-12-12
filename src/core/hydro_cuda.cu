#include "core/hydro_cuda.hpp"
#include "core/hydro_flux.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace svcore {
namespace {
using namespace hydro_detail;

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

struct DeviceCells {
    State* ptr = nullptr;
    explicit DeviceCells(std::size_t count) {
        check(cudaMalloc(&ptr, count*sizeof(State)), "allocate CUDA gas buffer");
    }
    DeviceCells(const DeviceCells&) = delete;
    ~DeviceCells() { cudaFree(ptr); }
};

__global__ void update(State* target, const State* primitive, std::array<int,3> dims,
                       std::size_t begin, std::size_t end, HydroConfig3D config, double weight) {
    const std::size_t offset = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const std::size_t i = begin + offset;
    if (i >= end) return;
    State cell = target[offset];
    std::size_t stride = 1;
    const int count = config.gas == GasKind3D::Adiabatic ? Components : Energy;
    for (int axis = 0; axis < 3; ++axis) {
        const int extent = dims[axis];
        if (extent == 1) continue;
        const bool halo_axis = begin != 0 && axis == 2;
        const bool wrap = !halo_axis && (i/stride)%extent == 0;
        const auto prev = wrap ? i+stride*(extent-1) : i-stride;
        const State incoming = face_flux(primitive, prev, stride, extent, halo_axis, axis, config);
        const State outgoing = face_flux(primitive, i, stride, extent, halo_axis, axis, config);
        for (int k = 0; k < count; ++k) {
            // Match the CPU face traversal's rounding order at a periodic seam.
            if (wrap) cell[k] -= weight*outgoing[k];
            cell[k] += weight*incoming[k];
            if (!wrap) cell[k] -= weight*outgoing[k];
        }
        stride *= extent;
    }
    cell[Density] = fmax(cell[Density], config.rho_floor);
    target[offset] = cell;
}
}

void cuda_add_fluxes(HydroSlabExchange::State* target, const HydroSlabExchange::State* primitive,
                     std::array<int,3> dims, std::size_t begin, std::size_t end,
                     HydroConfig3D config, double weight) {
    const std::size_t owned = end-begin, padded = end+begin;
    DeviceCells cells(owned), states(padded);
    check(cudaMemcpy(cells.ptr, target+begin, owned*sizeof(State), cudaMemcpyHostToDevice), "upload gas");
    check(cudaMemcpy(states.ptr, primitive, padded*sizeof(State), cudaMemcpyHostToDevice), "upload primitives");
    update<<<(owned+127)/128, 128>>>(cells.ptr, states.ptr, dims, begin, end, config, weight);
    check(cudaGetLastError(), "launch gas update");
    check(cudaMemcpy(target+begin, cells.ptr, owned*sizeof(State), cudaMemcpyDeviceToHost), "download gas");
}
}
