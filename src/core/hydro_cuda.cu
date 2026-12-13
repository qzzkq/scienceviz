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

__global__ void update(State* target, const State* source, const State* primitive, std::array<int,3> dims,
                       std::size_t begin, std::size_t end, HydroConfig3D config, double weight) {
    const std::size_t offset = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const std::size_t i = begin + offset;
    if (i >= end) return;
    State cell = source[offset];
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

// Periodic, single-node domain. Compute primitives from an immutable stage so
// the dual-energy decision sees all six neighbour energies at the same time.
__global__ void periodic_primitives(const State* cells, State* w, std::array<int, 3> dims,
                                    std::size_t n, HydroConfig3D c, double entropy_factor) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto& u = cells[i];
    const double rho = u[Density], gm1 = c.gamma - 1;
    double pressure = 0;
    if (c.gas == GasKind3D::Isothermal) pressure = c.sound_speed*c.sound_speed*rho;
    if (c.gas == GasKind3D::Adiabatic) {
        const double thermal = gm1*(u[Energy]-kinetic(u));
        const double floor = gm1*rho*c.e_floor;
        pressure = fmax(thermal, floor);
        if (c.dual_energy) {
            double maximum = u[Energy];
            std::size_t stride = 1;
            for (int d = 0; d < 3; ++d) {
                const auto coord = (i/stride)%dims[d];
                const auto wrap = stride*(dims[d]-1);
                const auto lo = coord == 0 ? i+wrap : i-stride;
                const auto hi = coord+1 == std::size_t(dims[d]) ? i-wrap : i+stride;
                maximum = fmax(maximum, fmax(cells[lo][Energy], cells[hi][Energy]));
                stride *= dims[d];
            }
            pressure = thermal > gm1*c.eta*maximum ? thermal :
                       fmax(u[Entropy]*pow(rho, gm1)*entropy_factor, floor);
        }
    }
    w[i] = {rho, u[X]/rho, u[Y]/rho, u[Z]/rho, pressure, u[Entropy]/rho};
}

__global__ void scale_state(State* cells, const State* w, std::size_t n,
                            HydroConfig3D c, double ratio, double cooling, double a_power) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto& u = cells[i];
    for (int d = X; d <= Z; ++d) u[d] *= ratio;
    if (c.gas == GasKind3D::Adiabatic) {
        const double gm1 = c.gamma-1;
        const double p = w[i][Pressure]*cooling;
        u[Energy] = p/gm1 + kinetic(u);
        u[Entropy] = p*pow(u[Density], -gm1)*a_power;
    }
}

__global__ void average_stage(State* cells, const State* stage, std::size_t n, int components) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n)
        for (int k = 0; k < components; ++k)
            cells[i][k] = 0.5*(cells[i][k]+stage[i][k]);
}
}

void cuda_periodic_step(HydroSlabExchange::State* host, std::array<int,3> dims, std::size_t n,
                        HydroConfig3D c, double dt, ScaleFactors3D a) {
    DeviceCells cells(n), primitive(n);
    const auto blocks = (n+127)/128;
    const auto bytes = n*sizeof(State);
    check(cudaMemcpy(cells.ptr, host, bytes, cudaMemcpyHostToDevice), "upload gas step");
    auto primitives = [&](const State* src, double epoch) {
        periodic_primitives<<<blocks,128>>>(src, primitive.ptr, dims, n, c, pow(epoch,-3*(c.gamma-1)));
        check(cudaGetLastError(), "recover gas pressure");
    };
    auto scale = [&](double from, double to) {
        const double ratio = from/to;
        scale_state<<<blocks,128>>>(cells.ptr, primitive.ptr, n, c, ratio,
                                    pow(ratio,3*(c.gamma-1)), pow(to,3*(c.gamma-1)));
        check(cudaGetLastError(), "apply gas expansion");
    };
    if (a.start != a.midpoint) {
        primitives(cells.ptr, a.start);
        scale(a.start, a.midpoint);
    }
    primitives(cells.ptr, a.midpoint);
    const double weight = dt/(a.midpoint*c.dx);
    if (c.order == 2) {
        DeviceCells stage(n);
        // Each thread writes its own stage value directly from the original state.
        update<<<blocks,128>>>(stage.ptr, cells.ptr, primitive.ptr, dims, 0, n, c, weight);
        check(cudaGetLastError(), "first RK2 flux");
        primitives(stage.ptr, a.midpoint);
        average_stage<<<blocks,128>>>(cells.ptr, stage.ptr, n, c.gas == GasKind3D::Adiabatic ? Components : Energy);
        check(cudaGetLastError(), "average RK2 stage");
    }
    update<<<blocks,128>>>(cells.ptr, cells.ptr, primitive.ptr, dims, 0, n, c, c.order == 2 ? 0.5*weight : weight);
    check(cudaGetLastError(), "final gas flux");
    if (c.gas == GasKind3D::Adiabatic) {
        primitives(cells.ptr, a.midpoint);
        scale(a.midpoint, a.midpoint);
    }
    if (a.midpoint != a.end) {
        primitives(cells.ptr, a.midpoint);
        scale(a.midpoint, a.end);
    }
    check(cudaMemcpy(host, cells.ptr, bytes, cudaMemcpyDeviceToHost), "download gas step");
}


void cuda_add_fluxes(HydroSlabExchange::State* target, const HydroSlabExchange::State* primitive,
                     std::array<int,3> dims, std::size_t begin, std::size_t end,
                     HydroConfig3D config, double weight) {
    const std::size_t owned = end-begin, padded = end+begin;
    DeviceCells cells(owned), states(padded);
    check(cudaMemcpy(cells.ptr, target+begin, owned*sizeof(State), cudaMemcpyHostToDevice), "upload gas");
    check(cudaMemcpy(states.ptr, primitive, padded*sizeof(State), cudaMemcpyHostToDevice), "upload primitives");
    update<<<(owned+127)/128, 128>>>(cells.ptr, cells.ptr, states.ptr, dims, begin, end, config, weight);
    check(cudaGetLastError(), "launch gas update");
    check(cudaMemcpy(target+begin, cells.ptr, owned*sizeof(State), cudaMemcpyDeviceToHost), "download gas");
}
}
