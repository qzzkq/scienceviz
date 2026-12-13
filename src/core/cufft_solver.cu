#include "core/cufft_solver.hpp"
#include <cufft.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace svcore {
namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void check(cufftResult code) {
    if (code != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT error " + std::to_string(code));
}

__global__ void filter(cufftDoubleComplex* modes, const double* green, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        modes[i].x *= green[i];
        modes[i].y *= green[i];
    }
}
}

struct CufftSolver::Storage {
    double* real = nullptr;
    double* green = nullptr;
    cufftDoubleComplex* spectrum = nullptr;
    cufftHandle forward = 0, inverse = 0;
    std::size_t bytes, modes;
    ~Storage() {
        if (inverse) cufftDestroy(inverse);
        if (forward) cufftDestroy(forward);
        cudaFree(spectrum);
        cudaFree(green);
        cudaFree(real);
    }
};

CufftSolver::CufftSolver(int nx, int ny, int nz, const double* green, std::size_t modes)
    : storage_(std::make_unique<Storage>()) {
    auto& w = *storage_;
    w.bytes = sizeof(double)*nx*ny*nz;
    w.modes = modes;
    check(cudaMalloc(&w.real, w.bytes));
    check(cudaMalloc(&w.green, modes*sizeof(double)));
    check(cudaMalloc(&w.spectrum, modes*sizeof(cufftDoubleComplex)));
    check(cudaMemcpy(w.green, green, modes*sizeof(double), cudaMemcpyHostToDevice));
    check(cufftPlan3d(&w.forward, nz, ny, nx, CUFFT_D2Z));
    check(cufftPlan3d(&w.inverse, nz, ny, nx, CUFFT_Z2D));
}
CufftSolver::~CufftSolver() = default;

void CufftSolver::apply(double* host) {
    auto& w = *storage_;
    check(cudaMemcpy(w.real, host, w.bytes, cudaMemcpyHostToDevice));
    check(cufftExecD2Z(w.forward, w.real, w.spectrum));
    filter<<<(w.modes+255)/256,256>>>(w.spectrum, w.green, w.modes);
    check(cudaGetLastError());
    check(cufftExecZ2D(w.inverse, w.spectrum, w.real));
    check(cudaMemcpy(host, w.real, w.bytes, cudaMemcpyDeviceToHost));
}
}
