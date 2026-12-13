#include "core/poisson3d.hpp"

#include <fftw3.h>
#ifdef SV_CUFFT
#include "core/cufft_solver.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace svcore {
namespace {

struct FftwFree {
    void operator()(void* ptr) const { fftw_free(ptr); }
};

struct FftwDestroy {
    void operator()(fftw_plan plan) const { fftw_destroy_plan(plan); }
};

std::vector<double> laplacian_magnitudes(int size, int modes, double dx) {
    const double pi = std::acos(-1.0);
    std::vector<double> result(modes);
    for (int k = 0; k < modes; ++k) {
        const double value = 2 * std::sin(pi * std::min(k, size - k) / size) / dx;
        result[k] = value * value;
    }
    return result;
}

}  // namespace

struct Poisson3D::Workspace {
    Workspace(const Grid3D& grid, double dx, bool use_cufft)
        : nx(grid.nx()), ny(grid.ny()), nz(grid.nz()),
          count(grid.own_count()),
          mode_count(static_cast<std::size_t>(nz) * ny * (nx / 2 + 1)),
          real(fftw_alloc_real(count)), modes(nullptr),
          green(mode_count) {
        if (!real) throw std::bad_alloc();
        const auto lx = laplacian_magnitudes(nx, nx / 2 + 1, dx);
        const auto ly = laplacian_magnitudes(ny, ny, dx);
        const auto lz = laplacian_magnitudes(nz, nz, dx);
        // FFTW использует ненормированное обратное преобразование.
        std::size_t i = 0;
        for (double z : lz) {
            for (double y : ly) {
                for (double x : lx) {
                    if (i != 0) green[i] = -1 / ((x + y + z) * count);
                    ++i;
                }
            }
        }
        if (use_cufft) {
#ifdef SV_CUFFT
            gpu = std::make_unique<CufftSolver>(nx, ny, nz, green.data(), mode_count);
            green.clear();
            green.shrink_to_fit();
            return;
#else
            throw std::invalid_argument("cuFFT requires SV_CUFFT=ON");
#endif
        }
        modes.reset(fftw_alloc_complex(mode_count));
        if (!modes) throw std::bad_alloc();
        forward.reset(fftw_plan_dft_r2c_3d(nz, ny, nx, real.get(), modes.get(), FFTW_ESTIMATE));
        inverse.reset(fftw_plan_dft_c2r_3d(nz, ny, nx, modes.get(), real.get(), FFTW_ESTIMATE));
        if (!forward || !inverse) throw std::runtime_error("Poisson3D: не удалось создать планы FFTW");

    }

#ifdef SV_CUFFT
    std::unique_ptr<CufftSolver> gpu;
#endif
    int nx, ny, nz;
    std::size_t count, mode_count;
    std::unique_ptr<double, FftwFree> real;
    std::unique_ptr<fftw_complex, FftwFree> modes;
    std::vector<double> green;
    std::unique_ptr<std::remove_pointer_t<fftw_plan>, FftwDestroy> forward, inverse;
};

Poisson3D::Poisson3D(const Grid3D& grid, double dx, bool use_cufft) {
    if (grid.empty() || !std::isfinite(dx) || dx <= 0)
        throw std::invalid_argument("Poisson3D: неверная сетка или dx");
    work_ = std::make_unique<Workspace>(grid, dx, use_cufft);
}

Poisson3D::~Poisson3D() = default;

void Poisson3D::solve(Grid3D& grid, double coefficient) {
    const auto& w = *work_;
    if (grid.nx() != w.nx || grid.ny() != w.ny || grid.nz() != w.nz || !std::isfinite(coefficient))
        throw std::invalid_argument("Poisson3D: неверная сетка или коэффициент источника");

    double* real = w.real.get();
    const double mean = grid.sum_own(Field::Rho) / w.count;
    if (!std::isfinite(mean)) throw std::invalid_argument("Poisson3D: нечисловая плотность");
    const GridScalar* rho = grid.data(Field::Rho);
    std::size_t i = 0;
    for (int z = 0; z < w.nz; ++z) {
        for (int y = 0; y < w.ny; ++y) {
            const auto row = grid.index(0, y, z);
            for (int x = 0; x < w.nx; ++x) real[i++] = coefficient * (rho[row + x] - mean);
        }
    }
#ifdef SV_CUFFT
    if (w.gpu) w.gpu->apply(real);
    else
#endif
    {
        fftw_execute(w.forward.get());
        auto* modes = w.modes.get();
        modes[0][0] = modes[0][1] = 0;
        for (i = 1; i < w.mode_count; ++i) {
            modes[i][0] *= w.green[i];
            modes[i][1] *= w.green[i];
        }
        fftw_execute(w.inverse.get());
    }
    for (i = 0; i < w.count; ++i) {
        if (!std::isfinite(real[i]) || std::abs(real[i]) > std::numeric_limits<GridScalar>::max())
            throw std::overflow_error("Poisson3D: результат вне диапазона GridScalar");
    }

    GridScalar* phi = grid.data(Field::Phi);
    i = 0;
    for (int z = 0; z < w.nz; ++z) {
        for (int y = 0; y < w.ny; ++y) {
            const auto row = grid.index(0, y, z);
            for (int x = 0; x < w.nx; ++x) phi[row + x] = static_cast<GridScalar>(real[i++]);
        }
    }
    grid.fill_halo_periodic(Field::Phi);
}

}  // namespace svcore
