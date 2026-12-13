#pragma once

#include "core/grid.hpp"

#include <memory>

namespace svcore {

// Периодическое решение Δφ = coefficient * (rho - mean(rho)), mean(φ) = 0.
// Рабочие массивы и планы FFTW переиспользуются при каждом решении.
class Poisson3D {
public:
    Poisson3D(const Grid3D& grid, double dx, bool use_cufft = false);
    ~Poisson3D();

    void solve(Grid3D& grid, double coefficient);

private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
};

}  // namespace svcore
