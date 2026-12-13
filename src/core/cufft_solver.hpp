#pragma once
#include <cstddef>
#include <memory>

namespace svcore {
class CufftSolver {
public:
    CufftSolver(int nx, int ny, int nz, const double* green, std::size_t modes);
    ~CufftSolver();
    void apply(double* host);

private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};
}
