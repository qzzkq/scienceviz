#include "core/hydro_block.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <omp.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace svcore {
extern double primitive_seconds;
extern double thermal_seconds;
}

int main(int argc, char** argv) try {
    using namespace svcore;
    using hydro_detail::kGasFields;
    if (argc != 3) throw std::invalid_argument("expected threads and steps");
    const int threads = std::stoi(argv[1]);
    const int steps = std::stoi(argv[2]);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int actual = 0;
#pragma omp parallel
    {
#pragma omp single
        actual = omp_get_num_threads();
    }
    if (actual != threads) throw std::runtime_error("OpenMP thread count mismatch");
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    constexpr int n = 256;
    constexpr double a = 0.02, dt = 5e-5;
    Grid3D grid(n, n, n, 2);
    for (auto f : kGasFields) {
        std::ifstream src(std::string(field_name(f)) + ".f32", std::ios::binary);
        src.seekg(12);
        for (int z=0; z<n; ++z) {
            for (int y=0; y<n; ++y) {
                auto* row = grid.data(f) + grid.index(0,y,z);
                src.read(reinterpret_cast<char*>(row), n * sizeof(float));
            }
        }
        if (!src || src.peek()!=EOF) throw std::runtime_error("invalid input field");
    }
    const double m0 = grid.sum_own(Field::Rho);
    Hydro3D hydro;
    if (!(hydro.timestep(grid,a) >= dt)) throw std::runtime_error("CFL limit exceeded");
    for (int i=0; i<=steps; ++i) {
        primitive_seconds = thermal_seconds = 0;
        const double start = omp_get_wtime();
        hydro.step(grid, dt, {a,a,a});
        const double elapsed = omp_get_wtime() - start;
        std::printf("%.9f %.9f %.9f\n",elapsed,primitive_seconds,thermal_seconds);
        std::fflush(stdout);
    }
    const double drift = std::abs(grid.sum_own(Field::Rho)/m0-1);
    if (!(drift < 1e-6)) throw std::runtime_error("mass drift");
    std::printf("%.16g\n",drift);
    for (auto f : kGasFields) {
        const auto count = grid.total_count();
        const auto* data = grid.data(f);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(data[i])) throw std::runtime_error("nonfinite field");
        }
        if (std::fwrite(data, sizeof(float), count, stdout)!=count) return 1;
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
