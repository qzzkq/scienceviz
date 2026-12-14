// Native part of scripts/benchmark_hydro_lan.py. The reference grids are
// initialized once, then shared read-only by the two local self-test workers.
#include "hydro_lan_exchange.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <omp.h>

#ifdef _WIN32
#define LAN_EXPORT extern "C" __declspec(dllexport)
#else
#define LAN_EXPORT extern "C"
#endif

namespace {
using namespace hydro_lan;
using svcore::Hydro3D;

constexpr int n = 256;
constexpr int max_steps = 7;
constexpr double a = 0.02;
constexpr double dt = 5e-5;
constexpr svcore::ScaleFactors3D scale{a, a, a};
std::unique_ptr<Grid3D> initial;
std::unique_ptr<Grid3D> reference;
int loaded = 0;
int steps = 0;

// Keep this layout in sync with the ctypes definition.
struct Result {
    double elapsed[max_steps];
    double exchange[max_steps];
    double mass;
    double own_error;
    double halo_error;
    int rounds;
    int bytes;
};

void configure_threads(int count) {
    omp_set_dynamic(0);
    omp_set_num_threads(count);
    int actual = 0;
#pragma omp parallel
    {
#pragma omp single
        actual = omp_get_num_threads();
    }
    if (count != actual) throw std::runtime_error("unexpected OpenMP thread count");
}

void synchronize(Transfer transfer) {
    char sent = 'S', received = 0;
    if (transfer(&sent, &received, 1) || sent != received)
        throw std::runtime_error("peer synchronization failed");
}

void compare(const Grid3D& slab, int start, Result& result) {
    for (auto field : kGasFields) {
        for (int z = -2; z < slab.nz() + 2; ++z) {
            for (int y = -2; y < n + 2; ++y) {
                for (int x = -2; x < n + 2; ++x) {
                    const double diff = std::abs(double(slab.at(field, x, y, z)) -
                                                 reference->at(field, x, y, z + start));
                    if (!std::isfinite(diff)) throw std::runtime_error("nonfinite gas field");
                    auto& error = slab.contains_own(x, y, z) ? result.own_error : result.halo_error;
                    error = std::max(error, diff);
                }
            }
        }
    }
}

template <typename Function>
int checked(Function fn) {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
}  // namespace

// The caller has already verified the file size, header and SHA-256.
LAN_EXPORT int put_field(int k, const float* data) {
    return checked([&] {
        if (!data || k != loaded || k >= int(kGasFields.size()))
            throw std::invalid_argument("unexpected input field");
        if (k == 0) initial = std::make_unique<Grid3D>(n, n, n, 2);
        auto* dst = initial->data(kGasFields[k]);
        for (int z = 0; z < n; ++z) {
            for (int y = 0; y < n; ++y) {
                std::copy_n(data, n, dst + initial->index(0, y, z));
                data += n;
            }
        }
        ++loaded;
    });
}

LAN_EXPORT int prepare_reference(int threads, int count, Result* result) {
    return checked([&] {
        if (loaded != int(kGasFields.size()) || count < 1 || count > max_steps)
            throw std::invalid_argument("invalid inputs or step count");
        configure_threads(threads);
        *result = {};
        result->mass = initial->sum_own(Field::Rho);
        reference = std::make_unique<Grid3D>(*initial);
        Hydro3D hydro;
        if (!(hydro.timestep(*reference, a) >= dt))
            throw std::runtime_error("initial CFL limit exceeded");
        hydro.step(*reference, dt, scale);
        for (int i = 0; i < count; ++i) {
            const auto start = Clock::now();
            hydro.step(*reference, dt, scale);
            result->elapsed[i] = ms(start);
        }
        steps = count;
    });
}

LAN_EXPORT int measure_slab(int z0, int nz, int threads, int overlap, Transfer transfer, Result* result) {
    return checked([&] {
        if (!steps || nz < 3 || nz > n - 3 || (z0 != 0 && z0 != n - nz))
            throw std::invalid_argument("invalid slab");
        configure_threads(threads);
        *result = {};
        Grid3D slab(n, n, nz, 2);
        for (auto field : kGasFields) {
            std::copy_n(initial->data(field) + initial->z_plane_offset(z0), slab.plane_count() * nz,
                        slab.data(field) + slab.z_plane_offset(0));
        }
        Link link(transfer, slab, overlap != 0, a);
        link.refresh_gas_halo(slab);
        Hydro3D hydro({}, &link);
        synchronize(transfer);
        hydro.step(slab, dt, scale);
        synchronize(transfer);
        for (int i = 0; i < steps; ++i) {
            link.exchange_ms = 0;
            link.calls = link.bytes = 0;
            const auto start = Clock::now();
            hydro.step(slab, dt, scale);
            result->elapsed[i] = ms(start);
            result->exchange[i] = link.exchange_ms;
            if (i && (result->rounds != link.calls || result->bytes != link.bytes))
                throw std::runtime_error("inconsistent traffic across steps");
            result->rounds = link.calls;
            result->bytes = link.bytes;
        }
        result->mass = slab.sum_own(Field::Rho);
        compare(slab, z0, *result);
    });
}
