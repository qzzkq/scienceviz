#include "core/hydro3d.hpp"
#include "core/sim1d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using svcore::Field;
using svcore::GasKind3D;
using svcore::Grid3D;
using svcore::Hydro3D;
using svcore::HydroConfig3D;

constexpr std::array<Field, 3> kMomentum{Field::MomX, Field::MomY, Field::MomZ};
constexpr std::array<Field, 6> kFields{
    Field::Rho, Field::MomX, Field::MomY, Field::MomZ, Field::Energy, Field::Entropy,
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Visit>
void visit_cells(const Grid3D& grid, Visit visit) {
    for (int z = 0; z < grid.nz(); ++z)
        for (int y = 0; y < grid.ny(); ++y)
            for (int x = 0; x < grid.nx(); ++x)
                visit(x, y, z);
}

void set_adiabatic_cell(Grid3D& grid, int x, int y, int z, double rho,
                        std::array<double, 3> v, double p, double gamma, double a = 1.0) {
    const double gm1 = gamma - 1;
    grid.at(Field::Rho, x, y, z) = rho;
    double v2 = 0;
    for (int d = 0; d < 3; ++d) {
        grid.at(kMomentum[d], x, y, z) = rho * v[d];
        v2 += v[d] * v[d];
    }
    grid.at(Field::Energy, x, y, z) = p / gm1 + 0.5 * rho * v2;
    grid.at(Field::Entropy, x, y, z) = p * std::pow(rho, -gm1) * std::pow(a, 3 * gm1);
}

void test_sod(bool cuda = false) {
    svcore::Config1D c1;
    c1.cells = 96;
    c1.boundary = "periodic";
    HydroConfig3D c3;
    c3.cuda_flux = cuda;
    c3.dx = c1.length / c1.cells;
    c3.gamma = c1.gamma;
    // У существующего C++-решателя 1D давление определяется по полной энергии.
    c3.dual_energy = false;
    const Hydro3D hydro(c3);
    for (int axis = 0; axis < 3; ++axis) {
        for (int transverse : {1, 3}) {
            std::array<int, 3> shape{transverse, transverse, transverse};
            shape[axis] = c1.cells;
            Grid3D grid(shape[0], shape[1], shape[2], transverse == 1 ? 1 : 2);
            svcore::Sim1D line(c1);
            visit_cells(grid, [&](int x, int y, int z) {
                const std::array<int, 3> coord{x, y, z};
                const bool left = coord[axis] < c1.cells / 2;
                set_adiabatic_cell(grid, x, y, z, left ? 1.0 : 0.125, {},
                                   left ? 1.0 : 0.1, c3.gamma);
            });
            const double mass_before = grid.sum_own(Field::Rho);
            const double end = 0.2;
            while (line.time() < end) {
                const double dt = std::min({line.timestep(), hydro.timestep(grid), end - line.time()});
                line.step(dt);
                hydro.step(grid, dt);
            }
            std::array<double, 3> error{};
            visit_cells(grid, [&](int x, int y, int z) {
                const std::array<int, 3> coord{x, y, z};
                const auto& u = line.cells()[coord[axis]];
                error[0] = std::max(error[0], std::abs(u.rho - grid.at(Field::Rho, x, y, z)));
                error[1] = std::max(error[1], std::abs(u.mom - grid.at(kMomentum[axis], x, y, z)));
                error[2] = std::max(error[2], std::abs(u.energy - grid.at(Field::Energy, x, y, z)));
                for (int d = 0; d < 3; ++d) {
                    if (d != axis)
                        require(std::abs(grid.at(kMomentum[d], x, y, z)) < 1e-12,
                                "Поперечный импульс в задаче Сода");
                }
            });
            const double mass_error = std::abs(grid.sum_own(Field::Rho) / mass_before - 1);
            std::cout << "Sod " << "xyz"[axis] << " transverse=" << transverse
                      << " steps=" << line.steps() << " max_abs(rho,mom,E)="
                      << error[0] << ',' << error[1] << ',' << error[2]
                      << " rel_mass=" << mass_error << '\n';
            require(*std::max_element(error.begin(), error.end()) < 2e-6,
                    "3D и 1D на трубе Сода разошлись");
            require(mass_error < 2e-7, "Масса трубы Сода изменилась");
        }
    }
}

void test_uniform_expansion() {
    const HydroConfig3D c;
    const Hydro3D hydro(c);
    Grid3D grid(5, 4, 3, 1);
    grid.fill(Field::Phi, 42.0f);
    const double a0 = 0.25;
    const double a1 = 0.5;
    const std::array<double, 3> v{0.25, -0.5, 0.75};
    visit_cells(grid, [&](int x, int y, int z) {
        set_adiabatic_cell(grid, x, y, z, 2.0, v, 0.5, c.gamma, a0);
    });
    const double entropy = grid.at(Field::Entropy, 0, 0, 0);
    const double speed = 3 * std::sqrt(c.gamma * 0.5 / 2.0) + 1.5;
    const double dt = hydro.timestep(grid, a0);
    require(std::abs(dt - c.cfl * a0 * c.dx / speed) < 1e-14, "Трёхмерное ограничение CFL");
    require(hydro.timestep(grid, a0, 10.0) == c.max_dlna / 10.0, "Ограничение по dln(a)");
    hydro.step(grid, dt, {a0, 0.375, a1});
    visit_cells(grid, [&](int x, int y, int z) {
        require(grid.at(Field::Rho, x, y, z) == 2.0f, "Плотность однородного газа");
        const double ratio = a0 / a1;
        double v2 = 0;
        for (int d = 0; d < 3; ++d) {
            const double v_end = v[d] * ratio;
            require(grid.at(kMomentum[d], x, y, z) == 2.0 * v_end, "Трение Хаббла");
            v2 += v_end * v_end;
        }
        const double expected = 0.5 * std::pow(ratio, 3 * (c.gamma - 1)) / (c.gamma - 1) + v2;
        require(std::abs(grid.at(Field::Energy, x, y, z) - expected) < 1e-7, "Остывание газа");
        require(std::abs(grid.at(Field::Entropy, x, y, z) - entropy) < 1e-8, "Энтропия газа");
        require(grid.at(Field::Phi, x, y, z) == 42.0f, "Поле потенциала");
    });
    for (Field f : kFields)
        require(grid.at(f, -1, -1, -1) == grid.at(f, 4, 3, 2), "Периодическое гало газа");
}

void test_dust_and_isothermal() {
    Grid3D grid(8, 1, 1, 1);
    visit_cells(grid, [&](int x, int y, int z) {
        grid.at(Field::Rho, x, y, z) = x < 4 ? 1.25f : 0.75f;
    });
    HydroConfig3D c;
    c.gas = GasKind3D::Dust;
    c.order = 1;
    const Hydro3D dust(c);
    require(std::isinf(dust.timestep(grid)), "CFL пыли в покое");
    dust.step(grid, 1.0);
    require(grid.at(Field::Rho, 3, 0, 0) == 1.25f && grid.at(Field::Rho, 4, 0, 0) == 0.75f,
            "Поток пыли в покое");

    c.gas = GasKind3D::Isothermal;
    c.sound_speed = 2.0;
    const Hydro3D iso(c);
    const double dt = iso.timestep(grid);
    require(dt == c.cfl * c.dx / c.sound_speed, "CFL изотермического газа");
    iso.step(grid, dt);
    require(grid.at(Field::MomX, 3, 0, 0) > 0 && grid.at(Field::MomX, 4, 0, 0) > 0,
            "Изотермический поток направлен по перепаду давления");
    require(std::abs(grid.sum_own(Field::Rho) - 8.0) < 1e-14, "Масса изотермического газа");
}

// Данные для сверки с Python. Строки идут в порядке z, y, x.
void dump_grid(const Grid3D& grid) {
    visit_cells(grid, [&](int x, int y, int z) {
        for (Field f : kFields) std::cout << grid.at(f, x, y, z) << ' ';
        std::cout << '\n';
    });
}

void dump_reference_case() {
    HydroConfig3D c;
    c.dx = 0.5;
    const Hydro3D hydro(c);
    Grid3D grid(8, 7, 6, 2);
    const double a0 = 0.25;
    const double dt = 0.001953125;
    visit_cells(grid, [&](int x, int y, int z) {
        const double rho = 1 + (x - 3) / 32.0 + (y - 4) / 64.0 + (z - 1) / 16.0;
        const std::array<double, 3> v{(y - 3) / 16.0, (z - 1) / 8.0, (x - 5) / 32.0};
        const double p = x < 4 ? 0.25 + y / 32.0 : 1e-6;
        set_adiabatic_cell(grid, x, y, z, rho, v, p, c.gamma, a0);
    });
    std::cout << std::setprecision(17);
    std::cout << grid.nx() << ' ' << grid.ny() << ' ' << grid.nz() << ' ' << c.dx << ' '
              << c.gamma << ' ' << dt << ' ' << a0 << ' '
              << hydro.timestep(grid, a0, 1 / a0) << ' ' << hydro.timestep(grid, a0) << '\n';
    dump_grid(grid);
    hydro.step(grid, dt, {a0, a0 + dt / 2, a0 + dt});
    dump_grid(grid);
}

Grid3D wave_grid(int n) {
    Grid3D grid(n, n, n, 2);
    visit_cells(grid, [&](int x, int y, int z) {
        const double phase = (2 * std::acos(-1.0)/n) * (x+2*y+3*z);
        const double rho = 1 + 0.1*std::sin(phase);
        const double v = 0.2*std::cos(phase);
        set_adiabatic_cell(grid, x, y, z, rho, {v, -0.5*v, 2*v}, 0.3*rho, 5.0/3, 1.0);
    });
    return grid;
}

// Delay both RK2 z transfers until the x/y fluxes have been applied.
// Poison the ghost planes so a premature z read cannot silently pass.
void test_deferred_flux_exchange() {
    struct PeriodicExchange final : svcore::HydroSlabExchange {
        mutable bool pending = false;
        mutable int completed = 0;

        void exchange(State* first, std::size_t plane, int nz, int depth) const override {
            require(!pending, "unfinished z exchange");
            auto* end = first + plane * nz;
            if (depth == 1) {
                std::copy_n(first, plane, end);
                std::copy_n(end - plane, plane, first - plane);
            } else {
                require(depth == 2, "unexpected halo depth");
                pending = true;
                State invalid{};
                invalid.fill(std::numeric_limits<double>::quiet_NaN());
                std::fill_n(first - 2 * plane, 2 * plane, invalid);
                std::fill_n(end, 2 * plane, invalid);
            }
        }

        void finish_flux_exchange(State* first, std::size_t plane, int nz) const override {
            require(pending, "z exchange was already complete");
            auto* end = first + plane * nz;
            std::copy_n(first, 2 * plane, end);
            std::copy_n(end - 2 * plane, 2 * plane, first - 2 * plane);
            pending = false;
            ++completed;
        }

        void refresh_gas_halo(Grid3D& grid) const override {
            for (auto field : kFields) grid.fill_halo_periodic(field);
        }
    } exchange;

    // Exercise the OpenMP loops above the 16,384-cell threshold.
    auto reference = wave_grid(27);
    auto slab = reference;
    Hydro3D().step(reference, 0.05);
    Hydro3D({}, &exchange).step(slab, 0.05);
    require(!exchange.pending && exchange.completed == 2, "both RK2 exchanges must complete");
    for (auto field : kFields)
        for (std::size_t i = 0; i < slab.total_count(); ++i)
            require(std::abs(slab.data(field)[i] - reference.data(field)[i]) <= 1e-6,
                    "delayed z exchange changed the solution");
}

void compare_cuda_step() {
    for (auto gas : {GasKind3D::Dust, GasKind3D::Isothermal, GasKind3D::Adiabatic}) {
        for (int order : {1, 2}) {
            auto cpu = wave_grid(32);
            auto gpu = cpu;
            HydroConfig3D c;
            c.gas = gas;
            c.sound_speed = 0.5;
            c.order = order;
            Hydro3D(c).step(cpu, 0.05, {1, 1.001, 1.002});
            c.cuda_flux = true;
            Hydro3D(c).step(gpu, 0.05, {1, 1.001, 1.002});
            for (auto field : kFields)
                for (std::size_t i = 0; i < cpu.total_count(); ++i)
                    require(std::abs(cpu.data(field)[i] - gpu.data(field)[i]) <= 1e-6,
                            "CUDA gas step differs from CPU");
        }
    }
}

void benchmark_step(bool cuda) {
    auto grid = wave_grid(64);
    HydroConfig3D config;
    config.cuda_flux = cuda;
    Hydro3D hydro(config);
    hydro.step(grid, 0.05); // Warm up the allocator, runtime and device.
    for (int step = 0; step < 7; ++step) {
        const auto start = std::chrono::steady_clock::now();
        hydro.step(grid, 0.05);
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now()-start;
        std::cout << elapsed.count() << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--dump-reference") {
            dump_reference_case();
        } else if (argc == 2 && std::string(argv[1]) == "--compare-cuda") {
            compare_cuda_step();
            test_sod(true);
        } else if (argc == 2 && std::string(argv[1]) == "--benchmark-cpu") {
            benchmark_step(false);
        } else if (argc == 2 && std::string(argv[1]) == "--benchmark-cuda") {
            benchmark_step(true);
        } else {
            test_sod();
            test_uniform_expansion();
            test_dust_and_isothermal();
            test_deferred_flux_exchange();
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
