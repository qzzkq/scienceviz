#include "core/sim3d.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

using svcore::Field;
using svcore::Grid3D;

void require_close(double actual, double expected, double tolerance, const char* message) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << std::setprecision(17) << "actual=" << actual << " expected=" << expected << '\n';
        throw std::runtime_error(message);
    }
}

void test_cosmology() {
    for (double omega_m : {0.3175, 1.0}) {
        const svcore::Cosmology cosmology(omega_m);
        for (double a : {0.02, 0.1, 0.5, 1.0}) {
            const double t = cosmology.t_of_a(a);
            require_close(cosmology.a_of_t(t), a, 2e-15, "Обратимость a(t) и t(a)");
            const double h = (cosmology.a_of_t(t + t * 1e-5) -
                              cosmology.a_of_t(t - t * 1e-5)) / (2e-5 * t * a);
            require_close(h / cosmology.hubble(a), 1.0, 1e-9, "H = (da/dt)/a");
        }
    }
}

void test_poisson(bool gpu = false) {
    Grid3D grid(8, 7, 6, 2);
    const double dx = 0.5;
    const double coefficient = 3.0;
    const double pi = std::acos(-1.0);
    const double kx = 2 * pi / grid.nx();
    const double ky = 4 * pi / grid.ny();
    const double kz = 2 * pi / grid.nz();
    const double lambda = -4 * (std::pow(std::sin(kx / 2), 2) +
                                std::pow(std::sin(ky / 2), 2) +
                                std::pow(std::sin(kz / 2), 2)) / (dx * dx);
    for (int z = 0; z < grid.nz(); ++z)
        for (int y = 0; y < grid.ny(); ++y)
            for (int x = 0; x < grid.nx(); ++x)
                grid.at(Field::Rho, x, y, z) = 2 + 0.5 * std::cos(kx*x + ky*y + kz*z);
    svcore::Poisson3D poisson(grid, dx, gpu);
    poisson.solve(grid, coefficient);
    for (int z = 0; z < grid.nz(); ++z)
        for (int y = 0; y < grid.ny(); ++y)
            for (int x = 0; x < grid.nx(); ++x)
                require_close(grid.at(Field::Phi, x, y, z),
                              coefficient * 0.5 * std::cos(kx*x + ky*y + kz*z) / lambda,
                              2e-7, "Дискретная мода Пуассона");
    require_close(grid.at(Field::Phi, -1, -1, -1),
                  grid.at(Field::Phi, grid.nx()-1, grid.ny()-1, grid.nz()-1), 0,
                  "Периодическое гало потенциала");
    grid.fill(Field::Rho, 3.0f);
    poisson.solve(grid, coefficient);
    for (std::size_t i = 0; i < grid.total_count(); ++i)
        require_close(grid.data(Field::Phi)[i], 0, 0, "Нулевая мода Пуассона");
}

void test_simulation() {
    Grid3D grid(8, 1, 1, 1);
    const double k = 2 * std::acos(-1.0) / grid.nx();
    for (int x = 0; x < grid.nx(); ++x)
        grid.at(Field::Rho, x, 0, 0) = 1 + 0.25 * std::cos(k * x);
    svcore::HydroConfig3D c;
    c.gas = svcore::GasKind3D::Dust;
    svcore::Cosmology cosmology;
    svcore::Sim3D sim(grid, c, cosmology, 0.1);
    const double initial_mass = sim.mass();
    const double target = sim.time() + 1e-5;
    sim.step_towards(target);
    require_close(sim.time(), target, 0, "Остановка на времени снимка");
    require_close(sim.mass(), initial_mass, 2e-7, "Масса после полукиков и газового шага");
    const double acceleration = -0.25 * cosmology.four_pi_g() * std::sin(k) * std::sin(k) /
                                (4 * std::pow(std::sin(k / 2), 2) * 0.1 * 0.1);
    const double velocity = sim.grid().at(Field::MomX, 1, 0, 0) /
                            sim.grid().at(Field::Rho, 1, 0, 0);
    require_close(velocity / (acceleration * 1e-5), 1.0, 1e-3, "Ускорение к максимуму плотности");
}

}  // namespace

int main() {
    try {
        test_cosmology();
        test_poisson();
#ifdef SV_CUFFT
        test_poisson(true);
#endif
        test_simulation();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
