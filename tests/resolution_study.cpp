#include "core/sim3d.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace svcore;

// Same two periodic Fourier modes at cell centres on every grid.
Grid3D initial(int n) {
    Grid3D grid(n, n, n, 2);
    const double dk = 2*std::acos(-1.0)/n;
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                const double angle = dk*(x+2*y+z+2);
                const double rho = 1 + 0.05*std::cos(angle) + 0.01*std::sin(2*angle);
                const double p = 0.01*rho;
                grid.at(Field::Rho,x,y,z) = rho;
                grid.at(Field::Energy,x,y,z) = 1.5*p;
                grid.at(Field::Entropy,x,y,z) = p*std::pow(rho,-2.0/3)*0.01;
            }
    return grid;
}

int main(int argc, char** argv) {
    if (argc != 3) throw std::invalid_argument("resolution_study N cpu|gpu");
    const int n = std::stoi(argv[1]);
    const std::string mode(argv[2]);
    if (n < 8 || (mode != "cpu" && mode != "gpu")) return 1;
    HydroConfig3D c;
    c.dx = 64.0/n;
    c.cuda_flux = mode == "gpu";
    Cosmology cosmo;
    Sim3D sim(initial(n), c, cosmo, 0.1, c.cuda_flux);
    const double mass0 = sim.mass();
    std::vector<double> times;
    double drift = 0;
    for (int i = 1; i <= 4; ++i) {
        const double end = cosmo.t_of_a(0.1 + i*0.0008);
        const auto start = std::chrono::steady_clock::now();
        sim.step_towards(end);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now()-start;
        if (sim.time() != end) throw std::runtime_error("CFL shortened the prescribed step");
        if (i > 1) times.push_back(elapsed.count());
        drift = std::max(drift, std::abs(sim.mass()/mass0-1));
    }
    std::sort(times.begin(), times.end());
    double first = 0, second = 0;
    const double dk = 2*std::acos(-1.0)/n;
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                const double angle = dk*(x+2*y+z+2);
                const double delta = sim.grid().at(Field::Rho,x,y,z)-1;
                first += std::cos(angle)*delta;
                second += std::sin(2*angle)*delta;
            }
    const double norm = 2.0/sim.grid().own_count();
    std::cout << std::setprecision(16) << n << ',' << mode << ',' << times[1] << ','
              << drift << ',' << first*norm << ',' << second*norm << std::endl;
}
