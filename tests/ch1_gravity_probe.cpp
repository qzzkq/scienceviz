#include "core/hydro3d.hpp"
#include "core/poisson3d.hpp"

#include <array>
#include <fstream>
#include <stdexcept>
#include <string>

int main() {
    using namespace svcore;
    constexpr int n = 32;
    constexpr double dx = 2.0, epoch = 0.1, matter = 0.3175;
    constexpr std::array fields{Field::MomX, Field::MomY, Field::MomZ};
    HydroConfig3D config;
    config.dx = dx;
    config.gas = GasKind3D::Dust;
    Hydro3D hydro(config);
    Grid3D grid(n, n, n, 2);
    Poisson3D poisson(grid, dx);
    for (const std::string name : {"mode", "uniform"}) {
        grid.fill_all(0);
        std::ifstream density(name + "-rho.bin", std::ios::binary);
        for (int z = 0; z < n; ++z) {
            for (int y = 0; y < n; ++y) {
                for (int x = 0; x < n; ++x) {
                    auto& rho = grid.at(Field::Rho, x, y, z);
                    if (!density.read(reinterpret_cast<char*>(&rho), sizeof(rho))) {
                        throw std::runtime_error("incomplete density");
                    }
                }
            }
        }
        poisson.solve(grid, 1.5 * matter / epoch);
        std::ofstream phi(name + "-phi.bin", std::ios::binary);
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    const float value = grid.at(Field::Phi, x, y, z);
                    phi.write(reinterpret_cast<const char*>(&value), sizeof(value));
                }
        phi.close();
        if (!phi) throw std::runtime_error("incomplete potential");
        // From rest at a fixed epoch, the momentum change per unit time gives rho*g.
        hydro.gravity_kick(grid, 1.0, epoch, epoch);
        std::ofstream acceleration(name + "-acceleration.bin", std::ios::binary);
        for (const auto field : fields) {
            for (int z = 0; z < n; ++z) {
                for (int y = 0; y < n; ++y) {
                    for (int x = 0; x < n; ++x) {
                        const double value = static_cast<double>(grid.at(field, x, y, z)) /
                                             grid.at(Field::Rho, x, y, z);
                        acceleration.write(reinterpret_cast<const char*>(&value), sizeof(value));
                    }
                }
            }
        }
        acceleration.close();
        if (!acceleration) throw std::runtime_error("incomplete acceleration");
    }
}
