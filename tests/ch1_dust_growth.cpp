#include "core/sim3d.hpp"

#include <array>
#include <fstream>
#include <stdexcept>
#include <utility>

// Four float32 input cubes in z,y,x order, followed by one output density cube.
int main(int argc, char** argv) {
    using namespace svcore;
    if (argc != 3) throw std::invalid_argument("usage: ch1_dust_growth input.bin final.bin");
    constexpr int n = 32;
    Grid3D grid(n, n, n, 2);
    std::ifstream input(argv[1], std::ios::binary);
    for (auto field : {Field::Rho, Field::MomX, Field::MomY, Field::MomZ})
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    float value;
                    if (!input.read(reinterpret_cast<char*>(&value), sizeof(value)))
                        throw std::runtime_error("incomplete input");
                    grid.at(field, x, y, z) = value;
                }
    HydroConfig3D config;
    config.dx = 2.0;
    config.gas = GasKind3D::Dust;
    Cosmology cosmology;
    Sim3D sim(std::move(grid), config, cosmology, 0.02);
    const double end = cosmology.t_of_a(0.25);
    while (sim.time() < end) sim.step_towards(end);

    std::ofstream output(argv[2], std::ios::binary);
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                const float rho = sim.grid().at(Field::Rho, x, y, z);
                output.write(reinterpret_cast<const char*>(&rho), sizeof(rho));
            }
    output.close();
    if (!output) throw std::runtime_error("incomplete output");
}
