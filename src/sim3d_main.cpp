#include "core/sim3d.hpp"
#include "grid_volume.hpp"
#include "volume.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using svcore::Field;
using svcore::Grid3D;

double number(const char* text) {
    std::size_t end;
    const std::string argument(text);
    const double value = std::stod(argument, &end);
    if (end != argument.size() || !std::isfinite(value) || value <= 0)
        throw std::invalid_argument("ожидалось положительное число: " + argument);
    return value;
}

Grid3D load_initial(const fs::path& directory) {
    constexpr std::array<Field, 6> fields{
        Field::Rho, Field::MomX, Field::MomY, Field::MomZ, Field::Energy, Field::Entropy,
    };
    Grid3D grid;
    for (Field field : fields) {
        const auto path = directory / (std::string(svcore::field_name(field)) + ".f32");
        Volume volume;
        std::string error;
        if (!Volume::load_f32(path.string(), volume, error))
            throw std::runtime_error(path.string() + " — " + error);
        const int n = volume.size();
        if (grid.empty()) grid = Grid3D(n, n, n, 2);
        if (grid.nx() != n) throw std::invalid_argument("размер начального поля: " + path.string());
        for (int z = 0; z < n; ++z) {
            for (int y = 0; y < n; ++y) {
                for (int x = 0; x < n; ++x) {
                    const float value = volume.at(x, y, z);
                    if (!std::isfinite(value) || (field == Field::Rho && value <= 0))
                        throw std::invalid_argument("неверное значение начального поля: " + path.string());
                    grid.at(field, x, y, z) = value;
                }
            }
        }
    }
    return grid;
}

std::string save_snapshot(const Grid3D& grid, const fs::path& directory, int index) {
    std::ostringstream name;
    name << "density_" << std::setfill('0') << std::setw(3) << index << ".f32";
    const auto path = directory / name.str();
    std::string error;
    if (!Volume::save_f32(density_to_volume(grid), path.string(), error))
        throw std::runtime_error(error);
    return name.str();
}

void log_mass(std::ostream& log, const svcore::Sim3D& sim, double initial_mass,
              const std::string& snapshot = {}) {
    const double mass = sim.mass();
    log << sim.steps() << ',' << sim.time() << ',' << sim.scale_factor() << ',' << mass << ','
        << (mass - initial_mass) / initial_mass << ',' << snapshot << '\n';
    if (!log) throw std::runtime_error("не удалось записать лог массы");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "usage: scienceviz_sim3d initial_dir output_dir length omega_m a_start a_output...\n";
        return 1;
    }
    try {
        const fs::path output(argv[2]);
        const double length = number(argv[3]);
        const svcore::Cosmology cosmology(number(argv[4]));
        const double a_start = number(argv[5]);
        std::vector<double> times;
        double previous_time = cosmology.t_of_a(a_start);
        for (int i = 6; i < argc; ++i) {
            const double time = cosmology.t_of_a(number(argv[i]));
            if (!std::isfinite(time) || time <= previous_time)
                throw std::invalid_argument("масштабные факторы снимков должны возрастать после a_start");
            times.push_back(time);
            previous_time = time;
        }

        Grid3D grid = load_initial(argv[1]);
        svcore::HydroConfig3D config;
        config.dx = length / grid.nx();
        svcore::Sim3D sim(std::move(grid), config, cosmology, a_start);
        if (!fs::create_directories(output))
            throw std::runtime_error("каталог вывода уже существует: " + output.string());
        std::ofstream log(output / "mass.csv");
        log << std::setprecision(17) << "step,time,a,mass,relative_mass_drift,snapshot\n";
        const double mass0 = sim.mass();
        int snapshot = 0;
        log_mass(log, sim, mass0, save_snapshot(sim.grid(), output, snapshot++));
        for (double time : times) {
            while (sim.time() < time) {
                sim.step_towards(time);
                if (sim.time() < time) log_mass(log, sim, mass0);
            }
            log_mass(log, sim, mass0, save_snapshot(sim.grid(), output, snapshot++));
            log.flush();
            if (!log) throw std::runtime_error("не удалось записать лог массы");
            std::cout << "a=" << sim.scale_factor() << " steps=" << sim.steps()
                      << " mass=" << std::setprecision(12) << sim.mass() << std::endl;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
