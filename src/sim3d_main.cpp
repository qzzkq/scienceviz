#ifdef SV_MPI_HDF5
#include "mpi/hdf_snapshot.hpp"
#endif
#include "core/sim3d.hpp"
#ifdef SCIENCEVIZ_MPI_SIM3D
#include "mpi/cosmology.hpp"
#endif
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

template<class Simulation>
void log_mass(std::ostream& log, const Simulation& sim, double initial_mass, double mass,
              const std::string& snapshot = {}) {
    log << sim.steps() << ',' << sim.time() << ',' << sim.scale_factor() << ',' << mass << ','
        << (mass - initial_mass) / initial_mass << ',' << snapshot << '\n';
    if (!log) throw std::runtime_error("не удалось записать лог массы");
}

}  // namespace

int run(int argc, char** argv, int rank) {
#ifdef SCIENCEVIZ_MPI_SIM3D
    bool iterative = false;
#ifdef SV_MPI_HDF5
    bool hdf = false;
#endif
    while (argc > 1) {
        const std::string flag(argv[argc-1]);
        if (flag == "--cg") iterative = true;
#ifdef SV_MPI_HDF5
        else if (flag == "--hdf5") hdf = true;
#endif
        else break;
        --argc;
    }
#endif
    if (argc < 7) {
        std::cerr << "usage: scienceviz_sim3d initial_dir output_dir length omega_m a_start a_output...\n";
        return 1;
    }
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

    Grid3D grid;
    if (rank == 0) grid = load_initial(argv[1]);
    int n = grid.nx();
    svcore::HydroConfig3D config;
#ifdef SCIENCEVIZ_MPI_SIM3D
    svmpi::check(MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD), "input size");
    config.dx = length / n;
    svmpi::DistributedCosmology sim(std::move(grid), config, cosmology, a_start, MPI_COMM_WORLD, iterative);
    auto snapshot_grid = [&]() -> const Grid3D& { return sim.gather_density(); };
#else
    config.dx = length / n;
    svcore::Sim3D sim(std::move(grid), config, cosmology, a_start);
    auto snapshot_grid = [&]() -> const Grid3D& { return sim.grid(); };
#endif
    std::ofstream log;
    if (rank == 0) {
        if (!fs::create_directories(output))
            throw std::runtime_error("каталог вывода уже существует: " + output.string());
        log.open(output / "mass.csv");
        log << std::setprecision(17) << "step,time,a,mass,relative_mass_drift,snapshot\n";
    }
#ifdef SCIENCEVIZ_MPI_SIM3D
    std::ofstream convergence;
    if (rank == 0 && iterative) {
        convergence.open(output / "poisson.csv");
        convergence << std::setprecision(17) << "step,iterations,relative_residual\n";
    }
#endif
    const double mass0 = sim.mass();
    int snapshot = 0;
    auto record = [&](bool save) {
#ifdef SCIENCEVIZ_MPI_SIM3D
        if (rank == 0 && iterative) {
            const auto stats = sim.convergence();
            convergence << sim.steps() << ',' << stats.iterations << ',' << stats.relative_residual << '\n';
            if (!convergence) throw std::runtime_error("failed to write Poisson diagnostics");
        }
#endif
        const double mass = sim.mass();
        std::string name;
#ifdef SV_MPI_HDF5
        if (save && hdf) {
            std::ostringstream filename;
            filename << "density_" << std::setfill('0') << std::setw(3) << snapshot++ << ".h5";
            name = filename.str();
            auto path = output / name;
            const auto temp = path.string() + ".partial";
            svmpi::write_hdf_density(temp, sim.local_grid(), n, sim.scale_factor(), MPI_COMM_WORLD);
            if (rank == 0) fs::rename(temp, path);
        } else
#endif
        if (save) {
            const auto& global = snapshot_grid();
            if (rank == 0) name = save_snapshot(global, output, snapshot++);
        }
        if (rank == 0) log_mass(log, sim, mass0, mass, name);
        return mass;
    };
    record(true);
    for (double time : times) {
        while (sim.time() < time) {
            sim.step_towards(time);
            if (sim.time() < time) record(false);
        }
        const double mass = record(true);
        if (rank != 0) continue;
        log.flush();
        if (!log) throw std::runtime_error("не удалось записать лог массы");
        std::cout << "a=" << sim.scale_factor() << " steps=" << sim.steps()
                  << " mass=" << std::setprecision(12) << mass << std::endl;
    }
    return 0;
}

int main(int argc, char** argv) {
    int rank = 0;
#ifdef SCIENCEVIZ_MPI_SIM3D
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    try {
        const int status = run(argc, argv, rank);
#ifdef SCIENCEVIZ_MPI_SIM3D
        MPI_Finalize();
#endif
        return status;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
#ifdef SCIENCEVIZ_MPI_SIM3D
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
}
