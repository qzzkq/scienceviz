#ifdef SV_MPI_HDF5
#include "mpi/hdf_snapshot.hpp"
#endif
#include "core/sim3d.hpp"
#ifdef SCIENCEVIZ_MPI_SIM3D
#include "mpi/cosmology.hpp"
#include "mpi/phase_timer.hpp"
#endif
#include "grid_volume.hpp"
#include "volume.hpp"

#include <array>
#include <limits>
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

Grid3D load_initial(const fs::path& directory, bool checkpoint = false, int double_size = 0) {
    constexpr std::array<Field, 7> fields{
        Field::Rho, Field::MomX, Field::MomY, Field::MomZ, Field::Energy, Field::Entropy, Field::Phi,
    };
    Grid3D grid;
    for (Field field : fields) {
        if (field == Field::Phi && !checkpoint) continue;
        if (double_size) {
            const auto path = directory / (std::string(svcore::field_name(field)) + ".f64");
            std::ifstream input(path, std::ios::binary);
            if (!input || fs::file_size(path) != sizeof(double)*static_cast<std::uintmax_t>(double_size)*double_size*double_size)
                throw std::runtime_error("invalid double checkpoint field: " + path.string());
            if (grid.empty()) grid = Grid3D(double_size, double_size, double_size, 2);
            for (int z = 0; z < double_size; ++z)
                for (int y = 0; y < double_size; ++y)
                    for (int x = 0; x < double_size; ++x) {
                        double value;
                        if (!input.read(reinterpret_cast<char*>(&value), sizeof(value)) ||
                            !std::isfinite(value) || (field == Field::Rho && value <= 0))
                            throw std::runtime_error("invalid double checkpoint value");
                        grid.at(field,x,y,z) = value;
                    }
            continue;
        }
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

#ifdef SCIENCEVIZ_MPI_SIM3D
using svmpi::GravityMode;
struct Checkpoint {
    int n = 0;
    double length = 0, omega_m = 0, mass0 = 0;
    int mode = 0;
    bool wide = false;
    svmpi::RestartState state{};
};

Checkpoint read_checkpoint(const fs::path& directory) {
    std::ifstream input(directory / "state");
    std::string version;
    Checkpoint cp;
    auto& s = cp.state;
    if (!(input >> version >> cp.n >> cp.length >> cp.omega_m >> cp.mode >> cp.mass0
          >> s.time >> s.steps >> s.convergence.iterations >> s.convergence.relative_residual)
        || (version != "SVZ_MPI_CHECKPOINT_1" && version != "SVZ_MPI_CHECKPOINT_F64") || cp.n <= 0 || !std::isfinite(cp.mass0) || cp.mass0 <= 0
        || !std::isfinite(s.time) || s.time <= 0 || !std::isfinite(s.convergence.relative_residual)
        || s.convergence.relative_residual < 0 || s.convergence.iterations < 0)
        throw std::runtime_error("invalid MPI checkpoint metadata");
    cp.wide = version == "SVZ_MPI_CHECKPOINT_F64";
    if (cp.wide && sizeof(svcore::GridScalar) != sizeof(double))
        throw std::runtime_error("double checkpoint requires SV_DOUBLE_GRID");
    return cp;
}

void save_checkpoint(svmpi::DistributedCosmology& sim, const fs::path& output,
                     int rank, double length, double omega_m, GravityMode mode, double mass0) {
    const auto path = output / ("checkpoint-" + std::to_string(sim.steps()));
    const fs::path temp = path.string() + ".partial";
    if (rank == 0 && !fs::create_directory(temp)) throw std::runtime_error("checkpoint path exists");
    for (int k = 0; k < svcore::kFieldCount; ++k) {
        const auto field = static_cast<Field>(k);
        const auto& grid = sim.gather_field(field);
        if (rank != 0) continue;
        if (sizeof(svcore::GridScalar) == sizeof(double)) {
            const auto file = temp / (std::string(svcore::field_name(field)) + ".f64");
            std::ofstream out(file, std::ios::binary);
            for (int z = 0; z < grid.nz(); ++z)
                for (int y = 0; y < grid.ny(); ++y)
                    out.write(reinterpret_cast<const char*>(grid.data(field) + grid.index(0,y,z)), grid.nx()*sizeof(double));
            out.close();
            if (!out) throw std::runtime_error("failed to write double checkpoint");
            continue;
        }
        Volume cube(grid.nx());
        for (int z = 0; z < grid.nz(); ++z)
            for (int y = 0; y < grid.ny(); ++y)
                for (int x = 0; x < grid.nx(); ++x)
                    cube.set(x, y, z, grid.at(field, x, y, z));
        const auto file = temp / (std::string(svcore::field_name(field)) + ".f32");
        std::string error;
        if (!Volume::save_f32(cube, file.string(), error)) throw std::runtime_error(error);
    }
    if (rank == 0) {
        std::ofstream meta(temp / "state");
        const auto cg = sim.convergence();
        meta << std::setprecision(std::numeric_limits<double>::max_digits10)
             << (sizeof(svcore::GridScalar) == 8 ? "SVZ_MPI_CHECKPOINT_F64 " : "SVZ_MPI_CHECKPOINT_1 ") << sim.local_grid().nx() << ' ' << length << ' ' << omega_m
             << ' ' << static_cast<int>(mode) << ' ' << mass0 << ' ' << sim.time() << ' ' << sim.steps()
             << ' ' << cg.iterations << ' ' << cg.relative_residual << '\n';
        meta.close();
        if (!meta) throw std::runtime_error("failed to write checkpoint metadata");
        fs::rename(temp, path);
    }
}
#endif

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
    bool cuda_flux = false;
#ifndef SCIENCEVIZ_MPI_SIM3D
    bool use_cufft = false;
#endif
#ifdef SCIENCEVIZ_MPI_SIM3D
    GravityMode mode = GravityMode::fftw;
    bool profile = false, checkpoint = false, restart = false;
#ifdef SV_MPI_HDF5
    bool hdf = false;
#endif
#endif
    while (argc > 1) {
        const std::string flag(argv[argc-1]);
        if (flag == "--cuda-gas") cuda_flux = true;
#ifndef SCIENCEVIZ_MPI_SIM3D
        else if (flag == "--cufft") use_cufft = true;
#endif
#ifdef SCIENCEVIZ_MPI_SIM3D
        else if (flag == "--checkpoint") checkpoint = true;
        else if (flag == "--restart") restart = true;
        else if (flag == "--timings") profile = true;
        else if (flag == "--cg" || flag == "--multigrid") {
            const auto selected = flag == "--cg" ? GravityMode::cg : GravityMode::multigrid;
            if (mode != GravityMode::fftw && mode != selected)
                throw std::invalid_argument("select one gravity solver");
            mode = selected;
        }
#ifdef SV_MPI_HDF5
        else if (flag == "--hdf5") hdf = true;
#endif
#endif
        else break;
        --argc;
    }
    if (argc < 7) {
        std::cerr << "usage: scienceviz_sim3d initial_dir output_dir length omega_m a_start a_output...\n";
        return 1;
    }
    const fs::path output(argv[2]);
    const double length = number(argv[3]);
    const double omega_m = number(argv[4]);
    const svcore::Cosmology cosmology(omega_m);
    const double a_start = number(argv[5]);
    std::vector<double> times;
    double previous_time = cosmology.t_of_a(a_start);
#ifdef SCIENCEVIZ_MPI_SIM3D
    Checkpoint cp;
    if (restart) {
        cp = read_checkpoint(argv[1]);
        if (length != cp.length || omega_m != cp.omega_m || static_cast<int>(mode) != cp.mode ||
            std::abs(previous_time - cp.state.time) > 1e-13 * cp.state.time)
            throw std::invalid_argument("checkpoint epoch, box, cosmology or gravity mode mismatch");
        previous_time = cp.state.time;
    }
#endif
    for (int i = 6; i < argc; ++i) {
        const double time = cosmology.t_of_a(number(argv[i]));
        if (!std::isfinite(time) || time <= previous_time)
            throw std::invalid_argument("масштабные факторы снимков должны возрастать после a_start");
        times.push_back(time);
        previous_time = time;
    }

    Grid3D grid;
#ifdef SCIENCEVIZ_MPI_SIM3D
    if (rank == 0) {
        grid = load_initial(argv[1], restart, cp.wide ? cp.n : 0);
        if (restart && grid.nx() != cp.n) throw std::runtime_error("checkpoint dimensions mismatch");
    }
#else
    grid = load_initial(argv[1]);
#endif
    int n = grid.nx();
    svcore::HydroConfig3D config;
    config.cuda_flux = cuda_flux;
#ifdef SCIENCEVIZ_MPI_SIM3D
    svmpi::check(MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD), "input size");
    config.dx = length / n;
    svmpi::DistributedCosmology sim(std::move(grid), config, cosmology, a_start, MPI_COMM_WORLD, mode,
                                     restart ? &cp.state : nullptr);
    auto snapshot_grid = [&]() -> const Grid3D& { return sim.gather_field(Field::Rho); };
#else
    config.dx = length / n;
    svcore::Sim3D sim(std::move(grid), config, cosmology, a_start, use_cufft);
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
    if (rank == 0 && mode != GravityMode::fftw) {
        convergence.open(output / "poisson.csv");
        convergence << std::setprecision(17) << "step,iterations,relative_residual\n";
    }
#endif
#ifdef SCIENCEVIZ_MPI_SIM3D
    svmpi::PhaseTimes times_by_phase;
    int ranks = 1;
    if (profile) {
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        MPI_Barrier(MPI_COMM_WORLD);
        times_by_phase.since = MPI_Wtime();
        svmpi::active_times = &times_by_phase;
    }
#endif
#ifdef SCIENCEVIZ_MPI_SIM3D
    const double mass0 = restart ? cp.mass0 : sim.mass();
#else
    const double mass0 = sim.mass();
#endif
    int snapshot = 0;
    auto record = [&](bool save) {
#ifdef SCIENCEVIZ_MPI_SIM3D
        if (rank == 0 && mode != GravityMode::fftw) {
            const auto stats = sim.convergence();
            convergence << sim.steps() << ',' << stats.iterations << ',' << stats.relative_residual << '\n';
            if (!convergence) throw std::runtime_error("failed to write Poisson diagnostics");
        }
#endif
        const double mass = sim.mass();
#ifdef SCIENCEVIZ_MPI_SIM3D
        svmpi::PhaseScope output_phase(svmpi::Phase::output);
#endif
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
#ifdef SCIENCEVIZ_MPI_SIM3D
        if (checkpoint) save_checkpoint(sim, output, rank, length, omega_m, mode, mass0);
#endif
        if (rank != 0) continue;
        log.flush();
        if (!log) throw std::runtime_error("не удалось записать лог массы");
        std::cout << "a=" << sim.scale_factor() << " steps=" << sim.steps()
                  << " mass=" << std::setprecision(12) << mass << std::endl;
    }
#ifdef SCIENCEVIZ_MPI_SIM3D
    if (profile) {
        if (rank == 0) log.flush();
        times_by_phase.enter(svmpi::Phase::driver);
        svmpi::active_times = nullptr;
        const auto& local = times_by_phase.seconds;
        std::vector<double> all(rank == 0 ? ranks * local.size() : 0);
        svmpi::check(MPI_Gather(local.data(), local.size(), MPI_DOUBLE, all.data(), local.size(),
                                MPI_DOUBLE, 0, MPI_COMM_WORLD), "phase timings");
        if (rank == 0) {
            std::ofstream file(output / "timings.csv");
            file << std::setprecision(12) << "processes,rank,phase,elapsed_ms\n";
            constexpr std::array names{"driver", "hydro", "poisson", "exchange", "output"};
            for (int r = 0; r < ranks; ++r) {
                double total = 0;
                for (std::size_t i = 0; i < names.size(); ++i) {
                    const double ms = 1000 * all[r * names.size() + i];
                    file << ranks << ',' << r << ',' << names[i] << ',' << ms << '\n';
                    total += ms;
                }
                file << ranks << ',' << r << ",total," << total << '\n';
            }
            file.close();
            if (!file) throw std::runtime_error("failed to write phase timings");
        }
    }
#endif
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
