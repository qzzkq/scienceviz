#include "core/hydro3d.hpp"
#include "core/hydro_flux.hpp"
#ifdef SV_CUDA_GAS
#include "core/hydro_cuda.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace svcore {
namespace {

using namespace hydro_detail;
using Cells = std::vector<State>;

constexpr std::array<Field, Components> kGasFields = {
    Field::Rho, Field::MomX, Field::MomY, Field::MomZ, Field::Energy, Field::Entropy,
};

struct PeriodicBlock {
    PeriodicBlock(const Grid3D& grid, const HydroSlabExchange* halo)
        : size{grid.nx(), grid.ny(), grid.nz()},
          stride{1, static_cast<std::size_t>(grid.nx()),
                 static_cast<std::size_t>(grid.nx()) * grid.ny()},
          exchange(halo), begin(halo ? 2 * stride[2] : 0), end(begin + grid.own_count()) {
        if (halo && (grid.nz() < 2 || grid.halo() < 2))
            throw std::invalid_argument("distributed hydro needs two z planes and two halo layers");
    }

    void sync(Cells& values, int depth) const {
        if (exchange) exchange->exchange(values.data() + begin, stride[2], size[2], depth);
    }

    std::pair<std::size_t, std::size_t> neighbors(std::size_t i, int axis) const {
        const auto step = stride[axis];
        if (exchange && axis == 2) return {i - step, i + step};
        const auto extent = static_cast<std::size_t>(size[axis]);
        const auto coord = i / step % extent;
        const auto wrap = step * (extent - 1);
        return {coord == 0 ? i + wrap : i - step,
                coord + 1 == extent ? i - wrap : i + step};
    }

    std::array<int, 3> size;
    std::array<std::size_t, 3> stride;
    const HydroSlabExchange* exchange;
    std::size_t begin, end;
};

bool positive(double value) {
    return std::isfinite(value) && value > 0;
}

int field_count(const HydroConfig3D& c) {
    return c.gas == GasKind3D::Adiabatic ? Components : Energy;
}

template <typename Visit>
void visit_own_cells(const Grid3D& grid, Visit visit) {
    std::size_t i = 0;
    for (int z = 0; z < grid.nz(); ++z) {
        for (int y = 0; y < grid.ny(); ++y) {
            const auto row = grid.index(0, y, z);
            for (int x = 0; x < grid.nx(); ++x) {
                visit(i++, row + x);
            }
        }
    }
}

Cells load_cells(const Grid3D& grid, const HydroConfig3D& c, const PeriodicBlock& block) {
    if (grid.empty()) throw std::invalid_argument("Hydro3D: пустой блок");
    const int count = field_count(c);
    std::array<const GridScalar*, Components> fields{};
    for (int k = 0; k < count; ++k) fields[k] = grid.data(kGasFields[k]);
    Cells cells(block.end + block.begin);
    visit_own_cells(grid, [&](std::size_t i, std::size_t offset) {
        i += block.begin;
        for (int k = 0; k < count; ++k) {
            cells[i][k] = fields[k][offset];
            if (!std::isfinite(cells[i][k]))
                throw std::invalid_argument("Hydro3D: газовое поле содержит NaN или Inf");
        }
        if (cells[i][Density] <= 0)
            throw std::invalid_argument("Hydro3D: плотность должна быть положительной");
    });
    return cells;
}

void store_cells(Grid3D& grid, const Cells& cells, const HydroConfig3D& c, const PeriodicBlock& block) {
    const int count = field_count(c);
    constexpr double max_value = std::numeric_limits<GridScalar>::max();
    for (std::size_t i = block.begin; i < block.end; ++i) {
        const State& u = cells[i];
        for (int k = 0; k < count; ++k) {
            if (!std::isfinite(u[k]) || std::abs(u[k]) > max_value)
                throw std::overflow_error("Hydro3D: результат вне диапазона GridScalar");
        }
    }
    std::array<GridScalar*, Components> fields{};
    for (int k = 0; k < count; ++k) fields[k] = grid.data(kGasFields[k]);
    visit_own_cells(grid, [&](std::size_t i, std::size_t offset) {
        i += block.begin;
        for (int k = 0; k < count; ++k) fields[k][offset] = static_cast<GridScalar>(cells[i][k]);
    });
    if (block.exchange) block.exchange->refresh_gas_halo(grid);
    else for (int k = 0; k < count; ++k) grid.fill_halo_periodic(kGasFields[k]);
}

double pressure(const Cells& cells, std::size_t i, const PeriodicBlock& block,
                const HydroConfig3D& c, double entropy_to_pressure) {
    const State& u = cells[i];
    if (c.gas == GasKind3D::Dust) return 0;
    if (c.gas == GasKind3D::Isothermal) return c.sound_speed * c.sound_speed * u[Density];

    const double gm1 = c.gamma - 1;
    const double p_energy = gm1 * (u[Energy] - kinetic(u));
    const double p_floor = gm1 * u[Density] * c.e_floor;
    if (!c.dual_energy) return std::max(p_energy, p_floor);

    double e_max = u[Energy];
    for (int axis = 0; axis < 3; ++axis) {
        const auto [left, right] = block.neighbors(i, axis);
        e_max = std::max({e_max, cells[left][Energy], cells[right][Energy]});
    }
    if (p_energy > gm1 * c.eta * e_max) return p_energy;
    return std::max(u[Entropy] * std::pow(u[Density], gm1) * entropy_to_pressure, p_floor);
}

State primitive_at(const Cells& cells, std::size_t i, const PeriodicBlock& block,
                   const HydroConfig3D& c, double entropy_to_pressure) {
    const State& u = cells[i];
    const double rho = u[Density];
    return {rho, u[X] / rho, u[Y] / rho, u[Z] / rho,
            pressure(cells, i, block, c, entropy_to_pressure), u[Entropy] / rho};
}

void primitives(Cells& cells, const PeriodicBlock& block, const HydroConfig3D& c,
                double a, Cells& w) {
    if (c.gas == GasKind3D::Adiabatic && c.dual_energy) block.sync(cells, 1);
    const double entropy_to_pressure = std::pow(a, -3 * (c.gamma - 1));
    for (std::size_t i = block.begin; i < block.end; ++i)
        w[i] = primitive_at(cells, i, block, c, entropy_to_pressure);
}

void add_fluxes(Cells& target, Cells& w, const PeriodicBlock& block,
                const HydroConfig3D& c, double weight) {
    const int count = field_count(c);
    block.sync(w, c.order);
#ifdef SV_CUDA_GAS
    if (c.cuda_flux) {
        cuda_add_fluxes(target.data(), w.data(), block.size, block.begin, block.end, c, weight);
        return;
    }
#endif
    for (int axis = 0; axis < 3; ++axis) {
        if (block.size[axis] == 1) continue;
        const auto first_face = block.exchange && axis == 2 ? block.begin - block.stride[2] : block.begin;
        const auto stride = block.stride[axis];
        const int extent = block.size[axis];
        const bool halo_axis = block.exchange && axis == 2;
        const int faces = extent + (halo_axis ? 1 : 0);
        const auto line_count = (block.end-first_face)/faces;
        // Each periodic line belongs to one worker, including its wrap face.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(block.end-block.begin >= 16384)
#endif
        for (std::size_t line = 0; line < line_count; ++line) {
            const auto start = first_face + (line/stride)*stride*extent + line%stride;
            for (int face = 0; face < faces; ++face) {
                const auto i = start + face*stride;
                const auto next = !halo_axis && face+1 == faces ? start : i+stride;
                const State flux = face_flux(w.data(), i, stride, extent, halo_axis, axis, c);
                for (int k = 0; k < count; ++k) {
                    const double change = weight * flux[k];
                    target[i][k] -= change;
                    target[next][k] += change;
                }
            }
        }
    }
    for (std::size_t i = block.begin; i < block.end; ++i)
        target[i][Density] = std::max(target[i][Density], c.rho_floor);
}

void set_thermal_state(State& u, double p, double a_power, double gm1) {
    u[Energy] = p / gm1 + kinetic(u);
    u[Entropy] = p * std::pow(u[Density], -gm1) * a_power;
}

void apply_sources(const Grid3D& grid, Cells& cells, Cells& w, const PeriodicBlock& block,
                   const HydroConfig3D& c, double a_start, double a_end, double dt_force) {
    if (a_start == a_end && dt_force == 0) return;
    const bool adiabatic = c.gas == GasKind3D::Adiabatic;
    const double ratio = a_start / a_end;
    const double gm1 = c.gamma - 1;
    const double cooling = std::pow(ratio, 3 * gm1);
    const double a_power = std::pow(a_end, 3 * gm1);
    if (adiabatic) primitives(cells, block, c, a_start, w);

    // Первый полукик применяет силу при a_start и затем трение: множители
    // (1/a_start) * (a_start/a_end) сокращаются. Во втором сила берётся при a_end.
    const double force_weight = dt_force / (2 * c.dx * a_end);
    const GridScalar* phi = grid.data(Field::Phi);
    const std::array<std::size_t, 3> stride{grid.stride_x(), grid.stride_y(), grid.stride_z()};
    visit_own_cells(grid, [&](std::size_t i, std::size_t offset) {
        i += block.begin;
        State& u = cells[i];
        for (int d = 0; d < 3; ++d) {
            u[X + d] *= ratio;
            if (dt_force > 0) {
                const double difference = static_cast<double>(phi[offset + stride[d]]) -
                                          phi[offset - stride[d]];
                u[X + d] -= force_weight * u[Density] * difference;
            }
        }
        if (adiabatic) set_thermal_state(u, w[i][Pressure] * cooling, a_power, gm1);
    });
}

}  // namespace

Hydro3D::Hydro3D(HydroConfig3D config, const HydroSlabExchange* exchange)
    : config_(config), exchange_(exchange) {
    const auto& c = config_;
#ifndef SV_CUDA_GAS
    if (c.cuda_flux) throw std::invalid_argument("CUDA gas requires SV_CUDA_GAS=ON");
#endif
    if (!positive(c.dx) || !positive(c.cfl) || c.cfl > 1 ||
        !positive(c.rho_floor) || c.rho_floor < std::numeric_limits<GridScalar>::denorm_min() ||
        c.rho_floor > std::numeric_limits<GridScalar>::max() || !positive(c.e_floor) ||
        !std::isfinite(c.gamma) || c.gamma <= 1 || !std::isfinite(c.eta) || c.eta < 0 ||
        !std::isfinite(c.sound_speed) || c.sound_speed < 0 || !positive(c.max_dlna) ||
        (c.order != 1 && c.order != 2)) {
        throw std::invalid_argument("Hydro3D: неверные параметры газа");
    }
}

double Hydro3D::timestep(const Grid3D& grid, double a, double hubble) const {
    if (!positive(a) || !std::isfinite(hubble) || hubble < 0)
        throw std::invalid_argument("Hydro3D: неверные a или H");
    const auto& c = config_;
    const PeriodicBlock block(grid, exchange_);
    Cells cells = load_cells(grid, c, block);
    // Only the maximum is needed for CFL. Avoid storing a second full state.
    if (c.gas == GasKind3D::Adiabatic && c.dual_energy) block.sync(cells, 1);
    const double entropy_to_pressure = std::pow(a, -3 * (c.gamma - 1));
    double max_speed = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(max:max_speed) schedule(static) if(block.end-block.begin >= 16384)
#endif
    for (std::size_t i = block.begin; i < block.end; ++i) {
        const State cell = primitive_at(cells, i, block, c, entropy_to_pressure);
        const double sound = sound_speed(cell, c);
        double speed = 0;
        for (int axis = 0; axis < 3; ++axis) {
            if (block.size[axis] > 1) speed += std::abs(cell[X + axis]) + sound;
        }
        max_speed = std::max(max_speed, speed);
    }
    const double infinity = std::numeric_limits<double>::infinity();
    const double dt_cfl = max_speed > 0 ? c.cfl * a * c.dx / max_speed : infinity;
    const double dt_expansion = hubble > 0 ? c.max_dlna / hubble : infinity;
    return std::min(dt_cfl, dt_expansion);
}

void Hydro3D::step(Grid3D& grid, double dt, ScaleFactors3D a) const {
    if (!positive(dt) || !positive(a.start) || !positive(a.midpoint) || !positive(a.end) ||
        a.midpoint < std::min(a.start, a.end) || a.midpoint > std::max(a.start, a.end)) {
        throw std::invalid_argument("Hydro3D: неверный шаг по времени или масштабный фактор");
    }
    const auto& c = config_;
    const PeriodicBlock block(grid, exchange_);
    Cells cells = load_cells(grid, c, block);
#ifdef SV_CUDA_GAS
    if (c.cuda_flux && !exchange_) {
        cuda_periodic_step(cells.data(), block.size, cells.size(), c, dt, a);
        store_cells(grid, cells, c, block);
        return;
    }
#endif
    Cells w(cells.size());
    apply_sources(grid, cells, w, block, c, a.start, a.midpoint, 0);
    primitives(cells, block, c, a.midpoint, w);
    const double weight = dt / (a.midpoint * c.dx);
    if (c.order == 1) {
        add_fluxes(cells, w, block, c, weight);
    } else {
        Cells stage = cells;
        add_fluxes(stage, w, block, c, weight);
        primitives(stage, block, c, a.midpoint, w);
        const int count = field_count(c);
        // SSP-RK2: 1/2 U^n + 1/2 (U^(1) + dt L(U^(1))).
        for (std::size_t i = block.begin; i < block.end; ++i) {
            for (int k = 0; k < count; ++k) cells[i][k] = 0.5 * (cells[i][k] + stage[i][k]);
        }
        add_fluxes(cells, w, block, c, 0.5 * weight);
    }
    if (c.gas == GasKind3D::Adiabatic) {
        primitives(cells, block, c, a.midpoint, w);
        const double gm1 = c.gamma - 1;
        const double a_power = std::pow(a.midpoint, 3 * gm1);
        for (std::size_t i = block.begin; i < block.end; ++i)
            set_thermal_state(cells[i], w[i][Pressure], a_power, gm1);
    }
    apply_sources(grid, cells, w, block, c, a.midpoint, a.end, 0);
    store_cells(grid, cells, c, block);
}

void Hydro3D::gravity_kick(Grid3D& grid, double dt, double a_start, double a_end) const {
    if (!positive(dt) || !positive(a_start) || !positive(a_end))
        throw std::invalid_argument("Hydro3D: неверный полукик гравитации");
    const auto& c = config_;
    const PeriodicBlock block(grid, exchange_);
    Cells cells = load_cells(grid, c, block);
    Cells w(cells.size());
    apply_sources(grid, cells, w, block, c, a_start, a_end, dt);
    store_cells(grid, cells, c, block);
}

}  // namespace svcore
