#pragma once

#include "core/hydro_block.hpp"

#include <chrono>
#include <cstring>

namespace hydro_lan {

using svcore::Field;
using svcore::Grid3D;
using svcore::HydroConfig3D;
using svcore::hydro_detail::kGasFields;
using Clock = std::chrono::steady_clock;
using Transfer = int (*)(const void*, void*, int);
static_assert(sizeof(svcore::GridScalar) == 4 && sizeof(double) == 8);
static_assert(sizeof(svcore::HydroSlabExchange::State) == 48);

inline double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Both neighboring slabs belong to one peer. This driver exercises ONLY
// default adiabatic RK2 at fixed a with dual energy, two halo planes and no kick.
class Link final : public svcore::HydroSlabExchange {
    Transfer transfer;
    Grid3D& grid;
    const bool overlap;
    const double scale_factor;
    mutable std::vector<char> tx, rx;
    mutable std::vector<double> energies, incoming;
    mutable svcore::hydro_detail::Cells scratch;
    mutable int stage = 0;
    mutable bool pending_flux = false;

    void sendrecv(const void* src, void* dst, int n) const {
        if (transfer(src, dst, n)) throw std::runtime_error("transfer failed");
        bytes += n;
        ++calls;
    }

    // A null destination starts a transfer to Python-owned buffers.
    // A null source waits for both directions and retrieves those bytes.
    void finish(void* dst, int n) const {
        if (transfer(nullptr, dst, n)) throw std::runtime_error("transfer completion failed");
    }

    // Owned cells use the energy of the immediate neighbor to choose the
    // pressure branch. On entry to RK2 those values are already in Grid3D.
    // In the background fetch just the third plane of energy from each face.
    void begin_cached_stage(State* first, State* end, std::size_t plane) const {
        constexpr auto energy = svcore::hydro_detail::Energy;
        energies.resize(2 * plane);
        for (std::size_t i = 0; i < plane; ++i) {
            energies[i] = (first + 2 * plane)[i][energy];
            energies[plane + i] = (end - 3 * plane)[i][energy];
        }
        sendrecv(energies.data(), nullptr, energies.size() * sizeof(double));
        const auto* field = grid.data(Field::Energy);
        for (int y = 0; y < grid.ny(); ++y) {
            const auto lo = grid.index(0, y, -1);
            const auto hi = grid.index(0, y, grid.nz());
            for (int x = 0; x < grid.nx(); ++x) {
                const int i = y * grid.nx() + x;
                (first - plane)[i][energy] = field[lo + x];
                end[i][energy] = field[hi + x];
            }
        }
    }

    // Rebuild the two remote primitive planes using the solver's own kernel.
    // Across z, pressure() reads one additional energy on either side.
    void cached_primitives(State* first, State* end, std::size_t plane) const {
        constexpr auto energy = svcore::hydro_detail::Energy;
        const svcore::hydro_detail::PeriodicBlock block(grid, this);
        const HydroConfig3D config;
        const double factor = std::pow(scale_factor, -3 * (config.gamma - 1));
        scratch.resize(4 * plane);
        finish(energies.data(), energies.size() * sizeof(double));
        for (int side = 0; side < 2; ++side) {
            const int z0 = side == 0 ? -2 : grid.nz();
            const int inside = side == 0 ? 0 : grid.nz() - 1;
            auto* target = side == 0 ? first - 2 * plane : end;
            const auto* outside = energies.data() + (1 - side) * plane;
            const auto* local_energy = grid.data(Field::Energy);
            for (int y = 0; y < grid.ny(); ++y) {
                const auto row = grid.index(0, y, inside);
                for (int x = 0; x < grid.nx(); ++x) {
                    const int i = y * grid.nx() + x;
                    scratch[side * 3 * plane + i][energy] = outside[i];
                    scratch[(1 - side) * 3 * plane + i][energy] = local_energy[row + x];
                }
            }
            for (std::size_t k = 0; k < kGasFields.size(); ++k) {
                const auto* src = grid.data(kGasFields[k]);
                for (int z = 0; z < 2; ++z) {
                    for (int y = 0; y < grid.ny(); ++y) {
                        const auto row = grid.index(0, y, z0 + z);
                        const auto base = (1 + z) * plane + y * grid.nx();
                        for (int x = 0; x < grid.nx(); ++x)
                            scratch[base + x][k] = src[row + x];
                    }
                }
            }
            for (std::size_t i = 0; i < 2 * plane; ++i)
                target[i] = svcore::hydro_detail::primitive_at(scratch, plane + i, block, config, factor);
        }
    }

    void sync_energy(State* first, State* end, std::size_t plane) const {
        constexpr auto energy = svcore::hydro_detail::Energy;
        energies.resize(2 * plane);
        incoming.resize(2 * plane);
        for (std::size_t i = 0; i < plane; ++i) {
            energies[i] = first[i][energy];
            energies[plane + i] = (end - plane)[i][energy];
        }
        sendrecv(energies.data(), incoming.data(), energies.size() * sizeof(double));
        for (std::size_t i = 0; i < plane; ++i) {
            end[i][energy] = incoming[i];
            (first - plane)[i][energy] = incoming[plane + i];
        }
    }

    void unpack(State* first, State* end, std::size_t plane) const {
        const auto size = 2 * plane * sizeof(State);
        std::memcpy(end, rx.data(), size);
        std::memcpy(first - 2 * plane, rx.data() + size, size);
    }

public:
    mutable double exchange_ms = 0;
    mutable int calls = 0, bytes = 0;
    Link(Transfer fn, Grid3D& g, bool active, double a)
        : transfer(fn), grid(g), overlap(active), scale_factor(a) {}

    void exchange(State* first, std::size_t plane, int nz, int depth) const override {
        const auto start = Clock::now();
        State* end = first + plane * nz;
        if (depth == 1) {
            ++stage;
            if (overlap && stage == 1) begin_cached_stage(first, end, plane);
            else sync_energy(first, end, plane);
        } else if (depth == 2 && stage >= 1 && stage <= 2) {
            if (overlap && stage == 1) {
                cached_primitives(first, end, plane);
            } else {
                const auto size = 2 * plane * sizeof(State);
                tx.resize(2 * size);
                rx.resize(2 * size);
                std::memcpy(tx.data(), first, size);
                std::memcpy(tx.data() + size, end - 2 * plane, size);
                sendrecv(tx.data(), overlap ? nullptr : rx.data(), tx.size());
                pending_flux = overlap;
                if (!overlap) unpack(first, end, plane);
            }
        } else {
            throw std::runtime_error("unexpected RK2 exchange sequence");
        }
        exchange_ms += ms(start);
    }

    // x and y sweeps only read owned z planes. Both can run during transfer.
    void finish_flux_exchange(State* first, std::size_t plane, int nz) const override {
        if (!pending_flux) return;
        const auto start = Clock::now();
        finish(rx.data(), rx.size());
        unpack(first, first + plane * nz, plane);
        pending_flux = false;
        exchange_ms += ms(start);
    }

    void refresh_gas_halo(Grid3D& g) const override {
        if (pending_flux || (stage != 0 && stage != 3))
            throw std::runtime_error("incomplete stage");
        stage = 0;
        const auto start = Clock::now();
        const auto size = g.z_slab_count() * sizeof(svcore::GridScalar);
        tx.resize(12 * size);
        rx.resize(12 * size);
        std::size_t pos = 0;
        for (auto f : kGasFields) {
            g.fill_halo_periodic_xy(f);
            std::memcpy(tx.data() + pos, g.z_send_hi(f), size);
            pos += size;
            std::memcpy(tx.data() + pos, g.z_send_lo(f), size);
            pos += size;
        }
        sendrecv(tx.data(), rx.data(), pos);
        pos = 0;
        for (auto f : kGasFields) {
            std::memcpy(g.z_recv_lo(f), rx.data() + pos, size);
            pos += size;
            std::memcpy(g.z_recv_hi(f), rx.data() + pos, size);
            pos += size;
        }
        exchange_ms += ms(start);
    }
};

}  // namespace hydro_lan
