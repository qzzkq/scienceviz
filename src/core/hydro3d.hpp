#pragma once

#include "core/grid.hpp"

namespace svcore {

enum class GasKind3D { Dust, Isothermal, Adiabatic };

struct HydroConfig3D {
    GasKind3D gas = GasKind3D::Adiabatic;
    double dx = 1.0;
    double gamma = 5.0 / 3.0;
    double sound_speed = 0.0;
    double cfl = 0.4;
    double rho_floor = 1e-10;
    double e_floor = 1e-12;
    bool dual_energy = true;
    double eta = 0.01;
    double max_dlna = 0.01;
    int order = 2;
};

struct ScaleFactors3D {
    double start = 1.0;
    double midpoint = 1.0;
    double end = 1.0;
};

// Последовательная газодинамика на периодическом блоке с одинаковым dx по осям.
// Grid3D хранит сопутствующие rho и rho*v, а для адиабатического газа также
// E = P/(gamma-1) + rho*|v|^2/2 и S = P*rho^(1-gamma)*a^(3*(gamma-1)).
class Hydro3D {
public:
    explicit Hydro3D(HydroConfig3D config = {});

    // Ограничения Куранта и max_dlna/H. a и H берутся в начале шага.
    double timestep(const Grid3D& grid, double a = 1.0, double hubble = 0.0) const;

    // Вызывающий код задаёт a(t) и выбирает dt с учётом timestep().
    // Гало полей газа обновляется после шага.
    void step(Grid3D& grid, double dt, ScaleFactors3D a = {}) const;

    // Полукик источников. Phi и его гало должны содержать потенциал в начале
    // первого полукика или в конце второго полукика.
    void gravity_kick(Grid3D& grid, double dt, double a_start, double a_end) const;

private:
    HydroConfig3D config_;
};

}  // namespace svcore
