#pragma once

namespace svcore {

// Плоская ΛCDM без излучения. Время в единицах 1/H0.
class Cosmology {
public:
    explicit Cosmology(double omega_m = 0.3175);

    double hubble(double a) const;
    double a_of_t(double t) const;
    double t_of_a(double a) const;
    double four_pi_g() const { return 1.5 * omega_m_; }

private:
    double omega_m_;
    double omega_l_;
};

}  // namespace svcore
