"""Быстрые проверки прототипа.

Запуск: python3 test_prototype.py (или python3 -m pytest, если он стоит).
"""
import numpy as np

from cosmology import Cosmology, internal_energy, temperature
from checks import mass_drift
from hydro1d import Gas, Sim1D
from hydro3d import Gas3D, Sim3D
from ics import LinearPower, initial_conditions, measure_power
from pm3d import ParticleMesh
from riemann import ideal_star, ideal_sample, isothermal_sample, isothermal_star
from shocktube import l1_error
from zeldovich import A_INIT, A_PRE, T_INIT, Pancake, make_gas, run_dark_matter, run_gas


def test_sod_exact_matches_toro():
    p_star, v_star = ideal_star((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 1.4)
    assert abs(p_star - 0.30313) < 1e-5 and abs(v_star - 0.92745) < 1e-5
    rho_left, rho_right = ideal_sample((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 1.4, np.array([0.5, 1.5]))[0]
    assert abs(rho_left - 0.42632) < 1e-5 and abs(rho_right - 0.26557) < 1e-5


def test_isothermal_exact_satisfies_jump_conditions():
    left, right, cs = (1.0, 0.0), (0.1, 0.0), 1.0
    rho_star, v_star = isothermal_star(left, right, cs)
    shock = right[1] + cs * np.sqrt(rho_star / right[0])
    # масса и импульс через правую ударную волну в её системе отсчёта
    mass_in, mass_out = right[0] * (right[1] - shock), rho_star * (v_star - shock)
    mom_in = right[0] * (right[1] - shock) ** 2 + cs**2 * right[0]
    mom_out = rho_star * (v_star - shock) ** 2 + cs**2 * rho_star
    assert abs(mass_in - mass_out) < 1e-12 and abs(mom_in - mom_out) < 1e-12
    rho, v = isothermal_sample(left, right, cs, np.array([-2.0, 0.5 * (shock + v_star), 3.0]))
    assert np.allclose(rho, [1.0, rho_star, 0.1]) and np.allclose(v, [0.0, v_star, 0.0])


def test_shock_tubes_converge():
    for test in ("sod", "iso"):
        for order, limit in ((1, 1.2e-2), (2, 3e-3)):
            coarse, fine = l1_error(test, 100, order), l1_error(test, 400, order)
            assert fine < limit and fine < 0.6 * coarse, (test, order, coarse, fine)


def test_background_cosmology():
    c = Cosmology()
    assert abs(c.growth(1e-3) / 1e-3 - 1) < 1e-3
    assert abs(c.a_of_t(c.t_of_a(0.37)) - 0.37) < 1e-12
    a = np.linspace(1e-4, 1, 200001)
    t_numeric = np.trapezoid(1 / (a * c.hubble(a)), a)
    assert abs(t_numeric - c.t_of_a(1.0)) < 1e-5
    eds = Cosmology(omega_m=1.0)
    assert abs(eds.growth(0.5) - 0.5) < 1e-10 and abs(eds.growth_rate(0.5) - 1) < 1e-10


def test_pancake_before_caustic():
    c = Cosmology()
    pancake = Pancake(c)
    n = 128
    exact, _ = pancake.cell_averages(n, A_PRE)
    for kind in ("dust", "isothermal", "adiabatic"):
        out, sim = run_gas(pancake, make_gas(kind, c, n), n, order=2, a_out=(A_PRE,))
        err = np.abs(out[A_PRE][0] - exact).sum() / exact.sum()
        assert err < 2e-3, (kind, err)
        assert abs(sim.mass() / pancake.length - 1) < 1e-13


def test_dual_energy_keeps_cold_gas_cold_and_heats_shocks():
    c = Cosmology()
    pancake = Pancake(c)
    n = 128
    x = -pancake.length / 2 + (np.arange(n) + 0.5) * pancake.length / n
    out, _ = run_gas(pancake, Gas("adiabatic"), n, order=2, a_out=(A_PRE, 1.0))
    for a in (A_PRE, 1.0):
        rho, _, p, _ = out[a]
        t = temperature(p / (2 / 3 * rho))
        t_adiabatic = T_INIT * rho ** (2 / 3) * (A_INIT / a) ** 2
        cold = np.abs(x) > 8
        assert np.abs(t[cold] / t_adiabatic[cold] - 1).max() < 0.1, a
    assert t.max() > 1e6


def test_dark_matter_sheets_follow_zeldovich():
    c = Cosmology()
    pancake = Pancake(c)
    q, x, _ = run_dark_matter(pancake, n_part=4096, a_out=(A_PRE,))[A_PRE]
    assert np.abs(x - pancake.x_of_q(q, A_PRE)).max() < 1e-4


def test_periodic_gravity_reference():
    from gravity_reference import periodic_mode

    n, length, a = 16, 25.0, 0.1
    c = Cosmology()
    rho, phi, acceleration = periodic_mode(n, length, a, c)
    dx = length / n
    lap = sum(np.roll(phi, 1, axis) + np.roll(phi, -1, axis) - 2 * phi
              for axis in range(3)) / dx**2
    np.testing.assert_allclose(lap, c.four_pi_g * (rho - rho.mean()) / a, atol=1e-13, rtol=0)
    gas = Gas("dust")
    U = Gas3D(gas).conserved(rho, np.zeros_like(acceleration), np.zeros_like(rho), a)
    sim = Sim3D(gas, U, dx, c, c.t_of_a(a))
    np.testing.assert_allclose(-sim.grad_phi(rho, a) / a, acceleration, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(sim.grad_phi(np.ones_like(rho), a), 0)


def test_initial_conditions_have_requested_spectrum():
    c = Cosmology()
    power = LinearPower(c)
    assert abs(power.sigma(8.0) - c.sigma8) < 1e-6
    rho, vel = initial_conditions(64, 256.0, c, 0.02, seed=1)
    assert abs(rho.mean() - 1) < 1e-12
    k, p, p_exp, count = measure_power(rho - 1, 256.0, power, 0.02)
    good = count >= 100
    assert abs(np.mean(p[good] / p_exp[good]) - 1) < 0.05
    # одно зерно — одно поле
    rho2, _ = initial_conditions(64, 256.0, c, 0.02, seed=1)
    assert np.array_equal(rho, rho2)


def test_force_snapshot_order_and_sign():
    from verify_physics import check_force

    n = 4
    expected = np.arange(3 * n**3, dtype=float).reshape(3, n, n, n)
    ref = {"n": n, "acceleration_mode": expected}
    external = expected.transpose(0, 3, 2, 1)
    uniform = np.zeros_like(expected)
    assert check_force(ref, external, uniform, "zyx", 0)
    assert not check_force(ref, external, uniform, "xyz", 0)
    assert not check_force(ref, -external, uniform, "zyx", 0)
    uniform[0, 0, 0, 0] = 1
    assert not check_force(ref, external, uniform, "zyx", 0)


def test_growth_snapshot_epochs_and_linear_normalization():
    from verify_physics import growth_rows

    a0, a = 0.02, 0.1
    c = Cosmology()
    rng = np.random.default_rng(42)
    delta = rng.normal(0, 1e-4, size=(32, 32, 32))
    delta -= delta.mean()
    rho = 1 + delta * (c.growth(a) / c.growth(a0))
    archive = dict(delta_init=delta, length=64.0, a_init=a0, omega_m=c.omega_m, a_out=[a])
    archive["dust_a0.100"] = rho
    row, = growth_rows(archive, "dust", None, None)
    assert row[3] == 18 and row[4] < 1e-14 and abs(row[5] - 1) < 1e-12
    archive["a_out"] = [a, a]
    with np.testing.assert_raises(ValueError):
        list(growth_rows(archive, "dust", None, None))


def test_float32_snapshot_mass_drift():
    rho = np.ones((4, 4, 4), dtype=np.float32)
    rho[0, 0, 0] += 2.0**-23
    assert mass_drift(rho) == 2.0**-29


def test_initial_modes_on_odd_and_even_grids():
    from ics import gaussian_field

    for n in (7, 8):
        # При P = dx³ = 1 генератор сохраняет все допустимые моды белого шума.
        actual = gaussian_field(n, n, lambda k, a: np.ones_like(k), 1.0, seed=42)
        expected = np.fft.rfftn(np.random.default_rng(42).standard_normal((n, n, n)))
        expected[0, 0, 0] = 0
        if n == 8:
            expected[4, :, :] = expected[:, 4, :] = expected[:, :, 4] = 0
        np.testing.assert_array_equal(actual, expected)


def test_odd_grid_modes_survive_particle_interpolation():
    from pm3d import pad_modes

    # Волна с максимальной частотой по x и y на сетке 7³.
    def wave(n):
        phase = np.arange(n) * (6 * np.pi / n)
        return np.broadcast_to(np.cos(phase[:, None, None] + phase[None, :, None]), (n, n, n))

    finer = pad_modes(np.fft.rfftn(wave(7)), 7, 14)
    np.testing.assert_allclose(np.fft.irfftn(finer), wave(14), atol=1e-14)


def test_gaussian_power_uncertainty():
    from ics import power_statistics

    # При L = 2π в первом слое 6 мод с k² = 1 и 12 мод с k² = 2.
    _, _, expected, count, sigma = power_statistics(
        np.zeros((5, 5, 5)), 2 * np.pi, lambda k, a: k**2)
    assert count[0] == 18
    np.testing.assert_allclose(expected[0], 30 / 18)
    np.testing.assert_allclose(sigma[0], np.sqrt(2 * 54) / 18)
    # На сетке 2³ каждая ненулевая мода лежит на плоскости Найквиста.
    _, _, expected, _, sigma = power_statistics(
        np.zeros((2, 2, 2)), 2 * np.pi, lambda k, a: k**2)
    assert expected[0] == sigma[0] == 0


def test_3d_reproduces_1d_along_every_axis():
    """Блин вдоль x, y и z в 3D-коде совпадает с 1D-кодом до округления, включая ударные волны."""
    c = Cosmology()
    pancake = Pancake(c)
    n = 32
    rho, mom = pancake.cell_averages(n, A_INIT)
    v = mom / rho
    gas = make_gas("adiabatic", c, n)
    p = (gas.gamma - 1) * rho * internal_energy(T_INIT)
    t0 = c.t_of_a(A_INIT)
    sim1 = Sim1D(gas, gas.conserved(rho, v, p, A_INIT), pancake.length, order=2, cosmo=c, t=t0)
    sim1.run_to_a(0.5)
    for axis in range(3):
        shape = [1, 1, 1]
        shape[axis] = n
        vel = np.zeros([3] + shape)
        vel[axis] = v.reshape(shape)
        U = Gas3D(gas).conserved(rho.reshape(shape), vel, p.reshape(shape), A_INIT)
        sim3 = Sim3D(gas, U, pancake.length / n, c, t0)
        sim3.run_to_a(0.5)
        assert np.abs(sim3.U[0].ravel() - sim1.U[0]).max() < 1e-9, axis


def test_particle_mesh_follows_zeldovich():
    """Тёмная материя частицами до схлопывания отстаёт от точного решения меньше чем на треть ячейки."""
    c = Cosmology()
    pancake = Pancake(c)
    n, length = 16, pancake.length
    q1 = -length / 2 + (np.arange(n) + 0.5) * length / n
    qx, qy, qz = [g.ravel() for g in np.meshgrid(q1, q1, q1, indexing="ij")]
    pos = np.array([pancake.x_of_q(qx, A_INIT), qy, qz]) % length
    u = np.zeros_like(pos)
    u[0] = A_INIT * pancake.velocity(qx, A_INIT)
    pos, _ = ParticleMesh(n, length, c).run(pos, u, A_INIT, (A_PRE,))
    err = (pos[0] - pancake.x_of_q(qx, A_PRE) + length / 2) % length - length / 2
    assert np.abs(err).max() < length / n / 3


def test_3d_linear_growth_matches_theory():
    """Малое возмущение растёт как D(a) и в газе, и в тёмной материи (на больших масштабах до 1%)."""
    import web3d
    from checks import growth_ratio

    c = Cosmology()
    n, length = 32, 64.0  # на 16³ даже первый слой k — уже 0,16 k_Найквиста, и схема теряет там 2–5%
    delta_k, delta, vel = web3d.initial_fields(n, length, c, scale=1e-8)
    out = {}
    web3d.run_gas("dust", delta, vel, n, length, c, out, dtype=np.float64)
    web3d.run_dark_matter(delta_k, n, length, c, out, dtype=np.float64)
    for start, name in ((delta, "dust"), (out["dm_init"] - 1, "dm")):
        k, ratio, _ = growth_ratio(start, web3d.A_INIT, out[web3d.key(name, 0.25)] - 1, 0.25, length, c)
        large = k < 0.1 * np.pi * n / length
        assert np.abs(ratio[large] - 1).max() < 0.01, (name, ratio[large])
    assert out["dust_mass_drift"].max() < 1e-12


def test_render_stops_at_requested_epoch():
    import sys
    from unittest.mock import patch

    import render_snapshot
    import web3d

    gas_epochs, dm_epochs = [], []

    class EarlySim(web3d.Sim3D):
        def run_to_a(self, a_end):
            assert a_end <= 0.1
            gas_epochs.append(a_end)
            super().run_to_a(a_end)

    class EarlyPM(web3d.ParticleMesh):
        def run(self, pos, u, a_start, a_out, **kwargs):
            assert max(a_out) <= 0.1
            dm_epochs.extend(a_out)
            return super().run(pos, u, a_start, a_out, **kwargs)

    for matter in ("adiabatic", "dm"):
        argv = ["render_snapshot.py", "--size", "4", "--a", "0.1", "--matter", matter,
                "--renderer", sys.executable]
        with patch.object(sys, "argv", argv), patch.object(web3d, "Sim3D", EarlySim), \
                patch.object(web3d, "ParticleMesh", EarlyPM), \
                patch.object(render_snapshot.subprocess, "run") as render:
            render_snapshot.main()
            render.assert_called_once()
    assert gas_epochs == [0.1] and dm_epochs == [0.1]


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"пройдено {len(tests)}")
