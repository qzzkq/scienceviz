"""Контрольный вход и эталон для QZZ-24/28. Запуск из корня: python3 prototype/gravity_reference.py out/ch1/reference.npz"""
import argparse
from pathlib import Path

import numpy as np

from checks import growth_ratio, mass_drift
from cosmology import Cosmology
from hydro1d import Gas
from hydro3d import Gas3D, Sim3D
from web3d import A_INIT, SEED, initial_fields


def periodic_mode(n, length, a, cosmo):
    """Потенциал семиточечного Пуассона и ускорение −∇φ/a для наклонной моды."""
    dx = length / n
    centers = (np.arange(n) + 0.5) * dx
    xyz = np.meshgrid(centers, centers, centers, indexing="ij", sparse=True)
    k = (2 * np.pi / length) * np.array([1, 2, 3])
    phase = sum(kd * xd for kd, xd in zip(k, xyz))
    amplitude = 0.01
    eigenvalue = -4 * np.sum(np.sin(k * dx / 2)**2) / dx**2
    phi_amplitude = amplitude * cosmo.four_pi_g / (a * eigenvalue)
    phi = phi_amplitude * np.sin(phase)
    acceleration = np.array([-phi_amplitude * np.sin(kd * dx) / (a * dx) * np.cos(phase)
                             for kd in k])
    return 1 + amplitude * np.sin(phase), phi, acceleration


def generate(path):
    n, length, a_mode = 32, 64.0, 0.1
    c = Cosmology()
    rho, phi, acceleration = periodic_mode(n, length, a_mode, c)
    _, delta, velocity = initial_fields(n, length, c, scale=1e-8)
    gas = Gas("dust")
    initial = Gas3D(gas).conserved(1 + delta, velocity, np.zeros_like(delta), A_INIT)
    sim = Sim3D(gas, initial, length / n, c, c.t_of_a(A_INIT))
    measured = -sim.grad_phi(rho, a_mode) / a_mode
    force_error = np.max(np.abs(measured - acceleration))
    uniform = np.ones_like(rho)
    np.testing.assert_array_equal(sim.grad_phi(uniform, a_mode), 0)
    np.testing.assert_allclose(measured, acceleration, atol=1e-12, rtol=0)

    a_end = 0.25
    sim.run_to_a(a_end)
    k, ratio, count = growth_ratio(delta, A_INIT, sim.U[0] - 1, a_end, length, c)
    large = k < 0.1 * np.pi * n / length
    growth_error = np.max(np.abs(ratio[large] - 1))
    drift = mass_drift(sim.U[0])
    if not (growth_error < 0.01 and drift < 1e-12):
        raise ValueError(f"Контроль роста или массы не прошёл: {growth_error=}, {drift=}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, n=n, length=length, a_mode=a_mode, a_init=A_INIT, a_end=a_end,
                        seed=SEED, power_scale=1e-8, **vars(c), rho_uniform=uniform,
                        rho_mode=rho, phi_mode=phi, acceleration_mode=acceleration,
                        rho_init=initial[0], velocity_init=velocity, rho_end=sim.U[0],
                        k=k, growth_ratio=ratio, mode_count=count)
    print(f"max |Δg| = {force_error:.3e}, |ΔM/M| = {drift:.3e}")
    print(f"k = {k[large]}, рост P/P_теория = {ratio[large]}, число мод = {count[large]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    generate(parser.parse_args().archive)
