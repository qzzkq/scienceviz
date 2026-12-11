"""Сверка шага C++ на том же входе, что у Python-прототипа."""

import io
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototype"))
from hydro1d import Gas
from hydro3d import Sim3D


class ExpansionOnly:
    four_pi_g = 0.0

    def __init__(self, a_start):
        self.a_start = a_start

    def a_of_t(self, t):
        return self.a_start + t

    def hubble(self, a):
        return 1.0 / a


def main(executable):
    output = subprocess.check_output([executable, "--dump-reference"], text=True)
    header, data = output.split("\n", 1)
    nx, ny, nz, dx, gamma, dt, a0, dt_cpp, cfl_cpp = map(float, header.split())
    # C++ выводит z,y,x, а Python-прототип сопоставляет пространственные оси с x,y,z.
    initial, result = np.loadtxt(io.StringIO(data)).reshape(2, int(nz), int(ny), int(nx), 6)
    sim = Sim3D(Gas("adiabatic", gamma=gamma), initial.transpose(3, 2, 1, 0),
                dx, ExpansionOnly(a0), t=0.0)
    np.testing.assert_allclose(dt_cpp, sim.timestep(), rtol=1e-13)
    assert dt < dt_cpp
    sim.max_dlna = np.inf
    np.testing.assert_allclose(cfl_cpp, sim.timestep(), rtol=1e-13)
    mass0 = sim.mass()
    sim.step(dt)
    expected = sim.U.transpose(3, 2, 1, 0)
    mass_error = abs(result[..., 0].sum() * dx**3 / mass0 - 1)
    print("C++ vs Python max_abs(rho,mx,my,mz,E,S) =", np.max(abs(result - expected), axis=(0, 1, 2)))
    print(f"C++ rel_mass = {mass_error:.3e}")
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=1e-7)
    assert mass_error < 2e-7


if __name__ == "__main__":
    main(sys.argv[1])
