"""Run the Ч1 analytic gravity fixture against the linked PR6 probe."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from cosmology import Cosmology
from gravity_reference import periodic_mode


def check(probe):
    n = 32
    rho, phi, acceleration = periodic_mode(n, 64.0, 0.1, Cosmology())
    boundary = np.ones(rho.shape, dtype=bool)
    boundary[1:-1, 1:-1, 1:-1] = False
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("input", "field", "max_abs", "rms", "boundary_max_abs", "tolerance"))
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        for name, density in (("uniform", np.ones_like(rho)), ("mode", rho)):
            density.T.astype("<f4").tofile(base / f"{name}-rho.bin")
        subprocess.run([probe.resolve()], cwd=base, check=True)
        passed = True
        for name in ("uniform", "mode"):
            potential = np.fromfile(base / f"{name}-phi.bin", "<f4").reshape(rho.shape).T.astype(float)
            g = np.fromfile(base / f"{name}-acceleration.bin", "<f8").reshape(acceleration.shape)
            expected_phi = phi if name == "mode" else np.zeros_like(phi)
            difference = potential - expected_phi
            differences = [difference - difference.mean()]
            for actual, expected in zip(g, acceleration):
                differences.append(actual.T - expected if name == "mode" else actual.T)
            tol = 5e-6 if name == "mode" else 0
            for label, error in zip(("phi_centered", "gx", "gy", "gz"), differences):
                maximum = np.max(np.abs(error))
                writer.writerow((name, label, maximum, np.sqrt(np.mean(error**2)),
                                 np.max(np.abs(error[boundary])), tol))
                passed &= maximum <= tol
        return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    sys.exit(0 if check(parser.parse_args().probe) else 1)
