"""Measure mass and large-scale growth from scienceviz_sim3d outputs."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from compare_sim3d import Cosmology, growth_ratio, read_field, sha256


def analyze(directory, epochs):
    initial = directory / "initial"
    cpp = directory / "cpp"
    meta = json.loads((initial / "initial.json").read_text())
    for name, digest in meta["sha256"].items():
        if sha256(initial / name) != digest:
            raise ValueError(f"input checksum mismatch: {name}")
    n, length = meta["size"], meta["length"]
    parameters = meta["cosmology"].copy()
    omega_l = parameters.pop("omega_l")
    cosmo = Cosmology(**parameters)
    np.testing.assert_allclose(cosmo.omega_l, omega_l)
    rho0 = read_field(initial / "rho.f32", n)
    with (cpp / "mass.csv").open() as source:
        rows = list(csv.DictReader(source))
    np.testing.assert_array_equal([int(row["step"]) for row in rows], np.arange(len(rows)))
    times = np.array([float(row["a"]) for row in rows])
    if not np.all(np.diff(times) > 0):
        raise ValueError("invalid epoch sequence")
    snapshots = [row for row in rows if row["snapshot"]]
    np.testing.assert_allclose([float(r["a"]) for r in snapshots], [meta["a_init"], *epochs], atol=0, rtol=2e-14)
    np.testing.assert_array_equal(read_field(cpp / snapshots[0]["snapshot"], n), rho0)
    mass0 = rho0.sum(dtype=float) * (length / n)**3
    masses = np.array([float(r["mass"]) for r in rows])
    drifts = (masses - mass0) / mass0
    np.testing.assert_allclose(drifts, [float(r["relative_mass_drift"]) for r in rows], atol=2e-14)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("size", "a", "step", "max_mass_drift_over_run", "k_h_Mpc", "modes", "power_growth_ratio"))
    delta0 = rho0.astype(float) - 1
    for row in snapshots[1:]:
        rho = read_field(cpp / row["snapshot"], n)
        if not np.isfinite(rho).all() or rho.min() <= 0:
            raise ValueError("invalid snapshot density")
        np.testing.assert_allclose(rho.sum(dtype=float) * (length / n)**3, float(row["mass"]), rtol=2e-14)
        a = float(row["a"])
        k, ratio, counts = growth_ratio(delta0, meta["a_init"], rho.astype(float) - 1, a,
                                        length, cosmo, kmax=0.1 * np.pi * n / length)
        if not len(k) or not np.isfinite(ratio).all():
            raise ValueError("invalid growth ratios")
        for wave, count, value in zip(k, counts, ratio):
            writer.writerow((n, a, row["step"], np.max(np.abs(drifts)), wave, count, value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("epochs", nargs="+", type=float)
    args = parser.parse_args()
    analyze(args.directory, args.epochs)
