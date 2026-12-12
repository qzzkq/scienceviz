"""Verify one MPI output directory against the serial run and print physical diagnostics."""
import csv
from pathlib import Path
import sys
import numpy as np


def field(path):
    raw = path.read_bytes()
    if raw[:12] != b"SVZCUBE1" + (32).to_bytes(4, "little") or len(raw) != 12 + 4*32**3:
        raise ValueError(f"Invalid cube: {path}")
    return np.frombuffer(raw, dtype="<f4", offset=12).astype(float)


def compare(reference, directory):
    mass_file = directory / "mass.csv"
    if mass_file.read_bytes() != (reference / "mass.csv").read_bytes():
        raise ValueError(f"Mass history differs: {directory}")
    with mass_file.open() as stream:
        rows = list(csv.DictReader(stream))
    snapshots = [r for r in rows if r["snapshot"]]
    np.testing.assert_array_equal([int(r["step"]) for r in rows], np.arange(397))
    np.testing.assert_allclose([float(r["a"]) for r in snapshots], [0.02, 0.1, 0.25, 0.5, 1])
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["a", "step", "mass", "relative_mass_drift", "density_min", "density_max", "rms_delta"])
    for row in snapshots:
        filename = row["snapshot"]
        path = directory / filename
        if path.read_bytes() != (reference / filename).read_bytes():
            raise ValueError(f"Density differs: {path}")
        rho = field(path)
        if not np.all(np.isfinite(rho) & (rho > 0)):
            raise ValueError(f"Invalid density: {path}")
        mass = rho.sum() * (25/32)**3
        np.testing.assert_allclose(mass, float(row["mass"]), rtol=2e-14)
        delta = rho / rho.mean() - 1
        out.writerow([row["a"], row["step"], mass, row["relative_mass_drift"],
                      rho.min(), rho.max(), np.sqrt(np.mean(delta**2))])


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
