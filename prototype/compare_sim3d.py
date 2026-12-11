"""Прогон C++ и Python на одном наборе начальных полей и сверка снимков."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import scipy

from checks import growth_ratio
from cosmology import Cosmology, internal_energy
from hydro1d import Gas
from hydro3d import Gas3D, Sim3D
from web3d import A_INIT, A_OUT, SEED, T_INIT, initial_fields, key

FIELDS = ("rho", "mom_x", "mom_y", "mom_z", "energy", "entropy")
CUBE_HEADER = struct.Struct("<8sI")


def write_field(path, field):
    with path.open("wb") as file:
        file.write(CUBE_HEADER.pack(b"SVZCUBE1", field.shape[0]))
        np.ascontiguousarray(field.transpose(2, 1, 0), dtype="<f4").tofile(file)


def read_field(path, n):
    with path.open("rb") as file:
        if file.read(CUBE_HEADER.size) != CUBE_HEADER.pack(b"SVZCUBE1", n):
            raise ValueError(f"неверный заголовок куба {path}")
        values = np.fromfile(file, dtype="<f4")
    return values.reshape(n, n, n).transpose(2, 1, 0)


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision():
    repo = Path(__file__).resolve().parents[1]
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()


def compare(args):
    n, length, a_out = args.size, args.length, args.a_out
    if n < 8 or n > 512 or n % 2:
        raise ValueError("размер должен быть чётным от 8 до 512")
    if not np.isfinite(length) or length <= 0:
        raise ValueError("сторона куба должна быть положительной")
    if any(not np.isfinite(a) for a in a_out) or not np.all(np.diff([A_INIT, *a_out]) > 0):
        raise ValueError("масштабные факторы снимков должны возрастать после a_init")
    if len({key("adiabatic", a) for a in a_out}) != len(a_out):
        raise ValueError("масштабные факторы снимков должны различаться при округлении до 0.001")

    cosmo = Cosmology()
    gas = Gas("adiabatic")
    _, delta, velocity = initial_fields(n, length, cosmo)
    rho = 1 + delta
    pressure = (gas.gamma - 1) * rho * internal_energy(T_INIT)
    initial = Gas3D(gas).conserved(rho, velocity, pressure, A_INIT)
    ini_dir = args.out / "initial"
    args.out.mkdir(parents=True, exist_ok=False)
    ini_dir.mkdir()
    for name, field in zip(FIELDS, initial):
        write_field(ini_dir / f"{name}.f32", field)
    # Обе реализации получают ровно одинаковые поля после квантования в float32.
    initial = np.array([read_field(ini_dir / f"{name}.f32", n) for name in FIELDS], dtype=float)
    cpp_dir = args.out / "cpp"
    command = [str(args.solver.resolve()), str(ini_dir), str(cpp_dir), str(length), str(cosmo.omega_m),
               str(A_INIT), *map(str, a_out)]
    manifest = {
        "git_head": git_revision(), "solver_sha256": sha256(args.solver),
        "comparison_script_sha256": sha256(Path(__file__)),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "size": n, "length": length, "omega_m": cosmo.omega_m,
        "a_init": A_INIT, "a_out": a_out, "temperature_init": T_INIT, "seed": SEED,
        "gas": gas.kind, "gamma": gas.gamma, "cfl": 0.4, "max_dlna": 0.01,
        "input_sha256": {p.name: sha256(p) for p in sorted(ini_dir.glob("*.f32"))},
        "cpp_command": command,
    }
    (args.out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    subprocess.run(command, check=True)
    with (cpp_dir / "mass.csv").open(newline="") as file:
        log = list(csv.DictReader(file))
    snapshots = [row for row in log if row["snapshot"]]
    np.testing.assert_allclose([float(row["a"]) for row in snapshots], [A_INIT, *a_out], rtol=2e-14)
    np.testing.assert_array_equal(read_field(cpp_dir / snapshots[0]["snapshot"], n), initial[0])

    sim = Sim3D(gas, initial, length / n, cosmo, cosmo.t_of_a(A_INIT))
    mass0 = sim.mass()
    delta_init = initial[0] - 1
    metadata = dict(delta_init=delta_init, length=length, a_out=np.array(a_out))
    cpp_archive, python_archive = dict(metadata), dict(metadata)
    rows = []
    for a, record in zip(a_out, snapshots[1:]):
        sim.run_to_a(a)
        rho_py = sim.U[0]
        rho_cpp = read_field(cpp_dir / record["snapshot"], n)
        mass_cpp = float(record["mass"])
        np.testing.assert_allclose(rho_cpp.sum(dtype=float) * sim.dx**3, mass_cpp, rtol=2e-14)
        cpp_archive[key(gas.kind, a)] = rho_cpp
        python_archive[key(gas.kind, a)] = rho_py.copy()
        k, cpp_growth, _ = growth_ratio(delta_init, A_INIT, rho_cpp.astype(float) - 1, a, length, cosmo)
        _, py_growth, _ = growth_ratio(delta_init, A_INIT, rho_py - 1, a, length, cosmo)
        difference = rho_cpp - rho_py
        row = dict(a=a, cpp_steps=int(record["step"]), python_steps=sim.steps,
                   cpp_mass=mass_cpp, python_mass=sim.mass(),
                   cpp_mass_drift=(mass_cpp - mass0) / mass0,
                   python_mass_drift=(sim.mass() - mass0) / mass0,
                   density_max_abs=float(np.max(np.abs(difference))),
                   density_rms=float(np.sqrt(np.mean(difference**2))))
        for i in range(3):
            shell = i + 1
            row[f"k_{shell}"] = k[i]
            row[f"cpp_growth_{shell}"] = cpp_growth[i]
            row[f"python_growth_{shell}"] = py_growth[i]
            row[f"growth_rel_diff_{shell}"] = cpp_growth[i] / py_growth[i] - 1
        rows.append(row)
        print(f"a={a:g}  drift C++/Python={row['cpp_mass_drift']:+.3e}/{row['python_mass_drift']:+.3e}"
              f"  growth C++/Python={cpp_growth[:3] / py_growth[:3]}  max |Δρ|={row['density_max_abs']:.3e}",
              flush=True)

    np.savez_compressed(args.out / "cpp_snapshots.npz", **cpp_archive)
    np.savez_compressed(args.out / "python_snapshots.npz", **python_archive)
    with (args.out / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"max |ΔM/M0| over all C++ steps: {max(abs(float(row['relative_mass_drift'])) for row in log):.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--length", type=float, default=25.0)
    parser.add_argument("--a-out", nargs="+", type=float, default=list(A_OUT))
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
