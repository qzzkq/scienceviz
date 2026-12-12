"""Write the six initial fields with the generator from the solver checkout (PYTHONPATH)."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from compare_sim3d import (CUBE_HEADER, A_INIT, FIELDS, SEED, T_INIT, Cosmology, Gas, Gas3D,
                           git_revision, initial_fields, internal_energy, sha256)


def prepare(n, length, destination, *, omega_m=0.3175, sigma8=0.834):
    cosmo = Cosmology(omega_m=omega_m, sigma8=sigma8)
    gas = Gas("adiabatic")
    modes, delta, velocity = initial_fields(n, length, cosmo)
    del modes
    rho = 1 + delta
    rms = float(delta.std())
    del delta
    if np.min(rho) <= 0 or not np.isfinite(rho).all():
        raise ValueError("invalid initial density")
    destination.mkdir(parents=True, exist_ok=False)
    hydro = Gas3D(gas)
    with ExitStack() as stack:
        files = [stack.enter_context((destination / f"{name}.f32").open("xb")) for name in FIELDS]
        for file in files:
            file.write(CUBE_HEADER.pack(b"SVZCUBE1", n))
        for z in range(n):
            density = rho[:, :, z]
            pressure = (gas.gamma - 1) * density * internal_energy(T_INIT)
            fields = hydro.conserved(density, velocity[:, :, :, z], pressure, A_INIT)
            for field, file in zip(fields, files):
                values = np.ascontiguousarray(field.T, dtype="<f4")
                if not np.isfinite(values).all():
                    raise ValueError("invalid initial field")
                values.tofile(file)
    hashes = {p.name: sha256(p) for p in sorted(destination.glob("*.f32"))}
    metadata = dict(size=n, length=length, a_init=A_INIT, seed=SEED, temperature=T_INIT,
                    generator_revision=git_revision(), cosmology=vars(cosmo),
                    density_min=float(rho.min()), delta_rms=rms, sha256=hashes)
    (destination / "initial.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int)
    parser.add_argument("length", type=float)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--omega-m", type=float, default=0.3175)
    parser.add_argument("--sigma8", type=float, default=0.834)
    args = parser.parse_args()
    if not 0 < args.omega_m <= 1 or not np.isfinite(args.sigma8) or args.sigma8 <= 0:
        parser.error("require 0 < omega_m <= 1 and finite positive sigma8")
    prepare(args.size, args.length, args.destination, omega_m=args.omega_m, sigma8=args.sigma8)
