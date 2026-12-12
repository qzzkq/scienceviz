"""Measure density power and the growing-mode velocity relation in a PR6 input set."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import fft
from compare_sim3d import Cosmology, read_field, sha256
from ics import LinearPower


def check(directory):
    meta = json.loads((directory / "initial.json").read_text())
    n, length, a = meta["size"], meta["length"], meta["a_init"]
    params = meta["cosmology"].copy()
    omega_l = params.pop("omega_l")
    cosmo = Cosmology(**params)
    np.testing.assert_allclose(omega_l, cosmo.omega_l)
    for name, digest in meta["sha256"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"checksum mismatch for {name}")
    rho = read_field(directory / "rho.f32", n)
    if not np.isfinite(rho).all() or rho.min() <= 0:
        raise ValueError("invalid input density")

    # Retain low frequencies; include negative x,y partners. Count conjugate
    # partners of positive z explicitly when estimating shell means.
    limit = int(np.ceil(n / 20))
    indices = np.arange(-limit, limit + 1)
    z = np.arange(limit + 1)
    select = np.ix_(indices % n, indices % n, z)

    def modes(field):
        return fft.rfftn(field, workers=1)[select]

    delta = modes(rho.astype(float) - 1)
    kx, ky, kz = np.meshgrid(indices, indices, z, indexing="ij", sparse=True)
    kf = 2 * np.pi / length
    k = np.sqrt(kx**2 + ky**2 + kz**2) * kf
    divergence = np.zeros_like(delta)
    velocity_variance = 0.0
    for name, component in zip(("mom_x", "mom_y", "mom_z"), (kx, ky, kz)):
        velocity = read_field(directory / f"{name}.f32", n).astype(float) / rho
        velocity_variance += np.vdot(velocity, velocity).real / velocity.size
        divergence += 1j * kf * component * modes(velocity)
    growth = a * cosmo.hubble(a) * cosmo.growth_rate(a)
    theory = LinearPower(cosmo)(k, a)
    power = abs(delta)**2 * length**3 / n**6
    weights = np.broadcast_to(np.where(kz > 0, 2, 1), k.shape)
    shells = np.floor(k / kf + 0.5).astype(int)
    # Strict cutoff, applied to each Fourier mode before binning.
    keep = (k > 0) & (k < 0.1 * np.pi * n / length)
    result = []
    for shell in np.unique(shells[keep]):
        mask = keep & (shells == shell)
        w = weights[mask]
        expected = -growth * delta[mask]
        error = divergence[mask] - expected
        result.append(dict(shell=int(shell), modes=int(w.sum()),
                           power_over_EH=float(np.sum(w * power[mask]) / np.sum(w * theory[mask])),
                           relative_divergence_rms=float(np.sqrt(np.sum(w * abs(error)**2)
                                                                 / np.sum(w * abs(expected)**2)))))
    return dict(size=n, length=length, a=a, seed=meta["seed"], dx=length/n,
                rms_displacement_cells=float(np.sqrt(velocity_variance) / (growth * length/n)),
                density_min=float(rho.min()), density_max=float(rho.max()),
                delta_rms=float(rho.std(dtype=float)), low_k_shells=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    print(json.dumps(check(parser.parse_args().initial), indent=2, allow_nan=False))
