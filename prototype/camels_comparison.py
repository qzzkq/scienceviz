"""Спектр адиабатического прототипа и CAMELS IllustrisTNG EX_0 при z=0."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from cosmology import Cosmology
from ics import measure_power
from web3d import initial_fields, key, run_gas


N, LENGTH = 64, 25.0
DATASET_SHA256 = "95b454894425d23feaac399085efd929b58f98baafc55996b618ff6b61ab18c7"


def write_comparison(rho, dataset, output):
    fields = np.load(dataset, mmap_mode="r")
    if fields.shape != (4, 128, 128, 128) or rho.shape != (N, N, N):
        raise ValueError("Ожидаются четыре куба CAMELS 128³ и один куб прототипа 64³")
    camels = fields[0].reshape(N, 2, N, 2, N, 2).mean(axis=(1, 3, 5), dtype=np.float64)
    spectra = []
    for field in (rho, camels):
        field = field.astype(np.float64, copy=False)
        k, p, _, count = measure_power(field / field.mean() - 1, LENGTH)
        spectra.append(p)
    gas_p, camels_p = spectra
    reliable = k <= 0.2 * np.pi * N / LENGTH
    k, gas_p, camels_p, count = (v[reliable] for v in (k, gas_p, camels_p, count))
    ratio = gas_p / camels_p
    output.mkdir(exist_ok=True, parents=True)
    np.savetxt(output / "camels-spectrum.csv", np.column_stack((k, count, gas_p, camels_p, ratio)),
               delimiter=",", header="k_h_Mpc,modes,P_gas_Mpch3,P_CAMELS_Mpch3,ratio",
               comments="", fmt=["%.9g", "%d", "%.9g", "%.9g", "%.9g"])
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 6), layout="constrained")
    top.loglog(k, gas_p, "o-", label="Адиабатический газ")
    top.loglog(k, camels_p, "s-", label="CAMELS, газ IllustrisTNG EX₀")
    top.set(title="Спектр газа при z = 0, куб 25 Мпк/h", ylabel="P(k), (Мпк/h)³")
    top.legend()
    bottom.semilogx(k, ratio, "o-", color="tab:purple")
    bottom.axhline(1, color="grey", linestyle="--")
    bottom.set(xlabel="k, h/Мпк", ylabel="P газа / P CAMELS")
    fig.savefig(output / "camels-spectrum.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.dataset.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != DATASET_SHA256:
        parser.error("Нужен исходный набор Grids_Mgas_IllustrisTNG_EX_128_z=0.0.npy (сверка SHA-256)")
    c = Cosmology(omega_m=0.3, sigma8=0.8)
    _, delta, velocity = initial_fields(N, LENGTH, c)
    snapshots = {}
    start = perf_counter()
    steps = run_gas("adiabatic", delta, velocity, N, LENGTH, c, snapshots)
    print(f"{steps} шагов за {perf_counter() - start:.2f} с, "
          f"дрейф массы на эпохах вывода {snapshots['adiabatic_mass_drift']}")
    write_comparison(snapshots[key("adiabatic", 1.0)], args.dataset, args.output)
