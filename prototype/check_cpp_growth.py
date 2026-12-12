"""Measure weak-mode power growth for the C++ dust run on the Ч1 fixture."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from checks import growth_ratio
from cosmology import Cosmology


def check(archive, probe, amplitude):
    with np.load(archive) as ref, TemporaryDirectory() as tmp:
        rho = 1 + amplitude * (ref["rho_init"] - 1)
        n = int(ref["n"])
        length = float(ref["length"])
        a_init, a_end = float(ref["a_init"]), float(ref["a_end"])
        if (n, length, a_init, a_end, float(ref["omega_m"])) != (32, 64, 0.02, 0.25, 0.3175):
            raise ValueError("fixture parameters differ from the C++ experiment")
        src, dst = Path(tmp) / "initial", Path(tmp) / "final"
        with src.open("wb") as file:
            rho.T.astype("<f4").tofile(file)
            for velocity in ref["velocity_init"]:
                (rho * (amplitude * velocity)).T.astype("<f4").tofile(file)
        subprocess.run([probe.resolve(), src, dst], check=True)
        end = np.fromfile(dst, "<f4").reshape(n, n, n).T.astype(float)
        start = rho.astype("<f4").astype(float)
        k, ratio, counts = growth_ratio(start - 1, a_init, end - 1, a_end, length,
                                        Cosmology(), kmax=0.1 * np.pi * n / length)
        print("amplitude_multiplier,k_h_Mpc,modes,power_growth_ratio,relative_mass_drift")
        for wave, count, value in zip(k, counts, ratio):
            print(f"{amplitude},{wave},{count},{value},{end.sum() / start.sum() - 1}")
        return bool(k.size and np.all(np.abs(ratio - 1) < 0.01))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--amplitude", type=float, default=1.0, help="multiplier on initial δ and velocity")
    args = parser.parse_args()
    if not np.isfinite(args.amplitude) or args.amplitude <= 0:
        parser.error("amplitude must be finite and positive")
    raise SystemExit(0 if check(args.archive, args.probe, args.amplitude) else 1)
