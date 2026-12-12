"""Сверка контрольной силы и диагностика роста в архивах плотности CosmicViz."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from checks import growth_ratio, mass_drift
from cosmology import Cosmology
from web3d import key


def field(values, shape, label):
    values = np.asarray(values)
    if values.shape != shape or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError(f"{label}: требуется конечное вещественное поле формы {shape}")
    return values.astype(np.float64, copy=False)


def check_force(reference, mode, uniform, order, tolerance):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("абсолютный допуск должен быть конечным и неотрицательным")
    n = int(reference["n"])
    shape = (3, n, n, n)
    expected = field(reference["acceleration_mode"], shape, "эталон")
    mode = field(mode, shape, "наклонная мода")
    uniform = field(uniform, shape, "однородная плотность")
    if order == "zyx":
        mode = mode.transpose(0, 3, 2, 1)
    errors = (float(np.abs(mode - expected).max()), float(np.abs(uniform).max()))
    print(f"max |g − g_ref| = {errors[0]:.10g}, max |g_uniform| = {errors[1]:.10g}, допуск = {tolerance:g}")
    return max(errors) <= tolerance


def parameter(archive, name, fallback):
    if name in archive:
        value = float(archive[name])
        if fallback is not None and not np.isclose(value, fallback, rtol=1e-7, atol=0):
            raise ValueError(f"{name}: аргумент {fallback} расходится с метаданными {value}")
    elif fallback is not None:
        value = fallback
    else:
        raise ValueError(f"в архиве нет {name}, передайте --{name.replace('_', '-')}")
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} должно быть конечным и положительным")
    return value


def growth_rows(archive, matter, a_init, omega_m):
    a_init = parameter(archive, "a_init", a_init)
    length = parameter(archive, "length", None)
    cosmo = Cosmology(omega_m=parameter(archive, "omega_m", omega_m))
    epochs = np.asarray(archive["a_out"], dtype=float)
    if (epochs.ndim != 1 or not epochs.size or not np.isfinite(epochs).all()
            or np.any(np.diff(np.r_[a_init, epochs]) <= 0)):
        raise ValueError("a_out должен содержать возрастающие эпохи после a_init")
    keys = [key(matter, a) for a in epochs]
    if len(set(keys)) != len(keys):
        raise ValueError("две эпохи соответствуют одному ключу снимка")
    start = archive["delta_init"]
    n = start.shape[0] if start.ndim == 3 else 0
    shape = (n, n, n)
    start = field(start, shape, "начальный контраст плотности")
    if n < 2 or np.any(start < -1):
        raise ValueError("недопустимая начальная плотность или размер сетки")
    for a, name in zip(epochs, keys):
        rho = field(archive[name], shape, name)
        if np.any(rho < 0):
            raise ValueError(f"{name}: отрицательная плотность")
        k, ratio, count = growth_ratio(start, a_init, rho - 1, a, length, cosmo,
                                       kmax=0.1 * np.pi * n / length)
        if not k.size or not np.isfinite(ratio).all():
            raise ValueError(f"{name}: рост на крупных масштабах не определён")
        drift = mass_drift(rho)
        for ki, ri, ni in zip(k, ratio, count):
            yield n, a, ki, ni, drift, ri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    force = commands.add_parser("force", help="сверить ускорения −∇φ/a на двух контрольных входах")
    force.add_argument("reference", type=Path)
    force.add_argument("mode", type=Path, help="ускорение для rho_mode в NPY")
    force.add_argument("uniform", type=Path, help="ускорение для rho_uniform в NPY")
    force.add_argument("--order", choices=("xyz", "zyx"), required=True,
                       help="пространственные оси; первая ось всегда задаёт компоненты x, y, z")
    force.add_argument("--atol", type=float, required=True)
    growth = commands.add_parser("growth", help="вывести CSV по эпохам и крупным модам")
    growth.add_argument("snapshot", type=Path)
    growth.add_argument("--matter", choices=("adiabatic", "dust", "isothermal"), default="adiabatic")
    growth.add_argument("--a-init", type=float, help="начальная эпоха для архивов без метаданных")
    growth.add_argument("--omega-m", type=float, help="Ωm для архивов без метаданных")
    args = parser.parse_args()
    try:
        if args.command == "force":
            with np.load(args.reference, allow_pickle=False) as ref:
                ok = check_force(ref, np.load(args.mode, allow_pickle=False),
                                 np.load(args.uniform, allow_pickle=False), args.order, args.atol)
            return 0 if ok else 1
        with np.load(args.snapshot, allow_pickle=False) as archive:
            rows = list(growth_rows(archive, args.matter, args.a_init, args.omega_m))
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("n", "a", "k_h_Mpc", "mode_count", "abs_mean_rho_minus_1", "power_growth_ratio"))
        writer.writerows(rows)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
