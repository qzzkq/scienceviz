"""Measure density spectra on a common sphere in Fourier space."""
import argparse
import base64
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfftn

from compare_sim3d import read_field, sha256
from resolution_series import validate


def sphere(base):
    k = np.arange(1 - base//2, base//2)
    x, y, z = np.meshgrid(k, k, np.arange(base//2), indexing="ij")
    r = np.sqrt(x*x + y*y + z*z)
    keep = (r > 0) & (r < base/2)
    return x[keep], y[keep], z[keep], r[keep]


def coefficients(rho, coords):
    n = len(rho)
    x, y, z, _ = coords
    delta = rho.astype(float)
    delta /= delta.mean()
    delta -= 1
    # Undo the half-cell translation so complex phases refer to physical x=0.
    return rfftn(delta)[x, y, z] * np.exp(-1j*np.pi*(x+y+z)/n) / n**3


def compare(samples, coords, length):
    *_, z, radius = coords
    shells = radius.astype(int)
    weights = np.where(z == 0, 1, 2)
    counts = np.bincount(shells, weights)[1:]

    def mean(values):
        return np.bincount(shells, weights*values)[1:] / counts

    k = mean(radius) * (2*np.pi/length)
    for (lo, a), (hi, b) in zip(samples, samples[1:]):
        p, q = mean(abs(a)**2), mean(abs(b)**2)
        if np.any(p <= 0) or np.any(q <= 0):
            raise ValueError("empty power shell")
        corr = mean((a*b.conj()).real)/np.sqrt(p*q)
        for row in zip(k, counts.astype(int), p*length**3, q*length**3, p/q, corr):
            yield lo, hi, *row


def report(root, dest, partial=False):
    config = json.loads((root / "series.json").read_text())["config"]
    epochs, length = config["epochs"], config["length"]
    sizes = [n for n in config["sizes"] if (root / str(n) / "done.json").exists()]
    if len(sizes) < 2 or sizes != config["sizes"][:len(sizes)] or (not partial and sizes != config["sizes"]):
        raise ValueError("incomplete refinement series")
    dest.mkdir(exist_ok=True, parents=True)
    coords = sphere(sizes[0])
    summary = []
    for n in sizes:
        case = root / str(n)
        info = json.loads((case / "done.json").read_text())
        steps, drift = validate(case / "result", n, epochs)
        for name, digest in info["sha256"].items():
            if sha256(case / "result" / name) != digest:
                raise ValueError(f"modified output {name}")
        summary.append((n, steps, info["seconds"], drift))
    data = []
    maps = []
    frames, limits = [], []
    for i, epoch in enumerate(epochs):
        samples = []
        frame, limit = [], 1e-8
        for n in sizes:
            path = root / str(n) / "result" / f"density_{i:03}.f32"
            rho = read_field(path, n)
            samples.append((n, coefficients(rho, coords)))
            planes = [np.log10(rho.mean(axis=axis, dtype=float)).T for axis in (2, 1, 0)]
            limit = max(limit, *(np.percentile(abs(m), 99.9) for m in planes))
            frame.append([base64.b64encode(m[::-1].astype("<f4").tobytes()).decode() for m in planes])
            if i == len(epochs)-1:
                maps.append(planes[0])
            del rho
        frames.append(frame)
        limits.append(limit)
        for row in compare(samples, coords, length):
            data.append((epoch, *row))
    with (dest / "spectra.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("a,coarse,fine,k_h_Mpc,modes,P_coarse,P_fine,ratio,correlation".split(","))
        writer.writerows(data)
    with (dest / "summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["n", "steps", "seconds", "max_mass_drift"])
        writer.writerows(summary)

    fig, axes = plt.subplots(1, len(sizes), figsize=(4.6*len(sizes), 4.5), layout="constrained")
    palette = plt.get_cmap("magma")(np.arange(256), bytes=True)[:, :3].tolist()
    viewer = dict(sizes=sizes, epochs=epochs, frames=frames, limits=limits, length=length, palette=palette)
    template = Path(__file__).with_name("resolution_view.html").read_text()
    (dest / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(viewer)))
    limit = limits[-1]
    for ax, n, field in zip(axes, sizes, maps):
        image = ax.imshow(field, origin="lower", extent=[0,length,0,length], cmap="magma",
                          vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set(title=f"{n}³", xlabel="x, Мпк/h")
    axes[0].set_ylabel("y, Мпк/h")
    fig.suptitle(f"Средняя плотность газа вдоль z при a = {epochs[-1]:g}")
    fig.colorbar(image, ax=axes, label="log₁₀ ⟨ρ/ρ̄⟩")
    fig.savefig(dest / "density.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(sizes)-1, figsize=(6*(len(sizes)-1), 4.5),
                             squeeze=False, layout="constrained", sharey=True)
    for ax, lo, hi in zip(axes[0], sizes, sizes[1:]):
        ax.axhline(1, color="0.4", linestyle="--")
        for a in epochs:
            rows = np.array([row for row in data if row[0] == a and row[1] == lo])
            ax.plot(rows[:, 3], rows[:, 7], label=f"a = {a:g}", lw=2)
        ax.set(title=f"{lo}³ / {hi}³", xlabel="k, h/Мпк")
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Отношение спектров мощности")
    axes[0, -1].legend()
    fig.savefig(dest / "ratios.png", dpi=150)
    plt.close(fig)

    lines = ["# Сравнение разрешений", "",
             f"Куб {length:g} Мпк/h, начальные моды сетки {sizes[0]}³. "
             f"Показаны {', '.join(str(n)+'³' for n in sizes)}. "
             "Коэффициенты Фурье приведены к общему началу координат. "
             "Оболочки имеют ширину 2π/L, нулевая мода и частота Найквиста исключены.",
             "", "![Плотность](density.png)", "", "![Спектры](ratios.png)", "",
             "| Сетки | a | Макс. отклонение мощности при k < k_Ny/4 | Мин. корреляция там же |",
             "|---|---:|---:|---:|"]
    for lo, hi in zip(sizes, sizes[1:]):
        for a in epochs:
            subset = [row for row in data if row[0] == a and row[1] == lo
                      and row[3] < np.pi*sizes[0]/(4*length)]
            if subset:
                error = max(abs(row[7]-1) for row in subset)
                corr = min(row[8] for row in subset)
                lines.append(f"| {lo}³ / {hi}³ | {a:g} | {100*error:.5g}% | {corr:.8f} |")
    lines += ["", "За k_Ny принята частота самой грубой сетки. "
              "Различие между сетками не является ошибкой относительно точного решения. "
              "Использована одна реализация поля. Шаг времени адаптивный.",
              "", "[Все оболочки](spectra.csv) · [Масса и длительность](summary.csv)"]
    (dest / "README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report(args.root, args.dest, args.partial)
