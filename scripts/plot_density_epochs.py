"""Plot the mean density along z with a fixed physical scale for four epochs."""
import argparse
import csv
import json
from pathlib import Path
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


def plot(run, output):
    meta = json.loads((run / "initial/initial.json").read_text())
    n, length = meta["size"], meta["length"]
    with (run / "cpp/mass.csv").open() as stream:
        snapshots = [row for row in csv.DictReader(stream) if row["snapshot"]]
    epochs = [0.1, 0.25, 0.5, 1.0]
    np.testing.assert_allclose([float(r["a"]) for r in snapshots], [meta["a_init"], *epochs])
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.1), layout="constrained", sharey=True)
    for ax, row, a in zip(axes, snapshots[1:], epochs):
        path = run / "cpp" / row["snapshot"]
        with path.open("rb") as stream:
            if stream.read(12) != struct.pack("<8sI", b"SVZCUBE1", n) or path.stat().st_size != 12 + 4*n**3:
                raise ValueError(f"invalid cube: {path}")
        cube = np.memmap(path, dtype="<f4", mode="r", offset=12, shape=(n, n, n))
        projected = cube.mean(axis=0, dtype=float)
        if not np.all(np.isfinite(projected) & (projected > 0)):
            raise ValueError(f"invalid projection: {path}")
        image = ax.imshow(projected, origin="lower", extent=(0, length, 0, length),
                          interpolation="nearest", cmap="inferno", norm=LogNorm(0.5, 2.0))
        ax.set_title(f"a = {a:g}    z = {1/a - 1:g}")
        ax.set_xlabel("x, Мпк/h")
    axes[0].set_ylabel("y, Мпк/h")
    colorbar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=0.5,
                            pad=0.08, extend="both", ticks=[0.5, 1, 2], format="%g")
    colorbar.minorticks_off()
    colorbar.set_label("Плотность, усреднённая вдоль z, в единицах средней плотности")
    fig.suptitle(f"Рост структуры газа   ·   {n}³ ячеек   ·   куб {length:g} Мпк/h")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)
