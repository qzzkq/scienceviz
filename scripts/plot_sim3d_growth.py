"""Plot the measured power relative to linear growth for each saved epoch."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    rows = np.atleast_1d(np.genfromtxt(source, delimiter=",", names=True))
    fig, ax = plt.subplots(figsize=(7.6, 4.3), layout="constrained")
    ax.axhline(0, color="0.35", lw=1, linestyle="--")
    for epoch in np.unique(rows["a"]):
        shell = np.sort(rows[rows["a"] == epoch], order="k_h_Mpc")
        deviation = 100 * (shell["power_growth_ratio"] - 1)
        ax.plot(shell["k_h_Mpc"], deviation, marker="o", label=f"a = {epoch:g}")
    ax.set(title=f"Рост мощности на крупных масштабах · сетка {int(rows['size'][0])}³",
           xlabel="Волновое число k, h/Мпк", ylabel="Отклонение от линейного роста, %")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.csv, args.output)
