"""Compare two complete trajectories sampled at the same expansion factors."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from compare_sim3d import read_field
from resolution_series import validate


def compare(first, second, n, stream):
    with (first / "mass.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["snapshot"]]
    epochs = [float(row["a"]) for row in rows]
    if len(epochs) < 2:
        raise ValueError("need at least two epochs")
    stats = [validate(directory, n, epochs) for directory in (first, second)]
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["a", "max_abs", "rms", "relative_l2_delta", "first_max_drift", "second_max_drift"])
    for row in rows:
        a, b = [read_field(directory / row["snapshot"], n).astype(float)
                for directory in (first, second)]
        diff = a - b
        rms = np.sqrt(np.mean(diff**2))
        ref = np.sqrt(np.mean((b-1)**2))
        writer.writerow([row["a"], np.max(abs(diff)), rms, rms/ref if ref else "",
                         stats[0][1], stats[1][1]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("size", type=int)
    args = parser.parse_args()
    compare(args.first, args.second, args.size, sys.stdout)
