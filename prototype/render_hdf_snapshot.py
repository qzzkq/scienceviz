"""Render a collective HDF5 snapshot (float32 density ordered z,y,x)."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np


def render(snapshot, renderer, output):
    with h5py.File(snapshot, "r") as source, TemporaryDirectory() as tmp:
        density = source["density"]
        a = float(source.attrs["a"])
        if not np.isfinite(a) or a <= 0 or density.ndim != 3 or len(set(density.shape)) != 1:
            raise ValueError("invalid epoch or non-cubic density")
        if density.dtype.kind != "f" or density.dtype.itemsize != 4:
            raise ValueError("expected float32 density")
        path = Path(tmp) / "density.npy"
        cube = np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=density.shape)
        density.read_direct(cube)
        cube.flush()
        del cube
        subprocess.run([renderer.resolve(), "--npy", path, "--out", output], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.snapshot, args.renderer, args.output)
