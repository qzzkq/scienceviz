"""Measure final checkpoint differences relative to FFTW for the MPI benchmark."""
import csv
import math
from pathlib import Path
import struct
import sys

FIELDS = ("rho", "mom_x", "mom_y", "mom_z", "energy", "entropy", "phi")


def checkpoint(root, solver, mode, target_a):
    run = root / solver
    with (run / "mass.csv").open() as stream:
        last = list(csv.DictReader(stream))[-1]
    step = int(last["step"])
    if step <= 0 or not math.isclose(float(last["a"]), target_a, rel_tol=1e-13):
        raise ValueError(f"{run}: incomplete trajectory")
    path = run / f"checkpoint-{step}"
    state = (path / "state").read_text().split()
    if (len(state) != 10 or state[0] not in ("SVZ_MPI_CHECKPOINT_1", "SVZ_MPI_CHECKPOINT_F64") or int(state[4]) != mode
            or int(state[1]) <= 0 or int(state[7]) != step or float(state[6]) != float(last["time"])):
        raise ValueError(f"{path}: inconsistent checkpoint")
    return path, (int(state[1]), state[0], *(float(state[k]) for k in (2, 3, 5, 6)))


def values(path, n):
    raw = path.read_bytes()
    if path.suffix == ".f64":
        if len(raw) != 8*n**3:
            raise ValueError(f"{path}: invalid double field size")
        data = struct.unpack(f"={n**3}d", raw)
    elif len(raw) != 12 + 4*n**3 or raw[:12] != struct.pack("<8sI", b"SVZCUBE1", n):
        raise ValueError(f"{path}: invalid cube size or header")
    else:
        data = struct.unpack_from(f"<{n**3}f", raw, 12)
    if not all(map(math.isfinite, data)):
        raise ValueError(f"{path}: nonfinite field")
    return data


def compare(root, target_a=0.03):
    reference, metadata = checkpoint(root, "fftw", 0, target_a)
    rows = []
    for mode, solver in enumerate(("cg", "multigrid"), 1):
        path, candidate = checkpoint(root, solver, mode, target_a)
        if candidate != metadata:
            raise ValueError(f"{path}: grid, cosmology, mass or epoch differs from reference")
        for field in FIELDS:
            name = field + (".f64" if metadata[1] == "SVZ_MPI_CHECKPOINT_F64" else ".f32")
            baseline = values(reference / name, metadata[0])
            actual = values(path / name, metadata[0])
            differences = [abs(a-b) for a, b in zip(actual, baseline)]
            rows.append((solver, field, max(differences),
                         math.sqrt(math.fsum(d*d for d in differences)/len(differences))))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("solver", "field", "max_abs_error", "rms_error"))
    writer.writerows(rows)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.03)
