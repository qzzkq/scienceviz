"""Run a reproducible refinement series and reuse verified completed resolutions."""
import argparse
import csv
import json
import fcntl
from pathlib import Path
import subprocess
import time

import numpy as np

from compare_sim3d import A_INIT, A_OUT, FIELDS, git_revision, read_field, sha256
from prepare_sim3d import prepare


def validate(output, n, epochs):
    with (output / "mass.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    snapshots = [row for row in rows if row["snapshot"]]
    if len(snapshots) != len(epochs) or rows[-1] != snapshots[-1]:
        raise ValueError("incomplete trajectory")
    drift = max(abs(float(row["relative_mass_drift"])) for row in rows)
    for step, row in enumerate(rows):
        values = [float(row[key]) for key in ("time", "a", "mass", "relative_mass_drift")]
        if int(row["step"]) != step or not np.isfinite(values).all() or values[2] <= 0:
            raise ValueError("invalid mass history")
    if drift > 1e-5:
        raise ValueError(f"excessive mass drift {drift}")
    for i, (row, epoch) in enumerate(zip(snapshots, epochs)):
        if row["snapshot"] != f"density_{i:03}.f32":
            raise ValueError("unexpected snapshot name")
        if not np.isclose(float(row["a"]), epoch, rtol=1e-9, atol=0):
            raise ValueError("wrong snapshot epoch")
        rho = read_field(output / row["snapshot"], n)
        if not np.isfinite(rho).all() or rho.min() <= 0:
            raise ValueError("invalid density")
    return len(rows)-1, drift


def run(solver, root, sizes, length, epochs, gpu):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(solver, root, sizes, length, epochs, gpu)


def _run(solver, root, sizes, length, epochs, gpu):
    if (len(sizes) < 2 or sizes[0] < 4 or sizes[0] % 2 or
            any(b != 2*a for a, b in zip(sizes, sizes[1:])) or
            not np.isfinite(length) or length <= 0 or len(epochs) < 2 or epochs[0] != A_INIT or
            not np.isfinite(epochs).all() or min(np.diff(epochs)) <= 0):
        raise ValueError("expected nested grids and increasing epochs")
    config = dict(sizes=sizes, length=length, epochs=epochs, gpu=gpu,
                  solver_sha256=sha256(solver), generator=sha256(Path(__file__).with_name("prepare_sim3d.py")))
    manifest = root / "series.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["config"] != config:
            raise ValueError("different experiment or solver, use another directory")
    else:
        manifest.write_text(json.dumps(dict(config=config, revision=git_revision()), indent=2))
    for n in sizes:
        case = root / str(n)
        case.mkdir(exist_ok=True)
        src = case / "initial"
        if not src.exists():
            print(f"{n}: generating input", flush=True)
            staging = case / f"generating-{time.time_ns()}"
            prepare(n, length, staging, base=sizes[0])
            staging.rename(src)
        meta = json.loads((src / "initial.json").read_text())
        if (meta["mode_grid"], meta["size"], meta["length"]) != (sizes[0], n, length):
            raise ValueError("wrong initial conditions")
        for field in FIELDS:
            name = field + ".f32"
            if sha256(src / name) != meta["sha256"][name]:
                raise ValueError(f"corrupt input {src / name}")
        out = case / "result"
        done = case / "done.json"
        if done.exists():
            recorded = json.loads(done.read_text())
            validate(out, n, epochs)
            for name, digest in recorded["sha256"].items():
                if sha256(out / name) != digest:
                    raise ValueError(f"corrupt result {out / name}")
            print(f"{n}: verified", flush=True)
            continue
        if out.exists():
            out.rename(case / f"interrupted-{time.time_ns()}")
        cmd = [str(solver.resolve()), str(src), str(out), str(length), str(meta["cosmology"]["omega_m"]),
               *map(str, epochs)]
        if gpu:
            cmd.extend(["--cuda-gas", "--cufft"])
        print(f"{n}: starting solver", flush=True)
        start = time.monotonic()
        subprocess.run(cmd, check=True)
        seconds = time.monotonic() - start
        steps, drift = validate(out, n, epochs)
        hashes = {p.name: sha256(p) for p in out.iterdir() if p.is_file()}
        tmp = case / "done.tmp"
        tmp.write_text(json.dumps(dict(steps=steps, drift=drift, seconds=seconds, sha256=hashes), indent=2))
        tmp.replace(done)
        print(f"{n}: {steps} steps, {seconds:.1f} s, drift {drift:.3g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 128, 256])
    parser.add_argument("--length", type=float, default=256.)
    parser.add_argument("--epochs", nargs="+", type=float, default=list(A_OUT))
    args = parser.parse_args()
    run(args.solver, args.root, args.sizes, args.length, [A_INIT, *args.epochs], args.gpu)
