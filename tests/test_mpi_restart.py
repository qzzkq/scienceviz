"""Reopen a three-rank checkpoint in a fresh MPI job and compare its trajectory."""
import csv
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def write_input(directory):
    directory.mkdir()
    n = 16
    for name in ("rho", "mom_x", "mom_y", "mom_z", "energy", "entropy"):
        values = []
        for i in range(n**3):
            wave = math.sin(2 * math.pi * (i // (n*n)) / n)
            rho = 1 + 0.05 * wave
            values.append({"rho": rho, "energy": 1.5, "entropy": rho ** (-2/3),
                           "mom_x": 0, "mom_y": 0, "mom_z": 0}[name])
        (directory / (name + ".f32")).write_bytes(
            b"SVZCUBE1" + struct.pack(f"<I{len(values)}f", n, *values))


def rows(directory, name):
    with (directory / name).open() as stream:
        return list(csv.DictReader(stream))


def compare(root, flags):
    def run(source, dest, epochs, *extra, check=True):
        return subprocess.run([*sys.argv[1:], source, root / dest, "25", "0.3175",
                               *epochs, "--checkpoint", *flags, *extra], check=check)

    run(root.parent / "input", "full", ["0.02", "0.025", "0.03"])
    run(root.parent / "input", "stop", ["0.02", "0.025"])
    saved, = (root / "stop").glob("checkpoint-*")
    run(saved, "resume", ["0.025", "0.03"], "--restart")
    final, = (root / "resume").glob("checkpoint-*")
    reference = root / "full" / final.name
    suffix = ".f64" if (final / "phi.f64").exists() else ".f32"
    assert len(list(final.glob("*" + suffix))) == 7
    for field in [*reference.glob("*" + suffix), reference / "state"]:
        assert (final / field.name).read_bytes() == field.read_bytes(), field.name

    for log in ["mass.csv"] + (["poisson.csv"] if flags else []):
        resumed = rows(root / "resume", log)
        expected = rows(root / "full", log)[-len(resumed):]
        for row in expected + resumed:
            row.pop("snapshot", None)
        assert resumed == expected, log
    assert run(saved, "wrong", ["0.024", "0.03"], "--restart", check=False).returncode
    (saved / ("phi" + suffix)).unlink()
    assert run(saved, "broken", ["0.025", "0.03"], "--restart", check=False).returncode


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        write_input(base / "input")
        compare(base / "fft", [])
        compare(base / "cg", ["--cg"])
        compare(base / "multigrid", ["--multigrid"])
