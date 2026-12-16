"""Time the same 256³ Hydro3D step before and after two extra OpenMP loops."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
FIELDS = ["rho", "mom_x", "mom_y", "mom_z", "energy", "entropy"]
FLAGS = ["-std=c++17", "-O3", "-DNDEBUG", "-fopenmp", "-march=native", "-ffp-contract=off", "-I."]


def checksum(stream, count):
    h = hashlib.sha256()
    while count:
        block = stream.read(min(count, 2**20))
        if not block:
            raise RuntimeError("Incomplete field")
        h.update(block)
        count -= len(block)
    return h.hexdigest()


def verify(directory):
    expected = json.loads((ROOT / "initial.json").read_text())["sha256"]
    for field in FIELDS:
        path = directory / (field + ".f32")
        with path.open("rb") as src:
            if checksum(src, 12 + 4*256**3) != expected[path.name] or src.read(1):
                raise ValueError(f"Incorrect input {path.name}")
    return expected


def run(exe, args, env):
    command = [str(exe), str(args.threads), str(args.steps)]
    with subprocess.Popen(command, cwd=args.initial, env=env, stdout=subprocess.PIPE) as p:
        steps = []
        for i in range(args.steps + 1):
            total, pressure, thermal = map(float, p.stdout.readline().split())
            print(f"{exe.stem} {i}/{args.steps}  {total:.3f} s  primitives {pressure:.3f} s  thermal {thermal:.3f} s", flush=True)
            if i:
                steps.append(dict(seconds=total, primitive_s=pressure, thermal_s=thermal))
        drift = float(p.stdout.readline())
        hashes = {field: checksum(p.stdout, 260**3 * 4) for field in FIELDS}
        if p.stdout.read(1) or p.wait() != 0:
            raise RuntimeError("Unexpected output or exit code")
    return dict(variant=exe.stem, steps=steps, drift=drift, field_and_halo_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=ROOT / "fields")
    parser.add_argument("--out", type=Path, default=ROOT / "ab-result.json")
    parser.add_argument("--threads", type=int, default=11 if os.name == "nt" else 10)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    compiler = shutil.which(args.cxx)
    if compiler is None:
        parser.error("Provide --cxx with the path to g++")
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("Select an unused output file in an existing directory")
    if not 1 <= args.steps <= 7 or args.threads < 1:
        parser.error("Use 1 to 7 steps and positive thread count")
    compiler = str(Path(compiler).resolve())
    env = os.environ.copy()
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env["PATH"]
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OMP_DYNAMIC"] = "FALSE"
    version = subprocess.check_output([compiler, "-dumpfullversion"], env=env, text=True).strip()
    inputs = verify(args.initial)
    print("Six initial fields verified, GCC", version, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        binaries = {}
        for variant in ["original","parallel"]:
            exe = Path(folder)/(variant + (".exe" if os.name == "nt" else ""))
            flags = FLAGS + (["-DPARALLEL_THERMODYNAMICS"] if variant=="parallel" else [])
            subprocess.run([compiler, *flags, "measure.cpp", "core/hydro3d.cpp", "core/grid.cpp",
                            "-o", str(exe)], cwd=ROOT, env=env, check=True)
            binaries[variant]=exe
        data = [run(binaries[name],args,env) for name in ("original","parallel","parallel","original")]
    equal = all(x["field_and_halo_sha256"]==data[0]["field_and_halo_sha256"] for x in data)
    summary = {}
    for name in binaries:
        rows = [s for x in data if x["variant"]==name for s in x["steps"]]
        summary[name] = {k:median(r[k] for r in rows) for k in rows[0]}
        summary[name]["two_loops_s"] = median(r["primitive_s"]+r["thermal_s"] for r in rows)
    if equal:
        summary["speedup"] = summary["original"]["seconds"]/summary["parallel"]["seconds"]
    report = dict(gcc=version, flags=FLAGS, threads=args.threads, steps=args.steps,
                  grid=256, a=0.02, dt=5e-5, warmup=1, initial_sha256=inputs,
                  summary=summary, runs=data, identical_fields_and_halos=equal)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(json.dumps(summary,indent=2))
    if not equal:
        raise SystemExit("Field or halo mismatch")
    print("PASS: six fields and halos are byte-identical across four runs")


if __name__=="__main__":
    main()
