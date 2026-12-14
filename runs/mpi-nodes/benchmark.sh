#!/usr/bin/env bash
# MPICH/Hydra. Run from repo root. Hostfile: one host:1 per line, shared paths.
set -euo pipefail
build=$(realpath "${1:?build directory}")
output=${2:?new output directory}
placement=${3:?three-node hostfile or --local}
launcher=${MPIEXEC:-mpiexec}
initial=$(realpath "${4:-runs/qzz29-32/initial}")
target_a=${5:-0.03}
parameters=$(python3 runs/mpi-nodes/initial_parameters.py "$initial" "$target_a")
read -r -a simulation <<< "$parameters"
declare -a launch=("$launcher")
required=3
if [[ $placement == --local ]]; then
    required=1
else
    launch+=(-f "$(realpath "$placement")")
fi
mkdir "$output"
output=$(realpath "$output")
printf '%s\n' "$parameters" > "$output/solver-args.txt"
export OMP_NUM_THREADS=1
"${launch[@]}" -n 3 "$build/mpi_hello" --min-hosts "$required" > "$output/placement.log"
"${launch[@]}" -n 2 "$build/mpi_hello" --min-hosts "$((required < 2 ? 1 : 2))" > "$output/pair.log"
for first in 0 1; do
    for ((second=first+1; second<3; ++second)); do
        "${launch[@]}" -n 3 "$build/mpi_pingpong" --pair "$first" "$second" \
            > "$output/network-$first-$second.csv"
    done
done
# Preserve the original first-pair report for existing consumers.
cp "$output/network-0-1.csv" "$output/network.csv"
git rev-parse HEAD > "$output/revision"
"$launcher" --version > "$output/mpi-version"
modes=(fftw cg multigrid)
run_solver() {
    local mode=$1 run=$2
    shift 2
    local -a flags=()
    case $mode in cg) flags+=(--cg);; multigrid) flags+=(--multigrid);; esac
    "$@" "${launch[@]}" -n 3 "$build/scienceviz_mpi_sim3d" "$initial" "$run" \
        "${simulation[@]}" "${flags[@]}" "${solver_output_flag}"
}
solver_output_flag=--timings
for rep in 0 1 2; do
    for offset in 0 1 2; do
        mode=${modes[(rep+offset)%3]}
        run="$output/$mode-$rep"
        run_solver "$mode" "$run" /usr/bin/time -f %e -o "$run.seconds" > "$run.log"
    done
done
python3 - "$output" "$target_a" <<'PY'
import csv
import math
from pathlib import Path
from statistics import median
import sys
root = Path(sys.argv[1])
with (root/'summary.csv').open('w') as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(['solver','median_wall_s','max_relative_mass_drift','steps'])
    for solver in ('fftw','cg','multigrid'):
        times, drift = [], 0.0
        steps = None
        for rep in range(3):
            run = root / f'{solver}-{rep}'
            times.append(float(run.with_suffix('.seconds').read_text()))
            with (run/'mass.csv').open() as log:
                rows = list(csv.DictReader(log))
            last_step = int(rows[-1]['step'])
            if last_step <= 0 or not math.isclose(float(rows[-1]['a']), float(sys.argv[2]), rel_tol=1e-13):
                raise RuntimeError(f'Incomplete trajectory in {run}')
            if steps is not None and steps != last_step:
                raise RuntimeError(f'Inconsistent repeat in {run}')
            steps = last_step
            drift = max(drift, *(abs(float(r['relative_mass_drift'])) for r in rows))
        writer.writerow([solver,median(times),drift,steps])
PY
# Checkpoint I/O is outside the wall-time measurements.
mkdir "$output/accuracy"
solver_output_flag=--checkpoint
for mode in "${modes[@]}"; do
    run_solver "$mode" "$output/accuracy/$mode" > "$output/accuracy/$mode.log"
done
python3 runs/mpi-nodes/compare_fields.py "$output/accuracy" "$target_a" > "$output/field-errors.csv"
