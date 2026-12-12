#!/usr/bin/env bash
# Run from the integration checkout. Supply a new directory for the raw runs.
set -euo pipefail
out=${1:?pass new results directory}
mkdir "$out"
export PATH="$PWD/out/ch1/verification/mpi-env/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
solver="$PWD/out/mpi-gas-wave/build/scienceviz_mpi_sim3d"
ref="$PWD/out/handoff-qzz29/out/qzz29-32-repeat"
echo 'repeat,ranks,wall_seconds' > "$out/times.csv"
for repeat in 1 2 3; do
    for offset in 0 1 2; do
        ranks=$((1 + (repeat - 1 + offset) % 3))
        run="$out/r$repeat-n$ranks"
        /usr/bin/time -f %e -o "$run.time" taskset -c 0,2,4 mpiexec -bind-to core -n "$ranks" "$solver" "$ref/initial" "$run" 25 0.3175 0.02 0.1 0.25 0.5 1 > "$run.log"
        for file in "$ref"/cpp/*.f32 "$ref/cpp/mass.csv"; do cmp "$file" "$run/${file##*/}"; done
        echo "$repeat,$ranks,$(cat "$run.time")" >> "$out/times.csv"
    done
done
