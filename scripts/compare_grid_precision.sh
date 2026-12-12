#!/usr/bin/env bash
# Compare two storage types on identical float32 input and output.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
solver=${1:?pass the PR6 checkout path}
fixture=${2:?pass the reference.npz path}
result=${3:?pass a new output directory}
mkdir "$result"
result=$(realpath "$result")
sources=(grid hydro3d cosmology poisson3d sim3d)
for precision in float double; do
    work="$result/$precision"
    mkdir "$work"
    cp -R "$solver/src/core" "$work/core"
    if [[ $precision == double ]]; then
        patch --batch --fuzz=0 -s -d "$work" -p1 < "$root/docs/results/2026-12-11/double-grid-control.patch"
    fi
    files=()
    for source in "${sources[@]}"; do files+=("$work/core/$source.cpp"); done
    c++ -std=c++17 -O3 -DNDEBUG -I"$work" "$root/tests/ch1_dust_growth.cpp" "${files[@]}" -lfftw3 -o "$work/probe"
    # Exit 1 from the scientific criterion is a recorded observation.
    if /usr/bin/python3 "$root/prototype/check_cpp_growth.py" "$fixture" "$work/probe" > "$work/growth.csv"; then
        echo PASS > "$work/criterion"
    else
        status=$?
        if [[ $status != 1 ]] || [[ $(wc -l < "$work/growth.csv") != 2 ]]; then exit "$status"; fi
        echo FAIL > "$work/criterion"
    fi
done
