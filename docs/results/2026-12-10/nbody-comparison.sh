#!/usr/bin/env bash
# Запуск из корня scienceviz: bash docs/results/2026-12-10/nbody-comparison.sh OLD_REPO OLD_EXE
set -euo pipefail
repo=$(realpath "${1:?укажите каталог старого N-body}")
exe=$(realpath "${2:?укажите собранный nBodySim}")
export PYTHONPATH="$PWD/prototype"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p out/ch1
work=$(mktemp -d "$PWD/out/ch1/nbody-XXXXXX")
cd "$work"
mkdir data
python3 "$repo/verifications_tools/generators.py" m13 --count 32768 --seed 42 --out m13.txt

/usr/bin/time -f 'Barnes-Hut wall_s=%e peak_KiB=%M' "$exe" --realtime 0 --source 1 \
    --txt m13.txt --algo 2 --dt 0.125 --target 1 --save_every 8 --output m13

python3 - <<'PY'
import numpy as np
x = np.loadtxt("data/m13_final.txt", usecols=range(1, 9))
assert x.shape == (32768, 8) and np.isfinite(x).all()
PY

/usr/bin/time -f 'PM wall_s=%e peak_KiB=%M' python3 - <<'PY'
from time import perf_counter
import numpy as np
from cosmology import Cosmology
from pm3d import ParticleMesh, zeldovich_particles
from web3d import A_INIT, initial_fields

c = Cosmology()
n, length = 32, 64.0
delta_k, _, _ = initial_fields(16, length, c)
pos, u = zeldovich_particles(delta_k, 16, length, c, A_INIT, n_part=n)
pm = ParticleMesh(n, length, c)
# Шаг по ln(a) = 0,01, восьмой шаг укорочен до 0,005.
a_end = np.exp(np.log(A_INIT) + 0.075)
start = perf_counter()
pos, u = pm.run(pos, u, A_INIT, (a_end,))
print(f"PM интегрирование, с: {perf_counter() - start:.4f}")
rho = pm.density(pos)
assert np.isfinite(pos).all() and np.isfinite(u).all() and abs(rho.mean() - 1) < 1e-12
np.save("pm-final.npy", rho)
PY
echo "Снимки: $work"
