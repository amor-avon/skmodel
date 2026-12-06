#!/bin/bash
set -euo pipefail

build_dir=$1
output_dir=$2
shift 2
mkdir -p "$output_dir"
export LC_ALL=C
export OMP_NUM_THREADS=1
ranks=4

printf 'stage=2 version=mpi_v2 host=%s job=%s ranks=%d flags=-O1 dump_every=300\n' \
    "$(hostname)" "${LSB_JOBID:-local}" "$ranks"
mpirun --version

echo '=== основная задача: сходимость и карты поправок ==='
mpirun "$@" -np "$ranks" "$build_dir/poisson_mpi" 800 1200 1e-6 \
    -log "$output_dir/main_history_800x1200.csv" -dump 300 "$output_dir/correction_800x1200"

echo '=== тестовая задача: сходимость и карты ошибки ==='
mpirun "$@" -np "$ranks" "$build_dir/poisson_mpi" 400 600 1e-10 -test \
    -log "$output_dir/test_history_400x600.csv" -dump 300 "$output_dir/error_400x600"

echo '=== решение основной задачи на самой мелкой сетке ==='
mpirun "$@" -np "$ranks" "$build_dir/poisson_mpi" 1280 1280 1e-6 \
    -o "$output_dir/solution_1280x1280.csv"

echo '=== ошибки на сгущающихся сетках ==='
for delta in 1e-6 1e-10; do
    for size in 20 40 80 160 320 640 1280; do
        mpirun "$@" -np "$ranks" "$build_dir/poisson_mpi" "$size" "$size" "$delta" -test
    done
done

printf 'done: %s\n' "$(date)"
