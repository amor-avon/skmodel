#!/bin/bash
set -euo pipefail

build_dir=$1
output_dir=$2
launch=$3
repeats=${4:-3}
mkdir -p "$output_dir"

echo '=== таблица 3 ==='
for ((rep=1; rep<=repeats; ++rep)); do
    for m in 400 800; do
        if [[ $m == 400 ]]; then n=600; ranks=2; else n=1200; ranks=4; fi
        bash "$launch" 1 1 "$build_dir/poisson_seq" "$m" "$n" 1e-6 \
            | sed "s/^RESULT /RESULT build=seq ranks=1 delta=1e-6 rep=$rep /"
        for threads in 1 2 4 8; do
            bash "$launch" "$ranks" "$threads" "$build_dir/poisson_hybrid" "$m" "$n" 1e-6 \
                | sed "s/^RESULT /RESULT rep=$rep /"
        done
    done
done

echo '=== основная задача: сходимость и карты поправок ==='
bash "$launch" 4 4 "$build_dir/poisson_hybrid" 800 1200 1e-6 \
    -log "$output_dir/main_history_800x1200.csv" -dump 300 "$output_dir/correction_800x1200"

echo '=== тестовая задача: сходимость и карты ошибки ==='
bash "$launch" 4 4 "$build_dir/poisson_hybrid" 400 600 1e-10 -test \
    -log "$output_dir/test_history_400x600.csv" -dump 300 "$output_dir/error_400x600"

echo '=== решение основной задачи на самой мелкой сетке ==='
bash "$launch" 4 4 "$build_dir/poisson_hybrid" 1280 1280 1e-6 -o "$output_dir/solution_1280x1280.csv"

echo '=== ошибки на сгущающихся сетках ==='
for delta in 1e-6 1e-10; do
    for size in 20 40 80 160 320 640 1280; do
        bash "$launch" 4 4 "$build_dir/poisson_hybrid" "$size" "$size" "$delta" -test
    done
done
