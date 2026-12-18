#!/bin/bash
set -euo pipefail
export LC_ALL=C
bin=$1
out=$2
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
placement=${CUDA_PLACEMENT:?}
checks="$out/checks"
mkdir -p "$checks"

seq_run() {
    local host cpus
    read -r host cpus < "$placement/ranks.txt"
    taskset -c "${cpus%%,*}" "$bin/poisson_seq" "$@"
}

launch() {
    local ranks=$1 threads=$2
    shift 2
    mpirun --map-by seq --bind-to none --hostfile "$placement/hosts_$ranks" -np "$ranks" \
        bash "$scripts/../stage3_hybrid/bind_rank.sh" "$placement/ranks.txt" "$threads" "$@"
}

launch 20 8 --probe | tee "$placement/probe.txt"
test "$(awk '/^PLACEMENT / {n++} END {print n+0}' "$placement/probe.txt")" -eq 20

compare_fields() {
    paste "$1" "$2" | awk -F '[,\t]' -v label="$3" '
        NR == 1 {
            if ($0 != "x,y,u,inD\tx,y,u,inD") exit 1
            next
        }
        NF != 8 || $1 != $5 || $2 != $6 || $4 != $8 ||
            $3 !~ /^-?[0-9.]+e[-+][0-9]+$/ || $7 !~ /^-?[0-9.]+e[-+][0-9]+$/ { bad=1; exit }
        {
            e=$3-$7
            if (e<0) e=-e
            if (e>max) max=e
        }
        END {
            if (bad || NR <= 1) exit 1
            printf "CHECK case=%s points=%d max_abs=%.12e tolerance=1e-8\n", label, NR-1, max
            if (max>1e-8) exit 1
        }'
}

for case in 40:40:test 80:80:test 160:160:test 81:103:main 103:81:main; do
    IFS=: read -r m n problem <<< "$case"
    stem="$checks/${m}x${n}_$problem"
    args=("$m" "$n" 1e-8)
    if [[ $problem == test ]]; then args+=(-test); fi
    printf 'VALIDATION M=%s N=%s problem=%s\n' "$m" "$n" "$problem"
    seq_run "${args[@]}" -o "${stem}_seq.csv"
    for gpus in 1 2; do
        launch "$gpus" 1 "$bin/poisson_cuda" "${args[@]}" -o "${stem}_cuda$gpus.csv"
        compare_fields "${stem}_seq.csv" "${stem}_cuda$gpus.csv" "${m}x${n}_${problem}_cuda$gpus"
    done
    if [[ $m == 80 ]]; then
        launch 20 1 "$bin/poisson_mpi" "${args[@]}" -o "${stem}_mpi.csv"
        launch 20 8 "$bin/poisson_hybrid" "${args[@]}" -o "${stem}_hybrid.csv"
        compare_fields "${stem}_seq.csv" "${stem}_mpi.csv" "${m}x${n}_${problem}_mpi20"
        compare_fields "${stem}_seq.csv" "${stem}_hybrid.csv" "${m}x${n}_${problem}_hybrid20x8"
    fi
done
printf 'DIAGNOSTIC M=240 N=360 gpus=2 dump_every=300\n'
launch 2 1 "$bin/poisson_cuda" 240 360 1e-8 -test \
    -log "$checks/iterations.csv" -dump 300 "$checks/field"
# Пространственные поля уже есть. Для сравнения быстрым скачиванием достаточно лога.
for file in "$checks"/field_*.csv; do gzip -- "$file"; done

benchmark() {
    local m=$1 n=$2 steps=$3 rep=$4 kind=$5
    shift 5
    printf 'BENCHMARK M=%s N=%s steps=%s repeat=%s kind=%s\n' "$m" "$n" "$steps" "$rep" "$kind"
    "$@" "$m" "$n" -steps "$steps" -profile
}
steps=2
for size in 15360 21720; do
    for rep in 1 2 3; do
        benchmark "$size" "$size" "$steps" "$rep" seq seq_run
        benchmark "$size" "$size" "$steps" "$rep" mpi20 launch 20 1 "$bin/poisson_mpi"
        benchmark "$size" "$size" "$steps" "$rep" hybrid20x8 launch 20 8 "$bin/poisson_hybrid"
        if [[ $size == 15360 ]]; then
            benchmark "$size" "$size" "$steps" "$rep" cuda1 launch 1 1 "$bin/poisson_cuda"
        fi
        benchmark "$size" "$size" "$steps" "$rep" cuda2 launch 2 1 "$bin/poisson_cuda"
    done
done
