#!/bin/bash
set -eo pipefail

build_dir=$1
output_dir=$2
shift 2
mkdir -p "$output_dir"

seq_result=$("$build_dir/poisson_seq" 80 80 1e-6 -o "$output_dir/seq_80.csv")
printf '%s\n' "$seq_result" | sed 's/^RESULT /RESULT build=seq ranks=1 delta=1e-6 /'
seq_iters=$(printf '%s\n' "$seq_result" | sed -n 's/.* iters=\([0-9]*\) .*/\1/p')
test -n "$seq_iters"

for ranks in 1 2 4; do
    file="$output_dir/mpi_80_r$ranks.csv"
    mpi_result=$(mpirun "$@" -np "$ranks" "$build_dir/poisson_mpi" 80 80 1e-6 -o "$file")
    printf '%s\n' "$mpi_result"
    mpi_iters=$(printf '%s\n' "$mpi_result" | sed -n 's/.* iters=\([0-9]*\) .*/\1/p')
    test "$seq_iters" = "$mpi_iters"

    paste -d, "$output_dir/seq_80.csv" "$file" | awk -F, -v ranks="$ranks" '
        NR > 1 {
            if (NF != 8 || $1 != $5 || $2 != $6 || $4 != $8) invalid = 1
            d = $3 - $7
            if (d < 0) d = -d
            if (d > largest) largest = d
        }
        END {
            if (invalid || NR != 81 * 81 + 1) {
                print "CSV field layout differs from the sequential solution" > "/dev/stderr"
                exit 1
            }
            printf "CHECK M=80 N=80 delta=1e-6 ranks=%d max_diff=%.3e\n", ranks, largest
            if (largest > 1e-9) exit 1
        }'
done
