#!/bin/bash
set -euo pipefail

build_dir=$1
output_dir=$2
launch=$3
mkdir -p "$output_dir"

seq_result=$(bash "$launch" 1 1 "$build_dir/poisson_seq" 80 80 1e-6 -o "$output_dir/seq_80.csv")
printf '%s\n' "$seq_result" | sed 's/^RESULT /RESULT build=seq ranks=1 delta=1e-6 /'
seq_iters=$(sed -n 's/.* iters=\([0-9]*\) .*/\1/p' <<< "$seq_result")
test -n "$seq_iters"

for ranks in 1 2; do
    file="$output_dir/hybrid_80_r${ranks}_t4.csv"
    result=$(bash "$launch" "$ranks" 4 "$build_dir/poisson_hybrid" 80 80 1e-6 -o "$file")
    printf '%s\n' "$result"
    [[ $result == *' build=hybrid threads=4 '* && $result == *" ranks=$ranks "* &&
       $result == *" iters=$seq_iters "* && $result == *' converged=1 '* ]]
    paste -d, "$output_dir/seq_80.csv" "$file" | awk -F, -v ranks="$ranks" -v steps="$seq_iters" '
        NR > 1 {
            if (NF != 8 || $1 != $5 || $2 != $6 || $4 != $8 ||
                $3 !~ /^[-+0-9.eE]+$/ || $7 !~ /^[-+0-9.eE]+$/) invalid = 1
            diff = $3 - $7
            if (diff < 0) diff = -diff
            if (diff > largest) largest = diff
        }
        END {
            if (invalid || NR != 81 * 81 + 1 || largest > 1e-9) {
                print "Hybrid solution differs from the sequential solution" > "/dev/stderr"
                exit 1
            }
            printf "CHECK M=80 N=80 ranks=%d threads=4 iters=%d max_diff=%.3e\n", ranks, steps, largest
        }'
done
