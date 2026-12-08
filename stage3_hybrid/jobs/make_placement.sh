#!/bin/bash
set -euo pipefail

affinity_file=$1
output_dir=$2
mkdir -p "$output_dir"

# LSF выдаёт одну строку на физическое ядро и перечисляет его аппаратные потоки.
# Берём один такой поток с каждого ядра и восемь ядер на каждый MPI-процесс.
awk '
    NF != 2 || $1 !~ /^[[:alnum:]._-]+$/ || $2 !~ /^[0-9]+([,-][0-9]+)*$/ { exit 1 }
    {
        host = $1
        if (!(host in count)) hosts[++nodes] = host
        split($2, cpus, /[,-]/)
        if (seen[host, cpus[1]]++) exit 1
        cores[host, ++count[host]] = cpus[1]
    }
    END {
        if (nodes != 2) exit 1
        for (i = 1; i <= nodes; ++i)
            if (count[hosts[i]] != 16) exit 1
        for (i = 1; i <= nodes; ++i) {
            host = hosts[i]
            for (rank = 0; rank < 2; ++rank) {
                printf "%s ", host
                for (j = 1; j <= 8; ++j)
                    printf "%s%s", cores[host, rank * 8 + j], (j < 8 ? "," : "\n")
            }
        }
    }' "$affinity_file" > "$output_dir/ranks.txt" || {
    echo 'Ожидалось по 16 физических ядер LSF на каждом из двух узлов.' >&2
    exit 1
}

# Последовательное размещение Open MPI требует строку на процесс, включая повторы узлов.
for ranks in 1 2 4; do
    awk -v ranks="$ranks" 'NR <= ranks { print $1 }' "$output_dir/ranks.txt" \
        > "$output_dir/hosts_$ranks"
done
