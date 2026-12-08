#!/bin/bash
set -euo pipefail

placement=$1
threads=$2
shift 2
rank=${OMPI_COMM_WORLD_RANK:?}
read -r expected cpus < <(sed -n "$((rank + 1))p" "$placement")
host=$(hostname)
if [[ ${host%%.*} != "${expected%%.*}" || ! $threads =~ ^[1248]$ ]]; then
    printf 'Неверное размещение ранга %s: %s, ожидался %s.\n' "$rank" "$host" "$expected" >&2
    exit 1
fi

selected=$(cut -d, -f"1-$threads" <<< "$cpus")
# Сверяем фактическую маску после taskset: ядра должны быть доступны внутри выделения LSF.
actual=$(taskset -c "$selected" awk '/^Cpus_allowed_list:/ { print $2 }' /proc/self/status)
if [[ $(printf '%s\n' "$selected" "$actual" | awk -F, '
    {
        for (i = 1; i <= NF; ++i) {
            n = split($i, range, "-"); end = (n == 2 ? range[2] : range[1]);
            for (cpu = range[1]; cpu <= end; ++cpu) counts[NR,cpu] = 1;
        }
    }
    END {
        for (key in counts) { split(key, item, SUBSEP); if (!counts[3-item[1],item[2]]) exit 1; }
        print "ok";
    }') != ok ]]; then
    printf 'Ранг %s: разрешённые CPU %s, ожидались %s.\n' "$rank" "$actual" "$selected" >&2
    exit 1
fi

export OMP_NUM_THREADS=$threads OMP_DYNAMIC=FALSE OMP_PROC_BIND=TRUE
export GOMP_CPU_AFFINITY=${selected//,/ }
unset OMP_PLACES
if [[ $1 == --probe ]]; then
    printf 'PLACEMENT rank=%s host=%s threads=%s cpus=%s\n' "$rank" "$host" "$threads" "$selected"
    exit 0
fi
exec taskset -c "$selected" "$@"
