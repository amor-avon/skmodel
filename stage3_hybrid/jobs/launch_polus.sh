#!/bin/bash
set -euo pipefail

ranks=$1
threads=$2
shift 2
placement=${HYBRID_PLACEMENT:?}
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

mpirun --map-by seq --bind-to none --hostfile "$placement/hosts_$ranks" -np "$ranks" \
    bash "$scripts/bind_rank.sh" "$placement/ranks.txt" "$threads" "$@"
