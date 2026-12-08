#!/bin/bash
set -euo pipefail
ranks=$1
threads=$2
shift 2
unset GOMP_CPU_AFFINITY OMP_PLACES OMP_THREAD_LIMIT
export OMP_NUM_THREADS=$threads OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE
exec mpirun --bind-to none --oversubscribe -np "$ranks" "$@"
