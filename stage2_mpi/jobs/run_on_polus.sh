#!/bin/bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
version=${1:-mpi_v1}
case "$version" in
    mpi_v1)
        archive="$source_dir/jobs/mpi_v1_inputs.tgz"
        gzip -t "$archive"
        ;;
    mpi_v2)
        bash -n "$source_dir/jobs/job_stage2_mpi_v2.lsf"
        archive=$(mktemp "${TMPDIR:-/tmp}/stage2_mpi_v2.XXXXXX")
        trap 'rm -f -- "$archive"' EXIT
        COPYFILE_DISABLE=1 tar --format=ustar -czf "$archive" -C "$source_dir" \
            v8/main.cpp v8/poisson.cpp v8/poisson.h src/Makefile src/poisson_mpi.cpp \
            jobs/check_mpi.sh jobs/run_diagnostics.sh jobs/job_stage2_mpi_v2.lsf
        ;;
    *)
        printf 'Использование: %s [mpi_v1|mpi_v2]\n' "$0" >&2
        exit 2
        ;;
esac

remote_script=$(
printf 'version=%s\n' "$version"
cat <<'REMOTE'
set -eo pipefail
command -v bsub >/dev/null
command -v bjobs >/dev/null
job_name="stage2_$version"
if bjobs -J "$job_name" 2>/dev/null | awk '$1 ~ /^[0-9]+$/ { print; found=1 } END { exit !found }'; then
    cat >/dev/null
    printf 'Задание %s уже в очереди.\n' "$job_name"
    exit 0
fi
mkdir -p "$HOME/stage2/runs"
run_dir=$(mktemp -d "$HOME/stage2/runs/$version.XXXXXX")
cd "$run_dir"
archive="${job_name}_inputs.tgz"
cat > "$archive"
tar -xzf "$archive"
printf "Каталог запуска: %s\n" "$run_dir"
job_dir=jobs
if [[ "$version" == mpi_v1 ]]; then job_dir=stage2_mpi; fi
bsub < "$job_dir/job_$job_name.lsf" | tee submit.log
REMOTE
)

ssh -T -o ConnectTimeout=25 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=yes -o UpdateHostKeys=no polus "$remote_script" < "$archive"
