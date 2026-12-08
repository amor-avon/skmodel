#!/bin/bash
set -euo pipefail

job_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$job_dir/../.." && pwd)
package_dir=$(mktemp -d "${TMPDIR:-/tmp}/stage3_hybrid_v1.XXXXXX")
trap 'rm -rf -- "$package_dir"' EXIT
mkdir -p "$package_dir/v8" "$package_dir/stage2_mpi" "$package_dir/stage3_hybrid"
for file in main.cpp poisson.cpp poisson.h; do
    cp "$repo_dir/stage2_mpi/v8/$file" "$package_dir/v8/"
done
cp "$repo_dir/stage2_mpi/src/Makefile" "$repo_dir/stage2_mpi/src/poisson_mpi.cpp" "$package_dir/stage2_mpi/"
for file in job_stage3_hybrid_v1.lsf make_placement.sh launch_polus.sh bind_rank.sh check_hybrid.sh run_experiments.sh; do
    cp "$job_dir/$file" "$package_dir/stage3_hybrid/"
done
archive="$package_dir/hybrid_inputs.tgz"
COPYFILE_DISABLE=1 tar --format=ustar -czf "$archive" -C "$package_dir" v8 stage2_mpi stage3_hybrid

remote_script=$(cat <<'REMOTE'
set -eo pipefail
command -v bsub >/dev/null
command -v bjobs >/dev/null
if bjobs -J stage3_hybrid_v1 2>/dev/null | awk '$1 ~ /^[0-9]+$/ { print; found=1 } END { exit !found }'; then
    cat >/dev/null
    printf 'Гибридный прогон уже в очереди.\n'
    exit 0
fi
mkdir -p "$HOME/stage3/runs"
run_dir=$(mktemp -d "$HOME/stage3/runs/hybrid_v1.XXXXXX")
cd "$run_dir"
cat > stage3_hybrid_v1_inputs.tgz
tar -xzf stage3_hybrid_v1_inputs.tgz
printf 'Каталог запуска: %s\n' "$run_dir"
bsub < stage3_hybrid/job_stage3_hybrid_v1.lsf | tee submit.log
REMOTE
)

printf 'Отправляю гибрид MPI + OpenMP на «Полюс»…\n'
ssh -T -o ConnectTimeout=25 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=yes -o UpdateHostKeys=no polus "$remote_script" < "$archive"
