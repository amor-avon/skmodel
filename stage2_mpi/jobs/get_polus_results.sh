#!/bin/bash
set -euo pipefail

selection=${2:-mpi_v1}
selection=${selection%/}
selection=${selection##*/}
if [[ $# -lt 1 || $# -gt 2 ]] || [[ ! $1 =~ ^[0-9]+$ || ! $selection =~ ^mpi_v[12](\.[[:alnum:]]+)?$ ]]; then
    printf 'Использование: %s НОМЕР_ЗАДАНИЯ [mpi_v1|mpi_v2|КАТАЛОГ_ЗАПУСКА]\n' "$0" >&2
    exit 2
fi

job_id=$1
version=${selection%%.*}
run_dir=
if [[ "$selection" == *.* ]]; then run_dir=$selection; fi
stage_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
data_dir="$stage_dir/runs"
mkdir -p "$data_dir"
destination="$data_dir/stage2_${version}_job$job_id"
job_log="stage2_$version.$job_id.out"
archive="out_$version.tgz"
if [[ -s "$destination/$archive" && -s "$destination/$job_log" ]]; then
    printf 'Результаты уже скачаны: %s\n' "$destination"
    exit 0
fi
test ! -e "$destination"

download_dir=$(mktemp -d "$data_dir/.stage2_mpi_fetch.XXXXXX")
trap 'rm -rf -- "$download_dir"' EXIT
ssh -T -o ConnectTimeout=25 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=yes -o UpdateHostKeys=no polus \
    "bash -s -- $job_id $version $run_dir" > "$download_dir/download.tar" <<'REMOTE'
set -eu
show_status() {
    local status history result=0
    if status=$(bjobs -a "$1" 2>&1) && [[ "$status" != *'is not found'* ]]; then
        printf '%s\n' "$status" >&2
    else
        printf '%s\n' "$status" >&2
        printf 'История задания %s:\n' "$1" >&2
        history=$(timeout -k 2s 8s bhist -a -l -n 2 "$1" 2>&1) || result=$?
        if [[ -n "$history" ]]; then
            printf '%s\n' "$history" | tail -n 24 >&2
        fi
        if [[ $result == 124 || $result == 137 ]]; then
            printf 'LSF не вернул историю за 8 секунд.\n' >&2
        elif [[ -z "$history" ]]; then
            printf 'В последних журналах LSF запись о задании не найдена.\n' >&2
        fi
    fi
}

version=$2
if [[ -n ${3-} ]]; then
    run_dir="$HOME/stage2/runs/$3"
else
    run_dir=
    for submission in "$HOME"/stage2/runs/"$version".*/submit.log; do
        if [[ -f "$submission" ]] && grep -qF "Job <$1>" "$submission"; then
            run_dir=${submission%/submit.log}
            break
        fi
    done
    if [[ -z "$run_dir" ]]; then
        printf 'Каталог задания %s не найден. Статус LSF:\n' "$1" >&2
        show_status "$1"
        exit 1
    fi
fi
cd -- "$run_dir"
job_log="stage2_$version.$1.out"
archive="out_$version.tgz"
if [[ -s "$archive" && -s "$job_log" ]] && grep -q '^done:' "$job_log"; then
    exec tar -cf - "$archive" "$job_log"
fi
printf 'Каталог запуска: %s\n' "$run_dir" >&2
err_log="stage2_$version.$1.err"
found_file=false
for file in "$archive" "$job_log" "$err_log"; do
    if [[ -f "$file" ]]; then
        ls -lh -- "$file" >&2
        found_file=true
    fi
done
if ! "$found_file"; then
    printf 'В каталоге пока нет архива и файлов .out/.err.\n' >&2
fi
for log in "$job_log" "$err_log"; do
    if [[ -s "$log" ]]; then
        printf '\nПоследние строки %s:\n' "$log" >&2
        tail -n 12 "$log" >&2
    fi
done
printf '\nСтатус задания %s:\n' "$1" >&2
show_status "$1"
REMOTE

if [[ -s "$download_dir/download.tar" ]]; then
    mkdir "$download_dir/results"
    tar -xf "$download_dir/download.tar" -C "$download_dir/results"
    gzip -t "$download_dir/results/$archive"
    test -s "$download_dir/results/$job_log"
    mv "$download_dir/results" "$destination"
    printf 'Результаты скачаны: %s\n' "$destination"
fi
