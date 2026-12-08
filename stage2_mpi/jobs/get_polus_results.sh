#!/bin/bash
set -euo pipefail

selection=${2:-mpi_v1}
selection=${selection%/}
selection=${selection##*/}
if [[ $# -lt 1 || $# -gt 3 ]] || [[ ! $1 =~ ^[0-9]+$ || ! $selection =~ ^(mpi_v[12]|hybrid_v1)(\.[[:alnum:]]+)?$ ]] ||
   [[ $# == 3 && $3 != --log-only ]]; then
    printf 'Использование: %s НОМЕР_ЗАДАНИЯ [mpi_v1|mpi_v2|hybrid_v1|КАТАЛОГ_ЗАПУСКА] [--log-only]\n' "$0" >&2
    exit 2
fi

job_id=$1
version=${selection%%.*}
mode=full
if [[ ${3-} == --log-only ]]; then mode=log; fi
stage=stage2
if [[ $version == hybrid_v1 ]]; then stage=stage3; fi
run_dir=
if [[ "$selection" == *.* ]]; then run_dir=$selection; fi
stage_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $stage == stage3 ]]; then stage_dir="$stage_dir/../stage3_hybrid"; fi
data_dir="$stage_dir/runs"
mkdir -p -- "$data_dir"
data_dir=$(cd -- "$data_dir" && pwd)
destination="$data_dir/${stage}_${version}_job$job_id"
job_log="${stage}_$version.$job_id.out"
archive="out_$version.tgz"
if [[ -s "$destination/$job_log" ]]; then
    if [[ $mode == log ]]; then
        printf 'Лог уже скачан: %s\n' "$destination/$job_log"
        exit 0
    fi
    if [[ -s "$destination/$archive" ]]; then
        printf 'Результаты уже скачаны: %s\n' "$destination"
        exit 0
    fi
fi

download_dir=$(mktemp -d "$data_dir/.stage2_mpi_fetch.XXXXXX")
lock_dir=
cleanup() {
    rm -rf -- "$download_dir"
    if [[ -n "$lock_dir" ]]; then rmdir -- "$lock_dir"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
offset=0
response="$download_dir/$job_log"
if [[ $mode == full ]]; then
    transfer_dir="$data_dir/.${stage}_${version}_job$job_id.resume"
    mkdir -p -- "$transfer_dir"
    if ! mkdir -- "$transfer_dir/lock" 2>/dev/null; then
        printf 'Скачивание задания %s уже идёт.\n' "$job_id" >&2
        exit 1
    fi
    lock_dir="$transfer_dir/lock"
    response="$transfer_dir/download.tar.part"
    if [[ -f "$response" ]]; then offset=$(wc -c < "$response"); fi
    offset=$((offset + 0))
fi

ssh_status=0
ssh -T -o ConnectTimeout=25 -o ServerAliveInterval=15 -o ServerAliveCountMax=8 \
    -o StrictHostKeyChecking=yes -o UpdateHostKeys=no polus \
    "bash -s -- $job_id $version $stage $mode $offset $run_dir" >> "$response" <<'REMOTE' || ssh_status=$?
set -euo pipefail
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
stage=$3
mode=$4
offset=$5
if [[ -n ${6-} ]]; then
    run_dir="$HOME/$stage/runs/$6"
else
    run_dir=
    for submission in "$HOME/$stage/runs/$version".*/submit.log; do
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
job_log="${stage}_$version.$1.out"
archive="out_$version.tgz"
if [[ $mode == log && -s "$job_log" ]] && grep -q '^done:' "$job_log"; then
    exec cat -- "$job_log"
fi
if [[ -s "$archive" && -s "$job_log" ]] && grep -q '^done:' "$job_log"; then
    if (( offset > 0 )); then
        printf 'Продолжаю скачивание задания %s с байта %s…\n' "$1" "$offset" >&2
        tar -cf - "$archive" "$job_log" | tail -c "+$((offset + 1))"
        exit 0
    fi
    printf 'Скачиваю готовые результаты задания %s…\n' "$1" >&2
    exec tar -cf - "$archive" "$job_log"
fi
printf 'Каталог запуска: %s\n' "$run_dir" >&2
err_log="${stage}_$version.$1.err"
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
if (( ssh_status != 0 )); then
    if [[ $ssh_status == 255 ]]; then
        printf '\nSSH не завершил проверку задания %s. Повтори эту же команду после восстановления связи.\n' "$job_id" >&2
        if [[ $mode == full && -s "$response" ]]; then
            printf 'Скачанная часть сохранена.\n' >&2
        fi
    fi
    exit "$ssh_status"
fi

if [[ -s "$response" && $mode == log ]]; then
    grep -q '^done:' "$response"
    mkdir -p -- "$destination"
    mv -- "$response" "$destination/$job_log"
    printf 'Лог скачан: %s\n' "$destination/$job_log"
elif [[ -s "$response" ]]; then
    mkdir "$download_dir/results"
    tar -xf "$response" -C "$download_dir/results" "$archive" "$job_log"
    gzip -t "$download_dir/results/$archive"
    test -s "$download_dir/results/$job_log"
    grep -q '^done:' "$download_dir/results/$job_log"
    mkdir -p -- "$destination"
    mv -- "$download_dir/results/$job_log" "$destination/$job_log"
    mv -- "$download_dir/results/$archive" "$destination/$archive"
    rm -- "$response"
    printf 'Результаты скачаны: %s\n' "$destination"
fi
