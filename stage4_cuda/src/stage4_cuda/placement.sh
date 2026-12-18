#!/bin/bash
set -euo pipefail

# Каждая строка LSF — физическое ядро. Разворачиваем маски Linux в явный список.
awk '
    NF != 2 || $2 !~ /^[0-9]+([,-][0-9]+)*$/ { bad=1; exit }
    {
        if (NR == 1) host = $1
        if ($1 != host) { bad=1; exit }
        count=split($2, parts, ",")
        mask=""
        lanes=0
        for (i=1; i<=count; ++i) {
            n=split(parts[i], cpu_range, "-")
            start=cpu_range[1]+0
            stop=(n == 2 ? cpu_range[2]+0 : start)
            for (cpu=start; cpu<=stop; ++cpu) {
                if (used[cpu]++) { bad=1; exit }
                mask=mask (lanes++ ? "," : "") cpu
            }
        }
        if (lanes != 8) { bad=1; exit }
        print host, mask
    }
    END { if (bad || NR != 20) exit 1 }
' "$1" > "$2/ranks.txt" || {
    echo 'Ожидалось выделение одного узла с 20 физическими ядрами и SMT8.' >&2
    exit 1
}
for ranks in 1 2 20; do
    awk -v ranks="$ranks" 'NR <= ranks { print $1 }' "$2/ranks.txt" > "$2/hosts_$ranks"
done
