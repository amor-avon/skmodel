"""Проверяет лог hybrid_v1 и собирает таблицу 3 из замеров на Polus."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


CONFIGURATIONS = ((400, 600, 2), (800, 1200, 4))
THREAD_COUNTS = (1, 2, 4, 8)


def fields(line):
    return dict(token.split('=', 1) for token in line.split()[1:])


def read_log(path, allow_local):
    log = path.read_text(encoding='utf-8')
    header = re.search(
        r'^stage=3 version=hybrid_v1 job=(\d+|local) host=\S+ flags=-O1 repeats=(\d+)(?: .*)?$',
        log, re.M)
    if header is None or not re.search(r'^done: ', log[header.start():], re.M):
        raise ValueError('Нужен полный лог hybrid_v1 с отметкой завершения')
    job, repeats = header.group(1), int(header.group(2))
    if job == 'local' and not allow_local:
        raise ValueError('Таблица 3 заполняется по результатам с Polus')
    if repeats != (1 if job == 'local' else 3):
        raise ValueError('Неверное число повторов для этого прогона')
    log = log[header.start():]

    checks = [fields(line) for line in log.splitlines() if line.startswith('CHECK M=80 N=80 ')]
    if (len(checks) != 2 or {int(row['ranks']) for row in checks} != {1, 2} or
        any(int(row['threads']) != 4 or not 0 <= float(row['max_diff']) <= 1e-9 for row in checks)):
        raise ValueError('Отсутствуют успешные проверки на 1×4 и 2×4')

    if job != 'local':
        placements = [fields(line) for line in log.splitlines() if line.startswith('PLACEMENT ')]
        hosts = defaultdict(set)
        for row in placements:
            cpus = {int(cpu) for cpu in row['cpus'].split(',')}
            if row['threads'] != '8' or len(cpus) != 8 or hosts[row['host']] & cpus:
                raise ValueError('Неверная привязка MPI-процессов к ядрам')
            hosts[row['host']].update(cpus)
        if (len(placements) != 4 or {int(row['rank']) for row in placements} != set(range(4)) or
            sorted(map(len, hosts.values())) != [16, 16]):
            raise ValueError('Ожидается по два MPI-процесса на каждом из двух узлов')

    table = log.split('\n=== таблица 3 ===\n', 1)[1].split('\n===', 1)[0]
    expected = {(m, n, 1, 1) for m, n, _ in CONFIGURATIONS}
    expected.update((m, n, ranks, threads) for m, n, ranks in CONFIGURATIONS for threads in THREAD_COUNTS)
    samples = defaultdict(dict)
    for line in table.splitlines():
        if not line.startswith('RESULT '):
            continue
        row = fields(line)
        m, n, ranks, threads = key = tuple(int(row[name]) for name in ('M', 'N', 'ranks', 'threads'))
        build, repeat, steps, time = row['build'], int(row['rep']), int(row['iters']), float(row['time'])
        if (key not in expected or not 0 < time < math.inf or not 0 < steps <= (m - 1) * (n - 1) or
            float(row['delta']) != 1e-6 or repeat in samples[key]):
            raise ValueError(f'Некорректная строка замера: {line}')
        if ranks == 1:
            if build != 'seq':
                raise ValueError(f'Для базового времени нужна последовательная версия: {line}')
        elif (build != 'hybrid' or row.get('version') != 'hybrid_v1' or row.get('converged') != '1' or
              row.get('diagnostic') != '0' or int(row['px']) * int(row['py']) != ranks):
            raise ValueError(f'Неверная сборка или сходимость гибрида: {line}')
        samples[key][repeat] = time, steps

    if set(samples) != expected or any(set(rows) != set(range(1, repeats + 1)) for rows in samples.values()):
        raise ValueError('Нет всех конфигураций или повторов таблицы 3')
    return job, samples


def write_table(path, job, samples):
    columns = ('job', 'M', 'N', 'ranks', 'threads', 'repeats', 'iters_min', 'iters_max',
               'median_seconds', 'min_seconds', 'max_seconds', 'speedup')
    with path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(columns)
        for m, n, hybrid_ranks in CONFIGURATIONS:
            baseline = median(time for time, _ in samples[m, n, 1, 1].values())
            cases = [(1, 1)] + [(hybrid_ranks, threads) for threads in THREAD_COUNTS]
            for ranks, threads in cases:
                times, steps = zip(*samples[m, n, ranks, threads].values())
                middle = median(times)
                writer.writerow((job, m, n, ranks, threads, len(times), min(steps), max(steps),
                                 f'{middle:.6f}', f'{min(times):.6f}', f'{max(times):.6f}', f'{baseline/middle:.4f}'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('table', type=Path)
    parser.add_argument('--allow-local', action='store_true', help='разрешить проверку на локальном логе')
    arguments = parser.parse_args()
    write_table(arguments.table, *read_log(arguments.log, arguments.allow_local))
