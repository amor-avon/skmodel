"""Обновляет таблицу 2 и данные графика по завершённому логу MPI на Polus."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


CONFIGS = {(400, 600): (1, 2, 4, 8, 16), (800, 1200): (1, 4, 8, 16, 32)}


def fields(line):
    return dict(token.split('=', 1) for token in line.split()[1:])


def read_benchmarks(text, repeats):
    by_config = defaultdict(dict)
    for line in text.splitlines():
        if not line.startswith('RESULT '):
            continue
        row = fields(line)
        grid = int(row['M']), int(row['N'])
        ranks, repeat = int(row['ranks']), int(row['rep'])
        expected_build = 'seq' if ranks == 1 else 'mpi'
        if row['build'] != expected_build or float(row['delta']) != 1e-6:
            raise ValueError(f'Неверная конфигурация строки замера: {line}')
        if ranks != 1 and row.get('converged') != '1':
            raise ValueError(f'Нет сходимости для {grid}, процессов {ranks}')
        if repeat in by_config[grid, ranks]:
            raise ValueError(f'Повторяющийся замер для {grid}, процессов {ranks}')
        by_config[grid, ranks][repeat] = row

    expected = {(grid, ranks) for grid, ranks_list in CONFIGS.items() for ranks in ranks_list}
    if set(by_config) != expected:
        raise ValueError('Лог не содержит всех конфигураций таблицы 2')
    results = {}
    for (grid, ranks), samples in by_config.items():
        if set(samples) != set(range(1, repeats + 1)):
            raise ValueError(f'Не все повторы для {grid}, процессов {ranks}')
        times = [float(row['time']) for row in samples.values()]
        iters = {int(row['iters']) for row in samples.values()}
        layouts = {(int(row.get('px', 1)), int(row.get('py', 1))) for row in samples.values()}
        if len(iters) != 1 or len(layouts) != 1 or any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError(f'Замеры нельзя сопоставить для {grid}, процессов {ranks}')
        px, py = layouts.pop()
        if px * py != ranks:
            raise ValueError(f'Неверная топология для {grid}, процессов {ranks}')
        results[grid, ranks] = (iters.pop(), px, py, median(times), min(times), max(times))
    return results


def write_results(log):
    text = log.read_text(encoding='utf-8')
    start = re.search(r'^stage=2 version=mpi_v1 job=(\d+) host=\S+ .* repeats=(\d+) flags=-O1$', text, re.M)
    if start is None:
        raise ValueError('В логе отсутствует заголовок чистового прогона -O1')
    job_id, repeats = start.group(1), int(start.group(2))
    text = text[start.start():]
    if not re.search(r'^done: ', text, re.M):
        raise ValueError('Прогон на Polus ещё не подтверждён строкой done')
    checks = {}
    for line in text.splitlines():
        if line.startswith('CHECK M=80 N=80 '):
            row = fields(line)
            checks[int(row['ranks'])] = float(row['max_diff'])
    if set(checks) != {1, 2, 4} or any(not 0 <= value <= 1e-9 for value in checks.values()):
        raise ValueError('Отсутствует успешное сравнение с последовательной версией для 1, 2 и 4 процессов')

    placements = text.split('\n=== размещение MPI-процессов ===\n', 1)[1].split('\n===', 1)[0]
    rank_hosts = {}
    groups = re.split(r'^ranks=(\d+)\n', placements, flags=re.M)
    for value, section in zip(groups[1::2], groups[2::2]):
        hosts = re.findall(r'^\s*(\d+)\s+(\S+)\s*$', section, re.M)
        if sum(int(count) for count, _ in hosts) != int(value):
            raise ValueError(f'Лог размещения процессов неполон для {value}')
        rank_hosts[int(value)] = len(hosts)
    if not {1, 16, 32} <= rank_hosts.keys():
        raise ValueError('В логе отсутствует размещение на 1, 16 или 32 процессах')

    block = text.split('\n=== таблица 2 ===\n', 1)[1].split('\ndone: ', 1)[0]
    measurements = read_benchmarks(block, repeats)
    here = Path(__file__).resolve().parent
    rows, summaries, plots = [], [], {}
    for (m, n), ranks_list in CONFIGS.items():
        seq = measurements[(m, n), 1][3]
        seq_iters = measurements[(m, n), 1][0]
        plot = ['ranks speedup']
        for ranks in ranks_list:
            iters, px, py, elapsed, minimum, maximum = measurements[(m, n), ranks]
            if iters != seq_iters:
                raise ValueError(f'Число итераций отличается от последовательного на сетке {m}x{n}')
            speedup = seq / elapsed
            summaries.append((job_id, m, n, ranks, px, py, iters, repeats,
                              f'{elapsed:.6f}', f'{minimum:.6f}', f'{maximum:.6f}', f'{speedup:.4f}'))
            grid = str(m) + r'$\times$' + str(n)
            label = 'посл.' if ranks == 1 else str(ranks)
            topology = '---' if ranks == 1 else str(px) + r'$\times$' + str(py)
            rows.append(f'{grid} & {label} & {topology} & {iters} & {elapsed:.4f} & {speedup:.2f}')
            plot.append(f'{ranks} {speedup:.5f}')
        plots[f'speedup_{m}x{n}.dat'] = '\n'.join(plot) + '\n'

    with (log.parent / 'table2_mpi_v1.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['job', 'M', 'N', 'ranks', 'px', 'py', 'iters', 'repeats',
                         'median_seconds', 'min_seconds', 'max_seconds', 'speedup'])
        writer.writerows(summaries)
    (here / 'table2.tex').write_text(''.join(row + r' \\' + '\n' for row in rows), encoding='utf-8')
    for name, table in plots.items():
        (here / name).write_text(table, encoding='utf-8')
    values = {'mpiJob': job_id, 'repetitions': repeats}
    for name, ranks in [('checkOne', 1), ('checkTwo', 2), ('checkFour', 4)]:
        amount = checks[ranks]
        coefficient, exponent = f'{amount:.3e}'.split('e')
        values[name] = '0' if amount == 0 else coefficient + r'\cdot10^{' + str(int(exponent)) + '}'
    for name, grid, ranks in [
        ('speedSmall', (400, 600), 16),
        ('speedEight', (800, 1200), 8),
        ('speedSixteen', (800, 1200), 16),
        ('speedThirtyTwo', (800, 1200), 32),
    ]:
        values[name] = f'{measurements[grid, 1][3] / measurements[grid, ranks][3]:.2f}'
    spread = max(100 * (hi - lo) / middle for _, _, _, middle, lo, hi in measurements.values())
    values['maxSpread'] = f'{spread:.2f}'
    (here / 'results.tex').write_text(
        ''.join(r'\newcommand' + '\\' + name + '{' + str(value) + '}\n' for name, value in values.items()),
        encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='полный stdout задания MPI из LSF')
    write_results(parser.parse_args().log)
