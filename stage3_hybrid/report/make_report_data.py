"""Строит таблицу 3 и рисунки из архива завершённого гибридного прогона."""

import argparse
from pathlib import Path
from shutil import copy2, copyfileobj
from statistics import median
import sys
import tarfile
from tempfile import TemporaryDirectory

from make_results import CONFIGURATIONS, THREAD_COUNTS, fields, read_log, write_table

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1] / 'stage2_mpi' / 'report'))
from make_diagnostics_figs import (
    BLUE, GRAY, ORANGE, convergence, load_fields, plot_fields, plot_grid_errors, plot_solution,
    plt, read_history, result_rows, save,
)


def extract_diagnostics(archive, workspace):
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            name = Path(member.name)
            if not member.isfile() or name.parent != Path('out_hybrid_v1') or name.suffix != '.csv':
                continue
            with source.extractfile(member) as contents, (workspace / name.name).open('xb') as output:
                copyfileobj(contents, output)


def plot_timings(samples, output):
    fig, (speed, spread) = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    for (m, n, r), color, offset in zip(CONFIGURATIONS, (BLUE, ORANGE), (-0.15, 0.15)):
        cases = [(1, 1)] + [(r, threads) for threads in THREAD_COUNTS]
        series = [[time for time, _ in samples[(m, n, *case)].values()] for case in cases]
        basetime = median(series[0])
        label = f'{m}×{n}, {r} MPI-процесса'
        speed.plot(range(1, 5), [basetime / median(times) for times in series[1:]],
                   'o-', color=color, label=label)
        for i, times in enumerate(series):
            middle = median(times)
            for j, seconds in enumerate(times):
                x = i + offset + (j - (len(times) - 1)/2) * 0.06
                spread.scatter(x, 100 * (seconds / middle - 1), s=14, color=color)
    speed.axhline(1, color=GRAY, lw=0.75, ls='--')
    speed.legend(frameon=False)
    spread.axhline(0, color=GRAY, lw=0.75)
    labels = [str(threads) for threads in THREAD_COUNTS]
    speed.set(xticks=range(1, 5), xticklabels=labels, ylabel='ускорение', title='Ускорение')
    spread.set(xticks=range(5), xticklabels=['посл.'] + labels,
               ylabel='отклонение от медианы, %', title='Разброс времени')
    for plot in (speed, spread):
        plot.set_xlabel('потоков OpenMP на процесс')
        plot.grid(color='#dbe0e6', linewidth=0.55)
    save(fig, output, 'timings.pdf')


def write_latex(raw, output, job, samples, diagnostic_job, agreement, main, test):
    rows = []
    best_runs = []
    for m, n, hybrid_ranks in CONFIGURATIONS:
        basetime = median(time for time, _ in samples[m, n, 1, 1].values())
        fastest = min(THREAD_COUNTS, key=lambda count:
                      median(time for time, _ in samples[m, n, hybrid_ranks, count].values()))
        best = median(time for time, _ in samples[m, n, hybrid_ranks, fastest].values())
        best_runs.append((fastest, basetime / best))
        for ranks, threads in [(1, 1)] + [(hybrid_ranks, count) for count in THREAD_COUNTS]:
            times, steps = zip(*samples[m, n, ranks, threads].values())
            iterations = str(steps[0]) if min(steps) == max(steps) else f'{min(steps)}--{max(steps)}'
            middle = median(times)
            grid = f'${m}\\times{n}$'
            ranks_label = 'посл.' if ranks == 1 else str(ranks)
            rows.append(f'{grid} & {ranks_label} & {threads} & {iterations} & {middle:.4f} & {basetime/middle:.2f} ' + r'\\')
        rows.append(r'\addlinespace')
    (output / 'table3.tex').write_text('\n'.join(rows[:-1]) + '\n', encoding='utf-8')

    check_rows = sorted((fields(line) for line in raw.splitlines() if line.startswith('CHECK M=80 N=80 ')),
                        key=lambda row: int(row['ranks']))
    checks = []
    for row in check_rows:
        error = float(row['max_diff'])
        coefficient, exponent = f'{error:.3e}'.split('e')
        latex = '0' if error == 0 else f'{coefficient}\\cdot10^{{{int(exponent)}}}'
        checks.append(f"{row['ranks']} & {row['threads']} & {row['iters']} & ${latex}$ " + r'\\')
    (output / 'checks.tex').write_text('\n'.join(checks) + '\n', encoding='utf-8')

    repeats = len(next(iter(samples.values())))
    source = 'локальная проверка на Mac' if job == 'local' else f'IBM Polus, задание LSF {job}'
    diagnostic_source = ('локальный прогон на Mac' if diagnostic_job == 'local'
                         else f'IBM Polus, задание LSF {diagnostic_job}')
    spreads = []
    for batch in samples.values():
        times = [time for time, _ in batch.values()]
        spreads.append(100 * (max(times) - min(times)) / median(times))
    values = {'hybridSource': source, 'hybridRepeats': repeats,
              'hybridDiagnosticSource': diagnostic_source,
              'hybridDiagnosticAgreement': agreement,
              'hybridBestSmallThreads': best_runs[0][0], 'hybridBestLargeThreads': best_runs[1][0],
              'hybridBestSmallSpeed': f'{best_runs[0][1]:.2f}', 'hybridBestLargeSpeed': f'{best_runs[1][1]:.2f}',
              'hybridMaxSpread': f'{max(spreads):.2f}',
              'hybridMainSteps': main['iters'], 'hybridTestSteps': test['iters']}
    commands = ''.join(f'\\newcommand\\{name}{{{value}}}\n' for name, value in values.items())
    (output / 'meta.tex').write_text(commands + (r'\hybridlocaltrue' + '\n' if job == 'local' else ''),
                                     encoding='utf-8')


def locate_log(run_dir, allow_local):
    logs = list(run_dir.glob('stage3_hybrid_v1.*.out'))
    if allow_local and (run_dir / 'stage3_hybrid_v1_local.out').is_file():
        logs.append(run_dir / 'stage3_hybrid_v1_local.out')
    if len(logs) != 1:
        raise ValueError('В каталоге ожидается ровно один лог гибридного задания')
    return logs[0]


def diagnostic_rows(log):
    return result_rows(log.split('\n=== основная задача: сходимость и карты поправок ===\n', 1)[1])


def prepare(run_dir, output, allow_local, diagnostics_dir=None):
    log = locate_log(run_dir, allow_local)
    job, samples = read_log(log, allow_local)
    if job != 'local' and log.name != f'stage3_hybrid_v1.{job}.out':
        raise ValueError('Номер задания в имени файла не совпадает с логом')
    raw = log.read_text(encoding='utf-8')
    diagnostic_job = job
    diagnostic_log = raw
    if diagnostics_dir is not None:
        alternative = locate_log(diagnostics_dir, True)
        diagnostic_job, _ = read_log(alternative, True)
        diagnostic_log = alternative.read_text(encoding='utf-8')
    rows = diagnostic_rows(diagnostic_log)
    agreement = ''
    if diagnostic_job != job:
        primary_rows = diagnostic_rows(raw)
        numeric_rows, primary_numeric_rows = (
            [{key: value for key, value in row.items() if key != 'time'} for row in source]
            for source in (rows, primary_rows)
        )
        if numeric_rows == primary_numeric_rows:
            agreement = ('Число итераций и итоговые численные показатели всех диагностических расчётов '
                         'совпали в двух логах с точностью вывода.')
    traces = [row for row in rows if row['diagnostic'] == '1']
    if ([(row['M'], row['N'], float(row['delta'])) for row in traces] !=
        [('800', '1200', 1e-6), ('400', '600', 1e-10)] or
        any((row['version'], row['ranks'], row['threads'], row['converged']) != ('hybrid_v1', '4', '4', '1')
            for row in rows)):
        raise ValueError('Диагностический лог не содержит двух расчётов с настройками 4×4')
    main_row, test_row = traces
    sweep = result_rows(raw.split('\n=== ошибки на сгущающихся сетках ===\n', 1)[1])
    if len(sweep) != 14 or any((row['version'], row['ranks'], row['threads'], row['converged']) !=
                               ('hybrid_v1', '4', '4', '1') for row in sweep):
        raise ValueError('В основном логе ожидаются 14 завершённых расчётов ошибки с настройками 4×4')

    with TemporaryDirectory(prefix='hybrid-report-') as tmp:
        workspace = Path(tmp)
        data = workspace / 'fields'
        data.mkdir()
        generated = workspace / 'generated'
        generated.mkdir()
        extract_diagnostics((diagnostics_dir or run_dir) / 'out_hybrid_v1.tgz', data)
        main = read_history(data / 'main_history_800x1200.csv', main_row)
        test = read_history(data / 'test_history_400x600.csv', test_row)
        errors = load_fields(data, (400, 600), 'error', test)
        corrections = load_fields(data, (800, 1200), 'correction', main)
        convergence(main, test, generated)
        plot_fields(errors, (400, 600), 'error', generated)
        plot_fields(corrections, (800, 1200), 'correction', generated)
        plot_grid_errors(sweep, generated)
        plot_solution(data, generated)
        plot_timings(samples, generated)
        write_table(generated / 'table3.csv', job, samples)
        write_latex(raw, generated, job, samples, diagnostic_job, agreement, main_row, test_row)
        output.mkdir(parents=True, exist_ok=True)
        for file in generated.iterdir():
            staged = output / ('.' + file.name)
            copy2(file, staged)
            staged.replace(output / file.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, default=HERE / 'report_data')
    parser.add_argument('--diagnostics-dir', type=Path, help='каталог отдельного диагностического прогона')
    parser.add_argument('--allow-local', action='store_true', help='собрать черновик для проверки макета на Mac')
    args = parser.parse_args()
    if args.allow_local and args.output.resolve() == (HERE / 'report_data').resolve():
        parser.error('Макет на локальных данных нужно сохранить отдельно с помощью --output')
    prepare(args.run_dir, args.output, args.allow_local, args.diagnostics_dir)
