"""Графики MPI из лога замеров и данных диагностического прогона mpi_v2."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np


BLUE, ORANGE, GRAY = '#1768a8', '#bd4b21', '#636a73'
DIAG_RANKS, INTERVAL = 4, 300
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'pdf.fonttype': 42})


def save(fig, directory, name):
    fig.savefig(directory / name, dpi=165)
    plt.close(fig)


def result_rows(text):
    return [dict(item.split('=', 1) for item in line.split()[1:])
            for line in text.splitlines() if line.startswith('RESULT ')]


def read_history(path, result):
    history = np.genfromtxt(path, delimiter=',', names=True)
    last = int(result['iters'])
    if not np.array_equal(history['iter'], np.arange(last + 1)):
        raise ValueError(f'{path.name}: отсутствуют строки отдельных итераций')
    for name in ('correction', 'residual', 'err_max', 'err_l2', 'J'):
        if not np.isfinite(history[name]).all():
            raise ValueError(f'{path.name}: неконечное значение в {name}')
    if np.count_nonzero(history['restarted']) != int(result['restarts']):
        raise ValueError(f'{path.name}: число перезапусков расходится с логом')
    return history


def log_values(series):
    return np.where(series > 0, series, np.nan)


def convergence(main, test, directory):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.5), layout='constrained')
    left.semilogy(main['iter'], log_values(main['correction']), color=BLUE,
                  label=r'$\|w^k-w^{k-1}\|_{2,h}$')
    left.semilogy(main['iter'], main['residual'] / main['residual'][0], color=ORANGE,
                  label=r'$\|r^k\|_{2,h}/\|r^0\|_{2,h}$')
    left.axhline(1e-6, color=GRAY, ls='--', lw=0.85, label=r'$\delta=10^{-6}$')
    left.set_title('Основная задача · 800×1200')
    right.semilogy(test['iter'], log_values(test['err_max']), color=BLUE,
                   label=r'$\max_D|w^k-u^*|$')
    right.semilogy(test['iter'], log_values(test['err_l2']), color=ORANGE,
                   label=r'$\|w^k-u^*\|_{2,h,D}$')
    right.set_title('Тестовая задача · 400×600')
    for ax, history in ((left, main), (right, test)):
        ax.set(xlabel='итерация $k$', xlim=(0, history['iter'][-1]))
        ax.grid(color='#dbe0e6', linewidth=0.55)
        ax.legend(frameon=False, loc='upper right')
    save(fig, directory, 'mpi_convergence.pdf')


def grid_coordinates(m, n):
    x, y = np.linspace(-2.2, 2.2, m + 1), np.linspace(-2, 2, n + 1)
    inside = ((x[:, None]**2 + y[None, :]**2 < 4) &
              (x[:, None]**2 + (np.abs(y[None, :]) - 2)**2 > 1))
    return x, y, inside


def draw_boundary(ax, x, y, inside):
    ax.contour(x, y, inside.T, levels=[0.5], colors=['#1b2735'], linewidths=0.5)
    ax.set(xlim=(-2.2, 2.2), ylim=(-2, 2), xlabel='$x$', ylabel='$y$', aspect='equal')


def load_fields(data, grid, kind, history):
    m, n = grid
    last = int(history['iter'][-1])
    expected = sorted(set(range(INTERVAL, last + 1, INTERVAL)) | {last})
    fields = []
    for path in sorted(data.glob(f'{kind}_{m}x{n}_*.csv')):
        with path.open(encoding='utf-8') as stream:
            header = dict(item.split('=') for item in stream.readline().removeprefix('# ').split())
            values = np.loadtxt(stream, delimiter=',')
        step = int(header['iter'])
        if (int(header['M']), int(header['N']), header['field']) != (m, n, kind):
            raise ValueError(f'{path.name}: поле относится к другой конфигурации')
        if values.shape != (m + 1, n + 1) or not np.isfinite(values).all():
            raise ValueError(f'{path.name}: неверные значения или размеры поля')
        if kind == 'error':
            measured, reference = np.max(np.abs(values)), history['err_max'][step]
        else:
            measured = np.sqrt(np.sum(values**2) * (4.4 / m) * (4.0 / n))
            reference = history['correction'][step]
        if not np.isclose(measured, reference, rtol=2e-7, atol=1e-14):
            raise ValueError(f'{path.name}: поле не согласуется с логом итераций')
        fields.append((step, values))
    if [step for step, _ in fields] != expected:
        raise ValueError(f'{kind}: снимки должны охватывать шаги {expected}')
    return fields


def plot_fields(fields, grid, kind, directory):
    cols = min(3, len(fields))
    rows = (len(fields) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(9.0, rows * 2.8),
                             layout='constrained', squeeze=False)
    x, y, inside = grid_coordinates(*grid)
    peak = max(np.max(np.abs(values)) for _, values in fields)
    if kind == 'error':
        norm, palette, label = LogNorm(vmin=peak * 1e-6, vmax=peak), 'viridis', r'$|w^k-u^*|$'
    else:
        linthresh = max(np.max(np.abs(fields[-1][1])), peak * 1e-8)
        norm = SymLogNorm(linthresh=linthresh, vmin=-peak, vmax=peak)
        palette, label = 'RdBu_r', r'$w^k-w^{k-1}$'
    for ax, (step, field) in zip(axes.flat, fields):
        grid_field = np.ma.masked_where(~inside, np.maximum(np.abs(field), norm.vmin)) if kind == 'error' else field
        mesh = ax.pcolormesh(x, y, grid_field.T, cmap=palette, norm=norm, shading='nearest', rasterized=True)
        draw_boundary(ax, x, y, inside)
        ax.set_title(f'$k={step}$')
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
    for ax in list(axes.flat)[len(fields):]:
        ax.set_visible(False)
    fig.colorbar(mesh, ax=list(axes.flat)[:len(fields)], label=label)
    save(fig, directory, f'mpi_{kind}_maps.pdf')


def plot_solution(data, directory):
    raw = np.loadtxt(data / 'solution_1280x1280.csv', delimiter=',', skiprows=1)
    if raw.shape != (1281**2, 4) or not np.isfinite(raw).all():
        raise ValueError('Расчёт решения 1280×1280 записан не полностью')
    x, y, inside = grid_coordinates(1280, 1280)
    values = np.ma.masked_where(raw[:, 3] != 1, raw[:, 2]).reshape(1281, 1281)
    fig, ax = plt.subplots(figsize=(5.8, 4.6), layout='constrained')
    mesh = ax.pcolormesh(x, y, values.T, cmap='Blues', shading='nearest', rasterized=True)
    ax.contour(x, y, values.T, levels=9, colors='#405166', linewidths=0.3)
    draw_boundary(ax, x, y, inside)
    fig.colorbar(mesh, ax=ax, label='$w$')
    save(fig, directory, 'mpi_solution.pdf')


def plot_grid_errors(sweep, directory):
    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout='constrained')
    for delta, color in ((1e-6, ORANGE), (1e-10, BLUE)):
        errors = {int(row['M']): float(row['err_max']) for row in sweep if float(row['delta']) == delta}
        sizes = sorted(errors)
        if sizes != [20, 40, 80, 160, 320, 640, 1280]:
            raise ValueError(f'Неполный ряд сгущения сетки при delta={delta}')
        h = 4.4 / np.asarray(sizes)
        ax.loglog(h, [errors[size] for size in sizes], 'o-', color=color,
                  label=r'$\delta=10^{' + str(int(np.log10(delta))) + '}$')
    ax.loglog(h, h**2, '--', lw=0.8, color=GRAY, label='$h^2$', zorder=1)
    ax.set(xlabel='шаг сетки $h$', ylabel=r'$\max_D |w-u^*|$')
    ax.grid(color='#dbe0e6', linewidth=0.55)
    ax.legend(frameon=False)
    save(fig, directory, 'mpi_grid_error.pdf')


def plot_spread(benchmark, directory):
    table = benchmark.split('\n=== таблица 2 ===\n', 1)[1].split('\ndone:', 1)[0]
    measurements = defaultdict(list)
    for row in result_rows(table):
        key = int(row['M']), int(row['N']), int(row['ranks'])
        measurements[key].append(float(row['time']))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=True, layout='constrained')
    for ax, grid, color in zip(axes, ((400, 600), (800, 1200)), (BLUE, ORANGE)):
        ranks = sorted(key[2] for key in measurements if key[:2] == grid)
        for i, rank in enumerate(ranks):
            samples = np.asarray(measurements[(*grid, rank)])
            deviation = 100 * (samples / np.median(samples) - 1)
            ax.scatter(i + np.linspace(-0.17, 0.17, len(samples)), deviation, color=color, s=18)
        ax.axhline(0, lw=0.8, color=GRAY)
        ax.set(xticks=range(len(ranks)), xticklabels=['посл.'] + [str(rank) for rank in ranks[1:]],
               xlabel='число MPI-процессов', title=f'{grid[0]}×{grid[1]}')
        ax.grid(color='#dbe0e6', linewidth=0.55)
    axes[0].set_ylabel('отклонение от медианы, %')
    save(fig, directory, 'mpi_spread.pdf')


def make_figures(log, data, benchmark_log):
    text = log.read_text(encoding='utf-8')
    source = re.search(r'^stage=2 version=mpi_v2 host=\S+ job=(local|\d+) ranks=4 flags=-O1 dump_every=300$', text, re.M)
    if source is None or not re.search(r'^done: ', text, re.M):
        raise ValueError('Ожидается полный диагностический лог MPI v2')
    text = text[source.start():]
    rows = result_rows(text)
    main_row, test_row = [r for r in rows if r['diagnostic'] == '1']
    if (main_row['M'], main_row['N'], test_row['M'], test_row['N']) != ('800', '1200', '400', '600'):
        raise ValueError('В логе нет диагностических прогонов на нужных сетках')
    if any(r['converged'] != '1' or int(r['ranks']) != DIAG_RANKS for r in rows):
        raise ValueError('Диагностический прогон не прошёл проверку сходимости или числа процессов')

    main = read_history(data / 'main_history_800x1200.csv', main_row)
    test = read_history(data / 'test_history_400x600.csv', test_row)
    correction = load_fields(data, (800, 1200), 'correction', main)
    error = load_fields(data, (400, 600), 'error', test)
    sweep = result_rows(text.split('\n=== ошибки на сгущающихся сетках ===\n', 1)[1])
    here = Path(__file__).resolve().parent
    figures = here / 'fig'
    figures.mkdir(exist_ok=True)
    convergence(main, test, figures)
    plot_fields(error, (400, 600), 'error', figures)
    plot_fields(correction, (800, 1200), 'correction', figures)
    plot_grid_errors(sweep, figures)
    plot_solution(data, figures)
    plot_spread(benchmark_log.read_text(encoding='utf-8'), figures)

    job = source.group(1)
    description = 'локальный прогон на Mac' if job == 'local' else f'прогон на IBM Polus, задание LSF {job}'
    values = {'mpiDiagSource': description, 'mpiDiagMainSteps': int(main['iter'][-1]),
              'mpiDiagTestSteps': int(test['iter'][-1]), 'mpiDiagErrorFields': len(error),
              'mpiDiagCorrectionFields': len(correction)}
    (here / 'diagnostics.tex').write_text(
        ''.join(r'\newcommand' + '\\' + name + '{' + str(value) + '}\n' for name, value in values.items()),
        encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('benchmark_log', type=Path)
    args = parser.parse_args()
    make_figures(args.log, args.data_dir, args.benchmark_log)
