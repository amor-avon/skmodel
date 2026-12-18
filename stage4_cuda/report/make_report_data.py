#!/usr/bin/env python3
"""Собирает таблицы и рисунки этапа 4 из завершённого пакетного запуска."""
import argparse
import csv
import gzip
import math
import re
import statistics
import tarfile
from pathlib import Path

PHASES = ("allocate", "setup", "initial", "stencil", "update", "direction", "restart",
          "pack", "mpi_halo", "mpi_reduce", "h2d", "d2h", "finish")
CONFIGS = {
    "seq": (1, 1, 0, "Seq"),
    "mpi20": (20, 1, 0, "MPI 20"),
    "hybrid20x8": (20, 8, 0, "MPI 20 × 8"),
    "cuda1": (1, 1, 1, "CUDA 1"),
    "cuda2": (2, 1, 2, "CUDA 2"),
}
EXPECTED = {15360: tuple(CONFIGS), 21720: ("seq", "mpi20", "hybrid20x8", "cuda2")}
for thread_count in (1, 2, 4):
    CONFIGS[f"hybrid20x{thread_count}"] = (20, thread_count, 0, f"MPI 20 × {thread_count}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def values(line):
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


def number(row, key):
    value = float(row[key])
    require(math.isfinite(value), f"Недопустимое значение {key}: {value}")
    return value


def read_records(path, role):
    lines = path.read_text(encoding="utf-8").splitlines()
    prefix = {"full": "stage=4 version=cuda_v1 ", "gpu": "stage=4 validation=cuda_v1 ",
              "cpu": "stage=4 role=cpu version=cuda_v1 ",
              "cpu_checks": "stage=4 role=cpu version=cuda_v1 ",
              "serial": "stage=4 role=serial version=cuda_v1 ",
              "parallel": "stage=4 role=parallel_distributed version=cuda_v1 "}[role]
    metadata = [line for line in lines if line.startswith(prefix)]
    require(len(metadata) == 1, f"Неподтверждённая конфигурация прогона {path.name}")
    meta = values(metadata[0])
    if " slots=" in metadata[0]:
        meta["slots"] = metadata[0].split(" slots=", 1)[1].strip()
    require(re.fullmatch(r"[0-9]+", meta.get("job", "")), f"В логе отсутствует номер задания: {path.name}")
    if role != "cpu_checks":
        require(any(line.startswith("done:") for line in lines), f"Пакетный прогон ещё не завершён: {path.name}")
    if role == "full":
        require(meta.get("arch") == "sm_60" and meta.get("flags") == "-O1",
                "В логе не подтверждена сборка cuda_v1 с -O1 и sm_60")
    if role == "gpu":
        require(any("nvcc -arch=sm_60 -ccbin=mpicc -O1" in line for line in lines),
                "В контрольном логе не подтверждена сборка CUDA с -O1 и sm_60")
    if role in ("cpu", "cpu_checks"):
        require(meta.get("flags") == "-O1" and int(meta.get("grid", "0")) in EXPECTED,
                "В CPU-логе не подтверждена сетка или сборка с -O1")
    if role in ("serial", "parallel"):
        require(meta.get("flags") == "-O1", "В дополнительном CPU-прогоне не подтверждена сборка -O1")
    if role == "serial":
        require(len(meta["slots"].split()) == 2 and meta["slots"].split()[1] == "1",
                "Не подтверждено выделение последовательного CPU-слота")
    if role == "parallel":
        slots = meta["slots"].split()
        require(len(slots) == 4 and slots[0] != slots[2] and slots[1] == slots[3] == "10",
                "Не подтверждено выделение 20 CPU-слотов на двух узлах")
        allocation = [values(line) for line in lines if line.startswith("DISTRIBUTED_CPUS ")]
        require(len(allocation) == 1 and allocation[0].get("ranks") == "20"
                and allocation[0].get("threads") in ("1", "2", "4", "8"),
                "Не подтверждено число аппаратных нитей")
        meta["threads"] = int(allocation[0]["threads"])
        placement = [values(line) for line in lines if line.startswith("PLACEMENT ")]
        require(len(placement) == 20 and {int(p["rank"]) for p in placement} == set(range(20))
                and all(int(p["threads"]) == meta["threads"] and p["host"] in (slots[0], slots[2])
                        for p in placement), "Не подтверждено размещение гибридных процессов")
        cpus = [(p["host"], cpu) for p in placement for cpu in p["cpus"].split(",")]
        require(len(cpus) == len(set(cpus)) == 20 * meta["threads"], "Пересечение CPU-привязок")
    source_hashes = dict((name, digest) for digest, name in re.findall(
        r"^([0-9a-f]{64})  ([^\n]+)$", "\n".join(lines), re.M))
    meta["source_hashes"] = source_hashes
    meta["role"] = role
    checks, exact, runs, devices = [], [], [], []
    current = None
    for line in lines:
        if line.startswith("BENCHMARK "):
            if role == "cpu_checks":
                break  # Только законченные малые проверки до прерванных больших замеров.
            require(current is None, "Предыдущий замер остался без PROFILE")
            current = values(line)
            ranks, threads, gpus, _ = CONFIGS[current["kind"]]
            require(role == "full" or (role == "gpu" and gpus > 0) or
                    (role == "cpu" and gpus == 0 and current["M"] == meta["grid"]) or
                    (role == "serial" and current["kind"] == "seq") or
                    (role == "parallel" and current["kind"] in ("mpi20", f"hybrid20x{meta['threads']}")),
                    f"Несоответствие роли прогона: {current}")
            current.update(job=meta["job"], host=meta.get("host", ""))
            devices = []
        elif line.startswith("CHECK "):
            row = values(line)
            require(0 <= number(row, "max_abs") <= number(row, "tolerance") == 1e-8,
                    f"Не пройдена проверка {row['case']}")
            row["case"] = Path(row["case"]).name
            row["job"] = meta["job"]
            grid = re.match(r"(\d+)x(\d+)_", row["case"])
            require(int(row["points"]) == (int(grid[1]) + 1) * (int(grid[2]) + 1),
                    f"Неполное поле {row['case']}")
            checks.append(row)
        elif line.startswith("GPU ") and current is not None:
            devices.append(values(line))
        elif line.startswith("RESULT "):
            row = values(line)
            if current is not None:
                require("time" not in current, "Несколько RESULT для одного замера")
                ranks, threads, gpus, _ = CONFIGS[current["kind"]]
                require(all(int(current[key]) == int(row[key]) for key in ("M", "N", "steps"))
                        and int(row["iters"]) == int(current["steps"]) > 0
                        and int(row.get("ranks", 1)) == ranks
                        and int(row.get("threads", 1)) == threads and int(row.get("gpus", 0)) == gpus,
                        f"Конфигурация в RESULT не совпадает с запуском: {current}")
                current.update(time=number(row, "time"), diff=number(row, "diff"), J=number(row, "J"),
                               ranks=ranks, threads=threads, gpus=gpus, restarts=int(row["restarts"]))
                require(current["time"] > 0 and current["J"] < 0, f"Некорректный замер: {current}")
                require(len(devices) == gpus and len({d["pci"] for d in devices}) == gpus
                        and len({d["rank"] for d in devices}) == gpus,
                        f"Не подтверждены разные GPU: {current}")
                occupancy = [number(d, "bytes") / number(d, "total") for d in devices]
                require(all(0.0 < share <= 1.0 for share in occupancy), "Некорректный объём VRAM")
                current["vram_min_percent"] = 100.0 * min(occupancy) if occupancy else ""
                current["vram_max_percent"] = 100.0 * max(occupancy) if occupancy else ""
            elif row.get("build") == "cuda" and row.get("converged") == "1" and "err_max" in row:
                exact.append(dict(job=meta["job"], **{key: row[key] for key in
                                                      ("M", "N", "gpus", "iters", "err_max", "err_l2")}))
        elif line.startswith("PROFILE "):
            require(current is not None and "time" in current, "PROFILE без RESULT")
            row = values(line)
            phase_times = {phase: number(row, phase) for phase in PHASES}
            require(all(0 <= duration <= current["time"] * 1.01 + 1e-5
                        for duration in phase_times.values()), "Некорректное время фазы")
            current.update(phase_times)
            runs.append(current)
            current = None
    require(current is None, f"Последний замер без PROFILE: {path.name}")
    return meta, checks, exact, runs


def read_log(path, cpu_logs=(), gpu_timing_log=None, distributed_logs=()):
    sources = [read_records(path, "gpu" if cpu_logs or distributed_logs else "full")]
    expected = EXPECTED
    if distributed_logs:
        require(not cpu_logs and len(distributed_logs) == 3 and gpu_timing_log,
                "Нужны последовательный, распределённый, контрольный и GPU-прогоны")
        sources.extend(read_records(p, role) for p, role in zip(distributed_logs, ("serial", "parallel", "cpu_checks")))
        threads = sources[2][0]["threads"]
        expected = {m: tuple(f"hybrid20x{threads}" if k == "hybrid20x8" else k for k in configs)
                    for m, configs in EXPECTED.items()}
    if cpu_logs:
        require(len(cpu_logs) == 2, "Для отдельных CPU-замеров нужны два завершённых прогона")
        sources.extend(read_records(p, "cpu") for p in cpu_logs)
        require({int(record[0]["grid"]) for record in sources[1:]} == set(EXPECTED),
                "CPU-замеры должны охватывать обе сетки")
    if cpu_logs or distributed_logs:
        cpu_source_paths = ("v8/main.cpp", "v8/poisson.cpp", "v8/poisson.h", "stage2_mpi/poisson_mpi.cpp")
        for name in cpu_source_paths:
            hashes = [record[0]["source_hashes"].get(name) for record in sources]
            require(all(hashes) and len(set(hashes)) == 1,
                    f"Разные версии исходников в CPU/GPU-прогонах: {name}")
    supplementary = []
    if gpu_timing_log:
        require(bool(cpu_logs or distributed_logs), "Отдельный GPU-хронометраж нужен при раздельных CPU-прогонах")
        gpu_record = read_records(gpu_timing_log, "gpu")
        common_gpu_files = ("stage4_cuda/Makefile", "stage4_cuda/poisson_cuda.cu", "stage4_cuda/cuda_kernels.cuh",
                            "v8/main.cpp", "v8/poisson.cpp", "v8/poisson.h", "stage2_mpi/poisson_mpi.cpp")
        for name in common_gpu_files:
            a = sources[0][0]["source_hashes"].get(name)
            b = gpu_record[0]["source_hashes"].get(name)
            require(a and a == b, f"Разные версии CUDA-исходников: {name}")
        supplementary = sources[0][3]
        expected_gpu = {(m, kind, repeat) for m, configs in EXPECTED.items()
                        for kind in configs if kind.startswith("cuda") for repeat in (1, 2, 3)}
        require(len(supplementary) == len(expected_gpu)
                and {(int(r["M"]), r["kind"], int(r["repeat"])) for r in supplementary} == expected_gpu
                and all(int(r["steps"]) == 32 for r in supplementary),
                "Не подтверждены все дополнительные GPU-замеры за 32 шага")
        source, checks, exact, _ = sources[0]
        source["role"] = "gpu_diagnostics"
        sources[0] = (source, checks, exact, [])
        sources.append(gpu_record)
    metadata = [record[0] for record in sources]
    checks = [item for record in sources for item in record[1]]
    exact = [item for record in sources for item in record[2]]
    runs = [item for record in sources for item in record[3]]
    work = {int(r["steps"]) for r in runs}
    require(len(work) == 1, "Все сравниваемые конфигурации должны выполнять одинаковое число шагов")
    check_cases = {f"{m}x{n}_{problem}_cuda{g}" for m, n, problem in
                   ((40, 40, "test"), (80, 80, "test"), (160, 160, "test"),
                    (81, 103, "main"), (103, 81, "main")) for g in (1, 2)}
    check_cases.update(("80x80_test_mpi20", "80x80_test_hybrid20x8"))
    require(len(checks) == len(check_cases) and {r["case"] for r in checks} == check_cases,
            "В логе отсутствуют обязательные проверки полей")
    expected_runs = {(m, m, config, repeat) for m, configs in expected.items()
                     for config in configs for repeat in (1, 2, 3)}
    actual_runs = {(int(r["M"]), int(r["N"]), r["kind"], int(r["repeat"])) for r in runs}
    require(len(runs) == len(expected_runs) and actual_runs == expected_runs,
            "Нужны все конфигурации и три повтора для каждой")
    require(len(exact) == 7 and {(int(r["M"]), int(r["N"]), int(r["gpus"])) for r in exact} ==
            {(m, m, g) for m in (40, 80, 160) for g in (1, 2)} | {(240, 360, 2)},
            "В логе отсутствует проверка точного решения или диагностический расчёт")
    for g in (1, 2):
        errors = [number(next(r for r in exact if int(r["M"]) == m and int(r["gpus"]) == g), "err_max")
                  for m in (40, 80, 160)]
        require(0 < errors[2] < errors[1] < errors[0], "Ошибка не убывает при измельчении сетки")
    for m in expected:
        reference = next(r for r in runs if int(r["M"]) == m and r["kind"] == "seq")
        for run in (r for r in runs if int(r["M"]) == m):
            require(math.isclose(run["diff"], reference["diff"], rel_tol=2e-5)
                    and math.isclose(run["J"], reference["J"], rel_tol=2e-7),
                    f"Контрольные значения расходятся, сетка {m}, {run['kind']}, повтор {run['repeat']}")
    return {"job": ", ".join(record["job"] for record in metadata),
            "sources": metadata, "steps": next(iter(work)),
            "supplementary": supplementary, "expected": expected}, checks, exact, runs


def summarize(runs, expected=EXPECTED):
    rows = []
    for m, configs in expected.items():
        group = [r for r in runs if int(r["M"]) == m]
        seq = statistics.median(r["time"] for r in group if r["kind"] == "seq")
        best_cpu = min(statistics.median(r["time"] for r in group if r["kind"] == kind)
                       for kind in configs if kind.startswith(("mpi", "hybrid")))
        for config in configs:
            repeats = sorted((r for r in group if r["kind"] == config), key=lambda r: int(r["repeat"]))
            times = [r["time"] for r in repeats]
            median = statistics.median(times)
            ranks, threads, gpus, _ = CONFIGS[config]
            speedup = seq / median
            rows.append(dict(M=m, N=m, kind=config, job=repeats[0]["job"], host=repeats[0]["host"],
                             t1=times[0], t2=times[1], t3=times[2],
                             median=median, minimum=min(times), maximum=max(times), speedup=speedup,
                             efficiency=speedup / (gpus or ranks * threads), versus_parallel_cpu=best_cpu / median,
                             vram_min_percent=min(r["vram_min_percent"] for r in repeats),
                             **{phase: statistics.median(r[phase] for r in repeats) for phase in PHASES}))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def latex_row(values_):
    return " & ".join(map(str, values_)) + r" \\" + "\n"


def tables(out, meta, checks, exact, summary):
    provenance = "Все конфигурации измерены в одном эксклюзивном задании на общем узле."
    expected = meta.get("expected", EXPECTED)
    threads = 8
    if len(meta["sources"]) > 1:
        gpu = next(item for item in meta["sources"] if item["role"] == "gpu")
        cpus = [item for item in meta["sources"] if item["role"] == "cpu"]
        diagnostic = next((item for item in meta["sources"] if item["role"] == "gpu_diagnostics"), None)
        provenance = (
            f"CUDA измерена в LSF {gpu['job']} на узле {gpu['host'].split('.')[0]} "
            "с двумя выделенными P100 и двумя CPU-слотами. "
            + "CPU-версии измерены на целиком выделенных узлах: "
            + ", ".join(f"сетка {cpu['grid']}, LSF {cpu['job']} ({cpu['host'].split('.')[0]})" for cpu in cpus)
            + ". Исходники CPU-вариантов в прогонах совпадают по SHA-256."
            + (f" Поля и история итераций получены в LSF {diagnostic['job']}." if diagnostic else "")
        )
        distributed = next((item for item in meta["sources"] if item["role"] == "parallel"), None)
        if distributed:
            serial = next(item for item in meta["sources"] if item["role"] == "serial")
            small_test = next(item for item in meta["sources"] if item["role"] == "cpu_checks")
            threads = distributed["threads"]
            hosts = distributed["slots"].split()[::2]
            host_names = " и ".join(host.split(".")[0] for host in hosts)
            provenance = (
                f"CUDA измерена в LSF {gpu['job']} на {gpu['host'].split('.')[0]} с двумя P100. "
                f"Последовательная версия измерена в LSF {serial['job']} на одном выделенном ядре "
                f"узла {serial['host'].split('.')[0]}. В связи с длительным ожиданием целых узлов "
                f"параллельные CPU-замеры выполнены в LSF {distributed['job']} на двух узлах "
                f"{host_names} по десять MPI-рангов на узел, по {threads} нити на ранг в гибриде. "
                "Узлы разделялись с другими задачами. Межузловой обмен и конкуренция за память "
                "влияют на сравнение; результат относится к фактически выделенной конфигурации. "
                "Предусмотренный заданием полноузловой замер с восемью нитями на ранг остаётся в очереди. "
                f"Проверки CPU на малой сетке взяты из LSF {small_test['job']}, "
                f"диагностика CUDA --- из LSF {diagnostic['job']}. Исходники совпадают по SHA-256."
            )
    (out / "run.tex").write_text(
        r"\newcommand{\cudajob}{" + meta["job"] + "}\n"
        + r"\newcommand{\cudaprovenance}{" + provenance + "}\n"
        + r"\newcommand{\cudasteps}{" + str(meta["steps"]) + "}\n"
        + r"\newcommand{\cudahybridthreads}{" + str(threads) + "}\n", encoding="utf-8")
    write_csv(out / "sources.csv", [
        {"job": item["job"], "host": item.get("host", ""), "role": item["role"],
         "grid": item.get("grid", ""), "slots": item.get("slots", ""), "file": name, "sha256": digest}
        for item in meta["sources"] for name, digest in item["source_hashes"].items()
    ] or [{"job": meta["job"], "host": "", "role": "full", "grid": "", "file": "", "sha256": ""}])
    supplementary = meta.get("supplementary", [])
    if supplementary:
        write_csv(out / "gpu32_runs.csv", supplementary)
    extra = ""
    if supplementary:
        gpu_times = {(size, kind): statistics.median(
            row["time"] for row in supplementary if int(row["M"]) == size and row["kind"] == kind)
            for size, kind in ((15360, "cuda1"), (15360, "cuda2"), (21720, "cuda2"))}
        extra = (f'В отдельной серии из 32 шагов на одной P100 сетка 15360 $\\times$ 15360 '
                 f'заняла {gpu_times[15360, "cuda1"]:.4f} с, на двух P100 --- '
                 f'{gpu_times[15360, "cuda2"]:.4f} с. На сетке 21720 $\\times$ 21720 '
                 f'две карты выполнили 32 шага за {gpu_times[21720, "cuda2"]:.4f} с. '
                 f'Ускорение двух карт относительно одной на общей сетке равно '
                 f'{gpu_times[15360, "cuda1"] / gpu_times[15360, "cuda2"]:.2f}. '
                 f'При более длинной серии доля затрат выделения и освобождения памяти уменьшается.')
    (out / "gpu_extra.tex").write_text(r"\newcommand{\gpuExtra}{" + extra + "}\n", encoding="utf-8")
    with (out / "times.tex").open("w", encoding="utf-8") as file:
        for r in summary:
            file.write(latex_row((r["M"], CONFIGS[r["kind"]][3].replace("×", r"\(\times\)"),
                                 *(f"{r[k]:.4f}" for k in ("t1", "t2", "t3", "median")),
                                 f'{r["speedup"]:.2f}', f'{100 * r["efficiency"]:.1f}')))
    def scientific(value):
        base, exponent = f"{float(value):.3e}".split("e")
        if float(base) == 0:
            return "$0$"
        return f"${base}\\cdot 10^{{{int(exponent)}}}$"
    with (out / "checks.tex").open("w", encoding="utf-8") as file:
        for r in checks:
            file.write(latex_row((r["case"].replace("_", r"\_"), r["points"], scientific(r["max_abs"]))))
    with (out / "error.tex").open("w", encoding="utf-8") as file:
        for r in exact:
            file.write(latex_row((r["M"], r["N"], r["gpus"], r["iters"],
                                  scientific(r["err_max"]), scientific(r["err_l2"]))))
    with (out / "phases.tex").open("w", encoding="utf-8") as file:
        for m, kinds in expected.items():
            rows = [r for r in summary if r["M"] == m]
            file.write(r"\par\medskip\noindent " + f"Сетка ${m}\\times{m}$." + "\n")
            file.write(r"\par\smallskip\begin{tabular}{l" + "r" * len(kinds) + "}\n")
            file.write(latex_row(["Фаза", *(CONFIGS[k][3].replace("×", r"\(\times\)") for k in kinds)]))
            file.write("\\midrule\n")
            names = ("Выделение памяти", "Коэффициенты и границы", "Начальная невязка",
                     "Оператор и произведения", "Обновление решения", "Направление", "Перезапуск",
                     "Упаковка и распаковка", "MPI, граничные полосы", "MPI, суммы",
                     "CPU \\(\\to\\) GPU", r"GPU \(\to\) CPU", "Завершение")
            for phase, name in zip(PHASES, names):
                file.write(latex_row([name, *(f"{r[phase]:.4f}" for r in rows)]))
            file.write("\\end{tabular}\\par\n")
    with (out / "comparison.tex").open("w", encoding="utf-8") as file:
        for r in summary:
            if r["kind"].startswith("cuda"):
                file.write(latex_row((r["M"], CONFIGS[r["kind"]][2], f'{r["vram_min_percent"]:.1f}',
                                      f'{r["versus_parallel_cpu"]:.2f}')))
    one, two = (next(r for r in summary if r["M"] == 15360 and r["kind"] == kind)
                for kind in ("cuda1", "cuda2"))
    (out / "scaling.tex").write_text(r"\newcommand{\cudascaling}{" +
                                    f'{one["median"] / two["median"]:.2f}' + "}\n"
        r"\newcommand{\cudaphasesummary}{" +
        f'При переходе с одной на две GPU на общей сетке время применения оператора '
        f'изменилось с {one["stencil"]:.4f} до {two["stencil"]:.4f} с, '
        f'время обновления решения --- с {one["update"]:.4f} до {two["update"]:.4f} с. '
        f'На двух GPU обмен полосами занимает {two["mpi_halo"]:.4f} с, '
        f'а MPI-редукции --- {two["mpi_reduce"]:.4f} с. '
        f'Выделение памяти и завершение на одной карте занимают соответственно '
        f'{one["allocate"]:.4f} и {one["finish"]:.4f} с, на двух --- '
        f'{two["allocate"]:.4f} и {two["finish"]:.4f} с. '
        f'При короткой серии итераций эти затраты существенно влияют на итоговое время.'
        + "}\n", encoding="utf-8")
    large = next(r for r in summary if r["M"] == max(expected) and r["kind"] == "cuda2")
    max_difference = max(number(row, "max_abs") for row in checks if "_cuda" in row["case"])
    (out / "overview.tex").write_text(
        r"\newcommand{\cudamaxcheck}{" + scientific(max_difference) + "}\n"
        r"\newcommand{\cudabigtime}{" + f'{large["median"]:.2f}' + "}\n"
        r"\newcommand{\cudabigspeedup}{" + f'{large["speedup"]:.2f}' + "}\n"
        r"\newcommand{\cudabigcpu}{" + f'{large["versus_parallel_cpu"]:.2f}' + "}\n",
        encoding="utf-8",
    )


def figures(out, archive, summary, exact, expected=EXPECTED):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import NullFormatter
    from matplotlib.colors import SymLogNorm
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "figure.dpi": 140})
    if summary is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, (m, configs) in zip(axes, expected.items()):
            rows = [r for r in summary if r["M"] == m]
            coordinates = list(range(len(rows)))
            ax.errorbar(coordinates, [r["median"] for r in rows], fmt="o",
                        yerr=[[r["median"] - r["minimum"] for r in rows],
                              [r["maximum"] - r["median"] for r in rows]], capsize=4)
            ax.set(xticks=coordinates, xticklabels=[CONFIGS[k][3] for k in configs],
                   yscale="log", ylabel="Время, с", title=f"{m} × {m}")
            for tick in ax.get_xticklabels():
                tick.set_rotation(25)
            ax.grid(alpha=.22, axis="y")
        fig.savefig(out / "times.pdf")
        for ax, m in zip(axes, expected):
            rows = [r for r in summary if r["M"] == m]
            ax.clear()
            baseline = min(.8, min(r["speedup"] for r in rows) * .8)
            bars = ax.bar(range(len(rows)), [r["speedup"] - baseline for r in rows],
                          color="#315e87", bottom=baseline)
            ax.bar_label(bars, labels=[f'{r["speedup"]:.1f}' for r in rows], padding=3, fontsize=8)
            ax.set(xticks=range(len(rows)), xticklabels=[CONFIGS[r["kind"]][3] for r in rows],
                   yscale="log", ylim=(baseline, max(r["speedup"] for r in rows)*1.7),
                   ylabel="Ускорение относительно Seq", title=f"{m} × {m}")
            for tick in ax.get_xticklabels():
                tick.set_rotation(25)
            ax.grid(alpha=.22, axis="y")
        fig.savefig(out / "speedup.pdf")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    points = [r for r in exact if int(r["gpus"]) == 2 and int(r["M"]) == int(r["N"])]
    h = [4.4 / int(r["M"]) for r in points]
    for key, label in (("err_max", "Максимальная"), ("err_l2", "Сеточная L²")):
        ax.loglog(h, [float(r[key]) for r in points], "o-", label=label)
    ax.set(xlabel="h", ylabel="Ошибка", xticks=h, xticklabels=[f"{v:.4f}" for v in h])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend()
    ax.grid(alpha=.22)
    fig.savefig(out / "grid_error.pdf")
    plt.close(fig)

    with tarfile.open(archive, "r:gz") as tar:
        prefix = "out_cuda_v1/checks" if "out_cuda_v1/checks/iterations.csv" in tar.getnames() else "checks"
        history = np.genfromtxt(tar.extractfile(f"{prefix}/iterations.csv"), delimiter=",", names=True)
        last = int(history["iter"][-1])
        require(np.array_equal(history["iter"], np.arange(last + 1)), "В истории пропущены итерации")
        with gzip.open(tar.extractfile(f"{prefix}/field_error_{last:05d}.csv.gz"), "rt") as file:
            final_error = np.loadtxt(file, delimiter=",")
        require(final_error.shape == (241, 361), "Неполное итоговое поле ошибки")
        require(math.isclose(np.max(np.abs(final_error)), history["err_max"][-1], rel_tol=1e-5),
                "Итоговое поле и история итераций расходятся")
        x, y = np.meshgrid(np.linspace(-2.2, 2.2, 241), np.linspace(-2, 2, 361), indexing="ij")
        inside = (x*x + y*y < 4) & (x*x + (np.abs(y)-2)**2 > 1)
        exact_u = (4 - x*x - y*y + np.exp(x)*np.cos(y)) / 4
        u = final_error + exact_u
        fine_x, fine_y = np.meshgrid(np.linspace(-2.2, 2.2, 441), np.linspace(-2, 2, 401))
        domain = (fine_x**2 + fine_y**2 < 4) & (fine_x**2 + (np.abs(fine_y)-2)**2 > 1)
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained")
        for ax, data, label, cmap in zip(axes, (u, np.abs(final_error)),
                                         ("Численное решение", "Абсолютная ошибка"), ("viridis", "magma")):
            mesh = ax.pcolormesh(x.T, y.T, np.ma.masked_where(inside.T == 0, data.T),
                                 cmap=cmap, rasterized=True, antialiased=False)
            ax.contour(fine_x, fine_y, domain, [.5], colors="#262626", linewidths=.8)
            ax.set(aspect="equal", xlim=(-2.2, 2.2), ylim=(-2, 2), xlabel="x", ylabel="y", title=label)
            fig.colorbar(mesh, ax=ax, shrink=.82)
        fig.savefig(out / "solution.pdf")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        for key, ax, label in (("residual", axes[0], "Невязка"), ("correction", axes[0], "Поправка"),
                               ("err_max", axes[1], "Максимальная"), ("err_l2", axes[1], "Сеточная L²")):
            data = history[key].copy()
            data[data <= 0] = np.nan
            ax.semilogy(history["iter"], data, label=label)
        for ax in axes:
            ax.set_xlabel("Итерация")
            ax.legend()
            ax.grid(alpha=.22)
        fig.savefig(out / "convergence.pdf")
        plt.close(fig)

        for kind in ("correction", "error"):
            fields = []
            for k in sorted(set(range(300, last, 300)) | {last}):
                member = f"{prefix}/field_{kind}_{k:05d}.csv.gz"
                with gzip.open(tar.extractfile(member), "rt") as file:
                    field = np.loadtxt(file, delimiter=",")
                require(field.shape == (241, 361), f"Неполное поле в {member}")
                fields.append((k, field))
            columns = min(4, len(fields))
            fig, axes = plt.subplots(math.ceil(len(fields)/columns), columns,
                                     figsize=(3.0 * columns, 2.6 * math.ceil(len(fields)/columns)),
                                     squeeze=False, layout="constrained")
            peaks = [float(np.max(np.abs(field))) for _, field in fields]
            scale = max(peaks) or 1.0
            positive_peaks = [v for v in peaks if v > 0]
            threshold = max(scale * 1e-6, min(positive_peaks, default=scale) / 4)
            color_norm = SymLogNorm(linthresh=threshold, vmin=-scale, vmax=scale)
            for ax, (k, field) in zip(axes.flat, fields):
                x, y = np.meshgrid(np.linspace(-2.2, 2.2, 241), np.linspace(-2, 2, 361), indexing="ij")
                domain = (x*x + y*y < 4) & (x*x + (np.abs(y)-2)**2 > 1)
                if kind == "error":
                    field = np.ma.masked_where(~domain, field)
                im = ax.imshow(field.T, extent=(-2.2, 2.2, -2, 2), origin="lower",
                               cmap="RdBu_r", norm=color_norm, interpolation="nearest")
                ax.contour(x, y, domain, [.5], colors="#202020", linewidths=.65)
                ax.set(title=f"k = {k}\nmax |f| = {np.max(np.abs(field)):.2e}", xlabel="x", ylabel="y")
            for ax in list(axes.flat)[len(fields):]:
                ax.set_visible(False)
            middle = math.sqrt(threshold * scale)
            ticks = [-scale, -middle, 0, middle, scale]
            fig.colorbar(im, ax=list(axes.flat), shrink=.82, ticks=ticks,
                         format=lambda value, _: "0" if value == 0 else f"{value:.1e}")
            fig.savefig(out / f"{kind}.pdf")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cpu-log", type=Path, action="append", default=[])
    parser.add_argument("--gpu-timing-log", type=Path)
    parser.add_argument("--distributed-logs", type=Path, nargs=3,
                        metavar=("SERIAL", "PARALLEL", "CPU_CHECKS"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "report_data")
    args = parser.parse_args()
    meta, checks, exact, runs = read_log(args.log, args.cpu_log, args.gpu_timing_log, args.distributed_logs or ())
    summary = summarize(runs, meta["expected"])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("runs", runs), ("summary", summary), ("checks", checks), ("error", exact)):
        write_csv(args.output / f"{name}.csv", rows)
    tables(args.output, meta, checks, exact, summary)
    if args.archive:
        figures(args.output, args.archive, summary, exact, meta["expected"])
    print(f"Задание {meta['job']}: {len(runs)} замеров, {len(checks)} проверок полей. {args.output}")


if __name__ == "__main__":
    main()
