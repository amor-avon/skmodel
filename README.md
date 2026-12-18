# Суперкомпьютерное моделирование и технологии — задание 1, вариант 17

Задача Дирихле для уравнения Пуассона $-\Delta u = 1$ в области
$D = \{x^2+y^2<4\}\cap\{x^2+(|y|-2)^2>1\}$, $u|_{\partial D} = \sin(x+y)$.
Метод фиктивных областей, 5-точечная разностная схема, метод сопряжённых градиентов
с диагональным предобуславливателем. Расчёты — на ПВС IBM Polus.

Романова Юлия Антоновна, группа 609.

[Итоговый отчёт по четырём этапам (PDF)](report/final_report.pdf).

## Этапы

| Этап | Папка | Содержание |
|---|---|---|
| 1 | [`stage1_openmp/`](stage1_openmp/) | последовательная и OpenMP-реализации v8, [отчёт](stage1_openmp/report/report.pdf) и [чистовой лог](stage1_openmp/logs/stage1_v8.1623972.out) |
| 2 | [`stage2_mpi/`](stage2_mpi/) | MPI-реализация, журнал запусков и [отчёт](stage2_mpi/report/report.pdf) |
| 3 | [`stage3_hybrid/`](stage3_hybrid/) | MPI + OpenMP, [таблица 3](stage3_hybrid/report/report_data/table3.csv) и [отчёт](stage3_hybrid/report/report.pdf) |
| 4 | [`stage4_cuda/`](stage4_cuda/) | MPI + CUDA, [таблица замеров](stage4_cuda/report/report_data/summary.csv), [отчёт](stage4_cuda/report/report.pdf), [журнал запусков](stage4_cuda/logs/) |

## Структура этапа

```
stage1_openmp/
├── src/      исходный код, Makefile, тесты
├── jobs/     задания LSF для Polus (по одному на итерацию работы)
├── logs/     вывод заданий LSF с Polus
└── report/   отчёт (PDF)
```

## Сборка и запуск (этап 1)

```bash
cd stage1_openmp/src
make                                   # poisson_seq (без OpenMP) и poisson_omp
make test                              # тесты в последовательной и OpenMP-сборке
OMP_NUM_THREADS=16 ./poisson_omp 800 1200
bsub < ../jobs/job_stage1_v8.lsf        # задание LSF запускается из src/
```

Параметры: `./poisson_omp M N [delta] [-test] [-o решение.csv] [-log итерации.csv]`
(`-test` — тестовая задача с известным точным решением, `-log` — история итераций CG).
