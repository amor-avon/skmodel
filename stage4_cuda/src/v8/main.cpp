// Точка входа.
//
// Запуск:
//   ./poisson_omp M N [delta] [-test] [-o решение.csv] [-log итерации.csv]
//
//   M N        — число шагов сетки по x и по y
//   delta      — точность остановки ||w^{k+1} - w^k|| < delta (по умолчанию 1e-6)
//   -test      — тестовая задача с известным точным решением (см. poisson.h)
//   -o file    — сохранить решение (x, y, u, inD) для рисунка
//   -log file  — сохранить историю итераций (поправка, невязка, ошибка)
//   -dump K prefix — каждые K итераций (и на последней) сохранять поле
//                поправки w^{k+1} - w^k в prefix_<k>.csv
//
// Печатает одну строку RESULT ... для таблиц.

#include "poisson.h"
#include <cstdlib>
#include <cstring>
#include <sys/time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double wall_time() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
#endif
}

int main(int argc, char** argv) {
    RunOptions options;
    if (!read_options(argc, argv, options)) {
        std::fprintf(stderr,
            "usage: %s M N [delta] [-test] [-o solution.csv] [-log iters.csv] [-dump K prefix]"
            " [-steps K] [-profile]\n", argv[0]);
        return 1;
    }

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    FILE* log = NULL;
    if (options.log_path && !(log = std::fopen(options.log_path, "w"))) {
        std::perror(options.log_path);
        return 1;
    }

    Profile phases;
    Profile* profile = options.profile ? &phases : 0;
    const double t0 = wall_time();
    double diff = 0.0, elapsed = 0.0, em = 0.0, e2 = 0.0, functional = 0.0;
    int iters = 0, restarts = 0;
    bool saved = true;
    double finish = 0.0;
    {
        PhaseTimer allocation(profile, Allocate);
        Solver s(options.m, options.n, options.test);
        allocation.stop();
        PhaseTimer setup(profile, Setup);
        s.setup();
        setup.stop();
        s.dump_every = options.dump_every;
        s.dump_prefix = options.dump_prefix;
        iters = s.solve(options.delta, &diff, log, options.steps, profile);
        elapsed = wall_time() - t0;
        restarts = s.restarts;
        functional = s.J_last;
        if (options.test) s.error_vs_exact(&em, &e2);
        if (options.output) saved = s.save(options.output);
        if (profile) finish = profile_now();
    }
    if (profile) {
        phases.seconds[Finish] = profile_now() - finish;
        elapsed += phases.seconds[Finish];
    }
    if (log && std::fclose(log) != 0) return 1;
    if (!saved) { std::perror(options.output); return 1; }
    if (options.steps && (iters != options.steps || !(std::fabs(diff) <= std::numeric_limits<double>::max()))) return 1;

    std::printf("RESULT M=%d N=%d threads=%d iters=%d time=%.6f diff=%.6e restarts=%d",
                options.m, options.n, threads, iters, elapsed, diff, restarts);
    if (options.steps) std::printf(" steps=%d J=%.12e", options.steps, functional);
    if (options.test) std::printf(" err_max=%.4e err_l2=%.4e", em, e2);
    std::putchar('\n');
#ifdef _OPENMP
    if (profile) phases.print("omp");
#else
    if (profile) phases.print("seq");
#endif
    return 0;
}
