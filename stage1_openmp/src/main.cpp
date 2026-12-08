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
    if (argc < 3) {
        std::fprintf(stderr,
            "usage: %s M N [delta] [-test] [-o solution.csv] [-log iters.csv] [-dump K prefix]\n", argv[0]);
        return 1;
    }
    const int M = std::atoi(argv[1]);
    const int N = std::atoi(argv[2]);
    double delta = 1e-6;
    bool test = false;
    const char* out_file = NULL;
    const char* log_file = NULL;
    int dump_every = 0;
    const char* dump_prefix = NULL;
    for (int k = 3; k < argc; ++k) {
        if (std::strcmp(argv[k], "-o") == 0 && k + 1 < argc) out_file = argv[++k];
        else if (std::strcmp(argv[k], "-log") == 0 && k + 1 < argc) log_file = argv[++k];
        else if (std::strcmp(argv[k], "-dump") == 0 && k + 2 < argc) {
            dump_every = std::atoi(argv[++k]);
            dump_prefix = argv[++k];
        }
        else if (std::strcmp(argv[k], "-test") == 0) test = true;
        else delta = std::atof(argv[k]);
    }
    if (M < 2 || N < 2 || !(delta > 0)) {
        std::fprintf(stderr, "bad arguments\n");
        return 1;
    }

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    FILE* log = NULL;
    if (log_file && !(log = std::fopen(log_file, "w"))) { std::perror(log_file); return 1; }

    double t0 = wall_time();
    Solver s(M, N, test);
    s.setup();
    s.dump_every = dump_every;
    s.dump_prefix = dump_prefix;
    double diff = 0.0;
    int iters = s.solve(delta, &diff, log);
    double t = wall_time() - t0;

    if (log) std::fclose(log);

    std::printf("RESULT M=%d N=%d threads=%d iters=%d time=%.4f diff=%.3e restarts=%d",
                M, N, threads, iters, t, diff, s.restarts);
    if (test) {
        double em, e2;
        s.error_vs_exact(&em, &e2);
        std::printf(" err_max=%.4e err_l2=%.4e", em, e2);
    }
    std::printf("\n");

    if (out_file && !s.save(out_file)) { std::perror(out_file); return 1; }
    return 0;
}
