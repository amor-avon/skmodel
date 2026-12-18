// Задача 1, вариант 17 (курс «Суперкомпьютерное моделирование и технологии»).
//
// Задача Дирихле для уравнения Пуассона
//     -Δu = f(x,y) = 1,   (x,y) ∈ D,
//      u  = φ(x,y),       (x,y) ∈ ∂D,
// в области D = {x²+y² < 4} ∩ {x² + (|y|-2)² > 1}
// (круг радиуса 2 без двух кругов радиуса 1 с центрами (0, ±2)).
//
// Основная задача варианта:  φ = sin(x+y).
// Тестовая задача (режим -test): φ = u*, где
//     u*(x,y) = (4 - x² - y²)/4 + e^x cos(y) / 4,
// — точное решение того же уравнения -Δu = 1 (второе слагаемое гармоническое).
// В тестовом режиме можно честно считать ошибку приближённого решения.
//
// Метод фиктивных областей с продолжением по младшему коэффициенту:
// D вкладывается в прямоугольник Π, в нём решается
//     -Δv + c(x,y)(v - φ0) = F,   c = 0 в D, c = 1/ε вне D,   F = f в D, 0 вне D,
// ε = h², h = max(h1, h2); φ0 — гладкое продолжение граничной функции на Π
// (φ0 = sin(x+y) или φ0 = u* соответственно).
//
// Разностная схема (5-точечный шаблон) решается методом сопряжённых
// градиентов с диагональным предобуславливателем.

#ifndef POISSON_H
#define POISSON_H

#include <cmath>
#include <cstdio>
#include <cstddef>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/time.h>

#ifdef __CUDACC__
#define POISSON_HD __host__ __device__
#else
#define POISSON_HD
#endif

// ---------------------------------------------------------------------------
// Геометрия варианта 17
// ---------------------------------------------------------------------------

// Прямоугольник Π, содержащий замыкание D. По x область занимает [-2, 2],
// по y — [-7/4, 7/4] (точки пересечения большой окружности с малыми);
// берём небольшой запас, чтобы замыкание D лежало строго внутри Π.
const double A1 = -2.2, B1 = 2.2;
const double A2 = -2.0, B2 = 2.0;

// Принадлежит ли точка области D.
POISSON_HD inline bool in_domain(double x, double y) {
    double ay = ::fabs(y) - 2.0;
    return (x * x + y * y < 4.0) && (x * x + ay * ay > 1.0);
}

// Точное решение тестовой задачи: -Δu* = 1 во всей плоскости.
POISSON_HD inline double u_test(double x, double y) {
    return (4.0 - x * x - y * y) / 4.0 + ::exp(x) * ::cos(y) / 4.0;
}

// Продолжение граничной функции на весь прямоугольник Π.
POISSON_HD inline double phi0(double x, double y, bool test) {
    return test ? u_test(x, y) : ::sin(x + y);
}

// Доля площади ячейки [x-h1/2, x+h1/2] × [y-h2/2, y+h2/2], лежащая в D.
// Оцениваем по подсетке sub×sub центров подъячеек (интегралы (11) по условию
// разрешено вычислять приближённо).
POISSON_HD inline double sampled_fraction(double x, double y, double h1, double h2, int sub) {
    int inside = 0;
    for (int a = 0; a < sub; ++a) {
        const double xs = x - 0.5 * h1 + (a + 0.5) * h1 / sub;
        for (int b = 0; b < sub; ++b) {
            const double ys = y - 0.5 * h2 + (b + 0.5) * h2 / sub;
            if (in_domain(xs, ys)) ++inside;
        }
    }
    return double(inside) / (sub * sub);
}

// Точные нижняя и верхняя оценки расстояния от центра окружности
// до точек прямоугольника. Вблизи границы остаётся квадратура 10×10.
POISSON_HD inline double distance_axis(double offset, double half, bool lower) {
    const double d = ::fabs(offset) + (lower ? -half : half);
    return d > 0 ? d * d : 0.0;
}

POISSON_HD inline double classified_fraction(double x, double y, double hx, double hy) {
    const double ax = 0.5 * hx, ay = 0.5 * hy, margin = 1e-12;
    const double x_min = distance_axis(x, ax, true), x_max = distance_axis(x, ax, false);
    if (x_min + distance_axis(y, ay, true) > 4.0 + margin ||
        x_max + distance_axis(y - 2.0, ay, false) < 1.0 - margin ||
        x_max + distance_axis(y + 2.0, ay, false) < 1.0 - margin)
        return 0.0;
    if (x_max + distance_axis(y, ay, false) < 4.0 - margin &&
        x_min + distance_axis(y - 2.0, ay, true) > 1.0 + margin &&
        x_min + distance_axis(y + 2.0, ay, true) > 1.0 + margin)
        return 1.0;
    return sampled_fraction(x, y, hx, hy, 10);
}

double cell_fraction(double x, double y, double h1, double h2, int sub = 10);

struct AxisBlock {
    int first;
    int owned;
};

inline AxisBlock split_axis(int steps, int parts, int coord) {
    const int base = steps / parts, extra = steps % parts;
    const int cells = base + (coord < extra);
    // Оба конца принадлежат геометрическому блоку. Общий узел хранит
    // процесс справа, поэтому только последний блок хранит свой правый конец.
    AxisBlock block = {coord * base + std::min(coord, extra), cells + (coord == parts - 1)};
    return block;
}

inline bool choose_dims(int m, int n, int ranks, int dims[2]) {
    double best_cut = std::numeric_limits<double>::max();
    for (int px = 1; px <= std::min(m, ranks); ++px) {
        if (ranks % px != 0) continue;
        const int py = ranks / px;
        if (py > n) continue;
        const int min_x = m / px + 1, max_x = min_x + (m % px != 0);
        const int min_y = n / py + 1, max_y = min_y + (n % py != 0);
        if (max_x > 2.0 * min_y || max_y > 2.0 * min_x) continue;
        const double cut = double(px - 1) * (n + 1) + double(py - 1) * (m + 1);
        if (cut < best_cut) {
            dims[0] = px;
            dims[1] = py;
            best_cut = cut;
        }
    }
    return best_cut < std::numeric_limits<double>::max();
}

struct RunOptions {
    int m, n, dump_every, steps;
    double delta;
    bool test, profile;
    const char* output;
    const char* log_path;
    const char* dump_prefix;
};

inline int read_count(const char* input, int minimum) {
    char* end = 0;
    errno = 0;
    const long value = std::strtol(input, &end, 10);
    if (errno != 0 || end == input || *end != '\0' || value < minimum || value > INT_MAX - 2)
        return 0;
    return int(value);
}

inline bool read_options(int argc, char** argv, RunOptions& options) {
    if (argc < 3) return false;
    options.m = read_count(argv[1], 2);
    options.n = read_count(argv[2], 2);
    if (options.m == 0 || options.n == 0 || (options.m + 1.0) * (options.n + 1.0) > INT_MAX)
        return false;
    options.delta = 1e-6;
    options.test = false;
    options.output = 0;
    options.log_path = 0;
    options.dump_prefix = 0;
    options.dump_every = 0;
    options.steps = 0;
    options.profile = false;
    bool delta_read = false;
    for (int k = 3; k < argc; ++k) {
        if (std::strcmp(argv[k], "-test") == 0) {
            options.test = true;
        } else if (std::strcmp(argv[k], "-o") == 0 && k + 1 < argc) {
            options.output = argv[++k];
        } else if (std::strcmp(argv[k], "-log") == 0 && k + 1 < argc) {
            options.log_path = argv[++k];
        } else if (std::strcmp(argv[k], "-dump") == 0 && k + 2 < argc) {
            options.dump_every = read_count(argv[++k], 1);
            if (options.dump_every == 0) return false;
            options.dump_prefix = argv[++k];
        } else if (std::strcmp(argv[k], "-steps") == 0 && k + 1 < argc) {
            options.steps = read_count(argv[++k], 1);
            if (!options.steps || options.steps > (options.m - 1) * (options.n - 1)) return false;
        } else if (std::strcmp(argv[k], "-profile") == 0) {
            options.profile = true;
        } else if (!delta_read) {
            char* end = 0;
            errno = 0;
            options.delta = std::strtod(argv[k], &end);
            if (errno != 0 || end == argv[k] || *end != '\0' ||
                !(options.delta > 0 && options.delta <= std::numeric_limits<double>::max()))
                return false;
            delta_read = true;
        } else {
            return false;
        }
    }
    return true;
}

struct SolveResult {
    int iterations, restarts;
    double diff, functional;
    bool converged, output_ok;
};

enum Phase {
    Allocate, Setup, Initial, Stencil, Update, Direction, Restart, Pack,
    Halo, Collective, HostToDevice, DeviceToHost, Finish, PhaseCount
};

inline double profile_now() {
    timeval stamp;
    gettimeofday(&stamp, 0);
    return stamp.tv_sec + 1e-6 * stamp.tv_usec;
}

struct Profile {
    double seconds[PhaseCount];
    Profile() : seconds() {}

    void print(const char* build) const {
        const char* names[PhaseCount] = {
            "allocate", "setup", "initial", "stencil", "update", "direction", "restart",
            "pack", "mpi_halo", "mpi_reduce", "h2d", "d2h", "finish"
        };
        std::printf("PROFILE build=%s", build);
        for (int i = 0; i < PhaseCount; ++i) std::printf(" %s=%.8f", names[i], seconds[i]);
        std::putchar('\n');
    }
};

struct PhaseTimer {
    Profile* profile;
    Phase phase;
    double begin;
    PhaseTimer(Profile* profile_, Phase phase_)
        : profile(profile_), phase(phase_), begin(profile ? profile_now() : 0.0) {}
    ~PhaseTimer() { stop(); }
    void stop() {
        if (profile) profile->seconds[phase] += profile_now() - begin;
        profile = 0;
    }
};

// ---------------------------------------------------------------------------
// Решатель
// ---------------------------------------------------------------------------

struct Solver {
    // Параметры сетки
    int M, N;            // число шагов по x и по y
    double h1, h2;       // шаги
    double eps;          // константа метода фиктивных областей, ε = h²
    double ih1, ih2;     // 1/h1², 1/h2²
    double hh;           // h1*h2 — вес в скалярном произведении (8)
    int NY;              // длина строки массива (N+1)
    size_t SIZE;         // (M+1)(N+1)
    bool test;           // тестовая задача с точным решением

    // Сеточные функции, индекс k = i*(N+1) + j; i — по x, j — по y
    double *c, *rhs, *dg, *w, *r, *z, *p, *Ap;
    double *Bv;          // правая часть системы B (с учётом граничных значений) = r^0

    // Контроль монотонности функционала J(w) = 0.5(Aw,w) - (B,w) (п. 5 задания)
    double J_last;       // значение J на последней итерации
    int restarts;        // сколько раз CG перезапускался из-за роста J

    // Выгрузка поля поправки w^{k+1} - w^k = α_k p^k каждые dump_every итераций
    // (и на последней итерации) в файлы <dump_prefix>_<k>.csv; 0 — не выгружать
    int dump_every;
    const char* dump_prefix;

    Solver(int M, int N, bool test);
    ~Solver();

    size_t idx(int i, int j) const { return size_t(i) * NY + j; }
    double x(int i) const { return A1 + i * h1; }
    double y(int j) const { return A2 + j * h2; }

    // Коэффициенты c_ij, правая часть, диагональ предобуславливателя,
    // граничные значения w на Γ.
    void setup();

    // out = A in во внутренних узлах (на Γ значения in не участвуют в A,
    // если там нули; для w граничные значения учитываются как известные).
    void apply_A(const double* in, double* out) const;

    // Скалярное произведение (8) по внутренним узлам.
    double dot(const double* a, const double* b) const;

    // Метод сопряжённых градиентов. Возвращает число итераций.
    // На каждой итерации контролируется монотонное убывание функционала
    // J(w) = -0.5 (B + r, w); если J вырос, последний шаг откатывается и
    // метод перезапускается с текущего приближения (не более 10 раз).
    // last_diff — норма последней поправки ||w^{k+1} - w^k||.
    // log (если не NULL) — CSV: iter, diff, residual, err_max, err_l2, J
    // (ошибки — только в тестовом режиме, иначе -1).
    int solve(double delta, double* last_diff, FILE* log, int steps = 0, Profile* profile = 0);

    // Ошибка относительно точного решения в узлах, лежащих в D
    // (только для тестовой задачи): max-норма и сеточная L2-норма.
    void error_vs_exact(double* err_max, double* err_l2) const;

    // Сохранить решение в CSV: x, y, u, inD
    bool save(const char* file) const;

    // Сохранить поле поправки α p (все узлы, строка = фиксированное i) в CSV
    bool save_step(int iter, double alpha, double diff) const;
};

#endif
