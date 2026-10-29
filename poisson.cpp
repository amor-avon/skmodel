// Задача 1, вариант 17 (курс «Суперкомпьютерное моделирование и технологии»).
//
// Решаем задачу Дирихле для уравнения Пуассона
//     -Δu = f(x,y) = 1,      (x,y) ∈ D,
//      u  = φ(x,y) = sin(x+y), (x,y) ∈ ∂D,
// в области D = {x²+y² < 4} ∩ {x² + (|y|-2)² > 1}
// (круг радиуса 2 без двух кругов радиуса 1 с центрами (0, ±2)).
//
// Метод фиктивных областей с продолжением по младшему коэффициенту:
// D вкладывается в прямоугольник Π, в нём решается
//     -Δv + c(x,y)(v - φ0) = F,  c = 0 в D, c = 1/ε вне D,  F = f в D, 0 вне D,
// с ε = h², h = max(h1, h2). В качестве φ0 берём sin(x+y) — гладкое
// продолжение граничной функции на весь прямоугольник.
//
// Разностная схема (5-точечный шаблон) решается методом сопряжённых
// градиентов с диагональным предобуславливателем.
//
// Один и тот же исходник собирается в две программы:
//   без -fopenmp  -> последовательная версия (прагмы игнорируются);
//   с   -fopenmp  -> OpenMP-версия.
//
// Запуск:  ./poisson M N [delta] [-o файл_решения.csv]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------------------
// Геометрия варианта 17
// ---------------------------------------------------------------------------

// Прямоугольник Π, содержащий замыкание D.
// По x область занимает [-2, 2], по y — [-1.75, 1.75]
// (точки пересечения большой окружности с малыми: y = ±7/4).
// Берём небольшой запас, чтобы замыкание D лежало строго внутри Π.
static const double A1 = -2.2, B1 = 2.2;
static const double A2 = -2.0, B2 = 2.0;

// Принадлежит ли точка области D.
static inline bool in_domain(double x, double y) {
    double ay = std::fabs(y) - 2.0;
    return (x * x + y * y < 4.0) && (x * x + ay * ay > 1.0);
}

static inline double phi0(double x, double y) { return std::sin(x + y); }

// Сколько точек по каждой оси берём внутри ячейки при оценке площади.
static const int SUB = 10;

// Доля площади ячейки [x-h1/2, x+h1/2] × [y-h2/2, y+h2/2], лежащая в D.
// Площадь оцениваем по равномерной подсетке SUB×SUB центров подъячеек —
// условие задания разрешает вычислять интегралы приближённо.
static double cell_fraction(double x, double y, double h1, double h2) {
    int inside = 0;
    for (int a = 0; a < SUB; ++a) {
        double xs = x - 0.5 * h1 + (a + 0.5) * h1 / SUB;
        for (int b = 0; b < SUB; ++b) {
            double ys = y - 0.5 * h2 + (b + 0.5) * h2 / SUB;
            if (in_domain(xs, ys)) ++inside;
        }
    }
    return double(inside) / (SUB * SUB);
}

static double wall_time() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
#endif
}

// ---------------------------------------------------------------------------
// Основная программа
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s M N [delta] [-o solution.csv]\n", argv[0]);
        return 1;
    }
    const int M = std::atoi(argv[1]);
    const int N = std::atoi(argv[2]);
    double delta = 1e-6;
    const char* out_file = NULL;
    for (int k = 3; k < argc; ++k) {
        if (std::strcmp(argv[k], "-o") == 0 && k + 1 < argc) out_file = argv[++k];
        else delta = std::atof(argv[k]);
    }

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N;
    const double h = (h1 > h2) ? h1 : h2;
    const double eps = h * h;               // константа метода фиктивных областей
    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2);
    const double hh = h1 * h2;              // вес в скалярном произведении (8)
    const int NY = N + 1;                   // длина строки массива
    const size_t SIZE = size_t(M + 1) * NY;
#define IDX(i, j) (size_t(i) * NY + (j))

    double t_start = wall_time();

    // Сеточные функции. Индекс i — по x (0..M), j — по y (0..N).
    //
    // Версия 2: память выделяем БЕЗ инициализации (new[]) и заполняем нулями
    // параллельно, тем же разбиением по i, что и в вычислительных циклах.
    // Причина — политика first touch в Linux: страница памяти физически
    // размещается в NUMA-узле того сокета, чья нить первой в неё записала.
    // В версии 1 std::vector обнулял всё из главной нити, и все массивы
    // оказывались в памяти одного сокета; нити второго сокета ходили в
    // «чужую» память, и ускорение упиралось в потолок после 8–10 нитей.
    double* c   = new double[SIZE];  // коэффициент c_ij
    double* rhs = new double[SIZE];  // правая часть F_ij + c_ij * φ0(x_i, y_j)
    double* dg  = new double[SIZE];  // диагональ предобуславливателя
    double* w   = new double[SIZE];  // решение
    double* r   = new double[SIZE];  // невязка
    double* z   = new double[SIZE];  // предобусловленная невязка D^{-1} r
    double* p   = new double[SIZE];  // направление спуска (на Γ всегда 0)
    double* Ap  = new double[SIZE];  // A p

    // Первое касание: внутренние строки — тем же циклом, что и в CG
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i)
        for (int j = 0; j <= N; ++j) {
            size_t k = IDX(i, j);
            c[k] = rhs[k] = w[k] = r[k] = z[k] = p[k] = Ap[k] = 0.0;
            dg[k] = 1.0;
        }
    // Граничные строки i = 0 и i = M
    for (int j = 0; j <= N; ++j) {
        size_t k0 = IDX(0, j), k1 = IDX(M, j);
        c[k0] = rhs[k0] = w[k0] = r[k0] = z[k0] = p[k0] = Ap[k0] = 0.0; dg[k0] = 1.0;
        c[k1] = rhs[k1] = w[k1] = r[k1] = z[k1] = p[k1] = Ap[k1] = 0.0; dg[k1] = 1.0;
    }

    // --- 1. Коэффициенты схемы и граничные значения -----------------------
    #pragma omp parallel for schedule(static)
    for (int i = 0; i <= M; ++i) {
        double x = A1 + i * h1;
        for (int j = 0; j <= N; ++j) {
            double y = A2 + j * h2;
            size_t k = IDX(i, j);
            if (i == 0 || i == M || j == 0 || j == N) {
                w[k] = phi0(x, y);      // условие Дирихле на границе Π (13)
                continue;
            }
            double s = cell_fraction(x, y, h1, h2);  // = S_ij / (h1 h2)
            c[k] = (1.0 - s) / eps;                  // среднее c по ячейке
            double F = s * 1.0;                      // среднее F по ячейке, f = 1
            rhs[k] = F + c[k] * phi0(x, y);
            dg[k] = 2.0 * ih1 + 2.0 * ih2 + c[k];
        }
    }

    // --- 2. Начальная невязка r = B - A w, z = D^{-1} r, p = z -------------
    double zr = 0.0;
    #pragma omp parallel for schedule(static) reduction(+ : zr)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = IDX(i, j);
            double Aw = -(w[k + NY] - 2.0 * w[k] + w[k - NY]) * ih1
                        -(w[k + 1] - 2.0 * w[k] + w[k - 1]) * ih2
                        + c[k] * w[k];
            r[k] = rhs[k] - Aw;
            z[k] = r[k] / dg[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    zr *= hh;

    // --- 3. Итерации метода сопряжённых градиентов -------------------------
    const int max_iter = (M - 1) * (N - 1);  // больше числа неизвестных не нужно
    int iter = 0;
    double diff = 0.0;
    for (iter = 1; iter <= max_iter; ++iter) {
        // Ap = A p и сразу скалярные произведения (Ap, p) и (p, p)
        double pAp = 0.0, pp = 0.0;
        #pragma omp parallel for schedule(static) reduction(+ : pAp, pp)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = IDX(i, j);
                double v = -(p[k + NY] - 2.0 * p[k] + p[k - NY]) * ih1
                           -(p[k + 1] - 2.0 * p[k] + p[k - 1]) * ih2
                           + c[k] * p[k];
                Ap[k] = v;
                pAp += v * p[k];
                pp += p[k] * p[k];
            }
        pAp *= hh;
        pp *= hh;

        double alpha = zr / pAp;

        // w^{k+1} - w^k = alpha p, поэтому норма разности считается без лишнего прохода
        diff = std::fabs(alpha) * std::sqrt(pp);

        // w += alpha p, r -= alpha Ap, z = D^{-1} r, новое (z, r)
        double zr_new = 0.0;
        #pragma omp parallel for schedule(static) reduction(+ : zr_new)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = IDX(i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / dg[k];
                zr_new += z[k] * r[k];
            }
        zr_new *= hh;

        if (diff < delta) break;  // условие остановки (16)

        double beta = zr_new / zr;
        zr = zr_new;

        #pragma omp parallel for schedule(static)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = IDX(i, j);
                p[k] = z[k] + beta * p[k];
            }
    }

    double t_total = wall_time() - t_start;

    // Машиночитаемая строка для таблиц: M N threads iterations time
    std::printf("RESULT M=%d N=%d threads=%d iters=%d time=%.4f diff=%.3e\n",
                M, N, threads, iter, t_total, diff);

    // --- 4. Сохранение решения (точки внутри D) для рисунка ---------------
    if (out_file) {
        FILE* f = std::fopen(out_file, "w");
        if (!f) { std::perror(out_file); return 1; }
        std::fprintf(f, "x,y,u,inD\n");
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j) {
                double x = A1 + i * h1, y = A2 + j * h2;
                std::fprintf(f, "%.6f,%.6f,%.10e,%d\n", x, y, w[IDX(i, j)],
                             in_domain(x, y) ? 1 : 0);
            }
        std::fclose(f);
    }
    delete[] c; delete[] rhs; delete[] dg; delete[] w;
    delete[] r; delete[] z; delete[] p; delete[] Ap;
    return 0;
}
