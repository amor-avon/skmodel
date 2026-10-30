// Тесты решателя:  make test
//
// Собираются дважды — без OpenMP и с OpenMP — и проверяют:
//   1. геометрию области D;
//   2. вычисление доли площади ячейки внутри D;
//   3. симметрию и положительную определённость сеточного оператора A
//      (на этом держится метод сопряжённых градиентов);
//   4. что найденное w действительно решает разностную схему (малая невязка);
//   5. сходимость к ТОЧНОМУ решению тестовой задачи при измельчении сетки;
//   6. что в фиктивной области решение прижато к продолжению φ0;
//   7. (OpenMP) совпадение результатов на 1 и на 4 нитях;
//   8. монотонное убывание функционала J(w) = 0.5(Aw,w) - (B,w) по итерациям CG.

#include "poisson.h"
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

static int n_checks = 0, n_failed = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        ++n_checks;                                                   \
        if (cond) { std::printf("  ok    "); }                        \
        else      { std::printf("  FAIL  "); ++n_failed; }            \
        std::printf(__VA_ARGS__);                                     \
        std::printf("\n");                                            \
    } while (0)

// Псевдослучайные числа без <random> (C++98)
static double rnd() { return std::rand() / (double)RAND_MAX - 0.5; }

static void test_geometry() {
    std::printf("[1] геометрия области D\n");
    CHECK(in_domain(0.0, 0.0),   "(0, 0) в D");
    CHECK(in_domain(1.9, 0.0),   "(1.9, 0) в D");
    CHECK(in_domain(1.0, 1.5),   "(1, 1.5) в D");
    CHECK(!in_domain(0.0, 1.5),  "(0, 1.5) не в D — внутри верхнего выреза");
    CHECK(!in_domain(0.0, -1.5), "(0, -1.5) не в D — внутри нижнего выреза");
    CHECK(!in_domain(2.1, 0.0),  "(2.1, 0) не в D — вне большого круга");
    CHECK(!in_domain(0.0, 1.9),  "(0, 1.9) не в D");
}

static void test_cell_fraction() {
    std::printf("[2] доля площади ячейки в D\n");
    double f_in  = cell_fraction(0.0, 0.0, 0.1, 0.1);
    double f_out = cell_fraction(0.0, 1.5, 0.1, 0.1);
    double f_mid = cell_fraction(2.0, 0.0, 0.1, 0.1);
    CHECK(f_in == 1.0, "ячейка целиком внутри: %.3f == 1", f_in);
    CHECK(f_out == 0.0, "ячейка целиком снаружи: %.3f == 0", f_out);
    CHECK(f_mid > 0.3 && f_mid < 0.7, "ячейка на границе круга: 0.3 < %.3f < 0.7", f_mid);

    // Сумма долей по всем ячейкам * h1*h2 ≈ площадь D.
    // Площадь D = 4π - 2 * S(линзы пересечения кругов R=2 и r=1, d=2).
    // Для этих окружностей площадь линзы считаем по формуле сегментов.
    double R = 2.0, r = 1.0, d = 2.0;
    double a1 = std::acos((d * d + R * R - r * r) / (2 * d * R));
    double a2 = std::acos((d * d + r * r - R * R) / (2 * d * r));
    double lens = R * R * (a1 - std::sin(2 * a1) / 2) + r * r * (a2 - std::sin(2 * a2) / 2);
    double area_exact = 3.14159265358979323846 * R * R - 2 * lens;
    int M = 200, N = 200;
    double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N, area = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            area += cell_fraction(A1 + i * h1, A2 + j * h2, h1, h2) * h1 * h2;
    CHECK(std::fabs(area - area_exact) < 1e-3 * area_exact,
          "площадь D по ячейкам %.5f ≈ точной %.5f", area, area_exact);
}

static void test_operator() {
    std::printf("[3] оператор A: симметрия и положительная определённость\n");
    Solver s(40, 50, false);
    s.setup();
    double* u = new double[s.SIZE];
    double* v = new double[s.SIZE];
    double* Au = new double[s.SIZE];
    double* Av = new double[s.SIZE];
    std::srand(12345);
    for (size_t k = 0; k < s.SIZE; ++k) { u[k] = v[k] = Au[k] = Av[k] = 0.0; }
    for (int i = 1; i < s.M; ++i)          // на Γ нули — как у направлений спуска
        for (int j = 1; j < s.N; ++j) { u[s.idx(i, j)] = rnd(); v[s.idx(i, j)] = rnd(); }
    s.apply_A(u, Au);
    s.apply_A(v, Av);
    double Auv = s.dot(Au, v), uAv = s.dot(u, Av), Auu = s.dot(Au, u);
    double scale = std::fabs(Auv) + 1.0;
    CHECK(std::fabs(Auv - uAv) < 1e-10 * scale, "(Au, v) = (u, Av): %.10e vs %.10e", Auv, uAv);
    CHECK(Auu > 0, "(Au, u) = %.4e > 0", Auu);
    delete[] u; delete[] v; delete[] Au; delete[] Av;
}

static void test_residual() {
    std::printf("[4] найденное w решает разностную схему\n");
    Solver s(80, 80, false);
    s.setup();
    double diff;
    int it = s.solve(1e-10, &diff, NULL);
    // невязка B - A w, пересчитанная заново (а не взятая из CG)
    double* Aw = new double[s.SIZE];
    for (size_t k = 0; k < s.SIZE; ++k) Aw[k] = 0.0;
    s.apply_A(s.w, Aw);
    double res2 = 0.0, b2 = 0.0;
    for (int i = 1; i < s.M; ++i)
        for (int j = 1; j < s.N; ++j) {
            size_t k = s.idx(i, j);
            double rr = s.rhs[k] - Aw[k];
            // вклад граничных узлов уже сидит в Aw через w на Γ
            res2 += rr * rr;
            b2 += s.rhs[k] * s.rhs[k];
        }
    double rel = std::sqrt(res2 / b2);
    CHECK(it <= (s.M - 1) * (s.N - 1), "итераций %d не больше числа неизвестных", it);
    CHECK(rel < 1e-6, "относительная невязка ||B - Aw|| / ||B|| = %.2e < 1e-6", rel);
    delete[] Aw;
}

static void test_convergence() {
    std::printf("[5] сходимость к точному решению тестовой задачи\n");
    int sizes[] = {20, 40, 80, 160};
    double prev = -1.0;
    for (int q = 0; q < 4; ++q) {
        Solver s(sizes[q], sizes[q], true);
        s.setup();
        double diff, em, e2;
        s.solve(1e-9, &diff, NULL);
        s.error_vs_exact(&em, &e2);
        std::printf("        сетка %3dx%-3d  max-ошибка %.3e\n", sizes[q], sizes[q], em);
        if (prev > 0)
            CHECK(em < prev / 2.0, "ошибка уменьшилась больше чем вдвое: %.3e -> %.3e (в %.1f раза)",
                  prev, em, prev / em);
        prev = em;
    }
    CHECK(prev < 1e-3, "на сетке 160x160 max-ошибка %.2e < 1e-3", prev);
}

static void test_fictitious() {
    std::printf("[6] в фиктивной области решение прижато к φ0 = sin(x+y)\n");
    Solver s(200, 200, false);
    s.setup();
    double diff;
    s.solve(1e-8, &diff, NULL);
    // узел у угла прямоугольника — далеко от D
    int i = 5, j = 5;
    double e = std::fabs(s.w[s.idx(i, j)] - std::sin(s.x(i) + s.y(j)));
    CHECK(e < 1e-3, "|w - sin(x+y)| = %.2e в точке (%.2f, %.2f)", e, s.x(i), s.y(j));
}

static void test_functional() {
    std::printf("[8] функционал J(w) монотонно убывает по итерациям\n");
    Solver s(100, 150, true);
    s.setup();
    FILE* f = std::tmpfile();
    double diff;
    int it = s.solve(1e-10, &diff, f);
    std::rewind(f);
    char line[256];
    int n = 0, bad = 0;
    double prev = 0.0, Jv = 0.0;
    if (!std::fgets(line, sizeof line, f)) line[0] = 0;   // заголовок
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;                     // строки о перезапусках
        int k; double d1, d2, d3, d4;
        if (std::sscanf(line, "%d,%lf,%lf,%lf,%lf,%lf", &k, &d1, &d2, &d3, &d4, &Jv) != 6) continue;
        if (n > 0 && Jv > prev + 1e-13 * std::fabs(prev)) ++bad;
        prev = Jv; ++n;
    }
    std::fclose(f);
    CHECK(n == it, "в логе %d итераций из %d", n, it);
    CHECK(bad == 0, "J ни разу не вырос (нарушений: %d), J = %.6e", bad, Jv);
    CHECK(s.restarts == 0, "перезапусков CG: %d", s.restarts);
    // J(w) = -0.5 (B + r, w) должно совпасть с 0.5(Aw,w) - (B,w), посчитанным напрямую
    double* Aw = new double[s.SIZE];
    double* wi = new double[s.SIZE];
    for (size_t k = 0; k < s.SIZE; ++k) { Aw[k] = 0.0; wi[k] = 0.0; }
    for (int i = 1; i < s.M; ++i)
        for (int j = 1; j < s.N; ++j) wi[s.idx(i, j)] = s.w[s.idx(i, j)];
    s.apply_A(wi, Aw);                       // A на внутренних неизвестных (граница = 0)
    double Jd = 0.5 * s.dot(Aw, wi) - s.dot(s.Bv, wi);
    CHECK(std::fabs(Jd - s.J_last) < 1e-8 * std::fabs(Jd),
          "J через невязку %.10e = J напрямую %.10e", s.J_last, Jd);
    delete[] Aw; delete[] wi;
}

#ifdef _OPENMP
static void test_threads() {
    std::printf("[7] OpenMP: результат на 1 и на 4 нитях совпадает\n");
    omp_set_num_threads(1);
    Solver a(120, 150, false); a.setup();
    double d1; int it1 = a.solve(1e-8, &d1, NULL);
    omp_set_num_threads(4);
    Solver b(120, 150, false); b.setup();
    double d4; int it4 = b.solve(1e-8, &d4, NULL);
    double m = 0.0;
    for (size_t k = 0; k < a.SIZE; ++k) {
        double e = std::fabs(a.w[k] - b.w[k]);
        if (e > m) m = e;
    }
    CHECK(it1 == it4, "одинаковое число итераций: %d и %d", it1, it4);
    CHECK(m < 1e-9, "max |w(1 нить) - w(4 нити)| = %.2e < 1e-9", m);
}
#endif

int main() {
#ifdef _OPENMP
    std::printf("=== тесты (OpenMP, нитей по умолчанию: %d) ===\n", omp_get_max_threads());
#else
    std::printf("=== тесты (последовательная сборка) ===\n");
#endif
    test_geometry();
    test_cell_fraction();
    test_operator();
    test_residual();
    test_convergence();
    test_fictitious();
    test_functional();
#ifdef _OPENMP
    test_threads();
#endif
    std::printf("=== проверок: %d, провалено: %d ===\n", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
