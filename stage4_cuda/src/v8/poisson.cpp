// Реализация решателя (см. описание задачи и метода в poisson.h).
//
// Распараллеливание — OpenMP: все циклы по сетке делятся по строкам i между
// нитями (schedule(static)), скалярные произведения — через reduction.
// Без -fopenmp прагмы игнорируются, и получается последовательная версия.

#include "poisson.h"
#include <cstdlib>

double cell_fraction(double x, double y, double h1, double h2, int sub) {
#ifdef COURSE_FAST_GEOMETRY
    if (sub == 10) return classified_fraction(x, y, h1, h2);
#endif
    return sampled_fraction(x, y, h1, h2, sub);
}

Solver::Solver(int M_, int N_, bool test_) : M(M_), N(N_), test(test_) {
    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    double h = (h1 > h2) ? h1 : h2;
    eps = h * h;
    ih1 = 1.0 / (h1 * h1);
    ih2 = 1.0 / (h2 * h2);
    hh = h1 * h2;
    NY = N + 1;
    SIZE = size_t(M + 1) * NY;

    // Память выделяем без инициализации и заполняем параллельно тем же
    // разбиением по i, что и в вычислительных циклах (политика first touch:
    // страница размещается в памяти того сокета, чья нить первой в неё пишет).
    c = new double[SIZE];  rhs = new double[SIZE]; dg = new double[SIZE];
    w = new double[SIZE];  r = new double[SIZE];   z = new double[SIZE];
    p = new double[SIZE];  Ap = new double[SIZE];  Bv = new double[SIZE];
    J_last = 0.0; restarts = 0;
    dump_every = 0; dump_prefix = NULL;

    #pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i)
        for (int j = 0; j <= N; ++j) {
            size_t k = idx(i, j);
            c[k] = rhs[k] = w[k] = r[k] = z[k] = p[k] = Ap[k] = Bv[k] = 0.0;
            dg[k] = 1.0;
        }
    for (int j = 0; j <= N; ++j) {   // граничные строки i = 0 и i = M
        size_t k0 = idx(0, j), k1 = idx(M, j);
        c[k0] = rhs[k0] = w[k0] = r[k0] = z[k0] = p[k0] = Ap[k0] = Bv[k0] = 0.0; dg[k0] = 1.0;
        c[k1] = rhs[k1] = w[k1] = r[k1] = z[k1] = p[k1] = Ap[k1] = Bv[k1] = 0.0; dg[k1] = 1.0;
    }
}

Solver::~Solver() {
    delete[] c; delete[] rhs; delete[] dg; delete[] w;
    delete[] r; delete[] z; delete[] p; delete[] Ap; delete[] Bv;
}

void Solver::setup() {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i <= M; ++i) {
        double xi = x(i);
        for (int j = 0; j <= N; ++j) {
            double yj = y(j);
            size_t k = idx(i, j);
            if (i == 0 || i == M || j == 0 || j == N) {
                w[k] = phi0(xi, yj, test);           // условие Дирихле на Γ (13)
                continue;
            }
            double s = cell_fraction(xi, yj, h1, h2); // = S_ij / (h1 h2)
            c[k] = (1.0 - s) / eps;                   // среднее c по ячейке
            double F = s * 1.0;                       // среднее F по ячейке, f = 1
#ifdef COURSE_FAST_GEOMETRY
            rhs[k] = c[k] == 0.0 ? F : F + c[k] * phi0(xi, yj, test);
#else
            rhs[k] = F + c[k] * phi0(xi, yj, test);
#endif
            dg[k] = 2.0 * ih1 + 2.0 * ih2 + c[k];
        }
    }
}

void Solver::apply_A(const double* in, double* out) const {
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = idx(i, j);
            out[k] = -(in[k + NY] - 2.0 * in[k] + in[k - NY]) * ih1
                     -(in[k + 1] - 2.0 * in[k] + in[k - 1]) * ih2
                     + c[k] * in[k];
        }
}

double Solver::dot(const double* a, const double* b) const {
    double s = 0.0;
    #pragma omp parallel for schedule(static) reduction(+ : s)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = idx(i, j);
            s += a[k] * b[k];
        }
    return s * hh;
}

void Solver::error_vs_exact(double* err_max, double* err_l2) const {
    double em = 0.0, e2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+ : e2)
    for (int i = 1; i < M; ++i) {
        double em_loc = 0.0;
        for (int j = 1; j < N; ++j) {
            if (!in_domain(x(i), y(j))) continue;
            double e = std::fabs(w[idx(i, j)] - u_test(x(i), y(j)));
            if (e > em_loc) em_loc = e;
            e2 += e * e;
        }
        #pragma omp critical
        if (em_loc > em) em = em_loc;
    }
    *err_max = em;
    *err_l2 = std::sqrt(e2 * hh);
}

int Solver::solve(double delta, double* last_diff, FILE* log, int steps, Profile* profile) {
    PhaseTimer initial(profile, Initial);
    // --- Начальная невязка r = B - A w, z = D^{-1} r, p = z ---------------
    double zr = 0.0;
    #pragma omp parallel for schedule(static) reduction(+ : zr)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = idx(i, j);
            double Aw = -(w[k + NY] - 2.0 * w[k] + w[k - NY]) * ih1
                        -(w[k + 1] - 2.0 * w[k] + w[k - 1]) * ih2
                        + c[k] * w[k];
            r[k] = rhs[k] - Aw;
            Bv[k] = r[k];          // w^0 = 0 во внутренних узлах, поэтому r^0 = B
            z[k] = r[k] / dg[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    initial.stop();
    zr *= hh;

    // J(w^0) = -0.5 (B + r^0, w^0) = 0, так как w^0 = 0 во внутренних узлах
    double J_prev = 0.0;
    restarts = 0;

    if (log) std::fprintf(log, "iter,diff,residual,err_max,err_l2,J\n");

    const int max_iter = steps ? steps : (M - 1) * (N - 1);  // не больше числа неизвестных
    int iter;
    double diff = 0.0;
    for (iter = 1; iter <= max_iter; ++iter) {
        // Ap = A p и сразу скалярные произведения (Ap, p) и (p, p)
        PhaseTimer stencil(profile, Stencil);
        double pAp = 0.0, pp = 0.0;
        #pragma omp parallel for schedule(static) reduction(+ : pAp, pp)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = idx(i, j);
                double v = -(p[k + NY] - 2.0 * p[k] + p[k - NY]) * ih1
                           -(p[k + 1] - 2.0 * p[k] + p[k - 1]) * ih2
                           + c[k] * p[k];
                Ap[k] = v;
                pAp += v * p[k];
                pp += p[k] * p[k];
            }
        stencil.stop();
        if (steps && (!(pAp > 0.0) || !(zr > 0.0))) { --iter; break; }
        pAp *= hh;
        pp *= hh;

        double alpha = zr / pAp;
        diff = std::fabs(alpha) * std::sqrt(pp);   // ||w^{k+1} - w^k|| = |α| ||p||

        // w += α p, r -= α Ap, z = D^{-1} r, новое (z, r) и сумма для J
        PhaseTimer update(profile, Update);
        double zr_new = 0.0, jsum = 0.0;
        #pragma omp parallel for schedule(static) reduction(+ : zr_new, jsum)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = idx(i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / dg[k];
                zr_new += z[k] * r[k];
                jsum += (Bv[k] + r[k]) * w[k];
            }
        update.stop();
        zr_new *= hh;
        double J = -0.5 * jsum * hh;   // J(w) = 0.5(Aw,w) - (B,w) = -0.5(B + r, w)

        // Контроль монотонности: J должен убывать. Допуск — на ошибки округления
        // самой суммы. Если J вырос — откатываем шаг и перезапускаем CG.
        if (J > J_prev + 1e-13 * std::fabs(J_prev) && restarts < 10) {
            ++restarts;
            PhaseTimer restart(profile, Restart);
            double zr_r = 0.0;
            #pragma omp parallel for schedule(static) reduction(+ : zr_r)
            for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) {
                    size_t k = idx(i, j);
                    w[k] -= alpha * p[k];
                    r[k] += alpha * Ap[k];
                    z[k] = r[k] / dg[k];
                    p[k] = z[k];           // перезапуск: направление = D^{-1} r
                    zr_r += z[k] * r[k];
                }
            zr = zr_r * hh;
            if (log) std::fprintf(log, "# restart at iter %d: J grew from %.12e to %.12e\n",
                                  iter, J_prev, J);
            continue;
        }
        J_prev = J;
        J_last = J;

        if (log) {   // лог по итерациям — только по запросу, он замедляет расчёт
            double res = std::sqrt(dot(r, r));
            double em = -1.0, e2 = -1.0;
            if (test) error_vs_exact(&em, &e2);
            std::fprintf(log, "%d,%.6e,%.6e,%.6e,%.6e,%.12e\n", iter, diff, res, em, e2, J);
        }

        if (dump_every > 0 && (iter % dump_every == 0 || diff < delta))
            save_step(iter, alpha, diff);   // поле w^{k+1} - w^k (только по запросу)

        if ((!steps && diff < delta) || (steps && iter == steps)) break;  // условие остановки (16)

        PhaseTimer direction(profile, Direction);
        double beta = zr_new / zr;
        zr = zr_new;

        #pragma omp parallel for schedule(static)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = idx(i, j);
                p[k] = z[k] + beta * p[k];
            }
    }
    if (iter > max_iter) iter = max_iter;
    *last_diff = diff;
    return iter;
}

bool Solver::save(const char* file) const {
    FILE* f = std::fopen(file, "w");
    if (!f) return false;
    std::fprintf(f, "x,y,u,inD\n");
    for (int i = 0; i <= M; ++i)
        for (int j = 0; j <= N; ++j)
            std::fprintf(f, "%.6f,%.6f,%.10e,%d\n", x(i), y(j), w[idx(i, j)],
                         in_domain(x(i), y(j)) ? 1 : 0);
    std::fclose(f);
    return true;
}

bool Solver::save_step(int iter, double alpha, double diff) const {
    char name[512];
    snprintf(name, sizeof name, "%s_%05d.csv", dump_prefix ? dump_prefix : "step", iter);
    FILE* f = std::fopen(name, "w");
    if (!f) { std::perror(name); return false; }
    // Заголовок: размеры сетки, номер итерации, норма поправки
    std::fprintf(f, "# M=%d N=%d iter=%d diff=%.6e\n", M, N, iter, diff);
    for (int i = 0; i <= M; ++i) {
        for (int j = 0; j <= N; ++j) {
            bool inner = (i > 0 && i < M && j > 0 && j < N);
            std::fprintf(f, j ? ",%.4e" : "%.4e", inner ? alpha * p[idx(i, j)] : 0.0);
        }
        std::fputc('\n', f);
    }
    std::fclose(f);
    return true;
}
