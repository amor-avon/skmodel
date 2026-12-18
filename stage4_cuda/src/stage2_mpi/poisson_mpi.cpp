#include "poisson.h"

#include <mpi.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

class DistributedSolver {
public:
    DistributedSolver(const RunOptions& options, int ranks, int dims[2], Profile* profile)
        : options_(options), ranks_(ranks), profile_(profile),
          hx_((B1 - A1) / options.m), hy_((B2 - A2) / options.n),
          ihx_(1.0 / (hx_ * hx_)), ihy_(1.0 / (hy_ * hy_)), area_(hx_ * hy_) {
        dims_[0] = dims[0];
        dims_[1] = dims[1];
        int periods[2] = {0, 0}, coord[2];
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims_, periods, 0, &cart_);
        MPI_Comm_rank(cart_, &rank_);
        MPI_Cart_coords(cart_, rank_, 2, coord);
        x_ = split_axis(options.m, dims_[0], coord[0]);
        y_ = split_axis(options.n, dims_[1], coord[1]);
        MPI_Cart_shift(cart_, 0, 1, &left_, &right_);
        MPI_Cart_shift(cart_, 1, 1, &bottom_, &top_);
        stride_ = y_.owned + 2;
        const size_t size = size_t(x_.owned + 2) * stride_;
        c_.resize(size);
        diagonal_.resize(size);
        rhs_.resize(size);
        w_.resize(size);
        r_.resize(size);
        z_.resize(size);
        p_.resize(size);
        ap_.resize(size);
        if (options.test && (options.log_path || options.dump_every)) {
            exact_.resize(size);
            inside_.resize(size);
        }
        i_begin_ = (x_.first == 0) ? 2 : 1;
        j_begin_ = (y_.first == 0) ? 2 : 1;
        i_end_ = x_.owned + (x_.first + x_.owned <= options.m);
        j_end_ = y_.owned + (y_.first + y_.owned <= options.n);
        MPI_Type_vector(x_.owned, 1, stride_, MPI_DOUBLE, &column_);
        MPI_Type_commit(&column_);
    }

    ~DistributedSolver() {
        MPI_Type_free(&column_);
        MPI_Comm_free(&cart_);
    }

    void setup() {
        const double h = std::max(hx_, hy_), eps = h * h;
        #pragma omp parallel for schedule(static)
        for (int i = 1; i <= x_.owned; ++i) {
            const int global_i = x_.first + i - 1;
            const double x = A1 + global_i * hx_;
            for (int j = 1; j <= y_.owned; ++j) {
                const int global_j = y_.first + j - 1;
                const double y = A2 + global_j * hy_;
                const size_t k = index(i, j);
#ifdef COURSE_FAST_GEOMETRY
                const bool boundary_node = global_i == 0 || global_i == options_.m ||
                                           global_j == 0 || global_j == options_.n;
                const double fraction = boundary_node ? 0.0 : cell_fraction(x, y, hx_, hy_);
                const double boundary = fraction < 1.0 || !exact_.empty() ? phi0(x, y, options_.test) : 0.0;
#else
                const double boundary = phi0(x, y, options_.test);
#endif
                if (!exact_.empty() && in_domain(x, y)) {
                    exact_[k] = boundary;
                    inside_[k] = 1;
                }
                if (global_i == 0 || global_i == options_.m || global_j == 0 || global_j == options_.n) {
                    w_[k] = boundary;
                } else {
#ifndef COURSE_FAST_GEOMETRY
                    const double fraction = cell_fraction(x, y, hx_, hy_);
#endif
                    c_[k] = (1.0 - fraction) / eps;
                    diagonal_[k] = 2.0 * ihx_ + 2.0 * ihy_ + c_[k];
                    rhs_[k] = fraction + c_[k] * boundary;
                }
            }
        }
    }

    SolveResult solve(FILE* trace) {
        exchange(w_);
        PhaseTimer initial(profile_, Initial);
        double zr = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:zr)
        for (int i = i_begin_; i < i_end_; ++i) {
            for (int j = j_begin_; j < j_end_; ++j) {
                const size_t k = index(i, j);
                r_[k] = rhs_[k] - apply_at(w_, k);
                rhs_[k] = r_[k];  // B с учётом границы: w^0 = 0 во внутренних узлах.
                z_[k] = p_[k] = r_[k] / diagonal_[k];
                zr += z_[k] * r_[k];
            }
        }
        initial.stop();
        sum(&zr, 1);
        zr *= area_;
        SolveResult result = {0, 0, 0.0, 0.0, zr == 0.0, true};
        if (options_.log_path) log_iteration(trace, result, false);
        if (result.converged && options_.dump_every) result.output_ok = save_step(0, 0.0);
        const int max_steps = options_.steps ? options_.steps : (options_.m - 1) * (options_.n - 1);
        for (int step = 1; step <= max_steps && !result.converged && result.output_ok; ++step) {
            exchange(p_);
            PhaseTimer stencil(profile_, Stencil);
            double ap_dot_p = 0.0, p_squared = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:ap_dot_p,p_squared)
            for (int i = i_begin_; i < i_end_; ++i) {
                for (int j = j_begin_; j < j_end_; ++j) {
                    const size_t k = index(i, j);
                    ap_[k] = apply_at(p_, k);
                    ap_dot_p += p_[k] * ap_[k];
                    p_squared += p_[k] * p_[k];
                }
            }
            stencil.stop();
            double products[2] = {ap_dot_p, p_squared};
            sum(products, 2);
            if (!(products[0] > 0.0) || !(zr > 0.0)) break;
            const double alpha = zr / (products[0] * area_);
            result.diff = std::fabs(alpha) * std::sqrt(products[1] * area_);
            result.iterations = step;

            PhaseTimer updates(profile_, Update);
            double z_dot_r = 0.0, functional_sum = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:z_dot_r,functional_sum)
            for (int i = i_begin_; i < i_end_; ++i) {
                for (int j = j_begin_; j < j_end_; ++j) {
                    const size_t k = index(i, j);
                    w_[k] += alpha * p_[k];
                    r_[k] -= alpha * ap_[k];
                    z_[k] = r_[k] / diagonal_[k];
                    z_dot_r += z_[k] * r_[k];
                    functional_sum += (rhs_[k] + r_[k]) * w_[k];
                }
            }
            updates.stop();
            double update[2] = {z_dot_r, functional_sum};
            sum(update, 2);
            const double next_zr = update[0] * area_;
            const double functional = -0.5 * update[1] * area_;
            const bool rejected = functional > result.functional + 1e-13 * std::fabs(result.functional)
                                  && result.restarts < 10;
            if (rejected) {
                ++result.restarts;
                zr = restart(alpha);
            } else {
                result.functional = functional;
                result.converged = !options_.steps && (result.diff < options_.delta || next_zr == 0.0);
            }
            if (options_.log_path) log_iteration(trace, result, rejected);
            if (options_.dump_every && (step % options_.dump_every == 0 || result.converged)) {
                result.output_ok = save_step(step, rejected ? 0.0 : alpha);
                if (!result.output_ok) break;
            }
            if (rejected) {
                continue;
            }
            if (result.converged || (options_.steps && step == max_steps)) break;

            PhaseTimer direction(profile_, Direction);
            const double beta = next_zr / zr;
            zr = next_zr;
            #pragma omp parallel for schedule(static)
            for (int i = i_begin_; i < i_end_; ++i)
                for (int j = j_begin_; j < j_end_; ++j) {
                    const size_t k = index(i, j);
                    p_[k] = z_[k] + beta * p_[k];
                }
        }
        return result;
    }

    void error(double& maximum, double& l2) const {
        double local_max = 0.0, squares = 0.0;
        const bool cached = !exact_.empty();
        #pragma omp parallel for schedule(static) reduction(max:local_max) reduction(+:squares)
        for (int i = i_begin_; i < i_end_; ++i) {
            const double x = A1 + (x_.first + i - 1) * hx_;
            for (int j = j_begin_; j < j_end_; ++j) {
                const size_t k = index(i, j);
                double exact;
                if (cached) {
                    if (!inside_[k]) continue;
                    exact = exact_[k];
                } else {
                    const double y = A2 + (y_.first + j - 1) * hy_;
                    if (!in_domain(x, y)) continue;
                    exact = u_test(x, y);
                }
                const double error = std::fabs(w_[k] - exact);
                local_max = std::max(local_max, error);
                squares += error * error;
            }
        }
        MPI_Reduce(&local_max, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, cart_);
        MPI_Reduce(&squares, &l2, 1, MPI_DOUBLE, MPI_SUM, 0, cart_);
        if (rank_ == 0) l2 = std::sqrt(l2 * area_);
    }

    bool save(const char* filename) const {
        std::vector<double> field;
        gather_field(Solution, 0.0, field);
        int written = 0;
        if (rank_ == 0) written = write_solution(filename, field);
        MPI_Bcast(&written, 1, MPI_INT, 0, cart_);
        return written != 0;
    }

private:
    enum Field { Solution, Correction, Error };

    RunOptions options_;
    int ranks_;
    Profile* profile_;
    int rank_, dims_[2], stride_, i_begin_, i_end_, j_begin_, j_end_;
    int left_, right_, bottom_, top_;
    const double hx_, hy_, ihx_, ihy_, area_;
    AxisBlock x_, y_;
    MPI_Comm cart_;
    MPI_Datatype column_;
    std::vector<double> c_, diagonal_, rhs_, w_, r_, z_, p_, ap_, exact_;
    std::vector<unsigned char> inside_;

    void log_iteration(FILE* file, const SolveResult& result, bool rejected) const {
        double squares = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:squares)
        for (int i = i_begin_; i < i_end_; ++i)
            for (int j = j_begin_; j < j_end_; ++j) {
                const double value = r_[index(i, j)];
                squares += value * value;
            }
        double total = 0.0, maximum = -1.0, l2 = -1.0;
        MPI_Reduce(&squares, &total, 1, MPI_DOUBLE, MPI_SUM, 0, cart_);
        if (options_.test) error(maximum, l2);
        if (rank_ == 0)
            std::fprintf(file, "%d,%.10e,%.10e,%.10e,%.10e,%.14e,%d\n",
                         result.iterations, rejected ? 0.0 : result.diff,
                         std::sqrt(total * area_), maximum, l2, result.functional, rejected ? 1 : 0);
    }

    void gather_field(Field kind, double alpha, std::vector<double>& field) const {
        std::vector<double> local;
        local.reserve(size_t(x_.owned) * y_.owned);
        for (int i = 1; i <= x_.owned; ++i) {
            for (int j = 1; j <= y_.owned; ++j) {
                const size_t k = index(i, j);
                double value = w_[k];
                if (kind == Correction) value = alpha * p_[k];
                if (kind == Error) value = inside_[k] ? w_[k] - exact_[k] : 0.0;
                local.push_back(value);
            }
        }

        std::vector<int> counts(ranks_), offsets(ranks_);
        std::vector<double> packed;
        if (rank_ == 0) {
            int total = 0;
            for (int rank = 0; rank < ranks_; ++rank) {
                AxisBlock x, y;
                blocks_for(rank, x, y);
                counts[rank] = x.owned * y.owned;
                offsets[rank] = total;
                total += counts[rank];
            }
            packed.resize(total);
        }
        MPI_Gatherv(&local[0], int(local.size()), MPI_DOUBLE,
                    packed.empty() ? 0 : &packed[0], &counts[0], &offsets[0], MPI_DOUBLE, 0, cart_);
        if (rank_ != 0) return;
        const int stride = options_.n + 1;
        field.resize(size_t(options_.m + 1) * stride);
        for (int rank = 0; rank < ranks_; ++rank) {
            AxisBlock x, y;
            blocks_for(rank, x, y);
            for (int i = 0; i < x.owned; ++i) {
                const double* source = &packed[offsets[rank] + i * y.owned];
                const size_t to = size_t(x.first + i) * stride + y.first;
                std::copy(source, source + y.owned, &field[to]);
            }
        }
    }

    bool save_step(int step, double alpha) const {
        std::vector<double> field;
        gather_field(options_.test ? Error : Correction, alpha, field);
        int written = 0;
        if (rank_ == 0) {
            std::ostringstream name;
            name << options_.dump_prefix << '_' << std::setw(5) << std::setfill('0') << step << ".csv";
            const std::string path = name.str();
            FILE* file = std::fopen(path.c_str(), "w");
            if (file) {
                std::fprintf(file, "# M=%d N=%d iter=%d field=%s\n",
                             options_.m, options_.n, step, options_.test ? "error" : "correction");
                const int stride = options_.n + 1;
                for (int i = 0; i <= options_.m; ++i) {
                    for (int j = 0; j <= options_.n; ++j)
                        std::fprintf(file, j ? ",%.8e" : "%.8e", field[size_t(i) * stride + j]);
                    std::fputc('\n', file);
                }
                written = std::ferror(file) == 0;
                if (std::fclose(file) != 0) written = 0;
            }
            if (!written) std::fprintf(stderr, "Cannot save %s\n", path.c_str());
        }
        MPI_Bcast(&written, 1, MPI_INT, 0, cart_);
        return written != 0;
    }

    size_t index(int i, int j) const { return size_t(i) * stride_ + j; }

    double apply_at(const std::vector<double>& v, size_t k) const {
        return -(v[k + stride_] - 2.0 * v[k] + v[k - stride_]) * ihx_
               -(v[k + 1] - 2.0 * v[k] + v[k - 1]) * ihy_ + c_[k] * v[k];
    }

    void sum(double* values, int count) const {
        PhaseTimer timer(profile_, Collective);
        MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, cart_);
    }

    void exchange(std::vector<double>& v) const {
        PhaseTimer timer(profile_, Halo);
        if (dims_[0] > 1) {
            MPI_Sendrecv(&v[index(1, 1)], y_.owned, MPI_DOUBLE, left_, 0,
                         &v[index(x_.owned + 1, 1)], y_.owned, MPI_DOUBLE, right_, 0,
                         cart_, MPI_STATUS_IGNORE);
            MPI_Sendrecv(&v[index(x_.owned, 1)], y_.owned, MPI_DOUBLE, right_, 1,
                         &v[index(0, 1)], y_.owned, MPI_DOUBLE, left_, 1,
                         cart_, MPI_STATUS_IGNORE);
        }
        if (dims_[1] > 1) {
            MPI_Sendrecv(&v[index(1, 1)], 1, column_, bottom_, 2,
                         &v[index(1, y_.owned + 1)], 1, column_, top_, 2, cart_, MPI_STATUS_IGNORE);
            MPI_Sendrecv(&v[index(1, y_.owned)], 1, column_, top_, 3,
                         &v[index(1, 0)], 1, column_, bottom_, 3, cart_, MPI_STATUS_IGNORE);
        }
    }

    double restart(double alpha) {
        PhaseTimer timer(profile_, Restart);
        double zr = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:zr)
        for (int i = i_begin_; i < i_end_; ++i)
            for (int j = j_begin_; j < j_end_; ++j) {
                const size_t k = index(i, j);
                w_[k] -= alpha * p_[k];
                r_[k] += alpha * ap_[k];
                z_[k] = p_[k] = r_[k] / diagonal_[k];
                zr += z_[k] * r_[k];
            }
        timer.stop();
        sum(&zr, 1);
        return zr * area_;
    }

    void blocks_for(int rank, AxisBlock& x, AxisBlock& y) const {
        int coord[2];
        MPI_Cart_coords(cart_, rank, 2, coord);
        x = split_axis(options_.m, dims_[0], coord[0]);
        y = split_axis(options_.n, dims_[1], coord[1]);
    }

    bool write_solution(const char* filename, const std::vector<double>& field) const {
        const int stride = options_.n + 1;
        FILE* file = std::fopen(filename, "w");
        if (!file) return false;
        std::fprintf(file, "x,y,u,inD\n");
        for (int i = 0; i <= options_.m; ++i) {
            const double x = A1 + i * hx_;
            for (int j = 0; j <= options_.n; ++j) {
                const double y = A2 + j * hy_;
                std::fprintf(file, "%.6f,%.6f,%.10e,%d\n",
                             x, y, field[size_t(i) * stride + j], in_domain(x, y) ? 1 : 0);
            }
        }
        const bool ok = std::ferror(file) == 0;
        return std::fclose(file) == 0 && ok;
    }
};

int run(int argc, char** argv) {
    int rank, ranks, dims[2] = {0, 0};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    RunOptions options;
    if (!read_options(argc, argv, options)) {
        if (rank == 0)
            std::fprintf(stderr, "usage: poisson_mpi M N [delta] [-test] [-o solution.csv]"
                         " [-log history.csv] [-dump K prefix] [-steps K] [-profile]\n");
        return 1;
    }
    if (!choose_dims(options.m, options.n, ranks, dims)) {
        if (rank == 0)
            std::fprintf(stderr, "No admissible decomposition for %d x %d with %d MPI ranks\n",
                         options.m, options.n, ranks);
        return 1;
    }
#ifdef _OPENMP
    omp_set_dynamic(0);
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp master
        threads = omp_get_num_threads();
    }
    int min_threads = 0, max_threads = 0;
    MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (min_threads != max_threads) {
        if (rank == 0) std::fprintf(stderr, "OpenMP team size differs between MPI ranks: %d to %d\n",
                                   min_threads, max_threads);
        return 1;
    }
#endif
    FILE* trace = 0;
    if (options.log_path) {
        int opened = 1;
        if (rank == 0) {
            trace = std::fopen(options.log_path, "w");
            opened = trace != 0;
            if (opened)
                std::fprintf(trace, "iter,correction,residual,err_max,err_l2,J,restarted\n");
            else
                std::perror(options.log_path);
        }
        MPI_Bcast(&opened, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!opened) return 1;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    const double begin = MPI_Wtime();
    Profile local_profile, maximum_profile;
    Profile* profile = options.profile ? &local_profile : 0;
    SolveResult result;
    double elapsed, finish = 0.0, err_max = 0.0, err_l2 = 0.0;
    bool solved = false;
    {
        PhaseTimer allocation(profile, Allocate);
        DistributedSolver solver(options, ranks, dims, profile);
        allocation.stop();
        PhaseTimer setup(profile, Setup);
        solver.setup();
        setup.stop();
        result = solver.solve(trace);
        elapsed = MPI_Wtime() - begin;
        solved = options.steps ? result.iterations == options.steps && std::fabs(result.diff) <= std::numeric_limits<double>::max()
                               : result.converged;
        if (options.test && result.converged) solver.error(err_max, err_l2);
        if (solved && result.output_ok && options.output && !solver.save(options.output)) {
            if (rank == 0) std::fprintf(stderr, "Cannot save %s\n", options.output);
            result.output_ok = false;
        }
        if (profile) finish = profile_now();
    }
    if (profile) {
        local_profile.seconds[Finish] = profile_now() - finish;
        elapsed += local_profile.seconds[Finish];
        MPI_Reduce(local_profile.seconds, maximum_profile.seconds, PhaseCount, MPI_DOUBLE,
                   MPI_MAX, 0, MPI_COMM_WORLD);
    }
    double wall_time = 0.0;
    MPI_Reduce(&elapsed, &wall_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    int trace_ok = 1;
    if (options.log_path) {
        if (rank == 0) {
            trace_ok = std::ferror(trace) == 0;
            if (std::fclose(trace) != 0) trace_ok = 0;
            if (!trace_ok) std::fprintf(stderr, "Cannot save %s\n", options.log_path);
        }
        MPI_Bcast(&trace_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
    if (rank == 0) {
#ifdef _OPENMP
        std::printf("RESULT stage=3 version=hybrid_v1 build=hybrid threads=%d", threads);
#else
        std::printf("RESULT stage=2 version=mpi_v2 build=mpi");
#endif
        std::printf(" M=%d N=%d ranks=%d px=%d py=%d"
                    " delta=%.6g iters=%d time=%.6f diff=%.6e restarts=%d J=%.12e converged=%d diagnostic=%d",
                    options.m, options.n, ranks, dims[0], dims[1], options.delta,
                    result.iterations, wall_time, result.diff, result.restarts, result.functional,
                    result.converged ? 1 : 0, options.log_path || options.dump_every ? 1 : 0);
        if (options.test && result.converged) std::printf(" err_max=%.4e err_l2=%.4e", err_max, err_l2);
        if (options.steps) std::printf(" steps=%d", options.steps);
        std::putchar('\n');
#ifdef _OPENMP
        if (profile) maximum_profile.print("hybrid");
#else
        if (profile) maximum_profile.print("mpi");
#endif
        if (result.output_ok && !solved) std::fprintf(stderr, "CG did not converge\n");
    }
    return solved && result.output_ok && trace_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _OPENMP
    int provided = MPI_THREAD_SINGLE, available = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Allreduce(&provided, &available, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (available < MPI_THREAD_FUNNELED) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) std::fprintf(stderr, "MPI_THREAD_FUNNELED is required for MPI + OpenMP\n");
        MPI_Finalize();
        return 1;
    }
#else
    MPI_Init(&argc, &argv);
#endif
    const int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
