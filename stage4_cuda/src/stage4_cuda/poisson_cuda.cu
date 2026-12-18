#include <cuda_runtime.h>
#include <mpi.h>
#include <vector>
#include "cuda_kernels.cuh"

namespace {

void fail(const char* message) {
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "rank %d: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::exit(1);
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    char message[512];
    std::snprintf(message, sizeof message, "%s: %s", operation, cudaGetErrorString(status));
    fail(message);
}

#define CUDA(call) check_cuda((call), #call)

template<class T>
T* device_array(size_t count) {
    T* address = 0;
    CUDA(cudaMalloc(reinterpret_cast<void**>(&address), count * sizeof(T)));
    return address;
}

class SolverCUDA {
public:
    SolverCUDA(const RunOptions& options, int ranks, int dims[2], Profile* profile);
    ~SolverCUDA();
    SolveResult solve(FILE* trace);
    void setup();
    void diagnostics(const SolveResult& state, FILE* trace, bool rejected, double alpha, bool snapshot);
    void save(const char* filename);
    Pair error();

private:
    RunOptions options_;
    Profile* profile_;
    int ranks_, rank_, blocks_;
    MPI_Comm cart_;
    Grid g_;
    Fields f_;
    size_t size_;
    unsigned interior_;
    int neighbors_[4], edge_values_;
    Edge edges_[4];
    double *device_edges_, *send_, *receive_;
    Pair *partials_, *device_sums_;
    std::vector<double> diagnostic_w_, diagnostic_r_, diagnostic_p_;

    void sync() const;
    void copy_to_host(void* target, const void* source, size_t bytes);
    void copy_to_device(void* target, const void* source, size_t bytes);
    void exchange(double* field);
    void sum(Pair& values);
    template<class Operation> Pair reduction(Phase phase, Operation operation);
    Pair local_error(const std::vector<double>& field) const;
    void gather(const std::vector<double>& local, std::vector<double>& global) const;
    void snapshot_file(const char* kind, int iteration, double diff, const std::vector<double>& field);
};

SolverCUDA::SolverCUDA(const RunOptions& options, int ranks, int dims[2], Profile* profile)
    : options_(options), profile_(profile), ranks_(ranks), edge_values_(0),
      device_edges_(0), send_(0), receive_(0) {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int local_ranks, devices, device;
    MPI_Comm_rank(local, &device);
    MPI_Comm_size(local, &local_ranks);
    MPI_Comm_free(&local);
    CUDA(cudaGetDeviceCount(&devices));
    if (devices < local_ranks) fail("one visible GPU is required per local MPI rank");
    CUDA(cudaSetDevice(device));

    int periods[2] = {0, 0}, coord[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_);
    MPI_Comm_rank(cart_, &rank_);
    MPI_Cart_coords(cart_, rank_, 2, coord);
    MPI_Cart_shift(cart_, 0, 1, &neighbors_[0], &neighbors_[1]);
    MPI_Cart_shift(cart_, 1, 1, &neighbors_[2], &neighbors_[3]);
    const AxisBlock x = split_axis(options.m, dims[0], coord[0]);
    const AxisBlock y = split_axis(options.n, dims[1], coord[1]);
    const int ib = (x.first == 0) ? 2 : 1;
    const int jb = (y.first == 0) ? 2 : 1;
    const int ie = x.owned + (x.first + x.owned <= options.m);
    const int je = y.owned + (y.first + y.owned <= options.n);
    const double hx = (B1 - A1) / options.m, hy = (B2 - A2) / options.n, h = std::max(hx, hy);
    g_ = {options.m, options.n, x.owned, y.owned, x.first, y.first,
          y.owned + 2, ib, jb, std::max(0, ie - ib), std::max(0, je - jb), hx, hy, 1.0 / (hx * hx), 1.0 / (hy * hy), h * h};
    size_ = size_t(x.owned + 2) * g_.stride;
    if (size_ > INT_MAX) fail("local padded grid exceeds the CUDA index range");
    interior_ = unsigned(g_.inner_x) * g_.inner_y;
    edges_[0] = {y.owned, 0, g_.index(1, 1), g_.index(0, 1), 1};
    edges_[1] = {y.owned, 0, g_.index(x.owned, 1), g_.index(x.owned + 1, 1), 1};
    edges_[2] = {x.owned, 0, g_.index(1, 1), g_.index(1, 0), g_.stride};
    edges_[3] = {x.owned, 0, g_.index(1, y.owned), g_.index(1, y.owned + 1), g_.stride};
    for (int side = 0; side < 4; ++side) {
        if (neighbors_[side] == MPI_PROC_NULL) continue;
        edges_[side].offset = edge_values_;
        edge_values_ += edges_[side].count;
    }

    cudaDeviceProp properties;
    size_t available, total_memory;
    char bus_id[32];
    CUDA(cudaGetDeviceProperties(&properties, device));
    CUDA(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, device));
    CUDA(cudaMemGetInfo(&available, &total_memory));
    blocks_ = std::max(1u, std::min(unsigned(12 * properties.multiProcessorCount),
                                (interior_ + threads_per_block - 1) / threads_per_block));
    const size_t bytes = (8 * size_ + edge_values_) * sizeof(double)
        + (blocks_ + 1) * warps_per_block * sizeof(Pair);
    std::printf("GPU rank=%d device=%d pci=%s cc=%d.%d nx=%d ny=%d bytes=%zu free=%zu total=%zu\n",
                rank_, device, bus_id, properties.major, properties.minor, x.owned, y.owned,
                bytes, available, total_memory);
    std::fflush(stdout);
    if (bytes > available) fail("insufficient GPU memory for the requested grid");
    f_ = {device_array<double>(size_), device_array<double>(size_), device_array<double>(size_),
          device_array<double>(size_), device_array<double>(size_), device_array<double>(size_),
          device_array<double>(size_), device_array<double>(size_)};
    partials_ = device_array<Pair>(blocks_ * warps_per_block);
    device_sums_ = device_array<Pair>(warps_per_block);
    if (edge_values_) {
        device_edges_ = device_array<double>(edge_values_);
        CUDA(cudaMallocHost(reinterpret_cast<void**>(&send_), edge_values_ * sizeof(double)));
        CUDA(cudaMallocHost(reinterpret_cast<void**>(&receive_), edge_values_ * sizeof(double)));
    }
}

SolverCUDA::~SolverCUDA() {
    double* fields[] = {f_.c, f_.diagonal, f_.rhs, f_.w, f_.r, f_.z, f_.p, f_.ap};
    for (double* address : fields) CUDA(cudaFree(address));
    CUDA(cudaFree(partials_));
    CUDA(cudaFree(device_sums_));
    if (edge_values_) {
        CUDA(cudaFree(device_edges_));
        CUDA(cudaFreeHost(send_));
        CUDA(cudaFreeHost(receive_));
    }
    CUDA(cudaDeviceReset());
    MPI_Comm_free(&cart_);
}

void SolverCUDA::sync() const {
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
}

void SolverCUDA::setup() {
    PhaseTimer setup(profile_, Setup);
    set_up<<<blocks_, threads_per_block>>>(g_, f_, options_.test, unsigned(size_));
    sync();
}

void SolverCUDA::copy_to_host(void* target, const void* source, size_t bytes) {
    PhaseTimer timer(profile_, DeviceToHost);
    CUDA(cudaMemcpy(target, source, bytes, cudaMemcpyDeviceToHost));
}

void SolverCUDA::copy_to_device(void* target, const void* source, size_t bytes) {
    PhaseTimer timer(profile_, HostToDevice);
    CUDA(cudaMemcpy(target, source, bytes, cudaMemcpyHostToDevice));
}

void SolverCUDA::exchange(double* field) {
    if (!edge_values_) return;
    {
        PhaseTimer pack(profile_, Pack);
        for (int side = 0; side < 4; ++side) {
            if (neighbors_[side] == MPI_PROC_NULL) continue;
            const Edge edge = edges_[side];
            move_edge<true><<<(edge.count + 255) / 256, 256>>>(field, device_edges_, edge);
        }
        sync();
    }
    const size_t bytes = edge_values_ * sizeof(double);
    copy_to_host(send_, device_edges_, bytes);
    {
        PhaseTimer halo(profile_, Halo);
        MPI_Request requests[8];
        int count = 0;
        for (int side = 0; side < 4; ++side) {
            if (neighbors_[side] == MPI_PROC_NULL) continue;
            const Edge edge = edges_[side];
            MPI_Irecv(receive_ + edge.offset, edge.count, MPI_DOUBLE, neighbors_[side], side ^ 1,
                      cart_, &requests[count++]);
            MPI_Isend(send_ + edge.offset, edge.count, MPI_DOUBLE, neighbors_[side], side,
                      cart_, &requests[count++]);
        }
        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
    }
    copy_to_device(device_edges_, receive_, bytes);
    PhaseTimer unpack(profile_, Pack);
    for (int side = 0; side < 4; ++side) {
        if (neighbors_[side] == MPI_PROC_NULL) continue;
        const Edge edge = edges_[side];
        move_edge<false><<<(edge.count + 255) / 256, 256>>>(field, device_edges_, edge);
    }
    sync();
}

void SolverCUDA::sum(Pair& values) {
    if (ranks_ == 1) return;
    PhaseTimer timer(profile_, Collective);
    double mpi_values[2] = {values.a, values.b};
    MPI_Allreduce(MPI_IN_PLACE, mpi_values, 2, MPI_DOUBLE, MPI_SUM, cart_);
    values = {mpi_values[0], mpi_values[1]};
}

template<class Operation>
Pair SolverCUDA::reduction(Phase phase, Operation operation) {
    {
        PhaseTimer timer(profile_, phase);
        reduce_grid<<<blocks_, threads_per_block>>>(g_, f_, interior_, operation, partials_);
        CUDA(cudaGetLastError());
        reduce_partials<<<1, threads_per_block>>>(partials_, blocks_ * warps_per_block, device_sums_);
        sync();
    }
    Pair pieces[warps_per_block];
    copy_to_host(pieces, device_sums_, sizeof pieces);
    Pair total = {0.0, 0.0};
    for (const Pair piece : pieces) {
        total.a += piece.a;
        total.b += piece.b;
    }
    sum(total);
    return total;
}

SolveResult SolverCUDA::solve(FILE* trace) {
    const double area = g_.hx * g_.hy;
    exchange(f_.w);
    double zr = reduction(Initial, InitialResidual{}).a * area;
    SolveResult state = {0, 0, 0.0, 0.0, zr == 0.0, true};
    const int limit = options_.steps ? options_.steps : (options_.m - 1) * (options_.n - 1);
    if (options_.log_path) diagnostics(state, trace, false, 0.0, false);
    for (int step = 1; step <= limit && !state.converged; ++step) {
        exchange(f_.p);
        const Pair products = reduction(Stencil, ApplyDirection{});
        if (!(products.a > 0.0) || !(zr > 0.0)) break;

        const double alpha = zr / (products.a * area);
        state.iterations = step;
        state.diff = std::fabs(alpha) * std::sqrt(products.b * area);
        const Pair changes = reduction(Update, UpdateSolution{alpha});
        const double functional = -0.5 * changes.b * area, next_zr = changes.a * area;
        const bool rejected = functional > state.functional + 1e-13 * std::fabs(state.functional)
                              && state.restarts < 10;
        if (rejected) {
            ++state.restarts;
            zr = reduction(Restart, RestartDirection{alpha}).a * area;
        } else {
            state.functional = functional;
            state.converged = !options_.steps && (state.diff < options_.delta || next_zr == 0.0);
        }

        const bool snapshot = options_.dump_every &&
            (step % options_.dump_every == 0 || state.converged || step == limit);
        if (options_.log_path || snapshot)
            diagnostics(state, trace, rejected, rejected ? 0.0 : alpha, snapshot);
        if (rejected) continue;
        if (state.converged || (options_.steps && step == limit)) break;

        PhaseTimer timer(profile_, Direction);
        update_direction<<<blocks_, threads_per_block>>>(g_, f_, interior_, next_zr / zr);
        sync();
        zr = next_zr;
    }
    return state;
}

Pair SolverCUDA::local_error(const std::vector<double>& field) const {
    Pair local = {0.0, 0.0};
    for (int i = g_.i_begin; i < g_.i_begin + g_.inner_x; ++i) {
        const double x = A1 + (g_.first_x + i - 1) * g_.hx;
        for (int j = g_.j_begin; j < g_.j_begin + g_.inner_y; ++j) {
            const double y = A2 + (g_.first_y + j - 1) * g_.hy;
            if (!in_domain(x, y)) continue;
            const double e = std::fabs(field[g_.index(i, j)] - u_test(x, y));
            local.a = std::max(local.a, e);
            local.b += e * e;
        }
    }
    return local;
}

Pair SolverCUDA::error() {
    diagnostic_w_.resize(size_);
    copy_to_host(diagnostic_w_.data(), f_.w, size_ * sizeof(double));
    const Pair local = local_error(diagnostic_w_);
    Pair result = {0.0, 0.0};
    MPI_Reduce(&local.a, &result.a, 1, MPI_DOUBLE, MPI_MAX, 0, cart_);
    MPI_Reduce(&local.b, &result.b, 1, MPI_DOUBLE, MPI_SUM, 0, cart_);
    result.b = std::sqrt(result.b * g_.hx * g_.hy);
    return result;
}

void SolverCUDA::gather(const std::vector<double>& local, std::vector<double>& global) const {
    int dims[2], periods[2], coord[2];
    MPI_Cart_get(cart_, 2, dims, periods, coord);
    std::vector<double> own, received;
    std::vector<int> counts(ranks_), offsets(ranks_);
    std::vector<AxisBlock> x(ranks_), y(ranks_);
    for (int i = 1; i <= g_.nx; ++i) {
        const double* start = local.data() + g_.index(i, 1);
        own.insert(own.end(), start, start + g_.ny);
    }
    if (rank_ == 0) {
        int offset = 0;
        for (int rank = 0; rank < ranks_; ++rank) {
            MPI_Cart_coords(cart_, rank, 2, coord);
            x[rank] = split_axis(g_.m, dims[0], coord[0]);
            y[rank] = split_axis(g_.n, dims[1], coord[1]);
            counts[rank] = x[rank].owned * y[rank].owned;
            offsets[rank] = offset;
            offset += counts[rank];
        }
        received.resize(offset);
        global.resize(offset);
    }
    MPI_Gatherv(own.data(), int(own.size()), MPI_DOUBLE, received.data(), counts.data(),
                offsets.data(), MPI_DOUBLE, 0, cart_);
    if (rank_ != 0) return;
    for (int rank = 0; rank < ranks_; ++rank) {
        for (int i = 0; i < x[rank].owned; ++i) {
            const double* start = received.data() + offsets[rank] + i * y[rank].owned;
            double* target = global.data() + size_t(x[rank].first + i) * (g_.n + 1) + y[rank].first;
            std::copy(start, start + y[rank].owned, target);
        }
    }
}

void SolverCUDA::snapshot_file(const char* kind, int iteration, double diff,
                               const std::vector<double>& field) {
    char filename[1024];
    const int length = std::snprintf(filename, sizeof filename, "%s_%s_%05d.csv",
                                     options_.dump_prefix, kind, iteration);
    if (length < 0 || length >= int(sizeof filename)) fail("snapshot path is too long");
    FILE* file = std::fopen(filename, "w");
    if (!file) fail(filename);
    std::fprintf(file, "# M=%d N=%d iter=%d diff=%.10e\n", g_.m, g_.n, iteration, diff);
    for (int i = 0; i <= g_.m; ++i) {
        for (int j = 0; j <= g_.n; ++j)
            std::fprintf(file, j ? ",%.6e" : "%.6e", field[size_t(i) * (g_.n + 1) + j]);
        std::fputc('\n', file);
    }
    bool ok = std::ferror(file) == 0;
    if (std::fclose(file) != 0 || !ok) fail(filename);
}

void SolverCUDA::diagnostics(const SolveResult& state, FILE* trace, bool rejected,
                             double alpha, bool snapshot) {
    if (options_.log_path) {
        diagnostic_r_.resize(size_);
        copy_to_host(diagnostic_r_.data(), f_.r, size_ * sizeof(double));
        double local = 0.0, residual = 0.0;
        for (int i = g_.i_begin; i < g_.i_begin + g_.inner_x; ++i) {
            for (int j = g_.j_begin; j < g_.j_begin + g_.inner_y; ++j) {
                const double value = diagnostic_r_[g_.index(i, j)];
                local += value * value;
            }
        }
        MPI_Reduce(&local, &residual, 1, MPI_DOUBLE, MPI_SUM, 0, cart_);
        double err_max = -1.0, err_l2 = -1.0;
        if (options_.test) {
            Pair exact_error = error();
            err_max = exact_error.a;
            err_l2 = exact_error.b;
        }
        if (rank_ == 0)
            std::fprintf(trace, "%d,%.10e,%.10e,%.10e,%.10e,%.14e,%d\n",
                         state.iterations, rejected ? 0.0 : state.diff,
                         std::sqrt(residual * g_.hx * g_.hy), err_max, err_l2,
                         state.functional, rejected ? 1 : 0);
    }
    if (!snapshot) return;
    diagnostic_p_.resize(size_);
    copy_to_host(diagnostic_p_.data(), f_.p, size_ * sizeof(double));
    for (double& p : diagnostic_p_) p *= alpha;
    std::vector<double> field;
    gather(diagnostic_p_, field);
    if (rank_ == 0) snapshot_file("correction", state.iterations, rejected ? 0.0 : state.diff, field);
    if (!options_.test) return;
    if (!options_.log_path) {
        diagnostic_w_.resize(size_);
        copy_to_host(diagnostic_w_.data(), f_.w, size_ * sizeof(double));
    }
    gather(diagnostic_w_, field);
    if (rank_ != 0) return;
    for (int i = 0; i <= g_.m; ++i) {
        for (int j = 0; j <= g_.n; ++j) {
            const double x = A1 + i * g_.hx, y = A2 + j * g_.hy;
            double& value = field[size_t(i) * (g_.n + 1) + j];
            value = in_domain(x, y) ? value - u_test(x, y) : 0.0;
        }
    }
    snapshot_file("error", state.iterations, rejected ? 0.0 : state.diff, field);
}

void SolverCUDA::save(const char* filename) {
    diagnostic_w_.resize(size_);
    copy_to_host(diagnostic_w_.data(), f_.w, size_ * sizeof(double));
    std::vector<double> field;
    gather(diagnostic_w_, field);
    if (rank_ != 0) return;
    FILE* file = std::fopen(filename, "w");
    if (!file) fail(filename);
    std::fprintf(file, "x,y,u,inD\n");
    for (int i = 0; i <= g_.m; ++i) {
        for (int j = 0; j <= g_.n; ++j) {
            const double x = A1 + i * g_.hx, y = A2 + j * g_.hy;
            std::fprintf(file, "%.6f,%.6f,%.10e,%d\n", x, y,
                         field[size_t(i) * (g_.n + 1) + j], in_domain(x, y) ? 1 : 0);
        }
    }
    bool ok = std::ferror(file) == 0;
    if (std::fclose(file) != 0 || !ok) fail(filename);
}

int run(int argc, char** argv) {
    int ranks, rank, dims[2];
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    RunOptions options;
    if (!read_options(argc, argv, options) ||
        !choose_dims(options.m, options.n, ranks, dims) ||
        (options.profile && (options.log_path || options.dump_every || options.output || options.test))) {
        if (rank == 0)
            std::fprintf(stderr, "usage: poisson_cuda M N [delta] [-steps K] [-profile] or"
                         " M N [delta] [-test] [-o solution.csv] [-log history.csv] [-dump K prefix]\n");
        return 1;
    }

    FILE* trace = 0;
    if (rank == 0 && options.log_path) {
        trace = std::fopen(options.log_path, "w");
        if (!trace) fail(options.log_path);
        std::fprintf(trace, "iter,correction,residual,err_max,err_l2,J,restarted\n");
    }
    Profile phases, maximum;
    Profile* profile = options.profile ? &phases : 0;
    MPI_Barrier(MPI_COMM_WORLD);
    const double begin = MPI_Wtime();
    double elapsed, finish = 0.0;
    Pair errors = {0.0, 0.0};
    SolveResult result;
    {
        PhaseTimer allocate(profile, Allocate);
        SolverCUDA solver(options, ranks, dims, profile);
        allocate.stop();
        solver.setup();
        result = solver.solve(trace);
        elapsed = MPI_Wtime() - begin;
        if (options.test) errors = solver.error();
        if (options.output) solver.save(options.output);
        if (profile) finish = profile_now();
    }
    if (trace) {
        bool ok = std::ferror(trace) == 0;
        if (std::fclose(trace) != 0 || !ok) fail(options.log_path);
    }
    if (profile) {
        phases.seconds[Finish] = profile_now() - finish;
        elapsed += phases.seconds[Finish];
        MPI_Reduce(phases.seconds, maximum.seconds, PhaseCount, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    }
    double wall = 0.0;
    MPI_Reduce(&elapsed, &wall, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    bool solved = options.steps ? result.iterations == options.steps : result.converged;
    solved = solved && std::isfinite(result.diff) && std::isfinite(result.functional);
    if (rank == 0) {
        std::printf("RESULT stage=4 version=cuda_v1 build=cuda M=%d N=%d ranks=%d gpus=%d px=%d py=%d"
                    " delta=%.6g iters=%d time=%.6f diff=%.6e restarts=%d J=%.12e converged=%d"
                    " steps=%d diagnostic=%d",
                    options.m, options.n, ranks, ranks, dims[0], dims[1], options.delta, result.iterations,
                    wall, result.diff, result.restarts, result.functional, result.converged,
                    options.steps, options.log_path || options.dump_every ? 1 : 0);
        if (options.test) std::printf(" err_max=%.10e err_l2=%.10e", errors.a, errors.b);
        std::putchar('\n');
        if (profile) maximum.print("cuda");
    }
    return solved ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    const int status = run(argc, argv);
    MPI_Finalize();
    return status;
}
