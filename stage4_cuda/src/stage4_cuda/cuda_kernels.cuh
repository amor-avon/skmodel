#ifndef CUDA_KERNELS_CUH
#define CUDA_KERNELS_CUH

#include "poisson.h"

struct Grid {
    int m, n, nx, ny, first_x, first_y;
    int stride, i_begin, j_begin, inner_x, inner_y;
    double hx, hy, ihx, ihy, eps;

    __host__ __device__ int index(int i, int j) const { return i * stride + j; }
    __device__ int interior(unsigned q) const {
        return index(i_begin + q / inner_y, j_begin + q % inner_y);
    }
};

struct Fields {
    double *c, *diagonal, *rhs, *w, *r, *z, *p, *ap;
};

struct Pair { double a, b; };
const int threads_per_block = 256;
const int warp_width = 32;
const int warps_per_block = threads_per_block / warp_width;

__global__ void set_up(Grid g, Fields f, bool test, unsigned size) {
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < size; k += blockDim.x * gridDim.x) {
        const int i = k / g.stride, j = k % g.stride;
        f.w[k] = f.p[k] = 0.0;
        if (i < 1 || i > g.nx || j < 1 || j > g.ny) continue;
        const int gi = g.first_x + i - 1, gj = g.first_y + j - 1;
        const double x = A1 + gi * g.hx, y = A2 + gj * g.hy;
        if (gi == 0 || gi == g.m || gj == 0 || gj == g.n) {
            f.w[k] = phi0(x, y, test);
        } else {
            const double fraction = classified_fraction(x, y, g.hx, g.hy);
            const double c = (1.0 - fraction) / g.eps;
            f.c[k] = c;
            f.diagonal[k] = 2.0 * g.ihx + 2.0 * g.ihy + c;
            f.rhs[k] = c == 0.0 ? fraction : fraction + c * phi0(x, y, test);
        }
    }
}

__device__ double apply_at(Grid g, const double* v, double c, int k) {
    return -(v[k + g.stride] - 2.0 * v[k] + v[k - g.stride]) * g.ihx
           -(v[k + 1] - 2.0 * v[k] + v[k - 1]) * g.ihy + c * v[k];
}

struct InitialResidual {
    __device__ Pair operator()(Grid g, Fields f, int k) const {
        f.rhs[k] = f.r[k] = f.rhs[k] - apply_at(g, f.w, f.c[k], k);
        f.z[k] = f.p[k] = f.r[k] / f.diagonal[k];
        return {f.z[k] * f.r[k], 0.0};
    }
};

struct ApplyDirection {
    __device__ Pair operator()(Grid g, Fields f, int k) const {
        const double p = f.p[k];
        const double ap = apply_at(g, f.p, f.c[k], k);
        f.ap[k] = ap;
        return {p * ap, p * p};
    }
};

struct UpdateSolution {
    double alpha;
    __device__ Pair operator()(Grid, Fields f, int k) const {
        f.w[k] += alpha * f.p[k];
        f.r[k] -= alpha * f.ap[k];
        f.z[k] = f.r[k] / f.diagonal[k];
        return {f.z[k] * f.r[k], (f.rhs[k] + f.r[k]) * f.w[k]};
    }
};

struct RestartDirection {
    double alpha;
    __device__ Pair operator()(Grid, Fields f, int k) const {
        f.w[k] -= alpha * f.p[k];
        f.r[k] += alpha * f.ap[k];
        f.z[k] = f.p[k] = f.r[k] / f.diagonal[k];
        return {f.z[k] * f.r[k], 0.0};
    }
};

__device__ void store_warp_sum(Pair sum, Pair* output) {
    // Все 32 нити участвуют, в том числе нити без узлов с нулевым вкладом.
    for (int offset = warp_width / 2; offset > 0; offset /= 2) {
        sum.a += __shfl_down_sync(0xffffffffu, sum.a, offset);
        sum.b += __shfl_down_sync(0xffffffffu, sum.b, offset);
    }
    if (threadIdx.x % warp_width == 0)
        output[blockIdx.x * warps_per_block + threadIdx.x / warp_width] = sum;
}

template<class Operation>
__global__ void reduce_grid(Grid g, Fields f, unsigned count, Operation operation, Pair* partials) {
    Pair sum = {0.0, 0.0};
    for (unsigned q = blockIdx.x * blockDim.x + threadIdx.x; q < count; q += blockDim.x * gridDim.x) {
        const Pair value = operation(g, f, g.interior(q));
        sum.a += value.a;
        sum.b += value.b;
    }
    store_warp_sum(sum, partials);
}

__global__ void reduce_partials(const Pair* partials, int count, Pair* result) {
    Pair sum = {0.0, 0.0};
    for (int q = threadIdx.x; q < count; q += blockDim.x) {
        sum.a += partials[q].a;
        sum.b += partials[q].b;
    }
    store_warp_sum(sum, result);
}

__global__ void update_direction(Grid g, Fields f, unsigned count, double beta) {
    for (unsigned q = blockIdx.x * blockDim.x + threadIdx.x; q < count; q += blockDim.x * gridDim.x) {
        const int k = g.interior(q);
        f.p[k] = f.z[k] + beta * f.p[k];
    }
}

struct Edge {
    int count, offset, send_index, receive_index, stride;
};

template<bool PackValues>
__global__ void move_edge(double* field, double* buffer, Edge edge) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= edge.count) return;
    if (PackValues)
        buffer[edge.offset + q] = field[edge.send_index + q * edge.stride];
    else
        field[edge.receive_index + q * edge.stride] = buffer[edge.offset + q];
}

#endif
