// Small helpers around CUDA: launching kernels, memory, copies, error checks.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include <iterator>
#include <omp.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <map>
#if defined(__CUDACC__) && !defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) && !defined(CPU_SHIM)
#error "compile with -default-stream per-thread"
#endif
#define HD __host__ __device__
#define LAMBDA [=] __device__

template <class F>
__global__ void kern(long n, F f)
{
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) f(i);
}

template <class F>
void parfor(long n, F f)
{
    if (n > 0) {
        kern<<<(unsigned)((n + 255) / 256), 256>>>(n, f);
    }
}

static void chk(cudaError_t e, int l)
{
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error line %d: %s\n", l, cudaGetErrorString(e));
        exit(1);
    }
}

#define CK(x) chk(x, __LINE__)

template <class T>
T *dalloc(size_t n)
{
    T *p;
    const cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e == cudaErrorMemoryAllocation)
        fprintf(stderr, "not enough free memory on the card: try -workers 1 or a smaller -batch\n");
    CK(e);
    return p;
}

template <class T>
T *halloc(size_t n)
{
    T *p;
    CK(cudaMallocHost(&p, n * sizeof(T)));
    return p;
}

static double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// seconds this worker waited for the card (kernels and copies)
static thread_local double g_wait = 0;

struct Wt {
    double a = now();

    ~Wt() { g_wait += now() - a; }
};

template <class T>
void toDev(T *d, const T *h, size_t n)
{
    Wt w;
    if (n) CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
}

template <class T>
void toHost(T *h, const T *d, size_t n)
{
    Wt w;
    if (n) CK(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost));
}

// only this worker's own work
static void syncDev()
{
    Wt w;
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    CK(cudaGetLastError());
}
