// Steps 2 and 3: windows of lattice nodes where erosion is low and continentalness is high.
//
// At a lattice node, the value of a layer is set by the y gradients just below and above the slice.
// A deep dark needs low erosion and high continentalness, so 2 * erosion - continentalness of
// layer 1 is summed over a window of 7 x 7 nodes with pyramid weights: 1 2 3 4 3 2 1 along x and
// along z. The lower the sum, the better the place.
//
// Layer 1 repeats every 256 lattice cells: 2,097,152 blocks for copy A. The cells of copy B are a
// bit smaller, so it lies differently at every repeat of copy A. Step 2 finds the low windows of
// one copy, step 3 looks for the repeats where the other copy is low too.
#pragma once
#include "noise.h"
#define W 7 // window size in lattice nodes
#define WT(i) ((i) < 4 ? (i) + 1 : 7 - (i))
#define WSUM 16 // sum of the weights
#define UN 4    // columns per turn of the scan loop
#ifndef ZW
// words (of 4 values of z) per thread in scanK: 2 = 32 threads per block, 1 = 64
#define ZW 2
#endif
#define XMAX (7.49e6 / 4) // edge of the search, 29.96 million blocks from 0, 0
// repeats lie 131,072 units (2,097,152 blocks) apart, so -16 .. 15 covers the whole world
#define RMAX 16

// a low window: seed number in the batch, first node, copy (0 = A, 1 = B), sum
struct Win {
    int s;
    uint8_t x, z, side;
    int16_t v;
};

// a candidate: seed number in the batch, sum of both copies, place in units of 16 blocks
struct Cand {
    int s;
    int v;
    double x, z;
};

// ---- windows ----------------------------------------------------------------
// Node value of a copy: U0(x, z) = 2 (g[b0 + z] - g[b1 + z]) - (h[c0 + z] - h[c1 + z]).
// g and h = y gradients in the order of the erosion and the continentalness permutation, b0 b1 c0
// c1 = four bytes per column x. So a sum over z needs only one table of 256 sums per permutation.
//
// Tables and columns sit in shared memory:
//   T[k][r * 128 + j]  byte n = (2 - k) * sum over i < W of WT(i) * (grad[4 j + r + n + i] + 1):
//                      sums starting at 4 consecutive nodes in one word. j runs to 127, so
//                      twice round
//   col[x]             b0, b1, c0, c1 as 16-bit byte offsets into T[k]:
//                      OFS(b) = (b & 3) * 512 + (b & 252), so OFS(b) + 4 j is the word for
//                      z = 4 j .. 4 j + 3
//
// Bounds: grad + 1 is 0 .. 2, so a byte of T is at most 2 * 2 * WSUM. U = T - T - T + T + 6 WSUM is
// 0 .. 12 WSUM = 192 (one byte), and a window sum + BIAS is 0 .. 12 WSUM^2 = 3072 (16 bits). Fields
// never borrow from or carry into each other.
#ifndef LIST
#define LIST 256
#endif
#define BIAS (6 * WSUM * WSUM)
#define OFS(b) ((uint32_t)(((b) & 3) << 9 | ((b) & 252)))
static_assert(12 * WSUM <= 255 && 24 * WSUM * WSUM <= 65535 && W <= 10,
              "window too large for the packed sums");

// p, g: only while building
struct Sh {
    uint32_t T[2][512];
    uint64_t col[272];

    union {
        struct {
            uint8_t p[2][256], g[2][256];
        };

        uint32_t list[LIST];
    };

    uint32_t n;
};

// y part of the gradient + 1 for the 4 hashes in p:
// 0-1 -> 2, 2-3 -> 0, 4-7 -> 1, even 8-14 -> 2, odd 9-15 -> 0
HD static inline uint32_t grad4(uint32_t p)
{
    uint32_t a = p >> 1, b = p >> 2, c = p >> 3, one = b & ~c & 0x01010101u,
             neg = (c & p) | (~c & a), two = (c | ~b) & ~neg & 0x01010101u;
    return one | two << 1;
}

// tables of one copy, by all threads of a block. Ends with a barrier.
__device__ static inline void tables(Sh &s, const Oct &e, const Oct &c)
{
    const int t = threadIdx.x, N = blockDim.x;
    for (int i = t; i < 32; i += N) {
        uint64_t a = ((const uint64_t *)e.p)[i], b = ((const uint64_t *)c.p)[i];
        ((uint64_t *)s.p[0])[i] = a;
        ((uint64_t *)s.p[1])[i] = b;
        ((uint64_t *)s.g[0])[i] = grad4((uint32_t)a) | (uint64_t)grad4((uint32_t)(a >> 32)) << 32;
        ((uint64_t *)s.g[1])[i] = grad4((uint32_t)b) | (uint64_t)grad4((uint32_t)(b >> 32)) << 32;
    }
    __syncthreads();
    for (int j = t; j < 64; j += N)
        for (int k = 0; k < 2; k++) {
            uint32_t w[5];
            for (int i = 0; i < 4; i++) w[i] = ((const uint32_t *)s.g[k])[(j + i) & 63];
            w[4] = 0;
            for (int r = 0; r < 4; r++) {
                uint32_t v = 0;
                for (int i = 0; i < W; i++) {
                    int o = r + i, q = o & 3;
                    v += WT(i) *
                         (q ? w[o >> 2] >> (8 * q) | w[(o >> 2) + 1] << (32 - 8 * q) : w[o >> 2]);
                }
                s.T[k][r * 128 + j] = s.T[k][r * 128 + j + 64] = v * (2 - k);
            }
        }
    // continentalness lattice against the erosion lattice
    const int dx = (int)floor(c.a - e.a + .5), dz = (int)floor(c.c - e.c + .5);
    for (int x = t; x < 256; x += N) {
        int a = s.p[0][x] + e.h, b = s.p[1][(x + dx) & 255] + c.h, b0 = s.p[0][a & 255],
            b1 = s.p[0][(a + 1) & 255], c0 = s.p[1][b & 255] + dz, c1 = s.p[1][(b + 1) & 255] + dz;
        uint64_t q = (uint64_t)(OFS(c0) | OFS(c1) << 16) << 32 | OFS(b0) | OFS(b1) << 16;
        s.col[x] = q;
        if (x < 16) s.col[256 + x] = q;
    }
    if (t == 0) s.n = 0;
    __syncthreads();
}

#define LO 0x00ff00ffu

// column sums over z of 4 windows: a = first and third, b = second and fourth, 16 bits each.
// e, c = byte offsets of the column, moved to the right z
__device__ static inline void colSum(const Sh &s, uint32_t e, uint32_t c, int n, uint32_t &a,
                                     uint32_t &b)
{
    auto at = [&](int k, uint32_t o) {
        return *(const uint32_t *)((const char *)s.T[k] + o + 128 * n);
    };
    uint32_t u = at(0, e & 65535) - at(0, e >> 16) - at(1, c & 65535) + at(1, c >> 16) +
                 6 * WSUM * 0x01010101u;
    a = u & LO;
    b = u >> 8 & LO;
}

// window sums + BIAS at columns x, x + 1, x + 2 (x = 0..255) and z .. z + 3 (any z): z and z +
// 2 in A, z + 1 and z + 3 in B
__device__ static inline void trio(const Sh &s, int x, int z, uint32_t *A, uint32_t *B)
{
    const uint32_t q = OFS(z) * 0x00010001u;
    for (int k = 0; k < 3; k++) A[k] = B[k] = 0;
    for (int i = 0; i < W + 2; i++) {
        uint64_t c = s.col[x + i];
        uint32_t o[2] = {(uint32_t)c + q, (uint32_t)(c >> 32) + q}, a, b;
        // (b & 3) + (z & 3) > 3: one word further. Word 63 + 63 + 1 = 127 at most
        for (int k = 0; k < 2; k++) {
            uint32_t h = o[k] & 0x08000800u;
            o[k] = o[k] - h + (h >> 9);
        }
        colSum(s, o[0], o[1], 0, a, b);
        for (int k = 0; k < 3; k++)
            if (i >= k && i - k < W) {
                A[k] += WT(i - k) * a;
                B[k] += WT(i - k) * b;
            }
    }
}

// one running window sum over x. i = column number modulo UN; a = sums of the column that
// comes in
struct Slide {
    uint32_t u[UN];
    // p[(x + j) % 4] = box sum of the columns x + j .. x + j + 3, j = 0..3; u[(x + j) % 4] =
    // column x + j, j = 3..6
    uint32_t p[UN];

    __device__ inline uint32_t start(const uint32_t *a)
    {
        uint32_t r = 0;
        for (int j = 0; j < 4; j++) {
            p[j] = a[j] + a[j + 1] + a[j + 2] + a[j + 3];
            r += p[j];
            u[(j + 3) & 3] = a[j + 3];
        }
        return r;
    }

    __device__ inline void step(uint32_t &r, int i, uint32_t a)
    {
        int j = (i + 3) & 3;
        uint32_t q = p[j] + a - u[j];
        u[j] = a;
        r += q - p[i];
        p[i] = q;
    }
};

// Step 2: all windows of one copy with a sum <= tA. A block is one copy of one seed.
// rule 0: without those next to a window that is the lowest of its 3 x 3 neighbours (that one is
// looked up anyway), 1: only the lowest ones, 2: all
__global__ void scanK(const Oct *oc, int tA, int rule, uint32_t *cnt, uint32_t cap, Win *win)
{
    __shared__ Sh s;
    const int t = threadIdx.x, N = blockDim.x, sd = blockIdx.x >> 1, side = blockIdx.x & 1;
    const Oct *oo = oc + (long)sd * NOCT + side;
    tables(s, oo[0], oo[2]);
    // the running sums start at 0x7fff - T: bit 15 of a field stays 0 exactly when window sum
    // + BIAS <= T
    const int T = tA + BIAS < -1 ? -1 : tA + BIAS > 2 * BIAS ? 2 * BIAS : tA + BIAS;
    const uint32_t K = (uint32_t)(0x7fff - T) * 0x00010001u, H = 0x80008000u, q = t * 0x00040004u;
    Slide ra[ZW], rb[ZW];
    uint32_t A[ZW], B[ZW];
    {
        uint32_t a[ZW][W], b[ZW][W];
        for (int i = 0; i < W; i++) {
            uint64_t c = s.col[i];
            uint32_t e = (uint32_t)c + q, f = (uint32_t)(c >> 32) + q;
            for (int n = 0; n < ZW; n++) colSum(s, e, f, n, a[n][i], b[n][i]);
        }
        for (int n = 0; n < ZW; n++) {
            A[n] = K + ra[n].start(a[n]);
            B[n] = K + rb[n].start(b[n]);
        }
    }
    for (int x = 0; x < 256; x += UN) {
        uint64_t c[UN];
#pragma unroll
        for (int i = 0; i < UN; i++) c[i] = s.col[x + W + i];
#pragma unroll
        for (int i = 0; i < UN; i++) {
            uint32_t f = H;
            for (int n = 0; n < ZW; n++) f &= A[n] & B[n];
            // rare: a window on the list
            if (f != H && x + i < 256) {
                uint32_t k = atomicAdd(&s.n, 1u);
                if (k < LIST) s.list[k] = (x + i) << 8 | t;
            }
            uint32_t e = (uint32_t)c[i] + q, g = (uint32_t)(c[i] >> 32) + q;
            for (int n = 0; n < ZW; n++) {
                uint32_t a, b;
                colSum(s, e, g, n, a, b);
                ra[n].step(A[n], i, a);
                rb[n].step(B[n], i, b);
            }
        }
    }
    __syncthreads();
    // exact values and neighbours for the places on the list; if the list was too short, for
    // all places
    const bool all = s.n > LIST;
    const int m = all ? 256 * N : s.n;
    for (int k = t; k < m; k += N) {
        const int l = all ? (k / N) << 8 | t : s.list[k], x = l >> 8;
        for (int h = 0; h < 2 * ZW; h++) {
            const int z = 4 * (l & 255) + 128 * (h >> 1) + 2 * (h & 1) - 1;
            uint32_t A[3], B[3];
            trio(s, (x - 1) & 255, z & 255, A, B);
            for (int n = 1; n < 3; n++) {
                auto get = [&](int d, int y) {
                    return (int)((y & 1 ? B[d] : A[d]) >> (y & 2 ? 16 : 0) & 65535);
                };
                const int v = get(1, n);
                if (v > T) continue;
                bool low = true;
                if (rule < 2)
                    for (int d = 0; d < 3; d++)
                        for (int y = n - 1; y < n + 2; y++) {
                            const int u = get(d, y);
                            if (u >= v) continue;
                            if (rule == 1) {
                                low = false;
                                continue;
                            }
                            // rule 0: is this lower neighbour the lowest of its own neighbours?
                            uint32_t C[3], D[3];
                            trio(s, (x + d - 2) & 255, (z + y - 1) & 255, C, D);
                            int m = 65535;
                            for (int i = 0; i < 3; i++) {
                                const int e = C[i] & 65535, f = C[i] >> 16, g = D[i] & 65535;
                                m = e < m ? e : m;
                                m = f < m ? f : m;
                                m = g < m ? g : m;
                            }
                            if (m >= u) low = false;
                        }
                if (low) {
                    uint32_t c = atomicAdd(cnt, 1u);
                    if (c < cap)
                        win[c] = Win{sd, (uint8_t)x, (uint8_t)(z + n), (uint8_t)side,
                                     (int16_t)(v - BIAS)};
                }
            }
        }
    }
}

#define WC ((W - 1) / 2.) // the nodes of a window are w.x .. w.x + W - 1

// Step 3: all repeats of a window, looked up in the other copy (lowest of the 3 x 3 windows there).
// A block is one window, a thread one repeat along z
__global__ void repK(const Oct *oc, const Win *win, int tS, uint32_t *cnt, uint32_t cap, Cand *cd,
                     uint8_t *need)
{
    __shared__ Sh s;
    __shared__ double xq[2 * RMAX], zq[2 * RMAX];
    __shared__ int bx[2 * RMAX], bz[2 * RMAX];
    const int t = threadIdx.x, N = blockDim.x;
    const Win w = win[blockIdx.x];
    const Oct *oo = oc + (long)w.s * NOCT, &a = oo[w.side], &b = oo[1 - w.side];
    tables(s, b, oo[3 - w.side]);
    // p, q: positions in units of 16 blocks. f, g: the same in lattice cells of the other copy. The
    // cells of copy B are r times smaller
    const double r = 337. / 331.;
    for (int i = t; i < 2 * RMAX; i += N) {
        const int ri = i - RMAX;
        double p = (w.x + WC + 256. * ri - a.a) * 512., q = (w.z + WC + 256. * ri - a.c) * 512.;
        if (w.side) {
            p /= r;
            q /= r;
        }
        xq[i] = p;
        zq[i] = q;
        double f = p / 512., g = q / 512.;
        if (!w.side) {
            f *= r;
            g *= r;
        }
        bx[i] = fabs(p) > XMAX ? -1 : (int)floor(f + b.a - WC + .5) & 255;
        bz[i] = fabs(q) > XMAX ? -1 : (int)floor(g + b.c - WC + .5) & 255;
    }
    __syncthreads();
    const int T = tS - w.v + BIAS;
    for (int j = t; j < 2 * RMAX; j += N) {
        if (bz[j] < 0) continue;
        for (int i = 0; i < 2 * RMAX; i++) {
            if (bx[i] < 0) continue;
            uint32_t A[3], B[3];
            trio(s, (bx[i] - 1) & 255, (bz[j] - 1) & 255, A, B);
            int m = 65535;
            for (int d = 0; d < 3; d++) {
                const int e = A[d] & 65535, f = A[d] >> 16, g = B[d] & 65535;
                m = e < m ? e : m;
                m = f < m ? f : m;
                m = g < m ? g : m;
            }
            if (m <= T) {
                uint32_t c = atomicAdd(cnt, 1u);
                if (c < cap) {
                    cd[c] = Cand{w.s, w.v + m - BIAS, xq[i], zq[j]};
                    need[w.s] = 1;
                }
            }
        }
    }
}
