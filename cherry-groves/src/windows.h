// Step 3: windows of lattice nodes with high weirdness, and pairs of them.
//
// A cherry grove needs weirdness above 0.27 or 0.4, and only few places have that. Weirdness is the
// sum of two copies, A and B, so a grove is where a high spot of A lies on a high spot of B. For
// each copy, the values of layers 1 and 2 are summed over windows of nodes, and every good window
// of A is paired with every window of B that is good enough together with it. Step 4 works out
// where in the world the two windows of a pair lie on each other.
#pragma once
#include "noise.h"

// a pair: seed number in the batch, sum of the two windows, window xa, za of copy A and xb, zb of
// copy B. Windows start at the lattice nodes 2 xa, 2 za
struct Pair {
    uint32_t s;
    float v;
    uint8_t xa, za, xb, zb;
};

// a place in the world: seed number in the batch, score, position in units of 4 blocks / 65536
struct Cand {
    int s;
    float v;
    int64_t x, z;
};

// ---- windows ------------------------------------------------------------------
// The value of a lattice node is the noise there:
//     wt (1 - s) f gy(b0 + z) + wt s (f - 1) gy(b1 + z)
// with f = slice height, s = fade(f) and gy = the y part of the gradient. A window is N1 x N1 nodes
// of layer 1 with pyramid weights 1 2 3 .. 3 2 1 in both directions, plus the N2 x N2 nodes of
// layer 2 (half as far apart) over the same place, each divided by the sum of its weights. Windows
// start at every second node of layer 1: 128 x 128 per copy.
//
// Sums over z come from tables, one per copy, layer and corner b0, b1. Two windows, z and z + 2,
// share a 32-bit word: 16 bits each, never below 0, below 2^15.
//   layer 1: word (j & 3) * 128 + (j >> 2) = sum from node j | sum from node j + 2 << 16
//   layer 2: word (j & 7) * 64 + (j >> 3)  = sum from node j | sum from node j + 4 << 16
// Both stand twice in a row, so a thread can add its own number without a wrap.
#define LCAP 256      // windows per copy
#define PCAP 1024     // pairs per seed
#define SCALE 25000.f // units per 1.0 of noise

// what a block keeps in shared memory. gy is only there while the tables are built, then the lists
// of windows L and pairs P take its place
struct ScanSh {
    uint32_t T[2][4][512];
    uint32_t col[2][2][288];

    union {
        uint8_t gy[4][288];

        struct {
            uint32_t L[2][LCAP];
            uint16_t P[PCAP];
        };
    };

    uint32_t n[2], np, slot;
};

// y part of the gradient + 1 for the 4 hashes in p:
// 0-1 -> 2, 2-3 -> 0, 4-7 -> 1, even 8-14 -> 2, odd 9-15 -> 0
HD static inline uint32_t grad4(uint32_t p)
{
    uint32_t a = p >> 1, b = p >> 2, c = p >> 3, one = b & ~c & 0x01010101u,
             neg = (c & p) | (~c & a), two = (c | ~b) & ~neg & 0x01010101u;
    return one | two << 1;
}

// the pyramid of N is a box of WA(N) applied after a box of WB(N)
#define WA(N) (((N) + 1) / 2)
#define WB(N) ((N) + 1 - WA(N))
#define WSUM(N) (WA(N) * WB(N))

// running window sum over x: r = sum over the last WB box sums p, each over the last WA
// columns u
template <int N>
struct Slide {
    uint32_t u[WA(N)], p[WB(N)], b, r;

    __device__ inline Slide() : b(0), r(0)
    {
#pragma unroll
        for (int i = 0; i < WA(N); i++) u[i] = 0;
#pragma unroll
        for (int i = 0; i < WB(N); i++) p[i] = 0;
    }

    __device__ inline void push(uint32_t c)
    {
        b += c - u[0];
        r += b - p[0];
#pragma unroll
        for (int i = 0; i + 1 < WA(N); i++) u[i] = u[i + 1];
        u[WA(N) - 1] = c;
#pragma unroll
        for (int i = 0; i + 1 < WB(N); i++) p[i] = p[i + 1];
        p[WB(N) - 1] = b;
    }
};

// smallest value of a window (-tA), and of the two windows of a pair together (-tS)
struct ScanP {
    float tA, tS;
};

// A block does one seed with 128 threads: 0-63 copy A, 64-127 copy B, two windows in z each.
// stat: counters for the report
template <int N1, int N2>
__device__ static inline void scan(ScanSh &sh, const Oct *oc, ScanP pr, uint32_t *cnt, uint32_t cap,
                                   Pair *out, uint32_t *stat)
{
    const uint32_t t = threadIdx.x, side = t >> 6, u = t & 63, sd = blockIdx.x;
    const Oct *oo = oc + (long)sd * NOCT;
    for (int i = t; i < 4 * 72; i += 128) {
        const int k = i / 72;
        ((uint32_t *)sh.gy[k])[i % 72] = grad4(((const uint32_t *)oo[k].p)[i % 72 & 63]);
    }
    if (t == 0) sh.n[0] = sh.n[1] = sh.np = 0;
    // constants of the tables: node value * SCALE / (sum of the weights)^2 per corner. bias = what
    // is added to a window sum so that nothing is below 0
    int bias[2] = {0, 0};
    float ca[4], cb[4];
    int ba[4], bb[4];
    uint32_t dx[2], dz[2];
    for (int k = 0; k < 4; k++) {
        const int w = k < 2 ? WSUM(N1) : WSUM(N2);
        const float f = oo[k].f, s = fade(f), q = .634921f * SCALE / (w * w);
        ca[k] = q * (1.f - s) * f;
        cb[k] = q * s * (f - 1.f);
        ba[k] = (int)ceilf(ca[k] * w) + 1;
        bb[k] = (int)ceilf(-cb[k] * w) + 1;
        bias[k & 1] += w * (ba[k] + bb[k]);
    }
    // node of layer 2 where its window starts for window 0 of layer 1: the centres lie as close
    // together as they can
    for (int c = 0; c < 2; c++) {
        const uint64_t o = ((uint64_t)(N1 - 1) << 56) - ((uint64_t)(N2 - 1) << 55) + (1ull << 55);
        dx[c] = (uint32_t)((o - 2 * oo[c].a + oo[2 + c].a) >> 56);
        dz[c] = (uint32_t)((o - 2 * oo[c].c + oo[2 + c].c) >> 56);
    }
    __syncthreads();
    for (int k = 0; k < 4; k++)
        for (int j = t; j < 256; j += 128) {
            int a = 0, n = k < 2 ? N1 : N2;
            const uint8_t *g = sh.gy[k] + j;
            for (int i = 0; i < n; i++) a += (i < n - 1 - i ? i + 1 : n - i) * ((int)g[i] - 1);
            const uint16_t v[2] = {(uint16_t)((int)floorf(ca[k] * a + .5f) + ba[k]),
                                   (uint16_t)((int)floorf(cb[k] * a + .5f) + bb[k])};
            for (int e = 0; e < 2; e++) {
                uint16_t *T = (uint16_t *)sh.T[k & 1][(k & 2) + e];
                if (k < 2) {
                    const int p = (j & 3) * 128 + (j >> 2), m = (j - 2) & 255,
                              q = (m & 3) * 128 + (m >> 2);
                    T[2 * p] = T[2 * p + 128] = v[e];
                    T[2 * q + 1] = T[2 * q + 129] = v[e];
                } else {
                    const int p = (j & 7) * 64 + (j >> 3), m = (j - 4) & 255,
                              q = (m & 7) * 64 + (m >> 3);
                    T[2 * p] = T[2 * p + 64] = v[e];
                    T[2 * q + 1] = T[2 * q + 65] = v[e];
                }
            }
        }
    // columns: byte offsets into the tables of the two corners
    for (int k = 0; k < 4; k++)
        for (int x = t; x < 288; x += 128) {
            const Oct &o = oo[k];
            const uint32_t a = o.p[x & 255] + o.h, z = k < 2 ? 0 : dz[k & 1],
                           b0 = (o.p[a & 255] + z) & 255, b1 = (o.p[(a + 1) & 255] + z) & 255;
            const uint32_t p = k < 2 ? (b0 & 3) * 128 + (b0 >> 2) : (b0 & 7) * 64 + (b0 >> 3),
                           q = k < 2 ? (b1 & 3) * 128 + (b1 >> 2) : (b1 & 7) * 64 + (b1 >> 3);
            sh.col[k & 1][k >> 1][x] = p * 4 | (q * 4 + 2048) << 16;
        }
    __syncthreads();
    // the windows. The running sums start at 2^15 - limit, so bit 15 of a field is 1 exactly when
    // the window sum reaches the limit
    {
        int T = (int)ceilf(pr.tA * SCALE) + bias[side];
        T = T < 1 ? 1 : T > 32767 ? 32767 : T;
        const uint32_t K = (uint32_t)(32768 - T) * 0x00010001u;
        const int back = T - 32768 - bias[side];
        const uint32_t *c1 = sh.col[side][0], *c2 = sh.col[side][1];
        const char *t1 = (const char *)(sh.T[side][0] + u),
                   *t2 = (const char *)(sh.T[side][2] + (u & 31));
        const uint32_t d = dx[side];
        Slide<N1> r1;
        Slide<N2> r2;
#define COLSUM(T, c) \
    (*(const uint32_t *)((T) + ((c) & 65535)) + *(const uint32_t *)((T) + ((c) >> 16)))
#pragma unroll
        for (int i = 0; i < N1; i++) {
            const uint32_t c = c1[i];
            r1.push(COLSUM(t1, c));
        }
#pragma unroll
        for (int i = 0; i < N2; i++) {
            const uint32_t c = c2[d + i];
            r2.push(COLSUM(t2, c));
        }
        for (uint32_t ix = 0; ix < 128; ix++) {
            const uint32_t r = K + r1.r + r2.r;
            if (r & 0x80008000u)
                for (int h = 0; h < 2; h++) {
                    const uint32_t v = r >> (16 * h) & 65535;
                    if (v >> 15) {
                        const uint32_t k = atomicAdd(&sh.n[side], 1u);
                        if (k < LCAP)
                            sh.L[side][k] =
                                ix << 24 | (2 * u + h) << 16 | (uint16_t)(int16_t)((int)v + back);
                    }
                }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint32_t c = c1[2 * ix + N1 + i];
                r1.push(COLSUM(t1, c));
            }
            const uint32_t *q = c2 + ((d + 4 * ix) & 255) + N2;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t c = q[i];
                r2.push(COLSUM(t2, c));
            }
        }
    }
    __syncthreads();
    // pairs
    const uint32_t nA = sh.n[0] < LCAP ? sh.n[0] : LCAP, nB = sh.n[1] < LCAP ? sh.n[1] : LCAP,
                   nn = nA * nB;
    const int tS = (int)ceilf(pr.tS * SCALE);
    for (uint32_t q = t; q < nn; q += 128) {
        const uint32_t i = q / nB, j = q - i * nB;
        if ((int)(int16_t)sh.L[0][i] + (int16_t)sh.L[1][j] >= tS) {
            const uint32_t k = atomicAdd(&sh.np, 1u);
            if (k < PCAP) sh.P[k] = (uint16_t)(i << 8 | j);
            // rare: straight to the big list
            else {
                const uint32_t a = sh.L[0][i], b = sh.L[1][j], c = atomicAdd(cnt, 1u);
                if (c < cap)
                    out[c] = Pair{sd,
                                  ((int)(int16_t)a + (int16_t)b) / SCALE,
                                  (uint8_t)(a >> 24),
                                  (uint8_t)(a >> 16),
                                  (uint8_t)(b >> 24),
                                  (uint8_t)(b >> 16)};
            }
        }
    }
    __syncthreads();
    const uint32_t np = sh.np < PCAP ? sh.np : PCAP;
    if (t == 0) {
        sh.slot = np ? atomicAdd(cnt, np) : 0;
        atomicAdd(stat, sh.n[0]);
        atomicAdd(stat + 1, sh.n[1]);
        if (sh.n[0] > LCAP || sh.n[1] > LCAP) atomicAdd(stat + 2, 1u);
        if (sh.np > PCAP) atomicAdd(stat + 3, 1u);
    }
    __syncthreads();
    for (uint32_t i = t; i < np; i += 128) {
        const uint32_t k = sh.slot + i, a = sh.L[0][sh.P[i] >> 8], b = sh.L[1][sh.P[i] & 255];
        if (k < cap)
            out[k] = Pair{sd,
                          ((int)(int16_t)a + (int16_t)b) / SCALE,
                          (uint8_t)(a >> 24),
                          (uint8_t)(a >> 16),
                          (uint8_t)(b >> 24),
                          (uint8_t)(b >> 16)};
    }
}

// normal worlds
__global__ void scanN(const Oct *oc, ScanP pr, uint32_t *cnt, uint32_t cap, Pair *out,
                      uint32_t *stat)
{
    __shared__ ScanSh sh;
    scan<7, 14>(sh, oc, pr, cnt, cap, out, stat);
}

// Large Biomes
__global__ void scanL(const Oct *oc, ScanP pr, uint32_t *cnt, uint32_t cap, Pair *out,
                      uint32_t *stat)
{
    __shared__ ScanSh sh;
    scan<9, 18>(sh, oc, pr, cnt, cap, out, stat);
}
