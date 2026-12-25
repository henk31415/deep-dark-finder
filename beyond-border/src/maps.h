// Steps 4 to 6: maps around the candidates, from a quick look to a count with nearly all layers.
#pragma once
#include "windows.h"
#include "share_table.h"
#include "link_table.h"

// pixels per side of the fine map, and their size in units of 16 blocks
#define FN 256
#define FSTEP 32
// table of the fine map: erosion -1.2 .. 0 and continentalness -0.3 .. 1.6 in steps of 0.0025
#define LE 480
#define LC 760
// table of step 6: continentalness -0.2 .. 1.6 and erosion -1.2 .. 0 in steps of 0.005,
// weirdness -1.4 .. 1.4 in steps of 0.01
#define LC3 360
#define LE3 240
#define LW3 280

// ---- patches on the card ------------------------------------------------------
// Union-find on the pixels of a map: L[i] = i for a root, else a smaller pixel of the same patch.
// Reads may be out of date, because other threads link at the same time. That is harmless: a link
// is only made by atomicMin on a root, and the loop goes on when somebody else was first.
#define NOPX 0xFFFFFFFFu

HD static inline uint32_t root(const uint32_t *L, uint32_t a)
{
    for (;;) {
        uint32_t b = *(const volatile uint32_t *)(L + a);
        if (b == a || b >> 31) return a;
        a = b;
    }
}

__device__ static inline void unite(uint32_t *L, uint32_t a, uint32_t b)
{
    for (;;) {
        a = root(L, a);
        b = root(L, b);
        if (a == b) return;
        if (a < b) {
            uint32_t t = a;
            a = b;
            b = t;
        }
        uint32_t o = atomicMin(L + a, b);
        if (o == a) return;
        a = o;
    }
}

// a cell of the fine map that step 6 draws: place, column, row
struct FCell {
    int pl;
    short i, j;
};

// a place found by the coarse map: seed number, size of the patch, centre in units of 16 blocks
struct Place {
    int s;
    float coarse;
    double x, z;
};

// the same for the coarse map, and how many of these maps fit into the pixel buffer
#define GN 64
#define GSTEP 128
#define CCAP(P) ((P) / (GN * GN))
static_assert(COLN == 16 && GN == 64, "coarseK needs 4 x 16 pixels per column");

// Step 4a, a first look at a candidate, from the biggest layer of erosion and of continentalness
// only: 16 x 16 pixels of 5120 blocks. It goes on if the deep dark share (table pt) of all pixels
// with a share of 0.4 or more adds up to at least lim. 2 candidates per block, a thread per column.
#define FN1 16
#define FSTEP1 320

struct Steps1 {
    uint64_t v[4];
    float f[4];
};

__global__ void firstK(const Oct *oc, const Cand *cd, uint32_t nc, const Fix *fx, Steps1 st,
                       const float *pt, uint32_t lim, uint32_t *cnt, Cand *out, uint8_t *need)
{
    const uint32_t t = threadIdx.x, pi = blockIdx.x * 2u + (t >> 4), x = t & 15;
    uint32_t sum = 0;
    if (pi < nc) {
        const Oct *q = oc + (long)cd[pi].s * NOCT;
        const Fix *b = fx + pi * 4l;
        float e[FN1];
        uint32_t ea[4] = {0, 0, 0, 0};
        bool any = false;
#define FADD(l, wt)                                                                         \
    addColN<FN1>(e, q[l].p, q[l].g, q[l].h, q[l].f, b[l].x + (uint64_t)x * st.v[l], b[l].z, \
                 (int)(st.v[l] >> 56), st.f[l], wt);
#pragma unroll
        for (int n = 0; n < FN1; n++) e[n] = 0;
#pragma unroll 1
        for (int l = 0; l < 2; l++) FADD(l, .71685f)
#pragma unroll
        for (int n = 0; n < FN1; n++) {
            int a = 255;
            if (e[n] < 0.05f) {
                a = (int)floorf((e[n] + 1.f) / .025f);
                a = a < 0 ? 0 : a > PT_NE - 1 ? PT_NE - 1 : a;
                any = true;
            }
            ea[n >> 2] |= (uint32_t)a << (n & 3) * 8;
            e[n] = 0;
        }
        if (any) {
#pragma unroll 1
            for (int l = 2; l < 4; l++) FADD(l, .75147f)
#pragma unroll
            for (int n = 0; n < FN1; n++) {
                const uint32_t a = ea[n >> 2] >> (n & 3) * 8 & 255;
                if (a < 255) {
                    int d = (int)floorf((e[n] + .6f) / .05f);
                    d = d < 0 ? 0 : d > PT_NC - 1 ? PT_NC - 1 : d;
                    const int u = (int)(pt[a * PT_NC + d] * 200);
                    if (u >= 80) sum += u;
                }
            }
        }
    }
    // a block is one warp, so threads 0-15 and 16-31 can add up their columns with shuffles
#pragma unroll
    for (uint32_t k = 1; k < 16; k <<= 1) sum += __shfl_sync(~0u, sum, t ^ k);
    if (x == 0 && pi < nc && sum >= lim) {
        out[atomicAdd(cnt, 1u)] = cd[pi];
        need[cd[pi].s] = 1;
    }
}

// Step 4b, a quick look at a candidate before its coarse map: 24 x 24 pixels of 4096 blocks around
// it, without the third continentalness layer. It goes on if
//     largest patch + 1.5 x everything in the inner 20 x 20 pixels
// reaches a limit (-t3, million blocks). Pixels count from a deep dark share of 0.4 on.
// 4 candidates per block, 48 threads each: 24 columns x 2 pieces of 12 pixels
#define QN 24

// per layer: pixel step, and the distance from the first pixel of the coarse map to the first pixel
// of this map
struct StepsQ {
    uint64_t v[8], o[8];
    float f[8];
};

__global__ void quickK(const Oct *oc, const Cand *cd, uint32_t nc, const Fix *fx, StepsQ st,
                       const float *pt, uint32_t lim, uint32_t *cnt, int *ls)
{
    __shared__ uint8_t PX[4][QN * QN];
    __shared__ uint32_t LL[4][QN * QN], sum[4], hit[4];
    const int t = threadIdx.x, w = t / 48, x = t % 24, zs = t % 48 < 24 ? 0 : 12, i0 = zs * QN + x;
    const uint32_t pi = blockIdx.x * 4u + w;
    const bool on = pi < nc;
    uint8_t *px = PX[w];
    uint32_t *L = LL[w];
    int v[12];
    uint32_t in = 0;
#pragma unroll
    for (int n = 0; n < 12; n++) v[n] = 0;
    if (t % 48 == 0) sum[w] = hit[w] = 0;
    if (on) {
        const Oct *q = oc + (long)cd[pi].s * NOCT;
        const Fix *b = fx + pi * 10l;
        float e[12];
        uint32_t ea[3] = {0, 0, 0}, r = NOPX;
        bool any = false;
#define QADD(l, wt)                                                                          \
    addColN<12>(e, q[l].p, q[l].g, q[l].h, q[l].f, b[l].x + st.o[l] + (uint64_t)x * st.v[l], \
                b[l].z + st.o[l] + (uint64_t)zs * st.v[l], (int)(st.v[l] >> 56), st.f[l], wt)
#pragma unroll
        for (int n = 0; n < 12; n++) e[n] = 0;
#pragma unroll 1
        for (int l = 0; l < 6; l++) {
            if (l == 2) l = 4;
            QADD(l, l < 2 ? .71685f : .35842f);
        }
#pragma unroll
        for (int n = 0; n < 12; n++) {
            int a = 255;
            if (e[n] < 0.05f) {
                a = (int)floorf((e[n] + 1.f) / .025f);
                a = a < 0 ? 0 : a > PT_NE - 1 ? PT_NE - 1 : a;
                any = true;
            }
            ea[n >> 2] |= (uint32_t)a << (n & 3) * 8;
            e[n] = 0;
        }
        if (any)
#pragma unroll 1
            for (int l = 2; l < 8; l++) {
                if (l == 4) l = 6;
                QADD(l, l < 4 ? .75147f : .37573f);
            }
#pragma unroll
        for (int n = 0; n < 12; n++) {
            int u = 0;
            const uint32_t a = ea[n >> 2] >> (n & 3) * 8 & 255;
            if (a < 255) {
                int d = (int)floorf((e[n] + .6f) / .05f);
                d = d < 0 ? 0 : d > PT_NC - 1 ? PT_NC - 1 : d;
                u = (int)(pt[a * PT_NC + d] * 200);
            }
            const uint32_t i = i0 + n * QN;
            const int z = zs + n;
            v[n] = u;
            px[i] = u;
            if (u < 80)
                r = NOPX;
            else {
                if (r == NOPX) r = i;
                if (x >= 2 && x < 22 && z >= 2 && z < 22) in += u;
            }
            L[i] = r;
        }
    }
    // sum is set to 0 before this, added to after it
    __syncthreads();
    atomicAdd(&sum[w], in);
    // patches as in coarseK
#pragma unroll
    for (int n = 0; n < 12; n++)
        if (v[n] >= 80) {
            const uint32_t i = i0 + n * QN;
            if (!n && zs && px[i - QN] >= 80) unite(L, i, i - QN);
            if (x && px[i - 1] >= 80 && !(n && v[n - (n > 0)] >= 80 && px[i - 1 - QN] >= 80))
                unite(L, i, i - 1);
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 12; n++)
        if (v[n] >= 80) {
            const uint32_t i = i0 + n * QN, a = root(L, i);
            L[i] = a == i ? 0x80000000u | (uint32_t)v[n] : a;
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 12; n++)
        if (v[n] >= 80) {
            const uint32_t a = L[i0 + n * QN];
            if (!(a >> 31)) atomicAdd(&L[a], (uint32_t)v[n]);
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 12; n++)
        if (v[n] >= 80) {
            const uint32_t a = L[i0 + n * QN];
            if (a >> 31 && 2 * (a & 0x7FFFFFFFu) + 3 * sum[w] >= lim) hit[w] = 1;
        }
    __syncthreads();
    if (t % 48 == 0 && on && hit[w]) ls[atomicAdd(cnt, 1u)] = pi;
}

// Step 4c, the coarse map: 64 x 64 pixels of 2048 blocks, from erosion layers 1-2 and
// continentalness layers 1-3. One candidate (todo[block]) per block, 256 threads: 64 columns x 4
// pieces of 16 pixels. Finds the largest patch (4 neighbours) in shared memory. Only a map where
//     4 x patch + wq x total
// reaches 4 x lim is written out: to maps[slot], with its number in ls[slot] and its total in
// tot[slot]. More than cap of them: counted, not written.
//
// Table tb has per bin of erosion and continentalness:
//   low byte   the deep dark share (0 .. 200) if the pixel can belong to a patch, else 0. It can
//              when its link is good enough: the chance that deep dark joins it to its neighbour
//              (-tl)
//   high byte  its link, which counts for the total of the inner 48 x 48 pixels
__global__ void coarseK(const Oct *oc, const Cand *cd, const int *todo, const Fix *fx, Steps st,
                        const uint16_t *tb, uint32_t lim, uint32_t wq, uint32_t *cnt, uint32_t cap,
                        int *ls, uint32_t *tot, uint8_t *maps)
{
    __shared__ uint8_t px[GN * GN];
    __shared__ uint32_t L[GN * GN], hit, slot, sum;
    const int pi = todo[blockIdx.x], t = threadIdx.x, x = t & 63, zs = t >> 6 << 4;
    const Oct *q = oc + (long)cd[pi].s * NOCT;
    const Fix *b = fx + pi * 10l;
    float e[16];
    int v[16];
    uint32_t ea[4] = {0, 0, 0, 0};
    bool any = false;
#define CADD(l, wt)                                                                  \
    addCol(e, q[l], b[l].x + (uint64_t)x * st.v[l], b[l].z + (uint64_t)zs * st.v[l], \
           (int)(st.v[l] >> 56), st.f[l], wt)
#pragma unroll
    for (int n = 0; n < 16; n++) e[n] = 0;
#pragma unroll 1
    for (int l = 0; l < 6; l++) {
        if (l == 2) l = 4;
        CADD(l, l < 2 ? .71685f : .35842f);
    }
#pragma unroll
    for (int n = 0; n < 16; n++) {
        int a = 255;
        if (e[n] < 0.05f) {
            a = (int)floorf((e[n] + 1.f) / .025f);
            a = a < 0 ? 0 : a > PT_NE - 1 ? PT_NE - 1 : a;
            any = true;
        }
        ea[n >> 2] |= (uint32_t)a << (n & 3) * 8;
        e[n] = 0;
    }
    if (any)
#pragma unroll 1
        for (int l = 2; l < 10; l++) {
            if (l == 4) l = 6;
            CADD(l, l < 4 ? .75147f : .37573f);
        }
    const int i0 = zs * GN + x;
    uint32_t r = NOPX, in = 0;
    if (t == 0) hit = sum = 0;
#pragma unroll
    for (int n = 0; n < 16; n++) {
        uint32_t u = 0;
        const uint32_t a = ea[n >> 2] >> (n & 3) * 8 & 255;
        if (a < 255) {
            int d = (int)floorf((e[n] + .6f) / .05f);
            d = d < 0 ? 0 : d > PT_NC - 1 ? PT_NC - 1 : d;
            u = tb[a * PT_NC + d];
            const int z = zs + n;
            if (x >= 8 && x < 56 && z >= 8 && z < 56) in += u >> 8;
            u &= 255;
        }
        const uint32_t i = i0 + n * GN; // runs along z
        v[n] = u;
        px[i] = u;
        if (!u)
            r = NOPX;
        else if (r == NOPX)
            r = i;
        L[i] = r;
    }
    // sum is set to 0 before this, added to after it
    __syncthreads();
    if (wq) atomicAdd(&sum, in);
#pragma unroll
    for (int n = 0; n < 16; n++)
        if (v[n]) {
            const uint32_t i = i0 + n * GN;
            if (!n && zs && px[i - GN]) unite(L, i, i - GN);
            // else the pixel before has made this link
            if (x && px[i - 1] && !(n && v[n - (n > 0)] && px[i - 1 - GN])) unite(L, i, i - 1);
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 16; n++)
        if (v[n]) {
            const uint32_t i = i0 + n * GN, a = root(L, i);
            L[i] = a == i ? 0x80000000u | (uint32_t)v[n] : a;
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 16; n++)
        if (v[n]) {
            const uint32_t a = L[i0 + n * GN];
            if (!(a >> 31)) atomicAdd(&L[a], (uint32_t)v[n]);
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 16; n++)
        if (v[n]) {
            const uint32_t a = L[i0 + n * GN];
            if (a >> 31 && 4 * (a & 0x7FFFFFFFu) + wq * sum >= 4 * lim) hit = 1;
        }
    __syncthreads();
    if (!hit) return;
    if (t == 0) {
        slot = atomicAdd(cnt, 1u);
        if (slot < cap) {
            ls[slot] = pi;
            tot[slot] = sum;
        }
    }
    __syncthreads();
    if (slot < cap) {
        uint8_t *o = maps + (long)slot * (GN * GN) + i0;
#pragma unroll
        for (int n = 0; n < 16; n++) o[n * GN] = v[n];
    }
}

// Step 4d, the path map of a place: 256 x 256 pixels of 512 blocks, like the fine map, but from the
// 5 biggest layers only. Giants are lumps joined by thin links, so what matters is whether there is
// a way through. Table lp has per bin of erosion and continentalness: in the low 6 bits the deep
// dark share (0 .. 63), in the top 2 bits how good the link to the neighbours is (0 bad, 1 above
// -la, 2 above -lb). 16 blocks per place, a block does 256 columns of 16 pixels.
#define LPE 200 // erosion -1 .. 0 in steps of 0.005
#define LPC 140 // continentalness -0.4 .. 1 in steps of 0.01

__global__ void pathK(const Oct *oc, const Place *pl, const Fix *fx, Steps st, const uint8_t *lp,
                      uint8_t *px)
{
    const int pi = blockIdx.x >> 4, x = threadIdx.x, zs = (blockIdx.x & 15) << 4;
    const Oct *q = oc + (long)pl[pi].s * NOCT;
    const Fix *b = fx + pi * (long)NOCT;
    float e[16];
    uint32_t ea[4] = {0, 0, 0, 0};
    bool any = false;
#define PADD(l, wt)                                                                  \
    addCol(e, q[l], b[l].x + (uint64_t)x * st.v[l], b[l].z + (uint64_t)zs * st.v[l], \
           (int)(st.v[l] >> 56), st.f[l], wt);
#pragma unroll
    for (int n = 0; n < 16; n++) e[n] = 0;
#pragma unroll 1
    for (int l = 0; l < 6; l++) {
        if (l == 2) l = 4;
        PADD(l, l < 2 ? .71685f : .35842f)
    }
#pragma unroll
    for (int n = 0; n < 16; n++) {
        int a = 255;
        if (e[n] < 0.f) {
            a = (int)((e[n] + 1.f) * 200.f);
            a = a < 0 ? 0 : a > LPE - 1 ? LPE - 1 : a;
            any = true;
        }
        ea[n >> 2] |= (uint32_t)a << (n & 3) * 8;
        e[n] = 0;
    }
    if (any)
#pragma unroll 1
        for (int l = 2; l < 10; l++) {
            if (l == 4) l = 6;
            PADD(l, l < 4 ? .75147f : .37573f)
        }
    uint8_t *o = px + (long)pi * (FN * FN) + zs * FN + x;
#pragma unroll
    for (int n = 0; n < 16; n++) {
        int v = 0;
        const uint32_t a = ea[n >> 2] >> (n & 3) * 8 & 255;
        if (a < 255 && !(e[n] < -.4f)) {
            int d = (int)((e[n] + .4f) * 100.f);
            d = d > LPC - 1 ? LPC - 1 : d;
            v = lp[d * LPE + a];
        }
        o[n * FN] = v;
    }
}

// Step 5, the fine map: 256 x 256 pixels of 512 blocks, from erosion layers 1, 2, 4, 5 (layer 3 has
// weight 0) and continentalness layers 1-5. 16 blocks per place, a block does 256 columns of 16
// pixels
__global__ void fineK(const Oct *oc, const Place *pl, const Fix *fx, Steps st, const uint8_t *lut,
                      uint8_t *px)
{
    const int pi = blockIdx.x >> 4, x = threadIdx.x, zs = (blockIdx.x & 15) << 4;
    const Oct *q = oc + (long)pl[pi].s * NOCT;
    const Fix *b = fx + pi * (long)NOCT;
    float e[16], cc[16];
    bool any = false;
    const float we[5] = {.71685f, .35842f, 0, .08961f, .0448f},
                wc[5] = {.75147f, .37573f, .37573f, .18787f, .09393f};
#pragma unroll
    for (int n = 0; n < 16; n++) e[n] = cc[n] = 0;
    for (int l = 0; l < NOCT; l++)
        if (isE(l))
            addCol(e, q[l], b[l].x + (uint64_t)x * st.v[l], b[l].z + (uint64_t)zs * st.v[l],
                   (int)(st.v[l] >> 56), st.f[l], we[layer(l)]);
#pragma unroll
    for (int n = 0; n < 16; n++) any |= e[n] < 0.f;
    if (any)
        for (int l = 0; l < NOCT; l++)
            if (!isE(l))
                addCol(cc, q[l], b[l].x + (uint64_t)x * st.v[l], b[l].z + (uint64_t)zs * st.v[l],
                       (int)(st.v[l] >> 56), st.f[l], wc[layer(l)]);
    uint8_t *o = px + (long)pi * (FN * FN) + zs * FN + x;
#pragma unroll
    for (int n = 0; n < 16; n++) {
        int v = 0;
        if (e[n] < 0.f && !(cc[n] < -.3f)) {
            int a = (int)((e[n] + 1.2f) * 400.f), d = (int)((cc[n] + .3f) * 400.f);
            if (a < 0) a = 0;
            if (d > LC - 1) d = LC - 1;
            v = lut[d * LE + a];
        }
        o[n * FN] = v;
    }
}

struct Ctr {
    double x, z;
    int s;
};

struct Steps6 {
    uint64_t v[FO];
    float f[FO];
};

static_assert(COLN == 16 && LE3 < 255 && LC3 < 65535, "sizeK packs 16 pixels per column");

// Step 6, the count: cells of 16 x 16 pixels of 32 blocks, from the 30 noises that have a weight
// above 0.005. A warp does two cells, a lane one column x of one of them. b0: corner of the map of
// each place, per layer
__global__ void sizeK(const Oct *oc, const FCell *cl, uint32_t nc, const Fix *b0, Steps6 st,
                      const uint32_t *lut, uint32_t *bits)
{
    const uint32_t i = blockIdx.x * (uint32_t)blockDim.x + threadIdx.x, ci = i >> 4, x = i & 15;
    const bool on = ci < nc;
    uint32_t m = 0;
    if (on) {
        const FCell c = cl[ci];
        const Oct *q = oc + (long)c.pl * FO;
        const Fix *b = b0 + (long)c.pl * FO;
        const uint64_t X = c.i * 16 + x, Z = c.j * 16;
        float e[16];
        uint32_t ea[4] = {0, 0, 0, 0}, ca[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        bool any = false;
#define SADD(k)                                                                                \
    addCol(e, q[k], b[k].x + X * st.v[k], b[k].z + Z * st.v[k], (int)(st.v[k] >> 56), st.f[k], \
           fwt(k))
#pragma unroll
        for (int n = 0; n < 16; n++) e[n] = 0;
#pragma unroll 1
        for (int k = 0; k < 8; k++) SADD(k);
            // 255: never deep dark
#pragma unroll
        for (int n = 0; n < 16; n++) {
            int E = 255;
            if (!(e[n] > -.05f)) {
                E = (int)((e[n] + 1.2f) * 200.f);
                E = E < 0 ? 0 : E > LE3 - 1 ? LE3 - 1 : E;
                any = true;
            }
            ea[n >> 2] |= (uint32_t)E << (n & 3) * 8;
            e[n] = 0;
        }
        if (any) {
#pragma unroll 1
            for (int k = 8; k < 24; k++) SADD(k);
#pragma unroll
            for (int n = 0; n < 16; n++) {
                int d = 65535;
                if (!(e[n] < -.2f)) {
                    d = (int)((e[n] + .2f) * 200.f);
                    d = d > LC3 - 1 ? LC3 - 1 : d;
                }
                ca[n >> 1] |= (uint32_t)d << (n & 1) * 16;
                e[n] = 0;
            }
#pragma unroll 1
            for (int k = 24; k < FO; k++) SADD(k);
#pragma unroll
            for (int n = 0; n < 16; n++) {
                const uint32_t E = ea[n >> 2] >> (n & 3) * 8 & 255,
                               d = ca[n >> 1] >> (n & 1) * 16 & 65535;
                if (E < 255 && d < 65535) {
                    int v = (int)((e[n] + 1.4f) * 100.f);
                    v = v < 0 ? 0 : v > LW3 - 1 ? LW3 - 1 : v;
                    const uint32_t h = (d * LE3 + E) * LW3 + v;
                    m |= (lut[h >> 5] >> (h & 31) & 1) << n;
                }
            }
        }
    }
    // row n of a cell = bit n of its 16 lanes; two rows per word, as join expects
#pragma unroll
    for (int n = 0; n < 16; n += 2) {
        const uint32_t a = __ballot_sync(~0u, m >> n & 1), b = __ballot_sync(~0u, m >> (n + 1) & 1);
        if (on && x == 0) {
            const int s = i & 16;
            bits[ci * 8l + (n >> 1)] = (a >> s & 65535) | b >> s << 16;
        }
    }
}
