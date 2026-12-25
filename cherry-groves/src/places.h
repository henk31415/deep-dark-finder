// Steps 4 to 6: from the pairs of windows to places in the world, 8 x 8 points, and maps.
#pragma once
#include "windows.h"

// ---- places -------------------------------------------------------------------
//
// Step 4. The cells of copy B are smaller by 331 / 337, so the two copies lie differently at every
// repeat (131,072 blocks) of copy A. For a pair, this looks for the repeats m = -229 .. 229 in x
// where window B lies on window A within one node, and for the same in z. Every combination is a
// place in the world. Each lane takes a pair, goes through its places and takes the next pair.
//
// The place gets a score from its climate. Continentalness comes first, the survivors wait in a
// queue until 32 of them are there for erosion, humidity and temperature.
#define PCHUNK 128 // pairs per warp
#define PWARPS 4

// Score of a place = log of (how often giant groves have these values / how often any place has
// them), from simulated giants. One quadratic term each for the windows, and for continentalness,
// erosion, humidity and temperature of their two biggest layers. Beyond their middle (more land,
// drier) giants are not punished: v is cut off at lo and hi. The numbers are in climate_score.h
struct Term {
    float a, b, c, lo, hi;

    HD inline float operator()(float v) const
    {
        v = v < lo ? lo : v > hi ? hi : v;
        return (a * v + b) * v + c;
    }
};

// xm: edge of the search, n1: size of the windows, l1 and l2: limits of the score (-l1 -l2)
struct PlaceP {
    Geo g;
    int64_t xm;
    int n1;
    float l1, l2;
    Term w, C, E, H, T;
};

__global__ void placeK(const Oct *oc, const Pair *pr, uint32_t np, PlaceP pp, uint32_t *cnt,
                       uint32_t cap, Cand *out, uint32_t *stat)
{
    __shared__ uint32_t Q[PWARPS][6][64];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    uint32_t lt;
#ifdef __CUDA_ARCH__
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
#else
    lt = (1u << lane) - 1;
#endif
    uint32_t next = (blockIdx.x * PWARPS + wi) * PCHUNK, head = 0, tail = 0, seen = 0, late = 0;
    const uint32_t end = next + PCHUNK < np ? next + PCHUNK : np;
    uint32_t(*q)[64] = Q[wi];
    const float st = 256.f * 6.f / 331.f;
    uint32_t mx = 0, mz = 0, mz0 = 0, s = 0;
    int64_t X0 = 0, Z0 = 0;
    float dx = 0, dz = 0, w0 = 0;
    // the k-th repeat that may fit: first m with d + st * m >= 256 k - 1
    auto rep = [&](float d, int k) {
        return (int)ceilf((256 * k - 1 - d) / st);
    };
    // queue entries head .. head + m - 1
    auto rest = [&](uint32_t m) {
        bool p = false;
        Cand c = {};
        if (lane < m) {
            const uint32_t i = (head + lane) & 63;
            c.s = q[0][i];
            c.x = (int64_t)(q[1][i] | (uint64_t)q[2][i] << 32);
            c.z = (int64_t)(q[3][i] | (uint64_t)q[4][i] << 32);
            const Oct *o = oc + (long)c.s * NOCT;
            const Geo &g = pp.g;
            float v = 0, r = bitf(q[5][i]);
#pragma unroll 1
            for (int k = 6; k < 10; k++)
                addPt(v, o[k], c.x * g.F[k] + o[k].a, c.z * g.F[k] + o[k].c, g.wt[k >> 1]);
            r += pp.E(v);
            if (r >= pp.l1) {
                v = 0;
#pragma unroll 1
                for (int k = 24; k < 28; k++)
                    addPt(v, o[k], c.x * g.F[k] + o[k].a, c.z * g.F[k] + o[k].c, g.wt[k >> 1]);
                r += pp.H(v);
                if (r >= pp.l1) {
                    v = 0;
#pragma unroll 1
                    for (int k = 28; k < 32; k++)
                        addPt(v, o[k], c.x * g.F[k] + o[k].a, c.z * g.F[k] + o[k].c, g.wt[k >> 1]);
                    r += pp.T(v);
                    p = r >= pp.l2;
                    c.v = r;
                }
            }
        }
        __syncwarp();
        head += m;
        late += m;
        const uint32_t b = __ballot_sync(~0u, p);
        if (b) {
            uint32_t c0 = 0;
            if (lane == 0) c0 = atomicAdd(cnt, (uint32_t)__popc(b));
            c0 = __shfl_sync(~0u, c0, 0) + __popc(b & lt);
            if (p && c0 < cap) out[c0] = c;
        }
    };
    for (;;) {
        const uint32_t need = __ballot_sync(~0u, !mx);
        // not for every idle lane: filling up costs about as much as a place
        if (next < end && __popc(need) >= 6) {
            if (!mx) {
                const uint32_t i = next + __popc(need & lt);
                if (i < end) {
                    const Pair w = pr[i];
                    s = w.s;
                    w0 = pp.w(w.v);
                    const Oct &a = oc[(long)s * NOCT], &b = oc[(long)s * NOCT + 1];
                    // from the first node of a window to its centre
                    const uint64_t h = (uint64_t)(pp.n1 - 1) << 55;
                    // centre of window A at repeat 0
                    X0 = (int64_t)((((uint64_t)w.xa << 57) + h - a.a) >> 33);
                    Z0 = (int64_t)((((uint64_t)w.za << 57) + h - a.c) >> 33);
                    // distance from window B, in cells
                    dx = (float)(int64_t)(X0 * pp.g.F[1] + b.a - h - ((uint64_t)w.xb << 57)) *
                         0x1p-56f;
                    dz = (float)(int64_t)(Z0 * pp.g.F[1] + b.c - h - ((uint64_t)w.zb << 57)) *
                         0x1p-56f;
                    uint32_t A = 0, B = 0;
                    for (int k = -5; k <= 5; k++) {
                        int m = rep(dx, k);
                        int64_t p = X0 + ((int64_t)m << 31);
                        if (dx + st * m - 256 * k < 1 && p >= -pp.xm && p <= pp.xm)
                            A |= 1u << (k + 5);
                        m = rep(dz, k);
                        p = Z0 + ((int64_t)m << 31);
                        if (dz + st * m - 256 * k < 1 && p >= -pp.xm && p <= pp.xm)
                            B |= 1u << (k + 5);
                    }
                    mz = mz0 = B;
                    mx = B ? A : 0;
                }
            }
            next += __popc(need);
        }
        const uint32_t act = __ballot_sync(~0u, mx != 0);
        if (!act) {
            if (next >= end) break;
            continue;
        }
        bool p = false;
        int64_t x = 0, z = 0;
        float r = 0;
        seen += __popc(act);
        if (mx) {
            x = X0 + ((int64_t)rep(dx, __ffs(mx) - 6) << 31);
            z = Z0 + ((int64_t)rep(dz, __ffs(mz) - 6) << 31);
            mz &= mz - 1;
            if (!mz) {
                mx &= mx - 1;
                mz = mz0;
            }
            const Oct *o = oc + (long)s * NOCT;
            const Geo &g = pp.g;
            float v = 0;
#pragma unroll 1
            for (int k = 14; k < 18; k++)
                addPt(v, o[k], x * g.F[k] + o[k].a, z * g.F[k] + o[k].c, g.wt[k >> 1]);
            r = w0 + pp.C(v);
            p = r >= pp.l1;
        }
        const uint32_t b = __ballot_sync(~0u, p);
        if (p) {
            const uint32_t i = (tail + __popc(b & lt)) & 63;
            q[0][i] = s;
            q[1][i] = (uint32_t)x;
            q[2][i] = (uint32_t)((uint64_t)x >> 32);
            q[3][i] = (uint32_t)z;
            q[4][i] = (uint32_t)((uint64_t)z >> 32);
            q[5][i] = fbits(r);
        }
        tail += __popc(b);
        if (tail - head >= 32) {
            __syncwarp();
            rest(32);
        }
    }
    __syncwarp();
    rest(tail - head);
    if (lane == 0) {
        atomicAdd(stat + 4, seen);
        atomicAdd(stat + 5, late);
    }
}

// ---- the cherry rule ------------------------------------------------------------
// When is a place a cherry grove at y = 256? T, H: temperature and humidity, W, E, C: weirdness,
// erosion and continentalness
HD static inline bool warmDry(float T, float H)
{
    return T >= -.45f && T < .2f && (H < -.35f || (H < -.1f && T >= -.15f));
}

HD static inline bool cherry(float W, float E, float C)
{
    return W >= .2667f && (W >= .4f && W < .9333f ? (E >= -.375f && E < -.2225f && C >= .03f) ||
                                                        (C >= .3f && E >= -.2225f && E < .05f)
                                                  : C >= .3f && E >= -.78f && E < -.2225f);
}

// ---- 8 x 8 points ----------------------------------------------------------------
//
// Step 5: 8 x 8 points around a place with the whole cherry rule. A block does one place with 32
// threads: first the black fields of the chess board, and the white ones only if n0 of these are
// cherry. A place goes on if at least n1 of the 64 points are cherry. Its new centre is their
// middle.
struct PointP {
    Geo g;
    int64_t step;
    int n0, n1;
};

// adds noises k0 .. k1 - 1 at x, z to v
#define PTS(v, k0, k1)            \
    for (int k = k0; k < k1; k++) \
        addPt(v, o[k], g.F[k] * x + o[k].a, g.F[k] * z + o[k].c, g.wt[k >> 1]);

__global__ void pointK(const Oct *oc, const Cand *cd, PointP pp, uint32_t *cnt, Cand *out)
{
    __shared__ int m, sx, sz;
    const int t = threadIdx.x;
    const Cand c = cd[blockIdx.x];
    const Oct *o = oc + (long)c.s * NOCT;
    const Geo &g = pp.g;
    if (!t) m = sx = sz = 0;
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < 2; r++) {
        const int j = t >> 2, i = 2 * (t & 3) + ((j + r) & 1);
        const int64_t x = c.x + (2 * i - 7) * (pp.step >> 1),
                      z = c.z + (2 * j - 7) * (pp.step >> 1);
        float C = 0, E = 0, H = 0, T = 0, W = 0;
#pragma unroll 1
        PTS(W, 0, 6)
        if (W >= .2667f) {
#pragma unroll 1
            PTS(C, 14, 24)
            if (C >= .03f) {
#pragma unroll 1
                PTS(E, 6, 14)
                if (cherry(W, E, C)) {
#pragma unroll 1
                    PTS(H, 24, 28)
                    if (H < -.1f) {
#pragma unroll 1
                        PTS(T, 28, 32)
                        if (warmDry(T, H)) {
                            atomicAdd(&m, 1);
                            atomicAdd(&sx, 2 * i - 7);
                            atomicAdd(&sz, 2 * j - 7);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (m < (r ? pp.n1 : pp.n0)) return;
        __syncthreads();
    }
    if (!t)
        out[atomicAdd(cnt, 1u)] =
            Cand{c.s, (float)m, c.x + sx * (pp.step >> 1) / m, c.z + sz * (pp.step >> 1) / m};
}

// ---- map -------------------------------------------------------------------------
//
// Step 6: a map of 128 x 128 pixels, one bit each. A block does one place with 256 threads: a
// thread takes one column x and 16 pixels in z, 4 times. The map is written out if at least lim
// pixels are cherry.
#define GN 128

struct alignas(8) Map {
    uint16_t b[GN][GN / 16];
};

// dv, df: lattice cells per pixel, 8 + 56 bits, and the fraction as float
struct MapP {
    Geo g;
    int64_t step;
    uint64_t dv[NOCT];
    float df[NOCT];
    uint32_t lim;
};

__global__ void mapK(const Oct *oc, const Cand *cd, MapP pp, uint32_t *cnt, uint32_t cap, int *ls,
                     Map *out)
{
    __shared__ Map M;
    __shared__ uint32_t n, slot;
    const int t = threadIdx.x, ix = t & (GN - 1);
    const Cand c = cd[blockIdx.x];
    const Oct *o = oc + (long)c.s * NOCT;
    if (!t) n = 0;
    const int64_t x = c.x + (2 * ix - (GN - 1)) * (pp.step >> 1);
    uint32_t my = 0;
#define COLS(v, k0, k1)                                                        \
    for (int k = k0; k < k1; k++)                                              \
        addColN<16>(v, o[k].p, o[k].g, o[k].h, o[k].f, x * pp.g.F[k] + o[k].a, \
                    z * pp.g.F[k] + o[k].c, (int)(pp.dv[k] >> 56), pp.df[k], pp.g.wt[k >> 1]);
#define EACH(e) \
    _Pragma("unroll") for (int i = 0; i < 16; i++) { e; }
    __syncthreads();
    // lo to e: one bit per pixel
#pragma unroll 1
    for (int r = 0; r < 4; r++) {
        const int zs = (t >> 7) + 2 * r;
        const int64_t z = c.z + (2 * 16 * zs - (GN - 1)) * (pp.step >> 1);
        float v[16];
        uint32_t lo = 0, hi = 0, a = 0, b = 0, d = 0, e = 0;
        EACH(v[i] = 0)
#pragma unroll 1
        COLS(v, 14, 24)
        EACH(lo |= (uint32_t)(v[i] >= .03f) << i; hi |= (uint32_t)(v[i] >= .3f) << i; v[i] = 0)
        if (lo) {
#pragma unroll 1
            COLS(v, 6, 14)
            EACH(a |= (uint32_t)(v[i] >= -.375f && v[i] < -.2225f) << i;
                 b |= (uint32_t)(v[i] >= -.2225f && v[i] < .05f) << i;
                 d |= (uint32_t)(v[i] >= -.78f && v[i] < -.2225f) << i; v[i] = 0)
            // a: cherry if weirdness is 0.4 .. 0.9333, b: if it is 0.2667 .. 0.4 or above 0.9333
            a = (a & lo) | (b & hi);
            b = d & hi;
            if (a | b) {
#pragma unroll 1
                COLS(v, 0, 6)
                EACH(e |= (uint32_t)(v[i] >= .4f && v[i] < .9333f ? a >> i & 1
                                     : v[i] >= .2667f             ? b >> i & 1
                                                                  : 0)
                          << i;
                     v[i] = 0)
                if (e) {
                    float w[16];
                    EACH(w[i] = 0)
#pragma unroll 1
                    COLS(v, 24, 28)
#pragma unroll 1
                    COLS(w, 28, 32)
                    uint32_t k = 0;
                    EACH(k |= (uint32_t)warmDry(w[i], v[i]) << i) e &= k;
                }
            }
        }
        M.b[ix][zs] = (uint16_t)e;
        my += __popc(e);
    }
    if (my) atomicAdd(&n, my);
    __syncthreads();
    if (n < pp.lim) return;
    if (!t) {
        slot = atomicAdd(cnt, 1u);
        if (slot < cap) ls[slot] = blockIdx.x;
    }
    __syncthreads();
    if (slot < cap)
        for (int i = t; i < (int)(sizeof(Map) / 8); i += 256)
            ((uint64_t *)(out + slot))[i] = ((const uint64_t *)&M)[i];
}
