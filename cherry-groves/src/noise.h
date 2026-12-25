// The noise layers themselves: shuffled tables, and fast evaluation along a column of pixels.
#pragma once
#include "random.h"

// one noise: random offsets a (x) and c (z) in lattice cells, 8 bits for the cell and 56 bits for
// the fraction, slice h + f (y), permutation p, and g: the gradient of the hash p[i] & 15 as a
// code, see gcode
struct Oct {
    uint64_t a, c;
    float f;
    int h;
    uint8_t p[256], g[256];
};

// for 8 hashes at once: gradient code = sign and "not zero" of the x part in bits 7, 6, of the
// y part in bits 5, 4, of the z part in bits 3, 2
HD static inline uint64_t gcode(uint64_t p)
{
    // q: hash 12 or 14, y4: hash 0 .. 3
    const uint64_t m = 0x0101010101010101ull, a = p & m, b = p >> 1 & m, c = p >> 2 & m,
                   d = p >> 3 & m, q = d & c & ~a, lo = ~d & m, y4 = lo & ~c;
    const uint64_t nx = lo | q, sx = (lo & a) | (q & b), ny = d | y4, sy = (d & a) | (y4 & b),
                   nz = (c | d) & ~q & m, sz = nz & b;
    return sx << 7 | nx << 6 | sy << 5 | ny << 4 | sz << 3 | nz << 2;
}

// Fisher-Yates shuffles in shared memory, 32 per block. Thread t owns the words t, 32 + t, 64 + t,
// ...: always the same memory bank, so there are no conflicts. f(i, o) points o at the noise to
// build and returns the state of its generator.
template <class F>
__global__ void shufK(long n, F f)
{
    __shared__ uint32_t S[64 * 32];
    const uint32_t t = threadIdx.x;
    long i = blockIdx.x * 32l + t;
    if (i >= n) return;
    Oct *o;
    Xr x = f(i, o);
    uint8_t *p = (uint8_t *)S;
    o->a = nx(x) & ~2047ull;
    const uint64_t b = nx(x);
    o->c = nx(x) & ~2047ull;
    o->h = (int)(b >> 56);
    o->f = (float)((double)((b & 0x00FFFFFFFFFFF800ull) >> 11) * 0x1p-45);
    for (uint32_t k = 0; k < 64; k++) S[k * 32 + t] = 0x03020100u + k * 0x04040404u;
    // k = j: both writes are the same value
    for (uint32_t k = 0; k < 256; k++) {
        uint32_t j = nextInt(x, 256 - k) + k, u = (k & 252) << 5 | t << 2 | (k & 3),
                 v = (j & 252) << 5 | t << 2 | (j & 3);
        uint8_t a = p[u], c = p[v];
        p[u] = c;
        p[v] = a;
    }
    for (int k = 0; k < 32; k++) {
        const uint64_t v = S[k * 64 + t] | (uint64_t)S[k * 64 + 32 + t] << 32;
        ((uint64_t *)o->p)[k] = v;
        ((uint64_t *)o->g)[k] = gcode(v);
    }
}

template <class F>
void parshuf(long n, F f)
{
    if (n > 0) {
        shufK<<<(unsigned)((n + 31) / 32), 32>>>(n, f);
    }
}

static_assert(offsetof(Oct, p) % 8 == 0 && sizeof(Oct) % 8 == 0,
              "p is read and written 8 bytes at a time");

HD static inline float fade(float t) { return t * t * t * (t * (t * 6 - 15) + 10); }

// ---- noise along a column ----------------------------------------------------
// y is the same for all pixels, so for one x the noise in one lattice row is P + Q z at each of its
// two edges, blended with fade(z). A thread takes one column x and N pixels along z: the corner
// lookups and gradients are done once per lattice row it meets, not once per pixel.
HD static inline float bitf(uint32_t u)
{
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}

HD static inline float frac32(uint32_t f) { return bitf(f >> 9 | 0x3F800000u) - 1.f; }

struct Col {
    const uint8_t *g;
    int c[2][2];
    float w[2][2], wx[2][2], wy[2][2];

    HD inline Col(const uint8_t *p, const uint8_t *g, int h, float y, uint64_t X, float wt) : g(g)
    {
        int ix = (int)(X >> 56);
        float x = frac32((uint32_t)(X >> 24)), sx = fade(x), sy = fade(y);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int a = p[(ix + i) & 255] + h;
            float wi = .5f * wt * (i ? sx : 1.f - sx);
#pragma unroll
            for (int l = 0; l < 2; l++) {
                c[i][l] = p[(a + l) & 255];
                w[i][l] = wi * (l ? sy : 1.f - sy);
                wx[i][l] = w[i][l] * (x - i);
                wy[i][l] = w[i][l] * (y - l);
            }
        }
    }

    // lattice row j: P, Q with value P + Q (z - j). A code shifted left and cut to 2 bits is
    // the float 2, -2 or 0
    HD inline void row(int j, float &P, float &Q) const
    {
        float a = 0, b = 0;
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int l = 0; l < 2; l++) {
                const uint32_t h = g[(c[i][l] + j) & 255];
                a += bitf(h << 24 & 0xC0000000u) * wx[i][l];
                a += bitf(h << 26 & 0xC0000000u) * wy[i][l];
                b += bitf(h << 28 & 0xC0000000u) * w[i][l];
            }
        P = a;
        Q = b;
    }
};

// adds wt * noise at (X, Z + n dZ) to acc[n], n = 0 .. N - 1; X, Z in lattice cells, 8 + 56
// bits; dZ = di + df cells, 0 <= df < 1
template <int N>
HD static inline void addColN(float *acc, const uint8_t *p, const uint8_t *g, int h, float f,
                              uint64_t X, uint64_t Z, int di, float df, float wt)
{
    const Col c(p, g, h, f, X, wt);
    int j = (int)(Z >> 56) + 1;
    float z = frac32((uint32_t)(Z >> 24)), P0, Q0, P1, Q1, A, B, D;
    c.row(j - 1, P0, Q0);
    c.row(j, P1, Q1);
    A = P0;
    B = P1 - Q1 - P0;
    D = Q1 - Q0;
#pragma unroll
    for (int n = 0; n < N; n++) {
        // into the next lattice row(s)
        if (n) {
            z += df;
            int k = di;
            if (z >= 1.f) {
                z -= 1.f;
                k++;
            }
            if (k) {
#pragma unroll 1
                do {
                    P0 = P1;
                    Q0 = Q1;
                    c.row(++j, P1, Q1);
                } while (--k);
                A = P0;
                B = P1 - Q1 - P0;
                D = Q1 - Q0;
            }
        }
        acc[n] += A + Q0 * z + fade(z) * (B + D * z);
    }
}

// the bits of a float, bitf turns them back
HD static inline uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// adds wt * noise at one point
HD static inline void addPt(float &acc, const Oct &o, uint64_t X, uint64_t Z, float wt)
{
    addColN<1>(&acc, o.p, o.g, o.h, o.f, X, Z, 0, 0.f, wt);
}

// ---- positions ----------------------------------------------------------------
// Positions are in units of 4 blocks, as 64-bit fixed point numbers with 16 bits for the fraction.
// Times F[k] that is the position in lattice cells of noise k, 8 bits for the cell and 56 bits for
// the fraction. Higher bits fall off, which is right: the noise repeats after 256 cells.
struct Geo {
    uint64_t F[NOCT];
    float wt[NLAY];
};

static Geo geoOf(int lb)
{
    Geo g;
    for (int k = 0; k < NOCT; k++)
        g.F[k] = (uint64_t)llround(ldexp((k & 1) ? 337. / 331. : 1., LOCT[lb][k >> 1] + 40));
    for (int l = 0; l < NLAY; l++) g.wt[l] = LWT[l];
    return g;
}

#define XMAX ((int64_t)(7.495e6 * 65536)) // edge of the search, 29.98 million blocks from 0, 0
