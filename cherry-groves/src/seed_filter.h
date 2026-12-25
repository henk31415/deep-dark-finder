// Step 1, the seed filter: keeps the seeds whose slice heights are close to 1/2.
//
// score = the sum over copy A and copy B of
//             (weirdness 1)^2 + w2 (weirdness 2)^2 + wh (humidity 1)^2 + wc (continentalness 1)^2
// where every name stands for the slice height of that layer minus 1/2. A seed is kept when its
// score is below the cut. keepSeed is this formula, filterK is the fast version for the card.
#pragma once
#include "random.h"

// off, lim: see nearHalf. m1 to m28 are the powers 2^1 to 2^28. They are passed in, so that the
// compiler doesn't know them and multiplies instead of shifting (see the wide functions below).
// The others are the start constants of humidity and continentalness and of their first layers
struct FiltP {
    uint32_t off, lim;
    float w2, wh, wc, cut;
    uint32_t one, m1, m2, m5, m8, m17, m21, m28;
    uint64_t hlo, hhi, h1lo, h1hi, clo, chi, c1lo, c1hi;
};

HD static inline bool keepSeed(uint64_t s, const FiltP &w)
{
    const float cut = w.cut;
    uint64_t l = s ^ SEEDX;
    Xr x = {mix(l), mix(l + GOLDEN)};
    const uint64_t lo = nx(x), hi = nx(x);
    x.lo = lo ^ R_LO;
    x.hi = hi ^ R_HI;
    uint64_t a0 = nx(x), a1 = nx(x), b0 = nx(x), b1 = nx(x);
    float a = slice(Xr{a0 ^ OA7L, a1 ^ OA7H}), b = slice(Xr{b0 ^ OA7L, b1 ^ OA7H}),
          q = a * a + b * b;
    if (!(q < cut)) return false;
    a = slice(Xr{a0 ^ OA6L, a1 ^ OA6H});
    b = slice(Xr{b0 ^ OA6L, b1 ^ OA6H});
    q += w.w2 * (a * a + b * b);
    if (!(q < cut)) return false;
    x.lo = lo ^ w.hlo;
    x.hi = hi ^ w.hhi;
    a0 = nx(x);
    a1 = nx(x);
    b0 = nx(x);
    b1 = nx(x);
    a = slice(Xr{a0 ^ w.h1lo, a1 ^ w.h1hi});
    b = slice(Xr{b0 ^ w.h1lo, b1 ^ w.h1hi});
    q += w.wh * (a * a + b * b);
    if (!(q < cut) || !(w.wc > 0)) return q < cut;
    x.lo = lo ^ w.clo;
    x.hi = hi ^ w.chi;
    a0 = nx(x);
    a1 = nx(x);
    b0 = nx(x);
    b1 = nx(x);
    a = slice(Xr{a0 ^ w.c1lo, a1 ^ w.c1hi});
    b = slice(Xr{b0 ^ w.c1lo, b1 ^ w.c1hi});
    q += w.wc * (a * a + b * b);
    return q < cut;
}

// ---- fast filter -----------------------------------------------------------
// Keeps exactly the seeds that keepSeed keeps: every test before keepSeed can only let too many
// through, and keepSeed itself decides.
//
// All terms of the score are >= 0, so a kept seed has a^2 < cut and b^2 < cut for its weirdness
// layer 1 in copy A (a) and in copy B (b).
//
// Step A, every seed: copy A only, an integer compare on the top 32 bits, with a margin. 17%
//         (Large Biomes) or 35% (normal) pass. Their generator state goes to a queue in shared
//         memory.
// Step B, for every 32 entries of that queue: the same test for copy B, all 32 lanes of the warp
//         busy. The seeds that pass go to a second queue.
// Step C, for every 32 entries of the second queue: keepSeed.
//
// A warp does a block of SPW seeds that is aligned in l = seed ^ SEEDX. So the high words of l and
// l + GOLDEN and the first shift of both mixes are the same for the whole block. In 1 of 65,536
// blocks that fails, and all its seeds get keepSeed. Blocks at the two ends of the range stick out;
// seeds outside the range are dropped right before keepSeed.
#ifndef FSPT
#define FSPT 512 // seeds per thread
#endif
#define FWARPS 8        // warps per block
#define SPW (32 * FSPT) // seeds per warp, a power of 2 up to 2^25

// keeps the compiler from computing a loop constant again inside the loop
HD static inline uint32_t opaque(uint32_t x)
{
#ifdef __CUDA_ARCH__
    asm volatile("" : "+r"(x));
#endif
    return x;
}

// The slice integer is v = (int64_t)((r << 8) ^ 2^63). Its top 32 bits are
//     t = (int32_t)((r_hi << 8 | r_lo >> 24) ^ 2^31) = ours + 0 .. 511.
// |slice| < sqrt(cut) needs |v| < sqrt(cut) 2^64 (1 + 2^-23) (two roundings), so |t| <= T, so ours
// is in -T - 511 .. T. The test is h * 256 + off <= lim.
HD static inline bool nearHalf(uint32_t h, const FiltP &f) { return h * f.m8 + f.off <= f.lim; }

// The wide functions do part of the shifts and adds with 32 x 32 + 64 bit multiply-adds, which run
// on another pipe of the card than plain shifts and adds. This made the filter 9% faster on an
// RTX 3080. A rotated value is kept as two parts whose sum is the value (no bits in common), so the
// OR goes into the next three-input add.
HD static inline uint64_t pk(uint32_t lo, uint32_t hi)
{
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(hi));
    return r;
#else
    return (uint64_t)hi << 32 | lo;
#endif
}

// a * b + c, a and b 32 bits
HD static inline uint64_t mw(uint32_t a, uint32_t b, uint64_t c = 0)
{
#ifdef __CUDA_ARCH__
    uint64_t r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
    return r;
#else
    return (uint64_t)a * b + c;
#endif
}

HD static inline uint32_t lw(uint64_t x) { return (uint32_t)x; }

HD static inline uint32_t hw(uint64_t x) { return (uint32_t)(x >> 32); }

struct P2 {
    uint64_t a, b;
};

// rotl(x, k) with m = 2^k, 0 < k < 32
HD static inline P2 rotW(uint64_t x, uint32_t m)
{
    uint64_t p = mw(lw(x), m), q = mw(hw(x), m);
    return P2{pk(lw(p), lw(q)), pk(hw(q), hw(p))};
}

// x + y with the low-word add on the multiplier pipe
HD static inline uint64_t addW(uint64_t x, uint64_t y, uint32_t one)
{
    uint64_t r = mw(lw(x), one, y);
    return pk(lw(r), hw(r) + hw(x));
}

// z ^ (z >> k) with m = 2^(32 - k), 0 < k < 32
HD static inline uint64_t xsW(uint64_t z, uint32_t m)
{
    uint64_t q = mw(hw(z), m);
    return pk(lw(z) ^ lw(q) ^ hw(mw(lw(z), m)), hw(z) ^ hw(q));
}

HD static inline uint64_t outW(uint64_t l, uint64_t h, const FiltP &f)
{
    P2 r = rotW(addW(l, h, f.one), f.m17);
    return r.a + r.b + l;
}

HD static inline uint64_t outW2(uint64_t l, P2 h, const FiltP &f)
{
    P2 r = rotW(l + h.a + h.b, f.m17);
    return r.a + r.b + l;
}

// one step of the generator state, with the new high word as two parts
HD static inline P2 updW(uint64_t &l, uint64_t h, const FiltP &f)
{
    h ^= l;
    uint64_t p = mw(lw(h), f.m21), sh = pk(lw(p), hw(h) * f.m21 + hw(p));
    l = rotl(l, 49) ^ h ^ sh;
    return rotW(h, f.m28);
}

HD static inline uint32_t sliceHiW(uint64_t p0, uint64_t p1, const FiltP &f)
{
    P2 h = updW(p0, p1, f);
    uint64_t s = p0 + h.a + h.b;
    return (uint32_t)(rotl(s, 17) >> 32) + hw(p0);
}

HD static inline uint64_t mixW(uint64_t z, const FiltP &f)
{
    z = xsW(z, f.m2) * 0xbf58476d1ce4e5b9ULL;
    z = xsW(z, f.m5) * 0x94d049bb133111ebULL;
    return xsW(z, f.m1);
}

HD static inline uint64_t mixLoW(uint32_t zl, uint32_t c, const FiltP &f)
{
    uint64_t p = (uint64_t)zl * 0x1ce4e5b9u, z = pk(lw(p), hw(p) + zl * 0xbf58476du + c);
    z = xsW(z, f.m5) * 0x94d049bb133111ebULL;
    return xsW(z, f.m1);
}

template <class O>
static FiltP filtParams(const O &o)
{
    FiltP f;
    const float cut = o.cut;
    f.cut = cut;
    f.w2 = o.w2;
    f.wh = o.wh;
    f.wc = o.wc;
    const Gen g = genOf(o.lb);
    f.hlo = g.f[12].flo;
    f.hhi = g.f[12].fhi;
    f.h1lo = g.f[12].olo;
    f.h1hi = g.f[12].ohi;
    f.clo = g.f[7].flo;
    f.chi = g.f[7].fhi;
    f.c1lo = g.f[7].olo;
    f.c1hi = g.f[7].ohi;
    f.one = 1;
    f.m1 = 2;
    f.m2 = 4;
    f.m5 = 32;
    f.m8 = 256;
    f.m17 = 1 << 17;
    f.m21 = 1 << 21;
    f.m28 = 1 << 28;
    double T = cut > 0 ? floor(sqrt((double)cut) * 4294967296. * (1 + 1e-6)) + 2 : 0;
    if (2 * T + 511 >= 4294967295.) {
        f.off = 0;
        f.lim = 0xFFFFFFFFu;
    } else {
        f.off = (uint32_t)(T + 511) + 0x80000000u;
        f.lim = (uint32_t)(2 * T + 511);
    }
    return f;
}

// seeds base .. base + n - 1; kept seeds are appended to keep[] with the count in *cnt.
// first: the first seed of the first aligned block, see runFilter
__global__ void __launch_bounds__(32 * FWARPS)
    filterK(uint64_t base, uint64_t n, uint64_t first, FiltP f, uint32_t *cnt, uint64_t *keep,
            uint32_t cap)
{
    // queue A: key, state after a1 (4 words); queue B: key
    __shared__ uint32_t qa[FWARPS][5][64], qb[FWARPS][64];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    uint32_t lt;
#ifdef __CUDA_ARCH__
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
#else
    lt = (1u << lane) - 1;
#endif
    // tails and heads, the same in all lanes
    uint32_t(*A)[64] = qa[wi], *B = qb[wi], ta = 0, ha = 0, tb = 0, hb = 0;
    const uint64_t w0 = first + ((uint64_t)blockIdx.x * FWARPS + wi) * SPW;
    // l of this block: Lb .. Lb + SPW - 1
    const uint64_t Lb = (w0 ^ SEEDX) & ~(uint64_t)(SPW - 1);
    // key = low word of l
    auto seedAt = [&](uint32_t k, bool &in) {
        uint64_t s = ((Lb >> 32 << 32) | k) ^ SEEDX;
        in = s - base < n;
        return s;
    };
    // warp-wide: append the seeds of the lanes with k
    auto store = [&](bool k, uint64_t s) {
        uint32_t bal = __ballot_sync(~0u, k);
        if (bal) {
            uint32_t c = 0;
            if (lane == 0) c = atomicAdd(cnt, (uint32_t)__popc(bal));
            c = __shfl_sync(~0u, c, 0) + __popc(bal & lt);
            if (k && c < cap) keep[c] = s;
        }
    };
    // keepSeed for queue B entries hb .. hb + m - 1
    auto exact = [&](uint32_t m) {
        bool k = false;
        uint64_t s = 0;
        if (lane < m) {
            bool in;
            s = seedAt(B[(hb + lane) & 63], in);
            k = in && keepSeed(s, f);
        }
        __syncwarp();
        hb += m;
        store(k, s);
    };
    // copy B for queue A entries ha .. ha + m - 1
    auto stepB = [&](uint32_t m) {
        bool p = false;
        uint32_t key = 0;
        if (lane < m) {
            int k = (ha + lane) & 63;
            key = A[0][k];
            uint64_t y0 = A[1][k] | (uint64_t)A[2][k] << 32, y1 = A[3][k] | (uint64_t)A[4][k] << 32;
            P2 q = updW(y0, y1, f);
            uint64_t b0 = outW2(y0, q, f);
            q = updW(y0, q.a + q.b, f);
            uint64_t b1 = outW2(y0, q, f);
            p = nearHalf(sliceHiW(b0 ^ OA7L, b1 ^ OA7H, f), f);
        }
        __syncwarp();
        ha += m;
        uint32_t bal = __ballot_sync(~0u, p);
        if (p) B[(tb + __popc(bal & lt)) & 63] = key;
        tb += __popc(bal);
        if (tb - hb >= 32) {
            __syncwarp();
            exact(32);
        }
    };
    // copy A of the seed with generator start (m0, m1) = (mix(l), mix(l + GOLDEN))
    auto stepA = [&](uint32_t key, uint64_t m0, uint64_t m1) {
        uint64_t lo = outW(m0, m1, f);
        P2 q = updW(m0, m1, f);
        uint64_t hi = outW2(m0, q, f), y0 = lo ^ R_LO, a0 = outW(y0, hi ^ R_HI, f);
        q = updW(y0, hi ^ R_HI, f);
        uint64_t a1 = outW2(y0, q, f);
        bool p = nearHalf(sliceHiW(a0 ^ OA7L, a1 ^ OA7H, f), f);
        uint32_t bal = __ballot_sync(~0u, p);
        uint64_t y1 = q.a + q.b;
        if (p) {
            int k = (ta + __popc(bal & lt)) & 63;
            A[0][k] = key;
            A[1][k] = (uint32_t)y0;
            A[2][k] = (uint32_t)(y0 >> 32);
            A[3][k] = (uint32_t)y1;
            A[4][k] = (uint32_t)(y1 >> 32);
        }
        ta += __popc(bal);
        if (ta - ha >= 32) {
            __syncwarp();
            stepB(32);
        }
    };
    const uint32_t H = (uint32_t)(Lb >> 32), L0 = (uint32_t)Lb, t0 = L0 + (uint32_t)GOLDEN,
                   H2 = H + (uint32_t)(GOLDEN >> 32) + (t0 < L0);
    // low word of l + GOLDEN crosses a multiple of 2^30 in this block: plain keepSeed
    if ((t0 & 0x3FFFFFFFu) > 0x40000000u - SPW) {
        for (int it = 0; it < FSPT; it++) {
            bool in;
            uint64_t s = seedAt(L0 + it * 32 + lane, in);
            store(in && keepSeed(s, f), s);
        }
        return;
    }
    // z = l ^ (l >> 30) of the two mixes: low word ll ^ K, high word the same in the whole
    // block
    const uint32_t K1 = opaque((L0 >> 30) | (H << 2)), K2 = opaque((t0 >> 30) | (H2 << 2)),
                   C1 = opaque((H ^ (H >> 30)) * 0x1ce4e5b9u),
                   C2 = opaque((H2 ^ (H2 >> 30)) * 0x1ce4e5b9u);
    for (int it = 0; it < FSPT; it++) {
        uint32_t ll = L0 + it * 32 + lane;
        stepA(ll, mixLoW(ll ^ K1, C1, f), mixLoW((ll + (uint32_t)GOLDEN) ^ K2, C2, f));
    }
    __syncwarp();
    stepB(ta - ha);
    while (tb != hb) {
        __syncwarp();
        exact(tb - hb < 32 ? tb - hb : 32);
    }
}

// warps do the aligned blocks of SPW seeds that meet base .. base + n - 1
static void runFilter(uint64_t base, long n, const FiltP &f, uint32_t *cnt, uint64_t *keep,
                      uint32_t cap)
{
    if (n <= 0) return;
    uint64_t first = base & ~(uint64_t)(SPW - 1),
             w = (((base + n - 1) & ~(uint64_t)(SPW - 1)) - first) / SPW + 1;
    filterK<<<(unsigned)((w + FWARPS - 1) / FWARPS), 32 * FWARPS>>>(base, (uint64_t)n, first, f,
                                                                    cnt, keep, cap);
}
