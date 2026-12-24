// Minecraft's random numbers (xoroshiro128++) and how the noise layers get their own generators.
// The formulas and constants follow cubiomes (https://github.com/Cubitect/cubiomes).
//
// Words used in all files:
//   layer  = one Perlin noise of a climate noise. Layer 1 is the coarsest one.
//   copy   = every layer exists twice, as copy A and copy B, and the two are added.
//            The pattern of B is 331 / 337 times the size of A's.
//   slice height = the fraction of a layer's random y offset, from 0 to 1. Climate noises are flat
//            maps: every layer is one slice through a 3D Perlin noise, and this is where the slice
//            cuts its lattice cells. The noise is strongest at 1/2 and weakest at 0 and 1.
#pragma once
#include "cuda_util.h"

#define GOLDEN 0x9e3779b97f4a7c15ULL
#define SEEDX 0x6a09e667f3bcc909ULL

struct Xr {
    uint64_t lo, hi;
};

HD static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

HD static inline uint64_t nx(Xr &x)
{
    uint64_t l = x.lo, h = x.hi, n = rotl(l + h, 17) + l;
    h ^= l;
    x.lo = rotl(l, 49) ^ h ^ (h << 21);
    x.hi = rotl(h, 28);
    return n;
}

HD static inline uint64_t mix(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

HD static inline uint32_t nextInt(Xr &x, uint32_t n)
{
    uint64_t r = (nx(x) & 0xFFFFFFFFu) * n;
    if ((uint32_t)r < n)
        while ((uint32_t)r < (0u - n) % n) r = (nx(x) & 0xFFFFFFFFu) * n;
    return r >> 32;
}

HD static inline double nextD(Xr &x) { return (nx(x) >> 11) * 0x1p-53; }

// The 18 noises used up to the fine map. Even number = copy A, odd = copy B:
//    0- 1 erosion 1      2- 3 continentalness 1    4- 5 erosion 2
//    6- 7 continent. 2   8- 9 continentalness 3   10-11 erosion 4
//   12-13 erosion 5     14-15 continentalness 4   16-17 continentalness 5
#define NOCT 18

HD static inline int isE(int k) { return k < 2 || k == 4 || k == 5 || (k >= 10 && k < 14); }

HD static inline int layer(int k)
{
    return k < 4 ? 0 : k < 8 ? 1 : k < 10 ? 2 : k < 12 ? 3 : k < 14 ? 4 : k < 16 ? 3 : 4;
}

// erosion_large, continentalness_large, ridge (= weirdness, which Large Biomes does not stretch:
// its layers 1 and 2 are octaves -7 and -6)
#define E_LO 0x8c984b1f8702a951ULL
#define E_HI 0xead7b1f92bae535fULL
#define C_LO 0x9a3f51a113fce8dcULL
#define C_HI 0xee2dbd157e5dcdadULL
#define R_LO 0xefc8ef4d36102b34ULL
#define R_HI 0x1beeeb324a0f24eaULL

HD static inline void octXor(Xr &x, uint64_t lo, uint64_t hi, int lay)
{
    // the hashed names "octave_-11" to "octave_-4"
    if (lay == 0) {
        x.lo = lo ^ 0x0fd787bfbc403ec3ULL;
        x.hi = hi ^ 0x74a4a31ca21b48b8ULL;
    } else if (lay == 1) {
        x.lo = lo ^ 0x36d326eed40efeb2ULL;
        x.hi = hi ^ 0x5be9ce18223c636aULL;
    } else if (lay == 2) {
        x.lo = lo ^ 0x082fe255f8be6631ULL;
        x.hi = hi ^ 0x4e96119e22dedc81ULL;
    } else if (lay == 3) {
        x.lo = lo ^ 0x0ef68ec68504005eULL;
        x.hi = hi ^ 0x48b6bf93a2789640ULL;
    } else if (lay == 4) {
        x.lo = lo ^ 0xf11268128982754fULL;
        x.hi = hi ^ 0x257a1d670430b0aaULL;
    } else if (lay == 5) {
        x.lo = lo ^ 0xe51c98ce7d1de664ULL;
        x.hi = hi ^ 0x5f9478a733040c45ULL;
    } else if (lay == 6) {
        x.lo = lo ^ 0x6d7b49e7e429850aULL;
        x.hi = hi ^ 0x2e3063c622a24777ULL;
    } else {
        x.lo = lo ^ 0xbd90d5377ba1b762ULL;
        x.hi = hi ^ 0xc07317d419a7548dULL;
    }
}

// generator of noise k (0 to 17) of a seed
HD static Xr octState(uint64_t seed, int k)
{
    uint64_t l = seed ^ SEEDX;
    Xr x = {mix(l), mix(l + GOLDEN)};
    uint64_t lo = nx(x), hi = nx(x);
    if (isE(k)) {
        x.lo = lo ^ E_LO;
        x.hi = hi ^ E_HI;
    } else {
        x.lo = lo ^ C_LO;
        x.hi = hi ^ C_HI;
    }
    if (k & 1) {
        nx(x);
        nx(x);
    }
    lo = nx(x);
    hi = nx(x);
    octXor(x, lo, hi, layer(k));
    return x;
}

// slice height - 1/2 of the noise that starts from generator p
HD static inline float slice(Xr p)
{
    nx(p);
    return (float)((int64_t)((nx(p) << 8) ^ 0x8000000000000000ULL) * 0x1p-64);
}
