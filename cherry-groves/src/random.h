// Minecraft's random numbers (xoroshiro128++) and how the noise layers get their own generators.
// The formulas and constants follow cubiomes (https://github.com/Cubitect/cubiomes).
//
// Words used in all files:
//   layer  = one Perlin noise of a climate noise. Layer 1 is the coarsest one.
//   copy   = every layer exists twice, as copy A and copy B. B is stretched by 331 / 337.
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

// The 16 layers this program uses. Noise number = 2 * layer + copy (0 = A, 1 = B):
//    0- 2 weirdness 1, 2, 3         3- 6 erosion 1, 2, 4, 5      7-11 continentalness 1 to 5
//   12-13 humidity 1, 2            14-15 temperature 1, 3
// Left out: continentalness 6 to 9, their weights are 0.023 and less.
#define NLAY 16
#define NOCT 32

// start constants of a layer: of its climate noise, and of its octave
struct LK {
    uint64_t flo, fhi, olo, ohi;
};

struct Gen {
    LK f[NLAY];
};

// octave numbers in normal worlds and in Large Biomes. A lattice cell is 2^-octave units of 4
// blocks. Weirdness is not stretched in Large Biomes
static const int LOCT[2][NLAY] = {
    {-7, -6, -5, -9, -8, -6, -5, -9, -8, -7, -6, -5, -8, -7, -10, -8},
    {-7, -6, -5, -11, -10, -8, -7, -11, -10, -9, -8, -7, -10, -9, -12, -10}};
// weights of the layers
static const float LWT[NLAY] = {.634921f,  .634921f, .158730f, .716846f, .358423f, .0896057f,
                                .0448029f, .751468f, .375734f, .375734f, .187867f, .0939335f,
                                .564374f,  .282187f, .952381f, .158730f};

// start constants of all layers. lb: 0 = normal world, 1 = Large Biomes
static Gen genOf(int lb)
{
    // weirdness, erosion, continentalness, humidity, temperature
    static const uint64_t FD[2][5][2] = {{{0xefc8ef4d36102b34ULL, 0x1beeeb324a0f24eaULL},
                                          {0xd02491e6058f6fd8ULL, 0x4792512c94c17a80ULL},
                                          {0x83886c9d0ae3a662ULL, 0xafa638a61b42e8adULL},
                                          {0x81bb4d22e8dc168eULL, 0xf1c8b4bea16303cdULL},
                                          {0x5c7e6b29735f0d7fULL, 0xf7d86f1bbc734988ULL}},
                                         {{0xefc8ef4d36102b34ULL, 0x1beeeb324a0f24eaULL},
                                          {0x8c984b1f8702a951ULL, 0xead7b1f92bae535fULL},
                                          {0x9a3f51a113fce8dcULL, 0xee2dbd157e5dcdadULL},
                                          {0x71b8ab943dbd5301ULL, 0xbb63ddcf39ff7a2bULL},
                                          {0x944b0073edf549dbULL, 0x4ff44347e9d22b96ULL}}};
    // the hashed names "octave_-12" to "octave_-4"
    static const uint64_t OX[9][2] = {{0xb198de63a8012672ULL, 0x7b84cad43ef7b5a8ULL},
                                      {0x0fd787bfbc403ec3ULL, 0x74a4a31ca21b48b8ULL},
                                      {0x36d326eed40efeb2ULL, 0x5be9ce18223c636aULL},
                                      {0x082fe255f8be6631ULL, 0x4e96119e22dedc81ULL},
                                      {0x0ef68ec68504005eULL, 0x48b6bf93a2789640ULL},
                                      {0xf11268128982754fULL, 0x257a1d670430b0aaULL},
                                      {0xe51c98ce7d1de664ULL, 0x5f9478a733040c45ULL},
                                      {0x6d7b49e7e429850aULL, 0x2e3063c622a24777ULL},
                                      {0xbd90d5377ba1b762ULL, 0xc07317d419a7548dULL}};
    static const int fl[NLAY] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 4, 4};
    Gen g;
    for (int l = 0; l < NLAY; l++) {
        const uint64_t *a = FD[lb][fl[l]], *b = OX[LOCT[lb][l] + 12];
        g.f[l] = LK{a[0], a[1], b[0], b[1]};
    }
    return g;
}

// generator of noise k (0 to 31) of a seed
HD static Xr octState(uint64_t seed, int k, const LK &c)
{
    uint64_t l = seed ^ SEEDX;
    Xr x = {mix(l), mix(l + GOLDEN)};
    uint64_t lo = nx(x), hi = nx(x);
    x.lo = lo ^ c.flo;
    x.hi = hi ^ c.fhi;
    if (k & 1) {
        nx(x);
        nx(x);
    }
    lo = nx(x);
    hi = nx(x);
    x.lo = lo ^ c.olo;
    x.hi = hi ^ c.ohi;
    return x;
}

// slice height - 1/2 of the noise that starts from generator p
HD static inline float slice(Xr p)
{
    nx(p);
    return (float)((int64_t)((nx(p) << 8) ^ 0x8000000000000000ULL) * 0x1p-64);
}

// weirdness ("minecraft:ridge") and its layers 1 and 2, the same in both kinds of world
#define R_LO 0xefc8ef4d36102b34ULL
#define R_HI 0x1beeeb324a0f24eaULL
#define OA7L 0xf11268128982754fULL
#define OA7H 0x257a1d670430b0aaULL
#define OA6L 0xe51c98ce7d1de664ULL
#define OA6H 0x5f9478a733040c45ULL
