// The size of the cherry grove at a place: a flood fill on Minecraft's own grid of 4-block cells at
// y = 256, with the biome rule of cubiomes (https://github.com/Cubitect/cubiomes).
#include "generator.h"
#include "count.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct CG {
    Generator g;
};

CG *cg_new(int lb)
{
    CG *c = (CG *)malloc(sizeof(CG));
    setupGenerator(&c->g, MC_NEWEST, lb ? LARGE_BIOMES : 0);
    return c;
}

void cg_seed(CG *c, uint64_t seed) { applySeed(&c->g, DIM_OVERWORLD, seed); }

static int exact(const BiomeNoise *b, int x, int z)
{
    return sampleBiomeNoise(b, NULL, x, 64, z, NULL, 0) == cherry_grove;
}

int cg_cherry(const CG *c, int i, int j) { return exact(&c->g.bn, i, j); }

static inline double climate(const BiomeNoise *b, int np, double x, double z)
{
    return sampleDoublePerlin(&b->climate[np], x, 0, z);
}

// quick test: the cherry rule for the climate values, without the small shift of the coordinates
static int quick(const BiomeNoise *b, double x, double z)
{
    double w = climate(b, NP_WEIRDNESS, x, z);
    if (w < .2667) return 0;
    double e = climate(b, NP_EROSION, x, z);
    if (e < -.78 || e >= .05) return 0;
    int hi = w >= .4 && w < .9333;
    if (hi ? e < -.375 : e >= -.2225) return 0;
    double c = climate(b, NP_CONTINENTALNESS, x, z);
    if (c < (hi && e < -.2225 ? .03 : .3)) return 0;
    double t = climate(b, NP_TEMPERATURE, x, z);
    if (t < -.45 || t >= .2) return 0;
    double h = climate(b, NP_HUMIDITY, x, z);
    return h < -.35 || (h < -.1 && t >= -.15);
}

// Size in blocks of the grove at x, z, or 0 if there is no cherry within r blocks. It starts at the
// nearest cherry cell. cx, cz: a cell of the grove in blocks, near its middle for step 1, deep
// inside otherwise.
//
// step 1 is the exact count: 4-block cells that share a side. A larger step is the quick test on a
// coarser grid of step cells. A negative step is the same, but cells that touch at a corner are
// neighbours too: a coarse grid cuts thin bridges, and this mends most of them.
double cg_count(CG *c, double x, double z, int step, int r, double *cx, double *cz)
{
    enum { N = 4096, H = N / 2 };

    static const int D[8][2] = {{1, 0}, {-1, 0}, {0, 1},  {0, -1},
                                {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    static __thread uint8_t *s = 0; // 0 = not seen, 1 = in the grove, 2 = not cherry, 3 = see below
    static __thread int *st = 0;    // the cells of the grove
    if (!s) {
        s = (uint8_t *)calloc((size_t)N * N, 1);
        st = (int *)malloc(sizeof(int) * (size_t)N * N);
    }
    const int nd = step < 0 ? 8 : 4;
    step = abs(step);
    const BiomeNoise *b = &c->g.bn;
    const int ox = (int)floor(x / (4 * step)) - H, oz = (int)floor(z / (4 * step)) - H;
#define IS(i, j)                                  \
    (step == 1 ? exact(b, (ox + (i)), (oz + (j))) \
               : quick(b, (ox + (i)) * (double)step, (oz + (j)) * (double)step))

    // The start, in growing squares. For the exact count first a cell with cherry on all sides, so
    // that it doesn't start on a speck, then any cell
    const int R = r / (4 * step) < H - 4 ? r / (4 * step) : H - 4;
    int si = -1, sj = -1;
    for (int t = step > 1; t < 2 && si < 0; t++)
        for (int d = 0; d <= R && si < 0; d++)
            for (int i = -d; i <= d && si < 0; i++)
                for (int j = -d; j <= d; j += (i == -d || i == d) ? 1 : (d ? 2 * d : 1))
                    if (IS(H + i, H + j) && (t || (IS(H + i + 3, H + j) && IS(H + i - 3, H + j) &&
                                                   IS(H + i, H + j + 3) && IS(H + i, H + j - 3)))) {
                        si = H + i;
                        sj = H + j;
                        break;
                    }
    if (si < 0) return 0;

    // flood fill. no: the cells around the grove
    int k = 0, h = 0, na = 0, *no = 0, nc = 0;
    double sx = 0, sz = 0;
    st[k++] = sj * N + si;
    s[st[0]] = 1;
    while (h < k) {
        const int u = st[h++], i = u % N, j = u / N;
        sx += i;
        sz += j;
        for (int q = 0; q < nd; q++) {
            const int a = i + D[q][0], e = j + D[q][1];
            if (a < 0 || e < 0 || a >= N || e >= N) continue;
            const int I = e * N + a;
            if (s[I]) continue;
            if (IS(a, e)) {
                s[I] = 1;
                st[k++] = I;
            } else {
                s[I] = 2;
                if (na == nc) {
                    nc = nc ? nc * 2 : 65536;
                    no = (int *)realloc(no, sizeof(int) * nc);
                }
                no[na++] = I;
            }
        }
    }

    int bi = 0;
    if (step > 1) {
        // the cell deepest inside: from the edge inwards, the last one reached. An exact count that
        // starts there does not land on a speck
        int *w = (int *)malloc(sizeof(int) * k), e = 0;
        for (int p = 0; p < 2; p++) {
            const int *from = p ? w : no;
            for (int q = 0; q < (p ? e : na); q++)
                for (int o = 0; o < 4; o++) {
                    const int i = from[q] % N + D[o][0], j = from[q] / N + D[o][1];
                    if (i < 0 || j < 0 || i >= N || j >= N || s[j * N + i] != 1) continue;
                    s[j * N + i] = 3;
                    w[e++] = j * N + i;
                }
        }
        bi = e ? w[e - 1] : st[0];
        free(w);
    } else {
        // the cell closest to the middle
        double bd = 1e18;
        sx /= k;
        sz /= k;
        for (int q = 0; q < k; q++) {
            const double dx = st[q] % N - sx, dz = st[q] / N - sz, d = dx * dx + dz * dz;
            if (d < bd) {
                bd = d;
                bi = st[q];
            }
        }
    }
    if (cx) {
        *cx = (ox + bi % N) * 4. * step;
        *cz = (oz + bi / N) * 4. * step;
    }
    for (int q = 0; q < k; q++) s[st[q]] = 0;
    for (int q = 0; q < na; q++) s[no[q]] = 0;
    free(no);
    return (double)k * 16 * step * step;
}
