// When is a spot deep dark at y = -64? Uses the terrain spline of cubiomes.
#include "generator.h"
#include <math.h>
#include <stdlib.h>

float getSpline(const Spline *sp, const float *vals); // biomenoise.c

static BiomeNoise bn;
static float weirdness[256]; // 256 typical values of weirdness, each as likely as the others

static int cmp(const void *a, const void *b)
{
    float x = *(float *)a, y = *(float *)b;
    return (x > y) - (x < y);
}

static void init(void)
{
    static int done;
    if (done) return;
    done = 1;
    initBiomeNoise(&bn, MC_NEWEST);
    static float w[65536];
    int n = 0;
    for (int s = 0; s < 16; s++) {
        setBiomeSeed(&bn, s * 7919 + 1, 1);
        for (int i = 0; i < 4096; i++)
            w[n++] = sampleDoublePerlin(&bn.climate[NP_WEIRDNESS], (i % 64) * 977.3 + s * 31, 0,
                                        (i / 64) * 1013.7);
    }
    qsort(w, n, sizeof(float), cmp);
    for (int i = 0; i < 256; i++) weirdness[i] = w[i * 256 + 128];
}

// Deep dark for continentalness C, erosion E and weirdness W? Call it once from one thread first.
int isDeepDark(float C, float E, float W)
{
    init();
    if (E > -.05 || C < -.2) return 0;
    float np[] = {C, E, -3.0F * (fabsf(fabsf(W) - 0.6666667F) - 0.33333334F), W};
    double depth = 0.99625 + getSpline(bn.sp, np);
    return depth > 1.05 && (E < -.375 || (E + .375) * (E + .375) < .2 * depth - .21);
}

// the share of all weirdness values for which it is deep dark
double deepDarkShare(float C, float E)
{
    init();
    int n = 0;
    for (int i = 0; i < 256; i += 4) n += isDeepDark(C, E, weirdness[i]);
    return n / 64.;
}
