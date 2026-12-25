// The score of a place in step 4 (see Term in places.h), fitted to simulated giant groves:
// (a v + b) v + c for the value v, cut off at lo and hi. Columns: a, b, c, lo, hi.
#pragma once
static const Term TERMS[2][5] = {
    {   // normal worlds
        {0.0000f, 85.0000f, 0.0000f, -9.0000f, 9.0000f}, // windows
        {-6.1471f, 15.3260f, -5.0435f, -9.0000f, 1.2466f}, // continentalness
        {-37.9099f, -22.5727f, -1.8994f, -9.0000f, 9.0000f}, // erosion
        {-3.7974f, -8.4358f, -1.3550f, -1.1107f, 9.0000f}, // humidity
        {-49.2557f, 1.7468f, 1.3247f, -9.0000f, 9.0000f}, // temperature
    },
    {   // Large Biomes
        {0.0000f, 100.0000f, 0.0000f, -9.0000f, 9.0000f}, // windows
        {-10.5716f, 21.3004f, -6.8831f, -9.0000f, 1.0074f}, // continentalness
        {-226.5694f, -131.7027f, -16.8131f, -9.0000f, 9.0000f}, // erosion
        {-8.7747f, -14.1687f, -2.6767f, -0.8074f, 9.0000f}, // humidity
        {-59.5770f, 0.6683f, 1.4265f, -9.0000f, 9.0000f}, // temperature
    },
};
