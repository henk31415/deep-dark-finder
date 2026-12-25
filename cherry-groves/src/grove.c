// Exact size of the cherry grove at a place, and the spot in it that is farthest from its edge.
//   ./grove SEED X Z          normal worlds
//   ./grove SEED X Z LB       Large Biomes
// x and z may be up to 256 blocks away from the grove.
#include "count.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 4096
#define MIN(a, b) ((a) < (b) ? (a) : (b))

int main(int argc, char **argv)
{
    if (argc < 4 || (argc > 4 && strcmp(argv[4], "LB"))) {
        fprintf(stderr, "usage: ./grove SEED X Z [LB]\n");
        return 1;
    }
    const long long seed = strtoll(argv[1], 0, 10);
    CG *g = cg_new(argc > 4);
    cg_seed(g, seed);
    double a, b;
    double size = cg_count(g, atof(argv[2]), atof(argv[3]), 1, 256, &a, &b);
    if (size == 0) {
        printf("no cherry grove within 256 blocks\n");
        return 1;
    }
    // again from its middle: the count reaches 8,192 blocks in every direction
    size = cg_count(g, a, b, 1, 0, &a, &b);

    // the grove once more, as a picture. m: 0 = not seen, 1 = grove, 2 = something else
    const int X = (int)(a / 4) - N / 2, Z = (int)(b / 4) - N / 2; // cell in the corner
    const int D[4] = {1, -1, N, -N};
    uint8_t *m = calloc(N, N);
    int *st = malloc(sizeof(int) * N * N), *d = calloc((size_t)N * N, sizeof(int)), k = 0;
    st[k++] = N / 2 * N + N / 2;
    m[st[0]] = 1;
    for (int h = 0; h < k; h++)
        for (int q = 0; q < 4; q++) {
            const int c = st[h] + D[q], i = c % N, j = c / N;
            if (m[c]) continue;
            m[c] = i > 0 && j > 0 && i < N - 1 && j < N - 1 && cg_cherry(g, X + i, Z + j) ? 1 : 2;
            if (m[c] == 1) st[k++] = c;
        }

    // distance to the edge in cells, in two passes
    int best = st[0];
    for (int c = N; c < N * (N - 1); c++)
        if (m[c] == 1) d[c] = 1 + MIN(MIN(d[c - 1], d[c - N - 1]), MIN(d[c - N], d[c - N + 1]));
    for (int c = N * (N - 1); c-- > N;)
        if (m[c] == 1) {
            const int e = 1 + MIN(MIN(d[c + 1], d[c + N + 1]), MIN(d[c + N], d[c + N - 1]));
            d[c] = MIN(d[c], e);
            if (d[c] > d[best]) best = c;
        }
    printf("%.0f blocks, seed %lld, spot %d %d with %d blocks of cherry on every side\n", size,
           seed, (X + best % N) * 4 + 2, (Z + best / N) * 4 + 2, (d[best] - 1) * 4);
    return 0;
}
