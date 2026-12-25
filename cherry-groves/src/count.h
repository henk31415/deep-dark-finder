// Exact size of the cherry grove at a place, see count.c
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct CG CG;
CG *cg_new(int lb); // lb: 0 = normal worlds, 1 = Large Biomes
void cg_seed(CG *c, uint64_t seed);
int cg_cherry(const CG *c, int i, int j); // is the 4-block cell i, j cherry grove?
double cg_count(CG *c, double x, double z, int step, int r, double *cx, double *cz);

#ifdef __cplusplus
}
#endif
