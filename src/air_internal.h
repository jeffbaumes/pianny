/* air_internal.h - the solver's state, shared by the CPU solver (air.c) and the GPU backend (airgpu.c). */
#ifndef AIR_INTERNAL_H
#define AIR_INTERNAL_H
#include "air.h"
#include <stdatomic.h>
#include <pthread.h>
#define MAT_BOARD 254
#define MAXTHR 16

typedef struct { int32_t idx, pc; float k, alpha, v; } ImpFace;      /* locally reacting wall face */
typedef struct { int32_t idx, col; } DrvFace;                        /* face of a driven board column */
typedef struct { int i, j, k; } Col;
typedef struct { int lo[2], hi[2]; } Rng2;                           /* up to two index ranges (low side, high side), inclusive */

typedef struct { atomic_int count, sense; int n; } Bar;
void air__bar(Bar *b, int *ls);
struct Air;
typedef struct { struct Air *A; int t; } WArg;

struct Air {
    AirConfig cfg;
    int nx, ny, nz, NX, NY, NZ, nthr;
    size_t Sx, total;
    float *p, *vx, *vy, *vz;
    float *psi[6];                                  /* CPML memory: vx vy vz (velocity update), px py pz (pressure update) */
    uint8_t *mat; float beta[256];
    float c1, c2, srcg;
    float *bvx, *avx, *bvy, *avy, *bvz, *avz, *bpx, *apx, *bpy, *apy, *bpz, *apz;
    Rng2 fx, fy, fz, cx, cy, cz;                    /* PML ranges: faces (velocity update) and cells (pressure update) */
    int has[3];
    /* wall lists */
    int32_t *zl[3]; int nzl[3];
    ImpFace *il[3]; int nil[3];
    DrvFace *dl; int ndl;
    Col *col; int ncol;
    const float *vzc;
    /* per thread ranges */
    int ia[MAXTHR], ib[MAXTHR];
    int zr[MAXTHR][3][2], ir[MAXTHR][3][2], dr[MAXTHR][2];
    /* probes */
    int nprobe; int32_t pidx[8][8]; float pw[8][8]; double pval[8];
    long steps;
    /* threads */
    pthread_t th[MAXTHR]; Bar bar; int quit; int ls0;
    WArg targ[MAXTHR];
};


#endif
