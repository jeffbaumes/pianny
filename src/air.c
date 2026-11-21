/* air.c - 3D acoustic FDTD with CPML, voxel walls and a driven board.  See air.h.
 *
 * Arrays have a one-cell halo on every side (index 0 and n+1) so the stencils are branch free.  Velocity at index i is the face on
 * the + side of cell i (between cell i and i+1); face 0 and face n are the outer walls and never move.  The pressure halo at n+1 is
 * kept equal to the last interior cell so that the outer faces stay at rest.
 *
 * One step = (1) update all face velocities from the pressure gradient, add the CPML memory terms inside the layers, then impose
 * the walls / the board velocity on the faces that touch them; (2) update the pressures from the velocity divergence (plus CPML).
 * Threads split the grid into slabs of i planes; both phases only read what the other phase wrote, so two barriers per step suffice.
 */
#include "air_internal.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#if defined(__SSE2__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

#define PI 3.14159265358979323846

void air_config_default(AirConfig *c) {
    memset(c, 0, sizeof *c);
    c->rho = 1.2; c->c = 343.0; c->npml = 8; for (int i = 0; i < 6; i++) c->pml[i] = 1;
    c->nthreads = 1; c->sigma_scale = 1.0; c->alpha_hz = 40.0;
}

size_t air_index(const Air *A, int i, int j, int k) { return ((size_t)i * A->NY + j) * A->NZ + k; }
void air_set_cell(Air *A, int i, int j, int k, int m) { if (i >= 1 && i <= A->nx && j >= 1 && j <= A->ny && k >= 1 && k <= A->nz) A->mat[air_index(A, i, j, k)] = (uint8_t)m; }
int air_get_cell(const Air *A, int i, int j, int k) { return A->mat[air_index(A, i, j, k)]; }
void air_set_beta(Air *A, int m, double b) { A->beta[m & 255] = (float)b; }

/* ------------------------------------------------------------------ PML */
static void pml_axis(int n, int np, int lo, int hi, const AirConfig *cf, float *bf, float *af, float *bc, float *ac, Rng2 *fr, Rng2 *cr) {
    const double dx = cf->dx, L = np * dx, m = 3.0;
    const double smax = cf->sigma_scale * 0.8 * (m + 1.0) * cf->c / dx, amax = 2 * PI * cf->alpha_hz;
    for (int i = 0; i < n + 2; i++) {
        for (int kind = 0; kind < 2; kind++) {
            double pos = kind == 0 ? i * dx : (i - 0.5) * dx, d = 0;
            if (np > 0 && lo && pos < L) d = L - pos;
            if (np > 0 && hi && pos > n * dx - L && pos - (n * dx - L) > d) d = pos - (n * dx - L);
            float b = 0, a = 0;
            if (d > 0 || (np > 0 && ((lo && pos <= L + 1e-9) || (hi && pos >= n * dx - L - 1e-9)))) {
                double u = d / L; if (u > 1) u = 1;
                double sg = smax * pow(u, m), al = amax * (1.0 - u);
                if (sg + al > 0) { double e = exp(-(sg + al) * cf->dt); b = (float)e; a = (float)(sg / (sg + al) * (e - 1.0)); }
            }
            if (kind == 0) { bf[i] = b; af[i] = a; } else { bc[i] = b; ac[i] = a; }
        }
    }
    for (int s = 0; s < 2; s++) { fr->lo[s] = 1; fr->hi[s] = 0; cr->lo[s] = 1; cr->hi[s] = 0; }
    if (np > 0 && lo) { fr->lo[0] = 1; fr->hi[0] = np; cr->lo[0] = 1; cr->hi[0] = np; }
    if (np > 0 && hi) { fr->lo[1] = n - np; fr->hi[1] = n - 1; cr->lo[1] = n - np + 1; cr->hi[1] = n; }
}

/* ------------------------------------------------------------- creation */
static void *worker(void *arg);

Air *air_create(const AirConfig *cfg) {
    Air *A = calloc(1, sizeof(Air)); A->cfg = *cfg;
    A->nx = cfg->nx; A->ny = cfg->ny; A->nz = cfg->nz; A->NX = A->nx + 2; A->NY = A->ny + 2; A->NZ = A->nz + 2;
    A->Sx = (size_t)A->NY * A->NZ; A->total = (size_t)A->NX * A->NY * A->NZ;
    if (cfg->c * cfg->dt / cfg->dx > 1.0 / sqrt(3.0) + 1e-9) { free(A); return NULL; }              /* unstable */
    A->p = calloc(A->total, sizeof(float)); A->vx = calloc(A->total, sizeof(float)); A->vy = calloc(A->total, sizeof(float)); A->vz = calloc(A->total, sizeof(float));
    A->mat = calloc(A->total, 1);
    A->c1 = (float)(cfg->dt / (cfg->rho * cfg->dx)); A->c2 = (float)(cfg->rho * cfg->c * cfg->c * cfg->dt / cfg->dx);
    A->srcg = (float)(cfg->rho * cfg->c * cfg->c * cfg->dt / (cfg->dx * cfg->dx * cfg->dx));
    int np = cfg->npml;
    const int n[3] = {A->nx, A->ny, A->nz};
    float **bf[3] = {&A->bvx, &A->bvy, &A->bvz}, **af[3] = {&A->avx, &A->avy, &A->avz}, **bc[3] = {&A->bpx, &A->bpy, &A->bpz}, **ac[3] = {&A->apx, &A->apy, &A->apz};
    Rng2 *fr[3] = {&A->fx, &A->fy, &A->fz}, *cr[3] = {&A->cx, &A->cy, &A->cz};
    for (int a = 0; a < 3; a++) {
        *bf[a] = calloc(n[a] + 2, sizeof(float)); *af[a] = calloc(n[a] + 2, sizeof(float)); *bc[a] = calloc(n[a] + 2, sizeof(float)); *ac[a] = calloc(n[a] + 2, sizeof(float));
        int lo = cfg->pml[2 * a], hi = cfg->pml[2 * a + 1];
        if (np > 0 && n[a] < 2 * np + 4) { free(A); return NULL; }
        pml_axis(n[a], np, lo, hi, cfg, *bf[a], *af[a], *bc[a], *ac[a], fr[a], cr[a]);
        A->has[a] = np > 0 && (lo || hi);
        if (A->has[a]) { A->psi[a] = calloc(A->total, sizeof(float)); A->psi[3 + a] = calloc(A->total, sizeof(float)); }
    }
    A->nthr = cfg->nthreads < 1 ? 1 : (cfg->nthreads > MAXTHR ? MAXTHR : cfg->nthreads);
    if (A->nthr > A->nx) A->nthr = A->nx;
    for (int t = 0; t < A->nthr; t++) { A->ia[t] = 1 + (int)((long)A->nx * t / A->nthr); A->ib[t] = 1 + (int)((long)A->nx * (t + 1) / A->nthr); }
    return A;
}

void air_destroy(Air *A) {
    if (!A) return;
    if (A->nthr > 1 && A->bar.n) {
        A->quit = 1; int ls = A->ls0; atomic_thread_fence(memory_order_seq_cst);
        air__bar(&A->bar, &ls);
        for (int t = 1; t < A->nthr; t++) pthread_join(A->th[t], NULL);
    }
    free(A->p); free(A->vx); free(A->vy); free(A->vz); free(A->mat);
    for (int i = 0; i < 6; i++) free(A->psi[i]);
    free(A->bvx); free(A->avx); free(A->bvy); free(A->avy); free(A->bvz); free(A->avz); free(A->bpx); free(A->apx); free(A->bpy); free(A->apy); free(A->bpz); free(A->apz);
    for (int c = 0; c < 3; c++) { free(A->zl[c]); free(A->il[c]); }
    free(A->dl); free(A->col); free(A);
}

/* ---------------------------------------------------------------- walls */
static int cmp_i32(const void *a, const void *b) { int32_t x = *(const int32_t *)a, y = *(const int32_t *)b; return (x > y) - (x < y); }
static int cmp_imp(const void *a, const void *b) { int32_t x = ((const ImpFace *)a)->idx, y = ((const ImpFace *)b)->idx; return (x > y) - (x < y); }
static int cmp_drv(const void *a, const void *b) { int32_t x = ((const DrvFace *)a)->idx, y = ((const DrvFace *)b)->idx; return (x > y) - (x < y); }

static int lower_i32(const int32_t *v, int n, int32_t key) { int lo = 0, hi = n; while (lo < hi) { int m = (lo + hi) / 2; if (v[m] < key) lo = m + 1; else hi = m; } return lo; }
static int lower_imp(const ImpFace *v, int n, int32_t key) { int lo = 0, hi = n; while (lo < hi) { int m = (lo + hi) / 2; if (v[m].idx < key) lo = m + 1; else hi = m; } return lo; }
static int lower_drv(const DrvFace *v, int n, int32_t key) { int lo = 0, hi = n; while (lo < hi) { int m = (lo + hi) / 2; if (v[m].idx < key) lo = m + 1; else hi = m; } return lo; }

static void add_wall(Air *A, int comp, size_t face, size_t pc, int sgn, int m) {
    float beta = A->beta[m];
    if (beta <= 0) {
        A->zl[comp] = realloc(A->zl[comp], sizeof(int32_t) * (A->nzl[comp] + 1)); A->zl[comp][A->nzl[comp]++] = (int32_t)face;
    } else {
        ImpFace f = {(int32_t)face, (int32_t)pc, (float)(sgn * 2.0 * A->cfg.dt / (A->cfg.rho * A->cfg.dx)), (float)(A->cfg.c * A->cfg.dt / (beta * A->cfg.dx)), 0.f};
        A->il[comp] = realloc(A->il[comp], sizeof(ImpFace) * (A->nil[comp] + 1)); A->il[comp][A->nil[comp]++] = f;
    }
}

int air_finalize(Air *A) {
    const int nx = A->nx, ny = A->ny, nz = A->nz; const size_t Sx = A->Sx, Sy = A->NZ;
    int *colof = NULL;   /* column number of every board cell, by cell index */
    colof = malloc(sizeof(int) * A->total); for (size_t i = 0; i < A->total; i++) colof[i] = -1;
    for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) for (int k = 1; k <= nz; k++) {
        size_t id = air_index(A, i, j, k);
        if (A->mat[id] == MAT_BOARD) { A->col = realloc(A->col, sizeof(Col) * (A->ncol + 1)); A->col[A->ncol] = (Col){i, j, k}; colof[id] = A->ncol++; }
    }
    for (int c = 0; c < 3; c++) { A->nzl[c] = A->nil[c] = 0; }
    A->ndl = 0;
    for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) for (int k = 1; k <= nz; k++) {
        size_t id = air_index(A, i, j, k);
        if (A->mat[id]) continue;
        int m;
        if (i < nx && (m = A->mat[id + Sx])) add_wall(A, 0, id, id, +1, m);
        if (i > 1 && (m = A->mat[id - Sx])) add_wall(A, 0, id - Sx, id, -1, m);
        if (j < ny && (m = A->mat[id + Sy])) add_wall(A, 1, id, id, +1, m);
        if (j > 1 && (m = A->mat[id - Sy])) add_wall(A, 1, id - Sy, id, -1, m);
        if (k < nz && (m = A->mat[id + 1])) {
            if (m == MAT_BOARD) { A->dl = realloc(A->dl, sizeof(DrvFace) * (A->ndl + 1)); A->dl[A->ndl++] = (DrvFace){(int32_t)id, colof[id + 1]}; }
            else add_wall(A, 2, id, id, +1, m);
        }
        if (k > 1 && (m = A->mat[id - 1])) {
            if (m == MAT_BOARD) { A->dl = realloc(A->dl, sizeof(DrvFace) * (A->ndl + 1)); A->dl[A->ndl++] = (DrvFace){(int32_t)(id - 1), colof[id - 1]}; }
            else add_wall(A, 2, id - 1, id, -1, m);
        }
    }
    free(colof);
    for (int c = 0; c < 3; c++) { if (A->nzl[c]) qsort(A->zl[c], A->nzl[c], sizeof(int32_t), cmp_i32); if (A->nil[c]) qsort(A->il[c], A->nil[c], sizeof(ImpFace), cmp_imp); }
    if (A->ndl) qsort(A->dl, A->ndl, sizeof(DrvFace), cmp_drv);
    for (int t = 0; t < A->nthr; t++) {
        int32_t lo = (int32_t)((size_t)A->ia[t] * Sx), hi = (int32_t)((size_t)A->ib[t] * Sx);      /* faces owned by this thread: plane index i in [ia, ib) */
        for (int c = 0; c < 3; c++) {
            A->zr[t][c][0] = lower_i32(A->zl[c], A->nzl[c], lo); A->zr[t][c][1] = lower_i32(A->zl[c], A->nzl[c], hi);
            A->ir[t][c][0] = lower_imp(A->il[c], A->nil[c], lo); A->ir[t][c][1] = lower_imp(A->il[c], A->nil[c], hi);
        }
        A->dr[t][0] = lower_drv(A->dl, A->ndl, lo); A->dr[t][1] = lower_drv(A->dl, A->ndl, hi);
    }
    /* threads start once the geometry is known */
    if (A->nthr > 1 && !A->bar.n) {
        A->bar.n = A->nthr; atomic_init(&A->bar.count, 0); atomic_init(&A->bar.sense, 0); A->ls0 = 0;
        for (int t = 1; t < A->nthr; t++) { A->targ[t].A = A; A->targ[t].t = t; pthread_create(&A->th[t], NULL, worker, &A->targ[t]); }
    }
    return A->ncol;
}

void air_column(const Air *A, int c, int *i, int *j, int *k) { *i = A->col[c].i; *j = A->col[c].j; *k = A->col[c].k; }

/* --------------------------------------------------------------- stepping */
static void vphase(Air *A, int t) {
    const int ia = A->ia[t], ib = A->ib[t], ny = A->ny, nz = A->nz;
    const size_t NY = A->NY, NZ = A->NZ, Sx = A->Sx;
    const float c1 = A->c1;
    const float *restrict p = A->p; float *restrict vx = A->vx, *restrict vy = A->vy, *restrict vz = A->vz;
    for (int i = ia; i < ib; i++) for (int j = 1; j <= ny; j++) {
        const size_t o = ((size_t)i * NY + j) * NZ;
        const float *restrict pp = p + o; float *restrict ax = vx + o, *restrict ay = vy + o, *restrict az = vz + o;
        for (int k = 1; k <= nz; k++) {
            float p0 = pp[k];
            ax[k] -= c1 * (pp[k + Sx] - p0); ay[k] -= c1 * (pp[k + NZ] - p0); az[k] -= c1 * (pp[k + 1] - p0);
        }
    }
    if (A->has[0]) for (int s = 0; s < 2; s++) {
        int lo = A->fx.lo[s] > ia ? A->fx.lo[s] : ia, hi = A->fx.hi[s] < ib - 1 ? A->fx.hi[s] : ib - 1;
        for (int i = lo; i <= hi; i++) { const float b = A->bvx[i], a = A->avx[i];
            for (int j = 1; j <= ny; j++) { const size_t o = ((size_t)i * NY + j) * NZ; float *restrict ps = A->psi[0] + o; const float *restrict pp = p + o; float *restrict ax = vx + o;
                for (int k = 1; k <= nz; k++) { float q = b * ps[k] + a * (pp[k + Sx] - pp[k]); ps[k] = q; ax[k] -= c1 * q; } } }
    }
    if (A->has[1]) for (int i = ia; i < ib; i++) for (int s = 0; s < 2; s++)
        for (int j = A->fy.lo[s]; j <= A->fy.hi[s]; j++) { const float b = A->bvy[j], a = A->avy[j];
            const size_t o = ((size_t)i * NY + j) * NZ; float *restrict ps = A->psi[1] + o; const float *restrict pp = p + o; float *restrict ay = vy + o;
            for (int k = 1; k <= nz; k++) { float q = b * ps[k] + a * (pp[k + NZ] - pp[k]); ps[k] = q; ay[k] -= c1 * q; } }
    if (A->has[2]) for (int i = ia; i < ib; i++) for (int j = 1; j <= ny; j++) { const size_t o = ((size_t)i * NY + j) * NZ;
        float *restrict ps = A->psi[2] + o; const float *restrict pp = p + o; float *restrict az = vz + o;
        for (int s = 0; s < 2; s++) for (int k = A->fz.lo[s]; k <= A->fz.hi[s]; k++) { float q = A->bvz[k] * ps[k] + A->avz[k] * (pp[k + 1] - pp[k]); ps[k] = q; az[k] -= c1 * q; } }
    /* walls and the board */
    for (int e = A->zr[t][0][0]; e < A->zr[t][0][1]; e++) vx[A->zl[0][e]] = 0.f;
    for (int e = A->zr[t][1][0]; e < A->zr[t][1][1]; e++) vy[A->zl[1][e]] = 0.f;
    for (int e = A->zr[t][2][0]; e < A->zr[t][2][1]; e++) vz[A->zl[2][e]] = 0.f;
    float *vv[3] = {vx, vy, vz};
    for (int c = 0; c < 3; c++) for (int e = A->ir[t][c][0]; e < A->ir[t][c][1]; e++) {
        ImpFace *f = &A->il[c][e]; float vn = ((1.f - f->alpha) * f->v + f->k * p[f->pc]) / (1.f + f->alpha); f->v = vn; vv[c][f->idx] = vn;
    }
    for (int e = A->dr[t][0]; e < A->dr[t][1]; e++) vz[A->dl[e].idx] = A->vzc ? A->vzc[A->dl[e].col] : 0.f;
}

static void pphase(Air *A, int t) {
    const int ia = A->ia[t], ib = A->ib[t], nx = A->nx, ny = A->ny, nz = A->nz;
    const size_t NY = A->NY, NZ = A->NZ, Sx = A->Sx;
    const float c2 = A->c2;
    float *restrict p = A->p; const float *restrict vx = A->vx, *restrict vy = A->vy, *restrict vz = A->vz;
    for (int i = ia; i < ib; i++) for (int j = 1; j <= ny; j++) {
        const size_t o = ((size_t)i * NY + j) * NZ;
        float *restrict pp = p + o; const float *restrict ax = vx + o, *restrict ay = vy + o, *restrict az = vz + o;
        for (int k = 1; k <= nz; k++) pp[k] -= c2 * ((ax[k] - ax[k - Sx]) + (ay[k] - ay[k - NZ]) + (az[k] - az[k - 1]));
    }
    if (A->has[0]) for (int s = 0; s < 2; s++) {
        int lo = A->cx.lo[s] > ia ? A->cx.lo[s] : ia, hi = A->cx.hi[s] < ib - 1 ? A->cx.hi[s] : ib - 1;
        for (int i = lo; i <= hi; i++) { const float b = A->bpx[i], a = A->apx[i];
            for (int j = 1; j <= ny; j++) { const size_t o = ((size_t)i * NY + j) * NZ; float *restrict ps = A->psi[3] + o; const float *restrict ax = vx + o; float *restrict pp = p + o;
                for (int k = 1; k <= nz; k++) { float q = b * ps[k] + a * (ax[k] - ax[k - Sx]); ps[k] = q; pp[k] -= c2 * q; } } }
    }
    if (A->has[1]) for (int i = ia; i < ib; i++) for (int s = 0; s < 2; s++)
        for (int j = A->cy.lo[s]; j <= A->cy.hi[s]; j++) { const float b = A->bpy[j], a = A->apy[j];
            const size_t o = ((size_t)i * NY + j) * NZ; float *restrict ps = A->psi[4] + o; const float *restrict ay = vy + o; float *restrict pp = p + o;
            for (int k = 1; k <= nz; k++) { float q = b * ps[k] + a * (ay[k] - ay[k - NZ]); ps[k] = q; pp[k] -= c2 * q; } }
    if (A->has[2]) for (int i = ia; i < ib; i++) for (int j = 1; j <= ny; j++) { const size_t o = ((size_t)i * NY + j) * NZ;
        float *restrict ps = A->psi[5] + o; const float *restrict az = vz + o; float *restrict pp = p + o;
        for (int s = 0; s < 2; s++) for (int k = A->cz.lo[s]; k <= A->cz.hi[s]; k++) { float q = A->bpz[k] * ps[k] + A->apz[k] * (az[k] - az[k - 1]); ps[k] = q; pp[k] -= c2 * q; } }
    /* halo: keep the pressure just outside the grid equal to the last cell so the outer faces stay at rest */
    for (int i = ia; i < ib; i++) {
        for (int k = 1; k <= nz; k++) p[((size_t)i * NY + ny + 1) * NZ + k] = p[((size_t)i * NY + ny) * NZ + k];
        for (int j = 1; j <= ny; j++) p[((size_t)i * NY + j) * NZ + nz + 1] = p[((size_t)i * NY + j) * NZ + nz];
    }
    if (ib == nx + 1) memcpy(p + (size_t)(nx + 1) * Sx, p + (size_t)nx * Sx, sizeof(float) * Sx);
}

void air__bar(Bar *b, int *ls) {
    *ls = !*ls;
    if (atomic_fetch_add(&b->count, 1) == b->n - 1) { atomic_store(&b->count, 0); atomic_store(&b->sense, *ls); return; }
    int spins = 0, yields = 0;
    while (atomic_load(&b->sense) != *ls) {
        if (++spins > 3000) { spins = 0; if (++yields > 400) usleep(200); else sched_yield(); }
    }
}

static void thread_setup(void) {
#if defined(__SSE2__)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON); _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
}

static void *worker(void *arg) {
    Air *A = ((WArg *)arg)->A; int t = ((WArg *)arg)->t, ls = 0;
    thread_setup();
    for (;;) {
        air__bar(&A->bar, &ls);                 /* start */
        if (A->quit) break;
        vphase(A, t);
        air__bar(&A->bar, &ls);
        pphase(A, t);
        air__bar(&A->bar, &ls);                 /* end */
    }
    return NULL;
}

void air_step(Air *A, const float *vz) {
    A->vzc = vz;
    if (A->nthr == 1) { vphase(A, 0); pphase(A, 0); }
    else {
        int *ls = &A->ls0;
        air__bar(&A->bar, ls); vphase(A, 0); air__bar(&A->bar, ls); pphase(A, 0); air__bar(&A->bar, ls);
    }
    for (int q = 0; q < A->nprobe; q++) { double s = 0; for (int n = 0; n < 8; n++) s += A->pw[q][n] * A->p[A->pidx[q][n]]; A->pval[q] = s; }
    A->steps++;
}

void air_inject(Air *A, int i, int j, int k, double q) { A->p[air_index(A, i, j, k)] += (float)(A->srcg * q); }

int air_probe_add(Air *A, double x, double y, double z) {
    int id = A->nprobe++; double u[3] = {x / A->cfg.dx + 0.5, y / A->cfg.dx + 0.5, z / A->cfg.dx + 0.5};
    int i0[3]; double f[3];
    for (int a = 0; a < 3; a++) { i0[a] = (int)floor(u[a]); f[a] = u[a] - i0[a]; }
    for (int n = 0; n < 8; n++) {
        int di = n & 1, dj = (n >> 1) & 1, dk = (n >> 2) & 1;
        int i = i0[0] + di, j = i0[1] + dj, k = i0[2] + dk;
        if (i < 1) i = 1; if (i > A->nx) i = A->nx; if (j < 1) j = 1; if (j > A->ny) j = A->ny; if (k < 1) k = 1; if (k > A->nz) k = A->nz;
        A->pidx[id][n] = (int32_t)air_index(A, i, j, k);
        A->pw[id][n] = (float)((di ? f[0] : 1 - f[0]) * (dj ? f[1] : 1 - f[1]) * (dk ? f[2] : 1 - f[2]));
    }
    return id;
}
double air_probe(const Air *A, int id) { return A->pval[id]; }
void air_probe_inject(Air *A, int id, double q) { for (int n = 0; n < 8; n++) A->p[A->pidx[id][n]] += (float)(A->srcg * q * A->pw[id][n]); }
float air_pressure(const Air *A, int i, int j, int k) { return A->p[air_index(A, i, j, k)]; }
static uint64_t fnv(uint64_t h, const void *p, size_t n) { const unsigned char *b = p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; } return h; }
uint64_t air_hash(const Air *A, uint64_t h) {
    const AirConfig *c = &A->cfg; double cv[7] = {c->dx, c->dt, c->rho, c->c, c->sigma_scale, c->alpha_hz, (double)c->npml};
    h = fnv(h, cv, sizeof cv); h = fnv(h, c->pml, sizeof c->pml); int n[3] = {A->nx, A->ny, A->nz}; h = fnv(h, n, sizeof n);
    h = fnv(h, A->beta, sizeof A->beta); h = fnv(h, A->mat, A->total);
    h = fnv(h, &A->nprobe, sizeof A->nprobe); h = fnv(h, A->pidx, sizeof(int32_t) * 8 * A->nprobe); h = fnv(h, A->pw, sizeof(float) * 8 * A->nprobe);
    return h;
}
void air_reset(Air *A) {
    memset(A->p, 0, sizeof(float) * A->total); memset(A->vx, 0, sizeof(float) * A->total); memset(A->vy, 0, sizeof(float) * A->total); memset(A->vz, 0, sizeof(float) * A->total);
    for (int i = 0; i < 6; i++) if (A->psi[i]) memset(A->psi[i], 0, sizeof(float) * A->total);
    for (int c = 0; c < 3; c++) for (int e = 0; e < A->nil[c]; e++) A->il[c][e].v = 0.f;
    for (int q = 0; q < A->nprobe; q++) A->pval[q] = 0;
    A->steps = 0;
}

void air_column_force(const Air *A, float *f) {
    const float dA = (float)(A->cfg.dx * A->cfg.dx);
    for (int c = 0; c < A->ncol; c++) {
        size_t id = air_index(A, A->col[c].i, A->col[c].j, A->col[c].k); float s = 0;
        if (!A->mat[id - 1]) s += A->p[id - 1];
        if (!A->mat[id + 1]) s -= A->p[id + 1];
        f[c] = s * dA;
    }
}

double air_pmax(const Air *A) { double m = 0; for (size_t i = 0; i < A->total; i++) { double a = fabs(A->p[i]); if (!(a <= m)) m = a; } return m; }
double air_cells(const Air *A) { return (double)A->nx * A->ny * A->nz; }
long air_steps(const Air *A) { return A->steps; }
