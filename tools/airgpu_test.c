/* airgpu_test - the GPU solver against the CPU solver, speed, and a picture.
 *   airgpu_test mono              point source: GPU and CPU microphone signals must agree
 *   airgpu_test baffle            driven plate in a baffle with absorbing walls: GPU vs CPU
 *   airgpu_test bench [N]         piano-sized grid, N steps (default 400): CPU (4 threads) vs GPU time per step
 *   airgpu_test png out.png       a pressure slice of a point source next to a wall, drawn on the GPU
 */
#include "../src/airgpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define PI 3.14159265358979323846
static const double C = 343.0;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static Air *make(int nx, int ny, int nz, double dx, int nthr, const int *pml) {
    AirConfig cf; air_config_default(&cf);
    cf.nx = nx; cf.ny = ny; cf.nz = nz; cf.dx = dx; cf.dt = 0.99 * dx / (C * sqrt(3.0)); cf.nthreads = nthr; cf.npml = 8;
    if (pml) memcpy(cf.pml, pml, sizeof(int) * 6);
    return air_create(&cf);
}

static int mono(void) {
    const int N = 64, nsteps = 500; const double dx = 0.05, dt = 0.99 * dx / (C * sqrt(3.0)), w = 8 * dt, t0 = 6 * w;
    Air *A = make(N, N, N, dx, 1, NULL); const int c0 = N / 2;
    air_set_beta(A, 1, 0.3); for (int i = 8; i <= 12; i++) for (int j = 20; j <= 40; j++) for (int k = 20; k <= 40; k++) air_set_cell(A, i, j, k, 1);   /* a slab with an admittance */
    int pr[2]; pr[0] = air_probe_add(A, (c0 - 0.5) * dx + 0.5, (c0 - 0.5) * dx, (c0 - 0.5) * dx); pr[1] = air_probe_add(A, (c0 - 0.5) * dx - 0.4, (c0 - 0.5) * dx + 0.3, (c0 - 0.5) * dx);
    air_finalize(A);
    AirGpu *g = airgpu_create(A, NULL, NULL, 256); if (!g) { printf("no GPU\n"); return 2; }
    printf("GPU: %s\n", airgpu_name(g));
    int cell = (int)air_index(A, c0, c0, c0); airgpu_set_sources(g, 1, &cell);
    float *gp = malloc(sizeof(float) * nsteps * 2), *cp = malloc(sizeof(float) * nsteps * 2);
    for (int n = 0; n < nsteps; n++) {
        float q = (float)(1e-3 * exp(-0.5 * pow((n - 0.5) * dt - t0, 2) / (w * w)));
        air_inject(A, c0, c0, c0, q); air_step(A, NULL); cp[2 * n] = (float)air_probe(A, pr[0]); cp[2 * n + 1] = (float)air_probe(A, pr[1]);
        airgpu_push(g, NULL, &q);
        if (airgpu_pending(g) == 100) airgpu_flush(g, gp + 2 * (n - 99));
    }
    int rest = airgpu_pending(g); airgpu_flush(g, gp + 2 * (nsteps - rest));
    double pk = 0, err = 0; for (int i = 0; i < 2 * nsteps; i++) { if (fabsf(cp[i]) > pk) pk = fabsf(cp[i]); }
    for (int i = 0; i < 2 * nsteps; i++) { double e = fabs(cp[i] - gp[i]); if (e > err) err = e; }
    printf("monopole + admittance slab: CPU peak %.4f Pa, max |GPU - CPU| = %.2e Pa (%.1f dB re peak)\n", pk, err, 20 * log10(err / pk + 1e-30));
    int ok = pk > 0.01 && err / pk < 1e-3;
    printf("gpu mono: %s\n", ok ? "PASS" : "FAIL"); return !ok;
}

static int baffle(void) {
    const double dx = 0.03, f = 700.0, om = 2 * PI * f;
    const int nx = 64, ny = 64, nz = 48, i0 = 22, j0 = 24, LX = 21, LY = 16, pml[6] = {1, 1, 1, 1, 0, 1};
    Air *A = make(nx, ny, nz, dx, 1, pml);
    air_set_beta(A, 1, 0.0); air_set_beta(A, 2, 0.15);
    for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) { air_set_cell(A, i, j, 1, 1); air_set_cell(A, i, j, 2, 1); }
    for (int i = 40; i <= 48; i++) for (int j = 10; j <= 50; j++) for (int k = 3; k <= 20; k++) air_set_cell(A, i, j, k, 2);                 /* an absorbing screen */
    for (int i = i0; i < i0 + LX; i++) for (int j = j0; j < j0 + LY; j++) air_set_cell(A, i, j, 2, 254);
    int nc = air_finalize(A);
    int pr = air_probe_add(A, 0.5 * nx * dx, 0.5 * ny * dx - 0.3, 0.06 + 0.6);
    AirGpu *g = airgpu_create(A, NULL, NULL, 256); if (!g) { printf("no GPU\n"); return 2; }
    const int nsteps = 600; float *vz = calloc(nc, 4), *sh = malloc(4 * nc), *cp = malloc(4 * nsteps), *gp = malloc(4 * nsteps);
    for (int c = 0; c < nc; c++) { int i, j, k; air_column(A, c, &i, &j, &k); sh[c] = (float)(sin(PI * (i - i0 + 0.5) / LX) * sin(PI * (j - j0 + 0.5) / LY)); }
    const double dt = 0.99 * dx / (C * sqrt(3.0));
    for (int n = 0; n < nsteps; n++) {
        double t = (n + 0.5) * dt, ramp = t < 0.008 ? 0.5 - 0.5 * cos(PI * t / 0.008) : 1.0;
        for (int c = 0; c < nc; c++) vz[c] = (float)(1e-3 * ramp * sh[c] * sin(om * t));
        air_step(A, vz); cp[n] = (float)air_probe(A, pr);
        airgpu_push(g, vz, NULL);
        if (airgpu_pending(g) == 150) airgpu_flush(g, gp + n - 149);
    }
    double pk = 0, err = 0; for (int n = 0; n < nsteps; n++) { if (fabsf(cp[n]) > pk) pk = fabsf(cp[n]); double e = fabs(cp[n] - gp[n]); if (e > err) err = e; }
    printf("driven plate + impedance screen: CPU peak %.4f Pa, max |GPU - CPU| = %.2e Pa (%.1f dB re peak)\n", pk, err, 20 * log10(err / pk + 1e-30));
    int ok = pk > 0.01 && err / pk < 1e-3; printf("gpu baffle: %s\n", ok ? "PASS" : "FAIL"); return !ok;
}

static int bench(int steps) {
    const double dx = 0.0272; int nx = 94, ny = 114, nz = 90;
    if (getenv("AIRBENCH_N")) { double sc = atof(getenv("AIRBENCH_N")); nx = (int)(nx * sc); ny = (int)(ny * sc); nz = (int)(nz * sc); }
    Air *A = make(nx, ny, nz, dx, 4, NULL); int pr = air_probe_add(A, 1.0, 1.0, 1.0); (void)pr;
    air_finalize(A); air_inject(A, 40, 50, 40, 1e-3);
    AirGpu *g = airgpu_create(A, NULL, NULL, 512); if (!g) { printf("no GPU\n"); return 2; }
    printf("GPU: %s; grid %d x %d x %d = %.2f M cells\n", airgpu_name(g), nx, ny, nz, air_cells(A) / 1e6);
    for (int n = 0; n < 20; n++) air_step(A, NULL);
    double t0 = now(); for (int n = 0; n < steps; n++) air_step(A, NULL); double tc = (now() - t0) / steps;
    float *out = malloc(sizeof(float) * 512);
    for (int rep = 0; rep < 2; rep++) {
        int B = rep == 0 ? 64 : 256; t0 = now(); int done = 0;
        while (done < steps) { for (int b = 0; b < B && done < steps; b++, done++) airgpu_push(g, NULL, NULL); airgpu_flush(g, out); }
        double tg = (now() - t0) / steps;
        printf("batch %3d: GPU %.3f ms/step   CPU (4 threads) %.3f ms/step   speed-up %.2fx\n", B, tg * 1e3, tc * 1e3, tc / tg);
    }
    return 0;
}

static int png(const char *path) {
    const int N = 96; const double dx = 0.03;
    Air *A = make(N, N, N, dx, 4, NULL);
    air_set_beta(A, 1, 0.0);
    for (int i = 50; i <= 53; i++) for (int j = 10; j <= 80; j++) for (int k = 10; k <= 60; k++) air_set_cell(A, i, j, k, 1);       /* a rigid wall with an opening below */
    for (int i = 50; i <= 53; i++) for (int j = 40; j <= 55; j++) for (int k = 10; k <= 25; k++) air_set_cell(A, i, j, k, 0);
    air_finalize(A); int pr = air_probe_add(A, 2.0, 1.5, 1.5); (void)pr;
    AirGpu *g = airgpu_create(A, NULL, NULL, 256); if (!g) return 2;
    int cell = (int)air_index(A, 30, 48, 18); airgpu_set_sources(g, 1, &cell);
    const double dt = 0.99 * dx / (C * sqrt(3.0)), w = 6 * dt, t0 = 5 * w;
    for (int n = 0; n < 150; n++) { float q = (float)(2e-3 * exp(-0.5 * pow((n - 0.5) * dt - t0, 2) / (w * w))); airgpu_push(g, NULL, &q); }
    airgpu_flush(g, NULL);
    AirView v = {.axis = 2, .index = 18, .gain = 0.5f};
    int rc = airgpu_view_png(g, path, 700, 700, &v);
    printf("wrote %s (%d)\n", path, rc); return rc;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "baffle")) return baffle();
    if (argc > 1 && !strcmp(argv[1], "bench")) return bench(argc > 2 ? atoi(argv[2]) : 400);
    if (argc > 2 && !strcmp(argv[1], "png")) return png(argv[2]);
    return mono();
}
