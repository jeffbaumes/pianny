/* airtest - validation of the 3D acoustic solver (src/air.c) against closed-form acoustics.
 *   airtest mono           point source in free space vs the exact monopole  p = rho Q'(t - r/c) / (4 pi r); PML reflection
 *   airtest baffle [f]     a vibrating plate in a rigid baffle vs the Rayleigh integral
 *   airtest bench [T]      the piano-sized grid: time per step with T threads
 * exit status 0 when every check passes (tests/test_piano.py runs this).
 */
#include "../src/air.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PI 3.14159265358979323846
static const double RHO = 1.2, C = 343.0;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static Air *make(int nx, int ny, int nz, double dx, int nthr, const int *pml, int npml) {
    AirConfig cf; air_config_default(&cf);
    cf.nx = nx; cf.ny = ny; cf.nz = nz; cf.dx = dx; cf.dt = 0.99 * dx / (C * sqrt(3.0)); cf.nthreads = nthr; cf.npml = npml;
    if (pml) memcpy(cf.pml, pml, sizeof(int) * 6);
    return air_create(&cf);
}

/* ---------------------------------------------------------------- monopole */
#ifndef SRC_OFF
#define SRC_OFF (-0.5)
#endif
static const double Q0 = 1e-3;                                         /* peak volume velocity, m^3/s */
static double gauss(double t, double t0, double w) { double u = (t - t0) / w; return exp(-0.5 * u * u); }
static double gauss_d(double t, double t0, double w) { double u = (t - t0) / w; return -u * exp(-0.5 * u * u) / w; }

/* run a point source in an N^3 grid (source in the middle); record the probes along +x at distances rs */
static void run_mono(int N, double dx, int npml, int nsteps, const double *rs, int nr, double *rec, double w, double t0, double *dt_out) {
    Air *A = make(N, N, N, dx, 1, NULL, npml);
    const double dt = 0.99 * dx / (C * sqrt(3.0)); const int c0 = N / 2; *dt_out = dt;
    int pr[4]; for (int r = 0; r < nr; r++) pr[r] = air_probe_add(A, (c0 - 0.5) * dx + rs[r], (c0 - 0.5) * dx, (c0 - 0.5) * dx);
    air_finalize(A);
    for (int n = 0; n < nsteps; n++) {
        air_inject(A, c0, c0, c0, Q0 * gauss((n + SRC_OFF) * dt, t0, w));
        air_step(A, NULL);
        for (int r = 0; r < nr; r++) rec[r * nsteps + n] = air_probe(A, pr[r]);
    }
    air_destroy(A);
}

static int mono(void) {
    const double dx = 0.05; const int nsteps = 600; const double rs[2] = {0.5, 1.0};
    const double dt = 0.99 * dx / (C * sqrt(3.0)), w = 8 * dt, t0 = 6 * w;
    static double a[2 * 600], b[2 * 600]; double dtt;
    run_mono(64, dx, 8, nsteps, rs, 2, a, w, t0, &dtt);
    run_mono(128, dx, 8, nsteps, rs, 2, b, w, t0, &dtt);
    int ok = 1;
    for (int r = 0; r < 2; r++) {
        /* exact free-field waveform, probe values are at time (n+1) dt, the source was added at n dt */
        double num = 0, den = 0, pk = 0, ref[600];
        for (int n = 0; n < nsteps; n++) {
            double t = (n + 1) * dt - rs[r] / C; ref[n] = RHO * Q0 * gauss_d(t, t0, w) / (4 * PI * rs[r]);
            if (fabs(ref[n]) > pk) pk = fabs(ref[n]);
        }
        /* only the first pass of the pulse (before any reflection can have come back) */
        int n1 = (int)((t0 + 8 * w + (rs[r] + 0.3) / C) / dt); if (n1 > nsteps) n1 = nsteps;
        for (int n = 0; n < n1; n++) { double e = b[r * nsteps + n] - ref[n]; num += e * e; den += ref[n] * ref[n]; }
        double e_rms = sqrt(num / den), pk_sim = 0; for (int n = 0; n < n1; n++) if (fabs(b[r * nsteps + n]) > pk_sim) pk_sim = fabs(b[r * nsteps + n]);
        printf("monopole r=%.1f m: peak exact %.4f Pa, simulated %.4f Pa (%.2f dB), waveform error %.2f %%\n", rs[r], pk, pk_sim, 20 * log10(pk_sim / pk), 100 * e_rms);
        if (e_rms > 0.06 || fabs(20 * log10(pk_sim / pk)) > 0.5) ok = 0;
    }
    /* PML: small grid vs the large grid (no reflections in the window): reflected energy relative to the pulse */
    for (int r = 0; r < 2; r++) {
        double num = 0, den = 0; int n0 = (int)((t0 + 6 * w) / dt), n1 = (int)(0.012 / dt);
        for (int n = 0; n < n1; n++) { double d = a[r * nsteps + n] - b[r * nsteps + n], s = b[r * nsteps + n]; num += d * d; if (n < n0 + 60) den += s * s; }
        printf("PML (8 cells, grid 64^3 vs 128^3) at r=%.1f m: reflected energy %.1f dB re the direct pulse\n", rs[r], 10 * log10(num / den + 1e-30));
        if (10 * log10(num / den + 1e-30) > -30) ok = 0;
    }
    printf("monopole/PML: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}

/* ------------------------------------------------------------------ baffle */
static int baffle(double f) {
    const double dx = 0.03, om = 2 * PI * f, k = om / C, V = 1e-3;
    const int nx = 64, ny = 64, nz = 48, np = 8, i0 = 22, j0 = 24, LX = 21, LY = 16;      /* plate 0.63 x 0.48 m */
    const int pml[6] = {1, 1, 1, 1, 0, 1};
    Air *A = make(nx, ny, nz, dx, 1, pml, np);
    air_set_beta(A, 1, 0.0);
    for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) { air_set_cell(A, i, j, 1, 1); air_set_cell(A, i, j, 2, 1); }
    for (int i = i0; i < i0 + LX; i++) for (int j = j0; j < j0 + LY; j++) air_set_cell(A, i, j, 2, 254);
    int nc = air_finalize(A);
    const double zs = 2 * dx, px0 = (i0 - 1) * dx, py0 = (j0 - 1) * dx, Lx = LX * dx, Ly = LY * dx;
    float *vz = calloc(nc, sizeof(float)); double *sh = malloc(sizeof(double) * nc);
    for (int c = 0; c < nc; c++) { int i, j, kk; air_column(A, c, &i, &j, &kk); sh[c] = sin(PI * (i - i0 + 0.5) * dx / Lx) * sin(PI * (j - j0 + 0.5) * dx / Ly); }
    const double pts[3][3] = {{px0 + 0.5 * Lx, py0 + 0.5 * Ly, zs + 0.6}, {px0 + 0.5 * Lx + 0.35, py0 + 0.5 * Ly + 0.25, zs + 0.5}, {px0 + 0.2 * Lx, py0 + 0.5 * Ly - 0.2, zs + 0.35}};
    int pr[3]; for (int q = 0; q < 3; q++) pr[q] = air_probe_add(A, pts[q][0], pts[q][1], pts[q][2]);
    const double dt = 0.99 * dx / (C * sqrt(3.0)), T = 1 / f; const int nper = 34, nsteps = (int)(nper * T / dt);
    double a[3] = {0, 0, 0}, b[3] = {0, 0, 0}; int cnt = 0;
    for (int n = 0; n < nsteps; n++) {
        double t = (n + 0.5) * dt, ramp = t < 10 * T ? 0.5 - 0.5 * cos(PI * t / (10 * T)) : 1.0;
        for (int c = 0; c < nc; c++) vz[c] = (float)(V * ramp * sh[c] * sin(om * t));
        air_step(A, vz);
        if (t > (nper - 8) * T) { double tp = (n + 1) * dt; cnt++; for (int q = 0; q < 3; q++) { double p = air_probe(A, pr[q]); a[q] += p * sin(om * tp); b[q] += p * cos(om * tp); } }
    }
    int ok = 1;
    for (int q = 0; q < 3; q++) {
        double Pre = 2 * a[q] / cnt, Pim = 2 * b[q] / cnt;
        /* Rayleigh integral over the plate (fine sampling), P = (j om rho / 2 pi) V int shape e^{-jkr}/r dA */
        double sr = 0, si = 0; const int M = 160;
        for (int ix = 0; ix < M; ix++) for (int iy = 0; iy < M; iy++) {
            double x = (ix + 0.5) * Lx / M, y = (iy + 0.5) * Ly / M, s = sin(PI * x / Lx) * sin(PI * y / Ly);
            double rx = pts[q][0] - px0 - x, ry = pts[q][1] - py0 - y, rz = pts[q][2] - zs, r = sqrt(rx * rx + ry * ry + rz * rz);
            sr += s * cos(k * r) / r; si -= s * sin(k * r) / r;
        }
        double dA = Lx * Ly / (M * M), Sre = sr * dA, Sim = si * dA, sc = om * RHO / (2 * PI) * V;
        double Rre = -sc * Sim, Rim = sc * Sre;                             /* j * S * sc */
        double ampr = hypot(Pre, Pim) / hypot(Rre, Rim), dph = atan2(Pim, Pre) - atan2(Rim, Rre); while (dph > PI) dph -= 2 * PI; while (dph < -PI) dph += 2 * PI;
        printf("baffle %.0f Hz, point %d: FDTD %.4f Pa  Rayleigh %.4f Pa  ratio %.3f (%.2f dB), phase difference %.3f rad\n", f, q, hypot(Pre, Pim), hypot(Rre, Rim), ampr, 20 * log10(ampr), dph);
        if (fabs(20 * log10(ampr)) > 0.6 || fabs(dph) > 0.12) ok = 0;
    }
    printf("baffle: %s\n", ok ? "PASS" : "FAIL");
    free(vz); free(sh); air_destroy(A);
    return !ok;
}

/* ------------------------------------------------------------------- bench */
static int bench(int nthr, int small) {
    const double dx = small ? 0.0544 : 0.0272; const int nx = small ? 56 : 86, ny = small ? 65 : 108, nz = small ? 50 : 84;
    Air *A = make(nx, ny, nz, dx, nthr, NULL, 8);
    air_finalize(A);
    air_inject(A, 40, 50, 40, 1e-3);
    for (int n = 0; n < 20; n++) air_step(A, NULL);
    double t0 = now(); const int N = 300;
    for (int n = 0; n < N; n++) air_step(A, NULL);
    double el = now() - t0;
    printf("%d x %d x %d = %.2f M cells, %d thread(s): %.3f ms/step  (%.1f Mcell-updates/s)   10 s of audio at 22.05 kHz: %.0f s\n", nx, ny, nz, air_cells(A) / 1e6, nthr, 1e3 * el / N, air_cells(A) * N / el / 1e6, el / N * 220500);
    air_destroy(A); return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "baffle")) { int bad = baffle(argc > 2 ? atof(argv[2]) : 500.0); if (!bad && argc <= 2) bad = baffle(900.0); return bad; }
    if (argc > 1 && !strcmp(argv[1], "bench")) return bench(argc > 2 ? atoi(argv[2]) : 1, argc > 3);
    return mono();
}
