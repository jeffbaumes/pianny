/* room.c - room impulse responses: image sources + diffuse tail, in octave bands (see room.h). */
#include "room.h"
#include "fft.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
static const double C = 343.0;
/* air absorption, intensity attenuation per metre (20 C, ~50% relative humidity, after ISO 9613-1) */
static const double MAIR[ROOM_NB] = {0.0001, 0.0003, 0.0006, 0.0011, 0.0024, 0.0072, 0.025};

static double fc_band(int b) { return 125.0 * pow(2.0, b); }
/* complementary band weights: raised-cosine crossovers on a log-frequency axis, sum over bands = 1 */
static double band_w(int b, double f) {
    if (f <= 0) return b == 0;
    double u = log2(f / 125.0);
    if (u <= 0) return b == 0;
    if (u >= ROOM_NB - 1) return b == ROOM_NB - 1;
    int k = (int)floor(u); double t = u - k, c = cos(0.5 * PI * t);
    if (b == k) return c * c;
    if (b == k + 1) return 1 - c * c;
    return 0;
}
static uint64_t rs;
static double urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return ((rs >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double nrand(void) { return sqrt(-2.0 * log(urand())) * cos(2 * PI * urand()); }

/* filter x (length N) by the band weight, zero phase */
static void band_filter(double *x, double *im, int N, int b, double fs) {
    memset(im, 0, sizeof(double) * N);
    fft(x, im, N, 0);
    for (int k = 0; k <= N / 2; k++) {
        double w = band_w(b, k * fs / N) / N;
        x[k] *= w; im[k] *= w;
        if (k > 0 && k < N / 2) { x[N - k] *= w; im[N - k] *= w; }
    }
    fft(x, im, N, 1);
}

float *room_response(const RoomSpec *R, int *len_out, int verbose) {
    const double fs = R->fs, V = R->L[0] * R->L[1] * R->L[2], S = 2 * (R->L[0] * R->L[1] + R->L[0] * R->L[2] + R->L[1] * R->L[2]);
    const int len = (int)(R->tmax * fs); int N = 1; while (N < len + 64) N <<= 1;
    double T60[ROOM_NB];
    for (int b = 0; b < ROOM_NB; b++) T60[b] = 0.161 * V / (-S * log(1 - R->alpha[b]) + 4 * MAIR[b] * V);
    if (verbose) { fprintf(stderr, "room: %.1f x %.1f x %.1f m, reverberation time (s):", R->L[0], R->L[1], R->L[2]); for (int b = 0; b < ROOM_NB; b++) fprintf(stderr, " %.0f Hz %.2f", fc_band(b), T60[b]); fprintf(stderr, "\n"); }
    float *out = calloc((size_t)2 * len, sizeof(float));
    double *x = malloc(sizeof(double) * N), *im = malloc(sizeof(double) * N), *tl = malloc(sizeof(double) * N);
    rs = R->seed * 2654435761u + 0x9E3779B97F4A7C15ull; for (int i = 0; i < 8; i++) urand();
    const double tism = R->t_ism < R->tmax ? R->t_ism : R->tmax, rmax = C * tism;
    int nmax[3]; for (int a = 0; a < 3; a++) nmax[a] = (int)ceil(rmax / (2 * R->L[a])) + 1;
    for (int c = 0; c < 2; c++) {
        const double *m = R->mic[c];
        const double rd = sqrt((R->src[0] - m[0]) * (R->src[0] - m[0]) + (R->src[1] - m[1]) * (R->src[1] - m[1]) + (R->src[2] - m[2]) * (R->src[2] - m[2]));
        for (int b = 0; b < ROOM_NB; b++) {
            const double refl = sqrt(1 - R->alpha[b]);
            memset(x, 0, sizeof(double) * N);
            for (int nx = -nmax[0]; nx <= nmax[0]; nx++) for (int px = 0; px < 2; px++)
            for (int ny = -nmax[1]; ny <= nmax[1]; ny++) for (int py = 0; py < 2; py++)
            for (int nz = -nmax[2]; nz <= nmax[2]; nz++) for (int pz = 0; pz < 2; pz++) {
                const int n[3] = {nx, ny, nz}, p[3] = {px, py, pz};
                double d2 = 0; int k = 0;
                for (int a = 0; a < 3; a++) { double xi = (1 - 2 * p[a]) * R->src[a] + 2 * n[a] * R->L[a] - m[a]; d2 += xi * xi; k += abs(n[a] - p[a]) + abs(n[a]); }
                if (k == 0) continue;                                                       /* the direct sound */
                const double r = sqrt(d2), t = r / C;
                if (t >= tism) continue;
                double g = rd / r * pow(refl, k) * exp(-0.5 * MAIR[b] * r);
                if (k == 1 && pz == 1 && nz == 0 && R->floor_fmin > 0) g *= fc_band(b) >= R->floor_fmin ? 1.0 : 0.0;   /* floor reflection (maybe modelled already) */
                const double ts = t * fs; const int i0 = (int)floor(ts);
                for (int j = -8; j <= 8; j++) {                                              /* windowed-sinc fractional delay */
                    int i = i0 + j; if (i < 0 || i >= len) continue;
                    double u = i - ts, s = fabs(u) < 1e-9 ? 1.0 : sin(PI * u) / (PI * u), w = 0.5 + 0.5 * cos(PI * u / 9.0);
                    x[i] += g * s * w;
                }
            }
            band_filter(x, im, N, b, fs);
            /* diffuse tail: band-limited noise with the band's decay, level matched to the images just before t_ism */
            const int i1 = (int)(tism * fs), i0 = (int)((tism - 0.05) * fs) > 0 ? (int)((tism - 0.05) * fs) : 0, nf = (int)(0.03 * fs);
            double e = 0; for (int i = i0; i < i1 && i < len; i++) e += x[i] * x[i];
            const double rate = 3 * log(10.0) / T60[b];                                       /* amplitude decay rate, 1/s */
            /* mean square of the decaying envelope over the window, per unit noise variance */
            double ew = 0; for (int i = i0; i < i1; i++) ew += exp(-2 * rate * (i - i1) / fs);
            for (int i = 0; i < N; i++) tl[i] = 0;
            for (int i = i1 - nf; i < len; i++) if (i >= 0) tl[i] = nrand();
            band_filter(tl, im, N, b, fs);
            double nv = 0; int cnt = 0; for (int i = i1; i < len && cnt < 20000; i++, cnt++) nv += tl[i] * tl[i];
            nv = cnt ? nv / cnt : 1;
            const double amp = (ew > 0 && nv > 0) ? sqrt(e / ew / nv) : 0;
            for (int i = 0; i < len; i++) {
                double fi = i < i1 - nf ? 1.0 : (i >= i1 ? 0.0 : 0.5 + 0.5 * cos(PI * (i - (i1 - nf)) / nf));   /* images fade out, tail fades in */
                double tail = i < i1 - nf ? 0.0 : (1 - fi) * amp * tl[i] * exp(-rate * (i - i1) / fs);
                out[(size_t)c * len + i] += (float)(fi * x[i] + tail);
            }
        }
        const int nfo = (int)(0.05 * fs); for (int i = len - nfo; i < len; i++) if (i >= 0) out[(size_t)c * len + i] *= (float)(0.5 + 0.5 * cos(PI * (i - (len - nfo)) / nfo));
    }
    free(x); free(im); free(tl);
    *len_out = len;
    return out;
}
