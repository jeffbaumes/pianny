/* conv.c - uniformly partitioned overlap-save convolution (see conv.h).
 *
 * Partition length B, transform length N = 2B.  Each input keeps a frequency-domain delay line of its last P block spectra; the
 * output spectrum of a block is  Y_c = sum_p sum_k H_{p,k,c} X_k(block - p), and the last B samples of its inverse transform are
 * the B new output samples.  Real transforms of length N are done as complex transforms of length B on (even + i odd) samples.
 */
#include "conv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846

struct Conv {
    int nin, nout, len, B, N, P, nb, pos, slot;
    float *tw_re, *tw_im;            /* complex FFT twiddles, length B/2 */
    float *rw_re, *rw_im;            /* real-split twiddles W^k = e^{-2 pi i k / N}, k = 0..B */
    int *rev;
    float *H;                        /* [P][nin][nout][2][nb] */
    float *X;                        /* [P][nin][2][nb] */
    unsigned char *xnz;              /* [P][nin]: spectrum is non-zero */
    float *in;                       /* [2][B][nin]: the previous and the current block, one row of all inputs per sample */
    unsigned char *nzr;              /* [2][nin]: input not silent in that block */
    int cur;                         /* which half of in / nzr is the current block */
    float *out;                      /* [nout][B] */
    float *frame;                    /* [nout] */
    float *zr, *zi, *yr, *yi, *tmp;  /* scratch: B complex, nout x nb complex, N real */
    float *br, *bi, *tmp2;           /* batched scratch: B x VW complex; one transform window */
};

#define VW 8                         /* inputs transformed together: the butterflies run across them (one SIMD lane per input) */

/* in-place complex FFT of length n = B (radix 2, decimation in time); sign -1 forward, +1 inverse (unnormalised) */
static void cfft(const Conv *C, float *re, float *im, int sign) {
    const int n = C->B;
    for (int i = 0; i < n; i++) { int j = C->rev[i]; if (j > i) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < half; k++) {
                const float wr = C->tw_re[k * step], wi = -sign * C->tw_im[k * step];
                const int a = i + k, b = a + half;
                const float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
            }
    }
}

/* the same transform on VW interleaved sequences: element n of sequence q at [n * VW + q] */
static void cfft_batch(const Conv *C, float *restrict re, float *restrict im) {
    const int n = C->B;
    for (int i = 0; i < n; i++) { int j = C->rev[i]; if (j > i) for (int q = 0; q < VW; q++) { float t = re[i * VW + q]; re[i * VW + q] = re[j * VW + q]; re[j * VW + q] = t; t = im[i * VW + q]; im[i * VW + q] = im[j * VW + q]; im[j * VW + q] = t; } }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < half; k++) {
                const float wr = C->tw_re[k * step], wi = C->tw_im[k * step];
                float *restrict ar = re + (i + k) * VW, *restrict ai = im + (i + k) * VW, *restrict bR = re + (i + k + half) * VW, *restrict bI = im + (i + k + half) * VW;
                for (int q = 0; q < VW; q++) {
                    const float tr = bR[q] * wr - bI[q] * wi, ti = bR[q] * wi + bI[q] * wr;
                    bR[q] = ar[q] - tr; bI[q] = ai[q] - ti; ar[q] += tr; ai[q] += ti;
                }
            }
    }
}

/* sample i (0..N-1) of the transform window of input k: the previous block, then the current one */
static inline float win_at(const Conv *C, int i, int k) {
    const int B = C->B, h = i < B ? 1 - C->cur : C->cur;
    return C->in[((size_t)h * B + (i < B ? i : i - B)) * C->nin + k];
}

/* forward real transforms of VW inputs at once: inputs ks[q] -> (Xr[q], Xi[q]) */
static void rfft_batch(Conv *C, const int *ks, float *const *Xr, float *const *Xi) {
    const int M = C->B, nin = C->nin; float *restrict zr = C->br, *restrict zi = C->bi;
    for (int n = 0; n < M; n++) {
        const int i0 = 2 * n, h = i0 < M ? 1 - C->cur : C->cur, r = i0 < M ? i0 : i0 - M;
        const float *a = C->in + ((size_t)h * M + r) * nin, *b = a + nin;            /* rows 2n and 2n+1 (same half: B is even) */
        for (int q = 0; q < VW; q++) { zr[n * VW + q] = a[ks[q]]; zi[n * VW + q] = b[ks[q]]; }
    }
    cfft_batch(C, zr, zi);
    for (int k = 0; k < C->nb; k++) {
        const int km = k == 0 ? 0 : M - k, kk = k == M ? 0 : k;
        const float wr = C->rw_re[k], wi = C->rw_im[k];
        for (int q = 0; q < VW; q++) {
            const float ar = zr[kk * VW + q], ai = zi[kk * VW + q], br = zr[km * VW + q], bi = -zi[km * VW + q];
            const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi), dr = 0.5f * (ar - br), di = 0.5f * (ai - bi);
            Xr[q][k] = er + wr * di + wi * dr; Xi[q][k] = ei - wr * dr + wi * di;
        }
    }
}

/* forward real transform of x[0..N-1] -> bins 0..nb-1 (unnormalised) */
static void rfft(Conv *C, const float *x, float *Xr, float *Xi) {
    const int M = C->B; float *zr = C->zr, *zi = C->zi;
    for (int n = 0; n < M; n++) { zr[n] = x[2 * n]; zi[n] = x[2 * n + 1]; }
    cfft(C, zr, zi, -1);
    for (int k = 0; k < C->nb; k++) {
        const int km = k == 0 ? 0 : M - k, kk = k == M ? 0 : k;
        const float ar = zr[kk], ai = zi[kk], br = zr[km], bi = -zi[km];           /* Z[k], conj(Z[M-k]) */
        const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);                    /* E = (Z + conj Z')/2 */
        const float dr = 0.5f * (ar - br), di = 0.5f * (ai - bi);                    /* O = (Z - conj Z')/(2i) = (di, -dr) */
        const float orr = di, oi = -dr, wr = C->rw_re[k], wi = C->rw_im[k];
        Xr[k] = er + wr * orr - wi * oi; Xi[k] = ei + wr * oi + wi * orr;
    }
}

/* inverse real transform of bins 0..nb-1 (the rest zero) -> x[0..N-1], times M (the 1/M is folded into H) */
static void irfft(Conv *C, const float *Xr, const float *Xi, float *x) {
    const int M = C->B; float *zr = C->zr, *zi = C->zi;
    for (int k = 0; k < M; k++) {
        const int km = M - k;
        const float ar = k < C->nb ? Xr[k] : 0.f, ai = k < C->nb ? Xi[k] : 0.f;
        const float br = km < C->nb ? Xr[km] : 0.f, bi = km < C->nb ? -Xi[km] : 0.f;   /* conj(X[M-k]) */
        const float er = 0.5f * (ar + br), ei = 0.5f * (ai + bi);
        const float tr = 0.5f * (ar - br), ti = 0.5f * (ai - bi);                     /* W^k O = (X - conj X')/2 */
        const float wr = C->rw_re[k], wi = -C->rw_im[k];                             /* W^-k */
        const float orr = tr * wr - ti * wi, oi = tr * wi + ti * wr;
        zr[k] = er - oi; zi[k] = ei + orr;                                           /* Z = E + i O */
    }
    cfft(C, zr, zi, +1);
    for (int n = 0; n < M; n++) { x[2 * n] = zr[n]; x[2 * n + 1] = zi[n]; }
}

Conv *conv_create(int nin, int nout, int len, int block, int nbins, const float *h) {
    if (nin < 1 || nout < 1 || len < 1 || block < 2 || (block & (block - 1))) return NULL;
    Conv *C = calloc(1, sizeof(Conv));
    C->nin = nin; C->nout = nout; C->len = len; C->B = block; C->N = 2 * block; C->P = (len + block - 1) / block;
    C->nb = nbins > 0 && nbins <= block + 1 ? nbins : block + 1;
    const int B = block, N = 2 * block, nb = C->nb, P = C->P;
    C->tw_re = malloc(sizeof(float) * B); C->tw_im = malloc(sizeof(float) * B);
    for (int i = 0; i < B / 2; i++) { C->tw_re[i] = (float)cos(2 * PI * i / B); C->tw_im[i] = (float)-sin(2 * PI * i / B); }
    C->rw_re = malloc(sizeof(float) * (B + 1)); C->rw_im = malloc(sizeof(float) * (B + 1));
    for (int k = 0; k <= B; k++) { C->rw_re[k] = (float)cos(2 * PI * k / N); C->rw_im[k] = (float)-sin(2 * PI * k / N); }
    int lg = 0; while ((1 << lg) < B) lg++;
    C->rev = malloc(sizeof(int) * B);
    for (int i = 0; i < B; i++) { int r = 0; for (int b = 0; b < lg; b++) if (i & (1 << b)) r |= 1 << (lg - 1 - b); C->rev[i] = r; }
    C->zr = malloc(sizeof(float) * B); C->zi = malloc(sizeof(float) * B); C->tmp = malloc(sizeof(float) * (N + 4));
    C->br = malloc(sizeof(float) * B * VW); C->bi = malloc(sizeof(float) * B * VW); C->tmp2 = malloc(sizeof(float) * N);
    C->yr = malloc(sizeof(float) * nout * nb); C->yi = malloc(sizeof(float) * nout * nb);
    C->H = calloc((size_t)P * nin * nout * 2 * nb, sizeof(float));
    C->X = calloc((size_t)P * nin * 2 * nb, sizeof(float));
    C->xnz = calloc((size_t)P * nin, 1);
    C->in = calloc((size_t)2 * B * nin, sizeof(float)); C->nzr = calloc((size_t)2 * nin, 1);
    C->out = calloc((size_t)nout * B, sizeof(float));
    C->frame = calloc(nout, sizeof(float));
    float *tmp = malloc(sizeof(float) * N);
    const float sc = 1.0f / B;
    for (int p = 0; p < P; p++) for (int k = 0; k < nin; k++) for (int c = 0; c < nout; c++) {
        const float *hk = h + ((size_t)k * nout + c) * len;
        memset(tmp, 0, sizeof(float) * N);
        for (int m = 0; m < B && p * B + m < len; m++) tmp[m] = hk[p * B + m] * sc;
        float *Hr = C->H + ((((size_t)p * nin + k) * nout + c) * 2) * nb, *Hi = Hr + nb;
        rfft(C, tmp, Hr, Hi);
    }
    free(tmp);
    return C;
}

void conv_destroy(Conv *C) {
    if (!C) return;
    free(C->tw_re); free(C->tw_im); free(C->rw_re); free(C->rw_im); free(C->rev); free(C->zr); free(C->zi); free(C->yr); free(C->yi); free(C->tmp); free(C->br); free(C->bi); free(C->tmp2);
    free(C->H); free(C->X); free(C->xnz); free(C->in); free(C->nzr); free(C->out); free(C->frame); free(C);
}

int conv_latency(const Conv *C) { return C->B; }

static void process(Conv *C) {
    const int B = C->B, N = C->N, nb = C->nb, P = C->P, nin = C->nin, nout = C->nout, s = C->slot;
    {   /* transform the inputs that are not silent, VW at a time */
        int list[VW], nl = 0; const unsigned char *nzc = C->nzr + (size_t)C->cur * nin, *nzp = C->nzr + (size_t)(1 - C->cur) * nin;
        for (int k = 0; k <= nin; k++) {
            if (k < nin) {
                const int nz = nzc[k] | nzp[k];
                C->xnz[(size_t)s * nin + k] = (unsigned char)nz;
                if (nz) list[nl++] = k;
            }
            if (nl == VW || (k == nin && nl > 0)) {
                int ks[VW]; float *xr[VW], *xi[VW];
                for (int q = 0; q < VW; q++) {
                    ks[q] = list[q < nl ? q : 0];
                    xr[q] = q < nl ? C->X + (((size_t)s * nin + ks[q]) * 2) * nb : C->tmp; xi[q] = q < nl ? xr[q] + nb : C->tmp + nb;
                }
                if (nl > 2) rfft_batch(C, ks, xr, xi);
                else for (int q = 0; q < nl; q++) { float *x = C->tmp2; for (int i = 0; i < N; i++) x[i] = win_at(C, i, ks[q]); rfft(C, x, xr[q], xi[q]); }
                nl = 0;
            }
        }
        C->cur = 1 - C->cur; memset(C->nzr + (size_t)C->cur * nin, 0, nin);        /* the current block becomes the previous one */
    }
    float *yr = C->yr, *yi = C->yi;
    memset(yr, 0, sizeof(float) * nout * nb); memset(yi, 0, sizeof(float) * nout * nb);
    for (int p = 0; p < P; p++) {
        const int sl = (s - p + P) % P;
        for (int k = 0; k < nin; k++) {
            if (!C->xnz[(size_t)sl * nin + k]) continue;
            const float *restrict Xr = C->X + (((size_t)sl * nin + k) * 2) * nb, *restrict Xi = Xr + nb;
            for (int c = 0; c < nout; c++) {
                const float *restrict Hr = C->H + ((((size_t)p * nin + k) * nout + c) * 2) * nb, *restrict Hi = Hr + nb;
                float *restrict ar = yr + (size_t)c * nb, *restrict ai = yi + (size_t)c * nb;
                for (int b = 0; b < nb; b++) { ar[b] += Hr[b] * Xr[b] - Hi[b] * Xi[b]; ai[b] += Hr[b] * Xi[b] + Hi[b] * Xr[b]; }
            }
        }
    }
    for (int c = 0; c < nout; c++) {
        irfft(C, yr + (size_t)c * nb, yi + (size_t)c * nb, C->tmp);
        memcpy(C->out + (size_t)c * B, C->tmp + B, sizeof(float) * B);
    }
    C->slot = (s + 1) % P;
}

const float *conv_step(Conv *C, const float *x) {
    const int B = C->B, pos = C->pos, nin = C->nin;
    for (int c = 0; c < C->nout; c++) C->frame[c] = C->out[(size_t)c * B + pos];
    float *restrict row = C->in + ((size_t)C->cur * B + pos) * nin; unsigned char *restrict nz = C->nzr + (size_t)C->cur * nin;
    for (int k = 0; k < nin; k++) { row[k] = x[k]; nz[k] |= x[k] != 0.f; }
    if (++C->pos == B) { process(C); C->pos = 0; }
    return C->frame;
}
