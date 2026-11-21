#include "analysis.h"
#include "fft.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846

double midi_to_hz(double m) { return 440.0 * pow(2.0, (m - 69.0) / 12.0); }

static int next_pow2(double v) { int n = 1; while (n < v) n <<= 1; return n; }

double rms_db(const float *x, size_t n, int sr, double t0, double t1) {
    size_t a = (size_t)(t0 * sr), b = (size_t)(t1 * sr);
    if (b > n) b = n;
    if (a >= b) return -200;
    double s = 0; for (size_t i = a; i < b; i++) s += (double)x[i] * x[i];
    return 10 * log10(s / (b - a) + 1e-30);
}

double find_onset(const float *x, size_t n, int sr) {
    /* The strike is the steepest rise of the short-time level before the global peak. This ignores key-press noise
       and room noise that precede soft notes. */
    int hop = sr / 400, win = sr / 200;   /* 2.5 ms hop, 5 ms window */
    size_t nf = n > (size_t)win ? (n - win) / hop : 0;
    if (nf < 8) return 0;
    double *L = malloc(sizeof(double) * nf); size_t kp = 0; double mx = -1e9;
    for (size_t f = 0; f < nf; f++) {
        double s = 0; for (int i = 0; i < win; i++) { double v = x[f * hop + i]; s += v * v; }
        L[f] = 10 * log10(s / win + 1e-14);
        if (L[f] > mx) { mx = L[f]; kp = f; }
    }
    size_t best = 0; double bs = -1e9;
    for (size_t k = 0; k + 3 <= kp; k++) {
        if ((double)k * hop / sr < 0.02) continue;                      /* ignore start-of-file glitches */
        double a = L[k] < -62 ? -62 : L[k], b = L[k + 3] < -62 ? -62 : L[k + 3];   /* clamp at the recording noise floor */
        if (b - a > bs) { bs = b - a; best = k; }
    }
    free(L);
    double t = (double)best * hop / sr - 0.002;
    return t < 0 ? 0 : t;
}

/* magnitude spectrum (amplitude-calibrated) of segment [start, start+N) with window w */
static void seg_spectrum(const float *x, size_t n, size_t start, int N, const double *w, double wsum, double *re, double *im, double *mag) {
    for (int i = 0; i < N; i++) { size_t j = start + i; re[i] = j < n ? x[j] * w[i] : 0; im[i] = 0; }
    fft(re, im, N, 0);
    for (int k = 0; k <= N / 2; k++) mag[k] = 2.0 * sqrt(re[k] * re[k] + im[k] * im[k]) / wsum;
}

/* find spectral peak of 'mag' (bins) within [flo, fhi] Hz; parabolic interpolation on dB */
static int find_peak(const double *mag, int nbin, double binhz, double flo, double fhi, double *fpk, double *apk) {
    int a = (int)ceil(flo / binhz), b = (int)floor(fhi / binhz);
    if (a < 2) a = 2;
    if (b > nbin - 3) b = nbin - 3;
    int best = -1; double bv = 0;
    for (int k = a; k <= b; k++) if (mag[k] > bv && mag[k] >= mag[k - 1] && mag[k] >= mag[k + 1]) { bv = mag[k]; best = k; }
    if (best < 0) return 0;
    double l = log(mag[best - 1] + 1e-30), c = log(mag[best] + 1e-30), r = log(mag[best + 1] + 1e-30);
    double d = (l - r) / (2 * (l - 2 * c + r) + 1e-30);
    if (d > 0.5) d = 0.5; if (d < -0.5) d = -0.5;
    *fpk = (best + d) * binhz;
    *apk = exp(c - 0.25 * (l - r) * d);
    return 1;
}

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static double median_range(const double *m, int a, int b) {
    if (a < 0) a = 0; if (b <= a) return 1e-12;
    int n = b - a; double *t = malloc(sizeof(double) * n); memcpy(t, m + a, sizeof(double) * n);
    qsort(t, n, sizeof(double), cmpd); double r = t[n / 2]; free(t); return r;
}

static void linfit(const double *t, const double *y, int n, double *slope, double *rms) {
    double st = 0, sy = 0, stt = 0, sty = 0;
    for (int i = 0; i < n; i++) { st += t[i]; sy += y[i]; stt += t[i] * t[i]; sty += t[i] * y[i]; }
    double den = n * stt - st * st;
    double m = fabs(den) < 1e-12 ? 0 : (n * sty - st * sy) / den, c = (sy - m * st) / n, e = 0;
    for (int i = 0; i < n; i++) { double r = y[i] - (m * t[i] + c); e += r * r; }
    *slope = m; *rms = sqrt(e / n);
}

int analyze_note(const float *x, size_t n, int sr, double midi, NoteAnalysis *out) {
    memset(out, 0, sizeof *out);
    out->sr = sr;
    double f0g = midi_to_hz(midi);
    double t_on = find_onset(x, n, sr);
    out->t_on = t_on;
    out->rms_db_1s = rms_db(x, n, sr, t_on, t_on + 1.0);

    /* ---- pass 1: long-window spectrum, sequential partial search with running (f0,B) fit ---- */
    int N = next_pow2(sr * (f0g < 80 ? 1.5 : 1.0)); if (N < 16384) N = 16384;
    double *w = malloc(sizeof(double) * N), *re = malloc(sizeof(double) * N), *im = malloc(sizeof(double) * N), *mag = malloc(sizeof(double) * (N / 2 + 1));
    window_blackman_harris(w, N);
    double wsum = 0; for (int i = 0; i < N; i++) wsum += w[i];
    size_t s0 = (size_t)((t_on + 0.04) * sr);
    seg_spectrum(x, n, s0, N, w, wsum, re, im, mag);
    double binhz = (double)sr / N;

    double f0 = f0g, B = 3e-4;
    double sx = 0, sy = 0, sxx = 0, sxy = 0, sw = 0; int nfit = 0;
    int miss = 0, nmax = 0;
    for (int k = 1; k < MAXPART; k++) {
        double fc = k * f0 * sqrt(1 + B * k * k);
        if (fc > 0.45 * sr || fc > 16000) break;
        double hw = fmin(0.45 * f0, fmax(4.0, 0.012 * fc));
        double fp, ap;
        Partial *p = &out->p[k - 1]; p->n = k;
        int ok = find_peak(mag, N / 2 + 1, binhz, fc - hw, fc + hw, &fp, &ap);
        if (ok) {   /* require prominence over local median */
            int c = (int)(fc / binhz);
            double med = median_range(mag, c - (int)(0.4 * f0 / binhz), c + (int)(0.4 * f0 / binhz));
            if (ap < 6.0 * med) ok = 0;
        }
        if (ok) {
            p->found = 1; p->f = fp; miss = 0; nmax = k;
            double y = (fp / k) * (fp / k), xx = (double)k * k, wt = ap > 1e-9 ? 1.0 : 1.0;
            sx += wt * xx; sy += wt * y; sxx += wt * xx * xx; sxy += wt * xx * y; sw += wt; nfit++;
            if (nfit >= (f0g < 500 ? 3 : 2)) {   /* (below the treble two partials are not enough: a fundamental pulled a few cents by the bridge or a pitch glide gave B ~1e-2 on a bass note; the top notes often show only two) */
                double den = sw * sxx - sx * sx;
                if (fabs(den) > 1e-9) {
                    double m = (sw * sxy - sx * sy) / den, c = (sy - m * sx) / sw;   /* y = c + m x ; c=f0^2, m=f0^2 B */
                    if (c > 0 && m / c > 0 && m / c < 0.05) { f0 = sqrt(c); B = m / c; }
                }
            } else {
                f0 = sqrt(sy / sw); /* crude (B as guessed) until the fit has enough points */
            }
        } else if (++miss >= 4 && nfit >= 3) break;
        else if (miss >= 8) break;
    }
    out->f0 = f0; out->B = B; out->np = nmax;
    out->cents_dev = 1200 * log2(f0 / f0g);

    /* ---- pass 2: STFT tracks for level / decay / beating ---- */
    int Nf = next_pow2(sr * fmax(0.10, 6.0 / f0g)); if (Nf < 4096) Nf = 4096;
    int hop = Nf / 8;
    double *w2 = malloc(sizeof(double) * Nf), *re2 = malloc(sizeof(double) * Nf), *im2 = malloc(sizeof(double) * Nf), *mag2 = malloc(sizeof(double) * (Nf / 2 + 1));
    window_blackman_harris(w2, Nf);
    double ws2 = 0; for (int i = 0; i < Nf; i++) ws2 += w2[i];
    double bh2 = (double)sr / Nf;
    int nfr = (int)((n > s0 ? n - s0 : 0) / hop);
    if (nfr > 0 && nfr < 4) nfr = 0;
    double *trk = malloc(sizeof(double) * (nmax + 1) * (nfr + 1));   /* dB */
    double *nzf = malloc(sizeof(double) * (nmax + 1) * (nfr + 1));
    for (int f = 0; f < nfr; f++) {
        seg_spectrum(x, n, s0 + (size_t)f * hop + 0, Nf, w2, ws2, re2, im2, mag2);
        for (int k = 1; k <= nmax; k++) {
            double fc = out->p[k - 1].found ? out->p[k - 1].f : k * f0 * sqrt(1 + B * k * k);
            int c = (int)(fc / bh2 + 0.5), r = (int)(2.0 + 0.003 * fc / bh2);
            double m = 0; for (int b = c - r; b <= c + r; b++) if (b > 0 && b < Nf / 2 && mag2[b] > m) m = mag2[b];
            int nr = (int)(0.4 * f0 / bh2); if (nr < 6) nr = 6;
            double nz = median_range(mag2, c - nr, c + nr);
            trk[(k - 1) * nfr + f] = 20 * log10(m + 1e-12);
            nzf[(k - 1) * nfr + f] = 20 * log10(nz + 1e-12);
        }
    }
    double dt = (double)hop / sr;
    /* The tracking window length also sets the earliest time we trust: offset by half window. */
    double toff = 0.5 * Nf / sr;
    for (int k = 1; k <= nmax; k++) {
        Partial *p = &out->p[k - 1];
        if (!p->found || nfr < 4) continue;
        double *T = &trk[(k - 1) * nfr], *Z = &nzf[(k - 1) * nfr];
        double pk = -300; for (int f = 0; f < nfr && f * dt < 0.25; f++) if (T[f] > pk) pk = T[f];
        p->amp_db = pk;
        int last = -1; for (int f = 0; f < nfr; f++) if (T[f] > Z[f] + 12) last = f; else if (last >= 0 && f > last + 6) break;
        p->valid_s = last < 0 ? 0 : (last + 1) * dt;
        /* early fit: from the peak frame onwards up to 1.5 s */
        int f0i = 0; { double mv = -300; for (int f = 0; f < nfr && f * dt < 0.3; f++) if (T[f] > mv) { mv = T[f]; f0i = f; } }
        double tt[2048], yy[2048]; int cnt = 0;
        for (int f = f0i; f <= last && f * dt < 1.5 + 0.3 && cnt < 2048; f++) { tt[cnt] = f * dt + toff; yy[cnt] = T[f]; cnt++; }
        double sl = 0, rm = 0;
        if (cnt >= 4) { linfit(tt, yy, cnt, &sl, &rm); p->early_db_s = sl; p->beat_db = rm; } else p->early_db_s = NAN;
        cnt = 0;
        for (int f = 0; f <= last && cnt < 2048; f++) if (f * dt + toff >= 2.0) { tt[cnt] = f * dt + toff; yy[cnt] = T[f]; cnt++; }
        if (cnt >= 8) { linfit(tt, yy, cnt, &sl, &rm); p->late_db_s = sl; } else p->late_db_s = NAN;
    }
    free(w); free(re); free(im); free(mag); free(w2); free(re2); free(im2); free(mag2); free(trk); free(nzf);
    return nmax;
}

void print_note_analysis(const NoteAnalysis *a, int maxp) {
    printf("onset %.3fs  f0 %.3f Hz (%.1f cents vs 12TET)  B %.3e  rms1s %.1f dB  partials found up to n=%d\n", a->t_on, a->f0, a->cents_dev, a->B, a->rms_db_1s, a->np);
    printf("  n   freq(Hz)  stretch(c)  amp(dB)  early(dB/s)  late(dB/s)  beat(dB)  valid(s)\n");
    for (int k = 1; k <= a->np && k <= maxp; k++) {
        const Partial *p = &a->p[k - 1];
        if (!p->found) { printf("%3d    ---\n", k); continue; }
        double harm = k * a->f0;
        printf("%3d %10.2f %9.1f %9.1f %10.2f %11.2f %9.2f %8.2f\n", k, p->f, 1200 * log2(p->f / harm), p->amp_db, p->early_db_s, p->late_db_s, p->beat_db, p->valid_s);
    }
}

double band_center(int k) { return 50.0 * pow(2.0, k / 3.0); }

void band_levels(const float *x, size_t n, int sr, double t0, double t1, double *db) {
    const int N = 4096; double w[4096], re[4096], im[4096], acc[2049] = {0};
    window_hann(w, N);
    double wp = 0; for (int i = 0; i < N; i++) wp += w[i] * w[i];
    size_t a = (size_t)(t0 * sr), b = (size_t)(t1 * sr); if (b > n) b = n;
    int cnt = 0;
    for (size_t s = a; s + N <= b; s += N / 2) {
        for (int i = 0; i < N; i++) { re[i] = x[s + i] * w[i]; im[i] = 0; }
        fft(re, im, N, 0);
        for (int k = 0; k <= N / 2; k++) acc[k] += (re[k] * re[k] + im[k] * im[k]) / wp;
        cnt++;
    }
    for (int k = 0; k < NBANDS; k++) {
        double lo = band_center(k) / pow(2, 1.0 / 6), hi = band_center(k) * pow(2, 1.0 / 6), p = 0;
        for (int j = 1; j <= N / 2; j++) { double f = (double)j * sr / N; if (f >= lo && f < hi) p += acc[j]; }
        db[k] = cnt ? 10 * log10(p / cnt + 1e-20) : -200;
    }
}

/* ---------- spectrogram ---------- */
static void colormap(double v, uint8_t *r, uint8_t *g, uint8_t *b) {   /* v in [0,1], black-purple-orange-yellow-white */
    static const double st[6][4] = { {0, 0, 0, 4}, {0.2, 40, 11, 84}, {0.4, 120, 28, 109}, {0.6, 207, 68, 70}, {0.8, 252, 165, 10}, {1.0, 252, 255, 164} };
    if (v < 0) v = 0; if (v > 1) v = 1;
    for (int i = 0; i < 5; i++) if (v <= st[i + 1][0]) {
        double u = (v - st[i][0]) / (st[i + 1][0] - st[i][0]);
        *r = (uint8_t)(st[i][1] + u * (st[i + 1][1] - st[i][1])); *g = (uint8_t)(st[i][2] + u * (st[i + 1][2] - st[i][2])); *b = (uint8_t)(st[i][3] + u * (st[i + 1][3] - st[i][3]));
        return;
    }
    *r = 252; *g = 255; *b = 164;
}

double peak_spec_db(const float *x, size_t n, int sr, double tmax) {
    const int N = 8192; static double w[8192], re[8192], im[8192]; window_hann(w, N);
    double ws = 0; for (int i = 0; i < N; i++) ws += w[i];
    size_t end = (size_t)(tmax * sr); if (end > n) end = n; double mx = 1e-12;
    for (size_t s = 0; s + N <= end; s += N / 4) {
        for (int i = 0; i < N; i++) { re[i] = x[s + i] * w[i]; im[i] = 0; }
        fft(re, im, N, 0);
        for (int k = 1; k < N / 2; k++) { double m = 2 * sqrt(re[k] * re[k] + im[k] * im[k]) / ws; if (m > mx) mx = m; }
    }
    return 20 * log10(mx);
}

void draw_spectrogram(Image *im, int x0, int y0, int w, int h, const float *x, size_t n, int sr,
                      double tmax, double fmin, double fmax, double ref_db, double range_db, int axes, const char *label) {
    const int N = 8192; double *win = malloc(sizeof(double) * N), *re = malloc(sizeof(double) * N), *imm = malloc(sizeof(double) * N);
    window_hann(win, N);
    double ws = 0; for (int i = 0; i < N; i++) ws += win[i];
    for (int px = 0; px < w; px++) {
        double t = tmax * (px + 0.5) / w;
        long c = (long)(t * sr) - N / 2;
        for (int i = 0; i < N; i++) { long j = c + i; re[i] = (j >= 0 && (size_t)j < n) ? x[j] * win[i] : 0; imm[i] = 0; }
        fft(re, imm, N, 0);
        for (int py = 0; py < h; py++) {
            double fa = fmin * pow(fmax / fmin, (double)(h - py - 1) / h), fb = fmin * pow(fmax / fmin, (double)(h - py) / h);
            int ka = (int)floor(fa * N / sr), kb = (int)ceil(fb * N / sr);
            if (kb <= ka) kb = ka + 1; if (ka < 1) ka = 1; if (kb > N / 2) kb = N / 2;
            double m = 0; for (int k = ka; k <= kb; k++) { double v = 2 * sqrt(re[k] * re[k] + imm[k] * imm[k]) / ws; if (v > m) m = v; }
            double db = 20 * log10(m + 1e-12);
            uint8_t r, g, b; colormap((db - (ref_db - range_db)) / range_db, &r, &g, &b);
            img_set(im, x0 + px, y0 + py, r, g, b);
        }
    }
    free(win); free(re); free(imm);
    if (axes) {
        static const double ft[] = {50, 100, 200, 500, 1000, 2000, 5000, 10000};
        for (size_t i = 0; i < sizeof ft / sizeof *ft; i++) {
            if (ft[i] < fmin || ft[i] > fmax) continue;
            int py = y0 + h - 1 - (int)(h * log(ft[i] / fmin) / log(fmax / fmin));
            img_line(im, x0 - 4, py, x0, py, 220, 220, 220);
            char s[16]; if (ft[i] >= 1000) snprintf(s, sizeof s, "%gk", ft[i] / 1000); else snprintf(s, sizeof s, "%g", ft[i]);
            img_text(im, x0 - 6 - 8 * (int)strlen(s), py - 5, s, 220, 220, 220);
        }
        double step = tmax > 12 ? 2 : tmax > 5 ? 1 : 0.5;
        for (double t = 0; t <= tmax + 1e-9; t += step) {
            int px = x0 + (int)(w * t / tmax); img_line(im, px, y0 + h, px, y0 + h + 4, 220, 220, 220);
            char s[16]; snprintf(s, sizeof s, "%gs", t); img_text(im, px - 4, y0 + h + 6, s, 220, 220, 220);
        }
        if (label) img_text(im, x0 + 6, y0 + 4, label, 255, 255, 255);
    }
}

/* ---------- comparison ---------- */
static double nanzero(double v) { return isnan(v) ? 0 : v; }

double compare_notes(const float *ref, size_t nref, const float *tst, size_t ntst, int sr, double midi, int verbose) {
    NoteAnalysis A, T;
    analyze_note(ref, nref, sr, midi, &A);
    analyze_note(tst, ntst, sr, midi, &T);
    double score = 0;
    if (verbose) {
        printf("              %12s %12s\n", "reference", "synth");
        printf("f0 (Hz)       %12.3f %12.3f   (%+.1f cents)\n", A.f0, T.f0, 1200 * log2(T.f0 / A.f0));
        printf("B             %12.3e %12.3e   (ratio %.2f)\n", A.B, T.B, T.B / A.B);
        printf("partials      %12d %12d\n", A.np, T.np);
        printf("rms 1s (dB)   %12.1f %12.1f\n", A.rms_db_1s, T.rms_db_1s);
        printf("\n  n | ref amp  syn amp  d(dB) | ref early syn early | ref late  syn late | ref beat syn beat\n");
    }
    int nc = A.np < T.np ? A.np : T.np; if (nc > 40) nc = 40;
    double a_ref0 = A.p[0].found ? A.p[0].amp_db : 0, a_t0 = T.p[0].found ? T.p[0].amp_db : 0; (void)a_ref0; (void)a_t0;
    /* level-normalise partial spectra by total partial energy in the first 40 partials */
    double ea = 0, et = 0;
    for (int k = 1; k <= nc; k++) { if (A.p[k - 1].found) ea += pow(10, A.p[k - 1].amp_db / 10); if (T.p[k - 1].found) et += pow(10, T.p[k - 1].amp_db / 10); }
    double norm = 10 * log10((ea + 1e-30) / (et + 1e-30));
    double sa = 0, sd = 0, sl = 0, sb = 0; int ca = 0, cd = 0, cl = 0;
    for (int k = 1; k <= nc; k++) {
        const Partial *a = &A.p[k - 1], *t = &T.p[k - 1];
        if (a->found && t->found) {
            double d = (t->amp_db + norm) - a->amp_db; sa += d * d; ca++;
            double de = nanzero(t->early_db_s) - nanzero(a->early_db_s); if (!isnan(a->early_db_s) && !isnan(t->early_db_s)) { sd += de * de; cd++; }
            if (!isnan(a->late_db_s) && !isnan(t->late_db_s)) { double dl = t->late_db_s - a->late_db_s; sl += dl * dl; cl++; }
            sb += (t->beat_db - a->beat_db) * (t->beat_db - a->beat_db);
            if (verbose && k <= 32) printf("%3d | %7.1f %8.1f %6.1f | %8.2f %9.2f | %8.2f %9.2f | %7.2f %8.2f\n", k, a->amp_db, t->amp_db + norm, d, a->early_db_s, t->early_db_s, a->late_db_s, t->late_db_s, a->beat_db, t->beat_db);
        } else if (verbose && k <= 32) printf("%3d | %s\n", k, a->found ? "missing in synth" : t->found ? "extra in synth" : "both absent");
    }
    double lvl_rms = ca ? sqrt(sa / ca) : 99, early_rms = cd ? sqrt(sd / cd) : 99, late_rms = cl ? sqrt(sl / cl) : 0;
    double Bdb = 20 * fabs(log10((T.B + 1e-9) / (A.B + 1e-9)));
    double f0c = fabs(1200 * log2(T.f0 / A.f0));
    /* band-level comparison in 3 time slices */
    double ba[NBANDS], bt[NBANDS], bandrms[3] = {0, 0, 0}, floor_db[NBANDS];
    band_levels(ref, nref, sr, 0.02, A.t_on > 0.15 ? A.t_on - 0.08 : 0.07, floor_db);   /* recording noise floor (pre-onset) */
    double sl_t0[3] = {0.05, 0.5, 2.0}, sl_t1[3] = {0.35, 1.5, 4.0};
    if (verbose) printf("\n band(Hz) |  ref-vs-synth level difference (dB, synth - ref), after loudness normalisation\n          |   0.05-0.35s   0.5-1.5s    2-4s\n");
    double dbands[NBANDS][3];
    for (int s = 0; s < 3; s++) {
        band_levels(ref, nref, sr, A.t_on + sl_t0[s], A.t_on + sl_t1[s], ba);
        band_levels(tst, ntst, sr, T.t_on + sl_t0[s], T.t_on + sl_t1[s], bt);
        for (int k = 0; k < NBANDS; k++) bt[k] = 10 * log10(pow(10, bt[k] / 10) + pow(10, floor_db[k] / 10));   /* give the synth the same noise */
        double tot_a = 0, tot_t = 0;
        for (int k = 0; k < NBANDS; k++) { tot_a += pow(10, ba[k] / 10); tot_t += pow(10, bt[k] / 10); }
        double off = (s == 0 ? 0 : 0); (void)off;
        static double offs = 0; if (s == 0) offs = 10 * log10(tot_a / tot_t);
        int cnt = 0;
        for (int k = 0; k < NBANDS; k++) {
            dbands[k][s] = bt[k] + offs - ba[k];
            if (ba[k] > -100 && band_center(k) > midi_to_hz(midi) * 0.8 && band_center(k) < 12000) { bandrms[s] += dbands[k][s] * dbands[k][s]; cnt++; }
        }
        bandrms[s] = cnt ? sqrt(bandrms[s] / cnt) : 0;
    }
    if (verbose) for (int k = 0; k < NBANDS; k++) printf(" %7.0f  | %9.1f %11.1f %9.1f\n", band_center(k), dbands[k][0], dbands[k][1], dbands[k][2]);
    double rmsdiff = T.rms_db_1s - A.rms_db_1s;
    score = lvl_rms + 0.5 * early_rms + 0.3 * late_rms + 0.5 * sqrt(sb / (ca ? ca : 1)) + 2.0 * Bdb + 0.2 * f0c + bandrms[0] + bandrms[1] + 0.5 * bandrms[2];
    if (verbose) {
        printf("\nsummary: partial-level rms %.2f dB | early-decay rms %.2f dB/s | late-decay rms %.2f dB/s | beat rms %.2f dB\n", lvl_rms, early_rms, late_rms, sqrt(sb / (ca ? ca : 1)));
        printf("         B mismatch %.2f dB | f0 off %.1f cents | band rms (3 slices) %.2f %.2f %.2f dB\n", Bdb, f0c, bandrms[0], bandrms[1], bandrms[2]);
        printf("         TOTAL MISMATCH SCORE %.2f\n", score);
    }
    printf("RESULT score=%.3f lvl=%.3f early=%.3f late=%.3f beat=%.3f Bdb=%.3f f0c=%.2f b0=%.3f b1=%.3f b2=%.3f rmsdiff=%.2f np_ref=%d np_syn=%d Bref=%.4e Bsyn=%.4e\n",
           score, lvl_rms, early_rms, late_rms, sqrt(sb / (ca ? ca : 1)), Bdb, 1200 * log2(T.f0 / A.f0), bandrms[0], bandrms[1], bandrms[2], rmsdiff, A.np, T.np, A.B, T.B);
    return score;
}

/* Absolute band levels (reference, synth, noise floor) in four time slices, one line per band, for voicing fits. */
void band_report(const float *ref, size_t nref, const float *tst, size_t ntst, int sr, double midi, int dyn_id) {
    NoteAnalysis A, T;
    analyze_note(ref, nref, sr, midi, &A); analyze_note(tst, ntst, sr, midi, &T);
    double fl[NBANDS], ba[NBANDS], bt[NBANDS];
    band_levels(ref, nref, sr, 0.02, A.t_on > 0.15 ? A.t_on - 0.08 : 0.07, fl);
    static const double t0[4] = {0.05, 0.5, 2.0, 5.0}, t1[4] = {0.35, 1.5, 4.0, 9.0};
    for (int s = 0; s < 4; s++) {
        if (A.t_on + t1[s] > (double)nref / sr || T.t_on + t1[s] > (double)ntst / sr) continue;
        band_levels(ref, nref, sr, A.t_on + t0[s], A.t_on + t1[s], ba);
        band_levels(tst, ntst, sr, T.t_on + t0[s], T.t_on + t1[s], bt);
        for (int k = 0; k < NBANDS; k++)
            printf("BAND %d %d %d %.1f %.2f %.2f %.2f\n", (int)midi, dyn_id, s, band_center(k), ba[k], bt[k], fl[k]);
    }
    printf("LEVEL %d %d %.2f %.2f\n", (int)midi, dyn_id, A.rms_db_1s, T.rms_db_1s);
    printf("TUNE %d %d %.3f %.3e %.3f %.3e\n", (int)midi, dyn_id, A.cents_dev, A.B, T.cents_dev, T.B);
    for (int k = 1; k <= A.np && k <= T.np; k++) {
        const Partial *p = &A.p[k - 1], *q = &T.p[k - 1];
        if (!p->found || !q->found) continue;
        printf("PART %d %d %d %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n", (int)midi, dyn_id, k, p->f, p->amp_db, q->amp_db,
               p->early_db_s, q->early_db_s, p->late_db_s, q->late_db_s, p->valid_s, q->valid_s);
    }
}

/* Spectral peaks that do NOT belong to the (inharmonic) partial series: phantom partials / longitudinal modes.
 * Peaks are taken in [t_on+0.05, t_on+0.05+N) with a Blackman-Harris window; "on grid" means within tol*f0 of n f0 sqrt(1+B n^2). */
int offgrid_peaks(const float *x, size_t n, int sr, double midi, double tol, double fmax, double *fpk, double *dbrel, int maxout, double *refdb) {
    NoteAnalysis A; analyze_note(x, n, sr, midi, &A);
    int N = 1 << 17; if ((size_t)N > n) N = 1 << 16;
    double *w = malloc(sizeof(double) * N), *re = malloc(sizeof(double) * N), *im = malloc(sizeof(double) * N), *mag = malloc(sizeof(double) * (N / 2 + 1));
    window_blackman_harris(w, N);
    double wsum = 0; for (int i = 0; i < N; i++) wsum += w[i];
    size_t s0 = (size_t)((A.t_on + 0.05) * sr);
    seg_spectrum(x, n, s0, N, w, wsum, re, im, mag);
    double binhz = (double)sr / N, top = -1e9;
    for (int k = 1; k <= A.np; k++) if (A.p[k - 1].found && A.p[k - 1].amp_db > top) top = A.p[k - 1].amp_db;
    *refdb = top;
    int cnt = 0;
    for (int k = 3; k < N / 2 - 3 && cnt < maxout; k++) {
        double f = k * binhz; if (f < 60 || f > fmax) continue;
        if (!(mag[k] > mag[k - 1] && mag[k] >= mag[k + 1])) continue;
        double db = 20 * log10(mag[k] + 1e-12);
        if (db < top - 80) continue;
        /* nearest grid partial */
        int nn = (int)(f / A.f0 + 0.5); if (nn < 1) nn = 1;
        double best = 1e9;
        for (int m = nn - 2; m <= nn + 2; m++) { if (m < 1) continue; double g = m * A.f0 * sqrt(1 + A.B * m * m); double d = fabs(f - g); if (d < best) best = d; }
        if (best < tol * A.f0) continue;
        /* prominence over local median */
        double med = median_range(mag, k - 40, k + 40);
        if (mag[k] < 8.0 * med) continue;
        fpk[cnt] = f; dbrel[cnt] = db - top; cnt++;
    }
    free(w); free(re); free(im); free(mag);
    return cnt;
}

/* Level (dB, sine of amplitude 1 = 0 dB) of the strongest spectral line within +-halfw Hz of f in [t0,t1] seconds. */
double tone_level(const float *x, size_t n, int sr, double f, double t0, double t1, double halfw) {
    int N = next_pow2((t1 - t0) * sr); if (N < 4096) N = 4096; if (N > (1 << 20)) N = 1 << 20;
    double *w = malloc(sizeof(double) * N), *re = malloc(sizeof(double) * N), *im = malloc(sizeof(double) * N), *mag = malloc(sizeof(double) * (N / 2 + 1));
    window_blackman_harris(w, N);
    double ws = 0; for (int i = 0; i < N; i++) ws += w[i];
    seg_spectrum(x, n, (size_t)(t0 * sr), N, w, ws, re, im, mag);
    double bh = (double)sr / N, best = 0;
    for (int k = (int)((f - halfw) / bh); k <= (int)((f + halfw) / bh) + 1; k++) if (k > 0 && k < N / 2 && mag[k] > best) best = mag[k];
    free(w); free(re); free(im); free(mag);
    return 20 * log10(best + 1e-12);
}

/* Octave-band levels (dB, power re full scale) of the short windows around the onset: [-20,0], [0,30], [30,80], [80,200], [200,500] ms.
 * Bands centred 31.25 * 2^k Hz (k = 0..8). Used to compare mechanical noise (thump below the fundamental, clicks above the strings' band). */
void onset_bands(const float *x, size_t n, int sr, double t_on, double out[5][9]) {
    static const double w0[5] = {-0.02, 0.0, 0.03, 0.08, 0.2}, w1[5] = {0.0, 0.03, 0.08, 0.2, 0.5};
    const int N = 1024; double w[1024], re[1024], im[1024]; window_hann(w, N);
    double wp = 0; for (int i = 0; i < N; i++) wp += w[i] * w[i];
    for (int s = 0; s < 5; s++) {
        double acc[513] = {0}; int cnt = 0;
        long a = (long)((t_on + w0[s]) * sr), b = (long)((t_on + w1[s]) * sr);
        long hop = N / 4;
        for (long p = a - N / 2; p + N / 2 <= b + N / 2 && cnt < 400; p += hop) {   /* frames whose centre lies in the window */
            if (p < 0 || (size_t)(p + N) > n) continue;
            for (int i = 0; i < N; i++) { re[i] = x[p + i] * w[i]; im[i] = 0; }
            fft(re, im, N, 0);
            for (int k = 0; k <= N / 2; k++) acc[k] += (re[k] * re[k] + im[k] * im[k]) / wp;
            cnt++;
        }
        for (int bnd = 0; bnd < 9; bnd++) {
            double c = 31.25 * pow(2, bnd), lo = c / 1.4142, hi = c * 1.4142, pw = 0;
            if (bnd == 8) hi = 0.5 * sr;
            for (int k = 1; k <= N / 2; k++) { double f = (double)k * sr / N; if (f >= lo && f < hi) pw += acc[k]; }
            out[s][bnd] = cnt ? 10 * log10(pw / cnt + 1e-20) : -200;
        }
    }
}
