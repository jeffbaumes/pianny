/* analyze - "ears" for the piano synthesizer.
 *   analyze info <file>
 *   analyze spec <file> <out.png> [tmax=8] [fmax=12000] [fmin=40]
 *   analyze spec2 <top> <bottom> <out.png> [tmax=8] [fmax=12000] [fmin=40]   (shared dB reference = top)
 *   analyze partials <file> <midi> [maxn=40]
 *   analyze compare <ref> <synth> <midi>
 *   analyze survey <files...>        (one line per Iowa-named file: tuning, inharmonicity, level)
 *   analyze bands <ref> <synth> <midi> <dynid>   (absolute band levels in 4 time slices; for voicing fits)
 *   analyze extras <file> <midi> [tol=0.2] [fmax=6000]   (off-grid spectral lines: phantom partials / longitudinal modes)
 *   analyze tone <file> <hz> <t0> <t1> [halfwidth_hz=3]   (level of the spectral line near <hz> in a time window)
 *   analyze onset <file>      (octave-band levels around the onset: pre, 0-30, 30-80, 80-200, 200-500 ms)
 *   analyze env <file> [step_s]       (broadband rms envelope, dB)
 *   analyze wave <file> <t0> <t1> <out.png> [hp_hz]   (waveform picture, and the same high-passed: clicks)
 *   analyze slices <file> <t1,t2,...> [t0]   (octave-band levels in time slices after the onset or t0)
 *   analyze trim <in> <out.wav> <t0> <t1>                                    (mono WAV excerpt)
 *   analyze ploud <ref> <synth> [out.png] [tmax=3]   (perceptual difference: specific loudness on an ERB scale with masking spread)
 *   analyze texture <ref> <synth> <midi>   (what is not partials: inter-partial energy per octave and time slice, HF energy, centroid)
 */
#include "../src/audioio.h"
#include "../src/analysis.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../src/fft.h"
#define PI_ 3.14159265358979323846

static float *load_mono(const char *path, size_t *n, int *sr) {
    Audio a;
    if (audio_read(path, &a)) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    float *m = audio_mono(&a); *n = a.nframes; *sr = a.sr; audio_free(&a); return m;
}

static int parse_iowa(const char *path, int *midi, char *dyn) {
    const char *b = strrchr(path, '/'); b = b ? b + 1 : path;
    char nm[8]; int oct;
    if (sscanf(b, "Piano.%2[a-z].%3[A-Gb]%d", dyn, nm, &oct) != 3) return 0;
    static const char *names[] = {"C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"};
    for (int i = 0; i < 12; i++) if (!strcmp(nm, names[i])) { *midi = 12 * (oct + 1) + i; return 1; }
    return 0;
}

/* Spectral texture of one note: average power spectrum over time slices after the onset, split into the partial lines (+-3 bins
 * around f_n = n f0 sqrt(1 + B n^2)) and everything else.  The pre-onset stretch (if long enough) gives a noise floor that is
 * subtracted.  out[slice][band]: band 0..7 = octaves centred 125 Hz .. 16 kHz -> residual dB, tonal dB. */
#define TX_NS 4
#define TX_NB 8
static const double TX_T[TX_NS + 1] = {0.0, 0.05, 0.2, 1.0, 3.0};
static void texture_at(const float *x, size_t n, int sr, double midi, double t0, const double *TT, double res[TX_NS][TX_NB], double ton[TX_NS][TX_NB], double *hf, double cen[TX_NS]);
static void texture(const float *x, size_t n, int sr, double midi, double res[TX_NS][TX_NB], double ton[TX_NS][TX_NB], double *hf, double cen[TX_NS]) {
    texture_at(x, n, sr, midi, -1, TX_T, res, ton, hf, cen);
}
/* t0 >= 0: slices are taken relative to t0 (e.g. a key release) instead of the onset; TT: TX_NS + 1 slice edges (s) */
static void texture_at(const float *x, size_t n, int sr, double midi, double t0, const double *TT, double res[TX_NS][TX_NB], double ton[TX_NS][TX_NB], double *hf, double cen[TX_NS]) {
    NoteAnalysis A; analyze_note(x, n, sr, midi, &A);
    if (A.f0 <= 0) { A.f0 = 440 * pow(2, (midi - 69) / 12.0); A.B = 0; A.np = 0; }
    const double on = t0 >= 0 ? t0 : (A.t_on > 0 ? A.t_on : find_onset(x, n, sr));
    const int N = 2048, H = 256; double *re = malloc(sizeof(double) * N), *im = malloc(sizeof(double) * N), *w = malloc(sizeof(double) * N), *ps = malloc(sizeof(double) * (N / 2 + 1)), *nf = calloc(N / 2 + 1, sizeof(double));
    unsigned char *mask = calloc(N / 2 + 1, 1);
    window_hann(w, N);
    const double df = (double)sr / N;
    for (int k = 1; k < 400; k++) {
        double f = k * A.f0 * sqrt(1 + A.B * k * k);
        if (k <= A.np && A.p[k - 1].found) f = A.p[k - 1].f;
        if (f > 0.5 * sr) break;
        int b = (int)(f / df + 0.5); for (int j = b - 3; j <= b + 3; j++) if (j >= 0 && j <= N / 2) mask[j] = 1;
    }
    /* noise floor from before the onset */
    int nnf = 0;
    for (double t = 0.02; t0 < 0 && t + (double)N / sr < on - 0.03; t += (double)H / sr) {
        size_t i0 = (size_t)(t * sr);
        for (int i = 0; i < N; i++) { re[i] = x[i0 + i] * w[i]; im[i] = 0; }
        fft(re, im, N, 0); for (int b = 0; b <= N / 2; b++) nf[b] += re[b] * re[b] + im[b] * im[b];
        nnf++;
    }
    for (int b = 0; b <= N / 2; b++) nf[b] = nnf ? nf[b] / nnf : 0;
    double hfp = 0, allp = 0;
    for (int s = 0; s < TX_NS; s++) {
        for (int b = 0; b <= N / 2; b++) ps[b] = 0;
        int cnt = 0;
        for (double t = on + TT[s] - 0.5 * N / sr; t + 0.5 * N / sr <= on + TT[s + 1] + 1e-9 || cnt == 0; t += (double)H / sr) {
            if (t < 0) continue;
            if ((size_t)(t * sr) + N > n) break;
            size_t i0 = (size_t)(t * sr);
            for (int i = 0; i < N; i++) { re[i] = x[i0 + i] * w[i]; im[i] = 0; }
            fft(re, im, N, 0); for (int b = 0; b <= N / 2; b++) ps[b] += re[b] * re[b] + im[b] * im[b];
            cnt++;
        }
        double num = 0, den = 0;
        for (int k = 0; k < TX_NB; k++) { res[s][k] = 0; ton[s][k] = 0; }
        for (int b = 1; b <= N / 2; b++) {
            double p = cnt ? ps[b] / cnt - nf[b] : 0; if (p < 0) p = 0;
            double f = b * df; num += f * p; den += p;
            if (s < 2) { allp += p; if (f > 8000) hfp += p; }
            int k = (int)floor(log2(f / 125.0) + 0.5); if (k < 0 || k >= TX_NB) continue;
            if (mask[b]) ton[s][k] += p; else res[s][k] += p;
        }
        cen[s] = den > 0 ? num / den : 0;
        for (int k = 0; k < TX_NB; k++) { res[s][k] = 10 * log10(res[s][k] + 1e-20); ton[s][k] = 10 * log10(ton[s][k] + 1e-20); }
    }
    *hf = 10 * log10(hfp / (allp + 1e-30) + 1e-20);
    free(re); free(im); free(w); free(ps); free(nf); free(mask);
}

/* ------------------------------------------------------------------ perceptual comparison
 * A simple model of what the ear receives: short-time spectra (23 ms window, 5.8 ms hop) grouped into bands one ERB wide
 * (Glasberg & Moore, ERB-number 21.4 log10(1 + 4.37 f/kHz)), excitation spread across bands like masking (-27 dB per ERB downward,
 * -12 dB per ERB upward), specific loudness by Zwicker's law N' = 0.08 (Ethr/E0)^0.23 [(0.5 + 0.5 E/Ethr)^0.23 - 1] with the threshold in
 * quiet (Terhardt).  The reference is set to 85 dB SPL at its loudest moment; the synth is loudness-matched over the first second.
 * Differences in this domain are weighted roughly as hearing weights them: inaudible (masked or sub-threshold) detail counts for nothing. */
#define PL_NB 40
typedef struct { int nf; double dt, *N; } PLoud;      /* N[frame * PL_NB + band], sone/ERB */
static double pl_erb(double f) { return 21.4 * log10(1 + 0.00437 * f); }
static double pl_finv(double e) { return (pow(10, e / 21.4) - 1) / 0.00437; }
static double pl_ath(double f) { double k = f / 1000; if (k < 0.02) k = 0.02; return 3.64 * pow(k, -0.8) - 6.5 * exp(-0.6 * (k - 3.3) * (k - 3.3)) + 1e-3 * k * k * k * k; }
static const double PL_E0 = 1.5, PL_E1 = 39.0;
static void pl_bands(const float *x, size_t n, int sr, double t0, double tmax, int *nf_out, double **P_out) {
    const int N = 1024, H = 256; double *re = malloc(sizeof(double) * N), *im = malloc(sizeof(double) * N), *w = malloc(sizeof(double) * N);
    window_hann(w, N); double wn = 0; for (int i = 0; i < N; i++) wn += w[i] * w[i];
    int nf = (int)(tmax * sr / H); double *P = calloc((size_t)nf * PL_NB, sizeof(double));
    for (int f = 0; f < nf; f++) {
        long i0 = (long)(t0 * sr) + (long)f * H - N / 2;
        for (int i = 0; i < N; i++) { long j = i0 + i; re[i] = (j >= 0 && (size_t)j < n) ? x[j] * w[i] : 0; im[i] = 0; }
        fft(re, im, N, 0);
        for (int b = 1; b < N / 2; b++) {
            double e = pl_erb((double)b * sr / N); int k = (int)floor((e - PL_E0) / (PL_E1 - PL_E0) * PL_NB); if (k < 0 || k >= PL_NB) continue;
            P[(size_t)f * PL_NB + k] += 2 * (re[b] * re[b] + im[b] * im[b]) / (wn * N);       /* mean square of the band (a sine of amplitude 1 -> 0.5) */
        }
    }
    free(re); free(im); free(w); *nf_out = nf; *P_out = P;
}
static void pl_loud(const double *P, int nf, double gain_db, PLoud *L) {
    L->nf = nf; L->N = calloc((size_t)nf * PL_NB, sizeof(double));
    double thr[PL_NB]; for (int k = 0; k < PL_NB; k++) thr[k] = pow(10, pl_ath(pl_finv(PL_E0 + (k + 0.5) * (PL_E1 - PL_E0) / PL_NB)) / 10);
    const double g = pow(10, gain_db / 10), de = (PL_E1 - PL_E0) / PL_NB;
    for (int f = 0; f < nf; f++) for (int k = 0; k < PL_NB; k++) {
        double E = 0;
        for (int j = 0; j < PL_NB; j++) { double d = (k - j) * de, att = d >= 0 ? 12 * d : -27 * d; if (att < 60) E += P[(size_t)f * PL_NB + j] * g * pow(10, -att / 10); }
        double v = 0.08 * pow(thr[k], 0.23) * (pow(0.5 + 0.5 * E / thr[k], 0.23) - 1); L->N[(size_t)f * PL_NB + k] = v > 0 ? v * de : 0;
    }
}
static double pl_total(const PLoud *L, int f0, int f1) { double s = 0; for (int f = f0; f < f1 && f < L->nf; f++) for (int k = 0; k < PL_NB; k++) s += L->N[(size_t)f * PL_NB + k]; return s; }
static void ploud(const float *x, size_t n, const float *y, size_t n2, int sr, const char *png, double tmax) {
    const double on1 = find_onset(x, n, sr), on2 = find_onset(y, n2, sr), lead = 0.05, hop = 256.0 / sr;
    int nf, nf2; double *P1, *P2; pl_bands(x, n, sr, on1 - lead, tmax + lead, &nf, &P1); pl_bands(y, n2, sr, on2 - lead, tmax + lead, &nf2, &P2);
    double pk = 0; for (int f = 0; f < nf; f++) { double s = 0; for (int k = 0; k < PL_NB; k++) s += P1[(size_t)f * PL_NB + k]; if (s > pk) pk = s; }
    const double g1 = 85 - 10 * log10(pk + 1e-30);
    PLoud A, B; pl_loud(P1, nf, g1, &A);
    const int fs1 = (int)(lead / hop), fe1 = (int)((lead + 1.0) / hop);
    double target = pl_total(&A, fs1, fe1), lo = g1 - 60, hi = g1 + 60;
    for (int it = 0; it < 40; it++) { double mid = 0.5 * (lo + hi); pl_loud(P2, nf2, mid, &B); double t = pl_total(&B, fs1, fe1); free(B.N); if (t < target) lo = mid; else hi = mid; }
    const double g2 = 0.5 * (lo + hi); pl_loud(P2, nf2, g2, &B);
    /* the recording's background (microphone / room noise, measured before the onset) is not part of the instrument: add it to the
     * synth as well, so a quiet note is not penalised for lacking it */
    if (on1 > 0.12) {
        int nfl; double *Pf; const double tf0 = on1 - 0.3 > 0 ? on1 - 0.3 : 0; pl_bands(x, n, sr, tf0, on1 - 0.03 - tf0, &nfl, &Pf);
        double fl[PL_NB] = {0}; for (int f = 0; f < nfl; f++) for (int k = 0; k < PL_NB; k++) fl[k] += Pf[(size_t)f * PL_NB + k] / nfl;
        const double r = pow(10, (g1 - g2) / 10);
        for (int f = 0; f < nf2; f++) for (int k = 0; k < PL_NB; k++) P2[(size_t)f * PL_NB + k] += fl[k] * r;
        free(Pf); free(B.N); pl_loud(P2, nf2, g2, &B);
    }
    static const double TS[5] = {0, 0.05, 0.2, 1.0, 3.0}; static const char *TN[4] = {"0-50ms", "50-200ms", "0.2-1s", "1-3s"};
    static const double FR[5] = {0, 300, 1500, 5000, 30000}; static const char *FN[4] = {"<300Hz", "0.3-1.5k", "1.5-5k", ">5k"};
    printf("loudness of the synth matched over the first second: %+.1f dB re its file level; reference at 85 dB SPL peak\n", g2 - g1);
    printf("specific loudness: reference sone | synth - reference (mean per frame, sone), by time slice and frequency region\n");
    printf("  slice      "); for (int r = 0; r < 4; r++) printf("   %-16s", FN[r]); printf("  | total ref  diff\n");
    /* Tolerant comparison (what is reported as pdist): the band loudness is first smoothed in time with a window that grows with
     * the time since the onset (20 ms in the attack, half the elapsed time later), so the exact pace and phase of beating and
     * other slow fluctuations do not count while the attack and the decay do; differences below a loudness JND (8 %, about
     * 1.4 dB in level) are ignored.  pdist_strict is the frame-by-frame version. */
    PLoud As = {A.nf, 0, malloc(sizeof(double) * (size_t)A.nf * PL_NB)}, Bs = {B.nf, 0, malloc(sizeof(double) * (size_t)B.nf * PL_NB)};
    for (int pass = 0; pass < 2; pass++) {
        const PLoud *src = pass ? &B : &A; PLoud *dst = pass ? &Bs : &As;
        for (int f = 0; f < src->nf; f++) {
            double t = f * hop - lead; if (t < 0) t = 0; double w = 0.5 * t; if (w < 0.02) w = 0.02;
            int h = (int)(0.5 * w / hop), a0 = f - h, a1 = f + h; if (a0 < 0) a0 = 0; if (a1 >= src->nf) a1 = src->nf - 1;
            for (int k = 0; k < PL_NB; k++) { double s_ = 0; for (int g = a0; g <= a1; g++) s_ += src->N[(size_t)g * PL_NB + k]; dst->N[(size_t)f * PL_NB + k] = s_ / (a1 - a0 + 1); }
        }
    }
    double dist = 0, wsum = 0, dstrict = 0;
    for (int s = 0; s < 4; s++) {
        int f0 = (int)((lead + TS[s]) / hop), f1 = (int)((lead + TS[s + 1]) / hop); if (f1 > nf) f1 = nf; if (f1 > B.nf) f1 = B.nf; if (f1 <= f0) continue;
        printf("  %-10s", TN[s]); double tr = 0, td = 0, ta = 0, tst = 0;
        for (int r = 0; r < 4; r++) {
            double sr_ = 0, sd = 0;
            for (int f = f0; f < f1; f++) for (int k = 0; k < PL_NB; k++) {
                double fc = pl_finv(PL_E0 + (k + 0.5) * (PL_E1 - PL_E0) / PL_NB); if (fc < FR[r] || fc >= FR[r + 1]) continue;
                double a = A.N[(size_t)f * PL_NB + k], b = B.N[(size_t)f * PL_NB + k]; sr_ += a; sd += b - a; tst += fabs(b - a);
                double as = As.N[(size_t)f * PL_NB + k], bs = Bs.N[(size_t)f * PL_NB + k], dd = fabs(bs - as) - 0.08 * fmax(as, bs); if (dd > 0) ta += dd;
            }
            printf("  %6.2f %+7.2f   ", sr_ / (f1 - f0), sd / (f1 - f0)); tr += sr_; td += sd;
        }
        printf("  | %6.2f %+6.2f\n", tr / (f1 - f0), td / (f1 - f0));
        dist += ta / (tr + 1e-12); dstrict += tst / (tr + 1e-12); wsum += 1;          /* each slice counts equally: the attack is short but decisive */
    }
    printf("RESULT pdist=%.3f   pdist_strict=%.3f   (mean over the slices of sum|dN'| / sum N'_ref; 0 = identical)\n", dist / wsum, dstrict / wsum);
    free(As.N); free(Bs.N);
    if (png) {
        const int W = 900, Hh = 160, nfp = nf < B.nf ? nf : B.nf; Image im = img_new(W + 60, 3 * Hh + 50, 10, 10, 10);
        double mx = 0; for (size_t i = 0; i < (size_t)nfp * PL_NB; i++) if (A.N[i] > mx) mx = A.N[i];
        for (int pnl = 0; pnl < 3; pnl++) {
            for (int px = 0; px < W; px++) for (int py = 0; py < Hh; py++) {
                double tt = (double)px / W * tmax; int f = (int)((lead + tt) / hop); if (f >= nfp) continue;
                int k = (int)((1.0 - (double)py / Hh) * PL_NB); if (k >= PL_NB) k = PL_NB - 1;
                double a = A.N[(size_t)f * PL_NB + k], b = B.N[(size_t)f * PL_NB + k]; uint8_t r, g, bl;
                if (pnl < 2) { double v = pow((pnl ? b : a) / mx, 0.5); if (v > 1) v = 1; r = (uint8_t)(255 * fmin(1, 2 * v)); g = (uint8_t)(255 * fmax(0, 2 * v - 1)); bl = (uint8_t)(255 * fmax(0, 1 - 4 * fabs(v - 0.25))); }
                else { double d = (b - a) / mx * 4; if (d > 1) d = 1; if (d < -1) d = -1; r = (uint8_t)(255 * fmax(0, d)); bl = (uint8_t)(255 * fmax(0, -d)); g = (uint8_t)(40 * (1 - fabs(d))); }
                img_set(&im, 52 + px, 4 + pnl * (Hh + 14) + py, r, g, bl);
            }
            static const char *lab[3] = {"REFERENCE  SPECIFIC LOUDNESS (ERB BANDS)", "SYNTH", "SYNTH - REFERENCE  (RED LOUDER, BLUE QUIETER)"};
            img_text(&im, 56, 6 + pnl * (Hh + 14), lab[pnl], 230, 230, 230);
            static const double fl[5] = {100, 300, 1000, 3000, 10000}; static const char *fln[5] = {"100", "300", "1K", "3K", "10K"};
            for (int q = 0; q < 5; q++) { int py = (int)((1.0 - (pl_erb(fl[q]) - PL_E0) / (PL_E1 - PL_E0)) * Hh); img_text(&im, 4, 2 + pnl * (Hh + 14) + py, fln[q], 200, 200, 200); }
        }
        for (int q = 0; q <= (int)tmax * 2; q++) { char t[16]; snprintf(t, sizeof t, "%.1fS", q * 0.5); img_text(&im, 52 + (int)(q * 0.5 / tmax * W), 3 * Hh + 36, t, 200, 200, 200); }
        img_write_png(&im, png);
    }
    free(P1); free(P2); free(A.N); free(B.N);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: analyze info|spec|spec2|partials|compare|trim ...\n"); return 1; }
    const char *cmd = argv[1];
    size_t n, n2; int sr, sr2;
    if (!strcmp(cmd, "info")) {
        float *x = load_mono(argv[2], &n, &sr);
        double pk = 0; for (size_t i = 0; i < n; i++) if (fabsf(x[i]) > pk) pk = fabsf(x[i]);
        printf("%s: %zu frames, %d Hz, %.2f s, peak %.1f dBFS, onset %.3f s, rms(1s after onset) %.1f dBFS\n", argv[2], n, sr, (double)n / sr, 20 * log10(pk + 1e-12), find_onset(x, n, sr), rms_db(x, n, sr, find_onset(x, n, sr), find_onset(x, n, sr) + 1));
    } else if (!strcmp(cmd, "spec") && argc >= 4) {
        float *x = load_mono(argv[2], &n, &sr);
        double tmax = argc > 4 ? atof(argv[4]) : 8, fmax = argc > 5 ? atof(argv[5]) : 12000, fmin = argc > 6 ? atof(argv[6]) : 40;
        double on = find_onset(x, n, sr);
        int W = 900, H = 420; Image im = img_new(W + 60, H + 30, 10, 10, 10);
        /* shift so onset is at t=0.05 s */
        size_t sh = (size_t)((on > 0.05 ? on - 0.05 : 0) * sr);
        double ref = peak_spec_db(x + sh, n - sh, sr, tmax);
        draw_spectrogram(&im, 52, 4, W, H, x + sh, n - sh, sr, tmax, fmin, fmax, ref, 90, 1, argv[2] + (strrchr(argv[2], '/') ? strrchr(argv[2], '/') - argv[2] + 1 : 0));
        img_write_png(&im, argv[3]);
    } else if (!strcmp(cmd, "spec2") && argc >= 5) {
        float *x = load_mono(argv[2], &n, &sr), *y = load_mono(argv[3], &n2, &sr2);
        double tmax = argc > 5 ? atof(argv[5]) : 8, fmax = argc > 6 ? atof(argv[6]) : 12000, fmin = argc > 7 ? atof(argv[7]) : 40;
        double on1 = find_onset(x, n, sr), on2 = find_onset(y, n2, sr2);
        size_t s1 = (size_t)((on1 > 0.05 ? on1 - 0.05 : 0) * sr), s2 = (size_t)((on2 > 0.05 ? on2 - 0.05 : 0) * sr2);
        /* Match loudness of the synth to the reference on the first second so colours are comparable. */
        double r1 = rms_db(x, n, sr, on1, on1 + 1), r2 = rms_db(y, n2, sr2, on2, on2 + 1);
        float g = (float)pow(10, (r1 - r2) / 20);
        float *yy = malloc(sizeof(float) * n2); for (size_t i = 0; i < n2; i++) yy[i] = y[i] * g;
        double ref = peak_spec_db(x + s1, n - s1, sr, tmax);
        int W = 900, H = 330; Image im = img_new(W + 60, 2 * H + 40, 10, 10, 10);
        draw_spectrogram(&im, 52, 4, W, H, x + s1, n - s1, sr, tmax, fmin, fmax, ref, 90, 1, "REFERENCE");
        draw_spectrogram(&im, 52, H + 14, W, H, yy + s2, n2 - s2, sr2, tmax, fmin, fmax, ref, 90, 1, "SYNTH (loudness matched)");
        img_write_png(&im, argv[4]);
        printf("loudness-match gain applied to synth: %+.1f dB\n", r1 - r2);
    } else if (!strcmp(cmd, "partials") && argc >= 4) {
        float *x = load_mono(argv[2], &n, &sr);
        NoteAnalysis a; analyze_note(x, n, sr, atof(argv[3]), &a);
        print_note_analysis(&a, argc > 4 ? atoi(argv[4]) : 40);
    } else if (!strcmp(cmd, "compare") && argc >= 5) {
        float *x = load_mono(argv[2], &n, &sr), *y = load_mono(argv[3], &n2, &sr2);
        size_t nn = n < n2 ? n : n2;    /* compare equal durations */
        compare_notes(x, nn, y, nn, sr, atof(argv[4]), argc > 5 ? atoi(argv[5]) : 1);
    } else if (!strcmp(cmd, "survey")) {
        printf("midi dyn  f0cents  f1cents      B        np  rms1s  peak_amp1(dB)\n");
        for (int a = 2; a < argc; a++) {
            int m; char dyn[4];
            if (!parse_iowa(argv[a], &m, dyn)) continue;
            float *x = load_mono(argv[a], &n, &sr);
            NoteAnalysis A; analyze_note(x, n, sr, m, &A);
            double f1 = A.f0 * sqrt(1 + A.B);
            printf("%4d %-3s %8.1f %8.1f %11.3e %4d %7.1f %8.1f\n", m, dyn, A.cents_dev, 1200 * log2(f1 / midi_to_hz(m)), A.B, A.np, A.rms_db_1s, A.p[0].found ? A.p[0].amp_db : -999);
            free(x);
        }
    } else if (!strcmp(cmd, "bands") && argc >= 6) {
        float *x = load_mono(argv[2], &n, &sr), *y = load_mono(argv[3], &n2, &sr2);
        size_t nn = n < n2 ? n : n2;
        band_report(x, nn, y, nn, sr, atof(argv[4]), atoi(argv[5]));
    } else if (!strcmp(cmd, "extras") && argc >= 4) {
        float *x = load_mono(argv[2], &n, &sr);
        double fp[400], db[400], top;
        int c = offgrid_peaks(x, n, sr, atof(argv[3]), argc > 4 ? atof(argv[4]) : 0.2, argc > 5 ? atof(argv[5]) : 6000, fp, db, 400, &top);
        printf("%d off-grid lines (strongest partial %.1f dB)\n", c, top);
        for (int i = 0; i < c; i++) printf("  %8.1f Hz  %6.1f dB re strongest partial\n", fp[i], db[i]);
    } else if (!strcmp(cmd, "tone") && argc >= 6) {
        float *x = load_mono(argv[2], &n, &sr);
        printf("%.2f\n", tone_level(x, n, sr, atof(argv[3]), atof(argv[4]), atof(argv[5]), argc > 6 ? atof(argv[6]) : 3.0));
    } else if (!strcmp(cmd, "onset")) {
        float *x = load_mono(argv[2], &n, &sr);
        double on = find_onset(x, n, sr), o[5][9];
        onset_bands(x, n, sr, on, o);
        printf("onset %.3f s; octave bands (Hz):      31    62   125   250   500    1k    2k    4k   8k+\n", on);
        static const char *nm[5] = {"-20..0 ms", "0..30 ms", "30..80 ms", "80..200 ms", "200..500ms"};
        for (int s = 0; s < 5; s++) { printf("  %-11s", nm[s]); for (int b = 0; b < 9; b++) printf(" %5.0f", o[s][b]); printf("\n"); }
    } else if (!strcmp(cmd, "wave") && argc >= 6) {
        /* waveform picture: wave <file> <t0> <t1> <out.png> [hp_hz]  top: the waveform (min/max per column), bottom: the same after a
           2nd-order high-pass at hp_hz (default 2000) on its own scale, to see clicks hidden under the tone */
        float *x = load_mono(argv[2], &n, &sr);
        double t0 = atof(argv[3]), t1 = atof(argv[4]), hp = argc > 6 ? atof(argv[6]) : 2000.0;
        long i0 = (long)(t0 * sr), i1 = (long)(t1 * sr); if (i0 < 0) i0 = 0; if (i1 > (long)n) i1 = (long)n;
        float *y = malloc(sizeof(float) * (size_t)(i1 - i0 + 1));
        {   /* RBJ high-pass, Q 0.707, run from 50 ms before t0 so it has settled */
            double w0 = 2 * PI_ * hp / sr, al = sin(w0) / (2 * 0.7071), cw = cos(w0), a0 = 1 + al;
            double b0 = (1 + cw) / 2 / a0, b1 = -(1 + cw) / a0, b2 = b0, a1 = -2 * cw / a0, a2 = (1 - al) / a0, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            long s0 = i0 - (long)(0.05 * sr); if (s0 < 0) s0 = 0;
            for (long i = s0; i < i1; i++) { double v = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = x[i]; y2 = y1; y1 = v; if (i >= i0) y[i - i0] = (float)v; }
        }
        const int W = 1000, H = 220; Image im = img_new(W + 70, 2 * H + 60, 12, 12, 12);
        for (int pnl = 0; pnl < 2; pnl++) {
            const float *v = pnl ? y : x + i0; long len = i1 - i0; double pk = 1e-12; for (long i = 0; i < len; i++) if (fabs(v[i]) > pk) pk = fabs(v[i]);
            int oy = 20 + pnl * (H + 30) + H / 2;
            img_line(&im, 60, oy, 60 + W, oy, 60, 60, 60);
            for (int px = 0; px < W; px++) {
                long a = (long)((double)px / W * len), b = (long)((double)(px + 1) / W * len); if (b <= a) b = a + 1; if (b > len) b = len;
                double lo = 1e9, hi = -1e9; for (long i = a; i < b; i++) { if (v[i] < lo) lo = v[i]; if (v[i] > hi) hi = v[i]; }
                img_line(&im, 60 + px, oy - (int)(hi / pk * (H / 2 - 4)), 60 + px, oy - (int)(lo / pk * (H / 2 - 4)), pnl ? 255 : 120, pnl ? 170 : 200, pnl ? 60 : 255);
            }
            char lab[96]; snprintf(lab, sizeof lab, pnl ? "HIGH-PASSED %.0f HZ  PEAK %.1f DBFS" : "WAVEFORM  PEAK %.1f DBFS", pnl ? hp : 20 * log10(pk), 20 * log10(pk));
            if (!pnl) snprintf(lab, sizeof lab, "WAVEFORM  PEAK %.1f DBFS", 20 * log10(pk));
            img_text(&im, 64, oy - H / 2 - 14, lab, 230, 230, 230);
        }
        for (int q = 0; q <= 10; q++) { char t[16]; snprintf(t, sizeof t, "%.0fMS", (t0 + q * (t1 - t0) / 10) * 1000); img_text(&im, 50 + q * W / 10, 2 * H + 46, t, 200, 200, 200); }
        img_write_png(&im, argv[5]); free(y);
    } else if (!strcmp(cmd, "click") && argc >= 3) {
        /* how click-like the start of a note is (time domain): click <file> [t0]
           crest = peak / rms over the first 25 ms after the onset (a smooth tone ~4-6 dB, a train of spikes much more);
           hf = share of the energy above 2 kHz in that window (dB re all); hfpk = peak of the >2 kHz part re the peak of the whole */
        float *x = load_mono(argv[2], &n, &sr);
        double t0 = argc > 3 ? atof(argv[3]) : find_onset(x, n, sr);
        long i0 = (long)((t0 - 0.002) * sr), i1 = (long)((t0 + 0.025) * sr); if (i0 < 0) i0 = 0; if (i1 > (long)n) i1 = (long)n;
        double w0 = 2 * PI_ * 2000.0 / sr, al = sin(w0) / (2 * 0.7071), cw = cos(w0), a0 = 1 + al;
        double b0 = (1 + cw) / 2 / a0, b1 = -(1 + cw) / a0, b2 = b0, a1 = -2 * cw / a0, a2 = (1 - al) / a0, x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        double pk = 0, e = 0, hpk = 0, he = 0; long s0 = i0 - (long)(0.05 * sr); if (s0 < 0) s0 = 0;
        for (long i = s0; i < i1; i++) {
            double v = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = x[i]; y2 = y1; y1 = v;
            if (i < i0) continue;
            if (fabs(x[i]) > pk) pk = fabs(x[i]); e += x[i] * x[i]; if (fabs(v) > hpk) hpk = fabs(v); he += v * v;
        }
        double rms = sqrt(e / (i1 - i0 + 1e-9));
        printf("RESULT crest=%.1f hf=%.1f hfpk=%.1f\n", 20 * log10(pk / (rms + 1e-30)), 10 * log10(he / (e + 1e-30)), 20 * log10(hpk / (pk + 1e-30)));
    } else if (!strcmp(cmd, "slices") && argc >= 4) {
        /* octave-band levels (dB re full scale, mean square) in time slices after the onset (or after t0 if given as 4th arg) */
        float *x = load_mono(argv[2], &n, &sr);
        double t0 = argc > 4 ? atof(argv[4]) : find_onset(x, n, sr);
        double ts[32]; int ns = 0; char *tok = strtok(argv[3], ","); while (tok && ns < 32) { ts[ns++] = atof(tok); tok = strtok(NULL, ","); }
        printf("onset %.3f s; octave bands (Hz):   31    63   125   250   500    1k    2k    4k    8k   16k   all\n", t0);
        for (int s_ = 0; s_ + 1 < ns; s_++) {
            long i0 = (long)((t0 + ts[s_]) * sr), i1 = (long)((t0 + ts[s_ + 1]) * sr); if (i0 < 0) i0 = 0; if (i1 > (long)n) i1 = (long)n;
            int N = 4096; while (N > 256 && N > i1 - i0) N >>= 1; int H = N / 2; double band[11] = {0}; int cnt = 0;   /* window no longer than the slice */
            double *re = malloc(sizeof(double) * N), *im = malloc(sizeof(double) * N), *w = malloc(sizeof(double) * N); window_hann(w, N);
            double wn = 0; for (int i = 0; i < N; i++) wn += w[i] * w[i];
            for (long a = i0; a + N <= i1 || (cnt == 0 && a < i1); a += (i1 - i0 > N ? H : N)) {
                for (int i = 0; i < N; i++) { long j = a + i; re[i] = (j < i1 && j < (long)n) ? x[j] * w[i] : 0; im[i] = 0; }
                fft(re, im, N, 0);
                for (int b = 1; b < N / 2; b++) { double f = (double)b * sr / N; int k = (int)floor(log2(f / 31.25) + 0.5); if (k < 0 || k > 9) continue; double p = 2 * (re[b] * re[b] + im[b] * im[b]) / (wn * N); band[k] += p; band[10] += p; }
                cnt++;
            }
            printf("  %5.2f-%-5.2f s              ", ts[s_], ts[s_ + 1]);
            for (int k = 0; k < 11; k++) printf(" %5.1f", 10 * log10(band[k] / (cnt ? cnt : 1) + 1e-30));
            printf("\n"); free(re); free(im); free(w);
        }
    } else if (!strcmp(cmd, "env")) {
        float *x = load_mono(argv[2], &n, &sr);
        double step = argc > 3 ? atof(argv[3]) : 0.5;
        for (double t = 0; t < (double)n / sr; t += step) printf("%6.2f %7.1f\n", t, rms_db(x, n, sr, t, t + step));
    } else if (!strcmp(cmd, "trim") && argc >= 6) {
        float *x = load_mono(argv[2], &n, &sr);
        size_t a = (size_t)(atof(argv[4]) * sr), b = (size_t)(atof(argv[5]) * sr); if (b > n) b = n;
        audio_write_wav(argv[3], x + a, b - a, 1, sr, 16);
    } else if (!strcmp(cmd, "ploud") && argc >= 4) {
        float *x = load_mono(argv[2], &n, &sr), *y = load_mono(argv[3], &n2, &sr2);
        ploud(x, n, y, n2, sr, argc > 4 ? argv[4] : NULL, argc > 5 ? atof(argv[5]) : 3.0);
    } else if (!strcmp(cmd, "ntex") && argc >= 5) {
        /* machine-readable texture of one file: ntex <file> <midi> <t0 or -1 for the onset> [e0,e1,e2,e3,e4]
           prints per slice and octave band (125 Hz .. 16 kHz): residual (non-partial) and tonal power, dB */
        float *x = load_mono(argv[2], &n, &sr);
        double T[TX_NS + 1] = {0.0, 0.05, 0.2, 1.0, 3.0};
        if (argc > 5) { char *tok = strtok(argv[5], ","); for (int i = 0; tok && i <= TX_NS; i++, tok = strtok(NULL, ",")) T[i] = atof(tok); }
        double ra[TX_NS][TX_NB], ta[TX_NS][TX_NB], ha, ca[TX_NS];
        texture_at(x, n, sr, atof(argv[3]), atof(argv[4]), T, ra, ta, &ha, ca);
        for (int s_ = 0; s_ < TX_NS; s_++) {
            printf("RES %d", s_); for (int k = 0; k < TX_NB; k++) printf(" %.2f", ra[s_][k]); printf("\n");
            printf("TON %d", s_); for (int k = 0; k < TX_NB; k++) printf(" %.2f", ta[s_][k]); printf("\n");
        }
    } else if (!strcmp(cmd, "texture") && argc >= 5) {
        float *x = load_mono(argv[2], &n, &sr), *y = load_mono(argv[3], &n2, &sr2);
        double ra[TX_NS][TX_NB], ta[TX_NS][TX_NB], rb[TX_NS][TX_NB], tb[TX_NS][TX_NB], ha, hb, ca[TX_NS], cb[TX_NS];
        texture(x, n, sr, atof(argv[4]), ra, ta, &ha, ca); texture(y, n2, sr2, atof(argv[4]), rb, tb, &hb, cb);
        printf("residual (non-partial) energy re the partials in the same octave, dB:   ref | synth\n");
        printf("  slice        125   250   500    1k    2k    4k    8k   16k  |  125   250   500    1k    2k    4k    8k   16k\n");
        static const char *nm[TX_NS] = {"0-50ms", "50-200ms", "0.2-1s", "1-3s"};
        double sa = 0, sb = 0; int cnt = 0;
        for (int s = 0; s < TX_NS; s++) {
            printf("  %-9s", nm[s]);
            for (int k = 0; k < TX_NB; k++) if (ta[s][k] > -150) printf(" %5.0f", ra[s][k] - ta[s][k]); else printf("     -");
            printf("  |");
            for (int k = 0; k < TX_NB; k++) if (tb[s][k] > -150) printf(" %5.0f", rb[s][k] - tb[s][k]); else printf("     -");
            printf("\n");
            for (int k = 1; k < 7; k++) if (ta[s][k] > -150 && tb[s][k] > -150 && s < 3) { sa += ra[s][k] - ta[s][k]; sb += rb[s][k] - tb[s][k]; cnt++; }
        }
        printf("energy above 8 kHz in the first 200 ms re all: ref %.1f dB, synth %.1f dB\n", ha, hb);
        printf("spectral centroid (Hz) per slice: ref"); for (int s = 0; s < TX_NS; s++) printf(" %6.0f", ca[s]); printf("   synth"); for (int s = 0; s < TX_NS; s++) printf(" %6.0f", cb[s]); printf("\n");
        printf("RESULT resid_ref=%.2f resid_syn=%.2f hf_ref=%.2f hf_syn=%.2f\n", cnt ? sa / cnt : 0, cnt ? sb / cnt : 0, ha, hb);
    } else { fprintf(stderr, "bad command\n"); return 1; }
    return 0;
}
