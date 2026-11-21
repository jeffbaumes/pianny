/* analysis.h - measurement tools used to "listen" to the synthesizer:
 * onset detection, partial tracking with inharmonicity fit, per-partial
 * levels / decay rates / beating, band levels and spectrograms.            */
#ifndef ANALYSIS_H
#define ANALYSIS_H
#include <stddef.h>
#include "pngw.h"

#define MAXPART 160

typedef struct {
    int n;            /* partial number */
    int found;
    double f;         /* measured frequency, Hz */
    double amp_db;    /* peak level in first 0.25 s, dBFS-ish (sine of amp 1 = 0 dB) */
    double early_db_s;/* decay slope over the first ~1.5 s (dB/s, negative) */
    double late_db_s; /* decay slope after 2 s (NAN if not measurable) */
    double beat_db;   /* rms deviation of the early track from a straight line */
    double valid_s;   /* seconds the track stays above the noise */
} Partial;

typedef struct {
    int sr, np;
    double f0, B, t_on, cents_dev;   /* f0 = string fundamental (no stiffness), cents vs 12-TET */
    double rms_db_1s;                /* rms of first second after onset, dBFS */
    Partial p[MAXPART];
} NoteAnalysis;

double midi_to_hz(double m);
double find_onset(const float *x, size_t n, int sr);
int analyze_note(const float *x, size_t n, int sr, double midi, NoteAnalysis *out);
void print_note_analysis(const NoteAnalysis *a, int maxp);

/* Mean power in 1/3-octave bands (centres 50 Hz * 2^(k/3)), dB, over [t0,t1] seconds. */
#define NBANDS 25
void band_levels(const float *x, size_t n, int sr, double t0, double t1, double *db_out);
double band_center(int k);
/* Broadband rms dB over a time span */
double rms_db(const float *x, size_t n, int sr, double t0, double t1);

/* Log-frequency spectrogram into image region. ref_db is the 0 dB colour level;
 * range_db the dynamic range. Draws axes if axes != 0. */
void draw_spectrogram(Image *im, int x0, int y0, int w, int h, const float *x, size_t n, int sr,
                      double tmax, double fmin, double fmax, double ref_db, double range_db, int axes, const char *label);
double peak_spec_db(const float *x, size_t n, int sr, double tmax);

/* compare two notes: prints a report, returns scalar mismatch score (lower is better) */
double compare_notes(const float *ref, size_t nref, const float *tst, size_t ntst, int sr, double midi, int verbose);
void band_report(const float *ref, size_t nref, const float *tst, size_t ntst, int sr, double midi, int dyn_id);
int offgrid_peaks(const float *x, size_t n, int sr, double midi, double tol, double fmax, double *fpk, double *dbrel, int maxout, double *refdb);
double tone_level(const float *x, size_t n, int sr, double f, double t0, double t1, double halfw);
void onset_bands(const float *x, size_t n, int sr, double t_on, double out[5][9]);
#endif
