#include "fft.h"
#include <math.h>
#include <stdlib.h>

#define PI 3.14159265358979323846

typedef struct { int n; double *c, *s; int *rev; } Plan;
static Plan plans[24];

static Plan *get_plan(int n) {
    int lg = 0; while ((1 << lg) < n) lg++;
    Plan *p = &plans[lg];
    if (p->n == n) return p;
    free(p->c); free(p->s); free(p->rev);
    p->n = n; p->c = malloc(sizeof(double) * n / 2 + 8); p->s = malloc(sizeof(double) * n / 2 + 8); p->rev = malloc(sizeof(int) * n);
    for (int i = 0; i < n / 2; i++) { p->c[i] = cos(2 * PI * i / n); p->s[i] = -sin(2 * PI * i / n); }
    for (int i = 0; i < n; i++) { int r = 0; for (int b = 0; b < lg; b++) if (i & (1 << b)) r |= 1 << (lg - 1 - b); p->rev[i] = r; }
    return p;
}

void fft(double *re, double *im, int n, int inverse) {
    Plan *p = get_plan(n);
    for (int i = 0; i < n; i++) {
        int j = p->rev[i];
        if (j > i) { double t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                double wr = p->c[k * step], wi = inverse ? -p->s[k * step] : p->s[k * step];
                int a = i + k, b = a + half;
                double tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr; im[a] += ti;
            }
        }
    }
}

void window_hann(double *w, int n) {
    for (int i = 0; i < n; i++) w[i] = 0.5 - 0.5 * cos(2 * PI * i / n);
}
void window_blackman_harris(double *w, int n) {
    for (int i = 0; i < n; i++) {
        double x = 2 * PI * i / n;
        w[i] = 0.35875 - 0.48829 * cos(x) + 0.14128 * cos(2 * x) - 0.01168 * cos(3 * x);
    }
}
