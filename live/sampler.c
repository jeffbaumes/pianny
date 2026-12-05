/* sampler.c - see sampler.h */
#include "sampler.h"
#include "../src/audioio.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int16_t *d; size_t n; double sr; size_t lead; float unit; char name[160]; } Sample;   /* stereo interleaved, stored at unit / 32767 per step (scaled to its own peak: a quiet file keeps its resolution); lead: frames of silence before it sounds */
typedef struct { int sample, lo, hi, pk, lovel, hivel; double gain, tune; } Region;
typedef struct { const Region *r; const Sample *s; double pos, step; float g, env, k; int note, state; long age; } Voice;
enum { FREE, HELD, SUSTAINED, RELEASING };
#define NV 96

struct Sampler {
    Sample *smp; int ns; Region *reg; int nr;
    Voice v[NV]; long clock;
    double sr, sustain, norm;
    int exact;                            /* reference recordings: each file on its own key, played as recorded to its end (no pitch shift, no velocity
                                             scaling, key up and pedal ignored), one gain for the whole set (#!norm_db) */
    float k_damp, k_free, k_restrike;     /* per-sample envelope factors: damper landing, undamped top strings, restruck key */
};

static const Region *find(const Sampler *s, int note, int vel) {
    const Region *best = NULL;
    for (int i = 0; i < s->nr; i++) {
        const Region *r = &s->reg[i];
        if (note >= r->lo && note <= r->hi && vel >= r->lovel && vel <= r->hivel) return r;
        if (note >= r->lo && note <= r->hi && (!best || abs(vel - (r->lovel + r->hivel) / 2) < abs(vel - (best->lovel + best->hivel) / 2))) best = r;
    }
    return best;
}

Sampler *sampler_load(const char *dir, double out_sr, double target_rms_db, char *title, size_t title_n) {
    char path[1024]; snprintf(path, sizeof path, "%s/manifest.txt", dir);
    FILE *f = fopen(path, "r"); if (!f) return NULL;
    Sampler *s = calloc(1, sizeof *s); s->sr = out_sr; s->norm = 1;
    char line[512]; int cap_r = 64, cap_s = 64;
    s->reg = malloc(sizeof(Region) * cap_r); s->smp = calloc(cap_s, sizeof(Sample));
    if (title && title_n) title[0] = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "#!exact", 7)) { s->exact = 1; continue; }
        if (!strncmp(line, "#!norm_db", 9)) { s->norm = pow(10.0, atof(line + 9) / 20.0); target_rms_db = 0; continue; }
        if (line[0] == '#') { if (title && title_n && !title[0]) { snprintf(title, title_n, "%s", line + 2); title[strcspn(title, "\n")] = 0; } continue; }
        char file[160]; Region r;
        if (sscanf(line, "%159s %d %d %d %d %d %lf %lf", file, &r.lo, &r.hi, &r.pk, &r.lovel, &r.hivel, &r.gain, &r.tune) != 8) continue;
        int si = -1; for (int i = 0; i < s->ns; i++) if (!strcmp(s->smp[i].name, file)) { si = i; break; }
        if (si < 0) {
            Audio a; snprintf(path, sizeof path, "%s/%s", dir, file);
            if (audio_read(path, &a)) { fprintf(stderr, "sampler: cannot read %s\n", path); continue; }
            if (s->ns == cap_s) { cap_s *= 2; s->smp = realloc(s->smp, sizeof(Sample) * cap_s); }
            Sample *m = &s->smp[s->ns]; memset(m, 0, sizeof *m); snprintf(m->name, sizeof m->name, "%s", file);
            m->n = a.nframes; m->sr = a.sr; m->d = malloc(sizeof(int16_t) * 2 * (a.nframes + 4));
            float apk = 1e-9f; for (size_t i = 0; i < a.nframes * a.nch; i++) if (fabsf(a.data[i]) > apk) apk = fabsf(a.data[i]);
            m->unit = apk;
            for (size_t i = 0; i < a.nframes; i++) for (int c = 0; c < 2; c++) {
                float x = a.data[i * a.nch + (a.nch > 1 ? c : 0)] / apk * 32767.0f;
                m->d[2 * i + c] = (int16_t)(x > 32767 ? 32767 : x < -32768 ? -32768 : x);
            }
            memset(m->d + 2 * a.nframes, 0, sizeof(int16_t) * 8);
            {   int pk = 1; for (size_t i = 0; i < 2 * a.nframes; i++) if (abs(m->d[i]) > pk) pk = abs(m->d[i]);
                size_t on = 0; while (on < a.nframes && abs(m->d[2 * on]) < pk / 300 && abs(m->d[2 * on + 1]) < pk / 300) on++;   /* -50 dB re peak */
                size_t back = (size_t)(0.005 * a.sr); m->lead = on > back ? on - back : 0; }
            audio_free(&a); si = s->ns++;
        }
        r.sample = si; r.gain = pow(10.0, r.gain / 20.0);
        if (s->nr == cap_r) { cap_r *= 2; s->reg = realloc(s->reg, sizeof(Region) * cap_r); }
        s->reg[s->nr++] = r;
    }
    fclose(f);
    if (!s->nr) { sampler_destroy(s); return NULL; }
    s->k_damp = (float)exp(-1.0 / (0.10 * out_sr)); s->k_free = (float)exp(-1.0 / (1.5 * out_sr)); s->k_restrike = (float)exp(-1.0 / (0.03 * out_sr));
    if (target_rms_db != 0) {        /* match the level: C4 at velocity 80, first second */
        const Region *r = find(s, 60, 80);
        if (r) {
            const Sample *m = &s->smp[r->sample]; size_t n = m->n < (size_t)m->sr ? m->n : (size_t)m->sr; double e = 0;
            for (size_t i = 0; i < 2 * n; i++) e += (double)m->d[i] * m->d[i];
            double rms = sqrt(e / (2.0 * n + 1)) / 32767.0 * m->unit * r->gain * pow(80.0 / (0.5 * (r->lovel + r->hivel)), 0.8);
            if (rms > 0) s->norm = pow(10.0, target_rms_db / 20.0) / rms;
        }
    }
    return s;
}

void sampler_destroy(Sampler *s) {
    if (!s) return;
    for (int i = 0; i < s->ns; i++) free(s->smp[i].d);
    free(s->smp); free(s->reg); free(s);
}
size_t sampler_bytes(const Sampler *s) { size_t b = 0; for (int i = 0; i < s->ns; i++) b += s->smp[i].n * 4; return b; }

static void release(Sampler *s, Voice *v, float k) { v->state = RELEASING; if (k < v->k || v->k == 0) v->k = k; }

void sampler_note_on(Sampler *s, int note, int vel) {
    const Region *r = find(s, note, vel); if (!r) return;
    for (int i = 0; i < NV; i++) if (s->v[i].state != FREE && s->v[i].note == note) release(s, &s->v[i], s->k_restrike);   /* one voice per key */
    Voice *v = NULL;
    for (int i = 0; i < NV && !v; i++) if (s->v[i].state == FREE) v = &s->v[i];
    if (!v) {                        /* steal: the quietest releasing voice, else the oldest */
        for (int i = 0; i < NV; i++) if (s->v[i].state == RELEASING && (!v || s->v[i].env < v->env)) v = &s->v[i];
        if (!v) for (int i = 0; i < NV; i++) if (!v || s->v[i].age < v->age) v = &s->v[i];
    }
    const Sample *m = &s->smp[r->sample];
    if (s->exact) { *v = (Voice){r, m, (double)m->lead, m->sr / s->sr, (float)(s->norm * r->gain * m->unit), 1, 0, note, HELD, ++s->clock}; return; }
    *v = (Voice){r, m, 0, pow(2.0, (note - r->pk) / 12.0 + r->tune / 1200.0) * m->sr / s->sr,
                 (float)(s->norm * r->gain * m->unit * pow(vel / (0.5 * (r->lovel + r->hivel)), 0.8)), 1, 0, note, HELD, ++s->clock};
}
void sampler_note_off(Sampler *s, int note) {
    if (s->exact) return;
    for (int i = 0; i < NV; i++) {
        Voice *v = &s->v[i]; if (v->note != note || v->state != HELD) continue;
        if (s->sustain >= 0.5) v->state = SUSTAINED; else release(s, v, note > 88 ? s->k_free : s->k_damp);   /* no dampers above E6 */
    }
}
void sampler_pedal(Sampler *s, double x) {
    s->sustain = x; if (s->exact) return;
    if (x < 0.5) for (int i = 0; i < NV; i++) if (s->v[i].state == SUSTAINED) release(s, &s->v[i], s->v[i].note > 88 ? s->k_free : s->k_damp);
}
void sampler_all_off(Sampler *s) { for (int i = 0; i < NV; i++) if (s->v[i].state != FREE) release(s, &s->v[i], s->k_damp); }

void sampler_render(Sampler *s, float *L, float *R, int n) {
    memset(L, 0, sizeof(float) * n); memset(R, 0, sizeof(float) * n);
    for (int i = 0; i < NV; i++) {
        Voice *v = &s->v[i]; if (v->state == FREE) continue;
        const int16_t *d = v->s->d; const double end = (double)v->s->n - 3, fade = s->exact ? 1.0 : 0.25 * v->s->sr;   /* the cut end fades out (not a recording played as is) */
        double pos = v->pos; float env = v->env; const float k = v->state == RELEASING ? v->k : 1.0f, g = v->g * (1.0f / 32767.0f);
        int j = 0;
        for (; j < n && pos < end; j++) {
            size_t p = (size_t)pos; float t = (float)(pos - p);
            const int16_t *q = d + 2 * (p ? p - 1 : 0);
            float a = env * g * (end - pos < fade ? (float)((end - pos) / fade) : 1.0f);
            for (int c = 0; c < 2; c++) {        /* Catmull-Rom */
                float y0 = q[c], y1 = q[2 + c], y2 = q[4 + c], y3 = q[6 + c];
                float y = y1 + 0.5f * t * (y2 - y0 + t * (2 * y0 - 5 * y1 + 4 * y2 - y3 + t * (3 * (y1 - y2) + y3 - y0)));
                (c ? R : L)[j] += a * y;
            }
            pos += v->step; env *= k;
        }
        v->pos = pos; v->env = env;
        if (pos >= end || (env < 1e-4f && !(s->exact && v->state == HELD))) v->state = FREE;
    }
}
