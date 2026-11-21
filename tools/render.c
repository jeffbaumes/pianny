/* render - offline renderer for the physical piano.
 *   render [-o out.wav] [-r rate] [-mono] [-p name=value]... [-bits 16|24|32] note <midi> <vel> <hold_s> [total_s]
 *   render [-o out.wav] ... score.txt
 *   render -params                      (list all physical parameters)
 *   render -describe <midi>
 * score lines:  <t> on <note> <vel> | <t> off <note> | <t> ped sustain|sost|una <0..1> | <t> hold <note> | <t> release <note> | <t> end
 */
#include "../src/piano.h"
#include "../src/audioio.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct { double t; int type; int a; double b; } Ev;   /* type 0 on, 1 off, 2 pedal, 3 silent hold, 4 silent release */
static int cmp_ev(const void *x, const void *y) { double a = ((const Ev *)x)->t, b = ((const Ev *)y)->t; return (a > b) - (a < b); }

int main(int argc, char **argv) {
    PianoParams pp; piano_params_default(&pp);
    const char *out = "out.wav"; int sr = 44100, bits = 24; int i = 1;
    int describe = 0, verbose = 0, mono = 0; FILE *trace = NULL, *btrace = NULL; int bnote = 0;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!strcmp(argv[i], "-r")) sr = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-bits")) bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v")) verbose = 1;
        else if (!strcmp(argv[i], "-mono")) mono = 1;
        else if (!strcmp(argv[i], "-bridge")) { btrace = fopen(argv[i + 2], "wb"); bnote = atoi(argv[i + 1]); i += 2; }
        else if (!strcmp(argv[i], "-airtrace")) { extern void piano_trace_air(FILE *); piano_trace_air(fopen(argv[++i], "wb")); }
        else if (!strcmp(argv[i], "-trace")) { trace = fopen(argv[++i], "w"); }
        else if (!strcmp(argv[i], "-params")) { piano_params_print(&pp); return 0; }
        else if (!strcmp(argv[i], "-describe")) { describe = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-p")) {
            char *kv = argv[++i], *eq = strchr(kv, '=');
            if (!eq) { fprintf(stderr, "bad -p %s\n", kv); return 1; }
            *eq = 0; if (piano_params_set(&pp, kv, atof(eq + 1))) { fprintf(stderr, "unknown parameter %s\n", kv); return 1; }
        } else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    clock_t c0 = clock();
    Piano *P = piano_create(sr, &pp);
    if (trace) piano_trace_hammer(trace);
    if (btrace) piano_trace_bridge(btrace, bnote);
    if (verbose) fprintf(stderr, "built piano in %.2fs\n", (double)(clock() - c0) / CLOCKS_PER_SEC);
    if (describe) { piano_describe_note(P, describe); return 0; }
    if (i >= argc) { fprintf(stderr, "need 'note <midi> <vel> <hold> [total]' or a score file\n"); return 1; }
    Ev *ev = malloc(sizeof(Ev) * 100000); int ne = 0; double total = 0;
    if (!strcmp(argv[i], "note")) {
        int m = atoi(argv[i + 1]), v = atoi(argv[i + 2]); double hold = atof(argv[i + 3]);
        total = argc > i + 4 ? atof(argv[i + 4]) : hold + 6;
        ev[ne++] = (Ev){0.0, 0, m, v}; ev[ne++] = (Ev){hold, 1, m, 0};
    } else {
        FILE *f = fopen(argv[i], "r"); if (!f) { perror(argv[i]); return 1; }
        char line[256], w1[32], w2[32];
        while (fgets(line, sizeof line, f)) {
            double t; int a, b; double val;
            if (line[0] == '#') continue;
            if (sscanf(line, "%lf on %d %d", &t, &a, &b) == 3) ev[ne++] = (Ev){t, 0, a, b};
            else if (sscanf(line, "%lf off %d", &t, &a) == 2) ev[ne++] = (Ev){t, 1, a, 0};
            else if (sscanf(line, "%lf hold %d", &t, &a) == 2) ev[ne++] = (Ev){t, 3, a, 0};
            else if (sscanf(line, "%lf release %d", &t, &a) == 2) ev[ne++] = (Ev){t, 4, a, 0};
            else if (sscanf(line, "%lf ped %31s %lf", &t, w2, &val) == 3) ev[ne++] = (Ev){t, 2, !strcmp(w2, "sustain") ? 0 : !strcmp(w2, "sost") ? 1 : 2, val};
            else if (sscanf(line, "%lf %31s", &t, w1) == 2 && !strcmp(w1, "end")) total = t;
        }
        fclose(f);
        if (total <= 0) { for (int k = 0; k < ne; k++) if (ev[k].t > total) total = ev[k].t; total += 5; }
    }
    qsort(ev, ne, sizeof(Ev), cmp_ev);
    const size_t lat = (size_t)piano_latency(P);          /* render that much longer and drop the start, so the sound stays aligned with the events */
    size_t N = (size_t)(total * sr) + lat;
    float *L = calloc(N, sizeof(float)), *R = calloc(N, sizeof(float)), *buf = malloc(sizeof(float) * 2 * N);
    size_t pos = 0; int k = 0;
    c0 = clock();
    while (pos < N) {
        size_t next = N;
        if (k < ne) { size_t e = (size_t)(ev[k].t * sr + 0.5); next = e < pos ? pos : (e > N ? N : e); }
        if (next > pos) { piano_render(P, L + pos, R + pos, (int)(next - pos)); pos = next; }
        while (k < ne && (size_t)(ev[k].t * sr + 0.5) <= pos) {
            if (ev[k].type == 0) piano_note_on(P, ev[k].a, (int)ev[k].b);
            else if (ev[k].type == 1) piano_note_off(P, ev[k].a);
            else if (ev[k].type == 3) piano_key_hold(P, ev[k].a, 1);
            else if (ev[k].type == 4) piano_key_hold(P, ev[k].a, 0);
            else piano_pedal(P, ev[k].a, ev[k].b);
            k++;
        }
    }
    double el = (double)(clock() - c0) / CLOCKS_PER_SEC, pk = 0, e2 = 0;
    if (lat) { N -= lat; memmove(L, L + lat, sizeof(float) * N); memmove(R, R + lat, sizeof(float) * N); }
    for (size_t j = 0; j < N; j++) { buf[2 * j] = L[j]; buf[2 * j + 1] = R[j]; double a = fabs(L[j]); if (a > pk) pk = a; e2 += (double)L[j] * L[j]; }
    if (mono) { for (size_t j = 0; j < N; j++) buf[j] = 0.5f * (L[j] + R[j]); audio_write_wav(out, buf, N, 1, sr, bits); }
    else audio_write_wav(out, buf, N, 2, sr, bits);
    fprintf(stderr, "%s: %.1fs audio rendered in %.2fs (%.1fx realtime), peak %.1f dBFS, rms %.1f dBFS\n", out, total, el, total / el, 20 * log10(pk + 1e-12), 10 * log10(e2 / N + 1e-30));
    { extern void piano_profile_print(void); piano_profile_print(); }
    if (verbose) { int lite; long modes; int full = piano_sim_counts(P, &lite, &modes); fprintf(stderr, "at end: %d full, %d lite notes, %ld string modes\n", full, lite, modes); }
    if (btrace) fclose(btrace);
    piano_destroy(P);
    return 0;
}
