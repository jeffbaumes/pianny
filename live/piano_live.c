/* piano_live - real-time standalone virtual instrument (macOS, plain C).
 *
 *   piano_live [-r rate] [-b frames] [-p name=value]... [-g master_db] [--demo] [--bench seconds] [--list-midi]
 *   -b N asks the audio device for an N-frame buffer (default 512: ~10 ms; use 1024 if you hear glitches)
 *
 * Input : any CoreMIDI source (notes, velocity, CC64 sustain / CC66 sostenuto / CC67 una corda, CC123 all-notes-off)
 *         and the computer keyboard (asdfghjkl;  = white keys, w e t y u o p = black keys).
 * Output: CoreAudio default output through an AudioUnit render callback.
 *
 * Keyboard:  z/x octave down/up   c/v velocity down/up   space sustain   1 una corda   2 sostenuto   q quit
 * (a terminal gives key presses only, so notes release after the gate time; use a MIDI keyboard for real playing)
 */
#include "audio.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <termios.h>
#include <unistd.h>

/* -------------------------------------------------------------- keyboard */
static struct termios g_old;
static void tty_restore(void) { tcsetattr(0, TCSANOW, &g_old); }
static void tty_raw(void) {
    tcgetattr(0, &g_old); atexit(tty_restore);
    struct termios t = g_old; t.c_lflag &= ~(ICANON | ECHO); t.c_cc[VMIN] = 0; t.c_cc[VTIME] = 0; tcsetattr(0, TCSANOW, &t);
}
static int key_note(int c) {
    static const char *map = "awsedftgyhujkolp;";
    const char *p = strchr(map, c);
    return (p && c) ? (int)(p - map) : -1;
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static void demo(LiveAudio *e) {
    /* A slow progression with pedal: C - Am - F - G7 - C, arpeggiated bass then chord, to hear pedalling & sympathetic resonance. */
    static const int chords[5][5] = {{48, 60, 64, 67, 72}, {45, 57, 60, 64, 69}, {41, 57, 60, 65, 69}, {43, 55, 59, 62, 65}, {36, 48, 60, 64, 67}};
    printf("demo: C Am F G7 C with sustain pedal changes. Ctrl-C to stop.\n");
    for (int c = 0; c < 5; c++) {
        live_send(e, LIVE_PEDAL, 0, 1.0);
        for (int k = 0; k < 5; k++) { live_send(e, LIVE_ON, chords[c][k], 55 + 8 * k + (k == 4 ? 12 : 0)); usleep(180000); }
        usleep(1500000);
        for (int k = 0; k < 5; k++) live_send(e, LIVE_OFF, chords[c][k], 0);
        usleep(500000);
        live_send(e, LIVE_PEDAL, 0, 0.0);
        usleep(300000);
    }
    usleep(3000000);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    PianoParams pp; piano_params_default(&pp);
    pp.os = 0.5;                       /* real-time default: physics at half the output rate (everything simulated is < 9 kHz) */
    double sr = 48000, master_db = 0; int do_demo = 0; double bench = 0; int buffer_frames = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-r")) sr = atof(argv[++i]);
        else if (!strcmp(argv[i], "-g")) master_db = atof(argv[++i]);
        else if (!strcmp(argv[i], "-b")) buffer_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--demo")) do_demo = 1;
        else if (!strcmp(argv[i], "--bench")) bench = atof(argv[++i]);
        else if (!strcmp(argv[i], "--list-midi")) { live_midi_list(); return 0; }
        else if (!strcmp(argv[i], "-p")) {
            char *kv = argv[++i], *eq = strchr(kv, '=');
            if (!eq) return 1;
            *eq = 0; if (piano_params_set(&pp, kv, atof(eq + 1))) { fprintf(stderr, "unknown parameter %s\n", kv); return 1; }
        } else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    if (pp.os > 1.5 && bench == 0) { /* real time default: single-rate physics unless the user insists */ }
    Piano *piano = piano_create(sr, &pp);

    if (bench > 0) {   /* offline load test: dense playing with pedal, no audio device */
        float bufL[512], bufR[512];
        double t0 = now_s(); long N = (long)(bench * sr); long done = 0; int note = 40; double sf = 0, sl = 0, sm = 0; int ns = 0;
        piano_pedal(piano, 0, 1.0);
        while (done < N) {
            if ((done / 2000) != ((done + 512) / 2000)) { piano_note_on(piano, note, 60 + (note * 7) % 60); note = 36 + (note * 5 + 7) % 60; }
            piano_render(piano, bufL, bufR, 512); done += 512;
            if ((done / 512) % 40 == 0) { int lite; long modes; int full = piano_sim_counts(piano, &lite, &modes); sf += full; sl += lite; sm += modes; ns++; }
        }
        double el = now_s() - t0; extern void piano_profile_print(void); piano_profile_print();
        printf("bench: %.1f s of dense pedalled playing rendered in %.2f s -> %.2fx realtime (CPU load %.0f%%); avg %.0f full notes, %.0f lite notes, %.0f string modes\n", bench, el, bench / el, 100 * el / bench, sf / (ns ? ns : 1), sl / (ns ? ns : 1), sm / (ns ? ns : 1));
        return 0;
    }

    LiveAudio *e = live_audio_start(piano, sr, buffer_frames, master_db);
    if (!e) { fprintf(stderr, "cannot start audio output\n"); return 1; }
    int nmidi = live_midi_start(e);
    printf("piano_live: %.0f Hz, buffer %d frames, physics %s, %d MIDI source(s). Play a MIDI keyboard or use the computer keyboard (q quits).\n", sr, live_buffer_frames(e), pp.os > 1.5 ? "2x oversampled" : pp.os < 0.75 ? "0.5x (22 kHz)" : "1x", nmidi);

    double cb_total = 0, cb_s = 0, worst = 0, budget = 0; long cbs = 0;   /* whole-session totals for the summary */
    if (do_demo) { demo(e); goto out; }
    tty_raw();
    int octave = 4, vel = 80, sustain = 0, una = 0, sost = 0; double gate = 0.8;
    double off_at[128] = {0}; int held[128] = {0};
    double last_print = 0;
    for (;;) {
        unsigned char c;
        while (read(0, &c, 1) == 1) {
            if (c == 'q') goto out;
            int k = key_note(c);
            if (k >= 0) {
                int note = 12 * (octave + 1) + k; if (note > 127) continue;
                if (held[note]) live_send(e, LIVE_OFF, note, 0);
                live_send(e, LIVE_ON, note, vel); held[note] = 1; off_at[note] = now_s() + gate;
            }
            else if (c == 'z') { if (octave > 0) octave--; } else if (c == 'x') { if (octave < 7) octave++; }
            else if (c == 'c') { vel = vel > 12 ? vel - 12 : 1; } else if (c == 'v') { vel = vel < 115 ? vel + 12 : 127; }
            else if (c == ' ') { sustain = !sustain; live_send(e, LIVE_PEDAL, 0, (double)sustain); }
            else if (c == '1') { una = !una; live_send(e, LIVE_PEDAL, 2, (double)una); }
            else if (c == '2') { sost = !sost; live_send(e, LIVE_PEDAL, 1, (double)sost); }
        }
        double t = now_s();
        for (int n = 0; n < 128; n++) if (held[n] && t >= off_at[n]) { live_send(e, LIVE_OFF, n, 0); held[n] = 0; }
        if (t - last_print > 0.25) {
            last_print = t;
            LiveStats st; live_stats(e, &st);
            cb_total += st.load * st.budget_ms * st.callbacks; cb_s += st.budget_ms * st.callbacks; cbs += st.callbacks; if (st.worst_ms > worst) worst = st.worst_ms; if (st.budget_ms > 0) budget = st.budget_ms;
            printf("\r oct %d vel %3d %s%s%s | out %4.1f dBFS | cpu %3.0f%% (worst cb %.1f ms of %.1f) ", octave, vel, sustain ? "SUSTAIN " : "", una ? "UNA " : "", sost ? "SOST " : "",
                   20 * log10(st.peak + 1e-6), 100 * st.load, st.worst_ms, st.budget_ms);
            fflush(stdout);
        }
        usleep(4000);
    }
out:
    live_audio_stop(e);
    if (cbs) printf("\naudio: %ld callbacks, %.1f s rendered, mean load %.1f%% of the %.2f ms budget, worst callback %.2f ms\n", cbs, cb_s * 1e-3, 100.0 * cb_total / cb_s, budget, worst);
    printf("\n");
    return 0;
}
