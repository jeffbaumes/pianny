/* piano_kbd - play the piano from the computer keyboard in a window (macOS; C, GLFW + WebGPU via wgpu-native, CoreAudio).
 *
 *   piano_kbd [-r rate] [-b frames] [-g master_db] [-p name=value]... [--demo] [--shot file.png]
 *
 * Keys:  a s d f g h j k l ; '  white keys (C D E F G A B C D E F)    w e t y u o p  black keys
 *        space  sustain pedal (held)     1 .. 9, 0  velocity (pp .. ff)     z / x  octave down / up     esc  quit
 *        mouse: click or drag across the keys.  MIDI keyboards are connected too and their keys are shown.
 *
 * Sound panel: a plan of the piano in its room - drag the microphone pair anywhere - and sliders for the microphones' height and spacing,
 * the lid, the room, the hammer felt and the size of the soundboard.  Listening-position changes are computed on a worker thread (the
 * board's radiation to the new position, ~0.3 s) and crossfaded in while notes ring; the felt applies from the next strike; a new board
 * size rebuilds the instrument (~1 s, sounding notes are cut).  Nothing here touches the 3D air model's precomputed cache.
 * Spectrum strip: the output's spectrum (8192-point FFT, log frequency, 30 updates a second while anything sounds) with the usual
 * peak-hold marks that hang for a moment and then fall.
 * Instrument list (tab cycles): the physical model or one of the recorded pianos fetched by tools/fetch_soundfonts.py into refs/sf/,
 * level-matched, for comparison.  The sound panel shapes the model only.
 *
 * Sound is rendered in the CoreAudio callback (see audio.c); keys are sent from the GLFW callbacks the moment they arrive, not at the
 * next frame.  The window only redraws when something changes (a key, the pedal, a meter moving), so the UI costs next to nothing
 * while the physics runs.  --demo plays a short pedalled arpeggio at start (a sound check).  --shot renders one frame of the UI to a PNG
 * without a window or audio (for checking the layout).
 */
#include "audio.h"
#include "../src/pngw.h"
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#include <dirent.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kbd_wgsl.h"
#include "../src/fft.h"   /* generated: unsigned char kbd_wgsl[]; unsigned int kbd_wgsl_len; */

#define LO 21            /* A0 */
#define HI 108           /* C8 */
#define MAXR 16384       /* rectangles per frame */

typedef struct { float x, y, w, h; uint32_t c; } Quad;

static struct {
    /* gpu */
    WGPUInstance ginst; WGPUAdapter adapter; WGPUDevice dev; WGPUQueue q; WGPUSurface surf;
    WGPUTextureFormat fmt; int srgb;
    WGPUBuffer ubo, vbo; WGPUBindGroup bg; WGPURenderPipeline pipe;
    /* window */
    GLFWwindow *win; int fw, fh; float scale;
    /* state */
    LiveAudio *audio;
    unsigned char local_down[128];   /* key display without audio (--shot) */
    int octave, vel_level, sustain;
    int key_note[GLFW_KEY_LAST + 1]; /* note started by each computer key (-1: none), so a release after an octave change ends the right note */
    int mouse_note;
    double cpu, cpu_worst, budget, out_db, worst_frac; int midi_n;
    Quad r[MAXR]; int nr;
    int dirty;
    /* sound panel (what the worker thread applies) */
    double mic_x, mic_y, mic_z, mic_w;   /* centre of the microphone pair (board coordinates: x bass -> treble, y front -> back, m), height above the board, spacing */
    double lid, room, walls, hammer, size; /* lid angle (degrees; < 5: no lid), room size (x the 12 x 9 x 5 m room; < ROOM_MIN: none), wall absorption
                                            coefficient (mean over the bands), felt stiffness, soundboard size */
    double bright, frame, damp;          /* felt curve (-hammer_p_shift), give of the strings' frame end (x calibrated: its loss and its knock), strings' own losses */
    int drag;                            /* what the mouse is dragging: -1 nothing, 0 the microphones, 1 + i slider i */
    volatile int busy;                   /* the worker is computing */
    int inst, ninst;                     /* instrument: 0 the physical model, 1.. recorded (refs/sf/<name>) */
    char inst_name[12][24], inst_dir[12][512], inst_title[160];
} U = {.octave = 4, .vel_level = 6, .mouse_note = -1, .out_db = -90, .drag = -1};
static PianoParams P0;                   /* the instrument as started (command line) */
static double SR = 48000;

typedef struct { const char *label; double *v, lo, hi; int kind, which; } Slider;   /* kind: 0 listening position, 1 voicing (live, piano_set_voicing 'which'), 2 rebuild */
static Slider SL[] = {
    {"MIC HEIGHT", &U.mic_z, 0.1, 2.5, 0, 0}, {"MIC SPACING", &U.mic_w, 0.0, 2.0, 0, 0}, {"LID", &U.lid, 0, 50, 0, 0},
    {"ROOM SIZE", &U.room, 0.4, 2.0, 0, 0}, {"WALLS", &U.walls, 0.05, 0.6, 0, 0}, {"BOARD SIZE", &U.size, 0.8, 1.2, 2, 0},
    {"STRING LOSS", &U.damp, 0.2, 1.5, 2, 0}, {"FRAME GIVE", &U.frame, 0, 3, 2, 0},
    {"FELT STIFFNESS", &U.hammer, 0.3, 2.5, 1, PIANO_FELT_STIFFNESS}, {"FELT BRIGHTNESS", &U.bright, -0.5, 1.2, 1, PIANO_FELT_CURVE},
};
#define NSL (int)(sizeof SL / sizeof SL[0])
#define ROOM_MIN 0.5                     /* ROOM SIZE below this: no room */
static void slider_text(int i, char *b, size_t n) {
    double v = *SL[i].v;
    switch (i) {
    case 0: snprintf(b, n, "%.2f M", v); break;
    case 1: snprintf(b, n, "%.2f M", v); break;
    case 2: if (v < 5) snprintf(b, n, "OFF"); else snprintf(b, n, "%.0f DEG", v); break;
    case 3: if (v < ROOM_MIN) snprintf(b, n, "OFF"); else snprintf(b, n, "%.0fX%.0fX%.0f M", P0.room_lx * v, P0.room_ly * v, P0.room_lz * v); break;
    case 4: { const char *t = v < 0.12 ? "HARD " : v > 0.35 ? "SOFT " : ""; snprintf(b, n, "%s%.2f", t, v); } break;
    case 8: { const char *t = v < 0.8 ? "SOFT " : v > 1.25 ? "HARD " : ""; snprintf(b, n, "%s%.2f", t, v); } break;
    case 9: { const char *t = v < -0.05 ? "DARK " : v > 0.45 ? "BRIGHT " : ""; snprintf(b, n, "%s%+.2f", t, v); } break;
    default: snprintf(b, n, "%.0f%%", 100 * v);
    }
}

static const int VEL[10] = {16, 28, 40, 52, 64, 76, 88, 100, 112, 127};   /* number keys 1..9, 0 */

/* computer keys -> semitones above C of the current octave */
static const struct { int key; int semi; char label; } KEYMAP[] = {
    {GLFW_KEY_A, 0, 'A'}, {GLFW_KEY_W, 1, 'W'}, {GLFW_KEY_S, 2, 'S'}, {GLFW_KEY_E, 3, 'E'}, {GLFW_KEY_D, 4, 'D'}, {GLFW_KEY_F, 5, 'F'},
    {GLFW_KEY_T, 6, 'T'}, {GLFW_KEY_G, 7, 'G'}, {GLFW_KEY_Y, 8, 'Y'}, {GLFW_KEY_H, 9, 'H'}, {GLFW_KEY_U, 10, 'U'}, {GLFW_KEY_J, 11, 'J'},
    {GLFW_KEY_K, 12, 'K'}, {GLFW_KEY_O, 13, 'O'}, {GLFW_KEY_L, 14, 'L'}, {GLFW_KEY_P, 15, 'P'}, {GLFW_KEY_SEMICOLON, 16, ';'},
    {GLFW_KEY_APOSTROPHE, 17, '\''},
};
#define NKEYMAP (int)(sizeof KEYMAP / sizeof KEYMAP[0])

static int base_note(void) { return 12 * (U.octave + 1); }
static int is_black(int n) { int m = n % 12; return m == 1 || m == 3 || m == 6 || m == 8 || m == 10; }
static int key_down(int n) { return U.audio ? live_key_down(U.audio, n) : U.local_down[n]; }

static void note_on(int n) {
    if (n < LO || n > HI) return;
    if (U.audio) { if (live_key_down(U.audio, n)) live_send(U.audio, LIVE_OFF, n, 0); live_send(U.audio, LIVE_ON, n, VEL[U.vel_level]); }
    else U.local_down[n] = 1;
    U.dirty = 1;
}
static void note_off(int n) {
    if (n < LO || n > HI) return;
    if (U.audio) live_send(U.audio, LIVE_OFF, n, 0); else U.local_down[n] = 0;
    U.dirty = 1;
}
static void set_sustain(int on) {
    if (on == U.sustain) return;
    U.sustain = on; if (U.audio) live_send(U.audio, LIVE_PEDAL, 0, on);
    U.dirty = 1;
}
static void release_all(void) {        /* focus lost: the key-up events will never arrive */
    for (int k = 0; k <= GLFW_KEY_LAST; k++) if (U.key_note[k] >= 0) { note_off(U.key_note[k]); U.key_note[k] = -1; }
    if (U.mouse_note >= 0) { note_off(U.mouse_note); U.mouse_note = -1; }
    set_sustain(0);
}

/* ------------------------------------------------------------------ sound panel -> engine */
#define WALLS_DEFAULT 0.3                /* a furnished room: about the level of reverberation the app started with (old room level 0.6) */
static double walls_mean0(void) { double m = 0; for (int b = 0; b < 7; b++) m += (&P0.room_alpha0)[b]; return m / 7; }
static void sound_defaults(void) {
    U.mic_x = 0.5 * (P0.micl_x + P0.micr_x); U.mic_y = 0.5 * (P0.micl_y + P0.micr_y); U.mic_z = 0.5 * (P0.micl_z + P0.micr_z);
    U.mic_w = hypot(P0.micr_x - P0.micl_x, P0.micr_y - P0.micl_y);
    U.lid = P0.lid_on > 0.5 ? P0.lid_angle : 0; U.room = P0.room_enable > 0.5 ? 1.0 : 0.4; U.walls = WALLS_DEFAULT; U.hammer = P0.hammer_k_scale; U.size = 1;
    U.bright = 0.0 - P0.hammer_p_shift + 0.0; U.frame = 1; U.damp = 1;
}
/* the two microphones: a pair centred on (mic_x, mic_y), across the line to the middle of the board (left microphone on the left as seen from there) */
static void mic_pair(double bx, double by, double ml[2], double mr[2]) {
    double dx = bx - U.mic_x, dy = by - U.mic_y, d = hypot(dx, dy); if (d < 1e-6) { dx = 0; dy = 1; d = 1; }
    double px = -dy / d, py = dx / d;            /* perpendicular, pointing to the listener's left */
    ml[0] = U.mic_x + px * U.mic_w / 2; ml[1] = U.mic_y + py * U.mic_w / 2; mr[0] = U.mic_x - px * U.mic_w / 2; mr[1] = U.mic_y - py * U.mic_w / 2;
}
/* the part of the room the plan shows (and the microphones may go): around the piano, inside the walls, 1 m grid */
static void plan_area(double *x0, double *x1, double *y0, double *y1) {
    const double m = 0.2;
    const double k = U.room >= ROOM_MIN ? U.room : 1.0;   /* the room scales about its corner; the piano keeps its relative place in it */
    *x0 = fmax(-2.5, -P0.room_px * k + m); *x1 = fmin(4.0, (P0.room_lx - P0.room_px) * k - m); *y0 = fmax(-3.5, -P0.room_py * k + m); *y1 = fmin(2.5, (P0.room_ly - P0.room_py) * k - m);
}
/* the plan's frame: always the same area, so the panel does not change shape (the sliders sit to its right) while ROOM SIZE moves; the
   room's walls are drawn inside it */
#define VIEW_X0 (-2.5)
#define VIEW_X1 4.0
#define VIEW_Y0 (-3.5)
#define VIEW_Y1 2.5
static PianoParams sound_params(void) {      /* the instrument as started, with the panel's settings */
    PianoParams q = P0; const double s = U.size;
    q.board_a *= s; q.board_b *= s;
    q.tb_x0 *= s; q.tb_y0 *= s; q.tb_x1 *= s; q.tb_y1 *= s; q.bb_x0 *= s; q.bb_y0 *= s; q.bb_x1 *= s; q.bb_y1 *= s;
    double ml[2], mr[2]; mic_pair(0.5 * q.board_a, 0.5 * q.board_b, ml, mr);
    q.micl_x = ml[0]; q.micl_y = ml[1]; q.micr_x = mr[0]; q.micr_y = mr[1]; q.micl_z = q.micr_z = U.mic_z;
    q.lid_on = U.lid >= 5; q.lid_angle = U.lid >= 5 ? U.lid : P0.lid_angle;
    /* the room: its size and the absorption of its surfaces (the band shape of the calibrated room kept); its sound is as loud as physics makes it */
    q.room_enable = U.room >= ROOM_MIN; q.room_gain = 1.0;
    if (q.room_enable) {
        const double k = U.room, ws = U.walls / walls_mean0();
        q.room_lx = P0.room_lx * k; q.room_ly = P0.room_ly * k; q.room_lz = P0.room_lz * k; q.room_px = P0.room_px * k; q.room_py = P0.room_py * k;
        const double V = q.room_lx * q.room_ly * q.room_lz, S = 2 * (q.room_lx * q.room_ly + q.room_lx * q.room_lz + q.room_ly * q.room_lz);
        double t60 = 0;
        for (int b = 0; b < 7; b++) { double a = fmin(0.95, fmax(0.01, (&P0.room_alpha0)[b] * ws)); (&q.room_alpha0)[b] = a; t60 = fmax(t60, 0.161 * V / (-S * log(1 - a))); }
        q.room_len = fmin(8.0, fmax(0.8, 1.2 * t60));          /* the response runs until the reverberation has died (~ -70 dB; capped at 8 s: ~4 % CPU, ~2.5 s to build) */
        const double m = 0.15, zt = q.room_lz + q.air_floor_z - m;   /* the microphones stay inside a smaller room (board coordinates; the board is -air_floor_z up) */
        double *mx[2] = {&q.micl_x, &q.micr_x}, *my[2] = {&q.micl_y, &q.micr_y}, *mz[2] = {&q.micl_z, &q.micr_z};
        for (int c = 0; c < 2; c++) {
            *mx[c] = fmin(fmax(*mx[c], -q.room_px + m), q.room_lx - q.room_px - m); *my[c] = fmin(fmax(*my[c], -q.room_py + m), q.room_ly - q.room_py - m);
            *mz[c] = fmin(*mz[c], zt);
        }
    }
    q.hammer_k_scale = U.hammer; q.hammer_p_shift = -U.bright;
    q.loss_a1 = P0.loss_a1 * U.damp; q.loss_a2 = P0.loss_a2 * U.damp;
    /* the frame end of the strings (agraffes / capo bar) gives a little: the same give takes energy from the treble partials and passes the
       hammer's blow on to the frame as a knock, so one property scales both */
    q.frame_G0 = P0.frame_G0 * U.frame; q.knock_g = P0.knock_g * U.frame;
    q.out_gain = P0.out_gain;            /* no level compensation: the direct sound falls as 1 / distance, as it does */
    return q;
}

static struct { pthread_mutex_t mu; pthread_cond_t cv; PianoParams want; int gen, quit, inst; } WK = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};
static void sound_changed(void) {            /* UI thread: hand the panel's state to the worker (it coalesces: only the latest counts) */
    {   double x0, x1, y0, y1; plan_area(&x0, &x1, &y0, &y1);      /* a smaller room pulls the microphones in with its walls */
        U.mic_x = fmin(fmax(U.mic_x, x0), x1); U.mic_y = fmin(fmax(U.mic_y, y0), y1); }
    pthread_mutex_lock(&WK.mu); WK.want = sound_params(); WK.gen++; pthread_cond_signal(&WK.cv); pthread_mutex_unlock(&WK.mu);
    U.dirty = 1;
}
#define MODEL_C4_RMS_DB (-32.5)   /* the model's C4 at velocity 80 over its first second (app defaults, 48 kHz): recorded pianos are matched to it */
static void select_inst(int i) {             /* UI thread */
    if (i < 0 || i >= U.ninst) return;
    pthread_mutex_lock(&WK.mu); U.inst = WK.inst = i; WK.gen++; pthread_cond_signal(&WK.cv); pthread_mutex_unlock(&WK.mu);
    U.dirty = 1;
}
static void find_insts(const char *argv0) {  /* refs/sf/<name>/manifest.txt next to the binary's bin/ */
    snprintf(U.inst_name[0], sizeof U.inst_name[0], "PIANNY"); U.ninst = 1;
    char base[512]; snprintf(base, sizeof base, "%s", argv0); char *sl = strrchr(base, '/');
    if (sl) *sl = 0; else snprintf(base, sizeof base, ".");
    char dir[600]; snprintf(dir, sizeof dir, "%s/../refs/sf", base);
    DIR *d = opendir(dir); if (!d) return;
    struct dirent *e; char names[12][64]; int n = 0;
    while ((e = readdir(d)) && n < 11) {
        if (e->d_name[0] == '.') continue;
        char m[800]; snprintf(m, sizeof m, "%s/%s/manifest.txt", dir, e->d_name); FILE *f = fopen(m, "r");
        if (f) { fclose(f); snprintf(names[n++], 64, "%s", e->d_name); }
    }
    closedir(d);
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && strcmp(names[j], names[j - 1]) < 0; j--) { char t[64]; memcpy(t, names[j], 64); memcpy(names[j], names[j - 1], 64); memcpy(names[j - 1], t, 64); }
    for (int i = 0; i < n; i++) {
        snprintf(U.inst_dir[U.ninst], sizeof U.inst_dir[0], "%s/%s", dir, names[i]);
        snprintf(U.inst_name[U.ninst], sizeof U.inst_name[0], "%s", names[i]);
        for (char *c = U.inst_name[U.ninst]; *c; c++) if (*c >= 'a' && *c <= 'z') *c -= 32;
        U.ninst++;
    }
}
static void *worker(void *arg) {
    int seen = 0, inst_now = 0; PianoParams applied = WK.want, built = WK.want;   /* what the model has; what it was built with */
    for (;;) {
        pthread_mutex_lock(&WK.mu);
        while (WK.gen == seen && !WK.quit) pthread_cond_wait(&WK.cv, &WK.mu);
        if (WK.quit) { pthread_mutex_unlock(&WK.mu); break; }
        seen = WK.gen; PianoParams v = WK.want; int inst = WK.inst; pthread_mutex_unlock(&WK.mu);
        U.busy = 1; U.dirty = 1; glfwPostEmptyEvent();
        if (inst != inst_now) {                       /* another instrument: load it (only one recorded piano is kept in memory) */
            Sampler *smp = NULL; char title[160] = "";
            if (inst > 0) {
                double t0 = glfwGetTime();
                smp = sampler_load(U.inst_dir[inst], SR, MODEL_C4_RMS_DB, title, sizeof title);
                if (smp) printf("%s: %s, %.0f MB, loaded in %.1f s\n", U.inst_name[inst], title, sampler_bytes(smp) / 1048576.0, glfwGetTime() - t0);
                else fprintf(stderr, "cannot load %s\n", U.inst_dir[inst]);
            }
            sampler_destroy(live_set_sampler(U.audio, smp));
            snprintf(U.inst_title, sizeof U.inst_title, "%s", inst ? (smp ? title : "COULD NOT LOAD") : "PHYSICAL MODEL");
            inst_now = inst;
        }
        if (!memcmp(&v, &applied, sizeof v)) {        /* only the instrument changed */
            pthread_mutex_lock(&WK.mu); if (WK.gen == seen) U.busy = 0; pthread_mutex_unlock(&WK.mu); U.dirty = 1; glfwPostEmptyEvent(); continue;
        }
        applied = v;
        if (v.board_a != built.board_a || v.loss_a1 != built.loss_a1 || v.loss_a2 != built.loss_a2 || v.frame_G0 != built.frame_G0 || v.knock_g != built.knock_g) {
            Piano *np = piano_create(SR, &v);        /* a different instrument (board size, string damping): build it, then swap it in */
            piano_destroy(live_swap_piano(U.audio, np)); built = v;
        } else {
            Piano *P = live_piano(U.audio);
            while (piano_set_view(P, &v) == 1 && !WK.quit) { struct timespec ts = {0, 10000000}; nanosleep(&ts, NULL); }   /* the previous change is still fading in (the audio thread completes it even while a recorded piano plays) */
        }
        pthread_mutex_lock(&WK.mu); if (WK.gen == seen) U.busy = 0; pthread_mutex_unlock(&WK.mu);
        U.dirty = 1; glfwPostEmptyEvent();
    }
    return NULL;
}

/* ------------------------------------------------------------------ spectrum */
#define NFFT 8192
#define NCOL 160
#define SPEC_LO 20.0                 /* Hz, left edge */
#define SPEC_HI 20000.0
#define SPEC_FLOOR (-100.0)          /* dBFS, bottom of the strip */
#define SPEC_TOP (-10.0)
static struct { float cur[NCOL], peak[NCOL], hold[NCOL]; double last; int active; double win[NFFT], wsum; } SP;
static double spec_x(double f) { return log(f / SPEC_LO) / log(SPEC_HI / SPEC_LO); }   /* 0..1 across the strip */
static void spectrum_update(const float *x, double dt) {
    static double re[NFFT], im[NFFT];
    if (SP.wsum == 0) { window_hann(SP.win, NFFT); for (int i = 0; i < NFFT; i++) SP.wsum += SP.win[i]; for (int c = 0; c < NCOL; c++) SP.cur[c] = SP.peak[c] = (float)SPEC_FLOOR; }
    if (dt > 0.1) dt = 0.1;
    for (int i = 0; i < NFFT; i++) { re[i] = x[i] * SP.win[i]; im[i] = 0; }
    fft(re, im, NFFT, 0);
    const double bin = SR / NFFT, norm = 2.0 / SP.wsum;     /* a sine of amplitude A reads A at its bin */
    int active = 0;
    for (int c = 0; c < NCOL; c++) {
        double f0 = SPEC_LO * pow(SPEC_HI / SPEC_LO, (double)c / NCOL), f1 = SPEC_LO * pow(SPEC_HI / SPEC_LO, (c + 1.0) / NCOL), pw = 0;
        int b0 = (int)ceil(f0 / bin), b1 = (int)floor(f1 / bin);
        if (b1 >= NFFT / 2) b1 = NFFT / 2 - 1;
        if (b1 >= b0) for (int b = b0; b <= b1; b++) { double m = re[b] * re[b] + im[b] * im[b]; if (m > pw) pw = m; }   /* the strongest bin in the band */
        else {                                                   /* narrower than a bin (the bass): interpolate at the band's centre */
            double fb = sqrt(f0 * f1) / bin; int b = (int)fb; double u = fb - b;
            if (b + 1 < NFFT / 2) pw = (1 - u) * (re[b] * re[b] + im[b] * im[b]) + u * (re[b + 1] * re[b + 1] + im[b + 1] * im[b + 1]);
        }
        float db = (float)(10 * log10(pw * norm * norm + 1e-30)); if (db < SPEC_FLOOR) db = (float)SPEC_FLOOR;
        SP.cur[c] = db > SP.cur[c] ? db : fmaxf(db, SP.cur[c] - (float)(60 * dt));          /* bars: instant rise, fall 60 dB/s */
        if (db >= SP.peak[c]) { SP.peak[c] = db; SP.hold[c] = 0.8f; }                      /* peaks: hold 0.8 s, then fall faster and faster */
        else if ((SP.hold[c] -= (float)dt) < 0) SP.peak[c] = fmaxf((float)SPEC_FLOOR, SP.peak[c] - (float)(dt * (12 - 40 * SP.hold[c])));
        if (SP.peak[c] > SPEC_FLOOR + 0.5 || SP.cur[c] > SPEC_FLOOR + 0.5) active = 1;
    }
    SP.active = active;
}

/* ------------------------------------------------------------------ 5x7 font */
static const char *glyph(int c) {
    if (c >= 'a' && c <= 'z') c -= 32;
    switch (c) {
    case 'A': return ".###.#...##...#######...##...##...#"; case 'B': return "####.#...##...#####.#...##...#####.";
    case 'C': return ".###.#...##....#....#....#...#.###."; case 'D': return "####.#...##...##...##...##...#####.";
    case 'E': return "######....#....####.#....#....#####"; case 'F': return "######....#....####.#....#....#....";
    case 'G': return ".###.#...##....#.####...##...#.####"; case 'H': return "#...##...##...#######...##...##...#";
    case 'I': return ".###...#....#....#....#....#...###."; case 'J': return "..###....#....#....#....##...#.###.";
    case 'K': return "#...##..#.#.#..##...#.#..#..#.#...#"; case 'L': return "#....#....#....#....#....#....#####";
    case 'M': return "#...###.###.#.##.#.##...##...##...#"; case 'N': return "#...##...###..##.#.##..###...##...#";
    case 'O': return ".###.#...##...##...##...##...#.###."; case 'P': return "####.#...##...#####.#....#....#....";
    case 'Q': return ".###.#...##...##...##.#.##..#..##.#"; case 'R': return "####.#...##...#####.#.#..#..#.#...#";
    case 'S': return ".#####....#.....###.....#....#####."; case 'T': return "#####..#....#....#....#....#....#..";
    case 'U': return "#...##...##...##...##...##...#.###."; case 'V': return "#...##...##...##...##...#.#.#...#..";
    case 'W': return "#...##...##...##.#.##.#.##.#.#.#.#."; case 'X': return "#...##...#.#.#...#...#.#.#...##...#";
    case 'Y': return "#...##...#.#.#...#....#....#....#.."; case 'Z': return "#####....#...#...#...#...#....#####";
    case '0': return ".###.#...##..###.#.###..##...#.###."; case '1': return "..#...##....#....#....#....#...###.";
    case '2': return ".###.#...#....#...#...#...#...#####"; case '3': return "#####...#...#.....#.....##...#.###.";
    case '4': return "...#...##..#.#.#..#.#####...#....#."; case '5': return "######....####.....#....##...#.###.";
    case '6': return "..##..#...#....####.#...##...#.###."; case '7': return "#####....#...#...#...#....#....#...";
    case '8': return ".###.#...##...#.###.#...##...#.###."; case '9': return ".###.#...##...#.####....#...#..##..";
    case ';': return "......##...##........##....#...#...";  case '\'': return "..#....#...#.......................";
    case '%': return "##...##..#...#...#...#...#..##...##"; case '.': return "..........................##...##..";
    case '-': return "...............###.................";  case '/': return ".........#...#...#...#...#.........";
    case ':': return "......##...##.........##...##......";  case '+': return ".......#....#..#####..#....#.......";
    default: return NULL;
    }
}
static uint32_t rgb(uint32_t hex) { return ((hex >> 16) & 255) | (hex & 0xff00) | ((hex & 255) << 16) | 0xff000000u; }

static void rect(float x, float y, float w, float h, uint32_t c) { if (U.nr < MAXR && w > 0 && h > 0) U.r[U.nr++] = (Quad){x, y, w, h, c}; }
static float text_w(const char *s, float u) { return strlen(s) * 6 * u - u; }
static float text(float x, float y, float u, const char *s, uint32_t c) {     /* u = size of one font pixel; returns the advance */
    float x0 = x;
    for (; *s; s++, x += 6 * u) {
        const char *g = glyph((unsigned char)*s); if (!g) continue;
        for (int row = 0; row < 7; row++)
            for (int col = 0; col < 5;) {              /* one rectangle per run of lit pixels */
                if (g[row * 5 + col] != '#') { col++; continue; }
                int c1 = col; while (c1 < 5 && g[row * 5 + c1] == '#') c1++;
                rect(x + col * u, y + row * u, (c1 - col) * u, u, c);
                col = c1;
            }
    }
    return x - x0;
}

/* ------------------------------------------------------------------ layout */
typedef struct { float x, y, w, h; } Box;
static Box kb;                       /* keyboard area, for mouse hits */
static Box planb, slb[NSL], resetb, instb[12];  /* sound panel: plan view, slider tracks, reset button, instrument buttons */
static double plan_x0, plan_y0, plan_k;   /* plan view: screen x = planb.x + (x - plan_x0) * k, screen y = planb.y + planb.h - (y - plan_y0) * k */
static float white_w;

static Box key_box(int n) {          /* key n's rectangle (black keys sit on the boundary between their white neighbours) */
    int wi = 0; for (int m = LO; m < n; m++) if (!is_black(m)) wi++;
    if (!is_black(n)) return (Box){kb.x + wi * white_w, kb.y, white_w, kb.h};
    float bw = white_w * 0.62f;
    return (Box){kb.x + wi * white_w - bw / 2, kb.y, bw, kb.h * 0.63f};
}
static int hit_key(float x, float y) {
    if (x < kb.x || y < kb.y || y > kb.y + kb.h) return -1;
    for (int n = LO; n <= HI; n++) if (is_black(n)) { Box b = key_box(n); if (x >= b.x && x < b.x + b.w && y < b.y + b.h) return n; }
    for (int n = LO; n <= HI; n++) if (!is_black(n)) { Box b = key_box(n); if (x >= b.x && x < b.x + b.w) return n; }
    return -1;
}

static void build(void) {
    const float s = U.scale, W = (float)U.fw, H = (float)U.fh, M = 14 * s, u = 2 * s, us = 1.5f * s;
    const uint32_t BG = rgb(0x17181c), PANEL = rgb(0x23252b), DIM = rgb(0x8a8f99), FG = rgb(0xe8e6e1), ACC = rgb(0xf0a830), ACC2 = rgb(0xc9831c);
    U.nr = 0;
    rect(0, 0, W, H, BG);

    /* top bar */
    const float ty = M, th = 50 * s;
    rect(M, ty, W - 2 * M, th, PANEL);
    float x = M + 14 * s, cy = ty + th / 2;
    x += text(x, cy - 10.5f * s, 3 * s, "PIANNY", FG) + 28 * s;

    text(x, ty + 7 * s, us, "VELOCITY", DIM);
    char buf[64]; snprintf(buf, sizeof buf, "%d", VEL[U.vel_level]);
    text(x + text_w("VELOCITY", us) + 8 * s, ty + 7 * s, us, buf, FG);
    for (int i = 0; i < 10; i++) {                       /* ten steps; the bar grows with the level, the current one lit */
        float bx = x + i * 17 * s, bh = (8 + 1.6f * i) * s, by = ty + th - 9 * s - bh;
        rect(bx, by, 13 * s, bh, i == U.vel_level ? ACC : i < U.vel_level ? rgb(0x6b5a3a) : rgb(0x3a3d45));
        char k[2] = {(char)(i == 9 ? '0' : '1' + i), 0};
        text(bx + 4 * s, ty + th - 7 * s, s * 0.8f, k, i == U.vel_level ? FG : DIM);
    }
    x += 10 * 17 * s + 22 * s;

    text(x, ty + 7 * s, us, "OCTAVE", DIM);
    snprintf(buf, sizeof buf, "C%d", U.octave);
    text(x, ty + 22 * s, u, buf, FG);
    text(x + 30 * s, ty + 25 * s, us, "Z/X", DIM);
    x += 84 * s;

    float pw = 98 * s;
    rect(x, ty + 9 * s, pw, th - 18 * s, U.sustain ? ACC : rgb(0x3a3d45));
    text(x + (pw - text_w("SUSTAIN", us)) / 2, cy - 5.25f * s, us, "SUSTAIN", U.sustain ? rgb(0x1b1b1b) : DIM);
    x += pw + 22 * s;

    /* meters, right-aligned */
    float mw = 120 * s, mx = W - M - 14 * s - mw;
    for (int m = 0; m < 2; m++) {
        float my = ty + 9 * s + m * 18 * s;
        double v = m == 0 ? U.cpu : (U.out_db + 60) / 60;      /* cpu load 0..1; output -60..0 dBFS */
        if (v < 0) v = 0; if (v > 1) v = 1;
        if (m == 0) snprintf(buf, sizeof buf, "CPU %3.0f%%", 100 * U.cpu); else snprintf(buf, sizeof buf, "OUT %3.0f", U.out_db < -99 ? -99 : U.out_db);
        text(mx - text_w(buf, us) - 10 * s, my - 1 * s, us, buf, DIM);
        rect(mx, my, mw, 8 * s, rgb(0x3a3d45));
        uint32_t c = m == 0 ? (U.cpu > 0.85 ? rgb(0xe0533d) : U.cpu > 0.6 ? ACC : rgb(0x6fbf73)) : (U.out_db > -3 ? rgb(0xe0533d) : rgb(0x6fbf73));
        rect(mx, my, (float)(mw * v), 8 * s, c);
        if (m == 0 && U.worst_frac > 0) {      /* the slowest recent callback: past the end of the bar, the audio drops out */
            float wf = (float)fmin(U.worst_frac, 1.0);
            rect(mx + mw * wf - 1 * s, my - 2 * s, 2 * s, 12 * s, U.worst_frac > 0.85 ? rgb(0xe0533d) : FG);
        }
    }
    if (U.audio) {
        snprintf(buf, sizeof buf, "%d MIDI", U.midi_n);
        float bw = text_w(buf, us); text(mx - 10 * s - bw - 110 * s, ty + 9 * s, us, buf, DIM);
    }

    /* sound panel */
    const float py0 = ty + th + 10 * s, ph = 186 * s;
    rect(M, py0, W - 2 * M, ph, PANEL);
    {   /* instruments */
        const float lx = M + 10 * s, lw = 112 * s, rh = fminf(22 * s, (ph - 24 * s) / (U.ninst > 1 ? U.ninst : 1));
        text(lx, py0 + 5 * s, s, "INSTRUMENT  TAB", DIM);
        for (int i = 0; i < U.ninst; i++) {
            instb[i] = (Box){lx, py0 + 16 * s + i * rh, lw, rh - 3 * s};
            rect(instb[i].x, instb[i].y, instb[i].w, instb[i].h, i == U.inst ? ACC : rgb(0x3a3d45));
            text(instb[i].x + 8 * s, instb[i].y + (instb[i].h - 7 * s) / 2, s, U.inst_name[i], i == U.inst ? rgb(0x1b1b1b) : FG);
        }
        if (U.ninst == 1) text(lx, py0 + 46 * s, s * 0.8f, "RUN TOOLS/", DIM), text(lx, py0 + 56 * s, s * 0.8f, "FETCH_SOUNDFONTS.PY", DIM), text(lx, py0 + 66 * s, s * 0.8f, "FOR RECORDED PIANOS", DIM);
    }
    {   /* plan of the piano in its room (top view, keyboard at the bottom); the microphones can be dragged */
        double rx0, rx1, ry0, ry1; plan_area(&rx0, &rx1, &ry0, &ry1);     /* where the microphones may go (inside the room) */
        const float bh = ph - 22 * s, bw = (float)(bh * (VIEW_X1 - VIEW_X0) / (VIEW_Y1 - VIEW_Y0));
        planb = (Box){M + 136 * s, py0 + 16 * s, bw, bh};
        plan_x0 = VIEW_X0; plan_y0 = VIEW_Y0; plan_k = bh / (VIEW_Y1 - VIEW_Y0);
        text(planb.x, py0 + 5 * s, s, "PLAN - DRAG THE MICS", DIM);
        rect(planb.x, planb.y, planb.w, planb.h, rgb(0x1d1e22));
        if (U.room >= ROOM_MIN) {   /* the room's floor (the part of it in view) */
            const float fx0 = planb.x + (float)((rx0 - 0.2 - plan_x0) * plan_k), fx1 = planb.x + (float)((rx1 + 0.2 - plan_x0) * plan_k);
            const float fy1 = planb.y + planb.h - (float)((ry0 - 0.2 - plan_y0) * plan_k), fy0 = planb.y + planb.h - (float)((ry1 + 0.2 - plan_y0) * plan_k);
            const float cx0 = fmaxf(fx0, planb.x), cx1 = fminf(fx1, planb.x + planb.w), cy0 = fmaxf(fy0, planb.y), cy1 = fminf(fy1, planb.y + planb.h);
            if (cx1 > cx0 && cy1 > cy0) rect(cx0, cy0, cx1 - cx0, cy1 - cy0, rgb(0x2e3036));
        }
        for (int g = (int)ceil(VIEW_X0); g <= (int)floor(VIEW_X1); g++) rect(planb.x + (float)((g - VIEW_X0) * plan_k), planb.y, 1, planb.h, rgb(0x34363d));   /* 1 m grid */
        for (int g = (int)ceil(VIEW_Y0); g <= (int)floor(VIEW_Y1); g++) rect(planb.x, planb.y + planb.h - (float)((g - VIEW_Y0) * plan_k), planb.w, 1, rgb(0x34363d));
        #define PX(v) (planb.x + (float)(((v) - plan_x0) * plan_k))
        #define PY(v) (planb.y + planb.h - (float)(((v) - plan_y0) * plan_k))
        const double a = P0.board_a * U.size, bb = P0.board_b * U.size;
        rect(PX(-0.05), PY(0.0), (float)((a + 0.1) * plan_k), (float)(0.3 * plan_k), rgb(0xd9d5cc));          /* keyboard */
        rect(PX(0), PY(bb), (float)(a * plan_k), (float)(bb * plan_k), rgb(0x8a6a45));                        /* soundboard */
        if (U.lid >= 5) {         /* the lid, hinged on the bass side, seen from above: shorter as it opens */
            float lw = (float)(a * cos(U.lid * 3.14159265 / 180) * plan_k);
            rect(PX(0), PY(bb), lw, (float)(bb * plan_k), 0x90202020u);
            rect(PX(0) - 1.5f * s, PY(bb), 3 * s, (float)(bb * plan_k), rgb(0x0c0c0e));
        }
        double ml[2], mr[2]; mic_pair(0.5 * a, 0.5 * bb, ml, mr);
        const float ms = 6 * s;
        uint32_t mc = U.drag == 0 ? ACC : FG;
        rect(fminf(PX(ml[0]), PX(mr[0])), fminf(PY(ml[1]), PY(mr[1])) - 0.5f * s, fabsf(PX(mr[0]) - PX(ml[0])) + 1, fabsf(PY(mr[1]) - PY(ml[1])) + s, rgb(0x6b5a3a));
        rect(PX(ml[0]) - ms / 2, PY(ml[1]) - ms / 2, ms, ms, mc); rect(PX(mr[0]) - ms / 2, PY(mr[1]) - ms / 2, ms, ms, mc);
        text(PX(ml[0]) - 5 * s, PY(ml[1]) + 5 * s, s, "L", DIM); text(PX(mr[0]) + 1 * s, PY(mr[1]) + 5 * s, s, "R", DIM);
        #undef PX
        #undef PY
    }
    {   /* sliders: columns of three rows; a status / reset column on the right */
        const int ncol = (NSL + 2) / 3;
        const float x0 = planb.x + planb.w + 22 * s, colw4 = 120 * s, cw = (W - M - 10 * s - colw4 - x0) / ncol, rh = (ph - 8 * s) / 3;
        for (int i = 0; i < NSL; i++) {
            const float cx = x0 + (i / 3) * cw, cy2 = py0 + 4 * s + (i % 3) * rh, tw = cw - 26 * s;
            text(cx, cy2 + 6 * s, us, SL[i].label, DIM);
            slider_text(i, buf, sizeof buf);
            text(cx, cy2 + 42 * s, us, buf, FG);                    /* the value under the slider (four columns leave no room beside the label) */
            slb[i] = (Box){cx, cy2 + 26 * s, tw, 10 * s};
            double f = (*SL[i].v - SL[i].lo) / (SL[i].hi - SL[i].lo); if (f < 0) f = 0; if (f > 1) f = 1;
            rect(cx, cy2 + 29 * s, tw, 4 * s, rgb(0x3a3d45));
            rect(cx, cy2 + 29 * s, (float)(tw * f), 4 * s, U.drag == 1 + i ? ACC : ACC2);
            rect(cx + (float)(tw * f) - 3 * s, cy2 + 24 * s, 6 * s, 14 * s, U.drag == 1 + i ? ACC : FG);
            const char *note = SL[i].kind == 2 ? "ON RELEASE" : SL[i].kind == 1 ? "NEXT STRIKE" : NULL;
            if (note) text(cx + tw - text_w(note, s * 0.8f), cy2 + 42 * s, s * 0.8f, note, rgb(0x5f636c));
        }
        const float rx = W - M - 10 * s - colw4 + 14 * s;
        resetb = (Box){rx, py0 + 14 * s, colw4 - 24 * s, 24 * s};
        rect(resetb.x, resetb.y, resetb.w, resetb.h, rgb(0x3a3d45));
        text(resetb.x + (resetb.w - text_w("RESET", us)) / 2, resetb.y + 6.75f * s, us, "RESET", FG);
        double ml[2], mr[2]; mic_pair(0.5 * P0.board_a * U.size, 0.5 * P0.board_b * U.size, ml, mr);
        double cx = 0.5 * P0.board_a * U.size, cy = 0.5 * P0.board_b * U.size;
        snprintf(buf, sizeof buf, "%.1f M AWAY", sqrt((U.mic_x - cx) * (U.mic_x - cx) + (U.mic_y - cy) * (U.mic_y - cy) + U.mic_z * U.mic_z));
        text(rx, py0 + 54 * s, us, buf, DIM);
        if (U.busy) text(rx, py0 + 74 * s, us, U.inst ? "LOADING" : "UPDATING", ACC);
        if (U.inst) {            /* a recorded piano: the panel still shapes the model, which is not playing */
            text(rx, py0 + 96 * s, s * 0.8f, "PANEL SHAPES", rgb(0x8a8f99)); text(rx, py0 + 106 * s, s * 0.8f, "PIANNY ONLY", rgb(0x8a8f99));
        }
    }

    /* spectrum */
    const float sy0 = py0 + ph + 10 * s, sh = 96 * s, sx0 = M + 34 * s, sw = W - M - 10 * s - sx0, sb = sy0 + sh - 14 * s, st = sy0 + 6 * s;
    rect(M, sy0, W - 2 * M, sh, PANEL);
    {
        const float span = sb - st;
        #define SY(db) (sb - (float)(((db) - SPEC_FLOOR) / (SPEC_TOP - SPEC_FLOOR)) * span)
        for (int d = -20; d >= -90; d -= 20) {                                  /* level grid, dBFS */
            rect(sx0, SY(d), sw, 1, rgb(0x2f3138)); snprintf(buf, sizeof buf, "%d", d); text(sx0 - text_w(buf, s * 0.8f) - 5 * s, SY(d) - 3 * s, s * 0.8f, buf, rgb(0x5f636c));
        }
        static const double fl[] = {50, 100, 200, 500, 1000, 2000, 5000, 10000};
        static const char *fn[] = {"50", "100", "200", "500", "1K", "2K", "5K", "10K"};
        for (int i = 0; i < 8; i++) {                                           /* frequency grid */
            float gx = sx0 + (float)(spec_x(fl[i]) * sw);
            rect(gx, st, 1, span, rgb(0x2f3138)); text(gx - text_w(fn[i], s * 0.8f) / 2, sb + 4 * s, s * 0.8f, fn[i], rgb(0x6b6f78));
        }
        const float cw = sw / NCOL;
        for (int c = 0; c < NCOL; c++) {
            const float bx = sx0 + c * cw + 0.5f * s, bw = cw - 1 * s;
            float y = SY(SP.cur[c]);
            if (SP.cur[c] > SPEC_FLOOR + 0.5) {                                 /* bar, the loud top in the accent */
                float ya = SY(-40.0);
                if (y < ya) { rect(bx, ya, bw, sb - ya, ACC2); rect(bx, y, bw, ya - y, ACC); } else rect(bx, y, bw, sb - y, ACC2);
            }
            if (SP.peak[c] > SPEC_FLOOR + 0.5) rect(bx, SY(SP.peak[c]) - 1 * s, bw, 2 * s, FG);   /* falling peak */
        }
        #undef SY
    }

    /* keyboard */
    const float help_h = 22 * s;
    kb = (Box){M, sy0 + sh + 18 * s, W - 2 * M, H - (sy0 + sh + 18 * s) - M - help_h};
    white_w = kb.w / 52;
    int b = base_note();
    rect(kb.x - 2 * s, kb.y - 2 * s, kb.w + 4 * s, kb.h + 4 * s, rgb(0x0c0c0e));
    {   /* the computer keys' range: a strip above the keys */
        int lo = b, hi = b + KEYMAP[NKEYMAP - 1].semi; if (lo < LO) lo = LO; if (hi > HI) hi = HI;
        Box a = key_box(lo), z = key_box(hi);
        rect(a.x, kb.y - 8 * s, z.x + z.w - a.x, 4 * s, ACC2);
    }
    for (int n = LO; n <= HI; n++) {
        if (is_black(n)) continue;
        Box k = key_box(n); int d = key_down(n);
        rect(k.x + 0.5f * s, k.y, k.w - 1 * s, k.h, d ? ACC : rgb(0xf4f1ea));
        rect(k.x + 0.5f * s, k.y + k.h - 5 * s, k.w - 1 * s, 5 * s, d ? ACC2 : rgb(0xd9d5cc));   /* front edge */
        if (n % 12 == 0) {
            snprintf(buf, sizeof buf, "C%d", n / 12 - 1);
            float uu = white_w > 22 * s ? s : 0.75f * s;
            text(k.x + (k.w - text_w(buf, uu)) / 2, k.y + k.h - 15 * s, uu, buf, n == 60 ? ACC2 : rgb(0xa8a397));
        }
    }
    for (int n = LO; n <= HI; n++) {
        if (!is_black(n)) continue;
        Box k = key_box(n); int d = key_down(n);
        rect(k.x, k.y, k.w, k.h, d ? ACC2 : rgb(0x1d1e22));
        if (!d) rect(k.x + k.w * 0.15f, k.y + k.h - 7 * s, k.w * 0.7f, 5 * s, rgb(0x34363d));   /* highlight */
    }
    for (int i = 0; i < NKEYMAP; i++) {                  /* the letters on the keys they play */
        int n = b + KEYMAP[i].semi; if (n < LO || n > HI) continue;
        Box k = key_box(n); char l[2] = {KEYMAP[i].label, 0};
        float uu = fminf(u, k.w / (is_black(n) ? 10.0f : 9));   /* fit the key */
        float lx = k.x + (k.w - text_w(l, uu)) / 2, ly = is_black(n) ? k.y + k.h - 22 * s : k.y + k.h - 34 * s;
        text(lx, ly, uu, l, is_black(n) ? rgb(0x9a968c) : rgb(0x55534e));
    }
    text(M, H - M - 10.5f * s, us, "A-' WHITE KEYS   W E T Y U O P BLACK KEYS   SPACE SUSTAIN   1-0 VELOCITY   Z/X OCTAVE   TAB INSTRUMENT   ESC QUIT", DIM);
    if (U.inst && U.inst_title[0]) { char t[160]; snprintf(t, sizeof t, "%s", U.inst_title); for (char *c = t; *c; c++) if (!glyph((unsigned char)*c) && *c != ' ') *c = ' ';
        text(W - M - text_w(t, s), H - M - 9 * s, s, t, ACC2); }
}

/* ------------------------------------------------------------------ gpu */
static WGPUStringView sv(const char *s) { return (WGPUStringView){s, WGPU_STRLEN}; }
static void on_adapter(WGPURequestAdapterStatus st, WGPUAdapter a, WGPUStringView m, void *u1, void *u2) {
    if (st != WGPURequestAdapterStatus_Success) fprintf(stderr, "adapter: %.*s\n", (int)m.length, m.data ? m.data : "");
    *(WGPUAdapter *)u1 = a; *(int *)u2 = 1;
}
static void on_device(WGPURequestDeviceStatus st, WGPUDevice d, WGPUStringView m, void *u1, void *u2) {
    if (st != WGPURequestDeviceStatus_Success) fprintf(stderr, "device: %.*s\n", (int)m.length, m.data ? m.data : "");
    *(WGPUDevice *)u1 = d; *(int *)u2 = 1;
}
static void on_error(WGPUDevice const *d, WGPUErrorType t, WGPUStringView m, void *u1, void *u2) { fprintf(stderr, "WebGPU error (%d): %.*s\n", (int)t, (int)m.length, m.data ? m.data : ""); }

static WGPUSurface make_surface(GLFWwindow *w) {
    id nswin = glfwGetCocoaWindow(w);
    id view = ((id(*)(id, SEL))objc_msgSend)(nswin, sel_registerName("contentView"));
    id layer = ((id(*)(id, SEL))objc_msgSend)((id)objc_getClass("CAMetalLayer"), sel_registerName("layer"));
    ((void (*)(id, SEL, BOOL))objc_msgSend)(view, sel_registerName("setWantsLayer:"), YES);
    ((void (*)(id, SEL, id))objc_msgSend)(view, sel_registerName("setLayer:"), layer);
    WGPUSurfaceSourceMetalLayer src = WGPU_SURFACE_SOURCE_METAL_LAYER_INIT; src.layer = layer;
    WGPUSurfaceDescriptor sd = WGPU_SURFACE_DESCRIPTOR_INIT; sd.nextInChain = &src.chain;
    return wgpuInstanceCreateSurface(U.ginst, &sd);
}

static void configure(void) {
    if (!U.surf) return;
    WGPUSurfaceConfiguration c = WGPU_SURFACE_CONFIGURATION_INIT;
    c.device = U.dev; c.format = U.fmt; c.usage = WGPUTextureUsage_RenderAttachment;
    c.width = (uint32_t)U.fw; c.height = (uint32_t)U.fh;
    c.presentMode = WGPUPresentMode_Fifo; c.alphaMode = WGPUCompositeAlphaMode_Auto;
    wgpuSurfaceConfigure(U.surf, &c);
}

static int gpu_init(void) {
    U.ginst = wgpuCreateInstance(NULL);
    if (U.win) U.surf = make_surface(U.win);
    int done = 0;
    WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    ao.compatibleSurface = U.surf; ao.powerPreference = WGPUPowerPreference_LowPower;   /* a few hundred rectangles: keep the dGPU asleep */
    WGPURequestAdapterCallbackInfo aci = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    aci.mode = WGPUCallbackMode_AllowProcessEvents; aci.callback = on_adapter; aci.userdata1 = &U.adapter; aci.userdata2 = &done;
    wgpuInstanceRequestAdapter(U.ginst, &ao, aci);
    while (!done) wgpuInstanceProcessEvents(U.ginst);
    if (!U.adapter) return 0;
    done = 0;
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.label = sv("piano_kbd"); dd.uncapturedErrorCallbackInfo.callback = on_error;
    WGPURequestDeviceCallbackInfo dci = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dci.mode = WGPUCallbackMode_AllowProcessEvents; dci.callback = on_device; dci.userdata1 = &U.dev; dci.userdata2 = &done;
    wgpuAdapterRequestDevice(U.adapter, &dd, dci);
    while (!done) wgpuInstanceProcessEvents(U.ginst);
    if (!U.dev) return 0;
    U.q = wgpuDeviceGetQueue(U.dev);

    U.fmt = WGPUTextureFormat_BGRA8Unorm;
    if (U.surf) {           /* prefer a plain 8-bit format (colours pass straight through); fall back to whatever the surface offers */
        WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
        wgpuSurfaceGetCapabilities(U.surf, U.adapter, &caps);
        if (caps.formatCount) U.fmt = caps.formats[0];
        for (size_t i = 0; i < caps.formatCount; i++) if (caps.formats[i] == WGPUTextureFormat_BGRA8Unorm) { U.fmt = caps.formats[i]; break; }
        wgpuSurfaceCapabilitiesFreeMembers(caps);
    }
    U.srgb = U.fmt == WGPUTextureFormat_BGRA8UnormSrgb || U.fmt == WGPUTextureFormat_RGBA8UnormSrgb;

    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.size = 16; bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst; U.ubo = wgpuDeviceCreateBuffer(U.dev, &bd);
    bd.size = sizeof U.r; bd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst; U.vbo = wgpuDeviceCreateBuffer(U.dev, &bd);

    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = (WGPUStringView){(const char *)kbd_wgsl, kbd_wgsl_len};
    WGPUShaderModuleDescriptor smd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT; smd.nextInChain = &wgsl.chain;
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(U.dev, &smd);

    WGPUBindGroupLayoutEntry le = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    le.binding = 0; le.visibility = WGPUShaderStage_Vertex; le.buffer.type = WGPUBufferBindingType_Uniform;
    WGPUBindGroupLayoutDescriptor bld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT; bld.entryCount = 1; bld.entries = &le;
    WGPUBindGroupLayout bgl = wgpuDeviceCreateBindGroupLayout(U.dev, &bld);
    WGPUBindGroupEntry be = WGPU_BIND_GROUP_ENTRY_INIT; be.binding = 0; be.buffer = U.ubo; be.size = 16;
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT; bgd.layout = bgl; bgd.entryCount = 1; bgd.entries = &be;
    U.bg = wgpuDeviceCreateBindGroup(U.dev, &bgd);
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &bgl;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(U.dev, &pld);

    WGPUVertexAttribute at[2] = {WGPU_VERTEX_ATTRIBUTE_INIT, WGPU_VERTEX_ATTRIBUTE_INIT};
    at[0].format = WGPUVertexFormat_Float32x4; at[0].offset = 0; at[0].shaderLocation = 0;
    at[1].format = WGPUVertexFormat_Unorm8x4; at[1].offset = 16; at[1].shaderLocation = 1;
    WGPUVertexBufferLayout vbl = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
    vbl.stepMode = WGPUVertexStepMode_Instance; vbl.arrayStride = sizeof(Quad); vbl.attributeCount = 2; vbl.attributes = at;
    WGPUBlendState blend = {{WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha, WGPUBlendFactor_OneMinusSrcAlpha},
                            {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_OneMinusSrcAlpha}};
    WGPUColorTargetState ct = WGPU_COLOR_TARGET_STATE_INIT; ct.format = U.fmt; ct.writeMask = WGPUColorWriteMask_All; ct.blend = &blend;
    WGPUFragmentState fs = WGPU_FRAGMENT_STATE_INIT; fs.module = sm; fs.entryPoint = sv("fs"); fs.targetCount = 1; fs.targets = &ct;
    WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    pd.layout = pl; pd.vertex.module = sm; pd.vertex.entryPoint = sv("vs"); pd.vertex.bufferCount = 1; pd.vertex.buffers = &vbl;
    pd.primitive.topology = WGPUPrimitiveTopology_TriangleStrip; pd.fragment = &fs;
    U.pipe = wgpuDeviceCreateRenderPipeline(U.dev, &pd);
    wgpuShaderModuleRelease(sm); wgpuPipelineLayoutRelease(pl); wgpuBindGroupLayoutRelease(bgl);
    configure();
    return U.pipe != NULL;
}

static void encode(WGPUTextureView view) {
    float uni[4] = {(float)U.fw, (float)U.fh, (float)U.srgb, 0};
    wgpuQueueWriteBuffer(U.q, U.ubo, 0, uni, sizeof uni);
    wgpuQueueWriteBuffer(U.q, U.vbo, 0, U.r, sizeof(Quad) * (size_t)U.nr);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(U.dev, NULL);
    WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    ca.view = view; ca.loadOp = WGPULoadOp_Clear; ca.storeOp = WGPUStoreOp_Store; ca.clearValue = (WGPUColor){0, 0, 0, 1};
    WGPURenderPassDescriptor rp = WGPU_RENDER_PASS_DESCRIPTOR_INIT; rp.colorAttachmentCount = 1; rp.colorAttachments = &ca;
    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rp);
    wgpuRenderPassEncoderSetPipeline(pass, U.pipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, U.bg, 0, NULL);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, U.vbo, 0, sizeof(Quad) * (size_t)U.nr);
    wgpuRenderPassEncoderDraw(pass, 4, (uint32_t)U.nr, 0, 0);
    wgpuRenderPassEncoderEnd(pass); wgpuRenderPassEncoderRelease(pass);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuQueueSubmit(U.q, 1, &cmd);
    wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(enc);
}

static void draw(void) {
    if (U.fw <= 0 || U.fh <= 0) return;
    build();
    WGPUSurfaceTexture st = WGPU_SURFACE_TEXTURE_INIT;
    wgpuSurfaceGetCurrentTexture(U.surf, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal && st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (st.texture) wgpuTextureRelease(st.texture);
        configure(); U.dirty = 1; return;
    }
    WGPUTextureView view = wgpuTextureCreateView(st.texture, NULL);
    encode(view);
    wgpuSurfacePresent(U.surf);
    wgpuTextureViewRelease(view); wgpuTextureRelease(st.texture);
}

static void on_mapped(WGPUMapAsyncStatus st, WGPUStringView m, void *u1, void *u2) { *(int *)u1 = st == WGPUMapAsyncStatus_Success ? 1 : -1; }
static int shot(const char *path) {         /* one frame into an offscreen texture -> PNG */
    build();
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc; td.size = (WGPUExtent3D){(uint32_t)U.fw, (uint32_t)U.fh, 1}; td.format = U.fmt;
    WGPUTexture tex = wgpuDeviceCreateTexture(U.dev, &td);
    WGPUTextureView view = wgpuTextureCreateView(tex, NULL);
    encode(view);
    uint32_t bpr = ((uint32_t)U.fw * 4 + 255) & ~255u; uint64_t size = (uint64_t)bpr * (uint64_t)U.fh;
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT; bd.size = size; bd.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    WGPUBuffer rb = wgpuDeviceCreateBuffer(U.dev, &bd);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(U.dev, NULL);
    WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT; src.texture = tex;
    WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT; dst.buffer = rb; dst.layout.bytesPerRow = bpr; dst.layout.rowsPerImage = (uint32_t)U.fh;
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &td.size);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL); wgpuQueueSubmit(U.q, 1, &cmd);
    int done = 0;
    WGPUBufferMapCallbackInfo mci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT; mci.mode = WGPUCallbackMode_AllowProcessEvents; mci.callback = on_mapped; mci.userdata1 = &done;
    wgpuBufferMapAsync(rb, WGPUMapMode_Read, 0, size, mci);
    while (!done) { wgpuDevicePoll(U.dev, 1, NULL); wgpuInstanceProcessEvents(U.ginst); }
    if (done < 0) return 0;
    const uint8_t *px = wgpuBufferGetConstMappedRange(rb, 0, size);
    Image im = img_new(U.fw, U.fh, 0, 0, 0);
    for (int y = 0; y < U.fh; y++) for (int x = 0; x < U.fw; x++) { const uint8_t *p = px + (size_t)y * bpr + 4 * x; img_set(&im, x, y, p[2], p[1], p[0]); }   /* BGRA */
    int ok = img_write_png(&im, path) == 0;
    img_free(&im); wgpuBufferUnmap(rb);
    return ok;
}

/* ------------------------------------------------------------------ input */
static void on_key(GLFWwindow *w, int key, int sc, int action, int mods) {
    if (action == GLFW_REPEAT || key < 0 || key > GLFW_KEY_LAST) return;
    if (action == GLFW_PRESS && !(mods & (GLFW_MOD_SUPER | GLFW_MOD_CONTROL))) {
        for (int i = 0; i < NKEYMAP; i++) if (KEYMAP[i].key == key) {
            int n = base_note() + KEYMAP[i].semi; U.key_note[key] = n; note_on(n); return;
        }
        if (key == GLFW_KEY_SPACE) set_sustain(1);
        else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) { U.vel_level = key - GLFW_KEY_1; U.dirty = 1; }
        else if (key == GLFW_KEY_0) { U.vel_level = 9; U.dirty = 1; }
        else if (key == GLFW_KEY_Z && U.octave > 0) { U.octave--; U.dirty = 1; }
        else if (key == GLFW_KEY_X && U.octave < 7) { U.octave++; U.dirty = 1; }
        else if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, 1);
        else if (key == GLFW_KEY_TAB && U.ninst > 1) select_inst((U.inst + ((mods & GLFW_MOD_SHIFT) ? U.ninst - 1 : 1)) % U.ninst);
    } else if (action == GLFW_RELEASE) {
        if (U.key_note[key] >= 0) { note_off(U.key_note[key]); U.key_note[key] = -1; }
        if (key == GLFW_KEY_SPACE) set_sustain(0);
    }
}
static void cursor_note(double x, double y) {
    int n = hit_key((float)(x * U.scale), (float)(y * U.scale));
    if (n == U.mouse_note) return;
    if (U.mouse_note >= 0) note_off(U.mouse_note);
    U.mouse_note = n; if (n >= 0) note_on(n);
}
static int inside(Box b, float x, float y, float pad) { return x >= b.x - pad && x < b.x + b.w + pad && y >= b.y - pad && y < b.y + b.h + pad; }
static void send_voicing(int which) {        /* live: from each note's next strike */
    if (!U.audio) return;
    live_send(U.audio, LIVE_VOICING, which, which == PIANO_FELT_STIFFNESS ? U.hammer : -U.bright);
}
static void drag_to(float x, float y) {      /* framebuffer pixels */
    if (U.drag == 0) {
        double mx = plan_x0 + (x - planb.x) / plan_k, my = plan_y0 + (planb.y + planb.h - y) / plan_k;
        double x0, x1, y0, y1; plan_area(&x0, &x1, &y0, &y1);
        U.mic_x = mx < x0 ? x0 : mx > x1 ? x1 : mx; U.mic_y = my < y0 ? y0 : my > y1 ? y1 : my;
        sound_changed();
    } else if (U.drag >= 1) {
        const Slider *S = &SL[U.drag - 1]; const Box b = slb[U.drag - 1];
        double f = (x - b.x) / b.w; if (f < 0) f = 0; if (f > 1) f = 1;
        *S->v = S->lo + f * (S->hi - S->lo);
        if (S->kind == 0) sound_changed();
        else if (S->kind == 1) send_voicing(S->which);
        U.dirty = 1;                                   /* board size: applied on release */
    }
}
static void on_button(GLFWwindow *w, int b, int action, int mods) {
    if (b != GLFW_MOUSE_BUTTON_LEFT) return;
    double cx, cy; glfwGetCursorPos(w, &cx, &cy);
    const float x = (float)(cx * U.scale), y = (float)(cy * U.scale);
    if (action == GLFW_PRESS) {
        for (int i = 0; i < U.ninst; i++) if (inside(instb[i], x, y, 0)) { select_inst(i); return; }
        if (inside(planb, x, y, 0)) { U.drag = 0; drag_to(x, y); return; }
        for (int i = 0; i < NSL; i++) if (inside(slb[i], x, y, 6 * U.scale)) { U.drag = 1 + i; drag_to(x, y); return; }
        if (inside(resetb, x, y, 0)) { double size = U.size; sound_defaults(); send_voicing(PIANO_FELT_STIFFNESS); send_voicing(PIANO_FELT_CURVE); U.size = size; U.dirty = 1;
                                       if (size != 1) { U.size = 1; } sound_changed(); return; }
        cursor_note(cx, cy);
    } else {
        if (U.drag >= 1 && SL[U.drag - 1].kind == 2) sound_changed();   /* rebuild once, when the size slider is let go */
        if (U.drag >= 0) { U.drag = -1; U.dirty = 1; }
        if (U.mouse_note >= 0) { note_off(U.mouse_note); U.mouse_note = -1; }
    }
}
static void on_cursor(GLFWwindow *w, double x, double y) {
    if (U.drag >= 0) drag_to((float)(x * U.scale), (float)(y * U.scale));
    else if (U.mouse_note >= 0) cursor_note(x, y);   /* drag = glissando */
}
static void on_focus(GLFWwindow *w, int focused) { if (!focused) release_all(); }
static void on_fb(GLFWwindow *w, int fw, int fh) {
    int ww, wh; glfwGetWindowSize(w, &ww, &wh);
    U.fw = fw; U.fh = fh; U.scale = ww > 0 ? (float)fw / ww : 1;
    configure(); draw();        /* redraw during the live resize, so the window never shows a stretched frame */
}

static double now_s(void) { return glfwGetTime(); }
static volatile sig_atomic_t g_quit;
static void on_signal(int sig) { g_quit = 1; }     /* ctrl-c in the terminal: close normally (the loop wakes at least 4 times a second) */

/* --demo: C - Am - F - G, arpeggiated over the sustain pedal (sent through the same queue as the keys) */
typedef struct { float t; int type, a; float b; } DemoEv;
static DemoEv demo[64]; static int ndemo, idemo;
static void demo_build(void) {
    static const int ch[4][4] = {{48, 55, 64, 72}, {45, 52, 60, 69}, {41, 48, 57, 65}, {43, 50, 59, 67}};
    float t = 0.3f;
    for (int c = 0; c < 4; c++, t += 1.6f) {
        demo[ndemo++] = (DemoEv){t, LIVE_PEDAL, 0, 1};
        for (int k = 0; k < 4; k++) { demo[ndemo++] = (DemoEv){t + 0.15f * k, LIVE_ON, ch[c][k], (float)(56 + 10 * k)}; demo[ndemo++] = (DemoEv){t + 0.15f * k + 0.3f, LIVE_OFF, ch[c][k], 0}; }
        demo[ndemo++] = (DemoEv){t + 1.5f, LIVE_PEDAL, 0, 0};
    }
    for (int i = 1; i < ndemo; i++) for (int j = i; j > 0 && demo[j].t < demo[j - 1].t; j--) { DemoEv x = demo[j]; demo[j] = demo[j - 1]; demo[j - 1] = x; }
}

int main(int argc, char **argv) {
    PianoParams pp; piano_params_default(&pp);
    pp.os = 0.5;                       /* real-time default, as piano_live: physics at half the output rate (all simulated modes are < 9 kHz) */
    pp.room_enable = 1;                /* the app starts in a room (the calibration recordings are anechoic); size and walls on the sound panel */
    double sr = 48000, master_db = 0; int buffer_frames = 0, do_demo = 0; const char *shot_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-r") && i + 1 < argc) sr = atof(argv[++i]);
        else if (!strcmp(argv[i], "-g") && i + 1 < argc) master_db = atof(argv[++i]);
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) buffer_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shot") && i + 1 < argc) shot_path = argv[++i];
        else if (!strcmp(argv[i], "--demo")) do_demo = 1;
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) {
            char *kv = argv[++i], *eq = strchr(kv, '=');
            if (!eq) { fprintf(stderr, "-p needs name=value\n"); return 1; }
            *eq = 0; if (piano_params_set(&pp, kv, atof(eq + 1))) { fprintf(stderr, "unknown parameter %s\n", kv); return 1; }
        } else { fprintf(stderr, "usage: piano_kbd [-r rate] [-b frames] [-g master_db] [-p name=value]... [--demo] [--shot file.png]\n"); return 1; }
    }
    for (int k = 0; k <= GLFW_KEY_LAST; k++) U.key_note[k] = -1;
    P0 = pp; SR = sr; sound_defaults(); find_insts(argv[0]);

    if (shot_path) {                   /* layout check: a C major chord held, sustain down, no window, no audio */
        U.fw = 2400; U.fh = 1160; U.busy = 1;
        {   /* a test spectrum: the held chord's partials, with peaks a little above */
            static float x[NFFT]; const int nn[4] = {60, 64, 67, 70};
            for (int i = 0; i < NFFT; i++) for (int k = 0; k < 4; k++) for (int h = 1; h < 24; h++) {
                double f = 440 * pow(2, (nn[k] - 69) / 12.0) * h * sqrt(1 + 4e-4 * h * h); if (f > 20000) break;
                x[i] += (float)(0.03 / pow(h, 1.3) * sin(2 * M_PI * f * i / SR + h));
            }
            spectrum_update(x, 0.1); for (int c = 0; c < NCOL; c++) if (SP.cur[c] > SPEC_FLOOR + 0.5) { SP.peak[c] = fminf(-10, SP.cur[c] + 6); SP.cur[c] -= 4; }
        } U.scale = 2; U.sustain = 1; U.cpu = 0.42; U.worst_frac = 0.66; U.out_db = -14; U.local_down[60] = U.local_down[64] = U.local_down[67] = U.local_down[70] = 1;
        if (!gpu_init()) { fprintf(stderr, "no WebGPU device\n"); return 1; }
        if (!shot(shot_path)) { fprintf(stderr, "screenshot failed\n"); return 1; }
        printf("wrote %s\n", shot_path);
        return 0;
    }

    PianoParams q0 = sound_params();         /* the panel's starting state (room, walls ...) */
    Piano *piano = piano_create(sr, &q0);
    U.audio = live_audio_start(piano, sr, buffer_frames, master_db);
    if (!U.audio) { fprintf(stderr, "cannot start audio output\n"); return 1; }
    U.midi_n = live_midi_start(U.audio);

    if (!glfwInit()) { fprintf(stderr, "glfw init failed\n"); return 1; }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    U.win = glfwCreateWindow(1200, 590, "pianny", NULL, NULL);
    if (!U.win) { fprintf(stderr, "cannot open a window\n"); return 1; }
    glfwSetWindowSizeLimits(U.win, 1000, 550, GLFW_DONT_CARE, GLFW_DONT_CARE);
    WK.want = sound_params();                 /* the model as it starts: an instrument switch before any panel change re-applies nothing new */
    pthread_t wth; pthread_create(&wth, NULL, worker, NULL);
    int ww, wh; glfwGetWindowSize(U.win, &ww, &wh); glfwGetFramebufferSize(U.win, &U.fw, &U.fh); U.scale = (float)U.fw / ww;
    if (!gpu_init()) { fprintf(stderr, "no WebGPU device\n"); return 1; }
    glfwSetKeyCallback(U.win, on_key); glfwSetMouseButtonCallback(U.win, on_button); glfwSetCursorPosCallback(U.win, on_cursor);
    glfwSetWindowFocusCallback(U.win, on_focus); glfwSetFramebufferSizeCallback(U.win, on_fb);
    {   int bf = live_buffer_frames(U.audio);
        printf("piano_kbd: %.0f Hz, buffer %d frames (%.1f ms), %d MIDI source(s). Play on the home row; space = sustain, 1-0 = velocity, z/x = octave, esc quits.\n",
               sr, bf, 1e3 * bf / sr, U.midi_n); }

    unsigned seen = ~0u; double last_stats = 0; double peak_hold = -90;
    double sum_load = 0, sum_n = 0, worst = 0;    /* session summary */
    double cpu_s = 0, worst_hold = 0;
    if (do_demo) demo_build();
    const double t0 = now_s();
    U.dirty = 1;
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    while (!glfwWindowShouldClose(U.win) && !g_quit) {
        const int spec_on = U.out_db > -80 || SP.active;
        const double tick = spec_on ? 1.0 / 30 : U.cpu > 0.08 ? 1.0 / 15 : 1.0 / 4;   /* 30 Hz while it sounds (spectrum), 4 Hz when silent */
        double wait = tick;
        if (idemo < ndemo) { double dt = t0 + demo[idemo].t - now_s(); if (dt < wait) wait = dt > 0 ? dt : 0; }
        glfwWaitEventsTimeout(wait);         /* sleeps until input or the next meter tick: no busy loop */
        double t = now_s();
        for (; idemo < ndemo && t >= t0 + demo[idemo].t; idemo++) live_send(U.audio, demo[idemo].type, demo[idemo].a, demo[idemo].b);
        if (t - last_stats >= tick * 0.99) {  /* meters: redraw only if they moved visibly */
            LiveStats st; live_stats(U.audio, &st); last_stats = t;
            double db = 20 * log10(st.peak + 1e-9); peak_hold = db > peak_hold ? db : peak_hold - 3;   /* falls 45 dB/s */
            if (peak_hold < -90) peak_hold = -90;
            double cpu = st.callbacks ? st.load : 0;
            U.cpu_worst = st.worst_ms; U.budget = st.budget_ms;
            sum_load += st.load * st.callbacks; sum_n += st.callbacks; if (st.worst_ms > worst) worst = st.worst_ms;
            cpu_s = cpu_s * 0.6 + cpu * 0.4;
            /* redraw for the meters only when what they show changes visibly: 2 points of load, 1 dB of output (idle jitter costs nothing) */
            double wf = st.budget_ms > 0 ? st.worst_ms / st.budget_ms : 0;
            worst_hold = wf > worst_hold ? wf : worst_hold * 0.97;          /* held, falling slowly so a single spike stays visible */
            if (fabs(cpu_s - U.cpu) >= 0.02 || fabs(peak_hold - U.out_db) >= 1.0 || fabs(worst_hold - U.worst_frac) >= 0.03) {
                U.cpu = cpu_s; U.out_db = peak_hold; U.worst_frac = worst_hold; U.dirty = 1;
            }
        }
        if (spec_on && t - SP.last >= 1.0 / 30 * 0.9) {   /* spectrum: every tick while there is something to show */
            static float tapbuf[NFFT]; live_tap(U.audio, tapbuf, NFFT);
            spectrum_update(tapbuf, SP.last > 0 ? t - SP.last : 0.03); SP.last = t; U.dirty = 1;
        } else if (!spec_on) SP.last = 0;
        unsigned v = live_version(U.audio); if (v != seen) { seen = v; U.dirty = 1; }   /* MIDI input changed the keys */
        if (U.dirty) { U.dirty = 0; draw(); }
    }
    release_all();
    pthread_mutex_lock(&WK.mu); WK.quit = 1; pthread_cond_signal(&WK.cv); pthread_mutex_unlock(&WK.mu); pthread_join(wth, NULL);
    live_audio_stop(U.audio);
    if (sum_n > 0) printf("\naudio: mean load %.0f%% of the %.1f ms buffer, worst callback %.1f ms\n", 100 * sum_load / sum_n, U.budget, worst);
    glfwDestroyWindow(U.win); glfwTerminate();
    return 0;
}
