/* piano.c - physical-model grand piano. See piano.h for the overview.
 *
 * Model summary (all SI units):
 *
 *  String (one polarisation), fixed-end modal coordinates q_n(t), mode shapes sin(n pi x / L):
 *      q_n'' + 2 s_n q_n' + w_n^2 q_n = (2/(mu L)) sin(n pi a) F_hammer  -  c_n y_b''
 *  with w_n the exact eigenfrequencies of the clamped stiff string
 *      EI w'''' - T w'' = mu w_tt         (see clamped_alpha()),
 *  c_n = 2 (-1)^(n+1) / (n pi) the participation of the moving bridge (y_b).
 *  Force the string exerts on the bridge:
 *      F_b = -T [ sum_n (-1)^n (n pi / L) q_n  +  y_b / L ]
 *
 *  Soundboard: modal oscillators p_k with bridge-point shapes phi_k(s_note):
 *      M_k (p_k'' + 2 z_k w_k p_k' + w_k^2 p_k) = sum_notes phi_k(s) F_b(note)
 *      y_b(note) = sum_k phi_k(s) p_k
 *  Radiated pressure is a weighted sum of modal velocities (two "microphones").
 *
 *  Hammer: m_h x'' = -sum_i F_i,  F_i = K max(0, x - y_i(a))^p   (felt), solved implicitly
 *  each step together with the exactly-discretised string modes.
 *
 *  Time stepping: every mode is a damped oscillator advanced with its exact 2x2 transition matrix
 *  and zero-order-hold forcing.
 */
#include "piano.h"
#include "air.h"
#include "conv.h"
#include "room.h"
#include <sys/stat.h>
#ifdef PIANO_GPU
#include "airgpu.h"
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>
#include <pthread.h>
#include <stdatomic.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#define PI 3.14159265358979323846
#define NK PIANO_NKEYS
#define MAXS 3
#define MAXRANGES 40
#define E_STEEL 2.0e11
#define RHO_STEEL 7850.0

/* ------------------------------------------------------------------ params */
void piano_params_default(PianoParams *p) {
#define X(n, d) p->n = d;
    PIANO_PARAM_LIST(X)
#undef X
}
int piano_params_set(PianoParams *p, const char *name, double v) {
#define X(n, d) if (!strcmp(name, #n)) { p->n = v; return 0; }
    PIANO_PARAM_LIST(X)
#undef X
    return 1;
}
void piano_params_print(const PianoParams *p) {
#define X(n, d) printf("  %-18s %g\n", #n, p->n);
    PIANO_PARAM_LIST(X)
#undef X
}

/* The voicing tables are read as contiguous arrays through &param_0: make sure the X-macro layout keeps them contiguous. */
_Static_assert(offsetof(PianoParams, rad_db18) == offsetof(PianoParams, rad_db0) + 18 * sizeof(double), "rad_db contiguous");
_Static_assert(offsetof(PianoParams, lvl_db7) == offsetof(PianoParams, lvl_db0) + 7 * sizeof(double), "lvl_db contiguous");
_Static_assert(offsetof(PianoParams, arad_db18) == offsetof(PianoParams, arad_db0) + 18 * sizeof(double), "arad_db contiguous");
_Static_assert(offsetof(PianoParams, alvl_db7) == offsetof(PianoParams, alvl_db0) + 7 * sizeof(double), "alvl_db contiguous");
_Static_assert(offsetof(PianoParams, hk6) == offsetof(PianoParams, hk0) + 6 * sizeof(double), "hk contiguous");
_Static_assert(offsetof(PianoParams, hp6) == offsetof(PianoParams, hp0) + 6 * sizeof(double), "hp contiguous");
_Static_assert(offsetof(PianoParams, spd_pp6) == offsetof(PianoParams, spd_pp0) + 6 * sizeof(double), "spd_pp contiguous");
_Static_assert(offsetof(PianoParams, spd_mf6) == offsetof(PianoParams, spd_mf0) + 6 * sizeof(double), "spd_mf contiguous");
_Static_assert(offsetof(PianoParams, mech_db8) == offsetof(PianoParams, mech_db0) + 8 * sizeof(double), "mech_db contiguous");
_Static_assert(offsetof(PianoParams, mech_vdb8) == offsetof(PianoParams, mech_vdb0) + 8 * sizeof(double), "mech_vdb contiguous");
_Static_assert(offsetof(PianoParams, mech_pd_db8) == offsetof(PianoParams, mech_pd_db0) + 8 * sizeof(double), "mech_pd_db contiguous");
_Static_assert(offsetof(PianoParams, mech_pu_db8) == offsetof(PianoParams, mech_pu_db0) + 8 * sizeof(double), "mech_pu_db contiguous");
_Static_assert(offsetof(PianoParams, amech_db8) == offsetof(PianoParams, amech_db0) + 8 * sizeof(double), "amech_db contiguous");
_Static_assert(offsetof(PianoParams, spd_ff6) == offsetof(PianoParams, spd_ff0) + 6 * sizeof(double), "spd_ff contiguous");

/* ------------------------------------------------------------------- types */
typedef struct {
    int nm, nlite;
    double T;
    double *buf;
    double *w, *A00, *A01, *A10, *A11, *B0, *B1, *ph, *hb, *cb, *sl, *dsd, *dfac, *q, *v, *kk, *kdw, *iw, *pk;
    double xd_rel;                         /* damper position of this string relative to the note's nominal position */
    int nact, nkc;                         /* modes currently being updated; modes taking part in the tension modulation */
    double g;
    double dT;     /* current tension excess (Kirchhoff-Carrier), N */
    int nl, nt;                        /* longitudinal modes, transverse modes in the coupling sum */
    double *lw, *lA00, *lA01, *lA10, *lA11, *lB0, *lB1, *lc, *lsl, *lz, *lv;   /* longitudinal oscillators: coeffs, coupling, bridge slope, state */
    double *lbuf;
    double *sbuf, *sA00, *sA01, *sA10, *sA11, *sB0, *sB1, *sdf;   /* sub-rate (lite) coefficients and damper factor, nlite modes */
    int nh;                            /* modes with a horizontal-polarisation partner */
    double *hbuf, *hA00, *hA01, *hA10, *hA11, *hB0, *hB1, *hq, *hv;      /* string compliance at the strike point for a ZOH force over one step */
    double hoff;   /* height offset of this string relative to its unison mates (m) */
    double Fb;     /* last bridge force */
} String;

typedef struct {
    int midi, ns, wound, has_damper;
    double f_target, L, mu, EI, Zs, a, xd, EA, d_wire;
    double mh, K, p;
    String s[MAXS];
    int sim;                 /* 0 off, 1 lite (sympathetic), 2 full */
    int key_down, sost;
    double damp, damp_target;
    /* hammer */
    int hammer_on, nhit;
    double xh, vh, hK, hit_t;
    double d_old[MAXS], dd[MAXS], Fprev[MAXS], Fh[MAXS];
    /* bridge */
    double Fb, yb, vb, accb, gain, ginv;
    double knock, kx, ky;    /* share of the hammer force passed to the board through the frame (frame knock); its high-pass state */
    double knock_shape;      /* knock / knock_g: the note's position in the knock ramp and its strike point */
    float *phi;
    int nrange, kr0[MAXRANGES], kr1[MAXRANGES];   /* plate-mode ranges seen by a lite (idle) string */
    long hold_until;         /* an idle string excited by a damper lift-off or a structural knock is simulated at least until then */
    int pl_pos, pl_len;      /* damper lift-off in progress: physics steps done / total (its modal velocities are in s->pk) */
    double damp_prev;
    /* level changes are crossfaded, never switched: a string's push on the board includes the bridge-spring term -T yb / L, which does not
       die with the string, and the board modes a lite string sees are a subset, so an abrupt change kicked the board (a click, and partials
       that had died ringing up again ~1 s after a release) */
    long xn;                 /* full -> lite in progress (undamped strings only): steps left; the coupling blends from all board modes to the lite subset */
    long cn; int cdir;       /* coupling fading in (cdir +1, after a wake-up) or out (-1, then the string stops): steps left */
} Note;
#define XFADE_S 0.05         /* s, every level change */

typedef struct {
    int K;
    float *invM, *A00, *A01, *A10, *A11, *B0, *B1, *p, *pv, *d, *dl, *psiLv, *psiLp, *psiRv, *psiRp;
    /* radiation: the pressure follows the board's acceleration (Rayleigh integral), so each mode radiates its true acceleration
       a = u - w^2 p - 2 s v (u: force / modal mass) and its rate of change: psi*p are per acceleration, psi*v per rate of change.  (Taking
       a = -w^2 p, exact only at the mode's own frequency, made a bass fundamental driving modes above it (stiffness controlled) too loud
       by (f_mode / f)^2: 10-30 dB in the bottom octave.  Below a mode's frequency u and -w^2 p nearly cancel, so u must not be filtered:
       a one-pole low pass on it, tried to keep the coefficients (evaluated at the mode's frequency) from acting far above it, left a phase
       error larger than the true acceleration.) */
    float *W2, *S2, *ap;
    float *dl0;              /* the idle strings' drive of the previous sub-rate tick: the drive is ramped from it to dl, not held (a held
                                drive is a staircase whose images at the sub-rate's multiples (6, 12, 18 kHz) the board radiated as a high ring) */
    double *fhz;           /* mode frequencies, Hz */
    int *mm, *nn;          /* mode indices (m,n) of sin(m pi x/a) sin(n pi y/b), by increasing frequency */
} Plate;

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Biquad;


#define MECH_QMAX 64
#define MECH_PMAX 32     /* felt contacts in progress */
#define MECH_NZ 6        /* where the noise originates: 4 stretches of the key bed, the pedals, the dampers */
typedef struct {
    int n, active;
    double *A00, *A01, *A10, *A11, *q, *v, *f, *gain, *gL, *gR, *kap, *th;   /* resonators, base excitation gains, stereo weights, position dependence */
    int nq; long due[MECH_QMAX]; double amp[MECH_QMAX], tilt[MECH_QMAX]; int note[MECH_QMAX], vel[MECH_QMAX], damper[MECH_QMAX]; double dur[MECH_QMAX];   /* delayed events (due in physics steps) */
    int np, pz[MECH_PMAX], plen[MECH_PMAX], ppos[MECH_PMAX], zpulse[MECH_NZ]; double *pw;   /* felt contacts being delivered: zone, length, position, weights */
    struct { int on; long t, n_att, n_end; double amp, dec, hfg; Biquad hp, lp, lp2, hf; } pb[2];   /* pedal down / up: a soft noise burst, no ringing */
    uint64_t nrng; double pb_out;
    long next_due;
    int zact[MECH_NZ];                  /* zone has ringing resonators */
} Mech;

struct Piano {
    Mech mech;
    PianoParams par;
    double sr, fs, dt;       /* output rate, physics rate, 1/fs */
    int os;
    Note note[NK];
    Plate plate;
    double *plate_f;
    Note *act[NK];
    int nact;
    double sustain, sostenuto, una;
    long step_count;
    long now;                          /* physics step counter */
    double sust_prev, una_prev, sost_prev;
    float *align;                      /* align[i*NK+j]: how well a partial of idle note i coincides with a partial of ringing note j */
    int lite_div, phase, dec;
    double hL[4], hR[4]; int hphase;   /* history of physics outputs for the decimated-physics interpolator */
    /* decimator */
    int ntaps;
    double *taps, *histL, *histR;
    uint64_t rng;
    /* 3D wave propagation around the instrument */
    Air *air;
    int air_d, air_Ka, air_nb, air_pr[2];
    float *air_phi, *air_vz;                 /* board-column x plate-mode shape matrix, driven column velocities */
    double air_prev[2], air_cur[2];
    Conv *conv; float *conv_x; int conv_nin, conv_lat;   /* precomputed radiation (air_enable = 2): responses of the grid convolved with the mode velocities */
    Conv *room; double air_fxc;               /* room reflections (convolved with the output); crossover of the 3D model */
    /* listening position changed while playing (piano_set_view): the new radiation and room, crossfaded in by the audio thread */
    struct View *_Atomic view_next, *_Atomic view_done; atomic_int view_busy;
    PianoParams view_par; int view_par_set;       /* the listening position the current radiation was computed for (worker thread only) */
    struct View *view; int view_left, room_left;  /* audio thread: the change being faded in, samples of fade left (radiation, room) */
    Conv *room_old;
    Biquad xo[2][2][2];                      /* crossover: [0] low pass of the grid output, [1] high pass of the Rayleigh output; [channel][section] */
    double *dly[2]; int dly_n, dly_pos;      /* Rayleigh path delay: the grid output lags by d-1 physics steps */
    float *zphi; int kick; double mech_dq[MECH_NZ];   /* ... and the case deflection of each zone (sum of resonator displacements) that pushes on the rim */                   /* mode shapes where the action noises enter the board (key bed / pedal lyre through the case); a knock happened */
    double mech_src[MECH_NZ], mech_int[MECH_NZ]; int mz_cell[MECH_NZ][3];     /* action noise as acoustic sources in the grid: zone signal, its integral, source cell */
    Biquad mhp[2][2]; double mlp[2], *mdl[2]; int mdl_n, mdl_pos;               /* direct (high-frequency) part: delay, diffraction shadow, crossover high pass */
    double mshelf_a, mshelf_g;
#ifdef PIANO_GPU
    AirGpu *gpu; int gsrc_zone[MECH_NZ], ngsrc;      /* GPU solver: the zones that have a source cell */
    struct AirRaw { double rl, rr, ml, mr; int air; } *raw; float *gprobe; int raw_cap, nraw;
    char shot_dir[256]; double shot_t[32]; int gdim[3], nshot, shot_next, gchunk, view_j, view_k0, view_kmic; float view_mark[2][3];   /* wave-field snapshots (AIR_SHOT=dir:t1,t2,...) */
#endif
};

/* --------------------------------------------------------------------- rng */
static uint64_t rng_next(uint64_t *s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return *s = x; }
static double rng_u(uint64_t *s) { return ((rng_next(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static double rng_n(uint64_t *s) { return sqrt(-2.0 * log(rng_u(s))) * cos(2 * PI * rng_u(s)); }

static double interp(const double *xs, const double *ys, int n, double x) {
    if (x <= xs[0]) return ys[0];
    for (int i = 1; i < n; i++) if (x <= xs[i]) { double u = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] + u * (ys[i] - ys[i - 1]); }
    return ys[n - 1];
}

/* --------------------------------------------------------- string physics */
/* n-th root alpha of the clamped-clamped tensioned beam eigenproblem
 *   symmetric   (n odd) : alpha sin z + beta tanh(beta L/2) cos z = 0
 *   antisymmetric (even): beta sin z - alpha tanh(beta L/2) cos z = 0
 * z = alpha L/2, beta^2 = alpha^2 + T/EI.  omega^2 = (EI alpha^4 + T alpha^2)/mu. */
static double clamped_alpha(int n, double L, double T, double EI) {
    double b0 = T / EI, h = 0.5 * L, lo = n * PI / 2, hi = lo + PI / 2;
    int sym = n & 1;
    double flo = 0;
    for (int it = 0; it < 100; it++) {
        double z = 0.5 * (lo + hi), al = z / h, be = sqrt(al * al + b0), th = tanh(be * h);
        double f = sym ? al * sin(z) + be * th * cos(z) : be * sin(z) - al * th * cos(z);
        if (it == 0) {   /* sign at lower end */
            double al0 = lo / h, be0 = sqrt(al0 * al0 + b0), th0 = tanh(be0 * h);
            flo = sym ? al0 * sin(lo) + be0 * th0 * cos(lo) : be0 * sin(lo) - al0 * th0 * cos(lo);
        }
        if ((f > 0) == (flo > 0)) lo = z; else hi = z;
    }
    return 0.5 * (lo + hi) / h;
}
static double mode_omega(int n, double L, double T, double EI, double mu) {
    double al = clamped_alpha(n, L, T, EI);
    return sqrt((EI * al * al * al * al + T * al * al) / mu);
}

/* ------------------------------------------------------------ construction */
/* Speaking length of note (m) - modelled on a concert grand scale. */
static double scale_length(double m) {
    /* plain-string lengths follow from the measured inharmonicity B = pi E T / (64 rho^2 L^6 f^4) of a Steinway grand */
    static const double xs[] = {21, 36, 48, 55, 60, 72, 79, 84, 96, 108};
    static const double ls[] = {1.98, 1.55, 1.05, 0.853, 0.66, 0.335, 0.243, 0.184, 0.0997, 0.0546};
    double lx[10]; for (int i = 0; i < 10; i++) lx[i] = log(ls[i]);
    return exp(interp(xs, lx, 10, m));
}
static double hammer_mass(double m) {
    /* effective hammer mass at the contact point: about 12 g in the bass to 6 g in the treble (Hall; Askenfelt & Jansson) - heavier than
       a string in the treble, which is what makes the fundamental dominate there (the pulse spans a whole fundamental period) */
    static const double xs[] = {21, 36, 60, 84, 108}, ys[] = {12.0e-3, 10.5e-3, 8.0e-3, 6.5e-3, 6.0e-3};
    return interp(xs, ys, 5, m);
}
static const double REG_NODE[PIANO_NREG] = {28, 39, 52, 64, 76, 88, 102};
static double reg_interp(const double *v, double m) {       /* piecewise linear across register nodes, clamped */
    if (m <= REG_NODE[0]) return v[0];
    for (int i = 1; i < PIANO_NREG; i++) if (m <= REG_NODE[i]) { double u = (m - REG_NODE[i - 1]) / (REG_NODE[i] - REG_NODE[i - 1]); return v[i - 1] + u * (v[i] - v[i - 1]); }
    return v[PIANO_NREG - 1];
}
static double reg_interp_log(const double *v, double m) {
    double l[PIANO_NREG]; for (int i = 0; i < PIANO_NREG; i++) l[i] = log(v[i]);
    return exp(reg_interp(l, m));
}
/* Effective longitudinal wave speed sqrt(EA/mu) (m/s) read off the first strong off-grid (longitudinal) line of the recordings:
 * wound strings are heavy for their axial stiffness, plain steel is sqrt(E/rho). */
static double long_cL(double m) {
    static const double xs[] = {21, 24, 31, 36, 43, 48, 49}, ys[] = {3600, 3834, 4157, 3873, 4624, 4950, 5050};
    return interp(xs, ys, 7, m);
}

static double stretch_cents(double m) {   /* tuning of the sounding fundamental vs equal temperament (measured, Steinway D) */
    static const double xs[] = {21, 28, 36, 48, 55, 60, 67, 72, 79, 84, 96, 108};
    static const double ys[] = {-8, -4, -1, 0.5, 4, 3, 3.5, 3.2, 4, 8, 14.4, 24};
    return interp(xs, ys, 12, m);
}

static void string_alloc(String *s, int nm) {
    s->nm = nm;
    s->buf = calloc((size_t)nm * 19, sizeof(double));
    double *b = s->buf;
    s->w = b; b += nm; s->A00 = b; b += nm; s->A01 = b; b += nm; s->A10 = b; b += nm; s->A11 = b; b += nm;
    s->B0 = b; b += nm; s->B1 = b; b += nm; s->ph = b; b += nm; s->hb = b; b += nm; s->cb = b; b += nm;
    s->sl = b; b += nm; s->dsd = b; b += nm; s->dfac = b; b += nm; s->q = b; b += nm; s->v = b; b += nm; s->kk = b; b += nm; s->kdw = b; b += nm; s->iw = b; b += nm; s->pk = b;
}

static void osc_coeffs(double w, double sg, double dt, double *a00, double *a01, double *a10, double *a11, double *b0, double *b1) {
    if (sg > 0.9 * w) sg = 0.9 * w;
    double wd = sqrt(w * w - sg * sg), e = exp(-sg * dt), c = cos(wd * dt), s = sin(wd * dt);
    *a00 = e * (c + sg * s / wd); *a01 = e * s / wd;
    *a10 = -e * (w * w / wd) * s; *a11 = e * (c - sg * s / wd);
    *b0 = (1.0 - *a00) / (w * w); *b1 = -*a10 / (w * w);
}

static void build_string(Piano *P, Note *nt, String *s, double f_target, double hoff, double eif) {
    const PianoParams *pp = &P->par;
    const double EI = nt->EI * eif;          /* this wire's own stiffness */
    double T0 = nt->wound ? pp->tension_wound : pp->tension_plain;
    double Tlo = 0.4 * T0, Thi = 2.5 * T0;
    for (int it = 0; it < 70; it++) {   /* "tune" the string: adjust tension so the fundamental hits f_target */
        double T = 0.5 * (Tlo + Thi);
        double f = mode_omega(1, nt->L, T, EI, nt->mu) / (2 * PI);
        if (f < f_target) Tlo = T; else Thi = T;
    }
    s->T = 0.5 * (Tlo + Thi);
    s->hoff = hoff;
    s->xd_rel = 1.0 + pp->damper_jitter * rng_n(&P->rng) / (nt->xd * nt->L);
    double wt[512]; int nm = 0, nlite = 0;
    int nmax = (int)pp->string_nmax; if (nmax > 500) nmax = 500;
    for (int n = 1; n <= nmax; n++) {
        double w = mode_omega(n, nt->L, s->T, EI, nt->mu);
        if (w / (2 * PI) > pp->string_fmax || w * P->dt > 2.6) break;
        wt[nm++] = w;
        if (n <= pp->lite_nmax && w / (2 * PI) <= pp->lite_fmax) nlite = n;
    }
    if (nm < 1) { nm = 1; wt[0] = mode_omega(1, nt->L, s->T, EI, nt->mu); }
    if (nlite < 1) nlite = 1; if (nlite > nm) nlite = nm;
    /* the agraffe / capo end is held by the iron frame, which gives a little: conductance G_f0 (f / 1 kHz)^2 there takes 2 f1 Zs G_f per second
       from each mode (one lossy end).  Proportional to f1, so it is the treble that loses most: its partials die within a few tenths of a second */
    const double fl = 2.0 * (wt[0] / (2 * PI)) * nt->Zs * pp->frame_G0;
    string_alloc(s, nm); s->nlite = nlite; s->nact = nm;
    s->nkc = 0; while (s->nkc < nm && wt[s->nkc] / (2 * PI) < pp->kc_fmax) s->nkc++;
    double dt = P->dt, mass = nt->mu * nt->L;
    double Rd;
    {   const double xs[] = {24, 36, 48, 60, 72, 84}, ys[] = {pp->damper_r24, pp->damper_r36, pp->damper_r48, pp->damper_r60, pp->damper_r72, pp->damper_r84};
        Rd = interp(xs, ys, 6, nt->midi) * nt->Zs;
    }
    s->g = 0;
    for (int j = 0; j < nm; j++) {
        int n = j + 1; double w = wt[j], fk = w / (2 * PI) / 1000.0;
        double sg = nt->wound ? pp->wound_loss_mult * (pp->loss_a0 * pp->wound_a0_scale + pp->loss_a1 * fk + pp->loss_a2 * fk * fk) : pp->loss_a0 + pp->loss_a1 * fk + pp->loss_a2 * fk * fk;
        sg += fl * fk * fk;
        s->w[j] = w;
        osc_coeffs(w, sg, dt, &s->A00[j], &s->A01[j], &s->A10[j], &s->A11[j], &s->B0[j], &s->B1[j]);
        s->ph[j] = sin(n * PI * nt->a);
        s->hb[j] = 2.0 / mass * s->ph[j];
        s->cb[j] = 2.0 * ((n & 1) ? 1.0 : -1.0) / (n * PI);
        s->sl[j] = ((n & 1) ? -1.0 : 1.0) * n * PI / nt->L;
        /* felt of width w centred at x_d (per-string position): damping ~ mean of sin^2 over the contact = 1/2 - 1/2 cos(2 n pi x_d) sinc(n pi w / L) */
        double xd = nt->xd * s->xd_rel, arg = n * PI * (nt->wound ? pp->damper_width_wound : pp->damper_width) / nt->L, sinc = arg > 1e-9 ? sin(arg) / arg : 1.0;
        {   const double cs = cos(2 * n * PI * xd) * sinc, kr = n * PI * pp->damper_rot;
            s->dsd[j] = Rd / mass * ((0.5 - 0.5 * cs) + kr * kr * (0.5 + 0.5 * cs));   /* displacement + slope (shear) grip, averaged over the felt */
        }
        if (pp->damper_fhi > 0) s->dsd[j] /= 1.0 + (fk * 1000.0 / pp->damper_fhi) * (fk * 1000.0 / pp->damper_fhi);   /* the felt grips high partials less (compliant contact) */
        s->dfac[j] = 1.0;
        s->kk[j] = (n * PI / nt->L) * (n * PI / nt->L);
        s->iw[j] = 1.0 / w;
        s->kdw[j] = s->kk[j] * dt / (2.0 * w);   /* phase advance per unit (dT/mu): d_theta = (dT/mu) k^2 dt / (2 w) */
        s->g += s->ph[j] * s->hb[j] * s->B0[j];
    }
    /* sub-rate coefficients for idle strings: advanced once every lite_div physics steps */
    { int D = P->lite_div; double dtl = dt * D;
      s->sbuf = calloc((size_t)s->nlite * 7, sizeof(double)); double *b = s->sbuf;
      s->sA00 = b; b += s->nlite; s->sA01 = b; b += s->nlite; s->sA10 = b; b += s->nlite; s->sA11 = b; b += s->nlite; s->sB0 = b; b += s->nlite; s->sB1 = b; b += s->nlite; s->sdf = b;
      for (int j = 0; j < s->nlite; j++) {
          double w = s->w[j], fk = w / (2 * PI) / 1000.0;
          double sg = nt->wound ? pp->wound_loss_mult * (pp->loss_a0 * pp->wound_a0_scale + pp->loss_a1 * fk + pp->loss_a2 * fk * fk) : pp->loss_a0 + pp->loss_a1 * fk + pp->loss_a2 * fk * fk;
          sg += fl * fk * fk;
          osc_coeffs(w, sg, dtl, &s->sA00[j], &s->sA01[j], &s->sA10[j], &s->sA11[j], &s->sB0[j], &s->sB1[j]);
          s->sdf[j] = 1.0;
      } }
    /* longitudinal modes: omega_k = k pi c_L / L, c_L = sqrt(EA/mu).  Driven by -(EA pi^3 k / (4 mu L^3)) S_k with
       S_k = sum_{n+m=k} n m q_n q_m + 2 sum_n n (n+k) q_n q_{n+k} (see long_force()). */
    s->nl = 0; s->nt = 0;
    if (pp->long_enable > 0.5 && nt->midi < pp->long_top) {
        double cL = sqrt(nt->EA / nt->mu), wl1 = PI * cL / nt->L;
        int kmax = (int)pp->long_nmax; if (kmax > 24) kmax = 24;
        int nl = 0; while (nl < kmax && (nl + 1) * wl1 / (2 * PI) < 14000.0 && (nl + 1) * wl1 * P->dt < 2.5) nl++;
        if (nl > 0) {
            s->nl = nl; s->nt = nm < (int)pp->long_nt ? nm : (int)pp->long_nt;
            s->lbuf = calloc((size_t)nl * 11, sizeof(double)); double *b = s->lbuf;
            s->lw = b; b += nl; s->lA00 = b; b += nl; s->lA01 = b; b += nl; s->lA10 = b; b += nl; s->lA11 = b; b += nl;
            s->lB0 = b; b += nl; s->lB1 = b; b += nl; s->lc = b; b += nl; s->lsl = b; b += nl; s->lz = b; b += nl; s->lv = b;
            for (int k = 1; k <= nl; k++) {
                int j = k - 1; double w = k * wl1;
                s->lw[j] = w;
                osc_coeffs(w, pp->long_sigma, dt, &s->lA00[j], &s->lA01[j], &s->lA10[j], &s->lA11[j], &s->lB0[j], &s->lB1[j]);
                s->lc[j] = -(nt->EA * PI * PI * PI * k) / (4.0 * nt->mu * nt->L * nt->L * nt->L);
                s->lsl[j] = ((k & 1) ? -1.0 : 1.0) * k * PI / nt->L;           /* d(xi_k)/dx at the bridge end, times EA gives force */
            }
        }
    }
    /* horizontal polarisation of the lowest modes: same shape, frequency slightly off, loss without the bridge term */
    s->nh = 0;
    if (pp->polar_enable > 0.5) {
        int nh = (int)pp->polar_nmax < nm ? (int)pp->polar_nmax : nm;
        while (nh > 0 && wt[nh - 1] / (2 * PI) > pp->polar_fmax) nh--;
        if (nh > 0) {
            s->nh = nh;
            s->hbuf = calloc((size_t)nh * 9, sizeof(double)); double *b = s->hbuf;
            s->hA00 = b; b += nh; s->hA01 = b; b += nh; s->hA10 = b; b += nh; s->hA11 = b; b += nh; s->hB0 = b; b += nh; s->hB1 = b; b += nh; s->hq = b; b += nh; s->hv = b;
            double detune = pp->polar_detune * rng_n(&P->rng) / 1200.0 * log(2.0);
            for (int j = 0; j < nh; j++) {
                double w = wt[j] * exp(detune), fk = wt[j] / (2 * PI) / 1000.0;
                double sg = nt->wound ? pp->wound_loss_mult * (pp->loss_a0 * pp->wound_a0_scale + pp->loss_a1 * fk + pp->loss_a2 * fk * fk) : pp->loss_a0 + pp->loss_a1 * fk + pp->loss_a2 * fk * fk;
                sg += fl * fk * fk;
                osc_coeffs(w, sg, dt, &s->hA00[j], &s->hA01[j], &s->hA10[j], &s->hA11[j], &s->hB0[j], &s->hB1[j]);
            }
        }
    }
}

/* ------------------------------------------------------------- plate setup */
/* Position of a note's foot on the bridge: treble bridge for MIDI >= wound_below+1 ... , bass bridge below the break (straight lines in board coordinates). */
static void note_position(const PianoParams *pp, int midi, double *x, double *y) {
    double u;
    if (midi >= pp->wound_below) { u = (108.0 - midi) / (108.0 - pp->wound_below); *x = pp->tb_x0 + (pp->tb_x1 - pp->tb_x0) * u; *y = pp->tb_y0 + (pp->tb_y1 - pp->tb_y0) * u; }
    else { u = (pp->wound_below - 1.0 - midi) / (pp->wound_below - 1.0 - 21.0); *x = pp->bb_x0 + (pp->bb_x1 - pp->bb_x0) * u; *y = pp->bb_y0 + (pp->bb_y1 - pp->bb_y0) * u; }
}

typedef struct { double f; int m, n; } PlateMode;
static int cmp_mode(const void *a, const void *b) { double x = ((const PlateMode *)a)->f, y = ((const PlateMode *)b)->f; return (x > y) - (x < y); }

/* The pressure each board mode radiates to the two microphones: the Rayleigh integral over the board surface (direct path + reflection
 * from the raised lid + the out-of-phase radiation of the underside), as coefficients on the mode's velocity and displacement.  It depends
 * on the listening position only, so piano_set_view recomputes it while playing; the modes are shared out over threads. */
typedef struct { const PianoParams *pp; const Plate *pl; float *out[4]; int t, nt; } RadJob;
static void *rad_run(void *arg) {
    const RadJob *J = arg; const PianoParams *pp = J->pp; const Plate *pl = J->pl;
    const double a = pp->board_a, b = pp->board_b;
    /* microphones and the lid's mirror images */
    double mic[2][3] = {{pp->micl_x, pp->micl_y, pp->micl_z}, {pp->micr_x, pp->micr_y, pp->micr_z}}, mim[2][3];
    const double th = pp->lid_angle * PI / 180.0, nx = -sin(th), nz = cos(th), p0z = pp->lid_hinge_z;
    for (int c = 0; c < 2; c++) {          /* mirror the microphone across the lid plane through (0,*,hinge_z) with normal (nx,0,nz) */
        double d = (mic[c][0]) * nx + (mic[c][2] - p0z) * nz;
        mim[c][0] = mic[c][0] - 2 * d * nx; mim[c][1] = mic[c][1]; mim[c][2] = mic[c][2] - 2 * d * nz;
    }
    const double rho0 = 1.2, c_air = 343.0;
    for (int k = J->t; k < pl->K; k += J->nt) {      /* interleaved: the high modes need the finest grids */
        const int mk = pl->mm[k], nk = pl->nn[k];
        double fr = pl->fhz[k], w = 2 * PI * fr, kw = w / c_air;
        /* Rayleigh integral over the board: cells fine enough for both the acoustic wavelength and the plate mode */
        double lam_air = c_air / fr, lam_x = 2 * a / mk, lam_y = 2 * b / nk;
        double dxc = lam_air / pp->rad_grid; if (dxc > lam_x / 8) dxc = lam_x / 8; if (dxc > lam_y / 8) dxc = lam_y / 8; if (dxc < 0.004) dxc = 0.004;
        int ncx = (int)ceil(a / dxc), ncy = (int)ceil(b / dxc); double dA = (a / ncx) * (b / ncy);
        const double cd = cos(kw * pp->under_delta), sd = sin(kw * pp->under_delta);
        double cre[2] = {0, 0}, cim[2] = {0, 0};
        for (int iy = 0; iy < ncy; iy++) {
            double y = (iy + 0.5) * b / ncy, sy = sin(nk * PI * y / b);
            for (int ix = 0; ix < ncx; ix++) {
                double x = (ix + 0.5) * a / ncx, phi = 2.0 * sin(mk * PI * x / a) * sy;
                for (int c = 0; c < 2; c++) {
                    double dx = mic[c][0] - x, dy = mic[c][1] - y, dz = mic[c][2];
                    double r = sqrt(dx * dx + dy * dy + dz * dz), cr = cos(kw * r), sr = sin(kw * r);
                    double re = cr / r, im = -sr / r;                                          /* e^{-ikr}/r */
                    if (pp->lid_on > 0.5) {
                        double ex = mim[c][0] - x, ey = mim[c][1] - y, ez = mim[c][2];
                        double rl = sqrt(ex * ex + ey * ey + ez * ez);
                        re += pp->lid_refl * cos(kw * rl) / rl; im -= pp->lid_refl * sin(kw * rl) / rl;
                    }
                    double rb = r + pp->under_delta;                                           /* underside: opposite sign, longer path */
                    re -= pp->under_beta * (cr * cd - sr * sd) / rb; im += pp->under_beta * (sr * cd + cr * sd) / rb;
                    cre[c] += phi * re * dA; cim[c] += phi * im * dA;
                }
            }
        }
        /* C = (i w rho0 / 2 pi) * sum;  pressure = Re[C (v + i w p)] = Re(C) v - w Im(C) p */
        double scale = w * rho0 / (2 * PI), tv[2], tp[2];
        for (int c = 0; c < 2; c++) {
            double Cre = -scale * cim[c], Cim = scale * cre[c];                               /* i * (cre + i cim) */
            tv[c] = Cre; tp[c] = -w * Cim;
        }
        double rad = 1.0;
        {   /* optional remaining voicing correction (dB at half-octave nodes); ideally ~0 now that radiation is computed */
            const double *rd = pp->air_enable > 0.5 ? &pp->arad_db0 : &pp->rad_db0;      /* the 3D model has its own residual voicing */
            double pos = 2.0 * log2(fr / 31.5); if (pos < 0) pos = 0; if (pos > PIANO_NRAD - 1.001) pos = PIANO_NRAD - 1.001;
            int i0 = (int)pos; double u = pos - i0;
            rad = pow(10.0, ((1 - u) * rd[i0] + u * rd[i0 + 1]) / 20.0);
        }
        /* tv v + tp p is the pressure of the mode ringing at its own frequency (v = i w x, -w^2 x = acceleration); as the general form
           per acceleration a and its rate of change j it reads (tp / -w^2) a + (tv / -w^2) j */
        const double iw2 = -1.0 / (w * w);
        J->out[0][k] = (float)(rad * tv[0] * iw2); J->out[1][k] = (float)(rad * tp[0] * iw2); J->out[2][k] = (float)(rad * tv[1] * iw2); J->out[3][k] = (float)(rad * tp[1] * iw2);
    }
    return NULL;
}
static void plate_radiation(const PianoParams *pp, const Plate *pl, float *Lv, float *Lp, float *Rv, float *Rp) {
    int nt = 4;
#if defined(__APPLE__)
    { int ncpu = 0; size_t sz = sizeof ncpu; if (sysctlbyname("hw.physicalcpu", &ncpu, &sz, NULL, 0) == 0 && ncpu > 0) nt = ncpu > 8 ? 8 : ncpu; }
#endif
    RadJob J[8]; pthread_t th[8];
    for (int t = 0; t < nt; t++) { J[t] = (RadJob){pp, pl, {Lv, Lp, Rv, Rp}, t, nt}; if (t) pthread_create(&th[t], NULL, rad_run, &J[t]); }
    rad_run(&J[0]);
    for (int t = 1; t < nt; t++) pthread_join(th[t], NULL);
}

/* Soundboard: orthotropic rectangular plate (simply supported modes sin(m pi x/a) sin(n pi y/b), dispersion
 *   w^2 = Dx kx^4 + 2 H kx^2 ky^2 + Dy ky^4,  Dx,Dy = D/(rho h)),  with an added foundation stiffness for the crown/rim.
 * Each note sits at its own point on a bridge, so its coupling to every mode, and hence its mobility, is position dependent.
 * The radiated pressure of each mode at each microphone is the Rayleigh integral over the board surface (direct path + reflection from the
 * raised lid + the out-of-phase radiation of the underside), giving every mode a complex radiation coefficient. */
static void build_plate(Piano *P) {
    const PianoParams *pp = &P->par; Plate *pl = &P->plate;
    const double a = pp->board_a, b = pp->board_b, Dx = pp->plate_dx, Dy = pp->plate_dy, H = pp->plate_hfac * sqrt(Dx * Dy);
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)(pp->plate_seed * 7919 + 1); for (int i = 0; i < 8; i++) rng_next(&rng);
    int cap = 20000, K = 0; PlateMode *md = malloc(sizeof(PlateMode) * cap);
    for (int m = 1; m < 200; m++) for (int n = 1; n < 200; n++) {
        const double sh = pp->plate_clamped > 0.5 ? 0.5 : 0.0;
        double kx = (m + sh) * PI / a, ky = (n + sh) * PI / b;
        double f = sqrt(Dx * kx * kx * kx * kx + 2 * H * kx * kx * ky * ky + Dy * ky * ky * ky * ky) / (2 * PI);
        f = sqrt(f * f + pp->plate_fstiff * pp->plate_fstiff);
        f *= 1.0 + pp->plate_irreg * rng_n(&rng);
        if (f < pp->plate_fmax && K < cap) { md[K].f = f; md[K].m = m; md[K].n = n; K++; }
    }
    qsort(md, K, sizeof(PlateMode), cmp_mode);
    pl->K = K;
    size_t sz = sizeof(float) * K;
    pl->invM = malloc(sz);
    pl->A00 = malloc(sz); pl->A01 = malloc(sz); pl->A10 = malloc(sz); pl->A11 = malloc(sz); pl->B0 = malloc(sz); pl->B1 = malloc(sz);
    pl->p = calloc(K, sizeof(float)); pl->pv = calloc(K, sizeof(float)); pl->d = calloc(K, sizeof(float)); pl->dl = calloc(K, sizeof(float)); pl->dl0 = calloc(K, sizeof(float));
    pl->psiLv = malloc(sz); pl->psiLp = malloc(sz); pl->psiRv = malloc(sz); pl->psiRp = malloc(sz);
    pl->W2 = malloc(sz); pl->S2 = malloc(sz); pl->ap = calloc(K, sizeof(float));
    double *fk = malloc(sizeof(double) * K); for (int k = 0; k < K; k++) fk[k] = md[k].f;
    P->plate_f = fk;
    pl->fhz = malloc(sizeof(double) * K); memcpy(pl->fhz, fk, sizeof(double) * K);
    pl->mm = malloc(sizeof(int) * K); pl->nn = malloc(sizeof(int) * K); for (int k = 0; k < K; k++) { pl->mm[k] = md[k].m; pl->nn[k] = md[k].n; }
    for (int k = 0; k < K; k++) {
        double fr = md[k].f, w = 2 * PI * fr;
        /* local modal density from the neighbouring modes -> modal mass from the calibrated mean bridge conductance G(f) */
        int k0 = k - 6 < 0 ? 0 : k - 6, k1 = k + 6 >= K ? K - 1 : k + 6;
        double dens = (k1 - k0) / (md[k1].f - md[k0].f + 1e-9);
        double G = pp->plate_G0 * pow((fr > pp->plate_G_knee ? fr : pp->plate_G_knee) / 1000.0, pp->plate_G_tilt);
        double M = dens / (4.0 * G);
        pl->invM[k] = (float)(1.0 / M);
        double zeta = pp->plate_zeta0 + pp->plate_zeta1 * fr + pp->plate_zeta_lf * (150.0 / fr) * (150.0 / fr);
        double a00, a01, a10, a11, b0, b1;
        osc_coeffs(w, zeta * w, P->dt, &a00, &a01, &a10, &a11, &b0, &b1);
        pl->W2[k] = (float)(w * w); pl->S2[k] = (float)(2.0 * fmin(zeta * w, 0.9 * w));   /* (as osc_coeffs limits it) */
        pl->A00[k] = (float)a00; pl->A01[k] = (float)a01; pl->A10[k] = (float)a10; pl->A11[k] = (float)a11; pl->B0[k] = (float)b0; pl->B1[k] = (float)b1;
    }
    plate_radiation(pp, pl, pl->psiLv, pl->psiLp, pl->psiRv, pl->psiRp);
    P->view_par = *pp; P->view_par_set = 1;
    /* each note's coupling to every mode: the mode shape at the note's point on its bridge */
    for (int i = 0; i < NK; i++) {
        Note *nt = &P->note[i]; double x, y, dxb, dyb; note_position(pp, nt->midi, &x, &y);
        {   /* direction of the bridge at this note */
            double xa, ya; note_position(pp, nt->midi + (nt->midi < 108 ? 1 : -1), &xa, &ya);
            dxb = xa - x; dyb = ya - y; double nrm = sqrt(dxb * dxb + dyb * dyb) + 1e-12; dxb /= nrm; dyb /= nrm;
        }
        nt->phi = malloc(sizeof(float) * K);
        const int NS = 9;                               /* the string drives the board through the bridge foot: average the mode shape over its length */
        for (int k = 0; k < K; k++) {
            double acc = 0;
            for (int j = 0; j < NS; j++) {
                double t = (j / (NS - 1.0) - 0.5) * pp->bridge_foot, xx = x + t * dxb, yy = y + t * dyb;
                acc += 2.0 * sin(md[k].m * PI * xx / a) * sin(md[k].n * PI * yy / b);
            }
            nt->phi[k] = (float)(acc / NS);
        }
    }
    /* where the action's knocks enter the board: through the case at the front edge (key bed under the key zone; pedal lyre in the middle) */
    P->zphi = calloc((size_t)MECH_NZ * K, sizeof(float));
    for (int z = 0; z < 5; z++) {
        double x = z < 4 ? a * (z + 0.5) / 4.0 : 0.5 * a, y = 0.06;
        for (int k = 0; k < K; k++) P->zphi[(size_t)z * K + k] = (float)(2.0 * sin(md[k].m * PI * x / a) * sin(md[k].n * PI * y / b));
    }
    free(md);
    /* lite ranges: plate modes within a window around each partial of the idle string */
    for (int i = 0; i < NK; i++) {
        Note *nt = &P->note[i]; String *st = &nt->s[0];
        nt->nrange = 0;
        for (int j = 0; j < st->nlite; j++) {
            double f = st->w[j] / (2 * PI), W = pp->lite_bw + 3.0 * (pp->plate_zeta0 + pp->plate_zeta1 * f) * f;
            int k0 = 0, k1 = 0;
            while (k0 < K && fk[k0] < f - W) k0++;
            k1 = k0; while (k1 < K && fk[k1] <= f + W) k1++;
            if (k1 <= k0) continue;
            if (nt->nrange && k0 <= nt->kr1[nt->nrange - 1]) { if (k1 > nt->kr1[nt->nrange - 1]) nt->kr1[nt->nrange - 1] = k1; }
            else if (nt->nrange < MAXRANGES) { nt->kr0[nt->nrange] = k0; nt->kr1[nt->nrange] = k1; nt->nrange++; }
        }
    }
    free(fk); P->plate_f = NULL;
}


/* ------------------------------------------------ 3D wave propagation around the instrument */
/* The soundboard is a thin moving sheet in a voxel model of the instrument: rim, key bed and cheek blocks, the cast-iron plate with its
 * struts and windows, the raised lid, the floor.  Its vertical velocity field is the plate-mode sum  w'(x,y,t) = sum_k phi_k(x,y) v_k(t)
 * of the modal soundboard, so the air above and below the board is driven directly and everything else (the board radiating from both
 * faces with opposite sign, diffraction around the rim, reflections from lid, frame and floor, the cavity under the board) is
 * computed by the wave equation instead of being modelled.  The grid is accurate to about 8 cells per wavelength, so it handles the
 * range below the crossover frequency; above it the board is a geometric radiator and the Rayleigh integral (direct sound, lid image,
 * underside) is used.  The two are joined with a Linkwitz-Riley 4th order crossover. */
static void biquad_lr(Biquad *b, double fc, double fs, int hp) {
    const double K = tan(PI * fc / fs), Q = 0.70710678118654752, nrm = 1.0 / (1.0 + K / Q + K * K);
    if (hp) { b->b0 = nrm; b->b1 = -2 * nrm; b->b2 = nrm; } else { b->b0 = K * K * nrm; b->b1 = 2 * b->b0; b->b2 = b->b0; }
    b->a1 = 2 * (K * K - 1) * nrm; b->a2 = (1 - K / Q + K * K) * nrm; b->z1 = b->z2 = 0;
}
static double biquad_run(Biquad *b, double x) { double y = b->b0 * x + b->z1; b->z1 = b->b1 * x - b->a1 * y + b->z2; b->z2 = b->b2 * x - b->a2 * y; return y; }

static void scn_box(Air *A, int nx, int ny, int nz, double ox, double oy, double oz, double dx, double x0, double x1, double y0, double y1, double z0, double z1, int m) {
    int i0 = (int)floor((x0 - ox) / dx), i1 = (int)ceil((x1 - ox) / dx) + 1, j0 = (int)floor((y0 - oy) / dx), j1 = (int)ceil((y1 - oy) / dx) + 1, k0 = (int)floor((z0 - oz) / dx), k1 = (int)ceil((z1 - oz) / dx) + 1;
    if (i0 < 1) i0 = 1; if (i1 > nx) i1 = nx; if (j0 < 1) j0 = 1; if (j1 > ny) j1 = ny; if (k0 < 1) k0 = 1; if (k1 > nz) k1 = nz;
    for (int i = i0; i <= i1; i++) { double xc = ox + (i - 0.5) * dx; if (xc < x0 || xc >= x1) continue;
        for (int j = j0; j <= j1; j++) { double yc = oy + (j - 0.5) * dx; if (yc < y0 || yc >= y1) continue;
            for (int k = k0; k <= k1; k++) { double zc = oz + (k - 0.5) * dx; if (zc < z0 || zc >= z1) continue; air_set_cell(A, i, j, k, m); } } }
}

static double arad_gain(const PianoParams *pp, double f) {           /* residual voicing of the radiating board (dB at half-octave nodes) */
    const double *rd = &pp->arad_db0; double pos = 2.0 * log2(f / 31.5); if (pos < 0) pos = 0; if (pos > PIANO_NRAD - 1.001) pos = PIANO_NRAD - 1.001;
    int i0 = (int)pos; double u = pos - i0; return pow(10.0, ((1 - u) * rd[i0] + u * rd[i0 + 1]) / 20.0);
}
static uint64_t fnv64(uint64_t h, const void *p, size_t n) { const unsigned char *b = p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; } return h; }

/* Responses of both microphones to every board mode and every noise source, by reciprocity: a unit volume source at the microphone
 * (spread like the probe that reads it), the board held rigid; the pressure difference across each board column is then the
 * microphone's response to that column moving, and the pressure at a noise cell its response to a source there.  The discrete
 * leapfrog operator is symmetric, so this is the same linear system the stepped grid solves (checked against it).
 * Layout H[(input * 2 + mic) * L + lag], lag in grid steps; inputs = Ka modes then MECH_NZ zones. */
static void air_responses(Piano *P, Air *A, int Ka, const float *phi0, int nb, int L, float *H) {
    const int nin = Ka + MECH_NZ; const double Q = 1.0;
    memset(H, 0, sizeof(float) * (size_t)nin * 2 * L);
    float *f = malloc(sizeof(float) * nb); double *acc = malloc(sizeof(double) * (Ka ? Ka : 1));
    for (int c = 0; c < 2; c++) {
        air_reset(A); air_probe_inject(A, P->air_pr[c], Q);
        for (int s = 0; s < L; s++) {
            air_step(A, NULL);
            air_column_force(A, f);                                   /* (p_below - p_above) dx^2 */
            if (s + 1 < L) {                                          /* a column velocity enters the cells beside it within its own step: lag s + 1 */
                for (int k = 0; k < Ka; k++) acc[k] = 0;
                for (int col = 0; col < nb; col++) { const float fc = f[col]; if (fc == 0.f) continue; const float *ph = phi0 + (size_t)col * Ka; for (int k = 0; k < Ka; k++) acc[k] += ph[k] * fc; }
                for (int k = 0; k < Ka; k++) H[((size_t)k * 2 + c) * L + s + 1] = (float)(-acc[k] / Q);
            }
            for (int z = 0; z < MECH_NZ; z++) if (P->mz_cell[z][0]) H[((size_t)(Ka + z) * 2 + c) * L + s] = (float)(air_pressure(A, P->mz_cell[z][0], P->mz_cell[z][1], P->mz_cell[z][2]) / Q);
            if ((s + 1) % (L / 10 > 0 ? L / 10 : 1) == 0) fprintf(stderr, "\rair: precomputing the radiation, microphone %d/2: %3d%%", c + 1, (int)(100.0 * (s + 1) / L));
        }
    }
    fprintf(stderr, "\n");
    free(f); free(acc);
}

static void air_build(Piano *P) {
    const PianoParams *pp = &P->par; Plate *pl = &P->plate;
    const double C = 343.0, a = pp->board_a, b = pp->board_b;
    int d = (int)floor(P->fs / pp->air_rate + 0.5); if (d < 1) d = 1;
    const double dta = d / P->fs, dx = C * sqrt(3.0) * dta / 0.99;
    const double fx = pp->air_fx > 0 ? pp->air_fx : (P->fs / d) / 14.0;
    const int np = (int)pp->air_npml, floor_on = pp->air_floor_beta >= 0 || pp->air_scene > 0.5;
    const double pad = np * dx + pp->air_pad, t = pp->air_rim_t, tn = tan(pp->lid_angle * PI / 180.0);
    const int ncx = (int)floor(a / dx + 0.5), ncy = (int)floor(b / dx + 0.5);
    const double Lx = ncx * dx, Ly = ncy * dx;
    const double mic[2][3] = {{pp->micl_x, pp->micl_y, pp->micl_z}, {pp->micr_x, pp->micr_y, pp->micr_z}};
    const int baffle = pp->air_scene > 0.5;
    double xlo = -t, xhi = Lx + t, ylo = pp->air_keybed_on > 0.5 && !baffle ? -0.5 : -t, yhi = Ly + t, zlo = baffle ? -2 * dx : (floor_on ? pp->air_floor_z - dx : pp->air_rim_bot), zhi = pp->lid_hinge_z + 0.1;
    for (int c = 0; c < 2; c++) {
        if (mic[c][0] < xlo) xlo = mic[c][0]; if (mic[c][0] > xhi) xhi = mic[c][0];
        if (mic[c][1] < ylo) ylo = mic[c][1]; if (mic[c][1] > yhi) yhi = mic[c][1];
        if (mic[c][2] < zlo) zlo = mic[c][2]; if (mic[c][2] > zhi) zhi = mic[c][2];
    }
    if (pp->lid_on > 0.5 && !baffle) { double xl = Lx + t + 0.05, zt = pp->lid_hinge_z + tn * xl + 0.08; if (xl > xhi) xhi = xl; if (zt > zhi) zhi = zt; }
    const int n0 = (int)ceil((pad - xlo) / dx), m0 = (int)ceil((pad - ylo) / dx), kb = (int)ceil((floor_on ? -zlo : pad - zlo) / dx) + 1;
    const double ox = -n0 * dx, oy = -m0 * dx, oz = -(kb - 0.5) * dx;
    const int nx = (int)ceil((xhi + pad - ox) / dx), ny = (int)ceil((yhi + pad - oy) / dx), nz = (int)ceil((zhi + pad - oz) / dx);
    AirConfig cf; air_config_default(&cf);
    cf.nx = nx; cf.ny = ny; cf.nz = nz; cf.dx = dx; cf.dt = dta; cf.npml = np; cf.rho = 1.2; cf.c = C;
    cf.pml[4] = floor_on ? 0 : 1;
    int nth = (int)pp->air_threads;
    if (nth < 1) {
        nth = 4;
#if defined(__APPLE__)
        int cores = 0; size_t sz = sizeof cores; if (sysctlbyname("hw.physicalcpu", &cores, &sz, NULL, 0) == 0 && cores > 0) nth = cores;
#endif
    }
    cf.nthreads = pp->air_gpu > 0.5 ? 1 : nth;
    Air *A = air_create(&cf);
    if (!A) return;
    air_set_beta(A, 1, pp->air_wall_beta); air_set_beta(A, 2, floor_on ? pp->air_floor_beta : 0.0); air_set_beta(A, 3, 0.005);
    const double rb = pp->air_rim_bot, rt = pp->lid_hinge_z;
    #define BOX(x0, x1, y0, y1, z0, z1, m) scn_box(A, nx, ny, nz, ox, oy, oz, dx, x0, x1, y0, y1, z0, z1, m)
    if (baffle) { air_set_beta(A, 1, 0.0); BOX(-1e3, 1e3, -1e3, 1e3, -1e3, -0.5 * dx, 1); }
    else if (floor_on) BOX(-1e3, 1e3, -1e3, 1e3, -1e3, oz + dx, 2);
    if (!baffle) {
    BOX(-t, 0, 0, Ly, rb, rt, 1); BOX(Lx, Lx + t, 0, Ly, rb, rt, 1); BOX(-t, Lx + t, Ly, Ly + t, rb, rt, 1);       /* bass-side rim (spine), treble-side rim (bentside), tail */
    BOX(-t, Lx + t, -t, 0, rb, 0.03, 1);                                                                              /* front rail */
    if (pp->air_keybed_on > 0.5) {
        BOX(-t, Lx + t, -0.5, -t, rb, rb + 0.05, 1);                                                                  /* key bed */
        BOX(-t, 0, -0.5, -t, rb, 0.02, 1); BOX(Lx, Lx + t, -0.5, -t, rb, 0.02, 1);                                   /* cheek blocks */
    }
    if (pp->air_frame_on > 0.5) {                                                                                      /* iron plate: rails, struts, cross bars */
        const double fz = pp->air_frame_z;
        for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) {
            double x = ox + (i - 0.5) * dx, y = oy + (j - 0.5) * dx;
            if (x < 0 || x >= Lx || y < 0 || y >= Ly) continue;
            int solid = x < 0.06 || x > Lx - 0.06 || y < 0.12 || y > Ly - 0.06;
            for (int s = 0; s < 4 && !solid; s++) solid = fabs(x - Lx * (0.18 + 0.22 * s)) < 0.03;
            if (!solid) solid = fabs(y - 0.28 * Ly) < 0.03 || fabs(y - 0.66 * Ly) < 0.03;
            if (solid) { int k = (int)floor((fz - oz) / dx) + 1; air_set_cell(A, i, j, k, 3); }
        }
    }
    }
    if (pp->lid_on > 0.5 && !baffle) {                                                                                /* lid hinged on the spine, free edge raised */
        for (int i = 1; i <= nx; i++) for (int j = 1; j <= ny; j++) {
            double x = ox + (i - 0.5) * dx, y = oy + (j - 0.5) * dx;
            if (x < -t || x > Lx + t + 0.05 || y < pp->air_lid_y0 || y >= Ly + t) continue;
            double zs = pp->lid_hinge_z + tn * (x < 0 ? 0 : x); int k = (int)floor((zs - oz) / dx) + 1;
            air_set_cell(A, i, j, k, 1); air_set_cell(A, i, j, k + 1, 1);
        }
    }
    const int ib0 = n0 + 1, jb0 = m0 + 1;                                                                              /* the board: one sheet of driven cells */
    for (int i = ib0; i < ib0 + ncx; i++) for (int j = jb0; j < jb0 + ncy; j++) air_set_cell(A, i, j, kb, 254);
    #undef BOX
    int nb = air_finalize(A);
    /* column x plate-mode shape matrix for the modes the grid can use */
    int Ka = 0; while (Ka < pl->K && pl->fhz[Ka] < pp->air_srcfac * fx) Ka++;
    P->air = A; P->air_d = d; P->air_Ka = Ka; P->air_nb = nb;
    P->air_phi = malloc(sizeof(float) * (size_t)nb * (Ka ? Ka : 1)); P->air_vz = calloc(nb, sizeof(float));
    double *mg = malloc(sizeof(double) * (Ka ? Ka : 1));
    for (int m = 0; m < Ka; m++) mg[m] = arad_gain(pp, pl->fhz[m]);   /* residual voicing of the radiating board, applied to the mode velocity like the Rayleigh path */
    for (int c = 0; c < nb; c++) {
        int i, j, k; air_column(A, c, &i, &j, &k);
        double x = (i - ib0 + 0.5) / ncx * a, y = (j - jb0 + 0.5) / ncy * b;
        for (int m = 0; m < Ka; m++) P->air_phi[(size_t)c * Ka + m] = (float)(mg[m] * 2.0 * sin(pl->mm[m] * PI * x / a) * sin(pl->nn[m] * PI * y / b));
    }
    free(mg);
    for (int c = 0; c < 2; c++) P->air_pr[c] = air_probe_add(A, mic[c][0] - ox, mic[c][1] - oy, mic[c][2] - oz);
    for (int c = 0; c < 2; c++) for (int s = 0; s < 2; s++) { biquad_lr(&P->xo[0][c][s], fx, P->fs, 0); biquad_lr(&P->xo[1][c][s], fx, P->fs, 1); }
    P->air_fxc = fx;
    const int pre = pp->air_enable > 1.5, cblk = pre ? (int)pp->air_block : 0, extra = cblk * d;   /* the convolution's output lags by one partition: delay the rest to match */
    P->dly_n = d / 2 + extra; for (int c = 0; c < 2; c++) P->dly[c] = calloc(P->dly_n + 1, sizeof(double));
    {   /* action noise sources: where the sound of each mechanism really starts */
        const double kx0 = 0.11, kw = Lx - 0.22, yk = pp->air_keybed_on > 0.5 ? -0.30 : -0.10;
        const double pos[MECH_NZ][3] = {{kx0 + kw * 0.125, yk, rb + 0.09}, {kx0 + kw * 0.375, yk, rb + 0.09}, {kx0 + kw * 0.625, yk, rb + 0.09}, {kx0 + kw * 0.875, yk, rb + 0.09},
                                       {0.5 * Lx, -0.35, floor_on ? pp->air_floor_z + 0.20 : rb - 0.25}, {0.5 * Lx, 0.5 * Ly, 0.03}};
        for (int z = 0; z < MECH_NZ; z++) {
            P->mz_cell[z][0] = P->mz_cell[z][1] = P->mz_cell[z][2] = 0;
            if (baffle) continue;
            int ci = (int)floor((pos[z][0] - ox) / dx) + 1, cj = (int)floor((pos[z][1] - oy) / dx) + 1, ck = (int)floor((pos[z][2] - oz) / dx) + 1, found = 0;
            for (int r = 0; r <= 3 && !found; r++) for (int di = -r; di <= r && !found; di++) for (int dj = -r; dj <= r && !found; dj++) for (int dk = -r; dk <= r && !found; dk++) {
                int i = ci + di, j = cj + dj, k = ck + dk;
                if (i < 1 || j < 1 || k < 1 || i > nx || j > ny || k > nz) continue;
                if (air_get_cell(A, i, j, k) == 0) { P->mz_cell[z][0] = i; P->mz_cell[z][1] = j; P->mz_cell[z][2] = k; found = 1; }
            }
        }
        const double a = 1.0 - exp(-2 * PI * pp->air_mech_f0 / P->fs);
        P->mshelf_a = a; P->mshelf_g = pow(10.0, pp->air_mech_hf_db / 20.0);
        for (int c = 0; c < 2; c++) for (int s = 0; s < 2; s++) biquad_lr(&P->mhp[c][s], fx, P->fs, 1);
        P->mdl_n = (int)(pp->air_mech_r0 / C * P->fs + 0.5) + extra; for (int c = 0; c < 2; c++) P->mdl[c] = calloc(P->mdl_n + 1, sizeof(double));
    }
#ifdef PIANO_GPU
    if (pp->air_gpu > 0.5 && !pre) {
        P->gpu = airgpu_create(A, NULL, NULL, 512);
        if (P->gpu) {
            int cells[MECH_NZ]; P->ngsrc = 0;
            for (int z = 0; z < MECH_NZ; z++) if (P->mz_cell[z][0]) { P->gsrc_zone[P->ngsrc] = z; cells[P->ngsrc++] = (int)air_index(A, P->mz_cell[z][0], P->mz_cell[z][1], P->mz_cell[z][2]); }
            airgpu_set_sources(P->gpu, P->ngsrc, cells);
            P->raw_cap = 512 * d + 256; P->raw = malloc(sizeof(struct AirRaw) * P->raw_cap); P->gprobe = malloc(sizeof(float) * 2 * 512);
            if (getenv("AIR_SHOT")) {                               /* AIR_SHOT=dir:t1,t2,...  write slices of the pressure field at those times (s); AIR_CHUNK = grid steps per GPU batch */
                char buf[512]; snprintf(buf, sizeof buf, "%s", getenv("AIR_SHOT")); char *colon = strchr(buf, ':');
                if (colon) { *colon = 0; snprintf(P->shot_dir, sizeof P->shot_dir, "%s", buf); for (char *t = strtok(colon + 1, ","); t && P->nshot < 32; t = strtok(NULL, ",")) P->shot_t[P->nshot++] = atof(t); }
                P->gdim[0] = nx; P->gdim[1] = ny; P->gdim[2] = nz; P->view_j = jb0 + ncy / 2; P->view_k0 = kb + 1; P->view_kmic = (int)floor((mic[0][2] - oz) / dx) + 1;
                for (int c = 0; c < 2; c++) { P->view_mark[c][0] = (float)((mic[c][0] - ox) / dx + 0.5); P->view_mark[c][1] = (float)((mic[c][1] - oy) / dx + 0.5); P->view_mark[c][2] = (float)((mic[c][2] - oz) / dx + 0.5); }
            }
            if (getenv("AIR_CHUNK")) P->gchunk = atoi(getenv("AIR_CHUNK"));
            nth = 1;
            fprintf(stderr, "air: grid runs on the GPU (%s)\n", airgpu_name(P->gpu));
        } else fprintf(stderr, "air: no GPU available, using the CPU solver\n");
    }
#endif
    fprintf(stderr, "air: %d x %d x %d cells (%.2f M) dx %.2f cm, step %.1f us (%d physics steps), %d threads, crossover %.0f Hz, %d driven columns x %d plate modes\n",
            nx, ny, nz, nx * (double)ny * nz / 1e6, dx * 100, dta * 1e6, d, nth, fx, nb, Ka);
    if (pre) {
        const int L = (int)(pp->air_irlen * P->fs / d + 0.5) < 16 ? 16 : (int)(pp->air_irlen * P->fs / d + 0.5), nin = Ka + MECH_NZ;
        float *phi0 = malloc(sizeof(float) * (size_t)nb * (Ka ? Ka : 1));
        for (int c = 0; c < nb; c++) {
            int i, j, k; air_column(A, c, &i, &j, &k);
            double x = (i - ib0 + 0.5) / ncx * a, y = (j - jb0 + 0.5) / ncy * b;
            for (int m = 0; m < Ka; m++) phi0[(size_t)c * Ka + m] = (float)(2.0 * sin(pl->mm[m] * PI * x / a) * sin(pl->nn[m] * PI * y / b));
        }
        uint64_t key = air_hash(A, 0xcbf29ce484222325ull ^ 0x5052453231ull);
        key = fnv64(key, phi0, sizeof(float) * (size_t)nb * Ka); key = fnv64(key, P->mz_cell, sizeof P->mz_cell); key = fnv64(key, &L, sizeof L); key = fnv64(key, &Ka, sizeof Ka);
        const size_t nh = (size_t)nin * 2 * L; float *H = malloc(sizeof(float) * nh);
        const char *dir = getenv("PIANNY_CACHE") ? getenv("PIANNY_CACHE") : "cache"; char path[700];
        snprintf(path, sizeof path, "%s/air_%016llx.bin", dir, (unsigned long long)key);
        FILE *fc = fopen(path, "rb"); int ok = 0;
        if (fc) { ok = fread(H, sizeof(float), nh, fc) == nh; fclose(fc); }
        if (ok) fprintf(stderr, "air: radiation responses from %s\n", path);
        else {
            air_responses(P, A, Ka, phi0, nb, L, H);
            mkdir(dir, 0755);
            if ((fc = fopen(path, "wb"))) { fwrite(H, sizeof(float), nh, fc); fclose(fc); fprintf(stderr, "air: cached in %s\n", path); }
        }
        /* voicing, the crossover's low pass (applied here instead of to the output), trimmed with a fade at the end */
        const double fg = P->fs / d; double tail = 0, tot = 0;
        int Lu = pp->air_irtrim > 0 ? (int)(pp->air_irtrim * fg + 0.5) : L; if (Lu > L) Lu = L; if (Lu < 16) Lu = 16;
        double *ecum = calloc(L, sizeof(double));
        for (int in = 0; in < nin; in++) for (int c = 0; c < 2; c++) {
            float *h = H + ((size_t)in * 2 + c) * L; const double g = in < Ka ? arad_gain(pp, pl->fhz[in]) : 1.0;
            Biquad lp[2]; biquad_lr(&lp[0], fx, fg, 0); biquad_lr(&lp[1], fx, fg, 0);
            for (int m = 0; m < L; m++) { double v = g * h[m]; v = biquad_run(&lp[0], v); v = biquad_run(&lp[1], v); h[m] = (float)v; if (in < Ka) { tot += v * v; ecum[m] += v * v; if (m >= Lu) tail += v * v; } }
            const int nf = Lu / 10; for (int m = Lu - nf; m < Lu; m++) h[m] *= (float)(0.5 + 0.5 * cos(PI * (m - (Lu - nf)) / nf));
            if (Lu < L) memmove(H + ((size_t)in * 2 + c) * Lu, h, sizeof(float) * Lu);     /* compact to the trimmed length */
        }
        int m60 = L; { double r = 0; for (int m = L - 1; m >= 0; m--) { r += ecum[m]; if (r > 1e-6 * tot) { m60 = m; break; } } } free(ecum);
        const int B = cblk, nbins = (int)ceil(fmin(0.5 * fg, 3.2 * fx) / (fg / (2.0 * B))) + 2;
        P->conv = conv_create(nin, 2, Lu, B, nbins, H);
        P->conv_x = calloc(nin, sizeof(float)); P->conv_nin = nin; P->conv_lat = extra;
        fprintf(stderr, "air: %d responses x 2 microphones, %.0f of %.0f ms used (the rest holds %.1f dB of the energy; -60 dB after %.0f ms), %d-step partitions, %d of %d bins\n",
                nin, 1e3 * Lu / fg, 1e3 * L / fg, 10 * log10(tail / (tot + 1e-300) + 1e-30), 1e3 * m60 / fg, B, nbins, B + 1);
        free(H); free(phi0);
        air_destroy(A); P->air = NULL;
    }
}

static FILE *g_airdbg;
void piano_trace_air(FILE *f) { g_airdbg = f; }
static void air_mech_integrate(Piano *P) {
    /* action noise: integrate each zone's free-field pressure signal into a volume velocity Q = 4 pi r0 / rho * int p dt (leaky, 8 Hz) */
    const double leak = 1.0 - 2 * PI * 8.0 * P->dt, qk = 4 * PI * P->par.air_mech_r0 / 1.2 * P->dt;
    for (int z = 0; z < MECH_NZ; z++) P->mech_int[z] = P->mech_int[z] * leak + P->mech_src[z] * qk;
}

static void air_drive_vz(Piano *P) {
    const int Ka = P->air_Ka; const float *restrict pv = P->plate.pv;
    for (int c = 0; c < P->air_nb; c++) { const float *restrict ph = P->air_phi + (size_t)c * Ka; float s = 0; for (int k = 0; k < Ka; k++) s += ph[k] * pv[k]; P->air_vz[c] = s; }
}

/* the part of the output that comes from the grid, the Rayleigh model and the noise: crossover, delays, shadow.  air_prev/air_cur hold the grid's last two samples. */
static void air_mix(Piano *P, int j, double rl, double rr, double ml, double mr, double *oL, double *oR) {
    const int d = P->air_d, dl = P->dly_n, dl0 = d / 2;
    /* the grid's pressure samples are half a grid step after the velocities that produced them: interpolate to the physics instant */
    const double f = (j - dl0 + 0.5 * d) / d, in[2] = {rl, rr};
    for (int c = 0; c < 2; c++) {
        double ga = P->air_prev[c] + (P->air_cur[c] - P->air_prev[c]) * f, ray = in[c];
        if (dl > 0) { P->dly[c][P->dly_pos] = in[c]; int q = P->dly_pos - dl; if (q < 0) q += dl + 1; ray = P->dly[c][q]; }
        for (int s = 0; s < 2; s++) { if (!P->conv) ga = biquad_run(&P->xo[0][c][s], ga); ray = biquad_run(&P->xo[1][c][s], ray); }
        double dm = c ? mr : ml;                                    /* what the grid cannot carry: the noise above the crossover, delayed by the travel time and shadowed */
        if (P->par.air_mech > 0.5) {
            P->mdl[c][P->mdl_pos] = dm; int q = P->mdl_pos - P->mdl_n; if (q < 0) q += P->mdl_n + 1; dm = P->mdl[c][q];
            P->mlp[c] += P->mshelf_a * (dm - P->mlp[c]); dm = P->mshelf_g * dm + (1.0 - P->mshelf_g) * P->mlp[c];
            for (int s = 0; s < 2; s++) dm = biquad_run(&P->mhp[c][s], dm);
        }
        (c ? oR : oL)[0] = ga + ray + dm;
    }
    if (++P->mdl_pos > P->mdl_n) P->mdl_pos = 0;
    if (dl > 0 && ++P->dly_pos > dl) P->dly_pos = 0;
}

static void air_couple(Piano *P, double rl, double rr, double ml, double mr, double *oL, double *oR) {
    const int d = P->air_d, j = (int)(P->now % d);
    air_mech_integrate(P);
    if (j == 0 && P->conv) {
        float *x = P->conv_x; const float *pv = P->plate.pv; const int Ka = P->air_Ka;
        for (int k = 0; k < Ka; k++) x[k] = pv[k];
        for (int z = 0; z < MECH_NZ; z++) x[Ka + z] = P->par.air_mech > 0.5 && P->mz_cell[z][0] && fabs(P->mech_int[z]) > 1e-18 ? (float)P->mech_int[z] : 0.f;
        const float *y = conv_step(P->conv, x);
        for (int c = 0; c < 2; c++) { P->air_prev[c] = P->air_cur[c]; P->air_cur[c] = y[c]; }
    } else if (j == 0) {
        if (P->par.air_mech > 0.5) for (int z = 0; z < MECH_NZ; z++) if (P->mz_cell[z][0] && fabs(P->mech_int[z]) > 1e-18) air_inject(P->air, P->mz_cell[z][0], P->mz_cell[z][1], P->mz_cell[z][2], P->mech_int[z]);
        air_drive_vz(P);
        air_step(P->air, P->air_vz);
        for (int c = 0; c < 2; c++) { P->air_prev[c] = P->air_cur[c]; P->air_cur[c] = air_probe(P->air, P->air_pr[c]); }
    }
    air_mix(P, j, rl, rr, ml, mr, oL, oR);
}

#ifdef PIANO_GPU
/* GPU mode: every physics step only records what the grid needs (board velocities, noise sources) and what the mix needs afterwards */
static void air_collect(Piano *P, double rl, double rr, double ml, double mr) {
    struct AirRaw *r = &P->raw[P->nraw++];
    r->rl = rl; r->rr = rr; r->ml = ml; r->mr = mr; r->air = 0;
    air_mech_integrate(P);
    if ((int)(P->now % P->air_d) == 0) {
        float q[MECH_NZ];
        for (int s = 0; s < P->ngsrc; s++) q[s] = P->par.air_mech > 0.5 ? (float)P->mech_int[P->gsrc_zone[s]] : 0.f;
        air_drive_vz(P);
        airgpu_push(P->gpu, P->air_vz, q);
        r->air = 1;
    }
}

/* run the queued grid steps and finish the outputs of the recorded physics steps */
static void air_finish(Piano *P, double *L, double *R) {
    const int na = airgpu_pending(P->gpu);
    airgpu_flush(P->gpu, P->gprobe);
    int k = 0;
    for (int s = 0; s < P->nraw; s++) {
        const struct AirRaw *r = &P->raw[s];
        const int j = (int)((P->now - P->nraw + s) % P->air_d);
        if (r->air) {
            for (int c = 0; c < 2; c++) { P->air_prev[c] = P->air_cur[c]; P->air_cur[c] = P->gprobe[2 * k + c]; }
            k++;
        }
        air_mix(P, j, r->rl, r->rr, r->ml, r->mr, &L[s], &R[s]);
    }
    (void)na; P->nraw = 0;
}
#endif

/* ------------------------------------------------------- action / case noise */
/* A bank of exponentially decaying resonators (the case, key bed and soundboard rim) struck by impulses: key bottom, backcheck,
 * key release, damper felt, pedals.  Excitation gains follow the measured octave-band spectrum (voicing mech_db*); each resonator's
 * response depends on where along the keyboard the event happens, like the soundboard modes. */
static void mech_build(Piano *P) {
    const PianoParams *pp = &P->par; Mech *m = &P->mech;
    int M = (int)pp->mech_modes; if (M < 1 || pp->mech_enable < 0.5) { m->n = 0; return; }
    m->n = M;
    double *b = calloc((size_t)M * 12, sizeof(double));
    m->A00 = b; b += M; m->A01 = b; b += M; m->A10 = b; b += M; m->A11 = b; b += M; m->q = b; b += M; m->v = b; b += M;
    m->f = b; b += M; m->gain = b; b += M; m->gL = b; b += M; m->gR = b; b += M; m->kap = b; b += M; m->th = b;
    uint64_t rng = 0xA24BAED4963EE407ull ^ (uint64_t)pp->seed; for (int i = 0; i < 8; i++) rng_next(&rng);
    double fmax = pp->mech_fmax; if (fmax > 0.42 * P->fs) fmax = 0.42 * P->fs;
    const double *db = &pp->mech_db0;
    for (int k = 0; k < M; k++) {
        double u = (k + 0.15 + 0.7 * rng_u(&rng)) / M;                       /* log-uniform with jitter */
        double f = pp->mech_fmin * pow(fmax / pp->mech_fmin, u);
        double w = 2 * PI * f, lf = log2(f / 60.0) / log2(4000.0 / 60.0); if (lf < 0) lf = 0; if (lf > 1) lf = 1;
        double tau = pp->mech_tau_lo * pow(pp->mech_tau_hi / pp->mech_tau_lo, lf), sg = 1.0 / tau;
        double a00, a01, a10, a11, b0, b1; osc_coeffs(w, sg, P->dt, &a00, &a01, &a10, &a11, &b0, &b1);
        m->A00[k] = a00; m->A01[k] = a01; m->A10[k] = a10; m->A11[k] = a11; m->f[k] = f;
        /* excitation gain: octave-band table (bands centred 31.25*2^j Hz), per-mode amplitude normalised for the mode count and decay time,
           so the band powers do not depend on mech_modes: power ~ g^2 tau * (modes per octave) */
        double pos = log2(f / 31.25); if (pos < 0) pos = 0; if (pos > PIANO_NMECH - 1.001) pos = PIANO_NMECH - 1.001;
        int i0 = (int)pos; double fr = pos - i0, dbv = (1 - fr) * db[i0] + fr * db[i0 + 1];
        if (pp->air_enable > 0.5 && pp->air_mech > 0.5) { const double *ad = &pp->amech_db0; dbv += (1 - fr) * ad[i0] + fr * ad[i0 + 1]; }   /* the 3D model's own correction */
        double per_oct = M / log2(fmax / pp->mech_fmin);
        m->gain[k] = pow(10.0, dbv / 20.0) / sqrt(per_oct * tau * 40.0) * rng_n(&rng) * 0.7071 * 10.0;
        double kp = sqrt(w) / 2.5;
        m->kap[k] = kp * cos(PI * rng_u(&rng)); m->th[k] = 2 * PI * rng_u(&rng);
        double sl = pp->micl_x, sr = pp->micr_x;
        m->gL[k] = cos(m->kap[k] * sl + m->th[k]) + 0.5 * rng_n(&rng); m->gR[k] = cos(m->kap[k] * sr + m->th[k]) + 0.5 * rng_n(&rng);
    }
    m->q = calloc((size_t)MECH_NZ * M, sizeof(double)); m->v = calloc((size_t)MECH_NZ * M, sizeof(double));       /* one state set per zone */
    m->pw = calloc((size_t)MECH_PMAX * M, sizeof(double));
    m->nrng = 0x5DEECE66Dull ^ (uint64_t)pp->seed * 2654435761ull; for (int i = 0; i < 8; i++) rng_next(&m->nrng);
    m->next_due = 1L << 60;
}

static void mech_event(Piano *P, int midi, int vel, double db, double tilt_db_oct, double delay_s, int damper) {   /* vel > 0: level follows the key velocity (per band) */
    Mech *m = &P->mech; if (m->n == 0 || m->nq >= MECH_QMAX) return;
    if (midi >= 0 && !damper) {                                   /* the treble action is lighter: its knocks are quieter (fitted to recordings) */
        double u = (midi - 64) / 20.0; db += P->par.mech_treble_db * (u < 0 ? 0 : (u > 1 ? 1 : u));
    }
    int i = m->nq++; m->due[i] = P->now + (long)(delay_s * P->fs); m->amp[i] = pow(10.0, db / 20.0); m->tilt[i] = tilt_db_oct; m->note[i] = midi; m->vel[i] = vel; m->damper[i] = damper;
    m->dur[i] = damper ? P->par.mech_felt_damper : midi < 0 ? P->par.mech_felt_pedal : P->par.mech_felt_key;   /* how long the felt takes to stop the part */
    if (m->due[i] < m->next_due) m->next_due = m->due[i];
}

static int mech_zone(const Mech *m, int i) {
    if (m->note[i] < 0) return 4;                                                  /* pedals */
    if (m->damper[i]) return 5;                                                    /* damper felt on the strings */
    int z = (int)((m->note[i] - PIANO_LOW) * 4 / PIANO_NKEYS); return z < 0 ? 0 : (z > 3 ? 3 : z);   /* key bed under the key */
}

/* A knock is a part (key, hammer, damper, pedal rod) stopped by felt or cloth: the force rises and falls over the contact time (a Hann
 * pulse of length dur), so the resonators receive the impulse spread over that time -- a thud whose spectrum falls above ~1/dur, not
 * an instantaneous (wood-on-wood) click. */
static void mech_fire(Piano *P, int i) {
    Mech *m = &P->mech; double s = 0.7, sy; const int z = mech_zone(m, i);
    if (m->note[i] < 0 && P->par.mech_pnoise > 0.5) {               /* pedals: the rod and trapwork move against felt and cloth -- a short, soft,
                                                                       unpitched rustle-thud, not a ringing structure */
        const int up = m->note[i] == -2; const PianoParams *pp = &P->par;
        m->pb[up].on = 1; m->pb[up].t = 0; m->pb[up].amp = m->amp[i] * pp->mech_pnoise_gain;
        m->pb[up].n_att = (long)(pp->mech_pnoise_att * P->fs) + 1;
        const double tau = up ? pp->mech_pnoise_tau_up : pp->mech_pnoise_tau_dn; m->pb[up].dec = exp(-1.0 / (tau * P->fs)); m->pb[up].n_end = m->pb[up].n_att + (long)(8 * tau * P->fs);
        const double lpf = up ? pp->mech_pnoise_lp_up : pp->mech_pnoise_lp_dn;
        biquad_lr(&m->pb[up].hp, up ? pp->mech_pnoise_hp_up : pp->mech_pnoise_hp_dn, P->fs, 1); biquad_lr(&m->pb[up].lp, lpf, P->fs, 0); biquad_lr(&m->pb[up].lp2, lpf, P->fs, 0);
        biquad_lr(&m->pb[up].hf, pp->mech_pnoise_hf_fc, P->fs, 0); m->pb[up].hfg = pow(10.0, (up ? pp->mech_pnoise_hf_up : pp->mech_pnoise_hf_dn) / 20.0);
        if (pp->mech_board > 0) P->kick = 1;
        m->active = 1; return;
    }
    double *zv = m->v + (size_t)z * m->n; m->zact[z] = 1;
    const int L = (int)(m->dur[i] * P->fs + 0.5);
    if (L > 1 && m->np < MECH_PMAX) { const int j = m->np++; m->pz[j] = z; m->plen[j] = L; m->ppos[j] = 0; m->zpulse[z]++; zv = m->pw + (size_t)j * m->n; memset(zv, 0, sizeof(double) * m->n); }
    if (mech_zone(m, i) == 4 && P->par.mech_board > 0) P->kick = 1;
    if (m->note[i] >= 0) note_position(&P->par, m->note[i], &s, &sy);                                           /* pedals: middle of the case */
    for (int k = 0; k < m->n; k++) {
        double shape = cos(m->kap[k] * s + m->th[k]);
        double tilt = m->tilt[i] != 0 ? pow(10.0, m->tilt[i] * log2(m->f[k] / 250.0) / 20.0) : 1.0;
        if (m->note[i] == -1 || m->note[i] == -2) {                   /* sustain pedal down / up: their own measured spectra */
            const double *pt = m->note[i] == -1 ? &P->par.mech_pd_db0 : &P->par.mech_pu_db0; double pos = log2(m->f[k] / 31.25);
            if (pos < 0) pos = 0; if (pos > PIANO_NMECH - 1.001) pos = PIANO_NMECH - 1.001;
            int i0 = (int)pos; double fr = pos - i0; tilt = pow(10.0, ((1 - fr) * pt[i0] + fr * pt[i0 + 1]) / 20.0);
        }
        double vf = 1.0;
        if (m->vel[i] > 0) {                                           /* band-dependent velocity law: mf level per band (mech_vdb), pp = mf + mech_pp_extra, ff = 0 dB */
            const double *vd = &P->par.mech_vdb0; double pos = log2(m->f[k] / 31.25); if (pos < 0) pos = 0; if (pos > PIANO_NMECH - 1.001) pos = PIANO_NMECH - 1.001;
            int i0 = (int)pos; double fr = pos - i0, mf = (1 - fr) * vd[i0] + fr * vd[i0 + 1], vel = m->vel[i], dbv;
            dbv = vel <= 80 ? (mf + P->par.mech_pp_extra) + (-P->par.mech_pp_extra) * (vel - 32) / 48.0 : mf * (112.0 - vel) / 32.0;
            if (dbv < -70) dbv = -70; vf = pow(10.0, dbv / 20.0);
        }
        zv[k] += m->amp[i] * vf * m->gain[k] * (0.4 + shape) * tilt;
    }
    m->active = 1;
}

static void mech_step(Piano *P, double *oL, double *oR) {
    Mech *m = &P->mech;
    if (P->now >= m->next_due) {
        long nd = 1L << 60;
        for (int i = 0; i < m->nq;) {
            if (m->due[i] <= P->now) { mech_fire(P, i); m->nq--; m->due[i] = m->due[m->nq]; m->amp[i] = m->amp[m->nq]; m->tilt[i] = m->tilt[m->nq]; m->note[i] = m->note[m->nq]; m->vel[i] = m->vel[m->nq]; m->damper[i] = m->damper[m->nq]; m->dur[i] = m->dur[m->nq]; }
            else { if (m->due[i] < nd) nd = m->due[i]; i++; }
        }
        m->next_due = nd;
    }
    if (!m->active) { for (int z = 0; z < MECH_NZ; z++) P->mech_src[z] = P->mech_dq[z] = 0; return; }
    for (int j = 0; j < m->np;) {                                     /* felt contacts: deliver this step's share of the impulse */
        const double p = (1.0 - cos(2 * PI * (m->ppos[j] + 0.5) / m->plen[j])) / m->plen[j];
        double *restrict zv = m->v + (size_t)m->pz[j] * m->n; const double *restrict w = m->pw + (size_t)j * m->n;
        for (int k = 0; k < m->n; k++) zv[k] += w[k] * p;
        if (++m->ppos[j] >= m->plen[j]) {
            m->zpulse[m->pz[j]]--; const int last = --m->np;
            if (j != last) { m->pz[j] = m->pz[last]; m->plen[j] = m->plen[last]; m->ppos[j] = m->ppos[last]; memcpy(m->pw + (size_t)j * m->n, m->pw + (size_t)last * m->n, sizeof(double) * m->n); }
        } else j++;
    }
    double l = 0, r = 0; int bursts = 0; m->pb_out = 0;
    for (int b = 0; b < 2; b++) if (m->pb[b].on) {                     /* pedal noise bursts */
        double env = m->pb[b].t < m->pb[b].n_att ? 0.5 - 0.5 * cos(PI * (m->pb[b].t + 0.5) / m->pb[b].n_att) : pow(m->pb[b].dec, (double)(m->pb[b].t - m->pb[b].n_att));
        const double x = biquad_run(&m->pb[b].hp, rng_n(&m->nrng) * env * m->pb[b].amp);      /* a low thud (4th-order low pass) + a faint rustle */
        double y = biquad_run(&m->pb[b].lp2, biquad_run(&m->pb[b].lp, x)) + m->pb[b].hfg * biquad_run(&m->pb[b].hf, x);
        l += y; r += y; m->pb_out += y;
        if (++m->pb[b].t > m->pb[b].n_end) m->pb[b].on = 0;
        bursts = 1;
    }
    const double *restrict A00 = m->A00, *restrict A01 = m->A01, *restrict A10 = m->A10, *restrict A11 = m->A11, *restrict gL = m->gL, *restrict gR = m->gR;
    int any = 0;
    for (int z = 0; z < MECH_NZ; z++) {
        P->mech_src[z] = 0; P->mech_dq[z] = 0;
        if (!m->zact[z]) continue;
        double *restrict q = m->q + (size_t)z * m->n, *restrict v = m->v + (size_t)z * m->n, e = 0, sum = 0, sq = 0;
        for (int k = 0; k < m->n; k++) {
            double qn = A00[k] * q[k] + A01[k] * v[k], vn = A10[k] * q[k] + A11[k] * v[k];
            q[k] = qn; v[k] = vn; l += gL[k] * vn; r += gR[k] * vn; e += vn * vn; sum += vn; sq += qn * m->f[k] * (2 * PI);
        }
        P->mech_src[z] = sum; P->mech_dq[z] = sq;            /* displacement (scaled by w so both have the same level per mode) starts smoothly */
        if ((P->now & 255) == 0 && e < 1e-18 && !m->zpulse[z]) { m->zact[z] = 0; memset(q, 0, sizeof(double) * m->n); memset(v, 0, sizeof(double) * m->n); }
        any |= m->zact[z];
    }
    P->mech_src[4] += m->pb_out; P->mech_dq[4] += m->pb_out;     /* the bursts are sources at the pedals in the 3D model too */
    *oL += l; *oR += r;
    if (!any && !bursts && m->nq == 0 && m->np == 0) m->active = 0;
}


/* ------------------------------------------------------------------- room */
/* The microphones' signal stands in for the source signal (the instrument is treated as an omnidirectional source at the middle of the
 * board).  The response starts with the first reflection, so it is advanced by the convolution's block length: no added latency. */
static Conv *room_make(const PianoParams *pp, double sr, double floor_fmin, int verbose) {
    RoomSpec R; memset(&R, 0, sizeof R);
    const double h = -pp->air_floor_z, ox = pp->room_px, oy = pp->room_py;
    R.L[0] = pp->room_lx; R.L[1] = pp->room_ly; R.L[2] = pp->room_lz;
    for (int b = 0; b < ROOM_NB; b++) R.alpha[b] = (&pp->room_alpha0)[b];
    R.src[0] = ox + 0.5 * pp->board_a; R.src[1] = oy + 0.5 * pp->board_b; R.src[2] = h;
    R.mic[0][0] = ox + pp->micl_x; R.mic[0][1] = oy + pp->micl_y; R.mic[0][2] = h + pp->micl_z;
    R.mic[1][0] = ox + pp->micr_x; R.mic[1][1] = oy + pp->micr_y; R.mic[1][2] = h + pp->micr_z;
    for (int a = 0; a < 3; a++) { if (R.src[a] <= 0.1 || R.src[a] >= R.L[a] - 0.1) { fprintf(stderr, "room: the piano is outside the room\n"); return NULL; }
        for (int c = 0; c < 2; c++) if (R.mic[c][a] <= 0 || R.mic[c][a] >= R.L[a]) { fprintf(stderr, "room: a microphone is outside the room\n"); return NULL; } }
    R.fs = sr; R.tmax = pp->room_len; R.t_ism = 0.3; R.seed = (uint64_t)pp->seed;
    R.floor_fmin = floor_fmin;
    int len; float *h2 = room_response(&R, &len, verbose);
    float pk = 0; for (int i = 0; i < 2 * len; i++) if (fabsf(h2[i]) > pk) pk = fabsf(h2[i]);
    int first = len; for (int c = 0; c < 2; c++) for (int i = 0; i < len; i++) if (fabsf(h2[(size_t)c * len + i]) > 1e-3f * pk) { if (i < first) first = i; break; }
    int B = 32; while (B * 2 <= first && B < 1024) B *= 2;
    const int L = len - B; float *hh = malloc(sizeof(float) * 2 * (size_t)L);
    for (int c = 0; c < 2; c++) for (int i = 0; i < L; i++) hh[(size_t)c * L + i] = (float)(pp->room_gain * h2[(size_t)c * len + i + B]);
    Conv *C = conv_create(1, 2, L, B, 0, hh);
    if (verbose) fprintf(stderr, "room: first reflection after %.1f ms, %d-sample partitions\n", 1e3 * first / sr, B);
    free(h2); free(hh);
    return C;
}
static void room_build(Piano *P) {
    const PianoParams *pp = &P->par;
    P->room = room_make(pp, P->sr, (P->air || P->conv) && pp->air_floor_beta >= 0 ? P->air_fxc : 0, 1);   /* the 3D model already has the floor below its crossover */
}
#define VIEW_FADE 2048                 /* output samples over which a new listening position is crossfaded in */
static void room_apply(Piano *P, float *left, float *right, int n) {
    if (!P->room && !P->room_old) return;
    for (int i = 0; i < n; i++) {
        float x = 0.5f * (left[i] + right[i]), yl = 0, yr = 0;
        if (P->room) { const float *y = conv_step(P->room, &x); yl = y[0]; yr = y[1]; }
        if (P->room_old) {                       /* the previous room fades out while the new one fades in */
            const float g = (float)P->room_left / VIEW_FADE, *y = conv_step(P->room_old, &x);
            yl = (1 - g) * yl + g * y[0]; yr = (1 - g) * yr + g * y[1];
            if (--P->room_left <= 0) P->room_old = NULL;   /* (owned by the view, freed with it) */
        }
        left[i] += yl; right[i] += yr;
    }
}

/* ------------------------------------------------------- listening position */
typedef struct View {
    float *to[4], *from[4];       /* the new radiation coefficients (L v, L p, R v, R p) and the old ones; after the fade 'to' holds the replaced arrays */
    Conv *room;                   /* the new room (NULL: none); after the swap, the replaced one */
    double gain_from, gain_to;    /* out_gain */
} View;
static void view_free(View *v) {
    if (!v) return;
    for (int i = 0; i < 4; i++) { free(v->to[i]); free(v->from[i]); }
    conv_destroy(v->room); free(v);
}
int piano_set_view(Piano *P, const PianoParams *v) {
    if (P->air || P->conv) return -1;                           /* the 3D model's responses belong to one listening position */
    view_free(atomic_exchange(&P->view_done, NULL));
    if (atomic_load(&P->view_busy)) return 1;
    const Plate *pl = &P->plate; const int K = pl->K;
    PianoParams q = P->par;                                     /* the instrument stays; the listening position comes from v */
    q.micl_x = v->micl_x; q.micl_y = v->micl_y; q.micl_z = v->micl_z; q.micr_x = v->micr_x; q.micr_y = v->micr_y; q.micr_z = v->micr_z;
    q.lid_on = v->lid_on; q.lid_angle = v->lid_angle; q.lid_hinge_z = v->lid_hinge_z; q.lid_refl = v->lid_refl;
    q.room_enable = v->room_enable; q.room_lx = v->room_lx; q.room_ly = v->room_ly; q.room_lz = v->room_lz; q.room_px = v->room_px; q.room_py = v->room_py;
    for (int b = 0; b < ROOM_NB; b++) (&q.room_alpha0)[b] = (&v->room_alpha0)[b];
    q.room_len = v->room_len; q.room_gain = v->room_gain;
    View *w = calloc(1, sizeof(View));
    const float *cur[4] = {pl->psiLv, pl->psiLp, pl->psiRv, pl->psiRp};
    for (int i = 0; i < 4; i++) { w->to[i] = malloc(sizeof(float) * K); w->from[i] = malloc(sizeof(float) * K); memcpy(w->from[i], cur[i], sizeof(float) * K); }
    const PianoParams *o = &P->view_par;                        /* what the current radiation was computed for */
    const int same_rad = P->view_par_set && o->micl_x == q.micl_x && o->micl_y == q.micl_y && o->micl_z == q.micl_z && o->micr_x == q.micr_x
                         && o->micr_y == q.micr_y && o->micr_z == q.micr_z && o->lid_on == q.lid_on && o->lid_angle == q.lid_angle
                         && o->lid_hinge_z == q.lid_hinge_z && o->lid_refl == q.lid_refl;
    if (same_rad) for (int i = 0; i < 4; i++) memcpy(w->to[i], cur[i], sizeof(float) * K);   /* only the room changed: the board's radiation stays */
    else plate_radiation(&q, pl, w->to[0], w->to[1], w->to[2], w->to[3]);   /* (all cores ~0.15 s) */
    P->view_par = q; P->view_par_set = 1;
    w->room = q.room_enable > 0.5 ? room_make(&q, P->sr, 0, 0) : NULL;
    w->gain_from = P->par.out_gain; w->gain_to = v->out_gain;
    atomic_store(&P->view_busy, 1);
    atomic_store(&P->view_next, w);
    return 0;
}
/* audio thread, at the start of every block: take a new view, step its crossfade, hand it back when done */
static void view_tick(Piano *P, int n) {
    if (!P->view) {
        View *w = atomic_exchange(&P->view_next, NULL); if (!w) return;
        P->view = w; P->view_left = VIEW_FADE;
        Conv *r = P->room; P->room = w->room; w->room = r;             /* the old room keeps running while it fades out */
        P->room_old = r; P->room_left = r ? VIEW_FADE : 0;               /* a new room fades in by itself: its reverberation starts from silence */
    }
    View *w = P->view; Plate *pl = &P->plate; const int K = pl->K;
    P->view_left -= n; if (P->view_left < 0) P->view_left = 0;
    const float g = (float)P->view_left / VIEW_FADE;                   /* weight of the old view */
    float *dst[4] = {pl->psiLv, pl->psiLp, pl->psiRv, pl->psiRp};
    if (P->view_left > 0) for (int i = 0; i < 4; i++) { const float *a = w->from[i], *b = w->to[i]; float *d = dst[i]; for (int k = 0; k < K; k++) d[k] = b[k] + g * (a[k] - b[k]); }
    P->par.out_gain = w->gain_to + g * (w->gain_from - w->gain_to);
    if (P->view_left == 0 && !P->room_old) {
        float *tmp[4] = {pl->psiLv, pl->psiLp, pl->psiRv, pl->psiRp};
        pl->psiLv = w->to[0]; pl->psiLp = w->to[1]; pl->psiRv = w->to[2]; pl->psiRp = w->to[3];
        for (int i = 0; i < 4; i++) w->to[i] = tmp[i];
        P->view = NULL;
        atomic_store(&P->view_done, w);                                  /* freed by the next piano_set_view (it was emptied before this one was published) */
        atomic_store(&P->view_busy, 0);
    }
}

/* audio thread, while something else is played instead of the piano (a recorded piano): let a pending listening-position change
   complete without rendering, so piano_set_view's caller is not left waiting (the replaced room is dropped at once: nothing sounds through it) */
void piano_view_idle(Piano *P, int nframes) {
    view_tick(P, nframes);
    P->room_old = NULL; P->room_left = 0;
}

/* how much of hammer_p_shift a note's hammer takes: technicians harden (voice up) the mid-range and treble felts, while the big bass
   hammers stay soft (fitted 2026-11-07 to the bright sampled pianos: a uniform shift gave the bass a metallic 1-3 kHz ring) */
static double p_shift_w(int m) {
    static const double xs[] = {21, 30, 40, 84, 96, 108}, ys[] = {0.0, 0.0, 1.0, 1.0, 0.3, 0.3};
    return interp(xs, ys, 6, m);
}

void piano_set_voicing(Piano *P, int which, double v) {
    if (which == PIANO_FELT_STIFFNESS) {
        if (v <= 0 || v == P->par.hammer_k_scale) return;
        const double r = v / P->par.hammer_k_scale;
        for (int i = 0; i < NK; i++) P->note[i].K *= r;           /* used from each note's next strike on */
        P->par.hammer_k_scale = v;
    } else if (which == PIANO_FELT_CURVE) {
        const double d = v - P->par.hammer_p_shift;
        for (int i = 0; i < NK; i++) P->note[i].p += d * p_shift_w(P->note[i].midi);
        P->par.hammer_p_shift = v;
    } else if (which == PIANO_KNOCK) {
        if (v < 0) v = 0;
        for (int i = 0; i < NK; i++) P->note[i].knock = v * P->note[i].knock_shape;
        P->par.knock_g = v;
    }
}

/* ---------------------------------------------------------------- creation */
Piano *piano_create(double sr, const PianoParams *params) {
    Piano *P = calloc(1, sizeof(Piano));
    if (params) P->par = *params; else piano_params_default(&P->par);
    const PianoParams *pp = &P->par;
    P->dec = pp->os < 0.75 ? 2 : 1;
    P->sr = sr; P->os = pp->os < 1.5 ? 1 : 2; P->fs = sr * P->os / P->dec; P->dt = 1.0 / P->fs;
    P->lite_div = (int)pp->lite_div < 1 ? 1 : (int)pp->lite_div;
    P->rng = 0x2545F4914F6CDD1Dull ^ (uint64_t)pp->seed;
    for (int i = 0; i < NK; i++) {
        Note *nt = &P->note[i];
        int m = PIANO_LOW + i;
        nt->midi = m;
        nt->ns = m < 29 ? 1 : (m < 41 ? 2 : 3);
        nt->wound = m < pp->wound_below;
        nt->has_damper = m <= pp->damper_top;
        double fet = pp->a4 * pow(2.0, (m - 69) / 12.0);
        nt->f_target = fet * pow(2.0, stretch_cents(m) / 1200.0);
        nt->L = scale_length(m);
        double T0 = nt->wound ? pp->tension_wound : pp->tension_plain;
        nt->mu = T0 / (4 * nt->L * nt->L * fet * fet);
        double dplain = sqrt(4 * nt->mu / (PI * RHO_STEEL));
        double d = dplain;
        if (nt->wound) {
            d = (1.8 - (m - 21) / 27.0 * 0.7) * 1e-3 * pp->core_scale;
            if (d > 0.95 * dplain) d = 0.95 * dplain;
        }
        nt->d_wire = d;
        { double cL = long_cL(m) * pp->long_c_scale; nt->EA = (m >= pp->wound_below ? E_STEEL * PI * d * d / 4.0 : cL * cL * nt->mu) * pp->kc_scale; }
        nt->EI = E_STEEL * PI * d * d * d * d / 64.0 * pp->ei_scale * (nt->wound ? pp->wound_ei_boost : 1.0);
        nt->Zs = sqrt(T0 * nt->mu);
        {   /* strike point: measured ~1/8.3 through the bass/tenor, a little closer to the end in the treble */
            static const double xs[] = {21, 45, 66, 90, 108}, ys[] = {1.0, 1.0, 0.88, 0.8, 0.75};
            nt->a = pp->strike_ratio * interp(xs, ys, 5, m);
        }
        {   double u = pp->knock_m1 > pp->knock_m0 ? (m - pp->knock_m0) / (pp->knock_m1 - pp->knock_m0) : (m >= pp->knock_m0);
            nt->knock_shape = (1.0 - nt->a) * (u < 0 ? 0 : u > 1 ? 1 : u); nt->knock = pp->knock_g * nt->knock_shape; }
        nt->xd = nt->a + pp->damper_gap / nt->L; (void)rng_u(&P->rng);   /* (the draw keeps the random sequence of everything after it) */
        nt->mh = hammer_mass(m) * pp->hammer_mass_scale;
        nt->p = reg_interp(&pp->hp0, m) + pp->hammer_p_shift * p_shift_w(m);
        nt->K = pow(10.0, reg_interp(&pp->hk0, m)) * pp->hammer_k_scale;
        nt->damp = nt->damp_target = nt->has_damper ? 1.0 : 0.0;
        {   /* voicing: per-note level, dB at octave nodes from MIDI 21 */
            const double *lv = pp->air_enable > 0.5 ? &pp->alvl_db0 : &pp->lvl_db0;
            double pos = (m - 21) / 12.0; if (pos > PIANO_NLVL - 1.001) pos = PIANO_NLVL - 1.001;
            int i0 = (int)pos; double u = pos - i0;
            nt->gain = pow(10.0, ((1 - u) * lv[i0] + u * lv[i0 + 1]) / 20.0); nt->ginv = 1.0 / nt->gain;
        }
        for (int s = 0; s < nt->ns; s++) {
            double det = 0.0;
            if (nt->ns > 1 && s > 0) { double r = rng_n(&P->rng); det = (r < 0 ? -1.0 : 1.0) * (pp->unison_min + pp->unison_cents * fabs(r)); if (s == 2 && rng_u(&P->rng) < 0.5) det = -det; }
            double hoff = (s == 0) ? 0.0 : 20e-6 * fabs(rng_n(&P->rng));
            double eif = 1.0 + pp->ei_jitter * rng_n(&P->rng); if (eif < 0.8) eif = 0.8;
            build_string(P, nt, &nt->s[s], nt->f_target * pow(2.0, det / 1200.0), hoff, eif);
        }
    }
    build_plate(P);
    if (pp->air_enable > 0.5) air_build(P);
    mech_build(P);
    if (pp->room_enable > 0.5) room_build(P);
    /* partial coincidence between every pair of notes (first partials of string 0, up to 3 kHz) */
    P->align = calloc((size_t)NK * NK, sizeof(float));
    for (int i = 0; i < NK; i++) {
        const String *si = &P->note[i].s[0];
        for (int j = 0; j < NK; j++) {
            if (i == j) { P->align[i * NK + j] = 1.0f; continue; }
            const String *sj = &P->note[j].s[0]; double best = 0;
            for (int a = 0; a < si->nlite; a++) {
                double fa = si->w[a] / (2 * PI);
                for (int b = 0; b < sj->nm; b++) {
                    double fb = sj->w[b] / (2 * PI); if (fb > 3200) break;
                    double x = (fa - fb) / pp->sym_width, v = 1.0 / (1.0 + x * x);
                    if (v > best) best = v;
                }
            }
            P->align[i * NK + j] = (float)best;
        }
    }
    /* decimation filter */
    if (P->os == 2) {
        P->ntaps = 95; P->taps = malloc(sizeof(double) * P->ntaps); P->histL = calloc(P->ntaps + 2, sizeof(double)); P->histR = calloc(P->ntaps + 2, sizeof(double));
        double fc = 0.225, sum = 0; int c = P->ntaps / 2;
        for (int i = 0; i < P->ntaps; i++) {
            double x = i - c, sinc = x == 0 ? 2 * fc : sin(2 * PI * fc * x) / (PI * x);
            double w = 0.42 - 0.5 * cos(2 * PI * i / (P->ntaps - 1)) + 0.08 * cos(4 * PI * i / (P->ntaps - 1));
            P->taps[i] = sinc * w; sum += P->taps[i];
        }
        for (int i = 0; i < P->ntaps; i++) P->taps[i] /= sum;
    }
    return P;
}

void piano_destroy(Piano *P) {
    if (!P) return;
    for (int i = 0; i < NK; i++) {
        for (int s = 0; s < P->note[i].ns; s++) { free(P->note[i].s[s].buf); free(P->note[i].s[s].lbuf); free(P->note[i].s[s].hbuf); free(P->note[i].s[s].sbuf); }
        free(P->note[i].phi);
    }
    Plate *pl = &P->plate;
    free(pl->invM); free(pl->A00); free(pl->A01); free(pl->A10); free(pl->A11); free(pl->B0); free(pl->B1);
    free(pl->p); free(pl->pv); free(pl->d); free(pl->dl); free(pl->dl0); free(pl->psiLv); free(pl->psiLp); free(pl->psiRv); free(pl->psiRp); free(pl->W2); free(pl->S2); free(pl->ap);
#ifdef PIANO_GPU
    if (P->gpu) { airgpu_destroy(P->gpu); free(P->raw); free(P->gprobe); }
#endif
    if (P->air) air_destroy(P->air);
    free(P->zphi);
    if (P->air || P->conv) { free(P->air_phi); free(P->air_vz); free(P->dly[0]); free(P->dly[1]); free(P->mdl[0]); free(P->mdl[1]); }
    conv_destroy(P->conv); free(P->conv_x); conv_destroy(P->room);
    view_free(P->view); view_free(atomic_load(&P->view_next)); view_free(atomic_load(&P->view_done));
    free(pl->mm); free(pl->nn); free(pl->fhz);
    free(P->align); free(P->taps); free(P->histL); free(P->histR); free(P);
}

/* ------------------------------------------------------------ active list  */
static void rebuild_active(Piano *P) {
    P->nact = 0;
    for (int i = 0; i < NK; i++) if (P->note[i].sim > 0) P->act[P->nact++] = &P->note[i];
}

static inline double xw_full(const Piano *P, const Note *n) { return n->xn > 0 ? (double)n->xn / (XFADE_S * P->fs) : 1.0; }   /* weight of the all-mode coupling */
static inline double cw_of(const Piano *P, const Note *n) {                                                              /* coupling weight 0..1 */
    if (n->cn <= 0) return 1.0;
    double u = (double)n->cn / (XFADE_S * P->fs); return n->cdir < 0 ? u : 1.0 - u;
}
static void note_silence(Note *n) {
    n->sim = 0; n->Fb = 0; n->yb = n->vb = n->accb = 0; n->xn = n->cn = 0;
    for (int si = 0; si < n->ns; si++) { String *s = &n->s[si]; memset(s->q, 0, sizeof(double) * s->nm); memset(s->v, 0, sizeof(double) * s->nm); s->Fb = 0; }
}
static void note_wake(Piano *P, Note *n) { n->sim = 1; n->cn = (long)(XFADE_S * P->fs); n->cdir = +1; }

/* The bridge velocity of a note is a dot product over either all plate modes (full) or only the modes near its partials
 * (lite). When the level changes, re-evaluate the stored value with the new definition so the finite-difference bridge
 * acceleration does not see a fake jump. */
static void refresh_vb(Piano *P, Note *n) {
    const Plate *pl = &P->plate; const float *ph = n->phi; double vb = 0;
    if (n->sim == 2) { for (int k = 0; k < pl->K; k++) vb += ph[k] * pl->pv[k]; }
    else for (int r = 0; r < n->nrange; r++) for (int k = n->kr0[r]; k < n->kr1[r]; k++) vb += ph[k] * pl->pv[k];
    n->vb = vb;
}

static void update_dfac(Piano *P, Note *n) {
    if (!n->has_damper) return;
    for (int si = 0; si < n->ns; si++) {
        String *s = &n->s[si];
        for (int j = 0; j < s->nm; j++) s->dfac[j] = exp(-n->damp * s->dsd[j] * P->dt);
        for (int j = 0; j < s->nlite; j++) s->sdf[j] = exp(-n->damp * s->dsd[j] * P->dt * P->lite_div);
    }
}

/* -------------------------------------------------------------- events     */
static double lift_of(double sustain) { double l = (sustain - 0.1) / 0.6; return l < 0 ? 0 : (l > 1 ? 1 : l); }

static void apply_damper_target(Piano *P, Note *n) {
    if (!n->has_damper) return;
    if (n->key_down || n->sost) n->damp_target = 0.0;
    else n->damp_target = 1.0 - lift_of(P->sustain);

}

void piano_note_on(Piano *P, int midi, int vel) {
    if (midi < PIANO_LOW || midi >= PIANO_LOW + NK) return;
    if (vel < 1) { piano_note_off(P, midi); return; }
    if (vel > 127) vel = 127;
    Note *n = &P->note[midi - PIANO_LOW];
    n->key_down = 1;
    n->damp = 0.0; n->damp_target = 0.0;
    update_dfac(P, n);
    if (P->par.vel_mode > 0.5) {
        double u = pow((vel - 1) / 126.0, P->par.vel_gamma);
        n->vh = P->par.vel_min + (P->par.vel_max - P->par.vel_min) * u;
    } else {   /* hammer speed from MIDI velocity: log-speed is linear in velocity between calibrated anchors (pp, mf, ff) */
        const PianoParams *pp = &P->par;
        double lp = log(reg_interp_log(&pp->spd_pp0, n->midi)), lm = log(reg_interp_log(&pp->spd_mf0, n->midi)), lf = log(reg_interp_log(&pp->spd_ff0, n->midi));
        const double vp = 32, vm = 80, vf = 112;
        double lv;
        if (vel <= vm) lv = lp + (lm - lp) * (vel - vp) / (vm - vp);
        else lv = lm + (lf - lm) * (vel - vm) / (vf - vm);
        n->vh = exp(lv);
        if (n->vh < 0.03) n->vh = 0.03;
    }
    n->xh = 0; n->hammer_on = 1; n->hit_t = 0;
    n->nhit = n->ns;
    n->hK = n->K;
    for (int si = 0; si < n->ns; si++) n->s[si].nact = n->s[si].nm;
    if (P->una > 0.5 && n->ns > 1) n->nhit = n->ns - 1;
    n->hK *= 1.0 - (1.0 - P->par.una_k_scale) * P->una;
    for (int i = 0; i < MAXS; i++) { n->d_old[i] = -n->s[i < n->ns ? i : 0].hoff; n->dd[i] = 0; n->Fprev[i] = 0; }
    if (n->xn > 0) { n->xn = 0; if (n->sim == 2) refresh_vb(P, n); }   /* a new blow: full coupling again */
    n->cn = 0;                                                  /* ... and any coupling fade: a struck string couples fully at once (its push on the
                                                                   board builds up from rest by itself; fading it in muted the blow -- no thump) */
    if (n->sim != 2) { n->sim = 2; refresh_vb(P, n); }
    rebuild_active(P);
    if (P->mech.n) {
        mech_event(P, midi, vel, 0.0, 0.0, P->par.mech_key_delay, 0);                        /* key meets the key bed */
        mech_event(P, midi, vel, P->par.mech_bc_db, P->par.mech_soft_tilt, P->par.mech_bc_delay, 0);   /* backcheck catches the hammer (felt on felt: dull) */
    }
}

void piano_note_off(Piano *P, int midi) {
    if (midi < PIANO_LOW || midi >= PIANO_LOW + NK) return;
    Note *n = &P->note[midi - PIANO_LOW];
    int was_down = n->key_down;
    n->key_down = 0;
    apply_damper_target(P, n);
    rebuild_active(P);
    if (P->mech.n && was_down) {
        mech_event(P, midi, 0, P->par.mech_mf_db + P->par.mech_up_db, P->par.mech_soft_tilt, 0.0, 0);   /* key back on the front rail (felt: dull) */
        if (n->has_damper && n->sim > 0 && n->damp_target > 0.5)                              /* damper felt lands on a sounding string */
            mech_event(P, midi, 0, P->par.mech_mf_db + P->par.mech_damper_db, P->par.mech_soft_tilt, 0.5 * P->par.damper_time, 1);
    }
}

void piano_key_hold(Piano *P, int midi, int held) {   /* depress/release a key silently: damper up, no hammer */
    if (midi < PIANO_LOW || midi >= PIANO_LOW + NK) return;
    Note *n = &P->note[midi - PIANO_LOW];
    n->key_down = held != 0;
    apply_damper_target(P, n);
    rebuild_active(P);
}

void piano_pedal(Piano *P, int pedal, double v) {
    if (v < 0) v = 0; if (v > 1) v = 1;
    if (P->mech.n) {
        if (pedal == 0) {
            if (v > 0.15 && P->sust_prev <= 0.15) mech_event(P, -1, 0, P->par.mech_mf_db + P->par.mech_pedal_down_db, 0.0, 0.0, 0);   /* dampers lift off (spectrum: mech_pd_db*) */
            if (v <= 0.15 && P->sust_prev > 0.15) mech_event(P, -2, 0, P->par.mech_mf_db + P->par.mech_pedal_up_db, 0.0, 0.02, 0);      /* dampers fall (mech_pu_db*) */
            P->sust_prev = v;
        } else if (pedal == 2) {
            if ((v > 0.5) != (P->una_prev > 0.5)) mech_event(P, -1, 0, P->par.mech_mf_db + P->par.mech_una_db, 0.0, 0.0, 0);
            P->una_prev = v;
        } else if (pedal == 1) {
            if ((v > 0.5) != (P->sost_prev > 0.5)) mech_event(P, -1, 0, P->par.mech_mf_db + P->par.mech_pedal_down_db - 6, 0.0, 0.0, 0);
            P->sost_prev = v;
        }
    }
    if (pedal == 0) {
        P->sustain = v;
        for (int i = 0; i < NK; i++) apply_damper_target(P, &P->note[i]);
    } else if (pedal == 1) {
        int was = P->sostenuto > 0.5, now = v > 0.5;
        P->sostenuto = v;
        if (now && !was) { for (int i = 0; i < NK; i++) if (P->note[i].key_down || P->note[i].damp < 0.5) P->note[i].sost = P->note[i].has_damper; }
        if (!now && was) { for (int i = 0; i < NK; i++) P->note[i].sost = 0; }
        for (int i = 0; i < NK; i++) apply_damper_target(P, &P->note[i]);
    } else if (pedal == 2) {
        P->una = v;
    }
    rebuild_active(P);
}

void piano_all_notes_off(Piano *P) {
    for (int i = 0; i < NK; i++) { P->note[i].key_down = 0; P->note[i].sost = 0; }
    P->sustain = 0; P->sostenuto = 0;
    for (int i = 0; i < NK; i++) apply_damper_target(P, &P->note[i]);
    rebuild_active(P);
}

int piano_active_notes(const Piano *P) { return P->nact; }
int piano_latency(const Piano *P) { return (int)((long)P->conv_lat * P->dec / P->os); }
int piano_sim_counts(const Piano *P, int *lite, long *modes) {
    int full = 0, li = 0; long m = 0;
    for (int a = 0; a < P->nact; a++) { const Note *n = P->act[a]; if (n->sim == 2) { full++; for (int i = 0; i < n->ns; i++) m += n->s[i].nm; } else { li++; for (int i = 0; i < n->ns; i++) m += n->s[i].nlite; } }
    *lite = li; *modes = m; return full;
}

static FILE *g_trace, *g_btrace; static int g_bnote = -1;
void piano_trace_hammer(FILE *f) { g_trace = f; }
void piano_trace_bridge(FILE *f, int midi) { g_btrace = f; g_bnote = midi; }   /* float32 samples of the total bridge force of one note, every physics step */

/* --------------------------------------------------------- hammer contact  */
static void hammer_step(Piano *P, Note *n) {
    const double dt = P->dt, acc = n->accb * P->par.couple_back;
    const int nh = n->nhit;
    double u[MAXS], gg[MAXS], yfree[MAXS], fac[MAXS];
    const double xfree = n->xh + dt * n->vh;
    for (int i = 0; i < nh; i++) {
        String *s = &n->s[i];
        double y = 0;
        for (int j = 0; j < s->nm; j++) {
            double qf = s->A00[j] * s->q[j] + s->A01[j] * s->v[j] - s->B0[j] * s->cb[j] * acc;
            y += s->ph[j] * qf;
        }
        yfree[i] = y;
        u[i] = 0.5 * (n->d_old[i] + xfree - y - s->hoff);
        gg[i] = s->g;
        double f = 1.0 + P->par.hammer_loss * n->dd[i]; fac[i] = f < 0 ? 0 : f;
    }
    const double ch = dt * dt / (2.0 * n->mh), K = n->hK, p = n->p;
    double F[MAXS]; for (int i = 0; i < nh; i++) F[i] = n->Fprev[i];
    for (int it = 0; it < 40; it++) {
        double S = 0; for (int i = 0; i < nh; i++) S += F[i];
        double r[MAXS], J[MAXS][MAXS]; double rn = 0;
        for (int i = 0; i < nh; i++) {
            double w = u[i] - 0.5 * (ch * S + gg[i] * F[i]);
            double fw = w > 0 ? K * fac[i] * pow(w, p) : 0, dfw = w > 0 ? K * fac[i] * p * pow(w, p - 1) : 0;
            r[i] = F[i] - fw; rn += fabs(r[i]);
            for (int j = 0; j < nh; j++) J[i][j] = (i == j ? 1.0 : 0.0) + dfw * (0.5 * ch + (i == j ? 0.5 * gg[i] : 0.0));
        }
        if (rn < 1e-10 * (1.0 + S)) break;
        /* solve J d = r (Gaussian elimination, nh <= 3) */
        double d[MAXS];
        for (int i = 0; i < nh; i++) d[i] = r[i];
        for (int c = 0; c < nh; c++) {
            double piv = J[c][c];
            for (int rr = c + 1; rr < nh; rr++) { double m = J[rr][c] / piv; for (int k = c; k < nh; k++) J[rr][k] -= m * J[c][k]; d[rr] -= m * d[c]; }
        }
        for (int c = nh - 1; c >= 0; c--) { for (int k = c + 1; k < nh; k++) d[c] -= J[c][k] * d[k]; d[c] /= J[c][c]; }
        for (int i = 0; i < nh; i++) { F[i] -= d[i]; if (F[i] < 0) F[i] = 0; }
    }
    double S = 0; for (int i = 0; i < nh; i++) S += F[i];
    n->xh += dt * n->vh - ch * S;
    n->vh -= dt * S / n->mh;
    int gone = n->vh < 0;
    for (int i = 0; i < nh; i++) {
        double dnew = n->xh - (yfree[i] + gg[i] * F[i]) - n->s[i].hoff;
        n->dd[i] = (dnew - n->d_old[i]) / dt; n->d_old[i] = dnew; n->Fprev[i] = F[i]; n->Fh[i] = F[i];
        if (dnew > -3e-3) gone = 0;
    }
    if (g_trace) fprintf(g_trace, "%.6f %.4f %.6f %.4f\n", n->hit_t, S, n->xh, n->vh);
    n->hit_t += dt;
    if (gone || n->hit_t > 0.5) n->hammer_on = 0;
}

/* ------------------------------------------------------------ string step  */
static double string_step(Piano *P, String *s, int nm, double Fh, double acc, double yb, double L, double kc_gain, int full) {
    double Fbr = 0, sk = 0;
    const double *restrict A00 = s->A00, *restrict A01 = s->A01, *restrict A10 = s->A10, *restrict A11 = s->A11;
    const double *restrict B0 = s->B0, *restrict B1 = s->B1, *restrict hb = s->hb, *restrict cb = s->cb;
    const double *restrict sl = s->sl, *restrict df = s->dfac, *restrict kk = s->kk, *restrict kdw = s->kdw, *restrict w = s->w, *restrict iw = s->iw;
    double *restrict q = s->q, *restrict v = s->v;
    const double kc = s->dT * kc_gain;       /* kappa = dT/mu: frequency of mode n rises by a factor sqrt(1 + kappa k_n^2 / w_n^2) */
    int nk = s->nkc < nm ? s->nkc : nm;
    for (int j = 0; j < nk; j++) {           /* low modes: tension modulation as an exact phase rotation (conserves modal energy) */
        double qj = q[j], vj = v[j];
        double f = hb[j] * Fh - cb[j] * acc;
        double qn = (A00[j] * qj + A01[j] * vj + B0[j] * f) * df[j];
        double vn = (A10[j] * qj + A11[j] * vj + B1[j] * f) * df[j];
        if (kc != 0.0) {
            double d = kc * kdw[j], c = 1.0 - 0.5 * d * d, sn = d * (1.0 - d * d * (1.0 / 6.0));
            double x = qn, y = vn * iw[j];
            qn = c * x + sn * y; vn = w[j] * (c * y - sn * x);
        }
        q[j] = qn; v[j] = vn;
        Fbr += sl[j] * qn;
        sk += kk[j] * qn * qn;
    }
    for (int j = nk; j < nm; j++) {
        double qj = q[j], vj = v[j];
        double f = hb[j] * Fh - cb[j] * acc;
        double qn = (A00[j] * qj + A01[j] * vj + B0[j] * f) * df[j];
        double vn = (A10[j] * qj + A11[j] * vj + B1[j] * f) * df[j];
        q[j] = qn; v[j] = vn;
        Fbr += sl[j] * qn;
    }
    s->dT = sk;       /* sum k^2 q^2 over the low modes; scaled by EA/4 by the caller before use */
    double Fbh = 0;
    if (s->nh > 0 && full) {                    /* horizontal polarisation: weakly driven by the hammer and the bridge, weakly coupled back */
        const double eps = P->par.polar_eps, eta = P->par.polar_eta;
        const double *restrict hA00 = s->hA00, *restrict hA01 = s->hA01, *restrict hA10 = s->hA10, *restrict hA11 = s->hA11, *restrict hB0 = s->hB0, *restrict hB1 = s->hB1;
        double *restrict hq = s->hq, *restrict hv = s->hv;
        for (int j = 0; j < s->nh; j++) {
            double f = eps * hb[j] * Fh - eta * cb[j] * acc;
            double qj = hq[j], vj = hv[j];
            double qn = (hA00[j] * qj + hA01[j] * vj + hB0[j] * f) * df[j];
            double vn = (hA10[j] * qj + hA11[j] * vj + hB1[j] * f) * df[j];
            hq[j] = qn; hv[j] = vn;
            Fbh += sl[j] * qn;
        }
        Fbh *= eta;
    }
    return -s->T * (Fbr + Fbh + yb / L);
}

/* Longitudinal modes forced by products of transverse modes. Returns the longitudinal force at the bridge end (N). */
static double long_step(String *s, double EA) {
    const int nl = s->nl, nt = s->nt;
    const double *restrict q = s->q;
    double force = 0;
    for (int k = 1; k <= nl; k++) {
        double S = 0;
        for (int n = 1; n < k && n < nt; n++) { int m = k - n; if (m <= nt) S += (double)n * m * q[n - 1] * q[m - 1]; }
        double S2 = 0;
        for (int n = 1; n + k <= nt; n++) S2 += (double)n * (n + k) * q[n - 1] * q[n + k - 1];
        S += 2.0 * S2;
        int j = k - 1; double f = s->lc[j] * S;
        double z = s->lz[j], v = s->lv[j];
        double zn = s->lA00[j] * z + s->lA01[j] * v + s->lB0[j] * f;
        double vn = s->lA10[j] * z + s->lA11[j] * v + s->lB1[j] * f;
        s->lz[j] = zn; s->lv[j] = vn;
        force += s->lsl[j] * zn;
    }
    return EA * force;
}

/* ------------------------------------------------------------- physics step */
#ifdef PIANO_PROFILE
#include <mach/mach_time.h>
static uint64_t prof[8]; static uint64_t prof_t;
#define PROF_BEGIN() (prof_t = mach_absolute_time())
#define PROF_MARK(i) do { uint64_t t_ = mach_absolute_time(); prof[i] += t_ - prof_t; prof_t = t_; } while (0)
void piano_profile_print(void) {
    static const char *nm[] = {"1 drive(full)", "2 plate update", "3 bridge dots", "4 hammers+strings+idle", "4b (unused)", "5 rebuild idle drive", "housekeeping"};
    mach_timebase_info_data_t tb; mach_timebase_info(&tb); uint64_t tot = 0; for (int i = 0; i < 7; i++) tot += prof[i];
    for (int i = 0; i < 7; i++) printf("  %-26s %5.1f%%  (%.2f s)\n", nm[i], 100.0 * prof[i] / (tot ? tot : 1), prof[i] * (double)tb.numer / tb.denom * 1e-9);
}
#else
#define PROF_BEGIN() ((void)0)
#define PROF_MARK(i) ((void)0)
void piano_profile_print(void) {}
#endif

/* Idle (sympathetic) string: first nlite modes only, advanced with the sub-rate coefficients (step = lite_div physics steps). */
static double string_step_lite(String *s, double acc, double yb, double L) {
    const int nm = s->nlite;
    const double *restrict A00 = s->sA00, *restrict A01 = s->sA01, *restrict A10 = s->sA10, *restrict A11 = s->sA11;
    const double *restrict B0 = s->sB0, *restrict B1 = s->sB1, *restrict cb = s->cb, *restrict sl = s->sl, *restrict df = s->sdf;
    double *restrict q = s->q, *restrict v = s->v;
    double Fbr = 0;
    for (int j = 0; j < nm; j++) {
        double f = -cb[j] * acc;
        double qj = q[j], vj = v[j];
        double qn = (A00[j] * qj + A01[j] * vj + B0[j] * f) * df[j];
        double vn = (A10[j] * qj + A11[j] * vj + B1[j] * f) * df[j];
        q[j] = qn; v[j] = vn;
        Fbr += sl[j] * qn;
    }
    return -s->T * (Fbr + yb / L);
}

static void phys_step(Piano *P, double *outL, double *outR) {
    Plate *pl = &P->plate;
    const int K = pl->K, D = P->lite_div, tick = (P->phase == 0);
    /* 1. plate drive: persistent contribution of the idle strings + the full notes */
    PROF_BEGIN();
    float *restrict d = pl->d;
    {   const float fr = (float)(P->phase == 0 ? D : P->phase) / D; const float *restrict a = pl->dl0, *restrict b = pl->dl;
        for (int k = 0; k < K; k++) d[k] = a[k] + fr * (b[k] - a[k]);
    }
    for (int a = 0; a < P->nact; a++) {
        Note *n = P->act[a];
        if (n->sim != 2) continue;
        float F = (float)(n->Fb * n->gain * cw_of(P, n)); if (F == 0.0f) continue;
        const float *restrict ph = n->phi;
        if (n->xn > 0) {                                 /* full -> lite subset: the all-mode drive fades out while the subset's fades in */
            const float w = (float)xw_full(P, n), Fw = F * w, Fr = F * (1 - w);
            for (int k = 0; k < K; k++) d[k] += ph[k] * Fw;
            for (int r = 0; r < n->nrange; r++) for (int k = n->kr0[r]; k < n->kr1[r]; k++) d[k] += ph[k] * Fr;
        } else for (int k = 0; k < K; k++) d[k] += ph[k] * F;
    }
    if (P->mech.active && P->par.mech_board > 0) {          /* the pedal's knocks shake the board through the case (one step late); the key-bed
                                                                thumps are calibrated as heard (air path) and do not take this path */
        for (int z = 4; z < 5; z++) {
            float F = (float)(P->par.mech_board * P->mech_dq[z]); if (F == 0.0f) continue;
            const float *restrict zp = P->zphi + (size_t)z * K;
            for (int k = 0; k < K; k++) d[k] += zp[k] * F;
        }
    }
    PROF_MARK(0);
    /* 2. plate update and radiation */
    float oL = 0, oR = 0;
    {
        float *restrict p = pl->p, *restrict pv = pl->pv;
        const float *restrict A00 = pl->A00, *restrict A01 = pl->A01, *restrict A10 = pl->A10, *restrict A11 = pl->A11;
        const float *restrict B0 = pl->B0, *restrict B1 = pl->B1, *restrict iM = pl->invM;
        const float *restrict pLv = pl->psiLv, *restrict pLp = pl->psiLp, *restrict pRv = pl->psiRv, *restrict pRp = pl->psiRp;
        const float *restrict W2 = pl->W2, *restrict S2 = pl->S2; float *restrict ap = pl->ap; const float fs = (float)P->fs;
        /* the idle (lite) strings drive only modes near their own partials, where the acceleration is -w^2 p - 2 s v to within 1 / Q: their
           direct push stays out of the radiated acceleration, so its sub-rate images (a high ring with the pedal down) do not reach the sound */
        const float *restrict L0 = pl->dl0, *restrict L1 = pl->dl; const float lfr = (float)(P->phase == 0 ? D : P->phase) / D;
        for (int k = 0; k < K; k++) {
            float uu = d[k] * iM[k];
            float pn = A00[k] * p[k] + A01[k] * pv[k] + B0[k] * uu;
            float vn = A10[k] * p[k] + A11[k] * pv[k] + B1[k] * uu;
            p[k] = pn; pv[k] = vn;
            float a = (d[k] - (L0[k] + lfr * (L1[k] - L0[k]))) * iM[k] - W2[k] * pn - S2[k] * vn, j = (a - ap[k]) * fs; ap[k] = a;
            oL += pLv[k] * j + pLp[k] * a; oR += pRv[k] * j + pRp[k] * a;
        }
    }
    PROF_MARK(1);
    /* 3. bridge motion seen by each note (idle strings only on their sub-rate tick) */
    for (int a = 0; a < P->nact; a++) {
        Note *n = P->act[a];
        const float *restrict ph = n->phi;
        float y = 0, vb = 0;
        if (n->sim == 2) {
            for (int k = 0; k < K; k++) { y += ph[k] * pl->p[k]; vb += ph[k] * pl->pv[k]; }
            if (n->xn > 0) {                             /* full -> lite: what the string feels blends to the lite subset too */
                float yr = 0, vr = 0; const float w = (float)xw_full(P, n);
                for (int r = 0; r < n->nrange; r++) for (int k = n->kr0[r]; k < n->kr1[r]; k++) { yr += ph[k] * pl->p[k]; vr += ph[k] * pl->pv[k]; }
                y = w * y + (1 - w) * yr; vb = w * vb + (1 - w) * vr;
            }
            n->yb = y * n->ginv; n->accb = (vb - n->vb) * P->fs * n->ginv; n->vb = vb;
            if (n->xn > 0 && --n->xn == 0) {             /* the blend is done: continue as a lite string (its upper modes are already ~nothing) */
                n->sim = 1;
                for (int si = 0; si < n->ns; si++) { String *s = &n->s[si]; for (int j = s->nlite; j < s->nm; j++) s->q[j] = s->v[j] = 0; }
            }
        } else if (tick) {
            for (int r = 0; r < n->nrange; r++) for (int k = n->kr0[r]; k < n->kr1[r]; k++) { y += ph[k] * pl->p[k]; vb += ph[k] * pl->pv[k]; }
            n->yb = y * n->ginv; n->accb = (vb - n->vb) * (P->fs / D) * n->ginv; n->vb = vb;
        }
    }
    PROF_MARK(2);
    /* 4. hammers and strings */
    const int kc_on = P->par.kc_enable > 0.5;
    const double theta = P->par.bridge_angle;
    for (int a = 0; a < P->nact; a++) {
        Note *n = P->act[a];
        if (n->pl_pos < n->pl_len && (n->sim == 2 || tick)) {        /* damper lift-off in progress: this step's (or this tick's) share */
            const int steps = n->sim == 2 ? 1 : D; double p = 0;
            for (int i = 0; i < steps && n->pl_pos < n->pl_len; i++, n->pl_pos++) p += (1.0 - cos(2 * PI * (n->pl_pos + 0.5) / n->pl_len)) / n->pl_len;
            for (int si = 0; si < n->ns; si++) { String *s = &n->s[si]; const int nm = n->sim == 2 ? s->nm : s->nlite; for (int j = 0; j < nm; j++) s->v[j] += s->pk[j] * p; }
        }
        double acc = n->accb * P->par.couple_back;
        if (n->sim != 2) {
            if (!tick) continue;
            double Ftot = 0;
            for (int si = 0; si < n->ns; si++) { n->s[si].Fb = string_step_lite(&n->s[si], acc, n->yb, n->L); Ftot += n->s[si].Fb; }
            n->Fb = Ftot;
            continue;
        }
        if (n->hammer_on) hammer_step(P, n);
        double Ftot = 0, Fk = 0;
        for (int si = 0; si < n->ns; si++) {
            String *s = &n->s[si];
            double Fh = si < n->nhit ? n->Fh[si] : 0.0;
            Fk += Fh;
            if (!n->hammer_on) n->Fh[si] = 0.0;
            s->Fb = string_step(P, s, n->hammer_on ? s->nm : s->nact, Fh, acc, n->yb, n->L, kc_on ? 1.0 / n->mu : 0.0, 1);
            s->dT = kc_on ? s->dT * (0.25 * n->EA) : 0.0;
            if (s->nl > 0) {                         /* longitudinal motion and tension excess push on the bridge through the down-bearing angle */
                double NL = long_step(s, n->EA);
                s->Fb += theta * (NL + s->dT);
            }
            Ftot += s->Fb;
        }
        if (n->knock > 0) {                          /* the frame end's share of the blow, carried to the board by the frame and rim */
            const double x = n->knock * Fk, ak = P->par.knock_fc > 0 ? 1.0 / (1.0 + 2 * PI * P->par.knock_fc * P->dt) : 1.0;
            n->ky = P->par.knock_fc > 0 ? ak * (n->ky + x - n->kx) : x; n->kx = x;
            Ftot += n->ky;
        }
        n->Fb = Ftot;
    }
    PROF_MARK(3);
    /* 5. on a sub-rate tick rebuild the idle strings' drive of the plate (held until the next tick) */
    if (tick) {
        memcpy(pl->dl0, pl->dl, sizeof(float) * K); memset(pl->dl, 0, sizeof(float) * K);
        for (int a = 0; a < P->nact; a++) {
            Note *n = P->act[a];
            if (n->sim == 2) continue;
            float F = (float)(n->Fb * n->gain * cw_of(P, n)); if (F == 0.0f) continue;
            const float *restrict ph = n->phi; float *restrict dl = pl->dl;
            for (int r = 0; r < n->nrange; r++) for (int k = n->kr0[r]; k < n->kr1[r]; k++) dl[k] += ph[k] * F;
        }
    }
    PROF_MARK(5);
    if (++P->phase >= D) P->phase = 0;
    if (g_btrace && g_bnote >= PIANO_LOW) { float fb = (float)P->note[g_bnote - PIANO_LOW].Fb; fwrite(&fb, 4, 1, g_btrace); }
    double ml = 0, mr = 0;
    if (P->mech.n) mech_step(P, &ml, &mr);
    double rl = oL, rr = oR;
    if (P->air || P->conv) {
#ifdef PIANO_GPU
        if (P->gpu) { air_collect(P, rl, rr, ml, mr); P->now++; *outL = *outR = 0; return; }
#endif
        double a_, b_; air_couple(P, rl, rr, ml, mr, &a_, &b_); rl = a_; rr = b_; ml = mr = 0;
    }
    P->now++;
    if (P->par.mech_solo > 0.5) rl = rr = 0;                    /* diagnostics: the action noise alone */
    *outL = (rl + ml) * P->par.out_gain; *outR = (rr + mr) * P->par.out_gain;
}

/* Damper lift-off: the felt pressed each string slightly out of line (static deflection under the damper's weight); lifting it releases
 * that shape and the string rings.  The lift takes a few ms, so the faster modes follow it adiabatically and are hardly excited. */
static void damper_pluck(Piano *P, Note *n) {
    const double F = P->par.damper_force, tau = P->par.damper_lift;
    if (F <= 0 || !n->has_damper) return;
    for (int si = 0; si < n->ns; si++) {
        String *s = &n->s[si]; const double xd = n->xd * s->xd_rel, mass = n->mu * n->L;
        const int nm = n->sim == 2 ? s->nm : s->nlite;          /* an idle string only runs its lowest modes */
        for (int j = 0; j < nm; j++) {
            const double w = s->w[j], q0 = 2.0 * F * sin((j + 1) * PI * xd) / (mass * w * w), r = 1.0 / sqrt(1.0 + 0.25 * w * w * tau * tau);
            s->pk[j] = -q0 * r * w;                   /* the felt peels off over tau: modes much faster than that are hardly excited (r); the energy
                                                         is delivered as a smooth 1 ms velocity pulse, so the bridge force has no jump (no click) */
        }
    }
    n->pl_pos = 0; n->pl_len = (int)(0.001 * P->fs + 0.5); if (n->pl_len < 1) n->pl_len = 1;
    n->hold_until = P->now + (long)(1.5 * P->fs);
}

/* ------------------------------------------------- housekeeping (per block) */
static void housekeeping(Piano *P, int nsamples) {
    int changed = 0;
    double Eall[NK];
    double ramp = nsamples * P->dt / P->par.damper_time;
    for (int i = 0; i < NK; i++) {
        Note *n = &P->note[i];
        if (n->damp != n->damp_target) {
            double dd = n->damp_target - n->damp;
            n->damp += fabs(dd) < ramp ? dd : (dd > 0 ? ramp : -ramp);
            update_dfac(P, n);
            if (n->damp_prev >= 0.5 && n->damp < 0.5 && !n->key_down) { damper_pluck(P, n); if (n->sim == 0) { note_wake(P, n); refresh_vb(P, n); changed = 1; } }
        }
        n->damp_prev = n->damp;
        if (P->kick && n->sim == 0 && n->damp < 0.99 && P->par.sym_enable > 0.5) {      /* a knock while the damper is off: the string rings along */
            note_wake(P, n); refresh_vb(P, n); changed = 1; n->hold_until = P->now + (long)(1.5 * P->fs);
        }
        if (n->cn > 0) {                                 /* a coupling fade in progress */
            n->cn -= nsamples;
            if (n->cn <= 0) { n->cn = 0; if (n->cdir < 0) { note_silence(n); changed = 1; } }
        }
        Eall[i] = 0;
        if (n->sim == 0) continue;
        /* energies */
        double mass = n->mu * n->L * 0.5, Elo = 0, Ehi = 0;
        for (int si = 0; si < n->ns; si++) {
            String *s = &n->s[si];
            for (int j = 0; j < s->nm; j++) {
                double e = 0.5 * mass * (s->v[j] * s->v[j] + s->w[j] * s->w[j] * s->q[j] * s->q[j]);
                if (j < s->nlite) Elo += e; else Ehi += e;
            }
        }
        Eall[i] = Elo + Ehi;
        if (n->sim == 2 && !n->hammer_on) {          /* skip upper modes that have decayed to nothing (relative to the string, and absolutely) */
            double rel = pow(10.0, -P->par.prune_db / 10.0);
            for (int si = 0; si < n->ns; si++) {
                String *s = &n->s[si]; double es = 0;
                for (int j = 0; j < s->nact; j++) es += 0.5 * mass * (s->v[j] * s->v[j] + s->w[j] * s->w[j] * s->q[j] * s->q[j]);
                double thr = es * rel; if (thr < 1e-24) thr = 1e-24;
                int na = s->nact;
                while (na > s->nlite) { int j = na - 1; double e = 0.5 * mass * (s->v[j] * s->v[j] + s->w[j] * s->w[j] * s->q[j] * s->q[j]); if (e > thr) break; s->q[j] = s->v[j] = 0; na--; }
                s->nact = na;
            }
        }
        const int damped = n->has_damper && n->damp > 0.99 && !n->key_down;    /* key up, damper on the strings: dying, retire it early */
        /* A released (damped) note stays fully simulated until it has died, then its coupling fades out and it stops.  It does not go through
           the lite (sympathetic) level: cut to its 16 lowest modes while the bridge still moves, the string's balance against the bridge
           changed and its fundamental rang up again by ~30 dB about a second after the release (heard as a metallic after-ring). */
        if (n->sim == 2 && !n->hammer_on && n->xn == 0 && !damped && Ehi < 1e-19)
            n->xn = (long)(XFADE_S * P->fs);             /* an undamped string whose upper modes have died: blend to lite, then switch (phys_step) */
        if (n->xn > 0 && damped) { n->xn = 0; refresh_vb(P, n); }   /* (released during that blend: stay full) */
        if (n->sim >= 1 && damped && n->xn == 0 && (n->sim == 2 ? Elo + Ehi : Elo) < P->par.retire_e && P->now > n->hold_until && !(n->cn > 0 && n->cdir < 0)) {
            n->cn = (long)(XFADE_S * P->fs); n->cdir = -1;   /* fade the coupling out, then silence it */
        }
    }
    /* sympathetic gating: an idle string wakes only if a partial of something ringing coincides with one of its own partials */
    if (P->par.sym_enable > 0.5) {
        const double wake = P->par.sym_wake; int src[NK], ns = 0; double amp[NK];
        for (int j = 0; j < NK; j++) if (Eall[j] > P->par.sym_src) { src[ns] = j; amp[ns++] = sqrt(Eall[j]); }
        for (int i = 0; i < NK; i++) {
            Note *n = &P->note[i];
            if (n->sim == 2) continue;
            double D = 0; for (int k = 0; k < ns; k++) D += P->align[i * NK + src[k]] * amp[k];
            if (n->sim == 0 && n->damp < 0.99 && D > wake) { note_wake(P, n); changed = 1; refresh_vb(P, n); }
            else if (n->sim == 1 && Eall[i] < 0.1 * P->par.sym_src && D < 0.25 * wake && (!n->has_damper || n->damp < 0.99) && P->now > n->hold_until
                     && !(n->cn > 0 && n->cdir < 0)) { n->cn = (long)(XFADE_S * P->fs); n->cdir = -1; }
            else if (n->cn > 0 && n->cdir < 0 && D > wake) n->cdir = +1, n->cn = (long)(XFADE_S * P->fs) - n->cn;   /* woken again while fading */
        }
    }
    /* voice limiter: too many full notes -> quickly fade the upper modes of the quietest ones (they then drop to lite) */
    {
        int idx[NK], nf = 0; double en[NK];
        for (int i = 0; i < NK; i++) {
            Note *n = &P->note[i];
            if (n->sim != 2 || n->hammer_on) continue;
            double mass = n->mu * n->L * 0.5, e = 0;
            for (int si = 0; si < n->ns; si++) { String *s = &n->s[si]; for (int j = 0; j < s->nm; j++) e += 0.5 * mass * (s->v[j] * s->v[j] + s->w[j] * s->w[j] * s->q[j] * s->q[j]); }
            idx[nf] = i; en[nf++] = e;
        }
        int over = nf - (int)P->par.max_full;
        while (over-- > 0) {
            int k = 0; for (int j = 1; j < nf; j++) if (en[j] < en[k]) k = j;
            Note *n = &P->note[idx[k]];
            for (int si = 0; si < n->ns; si++) { String *s = &n->s[si]; for (int j = s->nlite; j < s->nm; j++) { s->q[j] *= 0.85; s->v[j] *= 0.85; } }
            en[k] = 1e300;
        }
    }
    /* flush tiny plate states (avoid denormals) */
    Plate *pl = &P->plate;
    for (int k = 0; k < pl->K; k++) { if (fabs(pl->p[k]) < 1e-30) pl->p[k] = 0; if (fabs(pl->pv[k]) < 1e-30) pl->pv[k] = 0; }
    P->kick = 0;
    if (changed) rebuild_active(P);
}

/* ----------------------------------------------------------------- render  */
#if defined(__aarch64__)
static void enable_ftz(void) { uint64_t r; __asm__ volatile("mrs %0, fpcr" : "=r"(r)); r |= (1ull << 24); __asm__ volatile("msr fpcr, %0" :: "r"(r)); }
#elif defined(__SSE2__)
#include <xmmintrin.h>
#include <pmmintrin.h>
static void enable_ftz(void) { _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON); _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON); }
#else
static void enable_ftz(void) {}
#endif

#ifdef PIANO_GPU

#ifdef PIANO_GPU
static void air_snapshots(Piano *P) {
    if (P->shot_next >= P->nshot) return;
    const double tsim = P->now * P->dt;
    while (P->shot_next < P->nshot && tsim >= P->shot_t[P->shot_next]) {
        char path[512];
        const char *nm[3] = {"side", "board", "mic"};
        AirView v[3];
        for (int i = 0; i < 3; i++) { memset(&v[i], 0, sizeof v[i]); v[i].gain = getenv("AIR_GAIN") ? (float)atof(getenv("AIR_GAIN")) : 0.03f; v[i].nmark = 2; memcpy(v[i].mark, P->view_mark, sizeof P->view_mark); }
        v[0].axis = 1; v[0].index = P->view_j; v[1].axis = 2; v[1].index = P->view_k0; v[2].axis = 2; v[2].index = P->view_kmic;
        for (int i = 0; i < 3; i++) {
            int nh = P->gdim[0], nv = i == 0 ? P->gdim[2] : P->gdim[1];
            snprintf(path, sizeof path, "%s/%s_%02d_%03dms.png", P->shot_dir, nm[i], P->shot_next, (int)(tsim * 1000 + 0.5));
            airgpu_view_png(P->gpu, path, nh * 8, nv * 8, &v[i]);
        }
        P->shot_next++;
    }
}
#endif
/* GPU mode: physics for a stretch of samples first (recording what the grid needs), one batched GPU run, then the output conversion. */
static void render_gpu(Piano *P, float *left, float *right, int nframes) {
    const int per = P->dec == 2 ? 1 : P->os;                       /* physics steps per physics-rate sample pulled by the converter below */
    double *L = malloc(sizeof(double) * P->raw_cap), *R = malloc(sizeof(double) * P->raw_cap);
    int done = 0;
    while (done < nframes) {
        int n = nframes - done, nph;
        for (;;) {                                                  /* the largest chunk whose grid steps fit in one batch */
            nph = P->dec == 2 ? (P->hphase == 0 ? (n + 1) / 2 : n / 2) : P->os * n;
            if (nph <= P->raw_cap - 8 && nph / P->air_d + 1 <= (P->gchunk > 0 ? P->gchunk : airgpu_max_batch(P->gpu))) break;
            n /= 2;
        }
        const int blk = (64 * P->os) / P->dec > 0 ? (64 * P->os) / P->dec : 1;
        for (int s = 0; s < nph;) { int g = nph - s < blk ? nph - s : blk; housekeeping(P, g); for (int i = 0; i < g; i++) { double a, b; phys_step(P, &a, &b); } s += g; }
        air_finish(P, L, R);
        air_snapshots(P);
        int q = 0;
        for (int i = 0; i < n; i++) {
            if (P->dec == 2) {
                if (P->hphase == 0) {
                    double l = L[q], r = R[q]; q++;
                    for (int k = 0; k < 3; k++) { P->hL[k] = P->hL[k + 1]; P->hR[k] = P->hR[k + 1]; }
                    P->hL[3] = l; P->hR[3] = r;
                    left[done + i] = (float)P->hL[1]; right[done + i] = (float)P->hR[1]; P->hphase = 1;
                } else {
                    left[done + i] = (float)((-P->hL[0] + 9 * P->hL[1] + 9 * P->hL[2] - P->hL[3]) * (1.0 / 16)); right[done + i] = (float)((-P->hR[0] + 9 * P->hR[1] + 9 * P->hR[2] - P->hR[3]) * (1.0 / 16));
                    P->hphase = 0;
                }
            } else if (P->os == 1) { left[done + i] = (float)L[q]; right[done + i] = (float)R[q]; q++; }
            else {
                double l0 = L[q], r0 = R[q], l1 = L[q + 1], r1 = R[q + 1]; q += 2;
                int NT = P->ntaps;
                memmove(P->histL + 2, P->histL, sizeof(double) * (NT - 2)); memmove(P->histR + 2, P->histR, sizeof(double) * (NT - 2));
                P->histL[1] = l0; P->histL[0] = l1; P->histR[1] = r0; P->histR[0] = r1;
                double sl = 0, sr = 0;
                for (int t = 0; t < NT; t++) { sl += P->taps[t] * P->histL[t]; sr += P->taps[t] * P->histR[t]; }
                left[done + i] = (float)sl; right[done + i] = (float)sr;
            }
        }
        done += n; (void)per;
    }
    free(L); free(R);
}
#endif

void piano_render(Piano *P, float *left, float *right, int nframes) {
    enable_ftz();
#ifdef PIANO_GPU
    if (P->gpu) { render_gpu(P, left, right, nframes); room_apply(P, left, right, nframes); return; }
#endif
    const int BLK = 64;
    int done = 0;
    while (done < nframes) {
        int n = nframes - done < BLK ? nframes - done : BLK;
        view_tick(P, n);
        PROF_BEGIN(); housekeeping(P, (n * P->os) / P->dec); PROF_MARK(6);
        for (int i = 0; i < n; i++) {
            double l = 0, r = 0;
            if (P->dec == 2) {
                /* physics at half rate: every other output sample is a cubic interpolation between physics outputs */
                if (P->hphase == 0) {
                    phys_step(P, &l, &r);
                    for (int k = 0; k < 3; k++) { P->hL[k] = P->hL[k + 1]; P->hR[k] = P->hR[k + 1]; }
                    P->hL[3] = l; P->hR[3] = r;
                    left[done + i] = (float)P->hL[1]; right[done + i] = (float)P->hR[1];
                    P->hphase = 1;
                } else {
                    left[done + i] = (float)((-P->hL[0] + 9 * P->hL[1] + 9 * P->hL[2] - P->hL[3]) * (1.0 / 16)); right[done + i] = (float)((-P->hR[0] + 9 * P->hR[1] + 9 * P->hR[2] - P->hR[3]) * (1.0 / 16));
                    P->hphase = 0;
                }
            } else if (P->os == 1) {
                phys_step(P, &l, &r);
                left[done + i] = (float)l; right[done + i] = (float)r;
            } else {
                /* two physics steps per output sample; ring buffer holds interleaved L/R history */
                double l0, r0, l1, r1;
                phys_step(P, &l0, &r0); phys_step(P, &l1, &r1);
                int NT = P->ntaps;
                memmove(P->histL + 2, P->histL, sizeof(double) * (NT - 2)); memmove(P->histR + 2, P->histR, sizeof(double) * (NT - 2));
                P->histL[1] = l0; P->histL[0] = l1; P->histR[1] = r0; P->histR[0] = r1;
                double sl = 0, sr = 0;
                for (int t = 0; t < NT; t++) { sl += P->taps[t] * P->histL[t]; sr += P->taps[t] * P->histR[t]; }
                left[done + i] = (float)sl; right[done + i] = (float)sr;
            }
        }
        done += n;
    }
    room_apply(P, left, right, nframes);
}

/* -------------------------------------------------------------- diagnostics */
void piano_describe_note(const Piano *P, int midi) {
    const Note *n = &P->note[midi - PIANO_LOW];
    double f1 = n->s[0].w[0] / (2 * PI);
    double f2 = n->s[0].nm > 1 ? n->s[0].w[1] / (2 * PI) : 0;
    double r = f2 / (2 * f1), B = (r * r - 1) / (4 - r * r);
    printf("note %d: %d string(s)%s%s  L=%.3f m  mu=%.3f g/m  T=%.0f N  f1=%.3f Hz (ET %.3f)  B~%.2e  modes=%d (lite %d)\n",
           midi, n->ns, n->wound ? " wound" : "", n->has_damper ? "" : " undamped", n->L, n->mu * 1e3, n->s[0].T, f1,
           P->par.a4 * pow(2, (midi - 69) / 12.0), B, n->s[0].nm, n->s[0].nlite);
    { int tot = 0; for (int r = 0; r < n->nrange; r++) tot += n->kr1[r] - n->kr0[r]; printf("   lite: %d modes/string, %d plate-mode ranges covering %d of %d plate modes\n", n->s[0].nlite, n->nrange, tot, P->plate.K); }
    printf("   hammer m=%.2f g K=%.3g p=%.2f  strike a=%.3f  Zs=%.2f Ns/m  damper at %.3f\n", n->mh * 1e3, n->K, n->p, n->a, n->Zs, n->xd);
}
