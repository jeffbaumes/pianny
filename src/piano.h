/* piano.h - physical-model grand piano.
 *
 * Everything is derived from construction: each of the 88 notes has string
 * length, tension, wire diameter (core + winding in the bass), a felt hammer
 * with a power-law contact spring, dampers, and a shared bridge/soundboard.
 * The sound is whatever the coupled physics produces.
 *
 *   strings    exact clamped Euler-Bernoulli modes (stiffness => inharmonicity),
 *              frequency dependent internal/air loss, up to 3 strings per unison
 *   hammer     nonlinear felt  F = K d^p (implicit contact solve, multi-string)
 *   bridge     strings push the soundboard and the moving bridge pushes back on
 *              the strings -> prompt sound / after sound, beating, sympathetic ringing
 *   soundboard modal plate (hundreds of modes), position dependent bridge admittance,
 *              stereo radiation
 *   dampers    felt dampers with contact ramp, node positions respected
 *   pedals     sustain (continuous / half pedal), sostenuto, una corda
 */
#ifndef PIANO_H
#define PIANO_H
#include <stddef.h>

#define PIANO_LOW 21
#define PIANO_NKEYS 88

/* Calibrated voicing curves (radiation weighting in dB at half-octave nodes from 31.5 Hz, per-note level in
 * dB at nodes every 12 semitones from MIDI 21).  Defaults live in voicing.def, written by tools/voicing_fit.py. */
#include "voicing.def"
#define PIANO_NRAD 19
#define PIANO_NLVL 8
#define PIANO_NMECH 9  /* octave-band gains of the action noise, bands centred 31.25*2^k Hz */
#define PIANO_NREG 7   /* register nodes for hammer tables (MIDI 28 39 52 64 76 88 102) */

/* name, default.  Units in the comment. */
#define PIANO_PARAM_LIST(X) \
    X(a4, 440.0)               /* Hz */ \
    X(os, 1)                   /* physics rate / output rate: 2 (oversampled), 1, or 0.5 (22 kHz physics, interpolated; band-limits to ~9 kHz) */ \
    X(tension_plain, 720.0)    /* N per plain string */ \
    X(tension_wound, 820.0)    /* N per wound string */ \
    X(wound_below, 49)         /* notes below this MIDI number are wound */ \
    X(ei_scale, 1.0)           /* multiplier on wire bending stiffness */ \
    X(wound_ei_boost, 0.7)     /* extra stiffness from winding */ \
    X(core_scale, 1.0)         /* wound-string core diameter scale */ \
    X(long_c_scale, 1.0)       /* multiplier on the measured longitudinal wave speed table */ \
    X(loss_a0, 0.17558)           /* internal+air loss, 1/s */ \
    X(loss_a1, 0.094946)           /* ... per kHz */ \
    X(loss_a2, 0.012573)           /* ... per kHz^2 */ \
    X(wound_a0_scale, 0.45)    /* multiplier on the constant loss term for wound strings (on top of wound_loss_mult) */ \
    X(wound_loss_mult, 1.8557) \
    X(unison_cents, 0.6)       /* rms unison mistuning (on top of unison_min) */ \
    X(unison_min, 0.3)         /* smallest unison mistuning a tuner leaves, cents (the strings of a unison never agree exactly) */ \
    X(ei_jitter, 0.04)         /* relative rms spread of the bending stiffness between the strings of a unison (wire tolerance ~1% in diameter) */ \
    X(strike_ratio, 0.12)      /* hammer strike point / string length */ \
    X(hammer_mass_scale, 1.0) \
    X(hammer_k_scale, 1.0) \
    X(hammer_p_shift, 0.0)     /* added to the felt exponent p, weighted by register (none on the lowest bass, full E2..C6, 0.3 at the top) */ \
    X(vel_min, 0.35)           /* m/s at MIDI velocity 1 */ \
    X(vel_max, 5.5)            /* m/s at MIDI velocity 127 */ \
    X(vel_gamma, 1.6) \
    X(vel_mode, 0)             /* 0: calibrated register/velocity tables, 1: simple vel_min..vel_max law */ \
    X(hammer_loss, 0.0)        /* felt hysteresis: F *= 1 + loss*ddot  (s/m) */ \
    X(knock_g, 3.0)            /* frame knock: the blow taken by the agraffe / capo end (share 1 - a of the hammer force) shakes the iron frame, */ \
    X(knock_m0, 84.0)          /* ... and rim, and the board rings with its own modes: the treble's "tock" between the partials.  knock_g is an */ \
    X(knock_m1, 96.0)          /* ... effective transmission (it also lumps the action / key-bed paths), fitted to the recordings' non-partial */ \
    X(knock_fc, 1000.0)        /* ... attack energy (tools/noise_cmp.py); ramps in from knock_m0 to knock_m1.  The frame passes the sharp part of */ \
                               /* ... the blow, not its slow push: 1st-order high pass at knock_fc, Hz (0 = off) */ \
    X(una_k_scale, 0.55)       /* felt softening with una corda */ \
    X(string_fmax, 9000.0)    /* highest string mode simulated */ \
    X(string_nmax, 300)        /* max modes per string */ \
    X(lite_fmax, 2500.0)       /* modes kept for sympathetic (idle) strings */ \
    X(lite_nmax, 16) \
    X(max_full, 20)            /* at most this many notes keep their full mode set (quietest are faded to lite) */ \
    X(sym_width, 4.0)          /* Hz: partial coincidence width for waking idle strings */ \
    X(sym_src, 1.0e-10)        /* idle strings below this energy (J) neither drive others nor stay awake without a resonant partner */ \
    X(sym_wake, 1.0e-4)        /* wake an idle string when sum(coincidence * sqrt(energy)) of ringing notes exceeds this (sqrt J) */ \
    X(lite_div, 4)             /* idle (sympathetic) strings are advanced every lite_div-th physics step */ \
    X(lite_bw, 15.0)           /* Hz margin around partials for idle-string coupling */ \
    X(plate_G0, 0.00027473)        /* mean bridge conductance (m/s per N) */ \
    X(plate_G_tilt, -0.6726)       /* conductance ~ (f/1k)^tilt */ \
    X(plate_G_knee, 157.48)       /* below this frequency the mean conductance stops rising (Hz; 0 = no limit) */ \
    X(plate_fmax, 9000.0) \
    X(frame_G0, 5e-5)          /* conductance of the agraffe / capo end (iron frame) at 1 kHz, m/s per N, rising as f^2: string loss 2 f1 Zs G_f */ \
    X(plate_zeta0, 0.010)      /* modal damping ratio = z0 + z1 f (loss factor ~2%, Ege et al.) */ \
    X(plate_zeta1, 0.0) \
    X(plate_zeta_lf, 0.0)      /* extra damping ratio of the lowest board modes, zeta += zeta_lf (150 Hz / f)^2 (energy lost into the rim and case) */ \
    X(plate_seed, 7)           /* seed of the rib/bridge irregularity */ \
    X(board_a, 1.45)           /* soundboard extent, bass -> treble, m */ \
    X(board_b, 1.10)           /* front -> back, m */ \
    X(plate_dx, 120.0)         /* homogenised dynamic rigidity D/(rho h) along / across the grain, m^4/s^2 (measured ~100) */ \
    X(plate_dy, 85.0) \
    X(plate_hfac, 1.0)         /* twisting rigidity 2H = hfac * 2 sqrt(Dx Dy) */ \
    X(plate_fstiff, 0)     /* crown / rim stiffening: f^2 = f_plate^2 + fstiff^2 */ \
    X(plate_clamped, 1)        /* 1 = edges clamped by the rim: wavenumbers (m + 1/2) pi / a (clamped-beam roots) instead of m pi / a */ \
    X(plate_irreg, 0.03)       /* relative rms irregularity of the mode frequencies (rib spacing, bridge mass) */ \
    X(tb_x0, 1.28)             /* treble bridge: from the top note to the break, board coordinates in m */ \
    X(tb_y0, 0.10) \
    X(tb_x1, 0.55) \
    X(tb_y1, 0.82) \
    X(bb_x0, 0.48)             /* bass bridge: from the break to the lowest note */ \
    X(bb_y0, 0.88) \
    X(bb_x1, 0.14) \
    X(bb_y1, 0.40) \
    X(micl_x, 0.30)            /* microphones: x along the board, y in front of the board (negative), z above the board plane, m */ \
    X(micl_y, -1.0) \
    X(micl_z, 0.5) \
    X(micr_x, 1.15) \
    X(micr_y, -1.0) \
    X(micr_z, 0.5) \
    X(lid_on, 1.0)             /* raised lid reflects the sound radiated upwards */ \
    X(lid_angle, 35.0)         /* degrees from horizontal, hinged on the bass-side edge */ \
    X(lid_hinge_z, 0.12) \
    X(lid_refl, 0.9) \
    X(under_delta, 0.35)       /* extra path of the radiation from the underside of the board, m */ \
    X(under_beta, 0.6)         /* its strength relative to the top face (opposite phase: low-frequency cancellation) */ \
    X(bridge_foot, 0.07)       /* length of the bridge foot over which a string drives the board (spatial filtering of the modes), m */ \
    X(rad_grid, 5.0)           /* radiation integral: cells per acoustic wavelength */ \
    X(rad_fc, 450.0)           /* radiation efficiency corner, Hz */ \
    X(rad_order, 2.0)          /* low-frequency roll-off order of the radiation efficiency (amplitude ~ f^order) */ \
    X(out_gain, 1.0) \
    X(damper_r24, 0.10)  /* damper felt resistance / string impedance at C1, C2, C3, C4, C5, C6 (the felts differ by register as the hammers do: */ \
    X(damper_r36, 0.067) /* big blocks on the heavy bass strings, small wedges in the treble), interpolated in MIDI, constant beyond; fitted to */ \
    X(damper_r48, 0.029) /* the Salamander release recordings (per-partial level 0.4 and 0.8 s after the key is let go) */ \
    X(damper_r60, 0.028) \
    X(damper_r72, 0.0165)\
    X(damper_r84, 0.010) \
    X(damper_time, 0.03)       /* s for damper to settle on the strings */ \
    X(damper_top, 90)          /* highest damped note */ \
    X(damper_width, 0.025)     /* m: felt wedge width (smears the nodal positions) */ \
    X(damper_width_wound, 0.025) /* m: the same for the wound bass strings, whose dampers are larger felt blocks */ \
    X(damper_rot, 0.025)        /* the felt also drags along the string (shear), resisting its slope under the pad; its grip length as a share of the
                                  string length (the felts scale with the strings: big blocks in the bass, small wedges higher up). Mode n is damped by
                                  <sin^2> + (n pi rot)^2 <cos^2> over the contact, so a mode with a node under the felt is still gripped */ \
    X(damper_jitter, 0.003)    /* m: rms spread of the felt's contact line across the strings of a unison */ \
    X(damper_gap, 0.005)       /* m: the damper felt sits this far beyond the hammer's strike line (towards the bridge), as on a grand; partials
                                  with a node under the felt then also have one near the strike point, so the hammer hardly excites them */ \
    X(damper_force, 0.0)       /* weight of the damper felt on each string, N: lifting it off releases the strings' static deflection (0 = off: inaudible in practice) */ \
    X(damper_lift, 0.006)      /* time the felt takes to leave the string, s (modes faster than this are hardly excited) */ \
    X(damper_fhi, 1500.0)       /* above this frequency the damper grips the string less: rate / (1 + (f / fhi)^2) (Hz; 0 = off) */ \
    X(kc_enable, 1.0)          /* Kirchhoff-Carrier tension modulation (pitch glide, sidebands) */ \
    X(kc_fmax, 3000.0)         /* tension modulation acts on modes below this frequency */ \
    X(prune_db, 70.0)          /* drop upper modes this far below the string's total energy */ \
    X(retire_e, 1e-10)         /* a released (damped) note whose string energy (J) falls below this drops its upper modes, then stops being simulated (tails then end below -90 dBFS) */ \
    X(kc_scale, 1.0)           /* multiplier on the wire's axial stiffness EA */ \
    X(long_enable, 1.0)        /* longitudinal string modes driven by transverse motion (phantom partials) */ \
    X(long_top, 52)            /* longitudinal modes only for notes below this MIDI number (the recordings show phantom partials only in the wound bass) */ \
    X(polar_fmax, 3000.0)      /* horizontal polarisation only for modes below this frequency */ \
    X(long_nmax, 10)           /* longitudinal modes per string */ \
    X(long_nt, 40)             /* transverse modes taking part in the nonlinear coupling */ \
    X(long_sigma, 40.0)        /* longitudinal loss rate, 1/s */ \
    X(bridge_angle, 0.03)      /* down-bearing angle: vertical part of the longitudinal/tension force at the bridge */ \
    X(polar_enable, 1.0)       /* second (horizontal) string polarisation: slowly decaying after sound */ \
    X(polar_nmax, 24)          /* modes per string given a horizontal partner */ \
    X(polar_eps, 0.15643)         /* fraction of the hammer force in the horizontal plane */ \
    X(polar_eta, 0.26621)         /* coupling of the horizontal polarisation to the bridge (relative) */ \
    X(polar_detune, 0.35)      /* rms frequency offset of the horizontal polarisation, cents */ \
    X(couple_back, 1.0)        /* 1 = moving bridge acts on strings */ \
    X(sym_enable, 1.0)         /* sympathetic resonance of idle undamped strings */ \
    X(seed, 12345) \
    X(mech_enable, 1.0)        /* action / case noises: key bottom, backcheck, key release, damper felt, pedals */ \
    X(mech_modes, 240)         /* case resonators (more = more detailed noise texture) */ \
    X(mech_fmin, 40.0) \
    X(mech_fmax, 6000.0) \
    X(mech_tau_lo, 0.105)       /* amplitude decay time of the case resonances at 60 Hz, s */ \
    X(mech_tau_hi, 0.006)      /* ... at 4 kHz (a click, not a ring) */ \
    X(mech_key_delay, 0.002)   /* key bottom after the hammer meets the strings, s */ \
    X(mech_bc_db, -30.0)       /* backcheck catching the hammer, re key-bottom thump */ \
    X(mech_bc_delay, 0.07) \
    X(mech_up_db, -20.0)       /* key returning to the front rail */ \
    X(mech_damper_db, -24.0)   /* damper felt landing on sounding strings */ \
    X(mech_pedal_down_db, -24.6) \
    X(mech_pedal_up_db, -27.0) \
    X(mech_una_db, -20.0) \
    X(mech_pd_db0, -40.0) X(mech_pd_db1, -13.4) X(mech_pd_db2, -20.8) X(mech_pd_db3, -6.2) X(mech_pd_db4, -31.9) X(mech_pd_db5, -10.0) X(mech_pd_db6, -0.7) X(mech_pd_db7, -40.0) X(mech_pd_db8, -40.0) /* spectrum of the sustain pedal going down (dB per octave band 31 Hz .. 8 kHz, on top of mech_db*; fitted to recordings by tools/pedal_fit.py) */ \
    X(mech_pu_db0, -40.0) X(mech_pu_db1, -18.6) X(mech_pu_db2, -38.2) X(mech_pu_db3, -40.0) X(mech_pu_db4, -40.0) X(mech_pu_db5, -36.6) X(mech_pu_db6, -17.6) X(mech_pu_db7, -40.0) X(mech_pu_db8, -40.0) /* ... and coming up */ \
    X(mech_pp_extra, -3.0)     /* extra drop of the key-bottom noise from mf (velocity 80) to pp (velocity 32), dB; mf level per band: mech_vdb* */ \
    X(mech_board, 0.0)         /* the pedals' knocks also shake the soundboard through the case (force per unit noise signal); undamped strings then ring along */ \
    X(mech_treble_db, -16.0)   /* key-bed / backcheck / key-return noise of the treble keys re the middle (ramp from MIDI 64 to 84) */ \
    X(mech_soft_tilt, -3.0)    /* spectral tilt of the felt-on-felt knocks (backcheck, key return, damper landing), dB/octave about 250 Hz */ \
    X(mech_felt_key, 0.004)    /* contact time of the felt / cloth that stops a key, hammer (backcheck) or key on the front rail, s */ \
    X(mech_felt_damper, 0.010) /* ... a damper landing on the strings */ \
    X(mech_felt_pedal, 0.006)  /* ... the pedal trapwork (felt-padded) */ \
    X(mech_pnoise, 1)          /* pedals make a short soft noise burst (felt and cloth rubbing / settling) instead of exciting the ringing case resonators */ \
    X(mech_pnoise_gain, 1.0)   /* level of the burst, with mech_mf_db + mech_pedal_down_db / mech_pedal_up_db (fitted by tools/pedal_fit.py) */ \
    X(mech_pnoise_att, 0.006)  /* its rise time, s */ \
    X(mech_pnoise_tau_dn, 0.030) /* its decay time constant, pedal down / up, s */ \
    X(mech_pnoise_tau_up, 0.025) \
    X(mech_pnoise_hp_dn, 90.0) /* the thud's band (2nd-order high pass, 4th-order low pass), pedal down, Hz */ \
    X(mech_pnoise_lp_dn, 300.0) \
    X(mech_pnoise_hf_dn, -30.0) /* ... plus a faint rustle (2nd-order low pass at mech_pnoise_hf_fc), dB re the thud */ \
    X(mech_pnoise_hf_fc, 1000.0) \
    X(mech_pnoise_hp_up, 50.0) /* ... pedal up */ \
    X(mech_pnoise_lp_up, 115.0) \
    X(mech_pnoise_hf_up, -40.0) \
    X(mech_solo, 0)            /* diagnostics: output only the action noise (direct path; air_enable=0) */ \
    X(mech_mf_db, -12.0)       /* reference level for the other events (re the ff key-bottom level) */ \
    X(air_enable, 0)           /* 3D wave propagation around the instrument radiates the board below air_fx: 1 = grid stepped along with the physics (slow); 2 = the grid's responses precomputed once (cached) and convolved (fast) */ \
    X(air_irlen, 0.20)         /* air_enable=2: length of the precomputed responses, s */ \
    X(air_irtrim, 0.12)        /* air_enable=2: use only this much of the stored responses, s (they are computed to air_irlen; 0 = all) */ \
    X(air_block, 1024)         /* air_enable=2: convolution partition, grid steps (adds this much latency) */ \
    X(air_rate, 44100.0)       /* sample rate of the 3D grid, Hz (never above the physics rate); the grid spacing follows from the stability limit (dx = 2.72 cm at 22.05 kHz, 1.36 cm at 44.1 kHz) */ \
    X(air_fx, 0.0)             /* crossover between the grid and the Rayleigh radiation, Hz (0 = air_rate / 14, about 8 cells per wavelength) */ \
    X(air_srcfac, 1.5)         /* plate modes up to this multiple of the crossover drive the grid */ \
    X(air_gpu, 0)              /* run the 3D grid on the GPU (WebGPU); the plate and strings stay on the CPU and steps are batched */ \
    X(air_scene, 0)            /* 0 = the instrument, 1 = the board alone in an infinite rigid baffle (check against the Rayleigh integral) */ \
    X(air_mech, 1)             /* action / pedal noises are acoustic sources inside the grid (key bed, pedals, dampers) instead of being added to the output */ \
    X(air_mech_r0, 1.0)        /* the noise bank is calibrated as the free-field pressure at this distance from its source, m */ \
    X(air_mech_hf_db, -16.0)   /* diffraction shadow of the action cavity above the grid's bandwidth (the key bed, key slip and rim hide the source) */ \
    X(air_mech_f0, 700.0)      /* ... shadow corner, Hz */ \
    X(air_threads, 0)          /* 0 = one per physical core */ \
    X(air_npml, 8)             /* absorbing layer, cells */ \
    X(air_pad, 0.25)           /* free space between the instrument / microphones and the absorbing layer, m */ \
    X(air_floor_beta, 0.10)    /* floor admittance (0 = rigid, 1 = matched); negative: no floor, open all round (anechoic) */ \
    X(air_floor_z, -0.64)      /* floor height below the soundboard plane, m */ \
    X(air_wall_beta, 0.02)     /* rim and lid admittance */ \
    X(air_rim_t, 0.05)         /* rim thickness, m */ \
    X(air_rim_bot, -0.14)      /* bottom of the rim below the soundboard plane, m */ \
    X(air_frame_on, 1)         /* cast-iron plate with its struts and windows above the board */ \
    X(air_frame_z, 0.055)      /* height of the plate above the board, m */ \
    X(air_keybed_on, 1)        /* key bed and cheek blocks in front of the board */ \
    X(air_lid_y0, 0.25)        /* the lid starts this far behind the front edge of the board, m */ \
    X(room_enable, 0)          /* 1 = put the piano in a room: image-source reflections + diffuse tail (the recordings it is calibrated to are anechoic) */ \
    X(room_lx, 12.0)           /* room size, m (x along the keyboard, y front to back, z up) */ \
    X(room_ly, 9.0) \
    X(room_lz, 5.0) \
    X(room_px, 4.0)            /* where the board's corner (bass end, front) stands in the room, m; the board is air_floor_z above the floor */ \
    X(room_py, 4.5) \
    X(room_alpha0, 0.18)       /* absorption coefficient of the surfaces, octave bands 125 Hz .. 8 kHz */ \
    X(room_alpha1, 0.15) \
    X(room_alpha2, 0.13) \
    X(room_alpha3, 0.13) \
    X(room_alpha4, 0.14) \
    X(room_alpha5, 0.16) \
    X(room_alpha6, 0.20) \
    X(room_len, 2.5)           /* length of the room response, s */ \
    X(room_gain, 1.0)          /* level of the room sound (1 = physical, relative to the direct sound at the microphones) */ \
    PIANO_VOICING_LIST(X)

typedef struct PianoParams {
#define X(n, d) double n;
    PIANO_PARAM_LIST(X)
#undef X
} PianoParams;

typedef struct Piano Piano;

void piano_params_default(PianoParams *p);
/* returns 0 if name known */
int piano_params_set(PianoParams *p, const char *name, double value);
void piano_params_print(const PianoParams *p);

Piano *piano_create(double sample_rate, const PianoParams *p);
void piano_destroy(Piano *p);

/* note: MIDI 21..108, vel: 1..127 */
void piano_note_on(Piano *p, int note, int vel);
void piano_note_off(Piano *p, int note);
/* silently depress (held=1) or release a key: the damper lifts, no hammer strikes (sympathetic resonance) */
void piano_key_hold(Piano *p, int note, int held);
/* pedal: 0 sustain, 1 sostenuto, 2 una corda; value 0..1 (continuous) */
void piano_pedal(Piano *p, int pedal, double value);
void piano_all_notes_off(Piano *p);
/* Change the listening position while playing: the microphones (micl_*, micr_*), the lid (lid_on, lid_angle, lid_hinge_z, lid_refl), the room
 * (room_*) and out_gain are taken from v, the rest of the instrument stays.  Computes the board's radiation to the new position (~0.1-0.3 s,
 * on the calling thread, never the audio thread) and hands it to the renderer, which crossfades to it over ~40 ms while notes keep ringing.
 * Returns 0; 1 while the previous change is still fading in (call again shortly); -1 with the 3D air model (its responses are precomputed for
 * one position).  Call it from one thread at a time. */
int piano_set_view(Piano *p, const PianoParams *v);
/* audio thread, instead of piano_render while the piano is not being played: completes a pending piano_set_view */
void piano_view_idle(Piano *p, int nframes);
/* voicing while playing, from each note's next strike; call it between renders (the audio thread):
 *   PIANO_FELT_STIFFNESS  hammer_k_scale: every hammer's felt stiffness (harder: a little brighter and louder)
 *   PIANO_FELT_CURVE      hammer_p_shift: added to the felt's force exponent p (F = K x^p), weighted by register.  Lower = the felt stays hard over the whole
 *                         blow, a sharper force pulse: much more energy above 2 kHz (the calibration to the Iowa recordings is 0; -0.6 is
 *                         about as bright as the common sampled pianos)
 *   PIANO_KNOCK           knock_g: the treble frame knock */
enum { PIANO_FELT_STIFFNESS, PIANO_FELT_CURVE, PIANO_KNOCK };
void piano_set_voicing(Piano *p, int which, double value);
/* render stereo output (not interleaved) */
void piano_render(Piano *p, float *left, float *right, int nframes);

/* diagnostics */
#include <stdio.h>
void piano_trace_bridge(FILE *f, int midi);
void piano_trace_hammer(FILE *f);   /* prints t, total force, hammer pos, hammer vel per physics step */
void piano_describe_note(const Piano *p, int note);
int piano_active_notes(const Piano *p);
int piano_sim_counts(const Piano *p, int *lite, long *modes);
int piano_latency(const Piano *p);  /* output samples by which the sound lags the events (the precomputed radiation's block convolution) */   /* full notes, lite notes, total string modes simulated */
#endif
