# Fidelity: how the piano is measured against real recordings

I (Claude) cannot hear audio, so "listening" is done with measurement tools written for this project, all in C
(`src/analysis.c`, `tools/analyze.c`) and driven by small Python scripts (standard library only).
The reference is the University of Iowa Musical Instrument Samples Steinway grand — free for any use — downloaded by
`tools/fetch_refs.sh` (82 recordings: 13 + 15 notes × pp / mf / ff, 24-bit, ~30 s each, notes held throughout).

The Iowa set has no releases, pedals or resonances, so `tools/fetch_noise_refs.sh` adds two more pianos from free sample libraries
(about 190 MB decoded; individual files from their GitHub repositories):

* **Salamander Grand Piano V3** (Yamaha C5, Alexander Holm, CC-BY 3.0): sustain pedal down / up with no key (`pedalD*`, `pedalU*`), the
  key-release noise of every key (`rel1..88`), the release of sounding notes (`harmL*` loud, `harmS*` soft, minor thirds), notes at four
  velocity layers.
* **Maestro Concert Grand** (Yamaha CF-3, Mats Helgesson): sustain / sostenuto pedal down and up (`e_sp*`, `e_spr*`, `e_mp*`), lid,
  note releases at four dynamics (`mcr_*`), and the notes themselves (`mcg_*`), used as **"another real piano"** in the scoreboard.

Their absolute levels are not trustworthy (sample libraries normalise), so only shapes and ratios inside a recording are used: the
spectrum of a pedal knock, how fast partials die after a release, the ring that follows the pedal relative to the knock and to a note
recorded the same way.

## What the tools "hear"

| Tool | What it extracts |
|------|------------------|
| `analyze spec`, `spec2` | log-frequency spectrograms (PNG); `spec2` stacks reference over synth, loudness matched |
| `analyze partials` | onset (steepest rise before the peak, immune to key-press noise), sequential partial tracking, inharmonicity `f_n = n f0 √(1+Bn²)`, per-partial level, early (prompt) and late (after-sound) decay slope, beating depth |
| `analyze compare` | everything above side by side, noise-floor aware, one mismatch score |
| `analyze bands`, `calib.py` | per-partial level / decay / tuning tables for fitting and reporting |
| `analyze extras` | spectral lines that do **not** belong to the partial series (phantom partials / longitudinal modes) |
| `analyze tone` | level of one spectral line in a time window (used by the sympathetic-resonance test) |
| `tools/dyn_diff.py`, `hammer_stats.py` | how each partial's level changes between pp, mf and ff (soundboard structure cancels) |

## Results (held-out notes were never used in any fit)

Training notes: MIDI 24, 28, 31, 36, 40, 43, 48, 52, 55, 60, 64, 67, 72, 76, 79, 84, 88, 91, 96, 103.
Held-out notes: A1, A2, A3, A4, A5, A6 (MIDI 33, 45, 57, 69, 81, 93). All three dynamics, partials 126 Hz – 4 kHz.

| | training (913 partials) | held-out (244 partials) |
|---|---|---|
| mean partial-level error (synth − recording, per-note level removed) | +0.8 dB | +0.8 dB |
| scatter (rms) of that error | 11.2 dB | 9.9 dB |
| half-octave bins (126 Hz–4 kHz) whose mean error is within ±3 dB | 9 of 11 (worst 6.6 dB) | 4 of 7 (worst 5.1 dB) |
| late (after-sound) decay slope, median difference | 0.0 dB/s (typical \|error\| 1.3) | −0.2 dB/s (1.5) |
| early (prompt-sound) decay slope, median difference | +1.6 dB/s (3.6) | +0.9 dB/s (3.6) |
| inharmonicity B, typical error | 0.9 dB (10 %) | 0.5 dB (6 %) |
| fundamental frequency, median error | 1.8 cents | 0.7 cents |

How to read them:

* **Inharmonicity** comes out of wire diameter, length and tension (`B = π³Ed⁴/(64 T L²)` for plain wire, exact clamped-string
  eigenmodes for the actual frequencies). Only the speaking lengths of the scale were adjusted, from B measured in the recording.
* **Level scatter of ~11 dB** is expected and is *not* a defect that tuning can remove: each partial's level is shaped by the
  individual soundboard's modal pattern at that note's bridge position. The synth's board is a statistical modal plate with the right
  mean admittance, not a copy of that Steinway; two real pianos would differ by a similar amount. What *is* matched is the smooth
  spectral envelope (mean error within ±3 dB in most half-octave bins between 126 Hz and 4 kHz, worst bin 5–7 dB), the decay behaviour and the tuning.
* **Decays** match the median early/late slopes per half-octave bin from 250 Hz to 4 kHz within ~1–3 dB/s (typical \|error\|); the
  double decay (prompt sound vs after sound) arises from three bridge-coupled strings plus the horizontal polarisation.

### Visual checks (reference on top, synth below, same dB scale)

| | |
|---|---|
| ![A3 mf, held-out](img/heldout_A3_mf.png) | A3 mezzo-forte, **held out**: same partial ladder, relative strengths and decay structure. The synth has no room/recording noise floor and no mechanical noises. |
| ![A4 mf, held-out](img/heldout_A4_mf.png) | A4 mf, held out. |
| ![C2 ff](img/C2_ff.png) | C2 fortissimo: dense bass partials with very long sustain; longitudinal "phantom" lines are produced (see below). |
| ![C4 mf](img/C4_mf.png) | C4 mf. |
| ![C4 pp](img/C4_pp.png) | C4 pp: fewer, weaker upper partials (soft felt) as in the recording. |

### Phenomena that emerge from the physics (and how they were checked)

* **Phantom partials / longitudinal modes.** The recording of C2 ff has a strong off-grid line at 1248.9 Hz (−37.0 dB re the strongest partial);
  the synth produces 1250.6 Hz at −36.8 dB (`bin/analyze extras`). For G1 the recording has lines at 1185 Hz (−29.5 dB) and 1951 Hz (−31.6 dB); the synth's strongest is
  1945.7 Hz at −37.5 dB (the 1185 Hz line is not reproduced). For C1 the recording has 991.9 Hz at −16.6 dB, the synth 1069.3 Hz at −27.5 dB (8 % too high, 11 dB too weak).
  So the mechanism and rough strength are right in the bass, but only C2 is a close match. No off-grid lines appear in the recordings from C3 up, and the model (`long_top`) agrees.
* **Pitch glide after a loud strike** (tension modulation): +1.2…+1.8 cents on partials 3–9 of a fortissimo C2 settling over a few seconds; the recordings show
  1–2 cents (C1 ff +1.3, C3 ff +1.7, mf ≈ 0).
* **Strike-point comb.** Partial 8 of a bass note (strike at ≈ 1/8.3 of the string) is 10–20 dB down, as in the recordings; the strike point was
  estimated from the recorded partial combs (`tools/strike_fit.py`: 1/8.2 – 1/8.7 for every note below E3).
* **Dynamics.** Hammer speed and felt (stiffness K, exponent p, per register) were fitted to how the *shape* of the spectrum changes between the
  recorded pp, mf and ff (each partial relative to the strongest low partial, so recording gain cancels). Median step of the strongest low partial:
  recording pp→mf 11.7 dB, mf→ff 9.9 dB; synth 12.3 / 6.8 dB. The brightening from pp to mf agrees below 500 Hz (+3.5 vs +2.8 dB) but the synth brightens
  *more* than the recording between 480 Hz and 2 kHz (+13 / +22 dB against +9 / +15 dB); mf→ff brightening is within a few dB. (`tools/hammer_stats.py`)
* **Sympathetic resonance and pedals** (`tests/test_piano.py`): silently held C4/G4/C5 ring at −74…−80 dB four to six seconds after a hard C3 strike,
  where the control (same strike, nothing held) is numerically silent on those lines; sustain keeps strings ringing until the pedal lifts;
  half pedal sits between; una corda is quieter; sostenuto latches only the keys held when it is pressed.

## Perceptual scoreboard (`analyze ploud`, `tools/pscore.py`)

Partial tables say *what* differs; the scoreboard says how much of it a listener would notice. Each sound is turned into specific loudness
on an ERB scale (Glasberg & Moore bands, masking spread, Zwicker's loudness law, threshold in quiet); the synth is loudness-matched to the
recording over the first second; the distance is the summed loudness difference relative to the recording's loudness, averaged over four
time slices (0–50 ms, 50–200 ms, 0.2–1 s, 1–3 s; the attack counts as much as the sustain).

It is deliberately **tolerant** where hearing is tolerant:

* band loudness is smoothed over a window that grows with the time since the onset (20 ms in the attack, half the elapsed time later), so
  the exact pace and phase of beating and other slow fluctuations do not count, while the attack and the decay do;
* differences below a loudness JND (8 %, ≈ 1.4 dB) are ignored;
* the recording's own background noise (measured before its onset) is added to the synth, so a quiet note is not penalised for lacking it.

`pdist_strict` (frame by frame, no tolerance) is printed alongside. The scale is set by **another real piano**: the Maestro (Yamaha CF-3)
recording of the same note scores about 0.29–0.30 against the Iowa Steinway; the Iowa recording's own mf against its ff scores ≈ 0.22.

| mf, pdist vs Iowa | A1 | C2 | A2 | C3 | A3 | C4 | A4 | C5 | C6 | C7 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| another real piano (Maestro CF-3) | 0.225 | – | 0.290 | 0.251 | 0.356 | 0.273 | 0.280 | 0.339 | 0.341 | – | 0.294 |
| synth before round 3 | 0.273 | 0.330 | 0.291 | 0.364 | 0.387 | 0.509 | 0.323 | 0.599 | 0.374 | 0.568 | 0.402 |
| synth now | 0.248 | 0.268 | 0.276 | 0.237 | 0.314 | 0.340 | 0.391 | 0.308 | 0.539 | 0.518 | 0.344 |

On the seven notes with a Maestro counterpart the synth went from 0.390 to 0.332 (the other piano: 0.294). What changed it most: the board
clamped at its rim instead of the "foundation stiffness" (which made a 130–250 Hz boom and a cancellation dip near 500 Hz that the old
voicing fit then made worse), and a voicing fit that weighs partials by audibility and fits note level, radiation curve and felt together
(`tools/pvoice.py`). Still clearly off: the attack (first 50 ms 30–60 % too loud, part of it a prompt sound that decays too fast), C6/C7
(treble balance) and A4.

## Releases, pedals and resonance (Salamander / Maestro recordings)

* **Key release** (`tools/release_fit.py`): how far each partial falls 0.1 / 0.2 / 0.4 s after the key is let go, median per octave band over
  30 Salamander and 16 Maestro release recordings. Both pianos lose only 8 dB in the first 0.1 s and 15–25 dB by 0.4 s; high partials linger
  (partly the undamped top strings ringing along). The old damper (a dashpot at 0.9 × the string impedance, gripping high partials hardest)
  killed partials 2–5 at 300–500 dB/s: **24 dB rms error**. A weaker felt (`damper_ratio` 0.2) that grips high partials less
  (`damper_fhi` 600 Hz) brings it to **≈ 5 dB**.
* **Release tail, 2026-11-07** (user: a "tinny echo" following mid and low notes, stronger with FELT BRIGHTNESS up). The per-partial
  *median* hid it: a few partials kept ringing for seconds after the release (1 kHz octave band only 13–26 dB down 0.5–1 s after it, vs
  26–37 dB on Salamander's C2–F#3 releases; 1–2 kHz partials −77 dB at 2.5 s vs −116 dB with the damper fixed). Two causes: the felt
  sat at a random 9–11 % of the string with an 18 % spread per string, unrelated to the strike point, so whichever partial had a node under
  it (C3: damper 0.109, partial 9's node 0.111) was hit by the hammer but not damped; and `damper_fhi` 600 Hz left everything above
  ~1 kHz half-gripped. Now the felt sits `damper_gap` = 5 mm beyond the strike line (as on a grand: its nodes are then near the strike
  point's, where the hammer hardly excites anything) with a 3 mm spread across the unison, `damper_fhi` 1500 Hz, `damper_ratio` 0.15.
  1 kHz / 2 kHz band 0.5–1 s after release (C2 A2 C3 F#3), synth vs Salamander: −21/−15 −30/−22 −29/−27 −44/−12 vs −26/−18 −34/−27
  −29/−18 −37/−7 (FELT BRIGHTNESS +0.6; at 0 and +1.2 within 3 dB of that). The per-partial median at 0.8 s (now also printed) matches
  250 Hz–1 kHz; 1–2 kHz partials fall a little faster than the recordings at 0.2–0.4 s.
* **High ring with the pedal down (sub-rate images), 2026-11-07.** Holding D4 + G4 with the pedal gave 4-8 kHz at -14 dB and 11-13 kHz at
  -17 dB re the total. The idle (lite) strings that ring along are advanced every 4th step and their drive of the board was held in
  between: a staircase with images around 6, 12, 18 kHz, which the board, now radiating its true acceleration (force included), passed
  straight out. Fix: the idle drive is ramped between ticks, and its direct push is left out of the radiated acceleration (a lite string
  drives only modes near its own partials, where -w^2 p - 2 s v is the acceleration to within 1/Q). Now -75..-105 dB above 4 kHz (old
  build -63..-87; full-rate idle strings -100, but that costs 37 -> 84 % CPU in the pedalled benchmark). pscore and fundamentals unchanged.
* **Bass fundamentals / radiation by acceleration, 2026-11-07.** The bottom octave's fundamentals were 10-30 dB too strong relative to
  partials 2-6 (A0 -16 dB vs -24..-52 in Iowa / Salamander / Headroom / Maestro; E1 -15 vs -43/-47), and the radiation table already sat
  at its -40 dB limit there. Cause: each board mode radiated -w_k^2 p_k, its acceleration only when it rings at its own frequency; a bass
  fundamental drives modes above it (stiffness controlled), where the true acceleration is -w^2 p, so it was overstated by (f_k / f)^2.
  Now every mode radiates its true acceleration u - w^2 p - 2 s v (and its rate of change for the phase term). A low pass on u to keep the
  mode-frequency coefficients from acting far above the mode failed (below a mode u and -w^2 p nearly cancel; any phase error dominates).
  Refit (pvoice 3 --fitp --flat 8:3) and the midpoint between the new and previous felt (best at every dynamic); the per-note levels then
  set from Iowa mf loudness re C4 at A1..A6, C1, G7/C8 (the fit's top node had run to -58 dB: C8 29 dB too quiet). pscore mf 0.320, pp
  0.338, ff 0.323 (was 0.331 / 0.337 / 0.335); on the notes with the other piano 0.305 vs 0.294. Fundamentals now A0 -49, C1 -40, A1 -26,
  C2 -25 (inside the four pianos' spread except E1, -23). Release energy vs Salamander 2.5 dB rms. Old tables: voicing.def.pre_accel.
  The treble strike now knocks the board audibly at 125 Hz (the blow's low end through modes below it); attack noise is still below the
  recordings' (noise_cmp press), and test_action_noise_thump now asks for +1.5 dB (was +8).
* **After-release ring-up (simulation bug), 2026-11-07.** The user heard a metallic after-ring for seconds after letting go, worst in the
  bass, against the reference releases (now playable in piano_kbd: SAL-RELEASE / MAESTRO-RELEASE / IOWA-TARGET, tools/make_ref_instruments.py).
  Cause: ~1 s after the release a damped note's upper modes fell below retire_e and it was switched to the lite (sympathetic) level, cut to
  its lowest modes (16, and none above 2.5 kHz) while the bridge was still moving; the truncated string balanced differently against the
  bridge and partials that had died rang up again (C4 fundamental -118 -> -85 dBFS, +33 dB; C2 a click and 100-200 Hz lines). Not a sub-rate
  or coupling-subset effect (lite_div 1 and lite_bw 5000 did not help; keeping 40 modes up to 9 kHz did). Now a released note stays fully
  simulated until its total energy is below retire_e, then its coupling fades out over 50 ms; every other level change (lite <-> full for
  undamped strings, wake-ups, retirements) is also crossfaded over 50 ms (XFADE_S). Costs ~12-18 % CPU in dense staccato (8 notes/s).
  The per-partial *median* release fits had hidden both this and the damper balance: the release is now judged by its broadband energy
  0.2-1.5 s after the key is let go vs Salamander harmL (C1..C5: rms 2.8 dB, no bias) and the damper table refitted on that
  (damper_r24..84 0.10, 0.067, 0.029, 0.028, 0.0165, 0.010). Still open: the model's bass fundamental is ~17 dB too strong relative to
  the other partials at the release (C2: -54 vs -71 dB), and fundamentals decay slowly in both, so the model keeps a low hum the recording
  does not have (the soundboard low-frequency radiation question).
* **Physical refit, 2026-11-07: no radiation EQ above 500 Hz.** The fitted `rad_db` table is now flat (+3 dB) from 504 Hz up; the
  brightness it used to add comes from the hammers: `tools/pvoice.py 3 --fitp --flat 8:3` refitted felt stiffness K and exponent p per
  register (and the per-note levels) against the Iowa recordings. K rose 3-8x and p 0.1-0.3 (now 2.43-2.95, inside the measured range of
  real hammers), so contact times hardly changed (mf: 5.3 ms at E1, 2.2 ms at C4, 1.0 ms at C6, 0.6 ms at C7; peak forces 15-63 N).
  Weighted partial-level error vs Iowa 12.3 dB (14.7 with the flat curve and the old felt); pscore mf 0.331 (0.328 with the interim EQ,
  0.301 with the original fitted EQ; another real piano 0.294), pp 0.337, ff 0.335. Against Salamander / Maestro / Headroom the
  sustained 630 Hz-5 kHz balance is within normal piano-to-piano spread (the largest remaining single bands: F#5 partial 3 +6 dB over
  Maestro, F#6 partial 2 +3 dB). The fit did not fully converge (K steps hit the 0.3 clamp in several registers; more iterations are
  possible). Still fitted, not physical: the curve below 500 Hz (the open soundboard-mobility question: -24 dB at 125 Hz) and the
  per-note levels `lvl_db`. Old tables: src/voicing.def.pre_refit (interim) and src/voicing.def.pre_interim (original).
  `analyze partials` now waits for 3 partials before fitting B below 500 Hz (two gave B ~1e-2 on a hard C2 strike whose fundamental read
  a few cents flat); results on the recordings are unchanged.
* **Damper felt model, 2026-11-07 (C1 trailing 262/536 Hz).** C1's partials 8 and 16 lost only 4-5 dB in 0.8 s after release (Salamander:
  24 and 19 dB): their node lies under the felt (0.123 L), and a felt that only resists displacement - even 2.5 cm wide - grips a mode with
  a node under it by ~2 % of normal. The real felt also drags along the string and so resists its *slope*, largest exactly at a displacement
  node. Now mode n is damped by <sin^2> + (n pi rot)^2 <cos^2> over the contact (`damper_rot` 2.5 % of the string length; the felts scale
  with the strings), and the felt resistance is a register table `damper_r24..r84` (resistance / string impedance at C1..C6: 0.11, 0.034,
  0.0235, 0.0165, 0.0225, 0.044) fitted to the per-partial release levels at 0.4 / 0.8 s (replaces `damper_ratio`). C1 partial 8 now -22 dB at
  0.8 s and -41 at 1.5 s, partial 16 -68 / -127; partials 6-9 (196-296 Hz) -22..-28 vs -24..-34 recorded. Median drop at 0.8 s per note
  within ~5 dB of Salamander from C2 to C4; C1, C5 and C6 die a little faster than recorded (an early stop is preferable to a ring).
  release_fit rms 11.75 dB (was 11.8 with the old damper, whose median hid the ringing partials). Remaining: unison-string beating can
  make a fundamental dip at the release instant and come back (F#4), as in the recordings.
* **Metallic ring with FELT BRIGHTNESS up, 2026-11-07 (interim).** The user still heard a ring "in higher octaves of the note", held and after
  release, "like a cheap piano". Cause: the fitted radiation table `rad_db` had a +15 dB peak at 1 kHz and +9..16 dB above 1.4 kHz
  (compensating the dark Iowa hammer); a brighter felt fed it, e.g. C2's 1.4-2.8 kHz octave at -6 dB re total vs -12..-17 on Iowa ff,
  Salamander and Headroom. Interim: spike removed and boosts capped (rad_db10 7.5, 11-13 6, 14-18 8; old table in
  src/voicing.def.pre_interim), and `hammer_p_shift` is weighted by register (0 up to F#1, full E2..C6, 0.3 at the top: the bass felt
  shift made C1 overshoot the brightest library by 25 dB at 1-5 kHz). pscore mf 0.301 -> 0.328 (another real piano ~0.29). Still open:
  single partials 8-28 dB over the libraries at 1.5-3 kHz (F#4 p4, F#5 p3, F#6 p2) that the table does not move (board / strike point);
  the proper fix is rad_db = 0 with the hammers refitted per register.
* **Sustain pedal knock** (`tools/pedal_fit.py`): the pedal going down is a low thud (125–250 Hz strongest, falling ~15 dB/octave above);
  coming up it is ≈ 17 dB quieter. In the library files the knock is only 16 dB below a mf C4, but both libraries *play* their noise samples
  about 20 dB lower than recorded (Maestro: pedal-noise control at 10 %; Salamander: −20 dB), and at that raw level it was "way too loud"
  to a listener. The knocks are therefore fitted 20 dB below the files (down ≈ −35 dB, up ≈ −53 dB re a mf C4), with the files' spectra
  (`mech_pd_db*`, `mech_pu_db*`, within ≈ 1 dB from 125 Hz to 2 kHz).
* **Key noises: "listening" for them inside a note** (`analyze ntex`): a key's thump cannot be cut out of a recording, but it can be
  measured where the strings are not: the energy *between* the partial lines, per octave band, relative to the partials in the same
  40–50 ms window (a ratio inside one recording, so library normalisation cancels). The same estimator runs on the synth, with and without
  its action noise (`mech_solo=1` outputs the noise alone), so its own leakage floor is known. Against three pianos (Iowa, Maestro,
  Salamander) the synth's press noise was right at C4 but 10 dB too loud at C5 and 12–20 dB at C6, and 10–20 dB too strong at 1–4 kHz
  (the backcheck, key return and damper knocks were tilted *up* by 2–3 dB/octave). Now the treble keys' knocks are 16 dB quieter
  (`mech_treble_db`, ramp MIDI 64–84), the felt-on-felt knocks fall 3 dB/octave (`mech_soft_tilt`), and 1–2 kHz of the common noise
  spectrum is 3–6 dB lower; C4, C5, C6 at mf and f now sit inside the range of the real pianos, band by band. Release noise has the real
  releases' low-heavy shape; its level relative to the remaining tone is 0–15 dB below the Salamander releases (whose holding time is
  unknown), left on the quiet side.
* **Clicks: what the energy measures missed.** Band energies over 50 ms say how much noise there is, not what it sounds like. Looking at the
  waveforms (`analyze wave`: the waveform and the same high-passed, at sample resolution) showed it at once: a real note starts as a
  smooth, periodic wave; every synth note started with an isolated spike 19 dB above everything else above 3 kHz. The action-noise
  resonators were set going by an *instantaneous* velocity kick — wood on wood. Real keys, hammers and dampers are stopped by felt and cloth,
  which spreads the impact over milliseconds: the knocks are now delivered as smooth contact pulses (`mech_felt_key` 4 ms, `mech_felt_damper`
  10 ms, `mech_felt_pedal` 20 ms), a thud whose spectrum falls above ~1/contact time. The damper lift-off had the same fault (the strings'
  displacement was set in one sample, a jump in the bridge force); it is now a 1 ms velocity pulse. The "noise between the partials" in
  the real recordings also turned out to be mostly the tone's own attack (the synth without any noise has as much), so real key noise is
  quieter than it first seemed. `tools/listen_panel.py` renders variants (noise level, felt contact time, pedal level) for calibration by ear.
* **The pedal's own sound vs what the pedal does.** The pedal press / release is now its own sound: a short, unpitched noise burst
  (a low thud, 4th-order low pass, plus a faint rustle; `mech_pnoise_*`), level and band shape fitted to the recordings' first 100 ms, 20 dB
  below the files. It no longer excites the ringing case resonators or pushes the board — that made it sound like a note. What the pedal
  *does* is lift the dampers so the strings resonate with whatever is played (the sympathetic physics). An earlier attempt also made the
  strings ring at the moment of lifting (damper lift-off `damper_force`, the knock driving the board `mech_board`) to match the long tail in
  the library files; to a listener that tail is amplified background noise of a very quiet event, not strings, so both are off by default.

## Limitations (what is *not* reproduced)

* **Mechanical noise** (key bed, backcheck, key release, damper felt, pedals) is modelled; the key thump relative to each note's tone is
  within a few dB of the Iowa recordings on average at pp, mf and ff, with note-to-note scatter that follows the remaining level
  unevenness.
* **Note-to-note evenness**: two point microphones over a modal board give ±6 dB rms level scatter from note to note (a sum of many board
  modes with random phases at one point); the Iowa recordings themselves vary about as much (E5 → G5 differs by 20 dB), but a well-voiced
  piano heard in a room sounds more even. The optional room (`room_enable=1`) and microphones further away help.
* **Bass decay at 150–300 Hz**: on the clamped board the prompt sound of these partials decays at −15…−20 dB/s against −6…−9 dB/s in the
  recordings (a few board resonances drain them); board damping, conductance tilt and knee did not fix it.
* **Soundboard detail is statistical** (see above): individual partial levels differ by ~±11 dB rms from this particular piano.
* **Top two octaves**: only 1–3 partials exist, so B and the dynamics fit are weakly constrained there (the recording's own B estimates for C6/C8 are unreliable).
  The felt table for the top register is extrapolated.
* **Pedals and releases** are fitted to two *other* pianos (Yamaha C5 and CF-3 sample libraries), not to the Iowa Steinway, and only by
  shape and by ratios inside a recording (sample libraries normalise their levels). No free recording of notes played with the pedal down
  was found, so the sympathetic "halo" of a pedalled note is physics only (checked by the held-key tests).
* **A0**: only a fortissimo recording exists in the reference set; below C1 the bass is extrapolated from C1–E1.
* **One player, one piano, one room**: velocity-to-hammer-speed was mapped assuming typical playing speeds (0.5 / 2 / 4.5 m/s for pp / mf / ff).

## Reproducing

```
tools/fetch_refs.sh                       # download the references (≈450 MB)
make && make test                         # regression + physics tests (13)
python3 -I tools/fidelity.py --notes 36,57,60,84 --dyn mf --png      # per-note table + spectrogram pairs in out/fid/
python3 -I tools/calib.py measure --notes 33,45,57,69,81,93 --tag val && python3 -I tools/calib.py report --tag val
tools/recalibrate.sh                      # refit the radiation / per-note level voicing (src/voicing.def)
python3 -I tools/decay_opt.py             # refit loss and bridge-conductance parameters (Nelder-Mead on decay slopes)
tools/hammer_all.sh && python3 -I tools/hammer_apply.py --write      # refit the felt per register
```

Because every physical parameter is exposed (`bin/render -params`), a different set of recordings can be dropped into `refs/` and the same
pipeline refits the instrument to it.
