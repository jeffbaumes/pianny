/* sampler.h - a plain sample-playback piano, to compare the physical model with recorded ones (refs/sf/<name>/, tools/fetch_soundfonts.py).
 *
 * Reads manifest.txt (file lokey hikey pitch_keycenter lovel hivel gain_db tune_cents) and keeps every sample in memory as 16-bit.
 * A note plays the region covering its key and velocity, resampled (cubic) to its pitch; key up with the pedal up releases it (damper
 * fade), the sustain pedal holds released notes, a restruck key fades its previous voice.  Levels are matched to a reference RMS at
 * load (C4 at velocity 80), so switching instruments does not jump in loudness.
 * A manifest with a line "#!exact" is a set of reference recordings: each file sounds only on its own key (lokey = hikey = pitch), from
 * where it starts sounding to its end, with no pitch shift, velocity scaling, key-up fade or pedal; "#!norm_db g" gives the whole set one
 * gain, so the recordings keep their levels relative to each other.  Not thread-safe: call everything from the audio thread
 * except load / destroy. */
#ifndef SAMPLER_H
#define SAMPLER_H
#include <stddef.h>

typedef struct Sampler Sampler;

/* NULL if the manifest is missing; title gets the manifest's first comment line.  target_rms_db: level of C4 at velocity 80 over its
 * first second (dBFS); 0 = leave the recorded level */
Sampler *sampler_load(const char *dir, double out_sr, double target_rms_db, char *title, size_t title_n);
void sampler_destroy(Sampler *s);
size_t sampler_bytes(const Sampler *s);

void sampler_note_on(Sampler *s, int note, int vel);
void sampler_note_off(Sampler *s, int note);
void sampler_pedal(Sampler *s, double sustain);      /* 0..1 */
void sampler_all_off(Sampler *s);
void sampler_render(Sampler *s, float *left, float *right, int n);   /* writes n frames */
#endif
