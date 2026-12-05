/* audio.h - real-time output, event queue and MIDI input shared by the live front ends (macOS: CoreAudio, CoreMIDI).
 *
 * The piano is rendered inside the CoreAudio callback.  Events (from the UI thread, the MIDI thread, ...) go through a lock-free ring
 * that the callback drains at the start of each buffer; senders serialise among themselves with a spin lock, the audio thread never waits.
 * The queue also keeps the state the UI shows (keys down, pedals) so a front end can draw MIDI input as well as its own. */
#ifndef LIVE_AUDIO_H
#define LIVE_AUDIO_H
#include "../src/piano.h"
#include "sampler.h"

enum { LIVE_ON, LIVE_OFF, LIVE_PEDAL, LIVE_ALL_OFF, LIVE_VOICING };   /* LIVE_VOICING: a = PIANO_FELT_STIFFNESS / _CURVE / PIANO_KNOCK, b = value */

typedef struct LiveAudio LiveAudio;

typedef struct {
    double load;          /* mean callback time / buffer time since the last call, 0..1 */
    double worst_ms;      /* longest callback since the last call */
    double budget_ms;     /* buffer duration */
    double peak;          /* output peak since the last call (after the limiter), linear */
    long callbacks;       /* since the last call */
} LiveStats;

/* starts the default output device at sample_rate; buffer_frames > 0 asks the device for that buffer size.  NULL if no device. */
LiveAudio *live_audio_start(Piano *piano, double sample_rate, int buffer_frames, double master_db);
void live_audio_stop(LiveAudio *a);
int live_buffer_frames(LiveAudio *a);                 /* the device buffer in use (frames) */
/* replace the instrument (a rebuilt piano): the current one fades out over one buffer, the new one takes over with the pedals as they are.
 * Blocks until the audio thread has switched (a buffer or two) and returns the old piano for the caller to destroy. */
Piano *live_swap_piano(LiveAudio *a, Piano *np);
Piano *live_piano(LiveAudio *a);
/* play a sampled piano instead of the physical model (NULL: back to the model); the current one fades out over one buffer.  Blocks until
 * the audio thread has switched and returns the sampler it was playing (NULL if it was the model) for the caller to destroy. */
Sampler *live_set_sampler(LiveAudio *a, Sampler *s);

/* thread-safe; note events need note 0..127, pedal events: a = 0 sustain / 1 sostenuto / 2 una corda, b = 0..1 */
void live_send(LiveAudio *a, int type, int note_or_pedal, double vel_or_value);
void live_stats(LiveAudio *a, LiveStats *s);
int live_key_down(const LiveAudio *a, int note);     /* as last sent (by any source) */
double live_pedal_value(const LiveAudio *a, int pedal);
unsigned live_version(const LiveAudio *a);           /* changes whenever an event is sent: redraw when it does */
/* the last n output samples (mono, after the limiter; n <= 16384) for a visualisation; returns the count of samples ever written */
unsigned long live_tap(const LiveAudio *a, float *dst, int n);

/* connects every CoreMIDI source (and any that appear later) to the queue; returns the number of sources */
int live_midi_start(LiveAudio *a);
void live_midi_list(void);
#endif
