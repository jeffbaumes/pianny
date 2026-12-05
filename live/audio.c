/* audio.c - see audio.h */
#include "audio.h"
#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <CoreMIDI/CoreMIDI.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int type, a; double b; } Event;
#define RING 4096
#define CHUNK 512

struct LiveAudio {
    Piano *piano;
    Piano *_Atomic next_piano, *_Atomic old_piano;   /* live_swap_piano: handed to the audio thread / handed back */
    Sampler *smp, *_Atomic next_smp, *_Atomic old_smp; atomic_int smp_req, smp_done;   /* live_set_sampler: smp is played instead of the piano */
    AudioUnit unit;
    double sr; float master;
    Event ring[RING];
    atomic_uint head, tail;
    atomic_flag send_lock;
    float bufL[CHUNK], bufR[CHUNK];
    atomic_long frames, cb_ns, cb_ns_max, cb_count; atomic_int peak_milli;   /* since the last live_stats() */
    _Atomic unsigned char keys[128];
    _Atomic int pedal_milli[3];
    atomic_uint version;
    float tap[16384]; atomic_ulong tap_w;             /* output ring for the UI's spectrum (written by the audio thread only) */
    MIDIClientRef midi; MIDIPortRef port;
};

void live_send(LiveAudio *a, int type, int x, double y) {
    if (type == LIVE_ON || type == LIVE_OFF) { if (x < 0 || x > 127) return; atomic_store(&a->keys[x], type == LIVE_ON); }
    else if (type == LIVE_PEDAL) { if (x < 0 || x > 2) return; atomic_store(&a->pedal_milli[x], (int)lrint(y * 1000)); }
    else for (int n = 0; n < 128; n++) atomic_store(&a->keys[n], 0);
    while (atomic_flag_test_and_set_explicit(&a->send_lock, memory_order_acquire)) {}     /* senders only (UI, MIDI): never the audio thread */
    unsigned h = atomic_load_explicit(&a->head, memory_order_relaxed), t = atomic_load_explicit(&a->tail, memory_order_acquire);
    if (h - t < RING) { a->ring[h % RING] = (Event){type, x, y}; atomic_store_explicit(&a->head, h + 1, memory_order_release); }
    atomic_flag_clear_explicit(&a->send_lock, memory_order_release);
    atomic_fetch_add(&a->version, 1);
}

int live_key_down(const LiveAudio *a, int note) { return note >= 0 && note < 128 && atomic_load(&a->keys[note]); }
double live_pedal_value(const LiveAudio *a, int pedal) { return pedal >= 0 && pedal < 3 ? atomic_load(&a->pedal_milli[pedal]) / 1000.0 : 0; }
unsigned live_version(const LiveAudio *a) { return atomic_load(&a->version); }
unsigned long live_tap(const LiveAudio *a, float *dst, int n) {
    const unsigned long w = atomic_load_explicit(&a->tap_w, memory_order_acquire);
    for (int i = 0; i < n; i++) dst[i] = w + i >= (unsigned long)n ? a->tap[(w - n + i) & 16383] : 0.0f;   /* (the oldest may be overwritten meanwhile: fine for a picture) */
    return w;
}

void live_stats(LiveAudio *a, LiveStats *s) {
    long fr = atomic_exchange(&a->frames, 0), ns = atomic_exchange(&a->cb_ns, 0), cnt = atomic_exchange(&a->cb_count, 0);
    s->worst_ms = atomic_exchange(&a->cb_ns_max, 0) * 1e-6;
    s->peak = atomic_exchange(&a->peak_milli, 0) / 1000.0;
    s->load = fr > 0 ? ns * 1e-9 / (fr / a->sr) : 0;
    s->budget_ms = cnt > 0 ? 1e3 * fr / cnt / a->sr : 0;
    s->callbacks = cnt;
}

static OSStatus render_cb(void *ref, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *ts, UInt32 bus, UInt32 nframes, AudioBufferList *io) {
    LiveAudio *a = ref;
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    unsigned t = atomic_load_explicit(&a->tail, memory_order_relaxed), h = atomic_load_explicit(&a->head, memory_order_acquire);
    for (; t != h; t++) {
        Event ev = a->ring[t % RING];
        if (ev.type == LIVE_VOICING) piano_set_voicing(a->piano, ev.a, ev.b);
        else if (a->smp) {
            if (ev.type == LIVE_ON) sampler_note_on(a->smp, ev.a, (int)ev.b);
            else if (ev.type == LIVE_OFF) sampler_note_off(a->smp, ev.a);
            else if (ev.type == LIVE_PEDAL) { if (ev.a == 0) sampler_pedal(a->smp, ev.b); }
            else sampler_all_off(a->smp);
        }
        else if (ev.type == LIVE_ON) piano_note_on(a->piano, ev.a, (int)ev.b);
        else if (ev.type == LIVE_OFF) piano_note_off(a->piano, ev.a);
        else if (ev.type == LIVE_PEDAL) piano_pedal(a->piano, ev.a, ev.b);
        else piano_all_notes_off(a->piano);
    }
    atomic_store_explicit(&a->tail, t, memory_order_release);
    float *L = io->mBuffers[0].mData, *R = io->mNumberBuffers > 1 ? io->mBuffers[1].mData : io->mBuffers[0].mData;
    float pk = 0; const unsigned long tw = atomic_load_explicit(&a->tap_w, memory_order_relaxed);
    for (UInt32 done = 0; done < nframes;) {
        UInt32 n = nframes - done; if (n > CHUNK) n = CHUNK;
        if (a->smp) { sampler_render(a->smp, a->bufL, a->bufR, (int)n); piano_view_idle(a->piano, (int)n); } else piano_render(a->piano, a->bufL, a->bufR, (int)n);
        for (UInt32 i = 0; i < n; i++) {
            float l = tanhf(a->bufL[i] * a->master), r = tanhf(a->bufR[i] * a->master);   /* gentle safety limiter */
            L[done + i] = l; if (R != L) R[done + i] = r;
            a->tap[(tw + done + i) & 16383] = 0.5f * (l + r);
            float m = fabsf(l) > fabsf(r) ? fabsf(l) : fabsf(r); if (m > pk) pk = m;
        }
        done += n;
    }
    atomic_store_explicit(&a->tap_w, tw + nframes, memory_order_release);
    Piano *np = atomic_load_explicit(&a->next_piano, memory_order_acquire);
    if (np) {                                    /* a rebuilt instrument: fade this buffer out, the new piano starts with the next one */
        for (UInt32 i = 0; i < nframes; i++) { float g = 1.0f - (float)(i + 1) / nframes; L[i] *= g; if (R != L) R[i] *= g; }
        for (int p = 0; p < 3; p++) piano_pedal(np, p, atomic_load(&a->pedal_milli[p]) / 1000.0);
        atomic_store(&a->old_piano, a->piano); a->piano = np;
        atomic_store_explicit(&a->next_piano, NULL, memory_order_release);
    }
    if (atomic_load_explicit(&a->smp_req, memory_order_acquire) != atomic_load(&a->smp_done)) {   /* switch instrument: fade this buffer out */
        if (!np) for (UInt32 i = 0; i < nframes; i++) { float g = 1.0f - (float)(i + 1) / nframes; L[i] *= g; if (R != L) R[i] *= g; }
        if (a->smp) sampler_all_off(a->smp); else { piano_all_notes_off(a->piano); piano_pedal(a->piano, 0, 0); }
        Sampler *ns_ = atomic_load(&a->next_smp);
        atomic_store(&a->old_smp, a->smp); a->smp = ns_;
        if (ns_) sampler_pedal(ns_, atomic_load(&a->pedal_milli[0]) / 1000.0); else piano_pedal(a->piano, 0, atomic_load(&a->pedal_milli[0]) / 1000.0);
        atomic_store_explicit(&a->smp_done, atomic_load(&a->smp_req), memory_order_release);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    long ns = (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec);
    atomic_fetch_add(&a->cb_ns, ns); atomic_fetch_add(&a->frames, nframes); atomic_fetch_add(&a->cb_count, 1);
    long mx = atomic_load(&a->cb_ns_max); while (ns > mx && !atomic_compare_exchange_weak(&a->cb_ns_max, &mx, ns)) {}
    int pm = (int)(pk * 1000), old = atomic_load(&a->peak_milli); while (pm > old && !atomic_compare_exchange_weak(&a->peak_milli, &old, pm)) {}
    return noErr;
}

LiveAudio *live_audio_start(Piano *piano, double sr, int buffer_frames, double master_db) {
    LiveAudio *a = calloc(1, sizeof *a);
    a->piano = piano; a->sr = sr; a->master = (float)pow(10.0, master_db / 20.0);
    atomic_flag_clear(&a->send_lock);
    AudioComponentDescription desc = {kAudioUnitType_Output, kAudioUnitSubType_DefaultOutput, kAudioUnitManufacturer_Apple, 0, 0};
    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (!comp || AudioComponentInstanceNew(comp, &a->unit)) { free(a); return NULL; }
    AudioStreamBasicDescription fmt = {0};
    fmt.mSampleRate = sr; fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagsNativeFloatPacked | kAudioFormatFlagIsNonInterleaved;
    fmt.mBytesPerPacket = fmt.mBytesPerFrame = 4; fmt.mFramesPerPacket = 1; fmt.mChannelsPerFrame = 2; fmt.mBitsPerChannel = 32;
    AudioUnitSetProperty(a->unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &fmt, sizeof fmt);
    AURenderCallbackStruct cb = {render_cb, a};
    AudioUnitSetProperty(a->unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof cb);
    if (buffer_frames > 0) {   /* room for the requested buffer in each render call */
        UInt32 mx = (UInt32)(buffer_frames > 4096 ? buffer_frames : 4096);
        AudioUnitSetProperty(a->unit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &mx, sizeof mx);
    }
    if (AudioUnitInitialize(a->unit)) { AudioComponentInstanceDispose(a->unit); free(a); return NULL; }
    if (buffer_frames > 0) {   /* the output unit sets the device's buffer size when it initialises: ask it (not the device) for ours, afterwards */
        UInt32 fr = (UInt32)buffer_frames;
        if (AudioUnitSetProperty(a->unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0, &fr, sizeof fr) != noErr)
            fprintf(stderr, "could not set the buffer size to %d frames\n", buffer_frames);
    }
    if (AudioOutputUnitStart(a->unit)) { AudioUnitUninitialize(a->unit); AudioComponentInstanceDispose(a->unit); free(a); return NULL; }
    return a;
}

Piano *live_swap_piano(LiveAudio *a, Piano *np) {
    atomic_store(&a->old_piano, NULL);
    atomic_store_explicit(&a->next_piano, np, memory_order_release);
    for (int i = 0; i < 400 && atomic_load(&a->next_piano); i++) { struct timespec ts = {0, 5000000}; nanosleep(&ts, NULL); }
    if (atomic_load(&a->next_piano)) {            /* the device stopped calling back: switch here */
        Piano *old = a->piano; a->piano = np; atomic_store(&a->next_piano, NULL); return old;
    }
    return atomic_exchange(&a->old_piano, NULL);
}
Sampler *live_set_sampler(LiveAudio *a, Sampler *smp) {
    atomic_store(&a->next_smp, smp);
    int req = atomic_fetch_add(&a->smp_req, 1) + 1;
    for (int i = 0; i < 400 && atomic_load_explicit(&a->smp_done, memory_order_acquire) != req; i++) { struct timespec ts = {0, 5000000}; nanosleep(&ts, NULL); }
    if (atomic_load(&a->smp_done) != req) { Sampler *old = a->smp; a->smp = smp; atomic_store(&a->smp_done, req); return old; }   /* no callbacks: switch here */
    return atomic_exchange(&a->old_smp, NULL);
}
Piano *live_piano(LiveAudio *a) { return atomic_load_explicit(&a->next_piano, memory_order_acquire) ? atomic_load(&a->next_piano) : a->piano; }

int live_buffer_frames(LiveAudio *a) {
    UInt32 fr = 0, sz = sizeof fr;
    return AudioUnitGetProperty(a->unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0, &fr, &sz) == noErr ? (int)fr : 0;
}

void live_audio_stop(LiveAudio *a) {
    if (!a) return;
    AudioOutputUnitStop(a->unit); AudioUnitUninitialize(a->unit); AudioComponentInstanceDispose(a->unit);
    if (a->midi) MIDIClientDispose(a->midi);
    free(a);
}

/* --------------------------------------------------------------- MIDI */
static void midi_read(const MIDIPacketList *pl, void *ref, void *src) {
    LiveAudio *a = ref;
    const MIDIPacket *p = &pl->packet[0];
    for (UInt32 i = 0; i < pl->numPackets; i++) {
        for (UInt16 j = 0; j < p->length;) {
            unsigned char st = p->data[j];
            if (st < 0x80) { j++; continue; }                       /* stray data byte (running status not used by CoreMIDI) */
            if (st >= 0xF8) { j++; continue; }                      /* real-time messages are single bytes */
            if (st >= 0xF0) break;                                  /* sysex / system common: skip the rest of the packet */
            int kind = st & 0xF0, need = (kind == 0xC0 || kind == 0xD0) ? 1 : 2;
            if (j + need >= p->length) break;                       /* truncated message */
            unsigned char d1 = p->data[j + 1], d2 = need > 1 ? p->data[j + 2] : 0;
            if (kind == 0x90 && d2 > 0) live_send(a, LIVE_ON, d1, d2);
            else if (kind == 0x80 || kind == 0x90) live_send(a, LIVE_OFF, d1, 0);
            else if (kind == 0xB0) {
                if (d1 == 64) live_send(a, LIVE_PEDAL, 0, d2 / 127.0);
                else if (d1 == 66) live_send(a, LIVE_PEDAL, 1, d2 / 127.0);
                else if (d1 == 67) live_send(a, LIVE_PEDAL, 2, d2 / 127.0);
                else if (d1 == 123 || d1 == 120) live_send(a, LIVE_ALL_OFF, 0, 0);
            }
            j += 1 + need;
        }
        p = MIDIPacketNext(p);
    }
}
static void connect_all(LiveAudio *a) {
    ItemCount n = MIDIGetNumberOfSources();
    for (ItemCount i = 0; i < n; i++) MIDIPortConnectSource(a->port, MIDIGetSource(i), NULL);
}
static void midi_notify(const MIDINotification *m, void *ref) {
    if (m->messageID == kMIDIMsgSetupChanged || m->messageID == kMIDIMsgObjectAdded) connect_all(ref);
}
int live_midi_start(LiveAudio *a) {
    if (MIDIClientCreate(CFSTR("pianny"), midi_notify, a, &a->midi) != noErr) return 0;
    MIDIInputPortCreate(a->midi, CFSTR("in"), midi_read, a, &a->port);
    connect_all(a);
    return (int)MIDIGetNumberOfSources();
}
void live_midi_list(void) {
    ItemCount n = MIDIGetNumberOfSources();
    printf("%lu MIDI source(s)\n", (unsigned long)n);
    for (ItemCount i = 0; i < n; i++) {
        CFStringRef name = NULL; char buf[256] = "?";
        MIDIObjectGetStringProperty(MIDIGetSource(i), kMIDIPropertyDisplayName, &name);
        if (name) { CFStringGetCString(name, buf, sizeof buf, kCFStringEncodingUTF8); CFRelease(name); }
        printf("  %lu: %s\n", (unsigned long)i, buf);
    }
}
