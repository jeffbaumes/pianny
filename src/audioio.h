/* audioio.h - minimal WAV / AIFF reader and WAV writer (no dependencies). */
#ifndef AUDIOIO_H
#define AUDIOIO_H
#include <stddef.h>

typedef struct {
    float *data;      /* interleaved samples, nframes*nch, range about [-1,1] */
    size_t nframes;
    int nch;
    int sr;
} Audio;

/* Returns 0 on success. Reads PCM 8/16/24/32 and float32 WAV, PCM AIFF. */
int audio_read(const char *path, Audio *a);
void audio_free(Audio *a);
/* Mix down to mono (new buffer, caller frees). */
float *audio_mono(const Audio *a);
/* Write mono or interleaved WAV. bits = 16, 24 or 32 (32 = float). */
int audio_write_wav(const char *path, const float *data, size_t nframes, int nch, int sr, int bits);
#endif
