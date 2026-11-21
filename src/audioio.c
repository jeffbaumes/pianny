#include "audioio.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static uint32_t rd_le32(const unsigned char *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static uint16_t rd_le16(const unsigned char *p) { return p[0] | (p[1] << 8); }
static uint32_t rd_be32(const unsigned char *p) { return ((uint32_t)p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]; }
static uint16_t rd_be16(const unsigned char *p) { return (p[0] << 8) | p[1]; }

static double rd_ext80(const unsigned char *p) {
    int sign = p[0] >> 7;
    int exp = ((p[0] & 0x7f) << 8) | p[1];
    uint64_t mant = 0;
    for (int i = 0; i < 8; i++) mant = (mant << 8) | p[2 + i];
    if (exp == 0 && mant == 0) return 0.0;
    double v = ldexp((double)mant, exp - 16383 - 63);
    return sign ? -v : v;
}

static float decode_sample(const unsigned char *p, int bytes, int be, int isfloat) {
    if (isfloat && bytes == 4) {
        uint32_t u = be ? rd_be32(p) : rd_le32(p);
        float f; memcpy(&f, &u, 4); return f;
    }
    int32_t v = 0;
    switch (bytes) {
    case 1: return ((int)p[0] - 128) / 128.0f;
    case 2: v = (int16_t)(be ? rd_be16(p) : rd_le16(p)); return v / 32768.0f;
    case 3:
        if (be) v = (int32_t)(((uint32_t)p[0] << 24) | (p[1] << 16) | (p[2] << 8)) >> 8;
        else    v = (int32_t)(((uint32_t)p[2] << 24) | (p[1] << 16) | (p[0] << 8)) >> 8;
        return v / 8388608.0f;
    case 4: v = (int32_t)(be ? rd_be32(p) : rd_le32(p)); return (float)(v / 2147483648.0);
    }
    return 0.0f;
}

int audio_read(const char *path, Audio *a) {
    memset(a, 0, sizeof *a);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(sz);
    if (!buf || fread(buf, 1, sz, f) != (size_t)sz) { fclose(f); free(buf); return -2; }
    fclose(f);
    int rc = -3;
    if (sz > 12 && !memcmp(buf, "RIFF", 4) && !memcmp(buf + 8, "WAVE", 4)) {
        int fmt = 0, nch = 0, bits = 0, sr = 0;
        const unsigned char *data = NULL; size_t dlen = 0;
        long pos = 12;
        while (pos + 8 <= sz) {
            uint32_t len = rd_le32(buf + pos + 4);
            const unsigned char *c = buf + pos + 8;
            if (!memcmp(buf + pos, "fmt ", 4)) {
                fmt = rd_le16(c); nch = rd_le16(c + 2); sr = rd_le32(c + 4); bits = rd_le16(c + 14);
                if (fmt == 0xFFFE && len >= 26) fmt = rd_le16(c + 24);
            } else if (!memcmp(buf + pos, "data", 4)) {
                data = c; dlen = len; if (pos + 8 + dlen > (size_t)sz) dlen = sz - pos - 8;
                break;
            }
            pos += 8 + len + (len & 1);
        }
        if (data && nch > 0 && bits >= 8 && (fmt == 1 || fmt == 3)) {
            int bytes = bits / 8;
            a->nframes = dlen / (bytes * nch); a->nch = nch; a->sr = sr;
            a->data = malloc(sizeof(float) * a->nframes * nch);
            for (size_t i = 0; i < a->nframes * nch; i++) a->data[i] = decode_sample(data + i * bytes, bytes, 0, fmt == 3);
            rc = 0;
        }
    } else if (sz > 12 && !memcmp(buf, "FORM", 4) && (!memcmp(buf + 8, "AIFF", 4))) {
        int nch = 0, bits = 0; double sr = 0; (void)0;
        const unsigned char *data = NULL; size_t dlen = 0;
        long pos = 12;
        while (pos + 8 <= sz) {
            uint32_t len = rd_be32(buf + pos + 4);
            const unsigned char *c = buf + pos + 8;
            if (!memcmp(buf + pos, "COMM", 4)) {
                nch = rd_be16(c); bits = rd_be16(c + 6); sr = rd_ext80(c + 8);
            } else if (!memcmp(buf + pos, "SSND", 4)) {
                uint32_t off = rd_be32(c);
                data = c + 8 + off; dlen = len - 8 - off;
                if ((long)(data - buf) + (long)dlen > sz) dlen = sz - (data - buf);
                break;
            }
            pos += 8 + len + (len & 1);
        }
        if (data && nch > 0 && bits >= 8) {
            int bytes = (bits + 7) / 8;
            a->nframes = dlen / (bytes * nch); a->nch = nch; a->sr = (int)(sr + 0.5);
            a->data = malloc(sizeof(float) * a->nframes * nch);
            for (size_t i = 0; i < a->nframes * nch; i++) a->data[i] = decode_sample(data + i * bytes, bytes, 1, 0);
            rc = 0;
        }
    }
    free(buf);
    return rc;
}

void audio_free(Audio *a) { free(a->data); memset(a, 0, sizeof *a); }

float *audio_mono(const Audio *a) {
    float *m = malloc(sizeof(float) * a->nframes);
    for (size_t i = 0; i < a->nframes; i++) {
        float s = 0;
        for (int c = 0; c < a->nch; c++) s += a->data[i * a->nch + c];
        m[i] = s / a->nch;
    }
    return m;
}

static void wr_le32(FILE *f, uint32_t v) { fputc(v & 255, f); fputc((v >> 8) & 255, f); fputc((v >> 16) & 255, f); fputc(v >> 24, f); }
static void wr_le16(FILE *f, uint16_t v) { fputc(v & 255, f); fputc(v >> 8, f); }

int audio_write_wav(const char *path, const float *x, size_t nframes, int nch, int sr, int bits) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int bytes = bits / 8;
    uint32_t dlen = (uint32_t)(nframes * nch * bytes);
    fwrite("RIFF", 1, 4, f); wr_le32(f, 36 + dlen); fwrite("WAVEfmt ", 1, 8, f);
    wr_le32(f, 16); wr_le16(f, bits == 32 ? 3 : 1); wr_le16(f, nch); wr_le32(f, sr);
    wr_le32(f, sr * nch * bytes); wr_le16(f, nch * bytes); wr_le16(f, bits);
    fwrite("data", 1, 4, f); wr_le32(f, dlen);
    for (size_t i = 0; i < nframes * nch; i++) {
        float s = x[i];
        if (bits == 32) { uint32_t u; memcpy(&u, &s, 4); wr_le32(f, u); continue; }
        if (s > 1) s = 1; if (s < -1) s = -1;
        if (bits == 16) wr_le16(f, (uint16_t)(int16_t)lrintf(s * 32767.0f));
        else { int32_t v = lrintf(s * 8388607.0f); fputc(v & 255, f); fputc((v >> 8) & 255, f); fputc((v >> 16) & 255, f); }
    }
    fclose(f);
    return 0;
}
