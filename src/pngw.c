#include "pngw.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

Image img_new(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    Image im = { w, h, malloc((size_t)w * h * 3) };
    for (int i = 0; i < w * h; i++) { im.rgb[3 * i] = r; im.rgb[3 * i + 1] = g; im.rgb[3 * i + 2] = b; }
    return im;
}
void img_free(Image *im) { free(im->rgb); im->rgb = NULL; }
void img_set(Image *im, int x, int y, uint8_t r, uint8_t g, uint8_t b) {
    if (x < 0 || y < 0 || x >= im->w || y >= im->h) return;
    uint8_t *p = im->rgb + 3 * ((size_t)y * im->w + x); p[0] = r; p[1] = g; p[2] = b;
}
void img_line(Image *im, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b) {
    int dx = abs(x1 - x0), dy = -abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1, err = dx + dy;
    for (;;) {
        img_set(im, x0, y0, r, g, b);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

/* 3x5 glyphs, rows top to bottom, 3 bits each (MSB = left). */
static const struct { char c; uint8_t r[5]; } font[] = {
 {'0',{7,5,5,5,7}},{'1',{2,6,2,2,7}},{'2',{7,1,7,4,7}},{'3',{7,1,7,1,7}},{'4',{5,5,7,1,1}},
 {'5',{7,4,7,1,7}},{'6',{7,4,7,5,7}},{'7',{7,1,1,1,1}},{'8',{7,5,7,5,7}},{'9',{7,5,7,1,7}},
 {'.',{0,0,0,0,2}},{'-',{0,0,7,0,0}},{'k',{5,5,6,5,5}},{'H',{5,5,7,5,5}},{'z',{7,1,2,4,7}},
 {'s',{3,4,2,1,6}},{'d',{1,1,7,5,7}},{'B',{6,5,6,5,6}},{'m',{0,0,7,7,5}},{'+',{0,2,7,2,0}},
 {'A',{2,5,7,5,5}},{'C',{3,4,4,4,3}},{'D',{6,5,5,5,6}},{'E',{7,4,6,4,7}},{'F',{7,4,6,4,4}},
 {'G',{3,4,5,5,3}},{'I',{7,2,2,2,7}},{'L',{4,4,4,4,7}},{'M',{5,7,7,5,5}},{'N',{6,5,5,5,5}},
 {'O',{2,5,5,5,2}},{'P',{6,5,6,4,4}},{'R',{6,5,6,5,5}},{'S',{3,4,2,1,6}},{'T',{7,2,2,2,2}},
 {'U',{5,5,5,5,7}},{'V',{5,5,5,5,2}},{'W',{5,5,7,7,5}},{'X',{5,5,2,5,5}},{'Y',{5,5,2,2,2}},
 {'/',{1,1,2,4,4}},{':',{0,2,0,2,0}},{'=',{0,7,0,7,0}},{'(',{1,2,2,2,1}},{')',{4,2,2,2,4}},
 {'a',{0,3,5,5,3}},{'b',{4,6,5,5,6}},{'c',{0,3,4,4,3}},{'e',{0,3,7,4,3}},{'f',{1,2,7,2,2}},
 {'g',{3,5,3,1,6}},{'h',{4,6,5,5,5}},{'i',{2,0,2,2,2}},{'l',{6,2,2,2,7}},{'n',{0,6,5,5,5}},
 {'o',{0,2,5,5,2}},{'p',{6,5,6,4,4}},{'r',{0,3,4,4,4}},{'t',{2,7,2,2,1}},{'u',{0,5,5,5,3}},
 {'v',{0,5,5,5,2}},{'w',{0,5,7,7,5}},{'x',{0,5,2,5,5}},{'y',{5,5,3,1,6}},{' ',{0,0,0,0,0}},
};

void img_text(Image *im, int x, int y, const char *s, uint8_t r, uint8_t g, uint8_t b) {
    const int sc = 2;
    for (; *s; s++, x += 4 * sc) {
        for (size_t i = 0; i < sizeof font / sizeof *font; i++) if (font[i].c == *s) {
            for (int row = 0; row < 5; row++) for (int col = 0; col < 3; col++)
                if (font[i].r[row] & (4 >> col))
                    for (int dy = 0; dy < sc; dy++) for (int dx = 0; dx < sc; dx++)
                        img_set(im, x + col * sc + dx, y + row * sc + dy, r, g, b);
            break;
        }
    }
}

static uint32_t crc_table[256]; static int crc_init;
static uint32_t crc32_upd(uint32_t crc, const uint8_t *p, size_t n) {
    if (!crc_init) { for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; crc_table[i] = c; } crc_init = 1; }
    crc = ~crc; while (n--) crc = crc_table[(crc ^ *p++) & 255] ^ (crc >> 8); return ~crc;
}
static void put32(FILE *f, uint32_t v) { fputc(v >> 24, f); fputc((v >> 16) & 255, f); fputc((v >> 8) & 255, f); fputc(v & 255, f); }
static void chunk(FILE *f, const char *type, const uint8_t *d, uint32_t n) {
    put32(f, n); fwrite(type, 1, 4, f); if (n) fwrite(d, 1, n, f);
    uint32_t c = crc32_upd(0, (const uint8_t *)type, 4); if (n) c = crc32_upd(c, d, n); put32(f, c);
}

int img_write_png(const Image *im, const char *path) {
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, f);
    uint8_t hdr[13] = { im->w >> 24, im->w >> 16, im->w >> 8, im->w, im->h >> 24, im->h >> 16, im->h >> 8, im->h, 8, 2, 0, 0, 0 };
    chunk(f, "IHDR", hdr, 13);
    size_t rowlen = 1 + (size_t)im->w * 3, raw = rowlen * im->h;
    uint8_t *rawb = malloc(raw);
    for (int y = 0; y < im->h; y++) { rawb[y * rowlen] = 0; memcpy(rawb + y * rowlen + 1, im->rgb + (size_t)y * im->w * 3, (size_t)im->w * 3); }
    size_t nblk = (raw + 65534) / 65535;
    uint8_t *z = malloc(raw + nblk * 5 + 6); size_t zp = 0;
    z[zp++] = 0x78; z[zp++] = 0x01;
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < raw; i++) { a = (a + rawb[i]) % 65521; b = (b + a) % 65521; }
    for (size_t off = 0; off < raw; off += 65535) {
        size_t n = raw - off < 65535 ? raw - off : 65535;
        z[zp++] = off + n >= raw; z[zp++] = n & 255; z[zp++] = n >> 8; z[zp++] = ~n & 255; z[zp++] = (~n >> 8) & 255;
        memcpy(z + zp, rawb + off, n); zp += n;
    }
    uint32_t ad = (b << 16) | a;
    z[zp++] = ad >> 24; z[zp++] = ad >> 16; z[zp++] = ad >> 8; z[zp++] = ad;
    chunk(f, "IDAT", z, (uint32_t)zp);
    chunk(f, "IEND", NULL, 0);
    fclose(f); free(rawb); free(z);
    return 0;
}
