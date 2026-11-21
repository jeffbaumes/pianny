/* pngw.h - tiny PNG writer (8-bit RGB, stored deflate) and 3x5 bitmap text. */
#ifndef PNGW_H
#define PNGW_H
#include <stdint.h>
typedef struct { int w, h; uint8_t *rgb; } Image;
Image img_new(int w, int h, uint8_t r, uint8_t g, uint8_t b);
void img_free(Image *im);
void img_set(Image *im, int x, int y, uint8_t r, uint8_t g, uint8_t b);
void img_text(Image *im, int x, int y, const char *s, uint8_t r, uint8_t g, uint8_t b); /* 3x5 glyphs, scale 2 */
void img_line(Image *im, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b);
int img_write_png(const Image *im, const char *path);
#endif
