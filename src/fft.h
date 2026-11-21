/* fft.h - in-place radix-2 complex FFT with cached twiddles. */
#ifndef FFT_H
#define FFT_H
/* n must be a power of two. inverse != 0 gives the unnormalised inverse. */
void fft(double *re, double *im, int n, int inverse);
void window_hann(double *w, int n);
void window_blackman_harris(double *w, int n);
#endif
