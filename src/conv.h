/* conv.h - many-input, few-output FIR convolution by uniformly partitioned overlap-save FFT.
 *
 *   y_c[n] = sum_k sum_m h[k][c][m] x_k[n - m]
 *
 * Used for the precomputed 3D radiation: every soundboard mode (and every noise source) has its own impulse response to each
 * microphone, computed once by the wave-equation solver.  Input frames are pushed one sample at a time; the output of a frame
 * comes back `block` samples later (the whole block is transformed when it is complete).
 */
#ifndef CONV_H
#define CONV_H

typedef struct Conv Conv;

/* h: nin * nout * len floats, index (k * nout + c) * len + m.  block: partition length (power of two).
 * nbins: number of frequency bins (from DC) kept, 0 = all (block + 1); the responses must be negligible above them. */
Conv *conv_create(int nin, int nout, int len, int block, int nbins, const float *h);
void conv_destroy(Conv *C);
/* push one input frame x[0..nin-1]; returns the nout outputs of the frame pushed `block` frames ago */
const float *conv_step(Conv *C, const float *x);
int conv_latency(const Conv *C);
#endif
