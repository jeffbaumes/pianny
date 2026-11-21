/* room.h - impulse responses of a rectangular room by the image-source method (early part) and a statistical diffuse tail.
 *
 * Every wall reflects with the pressure coefficient sqrt(1 - alpha(f)) of its octave band (125 Hz .. 8 kHz); air absorbs
 * exp(-m(f) r / 2) along each path.  Images are summed up to t_ism; after that the reflection density is high enough that the
 * field is diffuse, and the tail is Gaussian noise in each band decaying with the Eyring reverberation time
 *     T60 = 0.161 V / (-S ln(1 - mean alpha) + 4 m V),
 * its level matched to the image sum where the two overlap.  Amplitudes are relative to the direct sound at the microphone
 * (the direct path itself is left out: the instrument model already makes it).
 */
#ifndef ROOM_H
#define ROOM_H
#include <stdint.h>

#define ROOM_NB 7               /* octave bands centred 125 Hz * 2^k */

typedef struct {
    double L[3];                /* room size, m */
    double alpha[ROOM_NB];      /* absorption coefficient of the surfaces per band */
    double src[3];              /* source position, m */
    double mic[2][3];           /* microphone positions, m */
    double fs, tmax;            /* sample rate, length of the response, s */
    double t_ism;               /* images up to this delay, s */
    double floor_fmin;          /* the first-order floor image only above this frequency (0 = always; it may already be modelled) */
    uint64_t seed;
} RoomSpec;

/* returns 2 * len floats ([mic][sample]); *len = tmax * fs.  Prints the reverberation times when verbose. */
float *room_response(const RoomSpec *R, int *len, int verbose);
#endif
