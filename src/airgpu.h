/* airgpu.h - GPU (WebGPU / wgpu-native) backend of the 3D acoustic solver, and a slice viewer.
 *
 * The geometry is built and finalised with the CPU API of air.h; airgpu_create() then mirrors the grid, boundary lists and
 * absorbing layers on the GPU.  Time stepping is batched: push the board velocities / source strengths of many steps, then
 * flush once to run them all in one compute pass and read the microphone pressures back.  (The fields on the GPU are
 * independent of the CPU copy from then on.) */
#ifndef AIRGPU_H
#define AIRGPU_H
#include "air.h"

typedef struct AirGpu AirGpu;

/* instance/surface: pass NULL for a headless compute device, or an existing WGPUInstance + the WGPUSurface to present to (as void *) */
AirGpu *airgpu_create(Air *A, void *wgpu_instance, void *wgpu_surface, int max_batch);
void airgpu_destroy(AirGpu *g);
const char *airgpu_name(const AirGpu *g);

/* source cells (air_index values of the cells that receive injected volume velocity, up to 8) */
void airgpu_set_sources(AirGpu *g, int n, const int *cells);
/* queue one time step: vz[ncol] board velocities (m/s) or NULL, q[nsources] volume velocities (m^3/s) or NULL */
void airgpu_push(AirGpu *g, const float *vz, const float *q);
int airgpu_pending(const AirGpu *g);
int airgpu_max_batch(const AirGpu *g);
/* run the queued steps; probes[step * nprobe + probe] receives the pressures (may be NULL).  Returns the number of steps run. */
int airgpu_flush(AirGpu *g, float *probes);

/* ---- viewer ---- */
typedef struct {
    int axis;            /* 0: plane of constant x (y right, z up), 1: constant y (x right, z up), 2: constant z (x right, y up) */
    int index;           /* cell index of the plane along that axis */
    float gain;          /* pressure (Pa) that maps to full colour */
    int nmark; float mark[4][3];   /* markers: cell coordinates (x, y, z), drawn when they lie near the plane */
} AirView;
/* format = a WGPUTextureFormat value */
int airgpu_view_init(AirGpu *g, int format);
void airgpu_view_draw(AirGpu *g, void *wgpu_texture_view, int width, int height, const AirView *v);
/* access for the window code */
void *airgpu_device(AirGpu *g);
void *airgpu_queue(AirGpu *g);
void *airgpu_instance(AirGpu *g);
void *airgpu_adapter(AirGpu *g);
/* render one view offscreen and write a PNG */
int airgpu_view_png(AirGpu *g, const char *path, int width, int height, const AirView *v);
#endif
