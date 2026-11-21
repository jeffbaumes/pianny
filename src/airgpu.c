/* airgpu.c - WebGPU backend of air.c (wgpu-native).  See airgpu.h and airgpu.wgsl. */
#include "airgpu.h"
#include "air_internal.h"
#include "pngw.h"
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "airgpu_wgsl.h"      /* generated: unsigned char airgpu_wgsl[]; unsigned int airgpu_wgsl_len; */

#define MAXSRC 8

typedef struct {
    uint32_t a[4], b[4], c[4], d[4], e[4], f[4], g[4], cx[4], cy[4], cz[4];
    float k[4];
} Params;

typedef struct {
    uint32_t a[4], b[4]; float c[4], m[4][4];
} ViewU;

struct AirGpu {
    Air *A;
    WGPUInstance inst; int own_inst;
    WGPUAdapter adapter; WGPUDevice dev; WGPUQueue q;
    char name[128];
    int maxb, nb, ncol, ninj, nprobe;
    WGPUBuffer ubo, bp, bvx, bvy, bvz, bpsi, bcoef, blists, bimpv, bvzin, binj, binjcell, bptab, bpout, bctr, bread, bmat;
    WGPUBindGroupLayout bgl; WGPUBindGroup bg; WGPUPipelineLayout pl;
    WGPUComputePipeline c_inject, c_vstep, c_walls, c_pstep, c_probe;
    WGPUShaderModule sm;
    float *vz_host, *inj_host;
    uint64_t pout_bytes;
    unsigned dx, dy, dz, nwall;
    /* viewer */
    WGPUBuffer bview; WGPUBindGroupLayout vbgl; WGPUBindGroup vbg; WGPUPipelineLayout vpl; WGPURenderPipeline vpipe; int vfmt;
};

static WGPUStringView sv(const char *s) { WGPUStringView v = {s, WGPU_STRLEN}; return v; }

static void on_adapter(WGPURequestAdapterStatus st, WGPUAdapter ad, WGPUStringView msg, void *u1, void *u2) {
    if (st != WGPURequestAdapterStatus_Success) fprintf(stderr, "adapter request failed: %.*s\n", (int)msg.length, msg.data ? msg.data : "");
    *(WGPUAdapter *)u1 = ad; *(int *)u2 = 1;
}
static void on_device(WGPURequestDeviceStatus st, WGPUDevice dev, WGPUStringView msg, void *u1, void *u2) {
    if (st != WGPURequestDeviceStatus_Success) fprintf(stderr, "device request failed: %.*s\n", (int)msg.length, msg.data ? msg.data : "");
    *(WGPUDevice *)u1 = dev; *(int *)u2 = 1;
}
static void on_error(WGPUDevice const *dev, WGPUErrorType type, WGPUStringView msg, void *u1, void *u2) {
    fprintf(stderr, "WebGPU error (%d): %.*s\n", (int)type, (int)msg.length, msg.data ? msg.data : "");
}
static void on_lost(WGPUDevice const *dev, WGPUDeviceLostReason reason, WGPUStringView msg, void *u1, void *u2) {
    if (reason != WGPUDeviceLostReason_Destroyed && reason != WGPUDeviceLostReason_CallbackCancelled)
        fprintf(stderr, "device lost (%d): %.*s\n", (int)reason, (int)msg.length, msg.data ? msg.data : "");
}
static void on_mapped(WGPUMapAsyncStatus st, WGPUStringView msg, void *u1, void *u2) { *(int *)u1 = st == WGPUMapAsyncStatus_Success ? 1 : -1; }

static WGPUBuffer mkbuf(AirGpu *g, const char *label, uint64_t size, WGPUBufferUsage usage) {
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.label = sv(label); bd.size = (size + 3) & ~3ull; if (bd.size < 16) bd.size = 16; bd.usage = usage;
    return wgpuDeviceCreateBuffer(g->dev, &bd);
}
static WGPUBuffer mkbuf_init(AirGpu *g, const char *label, const void *data, uint64_t size, WGPUBufferUsage usage) {
    WGPUBuffer b = mkbuf(g, label, size, usage | WGPUBufferUsage_CopyDst);
    if (data && size) wgpuQueueWriteBuffer(g->q, b, 0, data, size);
    return b;
}
static void bgl_buf(WGPUBindGroupLayoutEntry *e, uint32_t binding, WGPUShaderStage vis, WGPUBufferBindingType t) {
    *e = (WGPUBindGroupLayoutEntry)WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT; e->binding = binding; e->visibility = vis; e->buffer.type = t;
}
static WGPUBindGroupEntry bg_buf(uint32_t binding, WGPUBuffer b) {
    WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT; e.binding = binding; e.buffer = b; e.offset = 0; e.size = wgpuBufferGetSize(b); return e;
}

static void wait_map(AirGpu *g, WGPUBuffer b, uint64_t bytes) {
    int done = 0;
    WGPUBufferMapCallbackInfo mci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mci.mode = WGPUCallbackMode_AllowProcessEvents; mci.callback = on_mapped; mci.userdata1 = &done;
    wgpuBufferMapAsync(b, WGPUMapMode_Read, 0, bytes, mci);
    while (!done) { wgpuDevicePoll(g->dev, 1, NULL); wgpuInstanceProcessEvents(g->inst); }
}

static WGPUComputePipeline mkcp(AirGpu *g, const char *entry) {
    WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    cpd.layout = g->pl; cpd.compute.module = g->sm; cpd.compute.entryPoint = sv(entry);
    return wgpuDeviceCreateComputePipeline(g->dev, &cpd);
}

AirGpu *airgpu_create(Air *A, void *wgpu_instance, void *wgpu_surface, int max_batch) {
    AirGpu *g = calloc(1, sizeof *g); g->A = A; g->maxb = max_batch > 0 ? max_batch : 256;
    g->inst = wgpu_instance ? (WGPUInstance)wgpu_instance : wgpuCreateInstance(NULL); g->own_inst = wgpu_instance == NULL;
    if (!g->inst) { free(g); return NULL; }
    int done = 0;
    WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    ao.compatibleSurface = (WGPUSurface)wgpu_surface; ao.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo aci = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    aci.mode = WGPUCallbackMode_AllowProcessEvents; aci.callback = on_adapter; aci.userdata1 = &g->adapter; aci.userdata2 = &done;
    wgpuInstanceRequestAdapter(g->inst, &ao, aci);
    while (!done) wgpuInstanceProcessEvents(g->inst);
    if (!g->adapter) { free(g); return NULL; }
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(g->adapter, &info) == WGPUStatus_Success) {
        snprintf(g->name, sizeof g->name, "%.*s", (int)info.device.length, info.device.data ? info.device.data : "?");
        wgpuAdapterInfoFreeMembers(info);
    }
    WGPULimits lim = WGPU_LIMITS_INIT;
    wgpuAdapterGetLimits(g->adapter, &lim);
    done = 0;
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.label = sv("airgpu"); dd.requiredLimits = &lim;
    dd.uncapturedErrorCallbackInfo.callback = on_error;
    dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowProcessEvents; dd.deviceLostCallbackInfo.callback = on_lost;
    WGPURequestDeviceCallbackInfo dci = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dci.mode = WGPUCallbackMode_AllowProcessEvents; dci.callback = on_device; dci.userdata1 = &g->dev; dci.userdata2 = &done;
    wgpuAdapterRequestDevice(g->adapter, &dd, dci);
    while (!done) wgpuInstanceProcessEvents(g->inst);
    if (!g->dev) { free(g); return NULL; }
    g->q = wgpuDeviceGetQueue(g->dev);

    const uint64_t T = A->total, FS = WGPUBufferUsage_Storage;
    g->nprobe = A->nprobe; g->ncol = A->ncol;
    /* coefficients: per axis [bv | av | bp | ap], each n+2 long */
    size_t ncoef = 0; uint32_t off[3][4]; const int n[3] = {A->nx, A->ny, A->nz};
    const float *cf[3][4] = {{A->bvx, A->avx, A->bpx, A->apx}, {A->bvy, A->avy, A->bpy, A->apy}, {A->bvz, A->avz, A->bpz, A->apz}};
    for (int a = 0; a < 3; a++) for (int t = 0; t < 4; t++) { off[a][t] = (uint32_t)ncoef; ncoef += n[a] + 2; }
    float *coef = malloc(sizeof(float) * ncoef);
    for (int a = 0; a < 3; a++) for (int t = 0; t < 4; t++) memcpy(coef + off[a][t], cf[a][t], sizeof(float) * (n[a] + 2));
    /* lists: rigid faces (3), then impedance faces (4 words each), then board faces (2 words each) */
    size_t nl = (size_t)A->nzl[0] + A->nzl[1] + A->nzl[2] + 4 * ((size_t)A->nil[0] + A->nil[1] + A->nil[2]) + 2 * (size_t)A->ndl;
    uint32_t *lists = malloc(sizeof(uint32_t) * (nl + 4)), *w = lists; uint32_t o_zl[3], o_imp, o_drv;
    for (int c = 0; c < 3; c++) { o_zl[c] = (uint32_t)(w - lists); for (int e = 0; e < A->nzl[c]; e++) *w++ = (uint32_t)A->zl[c][e]; }
    o_imp = (uint32_t)(w - lists);
    for (int c = 0; c < 3; c++) for (int e = 0; e < A->nil[c]; e++) {
        const ImpFace *f = &A->il[c][e]; uint32_t kb, ab; memcpy(&kb, &f->k, 4); memcpy(&ab, &f->alpha, 4);
        *w++ = (uint32_t)f->idx; *w++ = (uint32_t)f->pc; *w++ = kb; *w++ = ab;
    }
    o_drv = (uint32_t)(w - lists);
    for (int e = 0; e < A->ndl; e++) { *w++ = (uint32_t)A->dl[e].idx; *w++ = (uint32_t)A->dl[e].col; }
    int nimp = A->nil[0] + A->nil[1] + A->nil[2];
    uint32_t *ptab = calloc((size_t)(A->nprobe + 1) * 16, 4);
    for (int q = 0; q < A->nprobe; q++) for (int k = 0; k < 8; k++) { ptab[q * 16 + k] = (uint32_t)A->pidx[q][k]; memcpy(&ptab[q * 16 + 8 + k], &A->pw[q][k], 4); }
    uint32_t *matu = malloc(sizeof(uint32_t) * T);
    for (uint64_t i = 0; i < T; i++) matu[i] = A->mat[i];

    g->ubo = mkbuf(g, "params", sizeof(Params), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    g->bp = mkbuf(g, "p", T * 4, FS | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    g->bvx = mkbuf(g, "vx", T * 4, FS); g->bvy = mkbuf(g, "vy", T * 4, FS); g->bvz = mkbuf(g, "vz", T * 4, FS);
    g->bpsi = mkbuf(g, "psi", 6 * T * 4, FS);
    g->bcoef = mkbuf_init(g, "coef", coef, ncoef * 4, FS);
    g->blists = mkbuf_init(g, "lists", lists, (nl + 4) * 4, FS);
    g->bimpv = mkbuf(g, "impv", (uint64_t)(nimp > 0 ? nimp : 1) * 4, FS);
    g->bvzin = mkbuf(g, "vz_in", (uint64_t)g->maxb * (g->ncol > 0 ? g->ncol : 1) * 4, FS | WGPUBufferUsage_CopyDst);
    g->binj = mkbuf(g, "inj_in", (uint64_t)g->maxb * MAXSRC * 4, FS | WGPUBufferUsage_CopyDst);
    g->binjcell = mkbuf(g, "inj_cell", MAXSRC * 4, FS | WGPUBufferUsage_CopyDst);
    g->bptab = mkbuf_init(g, "probe_tab", ptab, (uint64_t)(A->nprobe + 1) * 64, FS);
    g->pout_bytes = (uint64_t)g->maxb * (A->nprobe > 0 ? A->nprobe : 1) * 4;
    g->bpout = mkbuf(g, "probe_out", g->pout_bytes, FS | WGPUBufferUsage_CopySrc);
    g->bctr = mkbuf(g, "ctr", 16, FS | WGPUBufferUsage_CopyDst);
    g->bread = mkbuf(g, "readback", g->pout_bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    g->bmat = mkbuf_init(g, "mat", matu, T * 4, FS);
    g->vz_host = calloc((size_t)g->maxb * (g->ncol > 0 ? g->ncol : 1), sizeof(float));
    g->inj_host = calloc((size_t)g->maxb * MAXSRC, sizeof(float));
    free(coef); free(lists); free(ptab); free(matu);

    Params P; memset(&P, 0, sizeof P);
    P.a[0] = A->nx; P.a[1] = A->ny; P.a[2] = A->nz; P.a[3] = A->NY;
    P.b[0] = A->NZ; P.b[1] = (uint32_t)A->Sx; P.b[2] = (uint32_t)T; P.b[3] = A->ncol;
    P.c[0] = A->nzl[0]; P.c[1] = A->nzl[1]; P.c[2] = A->nzl[2]; P.c[3] = A->ndl;
    P.d[0] = A->nil[0]; P.d[1] = A->nil[1]; P.d[2] = A->nil[2]; P.d[3] = 0;
    P.e[0] = A->nprobe; P.e[1] = A->has[0]; P.e[2] = A->has[1]; P.e[3] = A->has[2];
    P.f[0] = o_zl[0]; P.f[1] = o_zl[1]; P.f[2] = o_zl[2]; P.f[3] = o_imp; P.g[0] = o_drv;
    for (int t = 0; t < 4; t++) { P.cx[t] = off[0][t]; P.cy[t] = off[1][t]; P.cz[t] = off[2][t]; }
    P.k[0] = A->c1; P.k[1] = A->c2; P.k[2] = A->srcg;
    g->nwall = (unsigned)(A->nzl[0] + A->nzl[1] + A->nzl[2] + nimp + A->ndl);
    g->dx = (A->nz + 15) / 16; g->dy = (A->ny + 3) / 4; g->dz = (A->nx + 3) / 4;
    wgpuQueueWriteBuffer(g->q, g->ubo, 0, &P, sizeof P);        /* ninj is set by airgpu_set_sources */

    WGPUBindGroupLayoutEntry le[15];
    bgl_buf(&le[0], 0, WGPUShaderStage_Compute, WGPUBufferBindingType_Uniform);
    static const int rw[15] = {0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1};
    for (int i = 1; i < 15; i++) bgl_buf(&le[i], (uint32_t)i, WGPUShaderStage_Compute, rw[i] ? WGPUBufferBindingType_Storage : WGPUBufferBindingType_ReadOnlyStorage);
    WGPUBindGroupLayoutDescriptor bld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT; bld.entryCount = 15; bld.entries = le;
    g->bgl = wgpuDeviceCreateBindGroupLayout(g->dev, &bld);
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &g->bgl;
    g->pl = wgpuDeviceCreatePipelineLayout(g->dev, &pld);
    WGPUBindGroupEntry be[15] = {bg_buf(0, g->ubo), bg_buf(1, g->bp), bg_buf(2, g->bvx), bg_buf(3, g->bvy), bg_buf(4, g->bvz), bg_buf(5, g->bpsi), bg_buf(6, g->bcoef),
                                 bg_buf(7, g->blists), bg_buf(8, g->bimpv), bg_buf(9, g->bvzin), bg_buf(10, g->binj), bg_buf(11, g->binjcell), bg_buf(12, g->bptab),
                                 bg_buf(13, g->bpout), bg_buf(14, g->bctr)};
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT; bgd.layout = g->bgl; bgd.entryCount = 15; bgd.entries = be;
    g->bg = wgpuDeviceCreateBindGroup(g->dev, &bgd);

    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT; wgsl.code = (WGPUStringView){(const char *)airgpu_wgsl, airgpu_wgsl_len};
    WGPUShaderModuleDescriptor shd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT; shd.nextInChain = &wgsl.chain;
    g->sm = wgpuDeviceCreateShaderModule(g->dev, &shd);
    g->c_inject = mkcp(g, "inject"); g->c_vstep = mkcp(g, "vstep"); g->c_walls = mkcp(g, "walls"); g->c_pstep = mkcp(g, "pstep"); g->c_probe = mkcp(g, "probe");
    if (!g->c_inject || !g->c_vstep || !g->c_walls || !g->c_pstep || !g->c_probe) { fprintf(stderr, "airgpu: pipeline creation failed\n"); return NULL; }
    return g;
}

const char *airgpu_name(const AirGpu *g) { return g->name; }
int airgpu_max_batch(const AirGpu *g) { return g->maxb; }
int airgpu_pending(const AirGpu *g) { return g->nb; }
void *airgpu_device(AirGpu *g) { return g->dev; }
void *airgpu_queue(AirGpu *g) { return g->q; }
void *airgpu_instance(AirGpu *g) { return g->inst; }
void *airgpu_adapter(AirGpu *g) { return g->adapter; }

void airgpu_set_sources(AirGpu *g, int n, const int *cells) {
    uint32_t c[MAXSRC] = {0}; if (n > MAXSRC) n = MAXSRC;
    for (int i = 0; i < n; i++) c[i] = (uint32_t)cells[i];
    g->ninj = n;
    wgpuQueueWriteBuffer(g->q, g->binjcell, 0, c, sizeof c);
    wgpuQueueWriteBuffer(g->q, g->ubo, offsetof(Params, d) + 12, &(uint32_t){(uint32_t)n}, 4);
}

void airgpu_push(AirGpu *g, const float *vz, const float *q) {
    if (g->nb >= g->maxb) airgpu_flush(g, NULL);
    if (g->ncol) { if (vz) memcpy(g->vz_host + (size_t)g->nb * g->ncol, vz, sizeof(float) * g->ncol); else memset(g->vz_host + (size_t)g->nb * g->ncol, 0, sizeof(float) * g->ncol); }
    for (int i = 0; i < MAXSRC; i++) g->inj_host[(size_t)g->nb * MAXSRC + i] = (q && i < g->ninj) ? q[i] : 0.f;
    g->nb++;
}

int airgpu_flush(AirGpu *g, float *probes) {
    const int n = g->nb; if (n == 0) return 0;
    uint32_t zero[4] = {0, 0, 0, 0};
    wgpuQueueWriteBuffer(g->q, g->bctr, 0, zero, 16);
    if (g->ncol) wgpuQueueWriteBuffer(g->q, g->bvzin, 0, g->vz_host, (uint64_t)n * g->ncol * 4);
    /* the injection strengths are packed with stride ninj in the shader */
    {
        float *pk = malloc(sizeof(float) * (size_t)n * (g->ninj > 0 ? g->ninj : 1));
        for (int s = 0; s < n; s++) for (int i = 0; i < g->ninj; i++) pk[(size_t)s * g->ninj + i] = g->inj_host[(size_t)s * MAXSRC + i];
        if (g->ninj) wgpuQueueWriteBuffer(g->q, g->binj, 0, pk, (uint64_t)n * g->ninj * 4);
        free(pk);
    }
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->dev, NULL);
    WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, NULL);
    wgpuComputePassEncoderSetBindGroup(cp, 0, g->bg, 0, NULL);
    const unsigned nw = (g->nwall + 63) / 64;
    for (int s = 0; s < n; s++) {
        if (g->ninj) { wgpuComputePassEncoderSetPipeline(cp, g->c_inject); wgpuComputePassEncoderDispatchWorkgroups(cp, 1, 1, 1); }
        wgpuComputePassEncoderSetPipeline(cp, g->c_vstep); wgpuComputePassEncoderDispatchWorkgroups(cp, g->dx, g->dy, g->dz);
        if (nw) { wgpuComputePassEncoderSetPipeline(cp, g->c_walls); wgpuComputePassEncoderDispatchWorkgroups(cp, nw, 1, 1); }
        wgpuComputePassEncoderSetPipeline(cp, g->c_pstep); wgpuComputePassEncoderDispatchWorkgroups(cp, g->dx, g->dy, g->dz);
        wgpuComputePassEncoderSetPipeline(cp, g->c_probe); wgpuComputePassEncoderDispatchWorkgroups(cp, 1, 1, 1);
    }
    wgpuComputePassEncoderEnd(cp); wgpuComputePassEncoderRelease(cp);
    const uint64_t bytes = (uint64_t)n * (g->nprobe > 0 ? g->nprobe : 1) * 4;
    wgpuCommandEncoderCopyBufferToBuffer(enc, g->bpout, 0, g->bread, 0, (bytes + 3) & ~3ull);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuQueueSubmit(g->q, 1, &cmd);
    wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(enc);
    wait_map(g, g->bread, (bytes + 3) & ~3ull);
    if (probes && g->nprobe) memcpy(probes, wgpuBufferGetConstMappedRange(g->bread, 0, bytes), bytes);
    wgpuBufferUnmap(g->bread);
    g->nb = 0;
    return n;
}

void airgpu_destroy(AirGpu *g) {
    if (!g) return;
    wgpuDeviceRelease(g->dev); wgpuAdapterRelease(g->adapter); if (g->own_inst) wgpuInstanceRelease(g->inst);
    free(g->vz_host); free(g->inj_host); free(g);
}

/* ------------------------------------------------------------------ viewer */
int airgpu_view_init(AirGpu *g, int format) {
    g->vfmt = format;
    g->bview = mkbuf(g, "view", sizeof(ViewU), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    WGPUBindGroupLayoutEntry le[3];
    bgl_buf(&le[0], 0, WGPUShaderStage_Fragment, WGPUBufferBindingType_Uniform);
    bgl_buf(&le[1], 1, WGPUShaderStage_Fragment, WGPUBufferBindingType_ReadOnlyStorage);
    bgl_buf(&le[2], 2, WGPUShaderStage_Fragment, WGPUBufferBindingType_ReadOnlyStorage);
    WGPUBindGroupLayoutDescriptor bld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT; bld.entryCount = 3; bld.entries = le;
    g->vbgl = wgpuDeviceCreateBindGroupLayout(g->dev, &bld);
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &g->vbgl;
    g->vpl = wgpuDeviceCreatePipelineLayout(g->dev, &pld);
    WGPUBindGroupEntry be[3] = {bg_buf(0, g->bview), bg_buf(1, g->bp), bg_buf(2, g->bmat)};
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT; bgd.layout = g->vbgl; bgd.entryCount = 3; bgd.entries = be;
    g->vbg = wgpuDeviceCreateBindGroup(g->dev, &bgd);
    WGPUColorTargetState ct = WGPU_COLOR_TARGET_STATE_INIT; ct.format = (WGPUTextureFormat)format; ct.writeMask = WGPUColorWriteMask_All;
    WGPUFragmentState fst = WGPU_FRAGMENT_STATE_INIT; fst.module = g->sm; fst.entryPoint = sv("fs_view"); fst.targetCount = 1; fst.targets = &ct;
    WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    pd.layout = g->vpl; pd.vertex.module = g->sm; pd.vertex.entryPoint = sv("vs_view");
    pd.primitive.topology = WGPUPrimitiveTopology_TriangleList; pd.primitive.cullMode = WGPUCullMode_None;
    pd.multisample.count = 1; pd.fragment = &fst;
    g->vpipe = wgpuDeviceCreateRenderPipeline(g->dev, &pd);
    return g->vpipe != NULL;
}

void airgpu_view_draw(AirGpu *g, void *target, int width, int height, const AirView *v) {
    ViewU u; memset(&u, 0, sizeof u);
    u.a[0] = g->A->nx; u.a[1] = g->A->ny; u.a[2] = g->A->nz; u.a[3] = g->A->NY;
    u.b[0] = g->A->NZ; u.b[1] = (uint32_t)v->axis; u.b[2] = (uint32_t)v->index; u.b[3] = (uint32_t)(v->nmark > 4 ? 4 : v->nmark);
    u.c[0] = 1.0f / (v->gain > 0 ? v->gain : 1.0f);
    for (int i = 0; i < 4 && i < v->nmark; i++) {
        const float *m = v->mark[i];                      /* x y z in cell coordinates */
        float h = v->axis == 0 ? m[1] : m[0], vv = v->axis == 2 ? m[1] : m[2], d = v->axis == 0 ? m[0] : (v->axis == 1 ? m[1] : m[2]);
        u.m[i][0] = h; u.m[i][1] = vv; u.m[i][2] = d;
    }
    wgpuQueueWriteBuffer(g->q, g->bview, 0, &u, sizeof u);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->dev, NULL);
    WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    ca.view = (WGPUTextureView)target; ca.loadOp = WGPULoadOp_Clear; ca.storeOp = WGPUStoreOp_Store; ca.clearValue = (WGPUColor){0, 0, 0, 1};
    WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;
    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(pass, g->vpipe);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, g->vbg, 0, NULL);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(pass); wgpuRenderPassEncoderRelease(pass);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuQueueSubmit(g->q, 1, &cmd);
    wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(enc);
}

int airgpu_view_png(AirGpu *g, const char *path, int w, int h, const AirView *v) {
    const WGPUTextureFormat fmt = WGPUTextureFormat_RGBA8Unorm;
    if (!g->vpipe || g->vfmt != (int)fmt) airgpu_view_init(g, (int)fmt);
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc; td.size = (WGPUExtent3D){(uint32_t)w, (uint32_t)h, 1}; td.format = fmt;
    WGPUTexture tex = wgpuDeviceCreateTexture(g->dev, &td); WGPUTextureView tv = wgpuTextureCreateView(tex, NULL);
    airgpu_view_draw(g, tv, w, h, v);
    uint32_t row = ((uint32_t)w * 4 + 255) & ~255u; uint64_t bytes = (uint64_t)row * h;
    WGPUBuffer buf = mkbuf(g, "shot", bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->dev, NULL);
    WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT; src.texture = tex;
    WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT; dst.buffer = buf; dst.layout.bytesPerRow = row; dst.layout.rowsPerImage = (uint32_t)h;
    WGPUExtent3D ext = {(uint32_t)w, (uint32_t)h, 1};
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL); wgpuQueueSubmit(g->q, 1, &cmd); wgpuCommandBufferRelease(cmd); wgpuCommandEncoderRelease(enc);
    wait_map(g, buf, bytes);
    const uint8_t *px = wgpuBufferGetConstMappedRange(buf, 0, bytes);
    Image im = img_new(w, h, 0, 0, 0);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { const uint8_t *s = px + (size_t)y * row + 4 * x; img_set(&im, x, y, s[0], s[1], s[2]); }
    int rc = img_write_png(&im, path);
    img_free(&im); wgpuBufferUnmap(buf); wgpuBufferRelease(buf); wgpuTextureViewRelease(tv); wgpuTextureRelease(tex);
    return rc;
}
