// airgpu.wgsl - the 3D acoustic FDTD of air.c on the GPU (same scheme, same indexing, same CPML), plus a slice viewer.
//
// Per time step the host records:  inject -> vstep -> walls -> pstep -> probe   (a batch of steps in one compute pass).
// A step counter lives on the GPU (ctr[0]) so that no per-step data has to be uploaded: the board velocities and the source
// strengths of a whole batch are written once and indexed by that counter.

struct Params {
    a: vec4<u32>,    // nx, ny, nz, NY
    b: vec4<u32>,    // NZ, Sx, total, ncol
    c: vec4<u32>,    // nzl0, nzl1, nzl2, ndl
    d: vec4<u32>,    // nil0, nil1, nil2, ninj
    e: vec4<u32>,    // nprobe, hasx, hasy, hasz
    f: vec4<u32>,    // off_zl0, off_zl1, off_zl2, off_imp
    g: vec4<u32>,    // off_drv, 0, 0, 0
    cx: vec4<u32>,   // coefficient offsets, axis x: velocity b, velocity a, pressure b, pressure a
    cy: vec4<u32>,
    cz: vec4<u32>,
    k: vec4<f32>,    // c1, c2, srcg, 0
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> p: array<f32>;
@group(0) @binding(2) var<storage, read_write> vx: array<f32>;
@group(0) @binding(3) var<storage, read_write> vy: array<f32>;
@group(0) @binding(4) var<storage, read_write> vz: array<f32>;
@group(0) @binding(5) var<storage, read_write> psi: array<f32>;
@group(0) @binding(6) var<storage, read> coef: array<f32>;
@group(0) @binding(7) var<storage, read> lists: array<u32>;
@group(0) @binding(8) var<storage, read_write> impv: array<f32>;
@group(0) @binding(9) var<storage, read> vz_in: array<f32>;
@group(0) @binding(10) var<storage, read> inj_in: array<f32>;
@group(0) @binding(11) var<storage, read> inj_cell: array<u32>;
@group(0) @binding(12) var<storage, read> probe_tab: array<u32>;
@group(0) @binding(13) var<storage, read_write> probe_out: array<f32>;
@group(0) @binding(14) var<storage, read_write> ctr: array<u32>;

@compute @workgroup_size(8)
fn inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.d.w) { return; }
    let step = ctr[0];
    let cell = inj_cell[gid.x];
    p[cell] = p[cell] + P.k.z * inj_in[step * P.d.w + gid.x];
}

@compute @workgroup_size(16, 4, 4)
fn vstep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = P.a.x; let ny = P.a.y; let nz = P.a.z; let NY = P.a.w; let NZ = P.b.x; let Sx = P.b.y; let total = P.b.z;
    let k = gid.x + 1u; let j = gid.y + 1u; let i = gid.z + 1u;
    if (k > nz || j > ny || i > nx) { return; }
    let id = (i * NY + j) * NZ + k;
    let p0 = p[id];
    let c1 = P.k.x;
    if (i < nx) {
        var g = p[id + Sx] - p0;
        if (P.e.y != 0u) {
            let b = coef[P.cx.x + i]; let a = coef[P.cx.y + i];
            if (b != 0.0 || a != 0.0) { let q = b * psi[id] + a * g; psi[id] = q; g = g + q; }
        }
        vx[id] = vx[id] - c1 * g;
    }
    if (j < ny) {
        var g = p[id + NZ] - p0;
        if (P.e.z != 0u) {
            let b = coef[P.cy.x + j]; let a = coef[P.cy.y + j];
            if (b != 0.0 || a != 0.0) { let q = b * psi[total + id] + a * g; psi[total + id] = q; g = g + q; }
        }
        vy[id] = vy[id] - c1 * g;
    }
    if (k < nz) {
        var g = p[id + 1u] - p0;
        if (P.e.w != 0u) {
            let b = coef[P.cz.x + k]; let a = coef[P.cz.y + k];
            if (b != 0.0 || a != 0.0) { let q = b * psi[2u * total + id] + a * g; psi[2u * total + id] = q; g = g + q; }
        }
        vz[id] = vz[id] - c1 * g;
    }
}

// rigid faces (v = 0), locally reacting faces (half-cell impedance update) and the faces of the driven board
@compute @workgroup_size(64)
fn walls(@builtin(global_invocation_id) gid: vec3<u32>) {
    var t = gid.x;
    let step = ctr[0];
    let n0 = P.c.x; let n1 = P.c.y; let n2 = P.c.z;
    if (t < n0) { vx[lists[P.f.x + t]] = 0.0; return; }
    t = t - n0;
    if (t < n1) { vy[lists[P.f.y + t]] = 0.0; return; }
    t = t - n1;
    if (t < n2) { vz[lists[P.f.z + t]] = 0.0; return; }
    t = t - n2;
    let m0 = P.d.x; let m1 = P.d.y; let m2 = P.d.z;
    if (t < m0 + m1 + m2) {
        let o = P.f.w + 4u * t;
        let idx = lists[o]; let pc = lists[o + 1u];
        let kk = bitcast<f32>(lists[o + 2u]); let al = bitcast<f32>(lists[o + 3u]);
        let vn = ((1.0 - al) * impv[t] + kk * p[pc]) / (1.0 + al);
        impv[t] = vn;
        if (t < m0) { vx[idx] = vn; } else if (t < m0 + m1) { vy[idx] = vn; } else { vz[idx] = vn; }
        return;
    }
    t = t - (m0 + m1 + m2);
    if (t < P.c.w) {
        let o = P.g.x + 2u * t;
        vz[lists[o]] = vz_in[step * P.b.w + lists[o + 1u]];
    }
}

@compute @workgroup_size(16, 4, 4)
fn pstep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = P.a.x; let ny = P.a.y; let nz = P.a.z; let NY = P.a.w; let NZ = P.b.x; let Sx = P.b.y; let total = P.b.z;
    let k = gid.x + 1u; let j = gid.y + 1u; let i = gid.z + 1u;
    if (k > nz || j > ny || i > nx) { return; }
    let id = (i * NY + j) * NZ + k;
    var gx = vx[id] - vx[id - Sx];
    var gy = vy[id] - vy[id - NZ];
    var gz = vz[id] - vz[id - 1u];
    if (P.e.y != 0u) {
        let b = coef[P.cx.z + i]; let a = coef[P.cx.w + i];
        if (b != 0.0 || a != 0.0) { let q = b * psi[3u * total + id] + a * gx; psi[3u * total + id] = q; gx = gx + q; }
    }
    if (P.e.z != 0u) {
        let b = coef[P.cy.z + j]; let a = coef[P.cy.w + j];
        if (b != 0.0 || a != 0.0) { let q = b * psi[4u * total + id] + a * gy; psi[4u * total + id] = q; gy = gy + q; }
    }
    if (P.e.w != 0u) {
        let b = coef[P.cz.z + k]; let a = coef[P.cz.w + k];
        if (b != 0.0 || a != 0.0) { let q = b * psi[5u * total + id] + a * gz; psi[5u * total + id] = q; gz = gz + q; }
    }
    p[id] = p[id] - P.k.y * (gx + gy + gz);
}

@compute @workgroup_size(1)
fn probe() {
    let step = ctr[0];
    for (var q = 0u; q < P.e.x; q = q + 1u) {
        var s = 0.0;
        for (var n = 0u; n < 8u; n = n + 1u) {
            s = s + bitcast<f32>(probe_tab[q * 16u + 8u + n]) * p[probe_tab[q * 16u + n]];
        }
        probe_out[step * P.e.x + q] = s;
    }
    ctr[0] = step + 1u;
}

// ---------------------------------------------------------------- slice viewer
struct View {
    a: vec4<u32>,    // nx, ny, nz, NY
    b: vec4<u32>,    // NZ, axis, index, nmark
    c: vec4<f32>,    // gain, 0, 0, 0
    m: array<vec4<f32>, 4>,   // markers: horizontal cell coordinate, vertical cell coordinate, depth (cell coordinate along the fixed axis), 0
}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> vp: array<f32>;
@group(0) @binding(2) var<storage, read> vmat: array<u32>;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex
fn vs_view(@builtin(vertex_index) vi: u32) -> VOut {
    var xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: VOut;
    o.pos = vec4<f32>(xy[vi], 0.0, 1.0);
    o.uv = vec2<f32>((xy[vi].x + 1.0) * 0.5, (1.0 - xy[vi].y) * 0.5);
    return o;
}

fn cell_of(h: i32, v: i32) -> u32 {
    let axis = V.b.y; let idx = i32(V.b.z);
    var i = idx; var j = idx; var k = idx;
    if (axis == 0u) { j = h; k = v; } else if (axis == 1u) { i = h; k = v; } else { i = h; j = v; }
    return (u32(i) * V.a.w + u32(j)) * V.b.x + u32(k);
}

@fragment
fn fs_view(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let axis = V.b.y;
    var nh = V.a.x; var nv = V.a.z;
    if (axis == 0u) { nh = V.a.y; nv = V.a.z; } else if (axis == 1u) { nh = V.a.x; nv = V.a.z; } else { nh = V.a.x; nv = V.a.y; }
    // image y runs down; the vertical slice axis (z, or y for a horizontal slice) runs up
    let fh = uv.x * f32(nh) + 0.5;
    let fv = (1.0 - uv.y) * f32(nv) + 0.5;
    let h0 = clamp(i32(floor(fh)), 1, i32(nh)); let v0 = clamp(i32(floor(fv)), 1, i32(nv));
    let m = vmat[cell_of(h0, v0)];
    var col = vec3<f32>(0.0);
    if (m != 0u) {
        col = vec3<f32>(0.45, 0.47, 0.5);
        if (m == 254u) { col = vec3<f32>(0.95, 0.85, 0.25); }
        else if (m == 3u) { col = vec3<f32>(0.35, 0.25, 0.2); }
        else if (m == 2u) { col = vec3<f32>(0.3, 0.3, 0.3); }
    } else {
        let h1 = clamp(h0 + 1, 1, i32(nh)); let v1 = clamp(v0 + 1, 1, i32(nv));
        let th = fract(fh - 0.5); let tv = fract(fv - 0.5);
        let p00 = vp[cell_of(h0, v0)]; let p10 = vp[cell_of(h1, v0)]; let p01 = vp[cell_of(h0, v1)]; let p11 = vp[cell_of(h1, v1)];
        let pr = mix(mix(p00, p10, th), mix(p01, p11, th), tv);
        let x = clamp(pr * V.c.x, -1.0, 1.0);
        let s = sign(x) * sqrt(abs(x));
        let warm = vec3<f32>(1.0, 0.5, 0.08); let cool = vec3<f32>(0.08, 0.55, 1.0);
        col = vec3<f32>(0.02, 0.02, 0.035) + max(s, 0.0) * warm + max(-s, 0.0) * cool;
    }
    for (var q = 0u; q < V.b.w; q = q + 1u) {
        let mk = V.m[q];
        if (abs(mk.z - f32(V.b.z)) < 1.6) {
            let dh = (fh - mk.x); let dv = (fv - mk.y);
            let r = sqrt(dh * dh + dv * dv);
            if (r < 2.2 && r > 1.2) { col = vec3<f32>(0.2, 1.0, 0.3); }
        }
    }
    return vec4<f32>(col, 1.0);
}
