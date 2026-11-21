#!/usr/bin/env python3 -I
"""Smooth hammer calibration: logK(m) = base(m) + a + b t,  p(m) = base(m) + c + d t,  t = (m-60)/36, plus three global
playing speeds (pp, mf, ff).  Fitted jointly over many notes to the dynamics-induced changes of spectral shape
(each partial relative to the strongest low partial; recording-gain differences cancel).
   hammer_smooth.py [--notes ...]
"""
import argparse, itertools, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
ROOT = V.ROOT
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
LV = [math.log(0.2) + i * (math.log(8.0) - math.log(0.2)) / 11 for i in range(12)]
PRIOR = (math.log(0.6), math.log(2.0), math.log(4.5)); WPRIOR = 6.0
REG_NODE = [28, 39, 52, 64, 76, 88, 102]

def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT, "bin/analyze"), "partials", fn, str(midi), "60"], capture_output=True, text=True).stdout
    d = {}
    for l in out.splitlines():
        f = l.split()
        if len(f) >= 8 and f[0].isdigit() and f[1] != '---': d[int(f[0])] = (float(f[1]), float(f[3]), float(f[7]))
    return d

def render(job):
    midi, lv, params, tag = job
    vel = int(round(math.exp(lv) / 0.1)) + 1
    wav = os.path.join(ROOT, "out", "hsm", f"{tag}_{midi}_{vel}.wav")
    subprocess.run([os.path.join(ROOT, os.environ.get("RENDER", "bin/render"))] + sum((["-p", p] for p in params), []) +
                   ["-p", "vel_mode=1", "-p", "vel_min=0", "-p", "vel_max=12.6", "-p", "vel_gamma=1", "-p", "os=1", "-p", "sym_enable=0", "-p", "plate_fmax=5000",
                    "-o", wav, "note", str(midi), str(vel), "2.5", "3"], stderr=subprocess.DEVNULL, check=True)
    return partials(wav, midi)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--notes", default="24,31,36,43,48,55,60,67,72,79,84,91,96,103"); ap.add_argument("--tag", default="s")
    ap.add_argument("--nm", type=int, default=30); ap.add_argument("-p", action="append", default=[]); ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "out", "hsm"), exist_ok=True)
    base, _ = V.read()
    notes = [int(x) for x in a.notes.split(",")]
    ref = {m: {dy: partials(os.path.join(ROOT, f"refs/iowa/Piano.{dy}.{INV[m]}.aiff"), m) for dy in ("pp", "mf", "ff")} for m in notes}
    targets = {}; anchor = {}
    for m in notes:
        mfp = ref[m]["mf"]
        cands = [n for n in (1, 2, 3, 4) if n in mfp and all(n in ref[m][d] and ref[m][d][n][1] > -92 and ref[m][d][n][2] > 0.4 for d in ("pp", "mf", "ff"))]
        if not cands: targets[m] = []; continue
        na = max(cands, key=lambda n: mfp[n][1]); anchor[m] = na
        R = ref[m]; t = []
        for n, (f, amp, valid) in mfp.items():
            if n == na or f > 3500 or n > 24: continue
            if all(n in R[d] and R[d][n][1] > -92 and R[d][n][2] > 0.4 for d in R):
                rel = {d: R[d][n][1] - R[d][na][1] for d in R}
                t.append((n, rel["mf"] - rel["pp"], rel["ff"] - rel["mf"]))
        targets[m] = t
    print("targets per note:", {m: len(t) for m, t in targets.items()}, flush=True)
    pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
    fine = [LV[0] + i * (LV[-1] - LV[0]) / 100 for i in range(101)]; NF = len(fine)
    b0 = {i: (base[f"hk{i}"], base[f"hp{i}"]) for i in range(7)}
    # reset base table to the physical default (Chaigne-like) so fits are not relative to earlier fits
    def interp(xs, ys, x):
        if x <= xs[0]: return ys[0]
        for i in range(1, len(xs)):
            if x <= xs[i]: u = (x - xs[i-1]) / (xs[i] - xs[i-1]); return ys[i-1] + u * (ys[i] - ys[i-1])
        return ys[-1]
    lk_base = [interp([21, 36, 60, 96, 108], [8.3, 8.6, 9.65, 10.0, 10.3], m) for m in REG_NODE]
    p_base = [interp([21, 36, 60, 96, 108], [3.0, 3.0, 2.5, 2.3, 2.2], m) for m in REG_NODE]
    def felt_params(x):
        aa, bb, cc, dd = x
        ps = []
        for i, m in enumerate(REG_NODE):
            t = (m - 60) / 36.0
            ps += [f"hk{i}={lk_base[i] + aa + bb * t:.4f}", f"hp{i}={max(1.5, p_base[i] + cc + dd * t):.4f}"]
        return ps
    cache = {}
    def evaluate(x, verbose=False):
        key = tuple(round(v, 4) for v in x)
        if key in cache and not verbose: return cache[key]
        params = a.p + felt_params(x)
        jobs = [(m, lv, params, a.tag) for m in notes for lv in LV]
        res = list(pool.map(render, jobs))
        E1 = [[0.0] * NF for _ in range(NF)]; E2 = [[0.0] * NF for _ in range(NF)]; cnt = 0
        def clip(e): return max(-25.0, min(25.0, e))
        for mi, m in enumerate(notes):
            r_m = res[mi * len(LV):(mi + 1) * len(LV)]
            if m not in anchor: continue
            na = anchor[m]; ya = [r[na][1] if na in r else -120.0 for r in r_m]
            for n, d1, d2 in targets[m]:
                ys = [(r[n][1] if n in r else -120.0) - ya[i] for i, r in enumerate(r_m)]
                A = []
                for lv in fine:
                    k = min(int((lv - LV[0]) / (LV[1] - LV[0])), len(LV) - 2); u = (lv - LV[k]) / (LV[k + 1] - LV[k]); A.append(ys[k] + u * (ys[k + 1] - ys[k]))
                cnt += 1
                for i in range(NF):
                    Ai = A[i]
                    for j in range(i, NF): E1[i][j] += clip(A[j] - Ai - d1) ** 2
                    for j in range(NF): E2[i][j] += clip(A[j] - Ai - d2) ** 2
        pw = WPRIOR * cnt; best = None
        for j in range(NF):
            ei = min(range(0, j + 1), key=lambda i: E1[i][j] + pw * (fine[i] - PRIOR[0]) ** 2)
            ef = min(range(j, NF), key=lambda k: E2[j][k] + pw * (fine[k] - PRIOR[2]) ** 2)
            tot = E1[ei][j] + E2[j][ef] + pw * ((fine[ei] - PRIOR[0]) ** 2 + (fine[j] - PRIOR[1]) ** 2 + (fine[ef] - PRIOR[2]) ** 2)
            if best is None or tot < best[0]: best = (tot, ei, j, ef)
        pen = 0.0
        for v, lo, hi in ((x[0], -1.5, 1.5), (x[1], -1.5, 1.5), (x[2], -1.0, 1.2), (x[3], -1.2, 1.2)):
            pen += 50 * ((lo - v) ** 2 if v < lo else (v - hi) ** 2 if v > hi else 0)
        r = (math.sqrt(best[0] / (2 * max(cnt, 1))), (math.exp(fine[best[1]]), math.exp(fine[best[2]]), math.exp(fine[best[3]])))
        out = (r[0] + pen, r[1]); cache[key] = out
        return out
    # coarse grid
    pts = []
    for aa in (-0.8, 0.0, 0.8):
        for bb in (-0.8, 0.0, 0.8):
            for cc in (-0.4, 0.2, 0.8):
                for dd in (-0.6, 0.0, 0.6):
                    x = [aa, bb, cc, dd]; r, sp = evaluate(x); pts.append((r, x, sp))
                    print(f"  a {aa:+.1f} b {bb:+.1f} c {cc:+.1f} d {dd:+.1f}: rms {r:5.2f} dB  speeds {sp[0]:.2f} {sp[1]:.2f} {sp[2]:.2f}", flush=True)
    pts.sort(key=lambda t: t[0]); print("best coarse:", pts[0][0], pts[0][1], flush=True)
    # Nelder-Mead refinement
    nd = 4; x0 = pts[0][1]; steps = [0.4, 0.4, 0.3, 0.3]
    simplex = [x0] + [[x0[j] + (steps[j] if j == i else 0) for j in range(nd)] for i in range(nd)]
    f = [evaluate(s)[0] for s in simplex]
    for it in range(a.nm):
        order = sorted(range(nd + 1), key=lambda i: f[i]); simplex = [simplex[i] for i in order]; f = [f[i] for i in order]
        c = [sum(simplex[i][j] for i in range(nd)) / nd for j in range(nd)]
        xr = [c[j] + (c[j] - simplex[nd][j]) for j in range(nd)]; fr = evaluate(xr)[0]
        if fr < f[0]:
            xe = [c[j] + 2 * (c[j] - simplex[nd][j]) for j in range(nd)]; fe = evaluate(xe)[0]
            simplex[nd], f[nd] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < f[nd - 1]: simplex[nd], f[nd] = xr, fr
        else:
            xc = [c[j] + 0.5 * (simplex[nd][j] - c[j]) for j in range(nd)]; fc = evaluate(xc)[0]
            if fc < f[nd]: simplex[nd], f[nd] = xc, fc
            else:
                for i in range(1, nd + 1): simplex[i] = [simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]) for j in range(nd)]; f[i] = evaluate(simplex[i])[0]
        if it % 5 == 0: print(f"NM iter {it}: rms {f[0]:.2f}  x {['%.3f' % v for v in simplex[0]]}", flush=True)
    k = min(range(nd + 1), key=lambda i: f[i]); x = simplex[k]; r, sp = evaluate(x)
    print(f"\nBEST smooth hammer: rms {r:.2f} dB  logK offset {x[0]:+.3f} slope {x[1]:+.3f}   p offset {x[2]:+.3f} slope {x[3]:+.3f}   speeds pp {sp[0]:.3f} mf {sp[1]:.3f} ff {sp[2]:.3f}")
    upd = {}
    for i, m in enumerate(REG_NODE):
        t = (m - 60) / 36.0
        upd[f"hk{i}"] = lk_base[i] + x[0] + x[1] * t; upd[f"hp{i}"] = max(1.5, p_base[i] + x[2] + x[3] * t)
        upd[f"spd_pp{i}"], upd[f"spd_mf{i}"], upd[f"spd_ff{i}"] = sp
    for k_, v_ in upd.items(): print(f"  {k_} = {v_:.4f}")
    if a.write: V.write(upd); print("wrote src/voicing.def")
main()
