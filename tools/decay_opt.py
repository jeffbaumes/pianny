#!/usr/bin/env python3 -I
"""Fit string-loss / bridge-conductance parameters (plus the conductance knee) so the per-frequency-bin median early and late decay slopes
(dB/s) of the synth match the recordings.
   decay_opt.py [--notes ...] [--iters 80] [-p k=v ...]      free params: loss_a0, loss_a1, loss_a2, wound_loss_mult,
                                                             plate_G0, plate_G_tilt, polar_eps, polar_eta, plate_G_knee, plate_zeta0  (log-scaled where positive)
"""
import argparse, glob, json, math, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
NODES = [31.5 * 2 ** (i / 2) for i in range(19)]

def fbin(f): return max(0, min(18, round(2 * math.log2(f / 31.5))))

def run_note(job):
    midi, vel, params, dur, tag = job
    wav = os.path.join(ROOT, "out", "dopt", f"{tag}_{midi}.wav"); os.makedirs(os.path.dirname(wav), exist_ok=True)
    subprocess.run([os.path.join(ROOT, os.environ.get("RENDER", "bin/render"))] + sum((["-p", p] for p in params), []) + ["-o", wav, "note", str(midi), str(vel), str(dur), str(dur)], stderr=subprocess.DEVNULL, check=True)
    ref = os.path.join(ROOT, f"refs/iowa/Piano.mf.{INV[midi]}.aiff")
    out = subprocess.run([os.path.join(ROOT, "bin/analyze"), "bands", ref, wav, str(midi), "1"], capture_output=True, text=True).stdout
    rows = []
    for l in out.splitlines():
        f = l.split()
        if f and f[0] == "PART":
            v = list(map(float, f[4:]))
            rows.append((midi, int(f[3]), v[0], v[3], v[4], v[5], v[6], v[7], v[8]))   # f, ref_early, syn_early, ref_late, syn_late, ref_valid, syn_valid
    return rows

def med(x):
    x = sorted(v for v in x if v == v); return x[len(x) // 2] if x else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", default="24,31,36,43,48,55,60,67,72,79,84,96")
    ap.add_argument("--iters", type=int, default=60); ap.add_argument("--dur", type=float, default=10)
    ap.add_argument("--vel", type=int, default=80)
    ap.add_argument("-p", action="append", default=[]); ap.add_argument("--tag", default="d"); ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    notes = [int(x) for x in a.notes.split(",")]
    pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
    base = {"loss_a0": 0.157, "loss_a1": 0.135, "loss_a2": 0.0267, "wound_loss_mult": 2.34, "plate_G0": 1.77e-4, "plate_G_tilt": -0.44, "polar_eps": 0.10, "polar_eta": 0.10, "plate_G_knee": 150.0, "plate_zeta0": 0.01}
    for p in a.p:
        k, v = p.split("="); 
        if k in base: base[k] = float(v)
    names = ["loss_a0", "loss_a1", "loss_a2", "wound_loss_mult", "plate_G0", "plate_G_tilt", "polar_eps", "polar_eta", "plate_G_knee", "plate_zeta0"]
    def to_params(x):
        return [f"loss_a0={math.exp(x[0]):.5g}", f"loss_a1={math.exp(x[1]):.5g}", f"loss_a2={math.exp(x[2]):.5g}", f"wound_loss_mult={math.exp(x[3]):.5g}",
                f"plate_G0={math.exp(x[4]):.5g}", f"plate_G_tilt={x[5]:.4f}", f"polar_eps={math.exp(x[6]):.5g}", f"polar_eta={math.exp(x[7]):.5g}", f"plate_G_knee={math.exp(x[8]):.5g}", f"plate_zeta0={math.exp(x[9]):.5g}"] + [p for p in a.p if p.split("=")[0] not in names]
    cache = {}
    def table(x, verbose=False):
        jobs = [(m, a.vel, to_params(x) + ["-p", "os=1"] if False else to_params(x) + ["os=1"], a.dur, a.tag) for m in notes]
        rows = sum(pool.map(run_note, jobs), [])
        return rows
    ref_tab = None
    def cost(x, verbose=False):
        pen = sum(100 * (x[i] - lo) ** 2 if x[i] < lo else 100 * (x[i] - hi) ** 2 if x[i] > hi else 0 for i, (lo, hi) in enumerate([(-6, 1), (-6, 2), (-7, 2), (-1, 2), (-12, -5), (-2, 0.5), (-5, -0.7), (-6, 0), (3.4, 6.0), (-5.8, -3.0)]))
        rows = table(x)
        bins = {}
        for midi, n, f, re_, se_, rl_, sl_, rv_, sv_ in rows:
            if rv_ < 1.0: continue
            bins.setdefault(fbin(f), []).append((midi, re_, se_, rl_, sl_))
        tot = 0; cnt = 0; lines = []
        for b in sorted(bins):
            B = bins[b]
            mre, mse, mrl, msl = med([r[1] for r in B]), med([r[2] for r in B]), med([r[3] for r in B]), med([r[4] for r in B])
            w = min(len(B), 12)
            e = max(-25, min(25, mse - mre)); tot += w * e * e; cnt += w
            if mrl == mrl and msl == msl:
                l = max(-25, min(25, msl - mrl)); tot += w * l * l; cnt += w
            lines.append(f"  {NODES[b]:7.0f} Hz early {mre:6.1f}/{mse:6.1f}  late {mrl:6.1f}/{msl:6.1f}  n={len(B)}")
        if verbose: print("\n".join(lines))
        return tot / max(cnt, 1) + pen
    if a.eval:                                       # just report the cost and the bin table of the given parameters
        x = [math.log(base["loss_a0"]), math.log(base["loss_a1"]), math.log(base["loss_a2"]), math.log(base["wound_loss_mult"]), math.log(base["plate_G0"]), base["plate_G_tilt"], math.log(base["polar_eps"]), math.log(base["polar_eta"]), math.log(base["plate_G_knee"]), math.log(base["plate_zeta0"])]
        print(f"rms {math.sqrt(cost(x, verbose=True)):.2f} dB/s"); return
    x0 = [math.log(base["loss_a0"]), math.log(base["loss_a1"]), math.log(base["loss_a2"]), math.log(base["wound_loss_mult"]), math.log(base["plate_G0"]), base["plate_G_tilt"], math.log(base["polar_eps"]), math.log(base["polar_eta"]), math.log(base["plate_G_knee"]), math.log(base["plate_zeta0"])]
    steps = [0.5, 0.6, 0.8, 0.4, 0.5, 0.3, 0.6, 0.6, 0.5, 0.5]
    nd = len(x0)
    simplex = [x0] + [[x0[j] + (steps[j] if j == i else 0) for j in range(nd)] for i in range(nd)]
    f = [cost(s) for s in simplex]
    for it in range(a.iters):
        order = sorted(range(nd + 1), key=lambda i: f[i]); simplex = [simplex[i] for i in order]; f = [f[i] for i in order]
        if it % 5 == 0:
            x = simplex[0]; print(f"iter {it:3d} rms {math.sqrt(f[0]):.2f} dB/s  a0 {math.exp(x[0]):.3f} a1 {math.exp(x[1]):.3f} a2 {math.exp(x[2]):.3f} wound x{math.exp(x[3]):.2f} G0 {math.exp(x[4]):.2e} tilt {x[5]:+.2f} eps {math.exp(x[6]):.3f} eta {math.exp(x[7]):.3f} knee {math.exp(x[8]):.0f} zeta {math.exp(x[9]):.4f}", flush=True)
        c = [sum(simplex[i][j] for i in range(nd)) / nd for j in range(nd)]
        xr = [c[j] + (c[j] - simplex[nd][j]) for j in range(nd)]; fr = cost(xr)
        if fr < f[0]:
            xe = [c[j] + 2 * (c[j] - simplex[nd][j]) for j in range(nd)]; fe = cost(xe)
            simplex[nd], f[nd] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < f[nd - 1]: simplex[nd], f[nd] = xr, fr
        else:
            xc = [c[j] + 0.5 * (simplex[nd][j] - c[j]) for j in range(nd)]; fc = cost(xc)
            if fc < f[nd]: simplex[nd], f[nd] = xc, fc
            else:
                for i in range(1, nd + 1): simplex[i] = [simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]) for j in range(nd)]; f[i] = cost(simplex[i])
    best = min(range(nd + 1), key=lambda i: f[i]); x = simplex[best]
    print("\nBEST:", " ".join(to_params(x)))
    cost(x, verbose=True)

main()
