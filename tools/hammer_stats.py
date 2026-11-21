#!/usr/bin/env python3 -I
"""Average spectral brightening between dynamics, reference vs synth, binned by frequency.
For every note: R1(n) = [A_mf(n)-A_pp(n)] - [A_mf(a)-A_pp(a)],  R2(n) = [A_ff(n)-A_mf(n)] - [A_ff(a)-A_mf(a)]  (a = strongest low partial),
so recording gain and soundboard structure cancel.  Prints median R1/R2 per half-octave bin plus the overall level steps of the anchor partial.
   hammer_stats.py [--notes ...] [--speeds 0.5,2.0,4.5] [-p k=v ...] [--ref-only]
"""
import argparse, math, os, subprocess, sys, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
ROOT = V.ROOT
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
TRAIN = [24, 28, 31, 36, 40, 43, 48, 52, 55, 60, 64, 67, 72, 76, 79, 84, 88, 91, 96, 103]
EDGES = [60, 120, 240, 480, 960, 1920, 3840]

def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT, "bin/analyze"), "partials", fn, str(midi), "60"], capture_output=True, text=True).stdout
    d = {}
    for l in out.splitlines():
        f = l.split()
        if len(f) >= 8 and f[0].isdigit() and f[1] != '---': d[int(f[0])] = (float(f[1]), float(f[3]), float(f[7]))
    return d

def render(job):
    midi, dyn, vel, params = job
    wav = os.path.join(ROOT, "out", "hstat", f"{dyn}_{midi}.wav")
    subprocess.run([os.path.join(ROOT, os.environ.get("RENDER", "bin/render"))] + sum((["-p", p] for p in params), []) +
                   ["-bits", "32", "-p", "os=1", "-p", "sym_enable=0", "-p", "plate_fmax=5000", "-o", wav, "note", str(midi), str(vel), "2.5", "3"], stderr=subprocess.DEVNULL, check=True)
    return partials(wav, midi)

def stats(data, notes, ok):
    """data[m][dyn] = partials dict; returns {bin: (mean R1, mean R2, count)} and anchor-level steps"""
    acc = {}; steps = []
    for m in notes:
        D = data[m]
        cands = [n for n in (1, 2, 3, 4) if all(n in D[d] and D[d][n][1] > -92 and ok(D[d][n]) for d in D)]
        if not cands: continue
        a = max(cands, key=lambda n: D["mf"][n][1])
        steps.append((D["mf"][a][1] - D["pp"][a][1], D["ff"][a][1] - D["mf"][a][1]))
        for n in D["mf"]:
            if n == a: continue
            f = D["mf"][n][0]
            if f > 3840 or not all(n in D[d] and D[d][n][1] > -92 and ok(D[d][n]) for d in D): continue
            r1 = (D["mf"][n][1] - D["pp"][n][1]) - (D["mf"][a][1] - D["pp"][a][1])
            r2 = (D["ff"][n][1] - D["mf"][n][1]) - (D["ff"][a][1] - D["mf"][a][1])
            b = sum(f > e for e in EDGES)
            acc.setdefault(b, []).append((r1, r2))
    def med(x): x = sorted(x); return x[len(x) // 2] if x else float("nan")
    out = {b: (med([x[0] for x in v]), med([x[1] for x in v]), len(v)) for b, v in acc.items()}
    ms = (med([s[0] for s in steps]), med([s[1] for s in steps]))
    return out, ms

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--notes", default=",".join(map(str, TRAIN))); ap.add_argument("--speeds", default="0.5,2.0,4.5")
    ap.add_argument("-p", action="append", default=[]); ap.add_argument("--ref-only", action="store_true")
    a = ap.parse_args(); notes = [int(x) for x in a.notes.split(",")]; sp = [float(x) for x in a.speeds.split(",")]
    os.makedirs(os.path.join(ROOT, "out", "hstat"), exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
    cache = os.path.join(ROOT, "out", "hstat", "ref.json")
    if os.path.exists(cache):
        ref = {int(k): v for k, v in json.load(open(cache)).items()}
        ref = {m: {d: {int(n): tuple(x) for n, x in p.items()} for d, p in dd.items()} for m, dd in ref.items()}
    else: ref = {}
    for m in notes:
        if m not in ref: ref[m] = {dy: partials(os.path.join(ROOT, f"refs/iowa/Piano.{dy}.{INV[m]}.aiff"), m) for dy in ("pp", "mf", "ff")}
    json.dump(ref, open(cache, "w"))
    rs, rstep = stats(ref, notes, lambda p: p[2] > 0.4)
    if a.ref_only: syn = None
    else:
        vp = ["vel_mode=1", "vel_min=0", "vel_max=12.6", "vel_gamma=1", "out_gain=3000"] + a.p
        vels = {"pp": int(round(sp[0] / 0.1)) + 1, "mf": int(round(sp[1] / 0.1)) + 1, "ff": int(round(sp[2] / 0.1)) + 1}
        jobs = [(m, d, vels[d], vp) for m in notes for d in ("pp", "mf", "ff")]
        res = list(pool.map(render, jobs)); syn = {m: {d: res[3 * i + j] for j, d in enumerate(("pp", "mf", "ff"))} for i, m in enumerate(notes)}
        ss, sstep = stats(syn, notes, lambda p: True)
    print(f"{'bin (Hz)':>12} | {'ref mf-pp':>9} {'ff-mf':>6} {'n':>4} | {'syn mf-pp':>9} {'ff-mf':>6} {'n':>4}")
    labs = [f"{EDGES[i-1] if i else 0}-{EDGES[i] if i < len(EDGES) else 'inf'}" for i in range(len(EDGES) + 1)]
    for b in range(len(EDGES) + 1):
        r = rs.get(b); s = ss.get(b) if syn else None
        print(f"{labs[b]:>12} | " + (f"{r[0]:9.1f} {r[1]:6.1f} {r[2]:4d}" if r else " " * 22) + " | " + (f"{s[0]:9.1f} {s[1]:6.1f} {s[2]:4d}" if s else ""))
    print(f"anchor-partial level steps (median): ref pp->mf {rstep[0]:.1f} mf->ff {rstep[1]:.1f}" + (f"   synth {sstep[0]:.1f} {sstep[1]:.1f}" if syn else ""))
if __name__ == "__main__":
    main()
