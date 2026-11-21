#!/usr/bin/env python3 -I
"""Per-register felt fit with FIXED, physically plausible playing speeds (pp 0.5, mf 2.0, ff 4.5 m/s).
Grid over (felt stiffness scale, exponent shift); error = rms over partials of the mismatch in how the spectrum
changes between dynamics (each partial relative to the strongest low partial; recording gain cancels).
   hammer_fixed.py --notes 60,64,67 --tag D
"""
import argparse, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
ROOT = V.ROOT
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
SPEEDS = {"pp": 0.5, "mf": 2.0, "ff": 4.5}

def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT, "bin/analyze"), "partials", fn, str(midi), "60"], capture_output=True, text=True).stdout
    d = {}
    for l in out.splitlines():
        f = l.split()
        if len(f) >= 8 and f[0].isdigit() and f[1] != '---': d[int(f[0])] = (float(f[1]), float(f[3]), float(f[7]))
    return d

def render(job):
    midi, dyn, params, tag = job
    vel = int(round(SPEEDS[dyn] / 0.1)) + 1
    wav = os.path.join(ROOT, "out", "hfix", f"{tag}_{midi}_{dyn}.wav")
    subprocess.run([os.path.join(ROOT, os.environ.get("RENDER", "bin/render"))] + sum((["-p", p] for p in params), []) +
                   ["-p", "vel_mode=1", "-p", "vel_min=0", "-p", "vel_max=12.6", "-p", "vel_gamma=1", "-p", "os=1", "-p", "sym_enable=0", "-bits", "32", "-p", "plate_fmax=5000",
                    "-o", wav, "note", str(midi), str(vel), "2.5", "3"], stderr=subprocess.DEVNULL, check=True)
    return partials(wav, midi)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--notes", required=True); ap.add_argument("--tag", default="r"); ap.add_argument("-p", action="append", default=[])
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "out", "hfix"), exist_ok=True)
    notes = [int(x) for x in a.notes.split(",")]
    ref = {m: {dy: partials(os.path.join(ROOT, f"refs/iowa/Piano.{dy}.{INV[m]}.aiff"), m) for dy in SPEEDS} for m in notes}
    targets = {}
    for m in notes:
        mfp = ref[m]["mf"]
        cands = [n for n in (1, 2, 3, 4) if n in mfp and all(n in ref[m][d] and ref[m][d][n][1] > -92 and ref[m][d][n][2] > 0.4 for d in SPEEDS)]
        if not cands: targets[m] = (None, [], []); continue
        na = max(cands, key=lambda n: mfp[n][1]); t = []
        for n, (f, amp, valid) in mfp.items():
            if n == na or f > 3500 or n > 24: continue
            if all(n in ref[m][d] and ref[m][d][n][1] > -92 and ref[m][d][n][2] > 0.4 for d in SPEEDS):
                rel = {d: ref[m][d][n][1] - ref[m][d][na][1] for d in SPEEDS}
                t.append((n, rel["mf"] - rel["pp"], rel["ff"] - rel["mf"]))
        # absolute mf shape of the first partials relative to the anchor (only where the soundboard transfer varies slowly: notes >= G3)
        tabs = []
        if m >= 55:
            for n in (1, 2, 3, 4, 5):
                if n != na and n in mfp and mfp[n][1] > -100 and mfp[n][2] > 0.3: tabs.append((n, mfp[n][1] - mfp[na][1]))
        targets[m] = (na, t, tabs)
    pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
    def evaluate(lk, ps):
        params = a.p + [f"hammer_k_scale={10 ** lk:.5g}", f"hammer_p_shift={ps:.4f}"]
        jobs = [(m, d, params, a.tag) for m in notes for d in SPEEDS]
        res = list(pool.map(render, jobs)); tot = 0.0; cnt = 0
        for i, m in enumerate(notes):
            na, t, tabs = targets[m]
            if na is None: continue
            sp, sm, sf = res[3 * i:3 * i + 3]
            def rel(r, n): return (r[n][1] if n in r else -120.0) - (r[na][1] if na in r else -120.0)
            for n, d1, d2 in t:
                e1 = max(-25, min(25, (rel(sm, n) - rel(sp, n)) - d1)); e2 = max(-25, min(25, (rel(sf, n) - rel(sm, n)) - d2))
                tot += e1 * e1 + e2 * e2; cnt += 2
            for n, rmf in tabs:                      # absolute spectral slope at mf (weight 1)
                e3 = max(-30, min(30, rel(sm, n) - rmf)); tot += e3 * e3; cnt += 1
        return math.sqrt(tot / max(cnt, 1)), cnt
    results = []
    for lk in [-1.5 + 0.25 * i for i in range(13)]:
        for ps in [-0.9 + 0.3 * j for j in range(8)]:
            r, c = evaluate(lk, ps); results.append((r, lk, ps))
    results.sort()
    print("top felt settings (rms dB of brightening mismatch):")
    for r, lk, ps in results[:8]: print(f"  K x{10 ** lk:7.3f}  p shift {ps:+.2f}   rms {r:5.2f}")
    # smooth the choice: average the top-3 in (lk, ps) space weighted by error
    top = results[:3]; w = [1 / (r + 0.5) for r, _, _ in top]; sw = sum(w)
    lk = sum(wi * t[1] for wi, t in zip(w, top)) / sw; ps = sum(wi * t[2] for wi, t in zip(w, top)) / sw
    print(f"\nBEST notes {a.notes}: rms {results[0][0]:.2f} dB   hammer_k_scale x{10 ** lk:.3f}  hammer_p_shift {ps:+.3f}   speeds pp {SPEEDS['pp']:.3f} mf {SPEEDS['mf']:.3f} ff {SPEEDS['ff']:.3f} m/s")
main()
