#!/usr/bin/env python3 -I
"""Hammer calibration by grid search.  For each felt (K scale, p shift) render every note of a register over a grid of
hammer speeds, then choose the pp/mf/ff speeds (separable: pp|mf and mf|ff terms) that best reproduce the per-partial
level CHANGES between the recorded dynamics.  Coarse grid over (K,p), then a refinement grid around the best.
   hammer_grid.py --notes 60,64,67 --tag D
Prints a BEST line in the same format as hammer_opt.py (read by hammer_apply.py).
"""
import argparse, math, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
LV = [math.log(0.2) + i * (math.log(8.0) - math.log(0.2)) / 15 for i in range(16)]    # 16 log-spaced speeds, 0.2 .. 8 m/s
PRIOR = (math.log(0.6), math.log(2.0), math.log(4.5)); WPRIOR = 10.0                # weak prior on how hard pianists play

def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT, "bin/analyze"), "partials", fn, str(midi), "60"], capture_output=True, text=True).stdout
    d = {}
    for l in out.splitlines():
        f = l.split()
        if len(f) >= 8 and f[0].isdigit() and f[1] != '---': d[int(f[0])] = (float(f[1]), float(f[3]), float(f[7]))
    return d

def render(job):
    midi, lv, params, tag = job
    v = math.exp(lv); vel = int(round(v / 0.1)) + 1
    wav = os.path.join(ROOT, "out", "hgrid", f"{tag}_{midi}_{vel}.wav")
    subprocess.run([os.path.join(ROOT, os.environ.get("RENDER", "bin/render"))] + sum((["-p", p] for p in params), []) +
                   ["-p", "vel_mode=1", "-p", "vel_min=0", "-p", "vel_max=12.6", "-p", "vel_gamma=1", "-p", "os=1", "-p", "sym_enable=0", "-p", "plate_fmax=5000",
                    "-o", wav, "note", str(midi), str(vel), "2.5", "3"], stderr=subprocess.DEVNULL, check=True)
    return partials(wav, midi)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--notes", required=True); ap.add_argument("--tag", default="r"); ap.add_argument("-p", action="append", default=[])
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "out", "hgrid"), exist_ok=True)
    notes = [int(x) for x in a.notes.split(",")]
    ref = {m: {dy: partials(os.path.join(ROOT, f"refs/iowa/Piano.{dy}.{INV[m]}.aiff"), m) for dy in ("pp", "mf", "ff")} for m in notes}
    targets = {}; anchor = {}
    for m in notes:
        mfp = ref[m]["mf"]
        cands = [n for n in (1, 2, 3, 4) if n in mfp and all(n in ref[m][d] and ref[m][d][n][1] > -92 and ref[m][d][n][2] > 0.4 for d in ("pp", "mf", "ff"))]
        if not cands: targets[m] = []; continue
        na = max(cands, key=lambda n: mfp[n][1]); anchor[m] = na
        R = {d: ref[m][d] for d in ("pp", "mf", "ff")}
        t = []
        for n, (f, amp, valid) in mfp.items():
            if n == na or f > 3500 or n > 24: continue
            if all(n in R[d] and R[d][n][1] > -92 and R[d][n][2] > 0.4 for d in R):
                rel = {d: R[d][n][1] - R[d][na][1] for d in R}
                t.append((n, rel["mf"] - rel["pp"], rel["ff"] - rel["mf"]))
        targets[m] = t
    pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
    fine = [LV[0] + i * (LV[-1] - LV[0]) / 120 for i in range(121)]

    def table(m, res):                    # amplitude of partial n relative to the anchor partial, dB, at each fine speed
        tab = {}
        if m not in anchor: return tab
        na = anchor[m]
        ya = [r[na][1] if na in r else -120.0 for r in res]
        for n, _, _ in targets[m]:
            ys = [(r[n][1] if n in r else -120.0) - ya[i] for i, r in enumerate(res)]
            row = []
            for lv in fine:
                k = min(int((lv - LV[0]) / (LV[1] - LV[0])), len(LV) - 2); u = (lv - LV[k]) / (LV[k + 1] - LV[k])
                row.append(ys[k] + u * (ys[k + 1] - ys[k]))
            tab[n] = row
        return tab

    def evaluate(lk, ps):
        params = a.p + [f"hammer_k_scale={10 ** lk:.5g}", f"hammer_p_shift={ps:.4f}"]
        jobs = [(m, lv, params, a.tag) for m in notes for lv in LV]
        res = list(pool.map(render, jobs))
        tabs = {m: table(m, res[i * len(LV):(i + 1) * len(LV)]) for i, m in enumerate(notes)}
        NF = len(fine)
        def clip(e): return max(-30.0, min(30.0, e))
        E1 = [[0.0] * NF for _ in range(NF)]; E2 = [[0.0] * NF for _ in range(NF)]; cnt = 0
        for m in notes:
            for n, d1, d2 in targets[m]:
                cnt += 1
                A = tabs[m][n]
                for i in range(NF):
                    for j in range(i, NF): E1[i][j] += clip(A[j] - A[i] - d1) ** 2
                    for j in range(NF): E2[i][j] += clip(A[j] - A[i] - d2) ** 2   # E2[mf][ff]
        if cnt == 0: return 1e9, None
        best = None
        pw = WPRIOR * cnt
        for j in range(NF):                                           # j = mf index
            ei = min(range(0, j + 1), key=lambda i: E1[i][j] + pw * (fine[i] - PRIOR[0]) ** 2)
            ef = min(range(j, NF), key=lambda k: E2[j][k] + pw * (fine[k] - PRIOR[2]) ** 2)
            tot = E1[ei][j] + E2[j][ef] + pw * ((fine[ei] - PRIOR[0]) ** 2 + (fine[j] - PRIOR[1]) ** 2 + (fine[ef] - PRIOR[2]) ** 2)
            if best is None or tot < best[0]: best = (tot, ei, j, ef)
        return math.sqrt(best[0] / (2 * cnt)), (math.exp(fine[best[1]]), math.exp(fine[best[2]]), math.exp(fine[best[3]]))

    results = []
    def run(lks, pss, label):
        for lk in lks:
            for ps in pss:
                r, sp = evaluate(lk, ps); results.append((r, lk, ps, sp))
                print(f"  {label} K x{10 ** lk:6.2f} p{ps:+.2f}: rms {r:5.2f} dB  speeds {('%.2f %.2f %.2f' % sp) if sp else '-'}", flush=True)
    run([-1.2, -0.6, 0.0, 0.6, 1.2], [-0.9, -0.45, 0.0, 0.45, 0.9], "coarse")
    b = min(results); lk0, ps0 = b[1], b[2]
    run([lk0 - 0.3, lk0 - 0.15, lk0, lk0 + 0.15, lk0 + 0.3], [max(-0.9, min(0.9, v)) for v in (ps0 - 0.25, ps0 - 0.12, ps0, ps0 + 0.12, ps0 + 0.25)], "fine")
    print("\ntop 6 felt settings:")
    for r_, lk_, ps_, sp_ in sorted(results)[:6]: print(f"  K x{10 ** lk_:6.3f} p{ps_:+.2f}  rms {r_:5.2f} dB  speeds {sp_[0]:.2f} {sp_[1]:.2f} {sp_[2]:.2f}")
    r, lk, ps, sp = min(results)
    print(f"\nBEST notes {a.notes}: rms {r:.2f} dB   hammer_k_scale x{10 ** lk:.3f}  hammer_p_shift {ps:+.3f}   speeds pp {sp[0]:.3f} mf {sp[1]:.3f} ff {sp[2]:.3f} m/s")
main()
