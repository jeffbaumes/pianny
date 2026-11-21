#!/usr/bin/env python3 -I
"""How fast the partials die when a key is let go (the damper lands), recordings vs synth.

References (tools/fetch_noise_refs.sh): Salamander Grand (Yamaha C5) release samples harmL* (loud) / harmS* (soft), Maestro Concert
Grand (Yamaha CF-3) release samples mcr_mf_* / mcr_f_*.  Each starts at the moment of release.  The synth plays the same note for
1.5 s, lets go, and the same analysis runs on the excerpt from just before the release.

For every partial (frequencies from `analyze partials` on the excerpt): level in 40 ms windows; the drop after 0.1, 0.2 and 0.4 s
relative to the level at the release.  Printed as medians per octave band of partial frequency, ref vs synth.
   release_fit.py [--quick] [-p k=v ...]
"""
import math, os, subprocess, sys, statistics
from concurrent.futures import ThreadPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(R, "bin/analyze")
SAL = {21: "A0", 24: "C1", 27: "D#1", 30: "F#1", 33: "A1", 36: "C2", 39: "D#2", 42: "F#2", 45: "A2", 48: "C3", 51: "D#3", 54: "F#3",
       57: "A3", 60: "C4", 63: "D#4", 66: "F#4", 69: "A4", 72: "C5", 75: "D#5", 78: "F#5", 81: "A5", 84: "C6"}
MAE = [33, 45, 48, 57, 60, 69, 72, 84]
TS = [0.1, 0.2, 0.4, 0.8]
OUT = os.path.join(R, "out", "release"); os.makedirs(OUT, exist_ok=True)

def env_peak(path):
    """time of the broadband maximum in the first 0.25 s (the release moment of the sample)"""
    o = subprocess.run([A, "env", path, "0.01"], capture_output=True, text=True).stdout.split("\n")
    v = [(float(l.split()[0]), float(l.split()[1])) for l in o if len(l.split()) >= 2 and l.split()[0][0].isdigit()]
    v = [x for x in v if x[0] < 0.25]
    return max(v, key=lambda x: x[1])[0] if v else 0.0

def tone(path, hz, t0, t1):
    o = subprocess.run([A, "tone", path, f"{hz:.2f}", f"{t0:.4f}", f"{t1:.4f}", "4"], capture_output=True, text=True).stdout.split()
    return float(o[-1]) if o else -200.0

def partial_freqs(path, midi):
    o = subprocess.run([A, "partials", path, str(midi), "24"], capture_output=True, text=True).stdout.splitlines()
    fr = {}
    for l in o:
        f = l.split()
        if len(f) >= 4 and f[0].isdigit():
            try: fr[int(f[0])] = float(f[1])
            except ValueError: pass
    return fr

def analyse(path, midi, t_rel=None):
    t0 = env_peak(path) if t_rel is None else t_rel
    fr = partial_freqs(path, midi); f0 = 440 * 2 ** ((midi - 69) / 12)
    res = []
    for n in range(1, 21):
        hz = fr.get(n, n * f0)
        if hz > 6000: break
        l0 = tone(path, hz, t0 - 0.02, t0 + 0.02)
        if l0 < -100: continue
        drops = [tone(path, hz, t0 + t - 0.02, t0 + t + 0.02) - l0 for t in TS]
        res.append((hz, n, l0, drops))
    return res

def synth(midi, params):
    w = os.path.join(OUT, f"syn_{midi}.wav"); x = os.path.join(OUT, f"syn_{midi}_x.wav")
    subprocess.run([os.path.join(R, "bin/render"), "-bits", "32"] + sum((["-p", p] for p in params), []) + ["-o", w, "note", str(midi), "80", "1.5", "2.5"],
                   stderr=subprocess.DEVNULL, check=True)
    subprocess.run([A, "trim", w, x, "1.4", "2.5"], capture_output=True)
    return analyse(x, midi, 0.1)

def band(hz): return int(math.floor(math.log2(hz / 62.5)))

def main():
    params = [sys.argv[i + 1] for i in range(len(sys.argv)) if sys.argv[i] == "-p"]
    quick = "--quick" in sys.argv
    refs = [(os.path.join(R, f"refs/salamander/harmL{SAL[m]}.wav"), m) for m in SAL if not quick or m % 12 == 0]
    refs += [(os.path.join(R, f"refs/maestro/mcr_{d}_{m:03d}.wav"), m) for m in MAE for d in ("mf", "f")]
    notes = sorted({m for _, m in refs})
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        rr = list(ex.map(lambda j: analyse(*j), refs)); ss = dict(zip(notes, ex.map(lambda m: synth(m, params), notes)))
    stat = {}
    for (path, m), res in zip(refs, rr):
        top = max((r[2] for r in res), default=-200)
        for hz, n, l0, dr in res:
            if l0 < top - 30: continue
            stat.setdefault(band(hz), [[], []])[0].append(dr)
    for m, res in ss.items():
        top = max((r[2] for r in res), default=-200)
        for hz, n, l0, dr in res:
            if l0 < top - 30: continue
            stat.setdefault(band(hz), [[], []])[1].append(dr)
    print("level drop after the release (dB, median over partials within 30 dB of the note's strongest), ref | synth")
    print("   band (Hz)        " + "  ".join(f"{int(t * 1000):>4d}ms" for t in TS) + "   |  " + "  ".join(f"{int(t * 1000):>4d}ms" for t in TS) + "    n ref/syn")
    err = []
    for b in sorted(stat):
        r_, s_ = stat[b]
        if not r_ or not s_: continue
        mr = [statistics.median(x[i] for x in r_) for i in range(len(TS))]; ms = [statistics.median(x[i] for x in s_) for i in range(len(TS))]
        err += [(max(a, -60) - max(b_, -60)) for a, b_ in zip(ms, mr)]   # below -60 dB both are at the noise floor
        print(f"  {62.5 * 2 ** b:6.0f}-{62.5 * 2 ** (b + 1):<6.0f}  " + "  ".join(f"{v:6.1f}" for v in mr) + "   |  " + "  ".join(f"{v:6.1f}" for v in ms) + f"   {len(r_)}/{len(s_)}")
    print(f"RESULT release rms error {math.sqrt(sum(e * e for e in err) / max(len(err), 1)):.2f} dB")

main()
