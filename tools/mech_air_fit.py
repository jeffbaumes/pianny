#!/usr/bin/env python3 -I
"""Calibrate the action noise of the 3D model (voicing amech_db0..8, dB corrections per octave band 31 Hz .. 8 kHz+).

The noise sources sit inside the air grid, so the case, the floor and the board change what reaches the microphones; this fits the
level there.  For every note and band, the recording's power in the first 80 ms after the onset (octave bands, `analyze onset`) minus
the synth's power without action noise is the noise budget; the synth's noise is its power with noise minus without.  Only bands the
strings cannot reach are used (below the fundamental, or where the synth's tonal part is well under the recording).
   mech_air_fit.py [iterations] [-p k=v ...]"""
import math, os, subprocess, sys, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
R = V.ROOT
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]; INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
JOBS = [("mf", m, 76) for m in (36, 48, 60, 72, 84, 96)] + [("ff", m, 108) for m in (60, 72, 84, 96, 103, 108)] + [("pp", m, 36) for m in (60, 84)]
BAND_HI = [44, 88, 177, 354, 707, 1414, 2828, 5657, 22050]          # upper edges of the onset octave bands
OUT = os.path.join(R, "out", "mechair")

def bands(path):
    out = subprocess.run([R + "/bin/analyze", "onset", path], capture_output=True, text=True).stdout.splitlines()
    return [list(map(float, l.split()[-9:])) for l in out[1:6]]

def render(midi, vel, extra, tag):
    os.makedirs(OUT, exist_ok=True); w = os.path.join(OUT, f"{tag}_{midi}_{vel}.wav")
    subprocess.run([R + "/bin/render", "-bits", "32"] + sum((["-p", p] for p in extra), []) + ["-o", w, "note", str(midi), str(vel), "1", "1.2"], stderr=subprocess.DEVNULL, check=True)
    return bands(w)

def main():
    args = sys.argv[1:]; iters = int(args[0]) if args and args[0].isdigit() else 3
    extra = [args[i + 1] for i in range(len(args)) if args[i] == "-p"]
    base = ["air_enable=2"] + extra
    for it in range(iters):
        corr = {b: [] for b in range(9)}
        for dyn, m, vel in JOBS:
            ref = bands(f"{R}/refs/iowa/Piano.{dyn}.{INV[m]}.aiff")
            on, off = render(m, vel, base, "mech"), render(m, vel, base + ["mech_enable=0"], "nomech")
            f0 = 440 * 2 ** ((m - 69) / 12)
            for b in range(9):
                for s in (1, 2):                       # slices 0-30 ms and 30-80 ms
                    pr, pon, poff = (10 ** (x[s][b] / 10) for x in (ref, on, off))
                    noise = pon - poff
                    if noise <= 0: continue
                    if BAND_HI[b] * 1.2 < f0 or poff < 0.3 * pr:          # no partial in the band, or the strings leave room
                        budget = max(pr - poff, 0.05 * pr)
                        corr[b].append(10 * math.log10(budget / noise))
        d, _ = V.read()
        med = {b: statistics.median(v) if v else 0.0 for b, v in corr.items()}
        print(f"iteration {it}: correction per band (dB, n):", " ".join(f"{med[b]:+.1f}({len(corr[b])})" for b in range(9)), flush=True)
        V.write({f"amech_db{b}": d[f"amech_db{b}"] + 0.85 * max(-30, min(30, med[b])) for b in range(9)})
        subprocess.run(["make", "-C", R], capture_output=True)
    d, _ = V.read(); print("amech_db:", " ".join(f"{d[f'amech_db{b}']:.1f}" for b in range(9)))

main()
