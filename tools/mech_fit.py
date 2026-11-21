#!/usr/bin/env python3 -I
"""Fit the action-noise octave-band gains (voicing mech_db0..8) so the synth's onset-locked excess power in the first 80 ms matches the
recordings' fortissimo notes in the top octaves (their strings contribute nothing below ~1 kHz).  Bands above 1 kHz cannot be measured
that way and are tied to band 5 by fixed offsets (set below).   mech_fit.py [iterations]"""
import math, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
R = V.ROOT
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]; INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
NOTES = (88, 91, 96, 103, 108)
HF_OFFSETS = {6: -4.0, 7: -9.0, 8: -25.0}      # dB relative to band 5 (1 kHz)

def bands(path):
    out = subprocess.run([R + "/bin/analyze", "onset", path], capture_output=True, text=True).stdout.splitlines()
    return [list(map(float, l.split()[-9:])) for l in out[1:6]]
def excess(rows, b):
    pw = lambda w: 10 ** (rows[w][b] / 10)
    return 10 * math.log10(max((pw(1) + pw(2)) / 2 - pw(0), 1e-20))
ref = {}
for m in NOTES:
    r = bands(f"{R}/refs/iowa/Piano.ff.{INV[m]}.aiff"); ref[m] = [excess(r, b) for b in range(6)]
refm = [sum(ref[m][b] for m in NOTES) / len(NOTES) for b in range(6)]
print("recording ff excess (dB), bands 31..1k:", [round(x, 1) for x in refm])
for it in range(int(sys.argv[1]) if len(sys.argv) > 1 else 4):
    d, _ = V.read()
    syn = [0.0] * 6
    for m in NOTES:
        subprocess.run([R + "/bin/render", "-bits", "32", "-p", "sym_enable=0", "-o", "/tmp/mf.wav", "note", str(m), "112", "1", "2"], stderr=subprocess.DEVNULL, check=True)
        r = bands("/tmp/mf.wav")
        for b in range(6): syn[b] += excess(r, b) / len(NOTES)
    err = [syn[b] - refm[b] for b in range(6)]
    print(f"iteration {it}: synth - recording per band:", [round(e, 1) for e in err])
    upd = {f"mech_db{b}": d[f"mech_db{b}"] - 0.85 * err[b] for b in range(6)}
    for b, off in HF_OFFSETS.items(): upd[f"mech_db{b}"] = upd["mech_db5"] + off
    V.write(upd); subprocess.run(["make", "-C", R], capture_output=True)
