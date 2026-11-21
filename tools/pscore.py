#!/usr/bin/env python3 -I
"""Perceptual scoreboard: render notes and compare with the recordings in the specific-loudness domain (`analyze ploud`).
   pscore.py [--notes 36,48,...] [--dyn mf] [--tag t] [--png] [-p k=v ...]
Prints the distance per note (0 = identical; the recording's own mf vs ff is ~0.2, a different real piano ~0.3) and the mean, plus the mean signed
loudness difference by time slice and frequency region (what to fix)."""
import argparse, glob, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]; INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
VEL = {"pp": 36, "mf": 76, "ff": 108}

def one(job):
    midi, dyn, params, tag, png = job
    d = os.path.join(ROOT, "out", "pscore", tag); os.makedirs(d, exist_ok=True)
    wav = os.path.join(d, f"{dyn}_{midi}.wav")
    subprocess.run([os.path.join(ROOT, "bin/render"), "-bits", "32"] + sum((["-p", p] for p in params), []) + ["-o", wav, "note", str(midi), str(VEL[dyn]), "3", "3"], stderr=subprocess.DEVNULL, check=True)
    cmd = [os.path.join(ROOT, "bin/analyze"), "ploud", f"{ROOT}/refs/iowa/Piano.{dyn}.{INV[midi]}.aiff", wav] + ([os.path.join(d, f"{dyn}_{midi}.png")] if png else [])
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    rows = {}
    for l in out.splitlines():
        m = re.match(r"\s+(0-50ms|50-200ms|0.2-1s|1-3s)\s+(.*)\|", l)
        if m: v = list(map(float, m.group(2).split())); rows[m.group(1)] = [(v[2 * i], v[2 * i + 1]) for i in range(4)]
    other = os.path.join(ROOT, "refs", "maestro", f"mcg_{dyn}_{midi:03d}.wav")      # a different real piano (Yamaha CF-3), same note
    od = None
    if os.path.exists(other):
        o = subprocess.run([os.path.join(ROOT, "bin/analyze"), "ploud", f"{ROOT}/refs/iowa/Piano.{dyn}.{INV[midi]}.aiff", other], capture_output=True, text=True).stdout
        od = float(re.search(r"pdist=([\d.]+)", o).group(1))
    return midi, dyn, float(re.search(r"pdist=([\d.]+)", out).group(1)), rows, od

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--notes", default="33,36,45,48,57,60,69,72,84,96"); ap.add_argument("--dyn", default="mf")
    ap.add_argument("--tag", default="now"); ap.add_argument("--png", action="store_true"); ap.add_argument("-p", action="append", default=[])
    a = ap.parse_args()
    jobs = [(int(m), dy, a.p, a.tag, a.png) for dy in a.dyn.split(",") for m in a.notes.split(",")]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex: res = list(ex.map(one, jobs))
    print("            synth   another real piano (Maestro CF-3), same note")
    for midi, dyn, d, _, od in res: print(f"  {dyn} {midi:3d}  {d:.3f}" + (f"   {od:.3f}" if od is not None else ""))
    print(f"MEAN perceptual distance {sum(r[2] for r in res) / len(res):.3f}")
    ob = [r for r in res if r[4] is not None]
    if ob: print(f"   on the notes with another piano: synth {sum(r[2] for r in ob) / len(ob):.3f}, other piano {sum(r[4] for r in ob) / len(ob):.3f}")
    regions = ["<300Hz", "0.3-1.5k", "1.5-5k", ">5k"]
    print("mean (synth - ref) / ref loudness, %:      " + "  ".join(f"{r:>9}" for r in regions))
    for sl in ("0-50ms", "50-200ms", "0.2-1s", "1-3s"):
        cells = []
        for i in range(4):
            num = sum(r[3][sl][i][1] for r in res if sl in r[3]); den = sum(r[3][sl][i][0] for r in res if sl in r[3])
            cells.append(f"{100 * num / den:+8.0f}%" if den > 0 else "      -")
        print(f"  {sl:<10}                                 " + "  ".join(cells))

main()
