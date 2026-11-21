#!/usr/bin/env python3 -I
"""Fidelity harness: render the synth for reference notes and compare with the recordings.

  python3 -I tools/fidelity.py [--notes 36,60,72] [--dyn mf,ff] [--vel pp=35,mf=75,ff=110]
                               [--dur 10] [-p name=value ...] [--png] [-v]
Prints one row per (dynamic, note) and averages. All artefacts go in out/fid/.
"""
import argparse, os, re, subprocess, sys, glob
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]

def midi_of(fn):
    m = re.match(r"Piano\.(\w+)\.([A-G]b?)(\d+)\.aiff", os.path.basename(fn))
    return (m.group(1), 12 * (int(m.group(3)) + 1) + NAMES.index(m.group(2))) if m else None

def run(job):
    dyn, midi, ref, vel, params, dur, png, verbose = job
    out = os.path.join(ROOT, "out", "fid"); os.makedirs(out, exist_ok=True)
    wav = os.path.join(out, f"{dyn}_{midi}.wav")
    cmd = [os.path.join(ROOT, "bin/render")] + sum((["-p", p] for p in params), []) + ["-o", wav, "note", str(midi), str(vel), str(dur), str(dur)]
    subprocess.run(cmd, stderr=subprocess.DEVNULL, check=True)
    res = subprocess.run([os.path.join(ROOT, "bin/analyze"), "compare", ref, wav, str(midi), "1" if verbose else "0"], capture_output=True, text=True)
    line = [l for l in res.stdout.splitlines() if l.startswith("RESULT")][-1]
    kv = dict(re.findall(r"(\w+)=(\S+)", line))
    if verbose: print(res.stdout)
    if png:
        subprocess.run([os.path.join(ROOT, "bin/analyze"), "spec2", ref, wav, os.path.join(out, f"{dyn}_{midi}.png"), str(min(dur, 10)), "10000", "40"], capture_output=True)
    return dyn, midi, vel, {k: float(v) for k, v in kv.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", default="")
    ap.add_argument("--dyn", default="pp,mf,ff")
    ap.add_argument("--vel", default="pp=36,mf=76,ff=108")
    ap.add_argument("--dur", type=float, default=10)
    ap.add_argument("-p", action="append", default=[])
    ap.add_argument("--png", action="store_true")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    vels = {k: int(v) for k, v in (x.split("=") for x in a.vel.split(","))}
    want = [int(x) for x in a.notes.split(",") if x]
    jobs = []
    for fn in sorted(glob.glob(os.path.join(ROOT, "refs/iowa/Piano.*.aiff"))):
        r = midi_of(fn)
        if not r or r[0] not in a.dyn.split(","): continue
        if want and r[1] not in want: continue
        jobs.append((r[0], r[1], fn, vels[r[0]], a.p, a.dur, a.png, a.v))
    jobs.sort(key=lambda j: (j[1], j[0]))
    rows = []
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        rows = list(ex.map(run, jobs))
    print(f"{'note':>4} {'dyn':>3} {'vel':>3} | {'score':>6} {'lvl':>5} {'early':>5} {'late':>5} {'beat':>5} {'Bdb':>4} {'f0c':>5} | {'band0':>5} {'band1':>5} {'band2':>5} | {'dRMS':>5} | {'Bref':>9} {'Bsyn':>9}")
    tot = {}
    for dyn, midi, vel, k in rows:
        print(f"{midi:4d} {dyn:>3} {vel:3d} | {k['score']:6.2f} {k['lvl']:5.1f} {k['early']:5.1f} {k['late']:5.1f} {k['beat']:5.1f} {k['Bdb']:4.1f} {k['f0c']:5.1f} | {k['b0']:5.1f} {k['b1']:5.1f} {k['b2']:5.1f} | {k['rmsdiff']:5.1f} | {k['Bref']:9.2e} {k['Bsyn']:9.2e}")
        for key, v in k.items(): tot.setdefault(key, []).append(v)
    if rows:
        m = {key: sum(v) / len(v) for key, v in tot.items()}
        print(f"MEAN: score {m['score']:.2f}  lvl {m['lvl']:.2f} early {m['early']:.2f} late {m['late']:.2f} beat {m['beat']:.2f} Bdb {m['Bdb']:.2f} band {m['b0']:.2f}/{m['b1']:.2f}/{m['b2']:.2f}  dRMS {m['rmsdiff']:+.2f} (abs {sum(abs(x) for x in tot['rmsdiff'])/len(rows):.2f})")

if __name__ == "__main__":
    main()
