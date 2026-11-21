#!/usr/bin/env python3 -I
"""Fit the level of the sustain pedal's own sound (a soft noise burst: mech_pedal_down_db / mech_pedal_up_db, shape mech_pnoise_*) to the
Maestro Concert Grand recordings of the pedal going down / coming up (tools/fetch_noise_refs.sh), and report what follows it.

The recordings only fix the *shape* of each noise and its level relative to a note recorded the same way: down and up are placed
relative to a mezzo-forte C4 (first 100 ms, all bands) as in the recordings (pedal down ~19 dB below the note, up a further ~15 dB).
The fit isolates the knock (no damper lift-off, no strings); the ring is reported with the full model.
   pedal_fit.py [iterations] [--write] [-p k=v ...]"""
import os, re, subprocess, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(R, "bin/analyze")
OUT = os.path.join(R, "out", "pedal"); os.makedirs(OUT, exist_ok=True)
SLICES = "-0.02,0.1,0.3,1,2,3.5"
# The libraries' noise samples are recorded much hotter than they are meant to be heard: both play them by default about 20 dB below the
# recorded level relative to the notes (Maestro: pedal-noise control at 10 %; Salamander: volume -20 dB).  Knocks are fitted that much lower;
# the ring after the pedal is compared with the recording's own ring, which is real string sound (its ratio to the note stands).
LIB_DB = -20.0

def slices(path, t0=None, sl=SLICES):
    o = subprocess.run([A, "slices", path, sl] + ([f"{t0}"] if t0 is not None else []), capture_output=True, text=True).stdout.splitlines()
    return [list(map(float, l.split()[-11:])) for l in o[1:]]

def render(name, score, params):
    sc = os.path.join(OUT, name + ".txt"); open(sc, "w").write(score)
    w = os.path.join(OUT, name + ".wav")
    subprocess.run([os.path.join(R, "bin/render"), "-bits", "32"] + sum((["-p", p] for p in params), []) + ["-o", w, sc], stderr=subprocess.DEVNULL, check=True)
    return w

def main():
    args = sys.argv[1:]; iters = int(args[0]) if args and args[0].isdigit() else 3
    extra = [args[i + 1] for i in range(len(args)) if args[i] == "-p"]
    ref = {k: [slices(os.path.join(R, f"refs/maestro/{f}_{d}.wav"))[0] for d in ("mf", "f")] for k, f in (("down", "e_sp"), ("up", "e_spr"))}
    ref = {k: [0.5 * (a + b) for a, b in zip(*v)] for k, v in ref.items()}
    note_ref = slices(os.path.join(R, "refs/maestro/mcg_mf_060.wav"), sl="0,0.1")[0][10]
    w = render("note", "0 on 60 76\n2 off 60\n2.5 end\n", extra); note_syn = slices(w, 0.0, "0,0.1")[0][10]
    print(f"recording: pedal down {ref['down'][10] - note_ref:+.1f} dB, up {ref['up'][10] - note_ref:+.1f} dB re a mf C4 (first 100 ms); target {LIB_DB:+.0f} dB below that")
    for k in ref: ref[k] = [v + LIB_DB for v in ref[k]]
    p = open(os.path.join(R, "src/piano.h")).read()
    lvl = {k: float(re.search(rf"X\(mech_pedal_{k}_db, ([-0-9.e]+)\)", p).group(1)) for k in ("down", "up")}
    iso = extra + ["sym_enable=0", "damper_force=0"]     # the pedal's own sound, without any strings
    for it in range(iters + 1):
        prm = iso + [f"mech_pedal_{k}_db={lvl[k]:.2f}" for k in lvl]
        w = render("knock", "0.5 ped sustain 1\n3.0 ped sustain 0\n4 end\n", prm)
        syn = {"down": slices(w, 0.5)[0], "up": slices(w, 3.0)[0]}
        for k in ("down", "up"):
            tgt = [note_syn + (ref[k][10] - note_ref) + (ref[k][b] - ref[k][10]) for b in range(9)]
            d = [syn[k][b] - tgt[b] for b in range(9)]
            print(f"  iteration {it} {k:4s}: synth - target per band 31 Hz .. 8 kHz (dB):", " ".join(f"{x:+5.1f}" for x in d), f"  all {syn[k][10] - (note_syn + ref[k][10] - note_ref):+.1f}")
            if it < iters: lvl[k] -= syn[k][10] - (note_syn + ref[k][10] - note_ref)     # match the total level; the shape is the burst's filter
    print("mech_pedal_down_db %.1f  mech_pedal_up_db %.1f" % (lvl["down"], lvl["up"]))
    if "--write" in args:
        for k in lvl: p = re.sub(rf"X\(mech_pedal_{k}_db, [-0-9.e]+\)", f"X(mech_pedal_{k}_db, {lvl[k]:.1f})", p)
        open(os.path.join(R, "src/piano.h"), "w").write(p); subprocess.run(["make", "-C", R], capture_output=True); print("wrote src/piano.h")
    # the ring after the pedal goes down, full model, relative to the knock
    w = render("ring", "0.5 ped sustain 1\n4.5 ped sustain 0\n6 end\n", extra)
    s = slices(w, 0.5)
    print("ring after the pedal goes down, dB re a mf C4 (first 100 ms):  bands 63 125 250 500 1k 2k  all")
    for name, rows, nl in (("recording", [slices(os.path.join(R, f"refs/maestro/e_sp_{d}.wav")) for d in ("mf", "f")], note_ref), ("synth", [s], note_syn)):
        for si, lab in ((3, "1-2 s"), (4, "2-3.5 s")):
            v = [sum(r[si][b] for r in rows) / len(rows) - nl for b in (1, 2, 3, 4, 5, 6, 10)]
            print(f"  {name:9s} {lab:8s}" + " ".join(f"{x:6.1f}" for x in v))

main()
