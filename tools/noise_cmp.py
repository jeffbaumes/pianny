#!/usr/bin/env python3 -I
"""Action noise inside a note, recordings vs synth ("listening" for the key thump where the strings are not).

For a key press: the energy between the partial lines (`analyze ntex`), per octave band, in the first 50 ms, relative to the partials in
the same window.  For a key release: the same 40-120 ms after the key is let go, relative to the partials in the first 40 ms after it.
Ratios inside one recording, so the sample libraries' level normalisation cancels.  The synth is shown with and without its action
noise (the second line is the estimator's floor from the tone itself).
   noise_cmp.py press [notes] [vel]       e.g. press 60,72,84 76
   noise_cmp.py release [notes]
References: refs/iowa (fetch_refs.sh), refs/maestro and refs/salamander (fetch_noise_refs.sh)."""
import math, os, subprocess, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(R, "bin/analyze")
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
SAL = {48: "C3", 51: "D#3", 54: "F#3", 57: "A3", 60: "C4", 63: "D#4", 66: "F#4", 69: "A4", 72: "C5", 75: "D#5", 78: "F#5", 81: "A5", 84: "C6"}
HDR = "125   250   500    1k    2k    4k    8k   16k |  total"

def ntex(f, m, t0=-1, edges="0,0.05,0.2,1,3"):
    o = subprocess.run([A, "ntex", f, str(m), str(t0), edges], capture_output=True, text=True).stdout.splitlines()
    rd = lambda tag: {int(l.split()[1]): [float(x) for x in l.split()[2:]] for l in o if l.startswith(tag)}
    return rd("RES"), rd("TON")

def ptot(v): return 10 * math.log10(sum(10 ** (x / 10) for x in v))

def render(m, vel, hold, total, extra, tag):
    w = os.path.join("/tmp", f"ncmp_{tag}_{m}.wav")
    subprocess.run([os.path.join(R, "bin/render"), "-bits", "32", "-p", "sym_enable=0"] + sum((["-p", p] for p in extra), []) +
                   ["-o", w, "note", str(m), str(vel), str(hold), str(total)], stderr=subprocess.DEVNULL, check=True)
    return w

def press(notes, vel):
    print("key press: non-partial energy in the first 50 ms, dB re the partial energy in the same window\n                    " + HDR)
    for m in notes:
        nm = f"{NAMES[m % 12]}{m // 12 - 1}"
        src = [(f"iowa {d}", f"{R}/refs/iowa/Piano.{d}.{nm}.aiff") for d in ("pp", "mf", "ff")]
        src += [(f"maestro {d}", f"{R}/refs/maestro/mcg_{d}_{m:03d}.wav") for d in ("mf", "f")]
        src += [(f"salamander v{v}", f"{R}/refs/salamander/{nm}v{v}.wav") for v in (4, 8, 12, 16)]
        src += [(f"SYNTH vel {vel}", render(m, vel, 2, 3, [], "on")), ("synth, no noise", render(m, vel, 2, 3, ["mech_enable=0"], "off"))]
        print(nm)
        for lab, f in src:
            if not os.path.exists(f): continue
            Rs, T = ntex(f, m); tt = ptot(T[0])
            print(f"  {lab:17s}", " ".join(f"{x - tt:5.0f}" for x in Rs[0]), f"| {ptot(Rs[0]) - tt:6.1f}")

def release(notes):
    E = "0,0.04,0.12,0.3,0.6"
    print("key release: non-partial energy 40-120 ms after release, dB re the partials in the first 40 ms after it\n                    " + HDR)
    for m in notes:
        src = [(f"salamander {l}", f"{R}/refs/salamander/harm{l}{SAL[m]}.wav", 0.0) for l in ("L", "S") if m in SAL]
        src += [(f"maestro {d}", f"{R}/refs/maestro/mcr_{d}_{m:03d}.wav", 0.0) for d in ("mf", "f")]
        src += [("SYNTH held 4 s", render(m, 76, 4, 5, [], "ron"), 4.0), ("synth, no noise", render(m, 76, 4, 5, ["mech_enable=0"], "roff"), 4.0)]
        print(f"{NAMES[m % 12]}{m // 12 - 1}")
        for lab, f, t0 in src:
            if not os.path.exists(f): continue
            Rs, T = ntex(f, m, t0, E); tt = ptot(T[0])
            print(f"  {lab:17s}", " ".join(f"{x - tt:5.0f}" for x in Rs[1]), f"| {ptot(Rs[1]) - tt:6.1f}")

if __name__ == "__main__":
    a = sys.argv[1:] or ["press"]
    notes = [int(x) for x in (a[1] if len(a) > 1 else "60,72,84").split(",")]
    press(notes, int(a[2]) if len(a) > 2 else 76) if a[0] == "press" else release(notes)
