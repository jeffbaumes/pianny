#!/usr/bin/env python3 -I
"""Listening panel for calibrating the action noises by ear: groups of variants, each group scaled by ONE gain so loudness compares
directly within a group.  Writes out/listen/<group>_<variant>.wav and out/listen/README.txt.
   listen_panel.py [group prefixes, e.g. E]"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
R = V.ROOT
D = os.path.join(R, "out", "listen"); os.makedirs(D, exist_ok=True)
H = open(os.path.join(R, "src/piano.h")).read()
def hp(name): return float(re.search(rf"X\({name},\s*([-0-9.e]+)\)", H).group(1))
VD, _ = V.read()

def mech_gain(db):          # all action noises louder / quieter by db (the common octave-band table)
    return [f"mech_db{b}={VD[f'mech_db{b}'] + db:.2f}" for b in range(9)]
def pedal_gain(db):
    return [f"mech_pedal_down_db={hp('mech_pedal_down_db') + db:.1f}", f"mech_pedal_up_db={hp('mech_pedal_up_db') + db:.1f}"]

def score(name, text):
    p = os.path.join(D, name + ".txt"); open(p, "w").write(text); return p

def render(name, sc, params):
    w = os.path.join(D, name + ".wav")
    subprocess.run([os.path.join(R, "bin/render"), "-bits", "24"] + sum((["-p", p] for p in params), []) + ["-o", w, sc], stderr=subprocess.DEVNULL, check=True)
    return w

def normalise(paths, peak_db=-3.0):
    import wave
    data = {}
    for path in paths:
        w = wave.open(path); p = w.getparams(); raw = w.readframes(p.nframes); w.close()
        data[path] = (p, [int.from_bytes(raw[i:i + 3], "little", signed=True) for i in range(0, len(raw), 3)])
    full = 8388607; pk = max(1, max(max(abs(x) for x in v) for _, v in data.values())); g = full * 10 ** (peak_db / 20) / pk
    for path, (p, v) in data.items():
        w = wave.open(path, "wb"); w.setparams(p); w.writeframes(b"".join(max(-full, min(full, int(round(x * g)))).to_bytes(3, "little", signed=True) for x in v)); w.close()

def main():
    keys = score("keys", "".join(f"{0.45 * i:.2f} on {m} {v}\n{0.45 * i + 0.22:.2f} off {m}\n" for i, (m, v) in enumerate(
        [(48, 80), (55, 80), (60, 80), (64, 80), (67, 80), (72, 80), (76, 90), (79, 90), (84, 90), (88, 100), (91, 100), (96, 100)])) + "6.5 end\n")
    pedal = score("pedal", "0 on 60 76\n1.0 off 60\n2.2 ped sustain 1\n5.2 ped sustain 0\n6.6 end\n")
    pedal_only = score("pedal_only", "0.5 ped sustain 1\n3.5 ped sustain 0\n5.0 end\n")
    old = [l.strip() for l in open(os.path.join(R, "out", "prev_params.txt")) if l.strip()] + ["mech_felt_key=0", "mech_felt_damper=0", "mech_felt_pedal=0"]
    groups = {
        "A_click": [("previous", keys, old), ("now", keys, [])],
        "B_key_noise_level": [("off", keys, ["mech_enable=0"])] + [(f"{d:+d}dB" if d else "now", keys, mech_gain(d)) for d in (-12, -6, 0, 6, 12)],
        "C_felt_softness": [(f"{ms}ms", keys, [f"mech_felt_key={ms / 1000}", "mech_felt_damper=" + str(max(ms, 4) * 2.5 / 1000)] + mech_gain(6)) for ms in (1, 2, 4, 8)],
        "D_pedal_level": [(f"{d:+d}dB" if d else "now", pedal, pedal_gain(d)) for d in (-10, 0, 10)] + [("no_pedal_noise", pedal, pedal_gain(-80))],
        "E_pedal_only": [(f"{d:+d}dB" if d else "now", pedal_only, pedal_gain(d)) for d in (-10, 0, 10, 20)] + [("no_pedal_noise", pedal_only, pedal_gain(-80))],
    }
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    if only: groups = {g: v for g, v in groups.items() if any(g.startswith(o) for o in only)}
    for g, vs in groups.items():
        normalise([render(f"{g}_{n}", sc, p) for n, sc, p in vs])
    open(os.path.join(D, "README.txt"), "w").write(__doc__ + """
A_click            the previous version (instant, wood-like knocks) against now (felt contacts)
B_key_noise_level  detached notes C3..C7; all key / release noises off, 12 and 6 dB quieter than now, now, 6 and 12 dB louder
C_felt_softness    the same phrase with the key felt's contact time 1, 2, 4 (now) and 8 ms (noise 6 dB above now so it is easy to hear)
D_pedal_level      a C4, then the sustain pedal down at 2.2 s and up at 5.2 s: pedal knock 10 dB quieter, now, 10 dB louder, none
E_pedal_only       the sustain pedal alone, down at 0.5 s and up at 3.5 s (knock, the strings' ring, the dampers falling): -10, now, +10, +20 dB, none
""")
    print("\n".join(sorted(f for f in os.listdir(D) if f.endswith(".wav"))))

main()
