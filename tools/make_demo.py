#!/usr/bin/env python3 -I
"""Listening pairs: before / after, each pair scaled by one common gain.  "before" re-creates the earlier defaults with -p overrides
(out/prev_params.txt).  Writes out/demo/*.wav (24-bit, 44.1 kHz).
   make_demo.py"""
import os, subprocess
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "out", "demo"); os.makedirs(D, exist_ok=True)
OLD = [l.strip() for l in open(os.path.join(R, "out", "old_params.txt")) if l.strip()]
A = os.path.join(R, "bin/analyze")

def render(name, args, old=False):
    w = os.path.join(D, name + ".wav")
    subprocess.run([os.path.join(R, "bin/render"), "-bits", "24"] + (sum((["-p", p] for p in OLD), []) if old else []) + ["-o", w] + args,
                   stderr=subprocess.DEVNULL, check=True)
    return w

def score(name, text):
    p = os.path.join(D, name + ".txt"); open(p, "w").write(text); return p

def main():
    """this round: the action noises (key press / release, pedal) against the previous version (out/prev_params.txt)"""
    global OLD
    OLD = [l.strip() for l in open(os.path.join(R, "out", "prev_params.txt")) if l.strip()]
    pairs = []
    # 1. a phrase of single notes across the keyboard, mf, detached: key-bed thump, backcheck, key return, damper
    sc = score("keys", "".join(f"{0.5 * i:.2f} on {m} {v}\n{0.5 * i + 0.3:.2f} off {m}\n" for i, (m, v) in enumerate(
        [(48, 76), (55, 76), (60, 76), (64, 76), (67, 76), (72, 76), (76, 76), (79, 76), (84, 76), (88, 76), (91, 96), (96, 96)])) + "7 end\n")
    pairs.append([render(f"5_keys_{t}", [sc], o) for t, o in (("before", True), ("after", False))])
    # 2. the sustain pedal with a note before it for scale: note, pedal down (knock + strings ringing), pedal up
    sc = score("pedal", "0 on 60 76\n1.2 off 60\n2.5 ped sustain 1\n6.0 ped sustain 0\n7.5 end\n")
    pairs.append([render(f"6_note_then_pedal_{t}", [sc], o) for t, o in (("before", True), ("after", False))])
    # 3. pedalled chords
    pairs.append([render(f"7_chords_pedal_{t}", [os.path.join(R, "scores/chords_pedal.txt")], o) for t, o in (("before", True), ("after", False))])
    for pr in pairs: normalise(pr)
    print("\n".join(os.path.basename(f) for pr in pairs for f in pr))

def normalise(paths, peak_db=-3.0):
    """scale 24-bit PCM WAVs by ONE common gain so the loudest of them peaks at peak_db (levels stay comparable within the group)"""
    import wave
    data = {}
    for path in paths:
        w = wave.open(path); p = w.getparams(); raw = w.readframes(p.nframes); w.close()
        data[path] = (p, [int.from_bytes(raw[i:i + 3], "little", signed=True) for i in range(0, len(raw), 3)])
    full = 8388607; pk = max(1, max(max(abs(x) for x in v) for _, v in data.values())); g = full * 10 ** (peak_db / 20) / pk
    for path, (p, v) in data.items(): _write(path, p, [max(-full, min(full, int(round(x * g)))) for x in v])

def _write(path, p, v):
    import wave
    sw = 3
    data = b"".join(x.to_bytes(3, "little", signed=True) for x in v)
    w = wave.open(path, "wb"); w.setparams(p); w.writeframes(data); w.close()

main()
