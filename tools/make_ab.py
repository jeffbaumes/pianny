#!/usr/bin/env python3 -I
"""Write loudness-matched A/B listening pairs (recording vs synth, mono 16-bit) into out/ab/ :  make_ab.py [dyn.note ...]"""
import os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
def midi(n): m = re.match(r"([A-G]b?)(\d+)", n); return 12 * (int(m.group(2)) + 1) + NAMES.index(m.group(1))
VEL = {"pp": 32, "mf": 80, "ff": 112}
out = os.path.join(ROOT, "out", "ab"); os.makedirs(out, exist_ok=True)
def rms1(wav):
    t = subprocess.run([os.path.join(ROOT, "bin/analyze"), "info", wav], capture_output=True, text=True).stdout
    return float(re.search(r"rms\(1s after onset\) ([-\d.]+)", t).group(1)), float(re.search(r"onset ([\d.]+) s", t).group(1))
for spec in (sys.argv[1:] or ["mf.A3", "mf.C4", "pp.C4", "ff.C2", "mf.A4", "mf.C6"]):
    dyn, note = spec.split("."); m = midi(note)
    ref = os.path.join(ROOT, f"refs/iowa/Piano.{dyn}.{note}.aiff")
    rr, on = rms1(ref)
    subprocess.run([os.path.join(ROOT, "bin/analyze"), "trim", ref, os.path.join(out, f"{dyn}_{note}_recording.wav"), str(max(on - 0.05, 0)), str(on + 10)], check=True)
    tmp = os.path.join(out, "tmp.wav")
    subprocess.run([os.path.join(ROOT, "bin/render"), "-bits", "32", "-o", tmp, "note", str(m), str(VEL[dyn]), "10", "10"], stderr=subprocess.DEVNULL, check=True)
    rs, _ = rms1(tmp)
    gain = 10 ** ((rr - rs) / 20)
    final = os.path.join(out, f"{dyn}_{note}_synth.wav")
    subprocess.run([os.path.join(ROOT, "bin/render"), "-bits", "16", "-mono", "-p", f"out_gain={gain:.6g}", "-o", final, "note", str(m), str(VEL[dyn]), "10", "10"], stderr=subprocess.DEVNULL, check=True)
    print(f"{spec}: matched synth to recording (gain x{gain:.3g}) -> {final}")
os.remove(os.path.join(out, "tmp.wav")) if os.path.exists(os.path.join(out, "tmp.wav")) else None
