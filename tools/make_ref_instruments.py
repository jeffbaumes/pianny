#!/usr/bin/env python3 -I
"""Reference recordings as piano_kbd instruments, played exactly as recorded (live/sampler.c "#!exact" manifests):

  refs/sf/iowa-target/      the Iowa Steinway notes the model's timbre is fitted to (pp / mf / ff by velocity; A, C, E, G of every octave)
  refs/sf/sal-release/      Salamander's release recordings harmV3 / harmS / harmL (soft to loud) (what the strings do after the key is let go; the
                            release fits compare against these), A0 .. C6 every minor third
  refs/sf/maestro-release/  Maestro's release recordings mcr_mp / mf / f / ff (8 notes)

Each file sounds only on its own key, from where it starts sounding to its end; keys without a recording are silent.  One gain per set:
the release sets get the gain the app gives the same library's notes (so a release sits at its recorded level relative to the notes,
assuming one recording chain), Iowa is set so its mf C4 matches the model's C4 at velocity 80 (MODEL_C4_RMS_DB in live/piano_kbd.c).
Needs tools/fetch_refs.sh, tools/fetch_noise_refs.sh and tools/fetch_soundfonts.py (salamander, maestro) first.   make_ref_instruments.py
"""
import math, os, re, subprocess
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(R, "bin/analyze")
MODEL_C4_RMS_DB = -32.5
NAMES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}

def midi(name):
    m = re.fullmatch(r"([A-G][#b]?)(-?\d)", name); return 12 * (int(m.group(2)) + 1) + NAMES[m.group(1)]

def rms1s(path):
    """mean-square level over the first second of the file (as live/sampler.c measures its level reference), dB re full scale"""
    out = subprocess.run([A, "slices", path, "0,1", "0"], capture_output=True, text=True).stdout.splitlines()
    return float(out[-1].split()[-1])

def note_norm_db(dir_, note=60, vel=80):
    """the gain (dB) the app gives a library's notes: C4 at velocity 80 over its first second -> MODEL_C4_RMS_DB"""
    for l in open(os.path.join(dir_, "manifest.txt")):
        f = l.split()
        if l.startswith("#") or len(f) < 8: continue
        lo, hi, lv, hv, g = int(f[1]), int(f[2]), int(f[4]), int(f[5]), float(f[6])
        if lo <= note <= hi and lv <= vel <= hv:
            return MODEL_C4_RMS_DB - (rms1s(os.path.join(dir_, f[0])) + g + 20 * math.log10((vel / (0.5 * (lv + hv))) ** 0.8))
    raise SystemExit(f"no C4 region in {dir_}")

def write(name, title, norm_db, rows):
    d = os.path.join(R, "refs", "sf", name); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "manifest.txt"), "w") as f:
        f.write(f"# {title}\n#!exact\n#!norm_db {norm_db:.2f}\n")
        for file, m, lv, hv in sorted(rows, key=lambda r: (r[1], r[2])): f.write(f"{file} {m} {m} {m} {lv} {hv} 0 0\n")
    print(f"{name}: {len(rows)} recordings, gain {norm_db:+.1f} dB")

# Iowa: Piano.<dyn>.<note>.aiff
VI = {"pp": (1, 50), "mf": (51, 90), "ff": (91, 127)}
rows = []
for fn in os.listdir(os.path.join(R, "refs/iowa")):
    m = re.fullmatch(r"Piano\.(pp|mf|ff)\.([A-G][b#]?\d)\.aiff", fn)
    if m: rows.append(("../../iowa/" + fn, midi(m.group(2)), *VI[m.group(1)]))
write("iowa-target", "Iowa MIS Steinway - the recordings the model is fitted to, as recorded", MODEL_C4_RMS_DB - rms1s(os.path.join(R, "refs/iowa/Piano.mf.C4.aiff")), rows)

# Salamander releases: harm{S,V3,L}<note>.wav
VS = {"V3": (1, 50), "S": (51, 90), "L": (91, 127)}   # by level: harmV3 is the softest (C4 ~-78 dB), then harmS (~-57), harmL (~-49)
rows = []
for fn in os.listdir(os.path.join(R, "refs/salamander")):
    m = re.fullmatch(r"harm(S|V3|L)([A-G]#?\d)\.wav", fn)
    if m: rows.append(("../../salamander/" + fn, midi(m.group(2)), *VS[m.group(1)]))
write("sal-release", "Salamander Grand V3 - release recordings (strings after the key is let go), as recorded", note_norm_db(os.path.join(R, "refs/sf/salamander")), rows)

# Maestro releases: mcr_<dyn>_<midi>.wav
VM = {"mp": (1, 45), "mf": (46, 80), "f": (81, 110), "ff": (111, 127)}
rows = []
for fn in os.listdir(os.path.join(R, "refs/maestro")):
    m = re.fullmatch(r"mcr_(mp|mf|f|ff)_(\d{3})\.wav", fn)
    if m: rows.append(("../../maestro/" + fn, int(m.group(2)), *VM[m.group(1)]))
write("maestro-release", "Maestro Concert Grand - release recordings, as recorded", note_norm_db(os.path.join(R, "refs/sf/maestro")), rows)
