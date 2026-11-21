#!/usr/bin/env python3 -I
"""Sub-fundamental ("thump") energy relative to tonal energy in the first 80 ms after the strike, recording vs synth.
Sub bands: octave bands whose upper edge is below 0.85 f0; tonal bands: lower edge >= 0.7 f0.  Pre-onset floor subtracted (power)."""
import math, os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]; INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
VEL = {"pp": 32, "mf": 80, "ff": 112}
def bands(path):
    out = subprocess.run([os.path.join(ROOT,"bin/analyze"),"onset",path],capture_output=True,text=True).stdout.splitlines()
    rows = [list(map(float,l.split()[-9:])) for l in out[1:6]]
    return rows
def ratio(rows, f0):
    sub = [b for b in range(9) if 31.25*2**b*1.4142 < 0.85*f0]; ton = [b for b in range(9) if 31.25*2**b/1.4142 >= 0.7*f0 and b < 8]
    if not sub or not ton: return None
    pw = lambda r, bs: sum(10**(r[b]/10) for b in bs)
    pre = pw(rows[0], sub)
    sig = (pw(rows[1], sub) + pw(rows[2], sub)) / 2          # 0-30 and 30-80 ms
    excess = max(sig - pre, 1e-30) if sig > 1.3 * pre else None
    tonal = (pw(rows[1], ton) + pw(rows[2], ton)) / 2
    return (10*math.log10(excess/tonal) if excess else float("-inf")), 10*math.log10(sig/tonal)
res = {}
for m in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "60,64,67,72,76,79,84,88").split(",")]:
    f0 = 440*2**((m-69)/12)
    for dyn in ("pp","mf","ff"):
        ref = os.path.join(ROOT, f"refs/iowa/Piano.{dyn}.{INV[m]}.aiff")
        a = ratio(bands(ref), f0)
        subprocess.run([os.path.join(ROOT,"bin/render"),"-bits","32","-p","sym_enable=0"]+sys.argv[2:]+["-o","/tmp/ts_"+str(m)+dyn+".wav","note",str(m),str(VEL[dyn]),"2","3"],stderr=subprocess.DEVNULL,check=True)
        b = ratio(bands("/tmp/ts_"+str(m)+dyn+".wav"), f0)
        f = lambda r: "   n/a" if r is None else f"{r[0]:6.1f} (tot {r[1]:6.1f})"
        print(f"midi {m:3d} {dyn}: sub/tonal dB  ref excess {f(a)}   synth excess {f(b)}")
