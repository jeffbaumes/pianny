#!/usr/bin/env python3 -I
"""Fold the per-register felt fits (out/hopt_<A..G>.log from tools/hammer_all.sh) into src/voicing.def.
The fits are corrections to the physical base tables (felt stiffness K and exponent p after Chaigne & Askenfelt), smoothed with a
3-point filter across registers; a register without usable targets (G) inherits its neighbour.  Speeds are fixed priors."""
import math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
NODES = [28, 39, 52, 64, 76, 88, 102]

def interp(xs, ys, x):
    if x <= xs[0]: return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]: u = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] + u * (ys[i] - ys[i - 1])
    return ys[-1]

raw_k, raw_p = [], []
for tag in "ABCDEFG":
    fn = os.path.join(V.ROOT, "out", f"hopt_{tag}.log")
    m = re.search(r"BEST notes ([\d,]+): rms ([\d.]+) dB\s+hammer_k_scale x([\d.]+)\s+hammer_p_shift ([-+\d.]+)", open(fn).read()) if os.path.exists(fn) else None
    if m and 0.05 < float(m.group(2)) < 9.0: raw_k.append(math.log10(float(m.group(3)))); raw_p.append(float(m.group(4)))
    else: raw_k.append(raw_k[-1] if raw_k else 0.0); raw_p.append(raw_p[-1] if raw_p else 0.0)
def smooth(v): return [0.75 * v[0] + 0.25 * v[1]] + [0.25 * v[i - 1] + 0.5 * v[i] + 0.25 * v[i + 1] for i in range(1, len(v) - 1)] + [0.75 * v[-1] + 0.25 * v[-2]]
sk, sp = smooth(raw_k), smooth(raw_p)
upd = {}
for i, m in enumerate(NODES):
    upd[f"hk{i}"] = round(interp([21, 36, 60, 96, 108], [8.3, 8.6, 9.65, 10.0, 10.3], m) + sk[i], 4)
    upd[f"hp{i}"] = round(max(1.8, interp([21, 36, 60, 96, 108], [3.0, 3.0, 2.5, 2.3, 2.2], m) + sp[i]), 4)
    upd[f"spd_pp{i}"], upd[f"spd_mf{i}"], upd[f"spd_ff{i}"] = 0.5, 2.0, 4.5
print("register nodes MIDI", NODES); print("logK offsets", [round(x, 2) for x in sk]); print("p offsets", [round(x, 2) for x in sp])
if "--write" in sys.argv: V.write(upd); print("wrote src/voicing.def")
