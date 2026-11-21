#!/usr/bin/env python3 -I
"""Grid scan of felt stiffness scale / exponent shift against the aggregate dynamic-brightening statistics of the recordings."""
import json, math, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hammer_stats as H
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--speeds", default="0.5,2.0,4.5"); ap.add_argument("--ks", default="-1.5,-1.0,-0.5,0,0.5"); ap.add_argument("--ps", default="-0.5,0,0.5,1.0,1.5")
ap.add_argument("--notes", default="24,31,36,43,48,55,60,67,72,79,84,91,96"); ap.add_argument("-p", action="append", default=[])
a = ap.parse_args()
notes = [int(x) for x in a.notes.split(",")]; sp = [float(x) for x in a.speeds.split(",")]
cache = os.path.join(H.ROOT, "out", "hstat", "ref.json")
ref = {int(k): {d: {int(n): tuple(x) for n, x in p.items()} for d, p in dd.items()} for k, dd in json.load(open(cache)).items()}
rs, rstep = H.stats(ref, notes, lambda p: p[2] > 0.4)
pool = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
vels = {"pp": int(round(sp[0] / 0.1)) + 1, "mf": int(round(sp[1] / 0.1)) + 1, "ff": int(round(sp[2] / 0.1)) + 1}
rows = []
for lk in [float(x) for x in a.ks.split(",")]:
    for ps in [float(x) for x in a.ps.split(",")]:
        vp = ["vel_mode=1", "vel_min=0", "vel_max=12.6", "vel_gamma=1", "out_gain=3000", f"hammer_k_scale={10 ** lk:.5g}", f"hammer_p_shift={ps}"] + a.p
        res = list(pool.map(H.render, [(m, d, vels[d], vp) for m in notes for d in ("pp", "mf", "ff")]))
        syn = {m: {d: res[3 * i + j] for j, d in enumerate(("pp", "mf", "ff"))} for i, m in enumerate(notes)}
        ss, sstep = H.stats(syn, notes, lambda p: True)
        tot = 0; w = 0
        for b, (r1, r2, n) in rs.items():
            if n < 6: continue
            s = ss.get(b)
            e1 = (s[0] - r1) if s else 15; e2 = (s[1] - r2) if s else 8
            tot += n * (e1 * e1 + 0.5 * e2 * e2); w += n
        tot = math.sqrt(tot / max(w, 1))
        rows.append((tot, lk, ps, sstep, ss))
        print(f"K x{10 ** lk:6.3f} p{ps:+.2f}: rms {tot:5.2f}   anchor steps {sstep[0]:5.1f} {sstep[1]:5.1f}   mf-pp by bin " + " ".join(f"{ss[b][0]:5.1f}" if b in ss else "  n/a" for b in range(1, 7)), flush=True)
rows.sort(key=lambda r: r[0])
print("\nref   mf-pp by bin (60-120..1920-3840):", " ".join(f"{rs[b][0]:5.1f}" if b in rs else "  n/a" for b in range(1, 7)), "  ff-mf:", " ".join(f"{rs[b][1]:5.1f}" if b in rs else "  n/a" for b in range(1, 7)))
print("best:", rows[0][:3])
