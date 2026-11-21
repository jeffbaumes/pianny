#!/usr/bin/env python3
"""Report hammer contact peak force / duration from `render -trace` output."""
import subprocess, sys
for note, vel in [(36,80),(60,30),(60,80),(60,127),(84,80),(96,80)]:
    subprocess.run(["bin/render","-trace","out/h.txt","-o","out/t.wav","note",str(note),str(vel),"0.3","0.5"],stderr=subprocess.DEVNULL,check=True)
    rows=[tuple(map(float,l.split())) for l in open("out/h.txt")]
    t=[r[0] for r in rows]; F=[r[1] for r in rows]
    pk=max(F); i=F.index(pk); nz=[ti for ti,f in zip(t,F) if f>0.01*pk]
    print(f"note {note:3d} vel {vel:3d}: peak force {pk:7.1f} N at {t[i]*1e3:5.2f} ms | contact {1e3*(max(nz)-min(nz)):5.2f} ms | v0 {rows[0][3]:.2f} m/s -> exit {rows[-1][3]:+.2f} m/s")
