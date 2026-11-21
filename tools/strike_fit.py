#!/usr/bin/env python3 -I
"""Estimate the hammer strike point a = x_h / L of each reference note from its partial amplitudes:
   A_n [dB] = c + s*n + 20 log10 |sin(n pi a)|   (smooth spectrum + strike-comb), grid search on a."""
import glob, math, os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
def midi_of(fn):
    m = re.match(r"Piano\.(\w+)\.([A-G]b?)(\d+)\.aiff", os.path.basename(fn))
    return (m.group(1), 12*(int(m.group(3))+1)+NAMES.index(m.group(2))) if m else None
def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT,"bin/analyze"),"partials",fn,str(midi),"60"],capture_output=True,text=True).stdout
    rows=[]
    for l in out.splitlines():
        f=l.split()
        if len(f)>=7 and f[0].isdigit() and f[1]!='---':
            n=int(f[0]); amp=float(f[3]); valid=float(f[7])
            if amp>-100 and valid>0.5: rows.append((n,amp))
    return rows
def fit(rows):
    if len(rows)<6: return None
    best=None
    for ai in range(80,520):
        a=ai*0.0005
        xs=[];ys=[]
        for n,amp in rows:
            s=abs(math.sin(n*math.pi*a)); comb=20*math.log10(max(s,0.05))
            xs.append((n,comb)); ys.append(amp)
        # least squares y = c + s*n + comb
        N=len(rows); sn=sum(n for n,_ in xs); snn=sum(n*n for n,_ in xs)
        r=[y-cb for (n,cb),y in zip(xs,ys)]
        sr=sum(r); snr=sum(n*ri for (n,_),ri in zip(xs,r))
        den=N*snn-sn*sn
        if abs(den)<1e-9: continue
        s_=(N*snr-sn*sr)/den; c=(sr-s_*sn)/N
        res=math.sqrt(sum((ri-(c+s_*n))**2 for (n,_),ri in zip(xs,r))/N)
        if best is None or res<best[0]: best=(res,a,s_)
    return best
if __name__=="__main__":
    dyns=sys.argv[1].split(",") if len(sys.argv)>1 else ["mf"]
    for fn in sorted(glob.glob(os.path.join(ROOT,"refs/iowa/Piano.*.aiff")), key=lambda f:(midi_of(f)[1] if midi_of(f) else 0)):
        r=midi_of(fn)
        if not r or r[0] not in dyns: continue
        rows=partials(fn,r[1]); b=fit(rows)
        if b: print(f"midi {r[1]:3d} {r[0]}  n_partials {len(rows):2d}  best a={b[1]:.4f} (1/a = {1/b[1]:5.2f})  resid {b[0]:4.1f} dB  spectral slope {b[2]:+.2f} dB/partial")
