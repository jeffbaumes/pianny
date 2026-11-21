#!/usr/bin/env python3 -I
"""Hammer calibration: for each reference (note, dynamic) find the hammer speed at which the synth reproduces the
measured spectral tilt (dB/partial, comb-corrected), then compare the level the synth produces at that speed.

  hammerfit.py [--notes 36,48,60,72] [-p k=v ...] [--speeds 0.3,0.6,1,1.5,2,3,4,6]
Speeds are applied through vel_min=0, vel_max=12.6, vel_gamma=1 (vel v -> 0.1*(v-1) m/s).
"""
import argparse, glob, math, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
def midi_of(fn):
    m = re.match(r"Piano\.(\w+)\.([A-G]b?)(\d+)\.aiff", os.path.basename(fn))
    return (m.group(1), 12*(int(m.group(3))+1)+NAMES.index(m.group(2))) if m else None

def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT,"bin/analyze"),"partials",fn,str(midi),"60"],capture_output=True,text=True).stdout
    rows=[]; hdr=out.splitlines()[0] if out else ""
    m=re.search(r"rms1s\s+(-?[\d.]+)",hdr); rms=float(m.group(1)) if m else float("nan")
    for l in out.splitlines():
        f=l.split()
        if len(f)>=8 and f[0].isdigit() and f[1]!='---':
            n=int(f[0]); fr=float(f[1]); amp=float(f[3]); valid=float(f[7])
            if amp>-100 and valid>0.4 and fr<6000: rows.append((n,amp))
    return rows, rms

def slope(rows, a):
    """least squares  A_n = c + s*n + comb(n,a)"""
    if len(rows)<5: return None
    xs=[(n, 20*math.log10(max(abs(math.sin(n*math.pi*a)),0.1))) for n,_ in rows]
    r=[amp-cb for (n,cb),(_,amp) in zip(xs,rows)]
    N=len(rows); sn=sum(n for n,_ in xs); snn=sum(n*n for n,_ in xs); sr=sum(r); snr=sum(n*ri for (n,_),ri in zip(xs,r))
    den=N*snn-sn*sn
    return (N*snr-sn*sr)/den if abs(den)>1e-9 else None

def synth(job):
    midi, v, params, d = job
    wav=os.path.join(d, f"h_{midi}_{v}.wav")
    subprocess.run([os.path.join(ROOT,"bin/render")]+sum((["-p",p] for p in params),[])+
                   ["-p","vel_mode=1","-p","vel_min=0","-p","vel_max=12.6","-p","vel_gamma=1","-p","os=1","-o",wav,"note",str(midi),str(v),"6","7"],stderr=subprocess.DEVNULL,check=True)
    return partials(wav, midi)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--notes",default="36,48,60,72,84"); ap.add_argument("-p",action="append",default=[])
    ap.add_argument("--speeds",default="0.3,0.5,0.8,1.2,1.8,2.6,3.6,5,7")
    a=ap.parse_args()
    notes=[int(x) for x in a.notes.split(",")]; speeds=[float(x) for x in a.speeds.split(",")]
    d=os.path.join(ROOT,"out","hammer"); os.makedirs(d,exist_ok=True)
    refs={}
    for fn in glob.glob(os.path.join(ROOT,"refs/iowa/Piano.*.aiff")):
        r=midi_of(fn)
        if r and r[1] in notes: refs[(r[1],r[0])]=partials(fn,r[1])
    jobs=[(m,int(round(v/0.1))+1,a.p,d) for m in notes for v in speeds]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex: res=list(ex.map(synth,jobs))
    syn={}
    for (m,vel,_,_),(rows,rms) in zip(jobs,res): syn[(m,round((vel-1)*0.1,2))]=(rows,rms)
    from math import isnan
    for m in notes:
        aval=0.12
        print(f"\n=== MIDI {m}   synth tilt/level vs hammer speed:")
        curve=[]
        for v in speeds:
            rows,rms=syn[(m,round(round(v/0.1)*0.1,2))]; s=slope(rows,aval); curve.append((v,s,rms))
            print(f"   v={v:4.1f} m/s  tilt {s if s is None else round(s,2)!s:>6} dB/partial  rms1s {rms:6.1f}")
        for dyn in ("pp","mf","ff"):
            if (m,dyn) not in refs: continue
            rrows,rrms=refs[(m,dyn)]; rs=slope(rrows,aval)
            # speed at which tilt matches (interpolate on monotone-ish curve)
            vm=None
            c=[(v,s,l) for v,s,l in curve if s is not None]
            for (v0,s0,l0),(v1,s1,l1) in zip(c,c[1:]):
                if (s0-rs)*(s1-rs)<=0 and s1!=s0:
                    u=(rs-s0)/(s1-s0); vm=(v0+u*(v1-v0), l0+u*(l1-l0)); break
            print(f"   ref {dyn}: tilt {rs if rs is None else round(rs,2)!s:>6}  rms1s {rrms:6.1f}  -> matching speed {('%.2f m/s (synth rms there %.1f dB, diff %+.1f)' % (vm[0], vm[1], vm[1]-rrms)) if vm else 'n/a'}")
main()
