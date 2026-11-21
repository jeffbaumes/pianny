#!/usr/bin/env python3 -I
"""Per-partial level change between dynamics (same note, same partial: soundboard structure cancels out).
   dyn_diff.py <midi> [synth speeds pp,mf,ff in m/s] [-p k=v ...]"""
import glob, math, os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}
def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT,"bin/analyze"),"partials",fn,str(midi),"50"],capture_output=True,text=True).stdout
    d={}
    for l in out.splitlines():
        f=l.split()
        if len(f)>=8 and f[0].isdigit() and f[1]!='---': d[int(f[0])]=(float(f[1]),float(f[3]),float(f[7]))
    return d
def main():
    midi=int(sys.argv[1]); args=sys.argv[2:]
    speeds=None; params=[]
    i=0
    while i<len(args):
        if args[i]=="-p": params.append(args[i+1]); i+=2
        else: speeds=[float(x) for x in args[i].split(",")]; i+=1
    ref={dy:partials(os.path.join(ROOT,f"refs/iowa/Piano.{dy}.{INV[midi]}.aiff"),midi) for dy in ("pp","mf","ff")}
    syn=None
    if speeds:
        syn={}
        for dy,v in zip(("pp","mf","ff"),speeds):
            wav=os.path.join(ROOT,"out",f"dd_{midi}_{dy}.wav")
            subprocess.run([os.path.join(ROOT,"bin/render")]+sum((["-p",p] for p in params),[])+["-p","vel_mode=1","-p","vel_min=0","-p","vel_max=12.6","-p","vel_gamma=1","-p","os=1","-o",wav,"note",str(midi),str(int(round(v/0.1))+1),"6","7"],stderr=subprocess.DEVNULL,check=True)
            syn[dy]=partials(wav,midi)
    print(f"note {midi} ({INV[midi]}): level change per partial, dB   (mf-pp | ff-mf)" + ("   ref  vs  synth" if syn else ""))
    for n in range(1,26):
        if all(n in ref[d] and ref[d][n][1]>-95 and ref[d][n][2]>0.5 for d in ref):
            f=ref["mf"][n][0]
            r1=ref["mf"][n][1]-ref["pp"][n][1]; r2=ref["ff"][n][1]-ref["mf"][n][1]
            line=f"  n={n:2d} f={f:6.0f}   ref {r1:6.1f} {r2:6.1f}"
            if syn and all(n in syn[d] for d in syn):
                s1=syn["mf"][n][1]-syn["pp"][n][1]; s2=syn["ff"][n][1]-syn["mf"][n][1]
                line+=f"   synth {s1:6.1f} {s2:6.1f}"
            print(line)
main()
