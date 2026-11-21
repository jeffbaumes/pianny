#!/usr/bin/env python3 -I
"""Fit felt stiffness (log10 K scale), felt exponent shift, and the three hammer speeds of the pp/mf/ff recordings for one
register, by matching per-partial level CHANGES between dynamics (soundboard structure cancels).
   hammer_opt.py --notes 60,64,67 [--iters 120] [-p k=v ...]
"""
import argparse, glob, math, os, re, subprocess, random
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"]
INV = {12*(o+1)+i: f"{NAMES[i]}{o}" for o in range(9) for i in range(12)}

def partials(fn, midi):
    out = subprocess.run([os.path.join(ROOT,"bin/analyze"),"partials",fn,str(midi),"60"],capture_output=True,text=True).stdout
    d={}
    for l in out.splitlines():
        f=l.split()
        if len(f)>=8 and f[0].isdigit() and f[1]!='---': d[int(f[0])]=(float(f[1]),float(f[3]),float(f[7]))
    return d

def render(args):
    midi, v, params, tag = args
    wav=os.path.join(ROOT,"out","hopt",f"{tag}_{midi}_{v:.3f}.wav")
    subprocess.run([os.path.join(ROOT,os.environ.get("RENDER","bin/render"))]+sum((["-p",p] for p in params),[])+
        ["-p","vel_mode=1","-p","vel_min=0","-p","vel_max=12.6","-p","vel_gamma=1","-p","os=1","-p","sym_enable=0","-p","plate_fmax=5000","-o",wav,"note",str(midi),str(int(round(v/0.1))+1),"2.5","3"],stderr=subprocess.DEVNULL,check=True)
    return partials(wav,midi)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--notes",required=True); ap.add_argument("--iters",type=int,default=100)
    ap.add_argument("-p",action="append",default=[]); ap.add_argument("--tag",default="r"); ap.add_argument("--x0",default="")
    a=ap.parse_args()
    os.makedirs(os.path.join(ROOT,"out","hopt"),exist_ok=True)
    notes=[int(x) for x in a.notes.split(",")]
    ref={m:{dy:partials(os.path.join(ROOT,f"refs/iowa/Piano.{dy}.{INV[m]}.aiff"),m) for dy in ("pp","mf","ff")} for m in notes}
    # per note: list of (n, f, d1, d2) from references
    targets={}
    for m in notes:
        t=[]
        for n,(f,amp,valid) in ref[m]["mf"].items():
            if f>3500 or n>24: continue
            if all(n in ref[m][d] and ref[m][d][n][1]>-92 and ref[m][d][n][2]>0.4 for d in ("pp","mf","ff")):
                t.append((n,f,ref[m]["mf"][n][1]-ref[m]["pp"][n][1],ref[m]["ff"][n][1]-ref[m]["mf"][n][1]))
        targets[m]=t
    pool=ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
    def cost(x, verbose=False):
        lk,ps,lvp,lvm,lvf=x
        pen=0
        for v,(lo,hi) in ((lvp,(-2.3,1.0)),(lvm,(-1.2,2.0)),(lvf,(-0.5,2.6)),(ps,(-1.2,2.0)),(lk,(-1.8,1.8))):
            if v<lo: pen+=100*(lo-v)**2
            if v>hi: pen+=100*(v-hi)**2
        if lvp>lvm: pen+=100*(lvp-lvm)**2
        if lvm>lvf: pen+=100*(lvm-lvf)**2
        params=a.p+[f"hammer_k_scale={10**lk:.5g}",f"hammer_p_shift={ps:.4f}"]
        jobs=[(m,math.exp(l),params,a.tag) for m in notes for l in (lvp,lvm,lvf)]
        res=list(pool.map(render,jobs))
        tot=0;cnt=0;detail=[]
        for i,m in enumerate(notes):
            sp,sm,sf=res[3*i:3*i+3]
            for n,f,d1,d2 in targets[m]:
                if n in sp and n in sm and n in sf:
                    s1=sm[n][1]-sp[n][1]; s2=sf[n][1]-sm[n][1]
                    e1=max(-30,min(30,s1-d1)); e2=max(-30,min(30,s2-d2))
                    tot+=e1*e1+e2*e2; cnt+=2
                    if verbose: detail.append((m,n,f,d1,s1,d2,s2))
        if verbose:
            for m,n,f,d1,s1,d2,s2 in detail: print(f"   note {m} n={n:2d} f={f:6.0f}  mf-pp ref {d1:5.1f} syn {s1:5.1f} | ff-mf ref {d2:5.1f} syn {s2:5.1f}")
        return (tot/max(cnt,1))+pen
    # Nelder-Mead from several starting points
    def nelder_mead(x0, iters):
        steps=[0.5,0.4,0.5,0.4,0.4]
        simplex=[x0]+[[x0[j]+(steps[j] if j==i else 0) for j in range(5)] for i in range(5)]
        f=[cost(s) for s in simplex]
        for it in range(iters):
            order=sorted(range(6),key=lambda i:f[i]); simplex=[simplex[i] for i in order]; f=[f[i] for i in order]
            c=[sum(simplex[i][j] for i in range(5))/5 for j in range(5)]
            xr=[c[j]+(c[j]-simplex[5][j]) for j in range(5)]; fr=cost(xr)
            if fr<f[0]:
                xe=[c[j]+2*(c[j]-simplex[5][j]) for j in range(5)]; fe=cost(xe)
                simplex[5],f[5]=(xe,fe) if fe<fr else (xr,fr)
            elif fr<f[4]: simplex[5],f[5]=xr,fr
            else:
                xc=[c[j]+0.5*(simplex[5][j]-c[j]) for j in range(5)]; fc=cost(xc)
                if fc<f[5]: simplex[5],f[5]=xc,fc
                else:
                    for i in range(1,6): simplex[i]=[simplex[0][j]+0.5*(simplex[i][j]-simplex[0][j]) for j in range(5)]; f[i]=cost(simplex[i])
        k=min(range(6),key=lambda i:f[i]); return f[k], simplex[k]
    lg=math.log
    starts=[[float(v) for v in a.x0.split(",")]] if a.x0 else [[0.0,0.0,lg(0.5),lg(1.5),lg(3.5)],[-0.5,-0.8,lg(0.5),lg(2.5),lg(5)],[0.8,-0.4,lg(0.4),lg(1.2),lg(4)],[0.3,0.5,lg(0.3),lg(2),lg(4)]]
    best=None
    for si,x0 in enumerate(starts):
        fb,xb=nelder_mead(x0, a.iters)
        print(f"start {si}: rms {math.sqrt(fb):.2f} dB  K x{10**xb[0]:.2f} p{xb[1]:+.2f}  v {math.exp(xb[2]):.2f} {math.exp(xb[3]):.2f} {math.exp(xb[4]):.2f}",flush=True)
        if best is None or fb<best[0]: best=(fb,xb)
    f=[best[0]]; simplex=[best[1]]
    best=0; x=simplex[0]
    print(f"\nBEST notes {a.notes}: rms {math.sqrt(f[best]):.2f} dB   hammer_k_scale x{10**x[0]:.3f}  hammer_p_shift {x[1]:+.3f}   speeds pp {math.exp(x[2]):.3f} mf {math.exp(x[3]):.3f} ff {math.exp(x[4]):.3f} m/s")
    print("x =", ",".join(f"{v:.4f}" for v in x))
    cost(x,verbose=True)
main()
