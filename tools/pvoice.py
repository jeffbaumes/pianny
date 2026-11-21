#!/usr/bin/env python3 -I
"""Joint, audibility-weighted voicing fit (Gauss-Newton).

The partial levels of a note depend on frequency (board + radiation: rad_db curve), on the note (lvl_db) and on the partial *number*
through the hammer (felt stiffness hk per register: a harder felt makes a shorter contact and a brighter note).  Fitting only a
frequency curve, as calib.py voicing does, confuses the two: the bass needed less 130-250 Hz, so the curve also removed C4's
fundamental.  Here all three are solved together:

    syn - ref (dB) + r(f) + l(note, dyn) + sum_i w_i(note) s(note, dyn, n) dK_i  ->  0

where s = d level / d log10 K is measured by rendering every note once more with a harder felt (finite difference) and w_i are the
register interpolation weights.  Each partial is weighted by its audibility (full weight within 15 dB of the note's strongest partial,
falling to 0.05 at 40 dB below), residuals are Huber-weighted (the individual soundboard scatters partial levels by ~10 dB), r is
smoothed (second differences) and dK is ridge-regularised.  pp and ff take part with their own free level offsets (the recordings'
absolute levels across dynamics are not reliable), so the felt change must work for all dynamics.

   pvoice.py [iterations] [--nok] [--fitp] [--flat N[:v]] [--prefix a] [-p k=v ...]   (--prefix a: the 3D air model's tables arad_db / alvl_db; pass -p air_enable=2)
   --flat N[:v]  hold the radiation curve at v dB (default 3) from node N up (node i = 31.5 Hz * 2^(i/2)): no correction there, the felt must do it
   --fitp        also fit the felt exponent p per register (hp0..6), by a second finite difference
"""
import json, math, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voicing_io as V
R = V.ROOT
TRAIN = "24,28,31,36,40,43,48,52,55,60,64,67,72,76,79,84,88,91,96,103"
REG = [28, 39, 52, 64, 76, 88, 102]
NR = 19
DK = 0.15                      # finite-difference step in log10 K
DP = 0.15                      # finite-difference step in the felt exponent p

def reg_w(m):
    w = [0.0] * len(REG)
    if m <= REG[0]: w[0] = 1; return w
    if m >= REG[-1]: w[-1] = 1; return w
    for i in range(1, len(REG)):
        if m <= REG[i]: u = (m - REG[i - 1]) / (REG[i] - REG[i - 1]); w[i - 1] = 1 - u; w[i] = u; return w

def rad_w(f):                  # linear interpolation weights on the half-octave nodes, as in the C code
    pos = min(max(2 * math.log2(f / 31.5), 0), NR - 1.001); i = int(pos); u = pos - i
    return {i: 1 - u, i + 1: u}

def measure(tag, params):
    subprocess.run([sys.executable, "-I", os.path.join(R, "tools/calib.py"), "measure", "--dyn", "pp,mf,ff", "--notes", TRAIN, "--dur", "3", "--tag", tag]
                   + sum((["-p", p] for p in params), []), stdout=subprocess.DEVNULL, check=True)
    d = json.load(open(os.path.join(R, "out", "calib", f"{tag}.json")))
    return {(p["midi"], p["dyn"], p["n"]): p for p in d["part"]}

def solve(rows, nl, mu=3.0, lam_k=4.0, ridge=1.0, fixed=(), lam_p=None):
    """rows: (weight, err, {var: coef}); unknowns 0..NR-1 = r, NR..NR+6 = dK, NR+7..NR+13 = dp, then level offsets.  Normal equations.
    fixed: radiation nodes held where they are."""
    nreg = len(REG); N = NR + 2 * nreg + nl
    if lam_p is None: lam_p = lam_k
    A = [[0.0] * N for _ in range(N)]; b = [0.0] * N
    for w, e, c in rows:
        for i, ci in c.items():
            b[i] -= w * ci * e
            for j, cj in c.items(): A[i][j] += w * ci * cj
    for i in range(1, NR - 1):
        for ja, wa in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)):
            for jb, wb in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)): A[ja][jb] += mu * wa * wb
    for i in range(N): A[i][i] += ridge + (lam_k if NR <= i < NR + nreg else lam_p if NR + nreg <= i < NR + 2 * nreg else 0.0) + (1e9 if i in fixed else 0.0)
    free = [i for i in range(NR) if i not in fixed]
    for i in free:
        for j in free: A[i][j] += 0.5                 # a common shift of the radiation curve is a level change: keep r zero-mean
    M = [A[i] + [b[i]] for i in range(N)]
    for col in range(N):
        piv = max(range(col, N), key=lambda k: abs(M[k][col])); M[col], M[piv] = M[piv], M[col]
        for k in range(col + 1, N):
            f_ = M[k][col] / M[col][col]
            if f_:
                for j in range(col, N + 1): M[k][j] -= f_ * M[col][j]
    x = [0.0] * N
    for i in range(N - 1, -1, -1): x[i] = (M[i][N] - sum(M[i][j] * x[j] for j in range(i + 1, N))) / M[i][i]
    return x

def main():
    args = sys.argv[1:]; iters = int(args[0]) if args and args[0].isdigit() else 3
    pfx = args[args.index("--prefix") + 1] if "--prefix" in args else ""
    fitk = "--nok" not in args and not pfx                 # --nok: keep the felt, fit only the radiation curve and the levels (linear: converges)
    fitp = "--fitp" in args and fitk
    extra = [args[i + 1] for i in range(len(args)) if args[i] == "-p"]
    fixed = ()
    if "--flat" in args:
        fa = args[args.index("--flat") + 1].split(":"); n0 = int(fa[0]); fv = float(fa[1]) if len(fa) > 1 else 3.0
        fixed = tuple(range(n0, NR)); V.write({f"{pfx}rad_db{i}": fv for i in fixed})
        print(f"radiation held flat at {fv:+.1f} dB from {31.5 * 2 ** (n0 / 2):.0f} Hz up", flush=True)
    nreg = len(REG)
    for it in range(iters):
        subprocess.run(["make", "-C", R], capture_output=True)
        base = measure(f"pv{pfx}{it}", extra)
        hard = measure(f"pv{pfx}{it}k", extra + [f"hammer_k_scale={10 ** DK:.5f}"]) if fitk else base
        if fitp:
            cur0, _ = V.read()
            pvar = measure(f"pv{pfx}{it}p", extra + [f"hp{i}={cur0[f'hp{i}'] + DP:.5f}" for i in range(nreg)])
        refmax, smax = {}, {}
        for (m, dy, n), p in base.items():
            if p["ref"] > -100: refmax[(m, dy)] = max(refmax.get((m, dy), -999), p["ref"])
            if p["syn"] > -140: smax[(m, dy)] = max(smax.get((m, dy), -999), p["syn"])
        keys = sorted({(m, dy) for (m, dy, n) in base}); lidx = {k: NR + 2 * nreg + i for i, k in enumerate(keys)}
        pts = []
        for (m, dy, n), p in base.items():
            if p["ref"] <= -100 or not (40 < p["f"] < 12000) or (m, dy, n) not in hard: continue
            if (m, dy) not in smax or (m, dy) not in refmax: continue
            lv = max(p["ref"], p["syn"] - smax[(m, dy)] + refmax[(m, dy)])      # audible if either the recording or the synth has it
            w = min(1.0, max(0.05, (lv - refmax[(m, dy)] + 40) / 25))
            s = (hard[(m, dy, n)]["syn"] - p["syn"]) / DK
            if abs(s) > 60: s = math.copysign(60, s)
            if (m, dy) not in smax: continue
            c = dict(rad_w(p["f"])); c[lidx[(m, dy)]] = 1.0
            for i, wi in enumerate(reg_w(m)):
                if wi: c[NR + i] = wi * s
            if fitp and (m, dy, n) in pvar:
                sp = (pvar[(m, dy, n)]["syn"] - p["syn"]) / DP
                if abs(sp) > 60: sp = math.copysign(60, sp)
                for i, wi in enumerate(reg_w(m)):
                    if wi: c[NR + nreg + i] = wi * sp
            pts.append([w, p["syn"] - p["ref"], c])
        before = math.sqrt(sum(w * e * e for w, e, _ in pts) / sum(w for w, _, _ in pts))
        hub = [1.0] * len(pts)
        for _ in range(4):                             # iteratively reweighted (Huber, c = 8 dB)
            x = solve([(pts[k][0] * hub[k], pts[k][1], pts[k][2]) for k in range(len(pts))], len(keys), lam_k=4.0 if fitk else 1e9, fixed=fixed,
                      lam_p=4.0 if fitp else 1e9)
            for k, (w, e, c) in enumerate(pts):
                res = abs(e + sum(x[i] * ci for i, ci in c.items())); hub[k] = 1.0 if res <= 8 else 8 / res
        after = math.sqrt(sum(w * (e + sum(x[i] * ci for i, ci in c.items())) ** 2 for w, e, c in pts) / sum(w for w, _, _ in pts))
        dk = [max(-0.3, min(0.3, v)) for v in x[NR:NR + len(REG)]]
        dk[-1] = 0.0                                   # the top register's felt is set from the contact time (too few partials to fit)
        dp = [max(-0.3, min(0.3, v)) for v in x[NR + nreg:NR + 2 * nreg]] if fitp else [0.0] * nreg
        dp[-1] = 0.0
        cur, _ = V.read(); out = {}
        for i in range(NR):
            if i not in fixed: out[f"{pfx}rad_db{i}"] = max(-40.0, min(16.0, cur[f"{pfx}rad_db{i}"] + x[i]))   # nodes with few partials must not run away
        for i in range(nreg):
            if fitp: out[f"hp{i}"] = max(1.5, cur[f"hp{i}"] + dp[i])   # (measured felts: p ~ 2 - 3.5)
        for i in range(len(REG)): out[f"hk{i}"] = cur[f"hk{i}"] + dk[i] if not pfx else cur[f"hk{i}"]
        # per-note level (mf) -> octave nodes MIDI 21 + 12 k by local averaging
        lv = {m: x[lidx[(m, 1)]] for (m, dy) in keys if dy == 1}
        for k in range(8):
            nm = 21 + 12 * k; pw = [(1 - abs(m - nm) / 10, v) for m, v in lv.items() if abs(m - nm) <= 9]
            if pw: out[f"{pfx}lvl_db{k}"] = cur[f"{pfx}lvl_db{k}"] + sum(a * v for a, v in pw) / sum(a for a, _ in pw)
        V.write(out)
        print(f"iteration {it}: weighted rms partial error {before:.2f} dB -> {after:.2f} dB (linear prediction)", flush=True)
        print("   radiation correction:", " ".join(f"{31.5 * 2 ** (i / 2):.0f}:{x[i]:+.1f}" for i in range(NR) if abs(x[i]) > 0.05))
        if fitk: print("   felt log10 K correction per register", REG, ":", " ".join(f"{v:+.3f}" for v in dk), flush=True)
        if fitp: print("   felt exponent p correction per register", REG, ":", " ".join(f"{v:+.3f}" for v in dp), flush=True)
    subprocess.run(["make", "-C", R], capture_output=True)

main()
