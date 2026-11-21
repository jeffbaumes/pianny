#!/usr/bin/env python3 -I
"""Calibration / fidelity toolkit (orchestration only; all DSP is C).

  calib.py measure [--notes ..] [--dyn pp,mf,ff] [--vel pp=36,mf=76,ff=108] [--dur 10] [-p k=v ...] [--tag t]
        render the synth for every reference recording and store partial / level measurements
  calib.py report  [--tag t]            error summary vs frequency, note and dynamic
  calib.py voicing [--tag t] [--write]  solve the radiation curve and per-note level curve (dB) that
                                        remove the average level error; --write updates src/voicing.def
"""
import argparse, glob, json, math, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "calib")
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
DYNID = {"pp": 0, "mf": 1, "ff": 2}
RAD_NODES = [31.5 * 2 ** (i / 2) for i in range(19)]


def midi_of(fn):
    m = re.match(r"Piano\.(\w+)\.([A-G]b?)(\d+)\.aiff", os.path.basename(fn))
    return (m.group(1), 12 * (int(m.group(3)) + 1) + NAMES.index(m.group(2))) if m else None


def run_one(job):
    dyn, midi, ref, vel, params, dur, tag = job
    d = os.path.join(OUT, tag); os.makedirs(d, exist_ok=True)
    wav = os.path.join(d, f"{dyn}_{midi}.wav")
    cmd = [os.path.join(ROOT, "bin/render")] + sum((["-p", p] for p in params), []) + ["-o", wav, "note", str(midi), str(vel), str(dur), str(dur)]
    subprocess.run(cmd, stderr=subprocess.DEVNULL, check=True)
    res = subprocess.run([os.path.join(ROOT, "bin/analyze"), "bands", ref, wav, str(midi), str(DYNID[dyn])], capture_output=True, text=True)
    return res.stdout


def parse(text, data):
    for line in text.splitlines():
        f = line.split()
        if not f: continue
        if f[0] == "PART":
            midi, dyn, n = int(f[1]), int(f[2]), int(f[3])
            v = list(map(float, f[4:]))
            data["part"].append(dict(midi=midi, dyn=dyn, n=n, f=v[0], ref=v[1], syn=v[2], ref_early=v[3], syn_early=v[4],
                                     ref_late=v[5], syn_late=v[6], ref_valid=v[7], syn_valid=v[8]))
        elif f[0] == "LEVEL":
            data["level"].append(dict(midi=int(f[1]), dyn=int(f[2]), ref=float(f[3]), syn=float(f[4])))
        elif f[0] == "TUNE":
            data["tune"].append(dict(midi=int(f[1]), dyn=int(f[2]), ref_c=float(f[3]), ref_B=float(f[4]), syn_c=float(f[5]), syn_B=float(f[6])))
        elif f[0] == "BAND":
            data["band"].append(dict(midi=int(f[1]), dyn=int(f[2]), slice=int(f[3]), fc=float(f[4]), ref=float(f[5]), syn=float(f[6]), floor=float(f[7])))


def measure(a):
    vels = {k: int(v) for k, v in (x.split("=") for x in a.vel.split(","))}
    want = [int(x) for x in a.notes.split(",") if x]
    jobs = []
    for fn in sorted(glob.glob(os.path.join(ROOT, "refs/iowa/Piano.*.aiff"))):
        r = midi_of(fn)
        if not r or r[0] not in a.dyn.split(","): continue
        if want and r[1] not in want: continue
        jobs.append((r[0], r[1], fn, vels[r[0]], a.p, a.dur, a.tag))
    data = dict(part=[], level=[], tune=[], band=[], params=a.p, vel=vels)
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        for out in ex.map(run_one, jobs): parse(out, data)
    os.makedirs(OUT, exist_ok=True)
    json.dump(data, open(os.path.join(OUT, f"{a.tag}.json"), "w"))
    print(f"measured {len(jobs)} recordings -> out/calib/{a.tag}.json")
    report(a)


def load(tag):
    return json.load(open(os.path.join(OUT, f"{tag}.json")))


def mean(x): return sum(x) / len(x) if x else float("nan")
def rms(x): return math.sqrt(mean([v * v for v in x])) if x else float("nan")
def fnode(f):
    return max(0, min(len(RAD_NODES) - 1, round(2 * math.log2(f / 31.5))))


def level_table(d):
    """level error (synth - ref, dB rms over first second) per note and dynamic"""
    rows = {}
    for L in d["level"]: rows.setdefault(L["midi"], {})[L["dyn"]] = L["syn"] - L["ref"]
    return rows


def report(a):
    d = load(a.tag)
    print("\n== level error: synth - reference, rms over first second (dB)")
    lt = level_table(d)
    print("  midi    pp     mf     ff")
    for m in sorted(lt):
        print(f"  {m:4d} " + " ".join(f"{lt[m].get(k, float('nan')):6.1f}" for k in range(3)))
    for k, name in enumerate(["pp", "mf", "ff"]):
        v = [lt[m][k] for m in lt if k in lt[m]]
        if v: print(f"  mean {name}: {mean(v):6.1f}  (spread rms {rms([x - mean(v) for x in v]):.1f})")
    print("\n== partial-level error vs frequency (synth - ref, dB, first 0.25 s); level offset per note removed")
    off = {}
    for p in d["part"]: off.setdefault((p["midi"], p["dyn"]), []).append(p["syn"] - p["ref"])
    off = {k: mean(v) for k, v in off.items()}
    bins = {}
    for p in d["part"]:
        if p["ref"] < -95: continue
        bins.setdefault(fnode(p["f"]), []).append(p["syn"] - p["ref"] - off[(p["midi"], p["dyn"])])
    for i in sorted(bins):
        v = bins[i]
        print(f"  {RAD_NODES[i]:7.0f} Hz  mean {mean(v):6.1f}  rms {rms(v):5.1f}  n={len(v)}")
    print("\n== decay slopes vs frequency  (early / late dB/s, ref vs synth, medians)")
    byf = {}
    for p in d["part"]:
        if p["ref_valid"] < 1.0: continue
        byf.setdefault(fnode(p["f"]), []).append(p)
    for i in sorted(byf):
        P = byf[i]
        def med(key):
            v = sorted(x[key] for x in P if x[key] == x[key]); return v[len(v) // 2] if v else float("nan")
        print(f"  {RAD_NODES[i]:7.0f} Hz  early {med('ref_early'):7.1f} / {med('syn_early'):7.1f}   late {med('ref_late'):7.1f} / {med('syn_late'):7.1f}   n={len(P)}")


def solve_voicing(d, use_dyn=(1,), mu=2.0, eps=0.02, lam_l=1.0):
    """alternating least squares for e(m,n) = r(f_n) + l(m)  (dB).  r is regularised by a second-difference smoothness penalty
    (so sparsely sampled nodes interpolate instead of collapsing to zero); l by a light ridge."""
    pts = [(p["midi"], p["f"], p["syn"] - p["ref"]) for p in d["part"] if p["dyn"] in use_dyn and p["ref"] > -100 and 40 < p["f"] < 12000]
    N = len(RAD_NODES); r = [0.0] * N; l = {}
    for _ in range(40):
        acc = {}
        for m, f, e in pts: acc.setdefault(m, []).append(e - r[fnode(f)])
        l = {m: sum(v) / (len(v) + lam_l) for m, v in acc.items()}
        cnt = [0.0] * N; rhs = [0.0] * N
        for m, f, e in pts: i = fnode(f); cnt[i] += 1; rhs[i] += e - l[m]
        A = [[0.0] * N for _ in range(N)]
        for i in range(N): A[i][i] += cnt[i] + eps
        for i in range(1, N - 1):        # penalty mu * (r[i-1] - 2 r[i] + r[i+1])^2
            for (ja, wa) in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)):
                for (jb, wb) in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)): A[ja][jb] += mu * wa * wb
        M = [row[:] + [rhs[i]] for i, row in enumerate(A)]          # Gaussian elimination
        for col in range(N):
            piv = max(range(col, N), key=lambda k: abs(M[k][col])); M[col], M[piv] = M[piv], M[col]
            for k in range(col + 1, N):
                f_ = M[k][col] / M[col][col]
                for j in range(col, N + 1): M[k][j] -= f_ * M[col][j]
        r = [0.0] * N
        for i in range(N - 1, -1, -1): r[i] = (M[i][N] - sum(M[i][j] * r[j] for j in range(i + 1, N))) / M[i][i]
    return r, l


def voicing(a):
    d = load(a.tag)
    PFX = a.prefix
    r, l = solve_voicing(d, use_dyn=tuple(int(x) for x in a.use.split(",")))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import voicing_io as V
    cur, _ = V.read()
    DAMP = a.damp
    for i, f_ in enumerate(RAD_NODES):          # radiation is computed; only correct where the plate has modes and the data are dense
        if f_ < (90 if PFX else 110) or f_ > (6500 if PFX else 4500): r[i] = cur.get(f'{PFX}rad_db{i}', 0) / max(DAMP, 1e-9)
    # smooth r (second-difference regularisation, few passes) and damp both corrections
    r = [DAMP * x for x in r]; l = {m: DAMP * v for m, v in l.items()}
    # level curve: sample the per-note level corrections at octave nodes (nodes MIDI 21+12k) by local averaging
    lv_nodes = [21 + 12 * k for k in range(8)]
    new_l = []
    for k, nm in enumerate(lv_nodes):
        pts = [(abs(m - nm), v) for m, v in l.items() if abs(m - nm) <= 9]
        if pts:
            w = [(1 - dist / 10, v) for dist, v in pts]
            new_l.append(sum(a_ * b_ for a_, b_ in w) / sum(a_ for a_, _ in w))
        else: new_l.append(None)
    for i in range(len(new_l)):
        if new_l[i] is None:
            lo = next((new_l[j] for j in range(i - 1, -1, -1) if new_l[j] is not None), 0.0)
            hi = next((new_l[j] for j in range(i + 1, len(new_l)) if new_l[j] is not None), lo)
            new_l[i] = 0.5 * (lo + hi)
    print("radiation correction (dB to ADD to rad_db nodes, = -error):")
    for i, f in enumerate(RAD_NODES): print(f"  rad_db{i:<2d} {f:7.0f} Hz  {cur.get(f'{PFX}rad_db{i}', 0):6.2f} -> {cur.get(f'{PFX}rad_db{i}', 0) - r[i]:6.2f}")
    print("level correction (dB):")
    for k, nm in enumerate(lv_nodes): print(f"  lvl_db{k} midi {nm:3d}  {cur.get(f'{PFX}lvl_db{k}', 0):6.2f} -> {cur.get(f'{PFX}lvl_db{k}', 0) - new_l[k]:6.2f}")
    if a.write:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import voicing_io as V
        out = {}
        for i in range(19): out[f"{PFX}rad_db{i}"] = cur.get(f"{PFX}rad_db{i}", 0) - r[i]
        for k in range(8): out[f"{PFX}lvl_db{k}"] = cur.get(f"{PFX}lvl_db{k}", 0) - new_l[k]
        V.write(out)
        print("wrote src/voicing.def (rebuild with make)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--notes", default=""); m.add_argument("--dyn", default="pp,mf,ff")
    m.add_argument("--vel", default="pp=32,mf=80,ff=112"); m.add_argument("--dur", type=float, default=10)
    m.add_argument("-p", action="append", default=[]); m.add_argument("--tag", default="last")
    r = sub.add_parser("report"); r.add_argument("--tag", default="last")
    v = sub.add_parser("voicing"); v.add_argument("--tag", default="last"); v.add_argument("--write", action="store_true"); v.add_argument("--use", default="1"); v.add_argument("--damp", type=float, default=0.8); v.add_argument("--prefix", default="", help="voicing table prefix: '' (fast radiation) or 'a' (3D air model)")
    a = ap.parse_args()
    {"measure": measure, "report": report, "voicing": voicing}[a.cmd](a)


if __name__ == "__main__":
    main()
