#!/usr/bin/env python3 -I
"""Download a few open sampled pianos for side-by-side comparison in bin/piano_kbd.
   fetch_soundfonts.py [--plan] [--layers N] [--max-s S] [name ...]
Sets (from github.com/sfzinstruments, decoded to WAV under refs/sf/<name>/ with a manifest.txt the app reads):
   salamander  Salamander Grand Piano V3 (Yamaha C5, Alexander Holm, CC-BY 3.0)
   maestro     Maestro Concert Grand (Yamaha CF-3, Mats Helgesson, published with the author's permission)
   splendid    Splendid Grand Piano (Steinway, AKAI, public domain)
   headroom    Headroom Piano (Yamaha C3, Bengt Nilsson, CC-BY 4.0)
Only the sustained note samples are taken (no release / pedal / resonance layers), N velocity layers spread over the recorded ones,
each cut to S seconds (the player fades the cut end).  --plan prints what would be downloaded and its size without downloading samples.
manifest.txt lines:  <file> <lokey> <hikey> <pitch_keycenter> <lovel> <hivel> <gain_db> <tune_cents>"""
import argparse, json, os, re, subprocess, sys, urllib.parse, concurrent.futures as cf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {
    "salamander": ("SalamanderGrandPiano", "Salamander Grand Piano V3.sfz", "Salamander Grand Piano V3 - Yamaha C5 - CC-BY 3.0 Alexander Holm"),
    "maestro": ("MatsHelgesson.MaestroConcertGrandPiano", "Maestro Concert Grand.sfz", "Maestro Concert Grand - Yamaha CF-3 - Mats Helgesson"),
    "splendid": ("SplendidGrandPiano", "Splendid Grand Piano.sfz", "Splendid Grand Piano - Steinway - AKAI public domain"),
    "headroom": ("BengtNilsson.HeadroomPiano", "Headroom Piano (NoFX).sfz", "Headroom Piano - Yamaha C3 - CC-BY 4.0 Bengt Nilsson"),
}
RAW = "https://raw.githubusercontent.com/sfzinstruments/{}/HEAD/{}"
NOTE = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}

def get(url):         # curl: this Python may have no CA certificates
    return subprocess.run(["curl", "-sfL", "-m", "300", url], capture_output=True, check=True).stdout

def key(v):
    v = v.strip().lower()
    if re.fullmatch(r"-?\d+", v): return int(v)
    m = re.fullmatch(r"([a-g])([#b]?)(-?\d+)", v)
    if not m: raise ValueError(v)
    return 12 * (int(m.group(3)) + 1) + NOTE[m.group(1)] + (1 if m.group(2) == "#" else -1 if m.group(2) == "b" else 0)

def load_text(repo, path, defines, base=None):
    """the sfz text with #include expanded and #define substituted, both allowed anywhere in a line, applied in reading order
    (definitions are global; includes are relative to the main file)"""
    base = os.path.dirname(path) if base is None else base
    text = re.sub(r"//[^\n]*", "", get(RAW.format(repo, urllib.parse.quote(path))).decode("utf-8", "replace"))
    out = []
    def var(name):                        # the longest defined prefix of $name (the rest stays text)
        for n in range(len(name), 1, -1):
            if name[:n] in defines: return defines[name[:n]] + name[n:]
        return name
    for m in re.finditer(r'#define\s+(\$\w+)\s+(\S+)|#include\s+"([^"]+)"|(\$\w+)|([^#$]+|[#$])', text):
        if m.group(1): defines[m.group(1)] = var(m.group(2)) if m.group(2).startswith("$") else m.group(2)
        elif m.group(3):
            inc = re.sub(r"\$\w+", lambda v: var(v.group(0)), m.group(3))
            out.append("\n" + load_text(repo, os.path.normpath(os.path.join(base, inc)), defines, base) + "\n")
        elif m.group(4): out.append(var(m.group(4)))
        else: out.append(m.group(5))
    return "".join(out)

def regions(text):
    """flatten <control>/<global>/<master>/<group>/<region> inheritance into a list of opcode dicts"""
    scopes = {"control": {}, "global": {}, "master": {}, "group": {}}; cur = None; res = []
    for tok in re.split(r"(<\w+>)", text):
        m = re.fullmatch(r"<(\w+)>", tok)
        if m:
            h = m.group(1)
            if h == "region": cur = {}; res.append(cur)
            elif h in scopes:
                order = ["control", "global", "master", "group"]
                for lower in order[order.index(h):]: scopes[lower] = {}
                cur = scopes[h]
            else: cur = {}        # <curve> etc.
            if h == "region": cur["__inherit"] = {**scopes["global"], **scopes["master"], **scopes["group"]}; cur["__control"] = dict(scopes["control"])
            continue
        if cur is None: continue
        for line in tok.splitlines():
            ops = list(re.finditer(r"([A-Za-z_][\w]*)=", line))
            for i, o in enumerate(ops):
                end = ops[i + 1].start() if i + 1 < len(ops) else len(line)
                cur[o.group(1)] = line[o.end():end].strip()
    out = []
    for r in res:
        d = {**r.pop("__inherit"), **r}; d["default_path"] = r.pop("__control").get("default_path", ""); out.append(d)
    return out

def notes_only(rs):
    keep = []; seen = set()
    for r in rs:
        if "sample" not in r or r.get("trigger", "attack") != "attack": continue
        if any(re.fullmatch(r"(on_)?(lo|hi)cc6[467]", k) for k in r): continue                   # pedal-dependent layers (resonance, noises)
        if "sw_last" in r and r.get("sw_default") and key(r["sw_last"]) != key(r["sw_default"]): continue   # other key-switched variants
        s = r["sample"].lower()
        if re.search(r"(rel|harm|pedal|noise|res|hammer|mcr_|mcg_e_|\*)", os.path.basename(s)): continue
        lo = key(r.get("lokey", r.get("key", "0"))); hi = key(r.get("hikey", r.get("key", "127")))
        if lo < 0 or hi < lo: continue
        pk = key(r.get("pitch_keycenter", r.get("key", str(lo))))
        sig = (lo, hi, int(r.get("lovel", 1)), int(r.get("hivel", 127)))
        if sig in seen: continue                 # the same note again from another microphone set / tuning: keep the first
        seen.add(sig)
        keep.append(dict(sample=(r["default_path"] + r["sample"]).replace("\\", "/"), lo=lo, hi=hi, pk=pk,
                         lovel=int(r.get("lovel", 1)), hivel=int(r.get("hivel", 127)),
                         db=float(r.get("volume", 0)) + float(r.get("group_volume", 0)), tune=float(r.get("tune", 0))))
    return keep

def pick_layers(rs, n):
    """n velocity layers spread over the recorded ones; their ranges widened to cover 1..127"""
    bands = sorted({(r["lovel"], r["hivel"]) for r in rs})
    if len(bands) > n: bands = [bands[round(i * (len(bands) - 1) / (n - 1))] for i in range(n)] if n > 1 else [bands[len(bands) // 2]]
    edges = [1] + [(bands[i][1] + bands[i + 1][0]) // 2 + 1 for i in range(len(bands) - 1)] + [128]
    out = []
    for i, b in enumerate(bands):
        for r in rs:
            if (r["lovel"], r["hivel"]) == b: out.append({**r, "lovel": edges[i], "hivel": edges[i + 1] - 1})
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="*", default=list(SETS)); ap.add_argument("--plan", action="store_true")
    ap.add_argument("--layers", type=int, default=4); ap.add_argument("--max-s", type=float, default=14.0)
    a = ap.parse_args()
    for name in a.names:
        repo, sfz, title = SETS[name]
        rs = pick_layers(notes_only(regions(load_text(repo, sfz, {}))), a.layers)
        tree = json.loads(subprocess.run(["gh", "api", f"repos/sfzinstruments/{repo}/git/trees/HEAD?recursive=1"], capture_output=True, text=True, check=True).stdout)
        sizes = {t["path"]: t.get("size", 0) for t in tree["tree"]}
        files = sorted({r["sample"] for r in rs}); missing = [f for f in files if f not in sizes]
        mb = sum(sizes.get(f, 0) for f in files) / 2**20
        print(f"{name:11s} {title}: {len(files)} samples ({len({(r['lovel'], r['hivel']) for r in rs})} velocity layers, "
              f"{len({r['pk'] for r in rs})} pitches), {mb:.0f} MB of FLAC" + (f", {len(missing)} not found e.g. {missing[0]}" if missing else ""))
        if a.plan: continue
        d = os.path.join(ROOT, "refs", "sf", name); os.makedirs(d, exist_ok=True)
        def one(f):
            dst = os.path.join(d, re.sub(r"[^\w.-]", "_", os.path.splitext(os.path.basename(f))[0]) + ".wav")
            if os.path.exists(dst) and os.path.getsize(dst) > 0: return f, dst
            tmp = dst + ".flac"
            with open(tmp, "wb") as fh: fh.write(get(RAW.format(repo, urllib.parse.quote(f))))
            r = subprocess.run(["flac", "-s", "-d", "-f", f"--until={int(a.max_s // 60)}:{a.max_s % 60:05.2f}", "-o", dst, tmp], capture_output=True)   # the player fades the cut end
            if r.returncode: subprocess.run(["flac", "-s", "-d", "-f", "-o", dst, tmp], check=True)   # shorter than that
            os.remove(tmp)
            return f, dst
        with cf.ThreadPoolExecutor(8) as ex: done = dict(ex.map(one, [f for f in files if f in sizes]))
        with open(os.path.join(d, "manifest.txt"), "w") as m:
            m.write(f"# {title}\n# file lokey hikey pitch_keycenter lovel hivel gain_db tune_cents\n")
            for r in rs:
                if r["sample"] in done: m.write(f"{os.path.basename(done[r['sample']])} {r['lo']} {r['hi']} {r['pk']} {r['lovel']} {r['hivel']} {r['db']:g} {r['tune']:g}\n")
        print(f"   -> {d} ({sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d)) / 2**20:.0f} MB)")

main()
