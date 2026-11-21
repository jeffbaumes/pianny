#!/usr/bin/env python3 -I
"""Regression and fidelity tests for the physical piano (stdlib only).  Run:  make test   or   python3 -I tests/test_piano.py -v"""
import math, os, re, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENDER = os.path.join(ROOT, "bin", "render"); ANALYZE = os.path.join(ROOT, "bin", "analyze")
TMP = tempfile.mkdtemp(prefix="pianny_test_")
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

def put(path, text):
    with open(path, "w") as f: f.write(text)

def render(args, name, environ=None):
    wav = os.path.join(TMP, name + ".wav")
    r = subprocess.run([RENDER, "-bits", "32", "-o", wav] + args, capture_output=True, text=True, env=environ)
    assert r.returncode == 0, r.stderr
    return wav, r.stderr

def read_wav(path):
    """samples of a 32-bit float WAV written by bin/render (all channels interleaved)"""
    import array
    b = open(path, "rb").read(); i = 12
    while i < len(b):
        cid, sz = b[i:i + 4], int.from_bytes(b[i + 4:i + 8], "little")
        if cid == b"data": x = array.array("f"); x.frombytes(b[i + 8:i + 8 + sz]); return x
        i += 8 + sz
    return array.array("f")

def partials(wav, midi, n=12):
    out = subprocess.run([ANALYZE, "partials", wav, str(midi), str(n)], capture_output=True, text=True).stdout
    head = out.splitlines()[0]
    f0 = float(re.search(r"f0 ([\d.]+) Hz", head).group(1)); B = float(re.search(r"B ([\d.e+-]+)", head).group(1))
    rows = {}
    for l in out.splitlines()[2:]:
        f = l.split()
        if len(f) >= 8 and f[0].isdigit(): rows[int(f[0])] = dict(f=float(f[1]), amp=float(f[3]), early=float(f[4]), late=float(f[5]) if f[5] != "nan" else float("nan"))
    return f0, B, rows

def env(wav, step=0.5):
    out = subprocess.run([ANALYZE, "env", wav, str(step)], capture_output=True, text=True).stdout
    return [(float(a), float(b)) for a, b in (l.split() for l in out.splitlines())]

def tone(wav, hz, t0, t1, halfw=3.0):
    return float(subprocess.run([ANALYZE, "tone", wav, str(hz), str(t0), str(t1), str(halfw)], capture_output=True, text=True).stdout)

def level_at(wav, t):
    return min(env(wav, 0.25), key=lambda p: abs(p[0] - (t + 0.125)))[1]

class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.path.exists(RENDER) and os.path.exists(ANALYZE), "run make first"

    def test_all_keys_stable_at_fortissimo(self):
        for m in range(21, 109, 5):
            wav, err = render(["-p", "sym_enable=0", "note", str(m), "127", "1.5", "2.5"], f"stab{m}")
            m_ = re.search(r"peak ([-\d.]+|nan|inf) dBFS", err); self.assertTrue(m_ and "nan" not in err and "inf" not in err.replace("-inf", ""), f"note {m}: {err}")
            self.assertLess(float(m_.group(1)), 10.0, f"note {m} peak {m_.group(1)}")

    def test_inharmonicity_matches_steinway_c4(self):
        wav, _ = render(["note", "60", "80", "10", "10"], "c4")
        f0, B, rows = partials(wav, 60, 20)
        self.assertTrue(2.8e-4 < B < 3.9e-4, f"B={B:.3e} (recording: 3.3e-4)")
        self.assertLess(abs(1200 * math.log2(f0 / 261.6256)), 12, "tuning")
        self.assertGreaterEqual(len(rows), 12)

    def test_inharmonicity_across_keyboard(self):
        ref = {36: 1.27e-4, 48: 1.19e-4, 60: 3.32e-4, 72: 1.06e-3, 96: 6.9e-3}   # measured from the recorded Steinway (Iowa MIS, mf)
        for m, b in ref.items():
            wav, _ = render(["-p", "sym_enable=0", "note", str(m), "80", "6", "6"], f"b{m}")
            _, B, _ = partials(wav, m, 20)
            self.assertLess(abs(20 * math.log10(B / b)), 2.5, f"note {m}: B {B:.2e} vs {b:.2e}")

    def test_double_decay(self):
        """prompt sound decays faster than the after sound (bridge-coupled unison + horizontal polarisation)"""
        wav, _ = render(["-p", "sym_enable=0", "note", "60", "80", "20", "20"], "dd")
        _, _, rows = partials(wav, 60, 8)
        ok = [n for n, r in rows.items() if r["late"] == r["late"] and r["early"] < 0]
        self.assertGreaterEqual(len(ok), 3)
        faster = sum(1 for n in ok if rows[n]["early"] < rows[n]["late"] - 0.5)
        self.assertGreaterEqual(faster, len(ok) // 2, rows)

    def test_velocity_brightens_and_loudens(self):
        amps = {}
        for vel in (30, 70, 110):
            wav, _ = render(["-p", "sym_enable=0", "-p", "mech_enable=0", "-p", "out_gain=300", "note", "60", str(vel), "3", "4"], f"v{vel}")
            _, _, rows = partials(wav, 60, 10)
            amps[vel] = rows
        for n in (1, 3, 5):
            self.assertLess(amps[30][n]["amp"], amps[70][n]["amp"]); self.assertLess(amps[70][n]["amp"], amps[110][n]["amp"])
        tilt = lambda r: r[5]["amp"] - r[1]["amp"]
        self.assertLess(tilt(amps[30]), tilt(amps[110]) + 0.1, "harder playing must be brighter")

    def test_action_noise_thump(self):
        """a treble note has energy far below its partials that appears with the strike and grows with velocity (key-bed thump)"""
        def sub(vel, mech):
            wav, _ = render(["-p", "sym_enable=0", "-p", "knock_g=0", "-p", f"mech_enable={mech}", "note", "100", str(vel), "0.3", "0.6"], f"th{vel}_{mech}")   # (frame knock off: it is not action noise)
            return tone(wav, 125.0, 0.0, 0.08, 60.0)
        quiet, loud = sub(40, 1), sub(110, 1)
        # (+1.5 dB, was +8: since the board radiates its modes' true acceleration (2026-11-07) the blow itself knocks the board at 125 Hz about
        #  as loudly as the action's thump in the top octave; both together are still below the recordings' attack noise, tools/noise_cmp.py)
        self.assertGreater(loud, sub(110, 0) + 1.5, "thump present")
        self.assertGreater(loud, quiet + 8, "thump grows with velocity")

    def test_treble_frame_knock_and_loss(self):
        """the hammer blow taken by the frame end makes a C7 knock between the partials, and the frame end's give makes its partials die faster"""
        def r(*p):
            wav, _ = render(sum((["-p", x] for x in ("sym_enable=0", "mech_enable=0") + p), []) + ["note", "96", "76", "2", "2"], "fk_" + "_".join(p))
            return wav
        on, off = r(), r("knock_g=0")
        self.assertGreater(tone(on, 1000.0, 0.0, 0.05, 60.0), tone(off, 1000.0, 0.0, 0.05, 60.0) + 6, "knock between the partials (1 kHz, below C7)")
        rigid = r("frame_G0=0")
        drop = lambda w: tone(w, 2110.0, 0.1, 0.4, 20.0) - tone(w, 2110.0, 1.0, 1.3, 20.0)
        self.assertGreater(drop(on), drop(rigid) + 2, "a yielding frame end damps the treble partials")

    def test_strike_point_comb(self):
        """striking at 1/8 of the string makes partial 8 weak: compared with a strike at 1/11 (same note, same board), partial 8 drops
        while its neighbours hardly change (the board's own peaks and dips cancel in the comparison)"""
        def rows(a):
            wav, _ = render(["-p", "sym_enable=0", "-p", f"strike_ratio={a}", "note", "36", "90", "4", "4"], f"comb{a}")
            return partials(wav, 36, 12)[2]
        r8, r11 = rows(0.125), rows(1 / 11)
        d8 = r8[8]["amp"] - r11[8]["amp"]; dn = 0.5 * ((r8[7]["amp"] - r11[7]["amp"]) + (r8[9]["amp"] - r11[9]["amp"]))
        self.assertLess(d8, dn - 10, f"partial 8 change {d8:.1f} dB vs neighbours {dn:.1f} dB")

    def test_pitch_glide_after_loud_bass_strike(self):
        """tension modulation: a loud bass note starts a little sharp (relative to the same strike without tension modulation); a soft one hardly"""
        def sharp(vel):
            f = {}
            for kc in (1, 0):
                wav, _ = render(["-p", "sym_enable=0", "-p", f"kc_enable={kc}", "note", "36", str(vel), "2", "2"], f"gl{vel}_{kc}")
                early = os.path.join(TMP, f"gl{vel}_{kc}_e.wav"); subprocess.run([ANALYZE, "trim", wav, early, "0.05", "0.6"], check=True)
                f[kc] = partials(early, 36, 10)[2]
            c = [1200 * math.log2(f[1][n]["f"] / f[0][n]["f"]) for n in range(3, 11) if n in f[1] and n in f[0]]
            self.assertGreaterEqual(len(c), 3, "partials to compare"); return sum(c) / len(c)
        loud, soft = sharp(112), sharp(20)
        self.assertGreater(loud, 0.6, f"loud glide {loud:.2f} cents"); self.assertLess(soft, loud - 0.5, f"soft {soft:.2f} vs loud {loud:.2f}")

class Pedals(unittest.TestCase):
    def test_dampers_stop_the_note(self):
        wav, _ = render(["note", "60", "80", "1.0", "6"], "damp")
        self.assertLess(level_at(wav, 3.0), level_at(wav, 0.9) - 30)

    def test_sustain_pedal_keeps_ringing(self):
        sc = os.path.join(TMP, "sus.txt"); put(sc, "0 ped sustain 1\n0 on 60 80\n0.5 off 60\n7 end\n")
        wav, _ = render([sc], "sus"); dry, _ = render(["note", "60", "80", "0.5", "7"], "sus_dry")
        self.assertGreater(level_at(wav, 3.0), level_at(dry, 3.0) + 25)

    def test_half_pedal_is_between(self):
        lv = {}
        for p in (0.0, 0.45, 1.0):
            sc = os.path.join(TMP, f"hp{p}.txt"); put(sc, f"0 ped sustain {p}\n0 on 60 80\n0.4 off 60\n6 end\n")
            wav, _ = render([sc], f"hp{p}"); lv[p] = level_at(wav, 1.5)
        self.assertLess(lv[0.0], lv[0.45] + 1.0); self.assertLess(lv[0.45], lv[1.0] + 1.0); self.assertGreater(lv[1.0] - lv[0.0], 15)

    def test_sympathetic_resonance(self):
        held = os.path.join(TMP, "sym_held.txt"); ctrl = os.path.join(TMP, "sym_ctrl.txt")
        put(held, "0 hold 60\n0 hold 67\n0 hold 72\n0.5 on 48 100\n1.0 off 48\n9 end\n"); put(ctrl, "0.5 on 48 100\n1.0 off 48\n9 end\n")
        a, _ = render([held], "sh"); b, _ = render([ctrl], "sc")
        for hz in (261.63, 392.0, 523.25):          # C4, G4, C5: partials 2, 3 and 4 of the struck C3
            self.assertGreater(tone(a, hz, 4, 6), tone(b, hz, 4, 6) + 40, f"{hz} Hz: silently held strings must ring in sympathy")
            self.assertGreater(tone(a, hz, 4, 6), tone(a, 130.81, 0.6, 0.9) - 70, f"{hz} Hz line too weak relative to the struck note")

    def test_una_corda_is_softer(self):
        sc = os.path.join(TMP, "una.txt"); put(sc, "0 ped una 1\n0 on 60 80\n3 end\n")
        a, _ = render([sc], "una"); b, _ = render(["note", "60", "80", "2", "3"], "nouna")
        self.assertLess(level_at(a, 0.0), level_at(b, 0.0) - 1, "quieter")
        self.assertLess(tone(a, 1046.5, 0.05, 0.5, 20.0), tone(b, 1046.5, 0.05, 0.5, 20.0) - 3, "duller (partial 4 drops more than the fundamental)")

    def test_sostenuto_latches_only_held_keys(self):
        # (the later, unlatched key must be damped normally; checked via the C5 line below)
        sc = os.path.join(TMP, "sost.txt"); put(sc, "0 on 48 80\n0.2 ped sost 1\n0.4 off 48\n1.0 on 72 80\n1.3 off 72\n7 end\n")
        wav, _ = render([sc], "sost"); plain, _ = render(["note", "48", "80", "0.4", "7"], "sost_plain")
        late = os.path.join(TMP, "sost2.txt"); put(late, "0 on 48 80\n0.2 ped sost 1\n0.4 off 48\n1.0 on 78 80\n1.3 off 78\n7 end\n")
        w2, _ = render([late], "sost2")
        self.assertLess(tone(w2, 739.99, 4, 6), tone(w2, 261.63, 4, 6) - 40, "a key pressed after the sostenuto must be damped normally while the latched note rings")   # (the C3 fundamental itself has decayed to the noise floor by 4 s: compare with its ringing 2nd partial)
        self.assertGreater(level_at(wav, 4.0), level_at(plain, 4.0) + 15, "the sostenuto note keeps ringing after its key is released")

class Air(unittest.TestCase):
    """the 3D wave-propagation model"""
    AIRTEST = os.path.join(ROOT, "bin", "airtest")
    def test_free_field_monopole_and_absorbing_layer(self):
        r = subprocess.run([self.AIRTEST, "mono"], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stdout)

    def test_baffled_plate_matches_rayleigh_integral(self):
        r = subprocess.run([self.AIRTEST, "baffle"], capture_output=True, text=True); self.assertEqual(r.returncode, 0, r.stdout)

    def test_piano_in_the_grid_is_stable_and_not_silent(self):
        wav, err = render(["-p", "air_enable=1", "-p", "air_rate=11025", "-p", "air_threads=2", "-p", "sym_enable=0", "note", "60", "100", "0.3", "0.8"], "air60")
        m = re.search(r"peak ([-\d.]+|nan|inf) dBFS", err); self.assertTrue(m and "nan" not in err)
        self.assertGreater(float(m.group(1)), -60); self.assertLess(float(m.group(1)), 6)

    def test_grid_is_converged_in_its_band(self):
        """the 11 kHz and 22 kHz grids must agree on the radiation of a low note (below the lower crossover)"""
        lv = []
        for rate in (11025, 22050):
            wav, _ = render(["-p", "air_enable=1", "-p", f"air_rate={rate}", "-p", "sym_enable=0", "-p", "mech_enable=0", "note", "48", "90", "0.4", "0.6"], f"conv{rate}")
            lv.append(tone(wav, 130.81, 0.1, 0.5, 4.0))
        self.assertLess(abs(lv[0] - lv[1]), 3.0, lv)

    def test_precomputed_radiation_matches_stepped_grid(self):
        """air_enable=2 (responses by reciprocity, convolved) must reproduce the stepped grid (air_enable=1)"""
        common = ["-p", "air_rate=11025", "-p", "sym_enable=0", "-p", "air_threads=2", "note", "48", "90", "0.3", "0.5"]
        env = dict(os.environ, PIANNY_CACHE=os.path.join(ROOT, "out", "test", "cache"))
        a, _ = render(["-p", "air_enable=1"] + common, "stepped", env); b, _ = render(["-p", "air_enable=2", "-p", "air_block=256"] + common, "precomp", env)
        x, y = read_wav(a), read_wav(b)
        n = min(len(x), len(y)); e = sum((x[i] - y[i]) ** 2 for i in range(n)); r = sum(x[i] ** 2 for i in range(n))
        self.assertLess(10 * math.log10(e / r), -30.0)

    def test_action_noise_does_not_ring(self):
        """high-frequency case noise dies in milliseconds (no metallic clank): 0.2-0.5 s after a released treble note it is far below the strike"""
        on, _ = render(["-p", "sym_enable=0", "note", "96", "90", "0.1", "0.8"], "ring_on"); off, _ = render(["-p", "sym_enable=0", "-p", "mech_enable=0", "note", "96", "90", "0.1", "0.8"], "ring_off")
        def band4k(w):
            out = subprocess.run([ANALYZE, "onset", w], capture_output=True, text=True).stdout.splitlines()
            rows = [l.split() for l in out if l.strip().startswith("200..500")]
            return float(rows[0][-2])
        self.assertLess(band4k(on) - band4k(off), 10.0, "case noise rings on after the key was released")

class Fidelity(unittest.TestCase):
    """compare against the recorded Steinway when the reference files are present"""
    REF = os.path.join(ROOT, "refs", "iowa", "Piano.mf.C4.aiff")
    @unittest.skipUnless(os.path.exists(REF), "run tools/fetch_refs.sh to enable")
    def test_c4_mf_against_recording(self):
        wav, _ = render(["note", "60", "80", "12", "12"], "fid_c4")
        out = subprocess.run([ANALYZE, "compare", self.REF, wav, "60", "0"], capture_output=True, text=True).stdout
        kv = dict(re.findall(r"(\w+)=(\S+)", [l for l in out.splitlines() if l.startswith("RESULT")][-1]))
        self.assertLess(float(kv["Bdb"]), 2.0); self.assertLess(float(kv["f0c"]), 10)

if __name__ == "__main__":
    unittest.main(verbosity=2 if "-v" in sys.argv else 1)
