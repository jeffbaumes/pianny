#!/usr/bin/env python3 -I
"""Generate demonstration scores in scores/ (text format understood by bin/render)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(ROOT, "scores"), exist_ok=True)

def write(name, lines):
    with open(os.path.join(ROOT, "scores", name), "w") as f: f.write("\n".join(lines) + "\n")

# 1. dynamics: C4 at increasing velocity, then C2 and C6
L = ["# C4 from ppp to fff, then C2 and C6 at three dynamics"]
t = 0.0
for note in (60, 36, 84):
    for vel in (16, 32, 48, 64, 80, 96, 112, 127):
        L += [f"{t:.2f} on {note} {vel}", f"{t + 2.0:.2f} off {note}"]; t += 2.6
write("dynamics.txt", L + [f"{t + 3:.2f} end"])

# 2. chromatic scale over the keyboard, no pedal (checks every string/hammer)
L = ["# chromatic run A0 .. C8, mf"]
t = 0.0
for note in range(21, 109):
    L += [f"{t:.3f} on {note} 80", f"{t + 0.22:.3f} off {note}"]; t += 0.25
write("chromatic.txt", L + [f"{t + 4:.2f} end"])

# 3. chords + sustain pedal changes
chords = [(36, 48, 55, 60, 64, 67, 72), (33, 45, 52, 57, 60, 64, 69), (29, 41, 53, 57, 60, 65, 69), (31, 43, 55, 59, 62, 65, 71), (36, 48, 55, 60, 64, 67, 76)]
L = ["# slow chord progression: arpeggiated, sustain pedal re-pedalled on each chord"]
t = 0.0
for ch in chords:
    L.append(f"{t:.2f} ped sustain 1")
    for k, n in enumerate(ch): L.append(f"{t + 0.09 * k:.2f} on {n} {50 + 6 * k}")
    for n in ch: L.append(f"{t + 2.2:.2f} off {n}")
    L.append(f"{t + 3.0:.2f} ped sustain 0"); t += 3.15
write("chords_pedal.txt", L + [f"{t + 3:.2f} end"])

# 4. pedal showcase: same phrase with no pedal / sustain / half pedal / una corda / sostenuto
phrase = [(60, 0.0), (64, 0.35), (67, 0.7), (72, 1.05), (67, 1.4), (64, 1.75), (60, 2.1)]
L = ["# same phrase five ways: dry, sustain, half pedal, una corda, sostenuto (held bass chord then dry melody)"]
t = 0.0
def play(t0, ped=None, extra=None):
    out = []
    if ped: out += ped(t0)
    for n, o in phrase: out += [f"{t0 + o:.2f} on {n} 72", f"{t0 + o + 0.3:.2f} off {n}"]
    return out
L += play(t)                       ; t += 6
L += play(t, lambda a: [f"{a:.2f} ped sustain 1", f"{a + 3.4:.2f} ped sustain 0"]) ; t += 6
L += play(t, lambda a: [f"{a:.2f} ped sustain 0.45", f"{a + 3.4:.2f} ped sustain 0"]) ; t += 6
L += play(t, lambda a: [f"{a:.2f} ped una 1", f"{a + 3.4:.2f} ped una 0"]) ; t += 6
# sostenuto: strike a low chord, press sostenuto, release the keys: the chord rings, later notes are damped normally
L += [f"{t:.2f} on 36 70", f"{t:.2f} on 43 70", f"{t:.2f} on 52 70", f"{t + 0.3:.2f} ped sost 1", f"{t + 0.5:.2f} off 36", f"{t + 0.5:.2f} off 43", f"{t + 0.5:.2f} off 52"]
for n, o in phrase: L += [f"{t + 0.9 + o:.2f} on {n} 72", f"{t + 0.9 + o + 0.3:.2f} off {n}"]
L += [f"{t + 5:.2f} ped sost 0"]
t += 9
write("pedals.txt", L + [f"{t + 2:.2f} end"])

# 5. sympathetic resonance A/B
write("sympathetic_test.txt", ["# silently hold C4 G4 C5, strike C3 hard, release it after 0.5 s: held strings ring in sympathy",
    "0.0 hold 60", "0.0 hold 67", "0.0 hold 72", "0.5 on 48 100", "1.0 off 48", "9.0 end"])
write("sympathetic_control.txt", ["# control for sympathetic_test: same strike, no held keys", "0.5 on 48 100", "1.0 off 48", "9.0 end"])
print("wrote scores/")
