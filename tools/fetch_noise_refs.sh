#!/bin/sh
# Download recordings of the piano's non-tonal sounds and resonances (the Iowa set has none):
#   refs/salamander/  Salamander Grand Piano V3 (Yamaha C5, Alexander Holm, CC-BY 3.0, github.com/sfzinstruments/SalamanderGrandPiano)
#                     pedalD*/pedalU* sustain pedal down/up (no key), rel1..88 key-release noise, harm[S|V3|L]* string
#                     resonance on release, and a few note samples (velocity layers 4, 8, 12, 16) for the key-bottom thump
#   refs/maestro/     Maestro Concert Grand (Yamaha CF-3, Mats Helgesson, github.com/sfzinstruments/MatsHelgesson.MaestroConcertGrandPiano)
#                     mcg_e_* pedal and lid noises, mcr_* note release (damper landing) samples
# Decoded to 24-bit WAV next to the FLAC (needs `flac`).  About 40 MB.
cd "$(dirname "$0")/.." || exit 1
get() {   # url dest
  [ -s "$2" ] && return
  curl -sfL -m 180 -o "$2.flac" "$1" && flac -s -d -f -o "$2" "$2.flac" && rm -f "$2.flac" || echo "FAILED $1"
}
SB="https://raw.githubusercontent.com/sfzinstruments/SalamanderGrandPiano/master/Samples"
MB="https://raw.githubusercontent.com/sfzinstruments/MatsHelgesson.MaestroConcertGrandPiano/master/Samples"
mkdir -p refs/salamander refs/maestro
for f in pedalD1 pedalD2 pedalU1 pedalU2; do get "$SB/$f.flac" "refs/salamander/$f.wav" & done
for k in $(seq 1 88); do get "$SB/rel$k.flac" "refs/salamander/rel$k.wav" & while [ "$(jobs -r | wc -l)" -ge 8 ]; do sleep 0.2; done; done
for n in A0 C1 D#1 F#1 A1 C2 D#2 F#2 A2 C3 D#3 F#3 A3 C4 D#4 F#4 A4 C5 D#5 F#5 A5 C6; do
  for l in S V3 L; do get "$SB/harm$l$(echo $n | sed 's/#/%23/').flac" "refs/salamander/harm$l$n.wav" & done
  while [ "$(jobs -r | wc -l)" -ge 8 ]; do sleep 0.2; done
done
for n in A1 C3 C4 A4 C6; do
  for v in 4 8 12 16; do get "$SB/${n}v$v.flac" "refs/salamander/${n}v$v.wav" & done
  wait
done
for f in sp_mf sp_f spr_mf spr_f mp_mf mp_f mpr_mf mpr_f lc_mf lc_f lo_mf lo_f; do get "$MB/mcg_e_$f.flac" "refs/maestro/e_$f.wav" & done
for k in 033 045 048 057 060 069 072 084; do
  for d in mp mf f ff; do get "$MB/mcr_${d}_$k.flac" "refs/maestro/mcr_${d}_$k.wav" & done
  for d in mf f; do get "$MB/mcg_${d}_$k.flac" "refs/maestro/mcg_${d}_$k.wav" & done
  wait
done
wait
ls refs/salamander refs/maestro | wc -l
