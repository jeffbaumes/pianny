#!/bin/sh
# Download reference piano recordings (University of Iowa Musical Instrument
# Samples, Steinway grand, free for any use) into refs/iowa/.
# Usage: tools/fetch_refs.sh [notes...]   (default: a spread across the keyboard)
cd "$(dirname "$0")/.." || exit 1
mkdir -p refs/iowa
BASE="https://theremin.music.uiowa.edu/sound%20files/MIS/Piano_Other/piano"
NOTES="${*:-A0 C1 G1 C2 G2 C3 G3 C4 G4 C5 G5 C6 C7}"
for d in pp mf ff; do
  for n in $NOTES; do
    f="Piano.$d.$n.aiff"
    [ -s "refs/iowa/$f" ] && continue
    curl -sfL -m 180 -o "refs/iowa/$f" "$BASE/$f" || echo "FAILED $f" &
    # throttle to 6 parallel transfers
    while [ "$(jobs -r | wc -l)" -ge 6 ]; do sleep 0.2; done
  done
done
wait
ls refs/iowa | wc -l
