#!/bin/sh
# Re-fit the radiation / per-note level voicing (src/voicing.def) against the training recordings.
# Usage: tools/recalibrate.sh [iterations]      (the felt/hammer tables and loss parameters are fitted by hammer_*.py / decay_opt.py)
cd "$(dirname "$0")/.." || exit 1
TRAIN=24,28,31,36,40,43,48,52,55,60,64,67,72,76,79,84,88,91,96,103
N="${1:-4}"
for it in $(seq 1 "$N"); do
  make >/dev/null 2>&1
  python3 -I tools/calib.py measure --dyn mf --notes "$TRAIN" --tag recal$it -p sym_enable=0 > out/recal$it.txt 2>&1
  echo "iteration $it: $(grep 'mean mf' out/recal$it.txt)"
  python3 -I tools/calib.py voicing --tag recal$it --write --damp 0.8 > /dev/null
done
make >/dev/null 2>&1
