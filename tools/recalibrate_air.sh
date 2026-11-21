#!/bin/sh
# Fit the residual voicing (arad_db*, alvl_db*) of the 3D air model against the training recordings, with the precomputed
# radiation (air_enable=2).  Usage: tools/recalibrate_air.sh [iterations] [air_rate]
cd "$(dirname "$0")/.." || exit 1
TRAIN=24,28,31,36,40,43,48,52,55,60,64,67,72,76,79,84,88,91,96,103
N="${1:-4}"; RATE="${2:-44100}"
make >/dev/null 2>&1
# build the radiation cache once before the parallel renders (they would all compute it)
./bin/render -p air_enable=2 -p air_rate="$RATE" -o /dev/null note 60 80 0.1 0.2 >/dev/null 2>&1
for it in $(seq 1 "$N"); do
  make >/dev/null 2>&1
  python3 -I tools/calib.py measure --dyn mf --notes "$TRAIN" --dur 3 --tag air_recal$it -p sym_enable=0 -p air_enable=2 -p air_rate="$RATE" > out/air_recal$it.txt 2>&1
  echo "iteration $it: $(grep 'mean mf' out/air_recal$it.txt)"
  python3 -I tools/calib.py voicing --tag air_recal$it --prefix a --write --damp 0.8 > /dev/null
done
make >/dev/null 2>&1
