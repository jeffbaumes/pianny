#!/bin/sh
# Fit the hammer in each register (sequentially; each fit uses all cores).
cd "$(dirname "$0")/.." || exit 1
for reg in "24,28,31:A" "36,40,43:B" "48,52,55:C" "60,64,67:D" "72,76,79:E" "84,88,91:F" "96,103,108:G"; do
  notes="${reg%%:*}"; tag="${reg##*:}"
  python3 -I tools/hammer_fixed.py --notes "$notes" --tag "$tag" -p long_enable=0 > "out/hopt_$tag.log" 2>&1
done
echo done > out/hopt_done
