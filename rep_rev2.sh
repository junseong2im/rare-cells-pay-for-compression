#!/bin/bash
# Second-review add-ons: c3_rev2.py rows (gene permutation + PQ; 4-bit rows retrained on 65,536 cells) on all 12 runs
# -> results/c3*/rev2_*. One run after another (timings). Resumable; stops at the first failure.
set -o pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
file() {  # name prefix split
  [ "$1" = ts ] && [ "$3" = 0 ] && echo data/processed/ts10x_hvg2000.h5ad || echo data/processed/${2}_s${3}.h5ad
}
rev2() {  # name prefix outdir
  for split in 0 1 2; do for seed in 0 1; do
    local out=$3/rev2_s${split}_r${seed}.csv
    [ -f "$out" ] && continue
    echo "=== rev2 $1 split $split seed $seed"
    /usr/bin/time -f "peak %M KB, %e s" $PY -I c3_rev2.py "$(file $1 $2 $split)" "$out" --seed "$seed" \
      --check "$3/c3_s${split}_r${seed}_pertype.csv" 2>&1 | grep -vE "WARNING" \
      | grep -E "check|peak|Error|assert|Traceback|space|PCA80|gene" || { echo FAILED; exit 1; }
    [ -f "$out" ] || { echo "FAILED (no output)"; exit 1; }
  done; done
}
rev2 hlca hlca_hvg2000 results/c3_hlca
rev2 ts ts10x_hvg2000 results/c3
echo REV2_DONE
