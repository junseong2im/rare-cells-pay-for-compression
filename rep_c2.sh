#!/bin/bash
# C2 gate: c2.py (baseline, balanced codebook training, oracle rerank) on the same 3 splits x 2 seeds as rep_batch.sh.
# Each run asserts its baseline reproduces the paired pilot run. Skips existing outputs (resumable).
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
run() {  # name prefix pilotdir outdir
  local name=$1 prefix=$2 pdir=$3 outdir=$4
  for split in 0 1 2; do
    local f=data/processed/${prefix}_s${split}.h5ad
    [ "$name" = ts ] && [ "$split" = 0 ] && f=data/processed/ts10x_hvg2000.h5ad
    for seed in 0 1; do
      local out=$outdir/c2_s${split}_r${seed}.csv
      [ -f "$out" ] && continue
      echo "=== $name split $split seed $seed"
      /usr/bin/time -f "peak %M KB, %e s" $PY -I c2.py "$f" "$out" --seed "$seed" \
        --check "$pdir/pilot_s${split}_r${seed}_pertype.csv" 2>&1 | grep -E "check|peak|Error|assert|Traceback"
    done
  done
}
run ts ts10x_hvg2000 results/rep results/c2
run hlca hlca_hvg2000 results/rep_hlca results/c2_hlca
echo C2_BATCH_DONE
