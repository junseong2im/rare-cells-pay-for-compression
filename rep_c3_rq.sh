#!/bin/bash
# C3 post hoc RQ rows (plan 9.4a): c3_rq.py on the same 3 splits x 2 seeds as rep_c3.sh -> results/c3*/rq_s*_r*.csv.
# Each run asserts PCA80 exact / PQ10 reproduce its c3 run. Skips existing outputs (resumable).
# Timing rows are only valid if nothing else runs meanwhile. Prints a file count at the end (failures are not fatal).
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
run() {  # name prefix outdir
  local name=$1 prefix=$2 outdir=$3
  for split in 0 1 2; do
    local f=data/processed/${prefix}_s${split}.h5ad
    [ "$name" = ts ] && [ "$split" = 0 ] && f=data/processed/ts10x_hvg2000.h5ad
    for seed in 0 1; do
      local out=$outdir/rq_s${split}_r${seed}.csv
      [ -f "$out" ] && continue
      echo "=== $name split $split seed $seed"
      /usr/bin/time -f "peak %M KB, %e s" $PY -I c3_rq.py "$f" "$out" --seed "$seed" \
        --check "$outdir/c3_s${split}_r${seed}_pertype.csv" 2>&1 | grep -E "check|RQ|peak|Error|assert|Traceback"
    done
  done
}
run ts ts10x_hvg2000 results/c3
run hlca hlca_hvg2000 results/c3_hlca
echo "rq files: ts $(ls results/c3/rq_s?_r?.csv 2>/dev/null | wc -l)/6, hlca $(ls results/c3_hlca/rq_s?_r?.csv 2>/dev/null | wc -l)/6"
echo C3_RQ_DONE
