#!/bin/bash
# C3 fair-setting reruns (c3_fix.py) (plan 10): c3_fix.py on the same 3 splits x 2 seeds -> results/c3*/resid_s*_r*.csv.
# stops at the first failure. Timing rows are only valid if nothing else heavy runs meanwhile.
set -o pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
run() {  # name prefix outdir
  local name=$1 prefix=$2 outdir=$3
  for split in 0 1 2; do
    local f=data/processed/${prefix}_s${split}.h5ad
    [ "$name" = ts ] && [ "$split" = 0 ] && f=data/processed/ts10x_hvg2000.h5ad
    for seed in 0 1; do
      local out=$outdir/resid_s${split}_r${seed}.csv
      [ -f "$out" ] && continue
      echo "=== $name split $split seed $seed"
      /usr/bin/time -f "peak %M KB, %e s" $PY -I c3_fix.py "$f" "$out" --seed "$seed" --resid \
        --check "$outdir/c3_s${split}_r${seed}_pertype.csv" 2>&1 | grep -vE "WARNING|^ *[0-9]+ +(PCA80|gene) " \
        | grep -E "check|peak|Error|assert|Traceback|space" || { echo FAILED; exit 1; }
      [ -f "$out" ] || { echo "FAILED (no output)"; exit 1; }
    done
  done
}
run hlca hlca_hvg2000 results/c3_hlca
run ts ts10x_hvg2000 results/c3
echo "resid files: ts $(ls results/c3/resid_s?_r?.csv 2>/dev/null | wc -l)/6, hlca $(ls results/c3_hlca/resid_s?_r?.csv 2>/dev/null | wc -l)/6"
echo C3_RESID_DONE
