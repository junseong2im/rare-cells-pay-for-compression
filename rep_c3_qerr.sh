#!/bin/bash
# C3 post hoc qerr / candidate-filter diagnostic (plan 9.4b): c3_qerr.py on seed 0 of each split, both atlases
# -> results/c3_qerr/{hlca,ts}_s*_r0.csv (+ _qerr). Skips existing outputs; stops at the first failed run.
set -o pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
run() {  # name prefix c2dir c3dir
  local name=$1 prefix=$2 c2dir=$3 c3dir=$4
  for split in 0 1 2; do
    local f=data/processed/${prefix}_s${split}.h5ad out=results/c3_qerr/${name}_s${split}_r0.csv
    [ "$name" = ts ] && [ "$split" = 0 ] && f=data/processed/ts10x_hvg2000.h5ad
    [ -f "$out" ] && continue
    echo "=== $name split $split seed 0"
    /usr/bin/time -f "peak %M KB, %e s" $PY -I c3_qerr.py "$f" "$out" --seed 0 \
      --c2 "$c2dir/c2_s${split}_r0_qerr.csv" --c3 "$c3dir/c3_s${split}_r0_pertype.csv" 2>&1 || { echo FAILED; exit 1; }
  done
}
run hlca hlca_hvg2000 results/c2_hlca results/c3_hlca
run ts ts10x_hvg2000 results/c2 results/c3
echo "qerr files: $(ls results/c3_qerr/*_r0.csv 2>/dev/null | wc -l)/6"
echo C3_QERR_DONE
