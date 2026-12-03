#!/bin/bash
# Replication batch: 3 donor splits x 2 seeds per dataset (Tabula Sapiens, then HLCA core).
# TS split 0 reuses the first prepped file. Skips outputs that already exist, so it can be re-run after a stop.
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

run_dataset() {  # name src prefix outdir
  local name=$1 src=$2 prefix=$3 outdir=$4
  for split in 0 1 2; do
    local f=data/processed/${prefix}_s${split}.h5ad
    [ "$name" = ts ] && [ "$split" = 0 ] && f=data/processed/ts10x_hvg2000.h5ad
    [ -f "$f" ] || $PY -I prep_data.py "$src" "$f" "$split" "$name" 2>&1 | grep -v -i warn | grep -v " rows "
    for seed in 0 1; do
      local out=$outdir/pilot_s${split}_r${seed}.csv
      [ -f "$out" ] && continue
      echo "=== $name split $split seed $seed"
      /usr/bin/time -f "peak %M KB, %e s" $PY -I pilot.py "$f" "$out" --seed "$seed" 2>&1 | grep -v -i warn
    done
  done
}

run_dataset ts data/ts/all_cells.h5ad ts10x_hvg2000 results/rep
run_dataset hlca data/hlca/core.h5ad hlca_hvg2000 results/rep_hlca
ls -l results/rep/ results/rep_hlca/
echo BATCH_DONE
