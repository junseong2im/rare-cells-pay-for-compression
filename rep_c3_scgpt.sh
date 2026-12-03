#!/bin/bash
# After rep_c3.sh: scGPT embeddings once per atlas (GPU, ~/scgpt-venv), then scGPT rows for every c3 run.
# Skips existing outputs (resumable). Do not run while rep_c3.sh is running (timings).
cd "$(dirname "$0")"
for atlas in ts:data/processed/ts10x_hvg2000.h5ad hlca:data/processed/hlca_hvg2000_s0.h5ad; do
  name=${atlas%%:*} f=${atlas#*:} out=data/processed/scgpt_${name}.npz
  [ -f "$out" ] && continue
  echo "=== embed $name"
  /usr/bin/time -f "peak %M KB, %e s" "${SCGPT_PYTHON:-python3}" -I scgpt_embed.py "$f" "$out" 2>&1 \
    | tr '\r' '\n' | grep -E "match|cells|wrote|peak|Error|Traceback|assert"
done
run() {  # name prefix outdir
  local name=$1 prefix=$2 outdir=$3
  for split in 0 1 2; do
    local f=data/processed/${prefix}_s${split}.h5ad
    [ "$name" = ts ] && [ "$split" = 0 ] && f=data/processed/ts10x_hvg2000.h5ad
    for seed in 0 1; do
      local out=$outdir/scgpt_s${split}_r${seed}.csv
      [ -f "$out" ] && continue
      echo "=== scgpt rows $name split $split seed $seed"
      "${PYTHON:-python3}" -I c3_scgpt.py "$f" data/processed/scgpt_${name}.npz "$out" --seed "$seed" 2>&1 \
        | grep -v -i warn
    done
  done
}
run ts ts10x_hvg2000 results/c3
run hlca hlca_hvg2000 results/c3_hlca
echo C3_SCGPT_DONE
