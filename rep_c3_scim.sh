#!/bin/bash
# SCimilarity (plan 10): embeddings once per atlas (GPU, ~/scgpt-venv), then exact + OPQ16 rows for every c3 run
# via c3_scgpt.py --name SCimilarity -> results/c3*/scim_s*_r*.csv. Resumable; nothing else heavy meanwhile (timings).
# MODEL: directory holding encoder.ckpt, gene_order.tsv, layer_sizes.json, label_ints.csv
set -o pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:?set MODEL to the extracted SCimilarity model directory}
for atlas in ts:data/ts/all_cells.h5ad:data/processed/ts10x_hvg2000.h5ad hlca:data/hlca/core.h5ad:data/processed/hlca_hvg2000_s0.h5ad; do
  IFS=: read -r name raw prepped <<< "$atlas"
  out=data/processed/scim_${name}.npz
  [ -f "$out" ] && continue
  echo "=== embed $name"
  /usr/bin/time -f "peak %M KB, %e s" "${SCGPT_PYTHON:-python3}" -I scim_embed.py "$raw" "$prepped" "$MODEL" "$out" 2>&1 \
    | grep -vE "^rows|[Ww]arn" || { echo FAILED; exit 1; }
  [ -f "$out" ] || { echo "FAILED (no output)"; exit 1; }
done
run() {  # name prefix outdir
  local name=$1 prefix=$2 outdir=$3
  for split in 0 1 2; do
    local f=data/processed/${prefix}_s${split}.h5ad
    [ "$name" = ts ] && [ "$split" = 0 ] && f=data/processed/ts10x_hvg2000.h5ad
    for seed in 0 1; do
      local out=$outdir/scim_s${split}_r${seed}.csv
      [ -f "$out" ] && continue
      echo "=== scim rows $name split $split seed $seed"
      "${PYTHON:-python3}" -I c3_scgpt.py "$f" data/processed/scim_${name}.npz "$out" --seed "$seed" --name SCimilarity 2>&1 \
        | grep -v -i warn || { echo FAILED; exit 1; }
      [ -f "$out" ] || { echo "FAILED (no output)"; exit 1; }
    done
  done
}
run hlca hlca_hvg2000 results/c3_hlca
run ts ts10x_hvg2000 results/c3
echo "scim files: ts $(ls results/c3/scim_s?_r?.csv 2>/dev/null | wc -l)/6, hlca $(ls results/c3_hlca/scim_s?_r?.csv 2>/dev/null | wc -l)/6"
echo C3_SCIM_DONE
