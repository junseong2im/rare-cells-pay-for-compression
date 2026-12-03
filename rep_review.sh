#!/bin/bash
# Review add-ons (plan 10.4), one stage after another (timings): c3_review.py rows on 12 runs -> results/c3*/review_*,
# then scGPT re-embedded with each split's own HVGs (splits 2 and 3; split 1 already used its own), then the
# scGPT rows of those splits (old rows kept in external/diag/pre_review). Resumable; stops at the first failure.
set -o pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
file() {  # name prefix split
  [ "$1" = ts ] && [ "$3" = 0 ] && echo data/processed/ts10x_hvg2000.h5ad || echo data/processed/${2}_s${3}.h5ad
}
review() {  # name prefix outdir
  for split in 0 1 2; do for seed in 0 1; do
    local out=$3/review_s${split}_r${seed}.csv
    [ -f "$out" ] && continue
    echo "=== review $1 split $split seed $seed"
    /usr/bin/time -f "peak %M KB, %e s" $PY -I c3_review.py "$(file $1 $2 $split)" "$out" --seed "$seed" \
      --check "$3/c3_s${split}_r${seed}_pertype.csv" 2>&1 | grep -vE "WARNING" \
      | grep -E "check|peak|Error|assert|Traceback|space|PCA80|gene" || { echo FAILED; exit 1; }
    [ -f "$out" ] || { echo "FAILED (no output)"; exit 1; }
  done; done
}
review hlca hlca_hvg2000 results/c3_hlca
review ts ts10x_hvg2000 results/c3

for atlas in ts:ts10x_hvg2000:results/c3 hlca:hlca_hvg2000:results/c3_hlca; do
  IFS=: read name prefix outdir <<< "$atlas"
  for split in 1 2; do
    npz=data/processed/scgpt_${name}_s${split}.npz
    if [ ! -f "$npz" ]; then
      echo "=== embed $name split $split"
      /usr/bin/time -f "peak %M KB, %e s" "${SCGPT_PYTHON:-python3}" -I scgpt_embed.py "$(file $name $prefix $split)" \
        "$npz" 2>&1 | tr '\r' '\n' | grep -E "vocabulary|wrote|peak|Error|Traceback|assert"
      [ -f "$npz" ] || { echo "FAILED (no embedding)"; exit 1; }
      rm -f $outdir/scgpt_s${split}_r?.csv $outdir/scgpt_s${split}_r?_pertype.csv  # stale rows from split 1's HVGs
    fi
    for seed in 0 1; do
      out=$outdir/scgpt_s${split}_r${seed}.csv
      [ -f "$out" ] && continue
      echo "=== scgpt rows $name split $split seed $seed"
      $PY -I c3_scgpt.py "$(file $name $prefix $split)" "$npz" "$out" --seed "$seed" 2>&1 | grep -v -i warn
      [ -f "$out" ] || { echo "FAILED (no rows)"; exit 1; }
    done
  done
done
echo REVIEW_DONE
