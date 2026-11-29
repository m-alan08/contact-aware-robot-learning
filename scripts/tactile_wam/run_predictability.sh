#!/bin/bash
# Download the C-004 episodes (resumable), then run predictability.py. Usage: run_predictability.sh PYTHON
set -euo pipefail
PY=$1; ROOT=~/data/vtam; OUT=results/predictability
mkdir -p $OUT
for spec in "chip chip_tcp_in_state_lerobot c6a075e 0 20 40 60 80 10 50 90" "wipe wipe_tcp_in_state_lerobot b578ef7 0 21 42 63 84 10 52 95"; do
  set -- $spec; t=$1; repo=$2; rev=$3; shift 3
  for e in "$@"; do
    f=$ROOT/$t/data/chunk-000/$(printf "episode_%06d.parquet" $e); mkdir -p $(dirname $f)
    [ -s $f ] || curl -sfL -C - -o $f "https://huggingface.co/datasets/JensenYuan/$repo/resolve/$rev/data/chunk-000/$(basename $f)"
    echo "downloaded $f $(du -h $f | cut -f1)"
  done
done
ulimit -v 10000000 2>/dev/null || true
$PY scripts/tactile_wam/predictability.py --root $ROOT --out $OUT
