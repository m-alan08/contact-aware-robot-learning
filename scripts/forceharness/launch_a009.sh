#!/bin/bash
# A-009 on a CPU pod that mounts the network volume: weight_sort x 2 sessions x (A0, A0r, A1s) with Kimi K3.1 Pro, one
# wave of 6; runs written to R/runs/a009/weight_sort. Usage: launch_a009.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/a009
for s in 0 1; do
  for c in A0 A0r A1s; do
    FH_API_BASE=https://api.runpod.ai/v2/moonshot-kimi/openai/v1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
      setsid nohup $R/venv/bin/python session.py --config ../../configs/a009.yaml --task weight_sort --cond $c \
      --block sessions --session $s --out $R/runs/a009/weight_sort > $R/logs/a009/weight_sort_${c}_s$s.log 2>&1 < /dev/null &
  done
done
sleep 30
while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
echo "A-009 sessions finished"
