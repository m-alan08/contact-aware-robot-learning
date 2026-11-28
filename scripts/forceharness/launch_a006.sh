#!/bin/bash
# A-006 on a CPU pod that mounts the network volume: 6 sessions x (A0, A0r, A1s) with Kimi K3.1 Pro, in two waves of
# 9 processes (sessions 0-2, then 3-5); runs written to R/runs/a006. Usage: launch_a006.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/a006
for wave in "0 1 2" "3 4 5"; do
  for s in $wave; do
    for c in A0 A0r A1s; do
      FH_API_BASE=https://api.runpod.ai/v2/moonshot-kimi/openai/v1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
        setsid nohup $R/venv/bin/python session.py --config ../../configs/a006.yaml --task peg_in_hole_hard_ood --cond $c \
        --block sessions --session $s --out $R/runs/a006 > $R/logs/a006/${c}_s$s.log 2>&1 < /dev/null &
    done
  done
  sleep 30
  while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
  echo "wave $wave finished"
done
echo "A-006 sessions finished"
