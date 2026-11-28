#!/bin/bash
# A-005 on a CPU pod that mounts the network volume: 4 sessions x (A0, A0r, A1s, B1) with Kimi K3.1 Pro, in two waves
# of 8 processes (sessions 0-1, then 2-3) to limit endpoint concurrency; runs written to R/runs/a005. Usage: launch_a005.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/a005
for wave in "0 1" "2 3"; do
  for s in $wave; do
    for c in A0 A0r A1s B1; do
      FH_API_BASE=https://api.runpod.ai/v2/moonshot-kimi/openai/v1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
        setsid nohup $R/venv/bin/python session.py --config ../../configs/a005.yaml --task peg_in_hole_hard_ood --cond $c \
        --block sessions --session $s --out $R/runs/a005 > $R/logs/a005/${c}_s$s.log 2>&1 < /dev/null &
    done
  done
  sleep 30
  while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
  echo "wave $wave finished"
done
echo "A-005 sessions finished"
