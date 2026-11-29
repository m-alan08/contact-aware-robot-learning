#!/bin/bash
# V-001 on a CPU pod set up with setup_pod.sh (then `git -C R/car checkout claude/peg-completion-gate`), after V-000 said go.
# 12 sessions x 6 conditions in waves of 3 sessions (18 processes). Usage: launch_v001.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/v001
for wave in "0 1 2" "3 4 5" "6 7 8" "9 10 11"; do
  for s in $wave; do
    for c in A0 A0r B1 V1 V2 VO; do
      FH_API_BASE=https://api.runpod.ai/v2/moonshot-kimi/openai/v1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
        setsid nohup $R/venv/bin/python gate_session.py --config ../../configs/v001.yaml --cond $c --session $s \
        --out $R/runs/v001 > $R/logs/v001/${c}_s$s.log 2>&1 < /dev/null &
    done
  done
  sleep 30
  while pgrep -f '[g]ate_session.py' > /dev/null; do sleep 60; done
  echo "wave $wave finished"
done
