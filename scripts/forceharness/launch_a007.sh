#!/bin/bash
# A-007 on a CPU pod that mounts the network volume: 3 buckets x 2 sessions x (A0, A0r, A1s) with Kimi K3.1 Pro, in
# two waves of 9 (session 0 of every bucket, then session 1); runs written to R/runs/a007/<task>. Usage: launch_a007.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/a007
for s in 0 1; do
  for t in stack_gentle wipe_hard door_latch; do
    for c in A0 A0r A1s; do
      FH_API_BASE=https://api.runpod.ai/v2/moonshot-kimi/openai/v1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
        setsid nohup $R/venv/bin/python session.py --config ../../configs/a007.yaml --task $t --cond $c \
        --block sessions --session $s --out $R/runs/a007/$t > $R/logs/a007/${t}_${c}_s$s.log 2>&1 < /dev/null &
    done
  done
  sleep 30
  while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
  echo "wave $s finished"
done
echo "A-007 sessions finished"
