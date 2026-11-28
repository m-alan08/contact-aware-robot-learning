#!/bin/bash
# A-008 on a CPU pod that mounts the network volume: 2 buckets x 3 sessions x (A0, A0r, A1s) with Kimi K3.1 Pro, in
# two waves of 9 (stack_gentle, then wipe_hard); runs written to R/runs/a008/<task>. Usage: launch_a008.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/a008
for t in stack_gentle wipe_hard; do
  for s in 0 1 2; do
    for c in A0 A0r A1s; do
      FH_API_BASE=https://api.runpod.ai/v2/moonshot-kimi/openai/v1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
        setsid nohup $R/venv/bin/python session.py --config ../../configs/a008.yaml --task $t --cond $c \
        --block sessions --session $s --out $R/runs/a008/$t > $R/logs/a008/${t}_${c}_s$s.log 2>&1 < /dev/null &
    done
  done
  sleep 30
  while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
  echo "wave $t finished"
done
echo "A-008 sessions finished"
