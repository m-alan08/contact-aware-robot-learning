#!/bin/bash
# A-004 on a CPU pod that mounts the network volume: one session each of A0, A1s and B1 with Kimi K3.1 Pro, runs
# written to R/runs/a004, then wait for them so runpod_guard.sh can terminate the pod. Usage: launch_a004.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/a004
for c in A0 A1s B1; do
  FH_API_BASE=https://api.runpod.ai/v2/moonshot-kimi/openai/v1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
    setsid nohup $R/venv/bin/python session.py --config ../../configs/a004.yaml --task peg_in_hole_hard_ood --cond $c \
    --block sessions --session 0 --out $R/runs/a004 > $R/logs/a004/${c}_s0.log 2>&1 < /dev/null &
done
sleep 30
while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
echo "A-004 sessions finished"
