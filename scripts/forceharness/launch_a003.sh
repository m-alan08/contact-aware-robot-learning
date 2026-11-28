#!/bin/bash
# A-003 on a CPU pod that mounts the network volume: 4 sessions x (A0, A0r, A1s) = 12 processes, runs written to
# R/runs/a003 on the volume, then wait for them so runpod_guard.sh can terminate the pod. Usage: launch_a003.sh R
set -uo pipefail
R=$1
cd $R/car/scripts/forceharness
mkdir -p $R/logs/a003
for s in 0 1 2 3; do
  for c in A0 A0r A1s; do
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa setsid nohup $R/venv/bin/python session.py --config ../../configs/a003.yaml \
      --task peg_in_hole_hard_ood --cond $c --block sessions --session $s --out $R/runs/a003 \
      > $R/logs/a003/${c}_s$s.log 2>&1 < /dev/null &
  done
done
sleep 30
while pgrep -f '[s]ession.py' > /dev/null; do sleep 60; done
echo "A-003 sessions finished"
