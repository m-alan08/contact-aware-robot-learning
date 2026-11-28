#!/bin/bash
# A/B-002 on a CPU pod: one process per bucket x condition x session (5 x 3 x 2 = 30). Logs in /workspace/logs/a002.
set -euo pipefail
cd /workspace/car/scripts/forceharness
mkdir -p /workspace/logs/a002
PY=/workspace/venv/bin/python
for task in $($PY -c "import yaml; print(' '.join(yaml.safe_load(open('../../configs/a002.yaml'))['tasks']))"); do
  for s in 0 1; do
    for c in A0 A1 B1; do
      MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa setsid nohup $PY session.py --config ../../configs/a002.yaml --task $task \
        --cond $c --block sessions --session $s --out /workspace/runs/a002/$task \
        > /workspace/logs/a002/${task}_${c}_s$s.log 2>&1 < /dev/null &
    done
  done
done
