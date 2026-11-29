#!/bin/bash
# LLM session runs for R-002/R-003/R-004 on a CPU pod set up with scripts/forceharness/setup_pod.sh (then
# `git -C R/car checkout claude/autonomous-contact-reflexes`). Runs every arm of the config for sessions FIRST..LAST in
# waves of WAVE sessions (each wave = WAVE x n_arms processes; all arms of a session share its seeds). The agent key and
# endpoint go in R/ForceHarness/.env (FH_API_KEY, FH_API_BASE), as for A-006.
# Usage: launch_sessions.sh R CONFIG OUT_NAME FIRST LAST [WAVE]
#   e.g. launch_sessions.sh /workspace configs/r004_verification.yaml r004 0 11 3
set -uo pipefail
R=$1; CFG=$2; NAME=$3; FIRST=$4; LAST=$5; WAVE=${6:-3}
cd $R/car
ARMS=$($R/venv/bin/python -c "import yaml,sys; print(' '.join(a['name'] for a in yaml.safe_load(open('$CFG'))['arms']))")
mkdir -p $R/logs/$NAME
s=$FIRST
while [ $s -le $LAST ]; do
  for ((i = 0; i < WAVE && s <= LAST; i++, s++)); do
    for arm in $ARMS; do
      MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa setsid nohup $R/venv/bin/python scripts/reflex/reflex_session.py \
        --config $CFG --arm $arm --session $s --out $R/runs/$NAME > $R/logs/$NAME/${arm}_s$s.log 2>&1 < /dev/null &
    done
  done
  sleep 30
  while pgrep -f '[r]eflex_session.py' > /dev/null; do sleep 60; done
  echo "wave up to session $((s - 1)) finished"
done
echo "$NAME sessions $FIRST-$LAST finished"
