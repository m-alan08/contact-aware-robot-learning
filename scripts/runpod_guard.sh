#!/bin/bash
# Pod-side guard: terminates THIS RunPod pod with the pod's own injected key, so no laptop or agent has to stay awake.
#   runpod_guard.sh MAX_MIN IDLE_MIN cmd...   run cmd; terminate when it exits, after MAX_MIN minutes, or after
#                                             IDLE_MIN minutes of GPU utilization under 5% (IDLE_MIN 0 = no idle check)
# Two uses:
#   boot TTL  (pod start command): runpod_guard.sh 180 0 sleep infinity      -> dies at 3 h even if nothing else runs
#   job       (detached on the pod): setsid nohup runpod_guard.sh 90 10 bash run_gpu.sh G1 > /workspace/guard.log 2>&1 &
# Verified 2026-11-28: podTerminate on api.runpod.io/graphql with RUNPOD_API_KEY terminates the pod it runs in
# (rest.runpod.io does not resolve from inside pods). GUARD_DRY=1 prints instead of terminating (tests).
set -u
MAX=$1
IDLE=$2
shift 2

die() {
  echo "$(date -u +%FT%TZ) terminate: $1"
  kill "$JOB" 2>/dev/null
  sync
  if [ "${GUARD_DRY:-}" = 1 ]; then exit 0; fi
  curl -sS -m 30 https://api.runpod.io/graphql -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" \
    -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}"
  sleep 600
  exit 1
}

"$@" &
JOB=$!
T0=$(date +%s)
idle=0
while kill -0 $JOB 2>/dev/null; do
  sleep 60
  [ $(( ($(date +%s) - T0) / 60 )) -ge "$MAX" ] && die "time cap $MAX min"
  if [ "$IDLE" -gt 0 ]; then
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -1)
    if [ "$u" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -ge "$IDLE" ] && die "GPU idle $IDLE min"
  fi
done
wait $JOB
die "job exited ($?)"
