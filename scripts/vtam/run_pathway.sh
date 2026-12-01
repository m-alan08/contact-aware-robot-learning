#!/bin/bash
# C-007 GPU runs (docs/tactile_wam/TOUCH_PATHWAY.md). Same pod, volume and paths as run_gpu.sh (after setup_volume.sh).
# Usage: run_pathway.sh dry|smoke|chip|wipe
#   dry    CPU: plan.json for chip (windows per phase, donors, action-call count, GPU-h estimate). No model.
#   smoke  chip, 4 windows round-robin over episodes: every code path on the real weights, plus the hook check (~5 min)
#   chip   chip, 8 episodes (C-004's set), 2 windows per contact phase per episode (~1 GPU-h on a 4090)
#   wipe   wipe, same (phase labels unreliable on wipe: phase-independent readouts only; EXPERIMENT_QUEUE.md item 4)
# Writes /workspace/out/c7_<stage>_<task>/ and a ledger line. A preempted run resumes: rerun the same stage.
set -uo pipefail
W=/workspace
A=$W/assets
PY=$W/venv-vtam/bin/python
export VTAM_ROOT=$W/VTAM
declare -A CFG=([chip]=chip_pick_and_place [wipe]=whiteboard_wiping)
declare -A CK=([chip]=chip/step_30000 [wipe]=hard_wipe/step_30000)
declare -A EPS=([chip]="0 20 40 60 80 10 50 90" [wipe]="0 21 42 63 84 10 52 95")   # C-004 / E1 episodes
mkdir -p $W/out

run() {  # stage task [extra args]
  local st=$1 t=$2
  shift 2
  local ep=$(for e in ${EPS[$t]}; do printf "%s/data/%s/data/chunk-000/episode_%06d.parquet " $A $t $e; done)
  local out=$W/out/c7_${st}_${t}
  local res=""
  [ -d $out ] && res="--resume"
  local t0=$(date +%s)
  $PY $W/car/scripts/vtam/pathway.py --config $W/VTAM/configs/real_world/${CFG[$t]}/stage2_vtam.yaml \
    --ckpt $A/ckpt/full/${CK[$t]}/diffusion_pytorch_model.safetensors --ltx $A/ltx --prompt_file $A/prompt_$t.pt \
    --device cuda --episodes $ep --mem_stride 20 --wm_seeds 42 43 --seeds 42 43 44 45 --per_phase 2 --out $out $res "$@" \
    >> $out.log 2>&1
  local rc=$?
  echo "C7_$st,$(basename $out),$t0,$(date +%s),$(( $(date +%s) - t0 )),$rc" >> $W/out/gpu_ledger.csv
  echo "$(basename $out) exit $rc"; tail -4 $out.log
}

case $1 in
  dry) run dry chip --dry_plan ;;
  smoke) run smoke chip --max_windows 4 ;;
  chip) run main chip ;;
  wipe) run main wipe ;;
  *) echo "usage: run_pathway.sh dry|smoke|chip|wipe"; exit 2 ;;
esac
echo STAGE_DONE $1
