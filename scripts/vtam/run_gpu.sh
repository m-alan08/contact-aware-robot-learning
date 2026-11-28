#!/bin/bash
# GPU stages of C-001 / D-001 (pre-registered in WORKSPACE.md). Run on a 1-GPU pod with the network volume at /workspace,
# after setup_volume.sh. Usage: run_gpu.sh smoke|G0|G1|G2|D2|C2|C4|C6
#   G0  chip: profile, full and latefuse arms (5 windows, 3 warmup + 10 timed repeats, action steps 10 and 5)
#   G1  chip: intervene, full and latefuse arms (40 windows from 5 episodes, 4 sampler seeds)
#   G2  peel and wipe: G0 + G1 for each
#   D2  chip and wipe, full arm: profile at 10, 5, 3, 2 and 1 action steps (D-002)
#   C2  chip and wipe, full arm: current-touch rows swapped per layer group, validation episodes (C-002)
#   C4  chip and wipe, full arm: current-touch vs same-size current-camera rows, all 8 episodes (C-004)
#   C6  peel, full arm: the C4 run on peel (C-006)
# Each run writes /workspace/out/<mode>_<task>_<arm>/ (skipped if it exists) and appends a line to
# /workspace/out/gpu_ledger.csv: stage, run, start, end, seconds, exit code. Failed runs stay in the ledger.
set -uo pipefail
W=/workspace
A=$W/assets
PY=$W/venv-vtam/bin/python
P=$W/car/scripts/vtam/pilot.py
export VTAM_ROOT=$W/VTAM
declare -A CFG=([chip]=chip_pick_and_place [peel]=cucumber_peeling [wipe]=whiteboard_wiping)
declare -A CK=([chip]=chip/step_30000 [peel]=cucumber_peel/step_50000 [wipe]=hard_wipe/step_30000)
declare -A EPS=([chip]="0 20 40 60 80" [peel]="0 12 24 36 48" [wipe]="0 21 42 63 84")   # analysis episodes (download.sh)
declare -A VAL=([chip]="10 50 90" [peel]="6 30 54" [wipe]="10 52 95")                     # held-back validation episodes
mkdir -p $W/out
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >> $W/out/gpu_info.txt

run() {  # stage task arm mode [pilot args]
  local st=$1 t=$2 arm=$3 mode=$4
  shift 4
  local yml=stage2_vtam.yaml
  [ $arm = latefuse ] && yml=ablation_tactile_vae_to_expert.yaml
  local set=${EPS[$t]}
  [ $st = C2 ] && set=${VAL[$t]}
  [ $st = C4 ] && set="${EPS[$t]} ${VAL[$t]}"
  local ep=$(for e in $set; do printf "%s/data/%s/data/chunk-000/episode_%06d.parquet " $A $t $e; done)
  local pre=""
  case $st in smoke) pre=smoke_ ;; D2) pre=d2_ ;; C2) pre=c2_ ;; C4) pre=c4_ ;; esac
  local out=$W/out/$pre${mode}_${t}_${arm}
  [ -d $out ] && { echo "skip $out (exists)"; return; }
  local t0=$(date +%s)
  $PY $P $mode --arm $arm --config $W/VTAM/configs/real_world/${CFG[$t]}/$yml \
    --ckpt $A/ckpt/$arm/${CK[$t]}/diffusion_pytorch_model.safetensors --ltx $A/ltx --prompt_file $A/prompt_$t.pt \
    --device cuda --episodes $ep --mem_stride 20 --wm_seeds 42 43 --seeds 42 43 44 45 --out $out "$@" > $out.log 2>&1
  local rc=$?
  echo "$st,$(basename $out),$t0,$(date +%s),$(( $(date +%s) - t0 )),$rc" >> $W/out/gpu_ledger.csv
  echo "$(basename $out) exit $rc"; tail -4 $out.log
}

stage() {  # stage task
  for arm in full latefuse; do run $1 $2 $arm profile --n_windows 5 --low_steps 5 --warmup 3 --repeats 10; done
  for arm in full latefuse; do run $1 $2 $arm intervene --n_windows 40; done
}

case $1 in
  smoke) run smoke chip full intervene --n_windows 5 ;;  # every intervene/feature code path on the real weights, before G1
  G0) for arm in full latefuse; do run G0 chip $arm profile --n_windows 5 --low_steps 5 --warmup 3 --repeats 10; done ;;
  G1) for arm in full latefuse; do run G1 chip $arm intervene --n_windows 40; done ;;
  G2) stage G2 peel; stage G2 wipe ;;
  D2) for t in chip wipe; do run D2 $t full profile --n_windows 5 --low_steps 5 3 2 1 --warmup 3 --repeats 10; done ;;  # D-002
  C2) for t in chip wipe; do run C2 $t full localize --n_windows 24 --layer_seed 0 --n_random 6; done ;;  # C-002, validation episodes
  C4) for t in chip wipe; do run C4 $t full specific --n_windows 32; done ;;  # C-004, 4 windows in each of 8 episodes
  C6) run C4 peel full specific --n_windows 32 ;;  # C-006: C-004 on peel
  *) echo "usage: run_gpu.sh smoke|G0|G1|G2|D2|C2|C4|C6"; exit 2 ;;
esac
echo STAGE_DONE $1
