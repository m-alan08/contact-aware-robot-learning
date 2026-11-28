#!/bin/bash
# Set up a RunPod CPU pod (image python:3.11-bookworm) for Track A/B sessions under ROOT (e.g. /workspace, or a folder
# on a mounted network volume). Usage: setup_pod.sh ROOT. The agent key goes in ROOT/ForceHarness/.env (FH_API_KEY,
# FH_API_BASE); this script does not write it.
set -euo pipefail
R=$1
FH_SHA=733407c1ea90d8b474dff7809d9349d0f5f0b1d5
BRANCH=direction/low-compute-tactile
mkdir -p $R && cd $R
apt-get update -qq && apt-get install -y -qq libosmesa6   # GPU-less Linux: MuJoCo needs OSMesa (ForceHarness docs/hiddenphys.md)
pip install -q uv
git clone -q https://github.com/showlab/ForceHarness.git && git -C ForceHarness checkout -q $FH_SHA
git clone -q -b $BRANCH https://github.com/m-alan08/contact-aware-robot-learning.git car
uv venv -q -p 3.11 $R/venv
uv pip install -q --python $R/venv/bin/python -e "ForceHarness[dev,sim]" pandas   # pandas: analysis tests
cd $R/car && $R/venv/bin/python -m pytest -q tests
cd $R/ForceHarness && MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa $R/venv/bin/python scripts/check_sim.py --no-render --tasks peg_in_hole_hard
