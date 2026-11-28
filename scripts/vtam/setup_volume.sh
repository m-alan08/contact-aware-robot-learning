#!/bin/bash
# Run on the CPU prep pod (image python:3.11-bookworm, network volume at /workspace) after download.sh finishes.
# Builds the inference venv on the volume, runs the tiny CPU test, checks checkpoint hashes against the HF LFS sha256,
# and caches one T5 prompt embedding per task on CPU, so a GPU pod with the same image only runs pilot.py.
# Not installed (from VTAM/requirements.txt): xformers, deepspeed, bitsandbytes, decord, moviepy, opencv; the inference
# path never imports them (the tiny test passes without them).
set -euo pipefail
W=/workspace
A=$W/assets
VTAM_COMMIT=10f673199d14107b5a37b55f722a038fa1a8fc52
CKPT_REV=5b637c365db77624b233e695f9e539452928546a
cd $W
[ -d VTAM ] || git clone -q https://github.com/PLAN-Lab/VTAM.git VTAM
git -C VTAM checkout -q $VTAM_COMMIT
[ -d car ] || git clone -q -b direction/low-compute-tactile https://github.com/m-alan08/contact-aware-robot-learning.git car
git -C car pull -q
pip install -q uv
uv venv -q "$W/venv-vtam" --python /usr/local/bin/python3.11
PY=$W/venv-vtam/bin/python
uv pip install --python $PY -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $PY -q $(grep -E '^(diffusers|transformers|einops|safetensors|sentencepiece|accelerate|pandas|pyarrow|Pillow|PyYAML|numpy)==' VTAM/requirements.txt) huggingface_hub pytest
VTAM_ROOT=$W/VTAM $PY -m pytest -q -p no:cacheprovider car/scripts/vtam/test_pilot_tiny.py
$PY - "$A/ckpt" "$CKPT_REV" <<'EOF'
import hashlib, os, sys
from huggingface_hub import HfApi
root, rev = sys.argv[1], sys.argv[2]
info = HfApi().repo_info("JensenYuan/VTAM_tactile_latefuse_ablation", revision=rev, files_metadata=True)
for s in info.siblings:
    if s.rfilename.endswith(".safetensors"):
        h = hashlib.sha256()
        with open(os.path.join(root, s.rfilename), "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        assert h.hexdigest() == s.lfs.sha256, s.rfilename
        print("sha256 ok", s.rfilename)
EOF
for t in chip peel wipe; do
  P=$($PY -c "import json, sys; L = [json.loads(l) for l in open(sys.argv[1])]; assert len(L) == 1; print(L[0]['task'])" $A/data/$t/meta/tasks.jsonl)
  echo "$t prompt: $P"
  [ -f $A/prompt_$t.pt ] || VTAM_ROOT=$W/VTAM $PY car/scripts/vtam/pilot.py embed --ltx $A/ltx --prompt "$P" --out $A/prompt_$t.pt --device cpu
done
echo SETUP_VOLUME_DONE
