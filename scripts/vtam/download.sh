#!/bin/bash
# C/D assets onto the network volume (run on the CPU prep pod, never on a GPU pod). Pinned revisions; selected episodes only.
# Prints the total size before downloading. Output: /workspace/assets.
set -euo pipefail
A=/workspace/assets
CKPT_REV=5b637c365db77624b233e695f9e539452928546a        # JensenYuan/VTAM_tactile_latefuse_ablation
LTX_REV=8984fa25007f376c1a299016d0957a37a2f797bb         # Lightricks/LTX-Video
declare -A DATA_REV=([chip]=c6a075eeb08614685962764920c9a203d7563fc0 [peel]=001539ced4cdc96939c3423aecfff2da5c19bc78 [wipe]=b578ef7f914d56e3f40f80fca207bee69bd21996)
# 5 analysis episodes + 3 validation episodes per task, spread over each dataset (fixed before looking at any data)
declare -A EPS=([chip]="0 20 40 60 80 10 50 90" [peel]="0 12 24 36 48 6 30 54" [wipe]="0 21 42 63 84 10 52 95")
python3 -m venv /workspace/venv-dl && /workspace/venv-dl/bin/pip install -q "huggingface_hub[hf_transfer]==0.27.1"
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/workspace/hf
PY=/workspace/venv-dl/bin/python
$PY - <<EOF
from huggingface_hub import HfApi
api = HfApi(); tot = 0
for f in api.list_repo_tree("JensenYuan/VTAM_tactile_latefuse_ablation", revision="$CKPT_REV", recursive=True):
    tot += getattr(f, "size", 0) or 0
for f in api.list_repo_tree("Lightricks/LTX-Video", revision="$LTX_REV", recursive=True):
    if f.path.split("/")[0] in ("vae", "tokenizer", "text_encoder") or f.path == "model_index.json":
        tot += getattr(f, "size", 0) or 0
print(f"checkpoints + LTX parts: {tot / 1e9:.1f} GB (+ 24 episodes, about 2 GB)")
EOF
$PY -c "from huggingface_hub import snapshot_download as s; s('JensenYuan/VTAM_tactile_latefuse_ablation', revision='$CKPT_REV', local_dir='$A/ckpt')"
$PY -c "from huggingface_hub import snapshot_download as s; s('Lightricks/LTX-Video', revision='$LTX_REV', local_dir='$A/ltx', allow_patterns=['model_index.json', 'vae/*', 'tokenizer/*', 'text_encoder/*'])"
for t in chip peel wipe; do
  pats=$(for e in ${EPS[$t]}; do printf "'data/chunk-000/episode_%06d.parquet'," $e; done)
  $PY -c "from huggingface_hub import snapshot_download as s; s('JensenYuan/${t}_tcp_in_state_lerobot', repo_type='dataset', revision='${DATA_REV[$t]}', local_dir='$A/data/$t', allow_patterns=['meta/*', $pats])"
done
du -sh $A/* && echo DOWNLOAD_DONE
