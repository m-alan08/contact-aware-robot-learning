# results/cd/

C-001 / D-001 on VTAM (open loop, RTX 4090, bf16). `chip_summary.json` is the output of
`scripts/vtam/analyze_cd.py` (sha256 of the computing code `3ae680ba...`; serialization fix `453a2d9`) on chip: the full
arm's interventions (40 windows) and both arms' timing. `chip_both_arms.json` adds the latefuse arm's interventions (compact: [median, CI low, CI high]). `peel_both_arms.json`: cucumber peeling (lower confidence, see its `caution`). Wipe is pending.

- C-001 chip, pre-registered verdicts: joints `inconclusive` (future-touch donor 0.97x the sampler noise floor,
  95% CI [0.66, 1.63]; the size-matched one-camera swap moves joints more, difference CI [-0.053, -0.023]); gripper
  `absent` (0.58x [0.38, 1.30]). Current-touch rows: 2.5x (joints), 1.5x (gripper).
- D-001 chip: `small` (latefuse arm 2.3% slower than the full arm per call). Full arm at 10 action steps: VAE 18 ms,
  world model 35 ms, action expert 189 ms, call 242 ms, peak 5.2 GB. 5 steps: 148 ms; joint change 0.47x the noise floor.

Raw arrays (actions.npz, feats.npz, windows.npz, profile.json) stay on RunPod volume 59wzjepkqi under /workspace/out.
- Latefuse arm (touch skips the world model, no future-touch tokens): swapping its touch input moves actions 0.10x the
  noise floor (it barely uses touch); its open-loop joint error vs recorded actions is lower than the full arm's
  (paired difference -0.0023 rad [-0.0036, -0.0014]), its gripper error higher (9.3 vs 7.8). Probably training episodes.
- Peel, pre-registered verdicts: joints `absent` (future-touch donor 0.68x [0.45, 0.92]), gripper `absent`
  (0.31x). D: `small` (latefuse 2.8% faster). Caution: open-loop joint error 0.20 rad (chip 0.0078) and every swap,
  camera rows included, stays below sampler noise; the dataset used may not be the checkpoint's training data.
