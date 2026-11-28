# results/cd/

C-001 / D-001 on VTAM (open loop, RTX 4090, bf16). `chip_summary.json` is the output of
`scripts/vtam/analyze_cd.py` (sha256 of the computing code `3ae680ba...`; serialization fix `453a2d9`) on chip: the full
arm's interventions (40 windows) and both arms' timing. Peel, wipe and the chip latefuse interventions are pending.

- C-001 chip, pre-registered verdicts: joints `inconclusive` (future-touch donor 0.97x the sampler noise floor,
  95% CI [0.66, 1.63]; the size-matched one-camera swap moves joints more, difference CI [-0.053, -0.023]); gripper
  `absent` (0.58x [0.38, 1.30]). Current-touch rows: 2.5x (joints), 1.5x (gripper).
- D-001 chip: `small` (latefuse arm 2.3% slower than the full arm per call). Full arm at 10 action steps: VAE 18 ms,
  world model 35 ms, action expert 189 ms, call 242 ms, peak 5.2 GB. 5 steps: 148 ms; joint change 0.47x the noise floor.

Raw arrays (actions.npz, feats.npz, windows.npz, profile.json) stay on RunPod volume 59wzjepkqi under /workspace/out.
