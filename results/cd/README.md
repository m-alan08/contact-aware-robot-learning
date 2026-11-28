# results/cd/

C-001 / D-001 on VTAM (open loop, RTX 4090, bf16). `chip_summary.json` is the output of
`scripts/vtam/analyze_cd.py` (sha256 of the computing code `3ae680ba...`; serialization fix `453a2d9`) on chip: the full
arm's interventions (40 windows) and both arms' timing. `chip_both_arms.json` adds the latefuse arm's interventions (compact: [median, CI low, CI high]). `peel_both_arms.json`: cucumber peeling (lower confidence, see its `caution`). `wipe_both_arms.json`: whiteboard wiping.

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
- Wipe, pre-registered verdicts: joints `present, not specific to tactile rows` (future-touch donor 1.83x [1.57,
  1.95]; the size-matched one-camera swap 4.64x, difference CI [-0.147, -0.124]); gripper `absent` (0.68x). Current
  touch 2.09x. D: `small` (latefuse 8.2% faster). Latefuse ignores touch (0.14x) and fits recorded joints and gripper
  better. Open-loop joint error 0.0076 rad, like chip.
- Across chip, peel and wipe: future-touch rows never move actions more than a same-size future-camera swap, the
  gripper never responds to them, and only wipe clears the noise floor. The localization gate (effect present in 2+
  tasks) is not met, so no layer-level GPU stage was run.
- D-002 (`d2_steps.json`): action-step sweep, full arm, chip and wipe. Joint change vs 10 steps, x the noise floor:
  5 steps 0.47 / 0.39, 3 steps 0.96 / 0.77, 2 steps 1.24 / 1.19, 1 step 2.90 / 2.87. 3 steps is the smallest within
  noise on both, at 109-110 ms per call (vs 242). Open loop; a diagnostic, not a method.
- C-002 (`c2_localize.json`): the current-touch effect replicates on the held-back validation episodes (chip 2.98x,
  wipe 2.51x the noise floor) and is carried mainly by the late world-model layers 19-27 (share of the all-layers effect
  0.78 and 0.80; above every random 9-layer group on both tasks). Cross-view blocks: localized on chip, not on wipe.
  Early layers: 0.04 and 0.29 share. Open loop; 3 episodes per task.
- C-003 (exploratory, `c3_probes.json`): ridge probes, 0.9 s ahead. On chip, late touch rows predict the GelSight
  change far better than the state (R2 gain +0.99 future-touch, +1.14 current-touch, +0.60 camera); future-touch adds
  nothing over current-touch. Peel's state baseline fails across episodes, so peel is not interpretable. n 40.
- C-004 (`c4_specific.json`): the current-touch effect is not specific to touch. Same-size swaps of one camera view's
  current rows move the joints as much on chip (touch 3.05x the floor, cameras 3.73x and 2.21x) and 2.5-3.7x more on
  wipe (touch 2.17x, cameras 8.08x and 5.54x). Late layers carry most of every view's effect (0.65-0.86). 8 episodes,
  32 windows per task.
- C-005 (`c5_provenance.json`): peel's released episodes fall outside its checkpoint's [q01, q99] in 6% of values vs
  about 2% for chip and wipe: more, but under the pre-registered mismatch threshold. The 26x peel open-loop error is
  not explained by normalization; peel stays excluded from claims.
- C-006 (`c6_specific.json`): C-004 on peel. Touch is absent (joints 0.42x the floor [0.36, 0.50]), and so is
  every camera view (0.47x and 0.19x): no current-view swap moves peel's actions above sampler noise. 8 episodes,
  32 windows.
