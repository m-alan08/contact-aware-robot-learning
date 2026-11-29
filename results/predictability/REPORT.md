# Tactile predictability, tactile history and contact labels (VTAM released data, CPU) — v2

2026-11-30. Data: VTAM's released chip and wipe episodes (the 8 C-004 episodes per task, downloaded from
`JensenYuan/{chip,wipe}_tcp_in_state_lerobot` at the pinned revisions into `~/data/vtam`). Code:
`scripts/tactile_wam/predictability_v2.py`, `label_audit.py`, `power_c004.py`, `link_c4.py`, `report_v2.py`.
The first attempt (`invalid_v1/`) is kept for transparency: within-phase R² normalisation, unregularised pixel ridge
and no baselines made its numbers meaningless.

## Method (fixed before results)
GelSight and realsense_0 as 24x32 grayscale, episode-relative (frame t minus frame 0; removes cross-episode brightness
offsets, uses no future frames). Targets: deformation D = mean|GelSight_t − GelSight_0|, change C, and the top-3
PCA components of the episode-relative GelSight image; current frame t and future t + 9 (0.3 s). Inputs: vision V
(fold-specific PCA of the camera image + camera change), proprio P (state, Δstate over 1 and 3 frames), tactile history
H (target lags 1, 3, 9; for the future also lag 0). Models: ridge and gradient-boosted trees; hyperparameters and PCA
size by inner 3-fold episode-grouped CV; outer leave-one-episode-out; all scaling and PCA fit on training episodes
only. Metrics per held-out episode: MAE, NRMSE, whole-episode R², skill vs training mean, skill vs persistence;
phase metrics normalised by the whole episode's variance. Incremental history = paired per-episode difference in
normalised MSE (V+P minus V+P+H); exact sign-flip test over the 8 episodes (smallest attainable p = 0.0078).

## Findings (what the evidence supports)

**1. Vision + proprio predict the GelSight state poorly in held-out episodes, with these features.** Deformation and
PCA targets: ridge R² −0.21 to +0.19 (current), −0.33 to −0.16 (future); trees up to +0.51 (chip D future). Persistence
beats every V+P model by a wide margin. Tactile *change* events are not predicted at all from V+P (R² ≈ 0).

**2. Tactile history carries most of the predictable tactile structure.** History alone: R² 0.78-0.98 (D, PC,
current) and 0.48-0.78 (D, PC, future); it is the only model family that beats persistence (+0.03 to +0.14 skill).
Adding V+P to history usually *lowers* held-out accuracy (e.g. chip PC future: H 0.67 vs V+P+H −0.44), i.e. the
vision/proprio features do not transfer across episodes. The incremental-history contrast is positive in 8/8
episodes for every cell, both models (p = 0.0078, the minimum attainable).

**3. This is not evidence that touch is "unique".** (a) The vision representation here is deliberately weak
(downsampled grayscale, PCA, linear or shallow trees, 7 training episodes); a WAM sees full-resolution multi-view video
and could predict far more. (b) "History helps" is largely autocorrelation of a slowly varying signal. (c) The GelSight
stream updates every ~4-5 frames (periodic spikes in the change signal), which inflates lag-1 persistence for current
targets. What the data do show: across episodes, the tactile state is not recoverable from low-dimensional
vision/proprio summaries, so a model that ignores touch must get that information from rich visual features or not
at all. That bounds, but does not establish, unique tactile information.

**4. Phase-resolved (chip only).** Incremental history is positive in every phase under both the GelSight and the
independent proprio labels (largest at pre-contact and onset for D); the agreement between labelings on chip is
high (kappa 0.65-0.96). Onset under proprio labels has only 5 episodes with enough frames (p = 0.06).

**5. Contact labels.** Chip: GelSight and gripper labels agree (kappa 0.65-0.96), but partly by construction (chip
"contact" is the grasp). Wipe: they disagree (kappa 0.02-0.07 in 6 of 8 episodes) for identified reasons: the
GelSight deformation never returns to its frame-0 baseline after the first stroke (residual gel/tool offset), so the
GelSight label marks 67-77% of frames as contact; the TCP-height label (within 3 mm of the minimum) marks 2-5%
because strokes happen at different heights; the gripper channel is constant (±1 count). Neither is reliable on
wipe; wipe is therefore reported phase-independent only (`labels/labels_wipe.png`, `labels/label_stats.json`).
Labels were not chosen by which gave better results.

**6. Power (from C-004's actual structure, `power_c004.json`).** Episode-level SDs back-calculated from the
episode-bootstrap CIs (liberal and conservative half-widths). A touch-minus-camera difference of 1x the noise floor
needs 19-650 episodes (chip) and 22-36 (wipe); 0.5x needs 70->2000 and 81-137. A touch main effect of 1x the floor
needs 21-499 (chip) and 3-4 (wipe). C-004's 8 episodes were adequate only for main effects on wipe; touch-vs-camera
specificity claims need tens of episodes per task at minimum.

**7. Predictability vs causal utilisation: not testable locally.** C-004's per-window effects (`specific.npz`,
`windows.npz`) are on the RunPod volume; only summaries are in git. `link_c4.py` is ready (window effects, tactile
unpredictability from out-of-episode V+P residuals, intervention magnitude, phase covariate on chip, episode fixed
effects, within-episode permutation and cluster bootstrap, and the same model for the camera swaps as the control
that separates "hard windows" from tactile use). The only local evidence is C-004's summary contact split
(post hoc): touch effect 2.97x (high contact) vs 3.1x (low) on chip — no association with contact level.

## What does not follow
- Not "touch is unique": see 3. Not "VTAM uses touch where it is unpredictable": not tested (7).
- No phase-resolved claim on wipe.
- Single sensor stream, two tasks, 8 episodes each, recorded (probably training) data.

## Robustness (`v2/TABLES.md`, figures in `v2/figures/`)
Re-run at 12x16 resolution and with a wide ridge grid (1e-3 to 1e5). The qualitative pattern holds in every cell:
V+P never beats persistence for the state targets (D, PC), history improves prediction in every cell (positive
increment under all three settings), and V+P skill on the change target C is unchanged (about +0.6 current). The size
of the PC-target numbers is unstable across settings (e.g. chip PC current increment 8.1 / 43.0 / 2.0) because a
3-component target with tiny held-out variance amplifies errors; read PC results by sign only.
