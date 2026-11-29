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

---

# v3 robustness checks (2026-11-30): unique sensor updates, dynamic targets, stronger baselines

Script `scripts/tactile_wam/predictability_v3.py`; tables `v3/TABLES.md`; figure `v3/figures/fig3_history_horizon_sweep.png`.
v2 results above are unchanged and kept; v3 is a robustness check, not a replacement.

**Sensor audit.** GelSight frames are byte-identical 2 of every 3 frames: the sensor runs at 10.06 Hz (chip) and
10.18 Hz (wipe) inside the 30 Hz recording (v2's "every 4-5 frames" estimate was wrong). v2's current-frame persistence
baseline was therefore inflated by duplicates. v3 samples only at unique updates (68-141 per episode) and sets
horizons (0.1-1.0 s) and history lengths (0-2 s) in seconds.

**Changes from v2.** Dynamic targets instead of absolute appearance: deformation change dD, image residual dPC (PCA-3)
and contact transition within the horizon. Stronger non-tactile inputs: both RGB views (gradient-orientation histograms
plus downsampled images, fold-specific PCA), proprio at 3 lags, and causal action history (a_{t-1}, a_{t-3}, a_{t-9}).
Baselines: zero change (persistence), linear and nonlinear autoregressive models on tactile history only.
Pre-specified primaries (h 0.3 s, L 0.5 s, dD; Holm over 4 contrasts x 2 tasks).

**Results.**
1. *Tactile dynamics are much less predictable than tactile appearance.* Chip dD at 0.3 s, skill over zero change
   (median over episodes): AR 0.14, vision+proprio+actions (VPA) 0.04, VPA + tactile history 0.19, the same with trees 0.37.
   Wipe medians: 0.28 / 0.22 / 0.31 / 0.39, but wipe means are negative because one or two episodes with near-constant
   deformation dominate (heavy-tailed; see TABLES).
2. *After Holm, no primary contrast is significant.* The largest is chip Q3 (VPA+H vs VPA): nMSE reduction +0.12
   [+0.05, +0.21], dz 0.89, 8/8 episodes, raw p 0.0078, Holm p 0.06. Chip Q1 (AR beats zero change): +0.11, dz 1.0,
   Holm p 0.38. Wipe primaries: Holm p 1.0. With 8 episodes these are "not detected", not "absent".
3. *History length vs horizon (chip).* The benefit of tactile information grows with horizon (current state alone:
   +0.00 at 0.1 s to +0.21 at 1.0 s, 7/8 episodes) and AR skill rises with horizon (0.07 to 0.40 at L 2 s, h 1 s), the
   signature of slow mean-reverting deformation dynamics. History longer than 0.2 s adds nothing at short horizons
   and hurts (overfitting with ~60 samples per episode). So the "history" gain is mostly the *current* tactile state
   plus ordinary autocorrelation, not long-range tactile memory.
4. *Contact transitions on chip are predictable without touch:* VPA AUROC 0.86; adding tactile history +0.04
   [+0.02, +0.06] (7/8, p 0.016 uncorrected). Caution: action history includes the gripper command, so grasp-driven
   transitions are partly predictable by construction. Wipe transitions use the unreliable labels and are not
   estimable (episodes without transitions make normalised errors undefined); not reported.
5. *Model class.* Trees beat ridge for the combined model on chip dD (+0.15, 7/8) but not for AR-only or dPC; no
   consistent nonlinear advantage.

**Updated interpretation.** v2's strong "tactile history" effect was largely tactile *appearance* persistence (plus
duplicated frames). For tactile *dynamics*, every predictor is weak (skill 0.1-0.4), the current tactile state helps
mainly at longer horizons, and non-tactile signals predict contact transitions well on chip. None of this
establishes unique tactile information: it is consistent both with touch adding modest information about deformation
dynamics and with richer vision models closing the gap. It sets realistic expectations for intervention effects
(small, horizon-dependent) and argues for physical-time, update-aligned analysis in E1.

## link_c4.py (for Praneeth)
Needs only `/workspace/out/c4_specific_{chip,wipe}_full/{specific.npz, windows.npz}` on the volume plus this repo's
cached features (`results/predictability/feat_*.npz`, regenerated by `scripts/tactile_wam/run_predictability.sh` if
absent; no extra download beyond the 16 C-004 episodes). Command:
`python scripts/tactile_wam/link_c4.py --task chip --c4 /workspace/out/c4_specific_chip_full --cache results/predictability --out results/predictability/link_chip.json`
(and wipe; wipe runs without the phase covariate). Note: C-004 windows are on 30 Hz frame indices; the GelSight at
a window time is the last unique update, so unpredictability is computed on frames as stored.

---

# Final pre-experiment audit (2026-11-30)

**E1 and the 10 Hz sensor** (`scripts/tactile_wam/audit_e1.py`, `audit_e1.json`; the exact E1 window planner on the
C-004 episodes: 92 chip and 48 wipe windows).
- VTAM's memory slots (stride 20 frames) always fall on 4 distinct GelSight updates: no duplicated tactile frames
  inside the model's input in any window. The current slot is 1 frame stale on average (max 3).
- E1 delays changed from 5/10/20/40 frames to whole sensor updates: 3/6/15/30 frames = 0.1/0.2/0.5/1.0 s; stale-current
  15/30 frames; the factorial and primary P2 use delay 15 (0.5 s). A 1-update delay still leaves 2.2% (chip) and 0.5%
  (wipe) of slots on the same update because update timing jitters.
- Every operator changes the model input in every window, except reference-frame replacements in pre-contact windows
  (the reference is itself pre-contact; e.g. 35% of chip windows for the current slot). Interpret no-contact and
  reference-frame operators in contact phases only.
- **Intervention sizes are not matched across modalities.** Chip: tactile pixel changes are 5-10x smaller than camera
  changes for the same operator (delay 15: 0.0016 vs 0.0116), and about 1-2.5x the natural change between two sensor
  updates. Wipe: about equal. Raw effect comparisons of touch vs camera on chip are therefore biased against touch;
  report the input-normalised sensitivity (analysis.py) next to every raw contrast.

**Capacity-matched nonlinear baselines** (`v3/capacity_matched_nl.json`; trees on vision + proprio + actions vs the same
trees with tactile history, h 0.3 s, L 0.5 s).
- The linear non-tactile baseline understated non-tactile predictability: chip dD median skill 0.27 (trees) vs 0.04
  (ridge); wipe 0.25 vs 0.22.
- With matched capacity the tactile-history increment on chip dD shrinks to +0.09 nMSE [-0.01, +0.22], 6/8 episodes,
  p 0.16 (linear: +0.12, 8/8). Wipe dD: -0.20 [-1.05, +0.34]. Chip contact transitions keep a tactile increment:
  AUROC 0.87 -> 0.94, +0.07 [+0.04, +0.11], 7/8, p 0.016 uncorrected (GelSight-labelled; grasp transitions are partly
  commanded). Wipe transitions: not estimable.
- **Revised interpretation:** the evidence for tactile complementarity in *deformation dynamics* does not survive a
  capacity-matched baseline; what remains is a small, chip-only, label-dependent tactile contribution to predicting
  contact transitions. Treat "touch is complementary to vision" as an open hypothesis for E1/E3, not a prior result.

## Consolidated CPU findings (for the paper's preliminary section)
1. GelSight is a 10 Hz sensor recorded at 30 Hz; VTAM's 4 memory slots see 4 distinct updates.
2. Tactile appearance is well predicted by its own recent past and poorly by low-dimensional vision/proprio (v2);
   most of that is appearance persistence.
3. Tactile *dynamics* are weakly predictable from any source (skill about 0.1-0.4 at 0.3 s); the current tactile state
   helps more at longer horizons; long history adds nothing.
4. With capacity-matched nonlinear models, tactile history adds no detectable information about deformation change
   beyond vision + proprio + actions; it adds a little for chip contact transitions.
5. Wipe contact labels are unreliable (GelSight baseline never recovers; height proxy too narrow); chip labels agree
   but partly by construction.
6. C-004 had power only for main effects on wipe; touch-vs-camera specificity needs tens of episodes.
7. E1 interventions are valid input changes but tactile and camera perturbations differ in size by up to 10x on chip.
None of these is evidence that touch carries unique information, nor that VTAM uses it.
