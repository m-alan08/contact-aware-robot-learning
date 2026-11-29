# When do tactile world action models causally rely on touch? Paper plan (RSS), revision 2

2026-11-29. Branch `claude/tactile-wam-temporal` (PR #17). Revision 2 follows a critical review of revision 1:
- reliance is now framed as **conditional**: unique, redundant or complementary to vision, and phase- and
  shift-dependent;
- the "touch must beat camera" criterion is dropped;
- the circularity of the contact labels is addressed;
- six primary contrasts are fixed in advance, with explicit rules for null results;
- physical shifts are implemented;
- the cross-model replication is cut to the smallest version.

Labels: **verified**, **abstract**, **open**, as in FINDINGS.md. The commands are in
[EXPERIMENT_QUEUE.md](EXPERIMENT_QUEUE.md).

## 0. Question and defensible claim

> When, where and under what physical conditions do tactile WAMs causally rely on touch, and is that reliance unique,
> redundant with vision, or complementary to it?

**Already known:**
- VTAM, in open loop, uses current touch no more than a same-size camera view (C-001 to C-006).
- Visuo-tactile VLAs rely little on touch because much tactile change is predictable from vision and actions
  (TacInno, 2611.26405).
- VLA visual history is encoded but redundant (2607.03372).

**Our claim, if the data support it:** reliance on touch is *conditional*. We map *where* it appears (contact phase),
*which kind* it is (unique, redundant or complementary to vision), and *when* it grows (physical, sensor and visual
shift), in open and closed loop, with the same interventions on more than one model family. Each of these can come
out null; section 4 says what a null means.

## 1. Three kinds of reliance (the factorial), and why "touch > vision" is the wrong test

For each operator X (no-contact, freeze at onset, delay 20), four conditions on the same inputs or seeds: native;
touch-X; vision-X (**all** RGB views, so a second camera cannot stand in); touch+vision-X. In closed loop the
quantity is the success drop D = success(native) − success(condition):

| Pattern | Signature | Meaning |
|---|---|---|
| Unique tactile reliance | D_T > 0 | touch carries information the policy uses that vision does not replace. **It need not exceed D_V** |
| Redundancy | D_T ≈ 0, D_V ≈ 0, D_TV > 0, so I = D_TV − D_T − D_V > 0 | either modality suffices; single-modality ablations, including C-004's, are blind to this |
| Complementarity | D_T > 0, D_V > 0, I < 0 | each is necessary; removing one already loses what both provide |
| No reliance | D_T, D_TV equivalent to 0 within the smallest effect of interest (SESOI) | only claimed through equivalence testing, never from non-significance |

In open loop the same design uses action distances in noise-floor units. The synergy is
S = (d_TV − r) − (d_T − r) − (d_V − r), where r = native_rep. It is a sign test: distances are not additive vectors,
so S is a direction, not a variance decomposition, and the closed-loop factorial is primary. The noise floor must be
subtracted from each term (revision 1 omitted it, which made S about −1 under the null; caught by a test and fixed).

## 2. Claims and experiments

| # | Claim (to test) | Experiment | Status |
|---|---|---|---|
| C1 | Single-modality open-loop reliance on touch is no larger than on a camera view | C-001 to C-006 | existing evidence |
| C2 | Touch reliance is phase-specific (onset/loss vs free/sustained) | E1 primaries P1, P2, P3, P5 | ready (GPU) |
| C3 | Touch and vision are redundant at contact (S > 0) rather than unused: why single ablations miss it | E1 P4; E3 factorial | ready |
| C4 | Use concentrates where touch is not predictable from vision and proprio (innovation) | E1 P6 | ready |
| C5 | In closed loop, unique tactile reliance (D_T > 0) and the interaction I on contact-decisive tasks | E3 (N0-TWAM) and E5 (UniVTAC ACT) | ready (GPU + Isaac) |
| C6 | Reliance on touch grows under physical (friction, mass), sensor (gel compliance, noise) and visual (light, texture, occlusion) shift: the shift × D_T interaction | E4 | **implemented** (`univtac_shift.py`, `eval_shift.py`) |
| C7 | The phase and factorial patterns replicate across model families | E5 | ready at minimal scale |

## 3. Contact-phase labels: circularity audit

**The problem.** E1 windows are chosen and grouped by GelSight-derived labels, and the interventions act on the same
GelSight stream.
- Onset windows are, by construction, where touch frames differ most from each other. So delay and no-contact
  change the *input* most there, and an onset effect could just mean "bigger perturbation, bigger response".
- A camera operator also changes most where the scene moves.

**Mitigations (all implemented):**
1. **Independent labels.** For recorded real-robot data, `phases.proprio_contact`: gripper closed and still (chip),
   or TCP within 3 mm of its minimum height (wipe). It uses no touch input. The labels are run through the same
   phase definitions (`phase_alt`), and the primaries are recomputed on them (`primary_alt_labels`). Agreement is
   reported as Cohen's kappa per episode (`plan.json`). In simulation the adapter logs object poses (`actor`) every
   step, so phases can be defined from task geometry for evaluation only; the gel depth flag is a sensor reading,
   not ground truth.
2. **Input-normalised sensitivity.** `analysis.input_sensitivity` gives output change per unit input change
   (latent distance of the intervened input). An effect that only tracks perturbation size is flat in this ratio.
3. **Hindsight labels choose windows only.** They are never model inputs and are not used by any trigger.

**Limitations to state in the paper.**
- GelSight deformation against the first frame drifts with lighting and gel ageing over an episode.
- A two-sided smoothed threshold places onsets a few frames late or early.
- The gripper proxy marks an empty closed grasp as contact.
- The TCP-height proxy marks hovering near the surface as contact.
- On VTAM's released data there is no force ground truth (scripts/vtam/NOTES.md).
- Phase-resolved claims on real data are therefore stated as "under two imperfect, independent labelings". A claim
  that holds under only one is labelled as such.

## 4. Statistics (pre-specified)

**Primary contrasts**: six open-loop (per task) and four closed-loop. Everything else is descriptive, with CIs and no
p-values.

| ID | Contrast | Unit | Test |
|---|---|---|---|
| P1 | touch no-contact at onset, joints, minus native_rep | episode mean of windows | exact sign-flip over episodes, Holm over P1-P6 |
| P2 | touch delay 20 at onset, joints, minus native_rep | episode | as P1 |
| P3 | touch no-contact at onset, gripper, minus native_rep | episode | as P1 |
| P4 | synergy S (no-contact) at onset | episode | as P1 |
| P5 | touch no-contact onset minus free (within episode) | episode | as P1 |
| P6 | touch no-contact high- minus low-innovation windows | episode | as P1 |
| Q1 | D_T (touch no-contact, both streams), N0-TWAM, pooled over tasks (stratified) | seed (paired) | paired bootstrap CI, exact McNemar, Holm over Q1-Q4 |
| Q2 | interaction I = D_TV − D_T − D_V, N0-TWAM | seed | paired bootstrap |
| Q3 | shift × touch: D_T(friction_low) − D_T(nominal) | seed | paired bootstrap of the difference |
| Q4 | shift × touch: D_T(mass_high) − D_T(nominal) | seed | as Q3 |

**Rules:**
- **Clustering:** windows are nested in episodes, so the episode is the unit for every open-loop test (episode
  means, then the sign-flip). The window-level CIs used elsewhere are episode-cluster bootstraps.
- **Closed-loop independence:** seeds are independent episodes, paired across arms. Tasks are strata, never pooled
  without stratification.
- **Small samples:** with 8 episodes, the smallest exact two-sided p is 2/256 = 0.0078, so Holm over six contrasts
  is attainable only for consistent effects. Bootstrap CIs with 8 clusters are anti-conservative; the exact
  sign-flip test is the inference and the bootstrap CI is descriptive.
- **Effect-size uncertainty:** every primary reports the mean, the 95% CI and the 90% CI.
- **Nulls:** "not detected (inconclusive)" unless the 90% CI lies inside ±SESOI (open loop 0.5 noise-floor units;
  closed loop 10 success points), which is then reported as "equivalent to 0 within SESOI". A non-significant result
  is never written as "touch is not used".
- **Power, closed loop:** at 50 seeds a 15-point paired drop with about 25% discordant pairs is detectable, but the
  interaction I (a difference of differences) needs about twice that. Q2 is planned at 50 seeds per arm and is
  expected to be inconclusive unless large. Say so in advance.
- **Shift levels** are fixed in `univtac_shift.LEVELS` before any run and never tuned on outcomes.

## 5. Experiments

- **E1 (VTAM, open loop, chip and wipe):** 47 conditions = 42 input interventions (tactile, one camera view and
  proprio; plus vision-all and touch+vision for three operators) + native_rep + 4 phase-matched internal donor
  swaps; 4 sampler seeds; windows per contact phase. `--proprio_label gripper` (chip) or `tcp_z` (wipe).
- **E3 (N0-TWAM, UniVTAC, closed loop):**
  - tasks insert_hole and pull_out_key, with insert_HDMI added if native success ≥ 30%;
  - arms: native; touch, vision and touch+vision no-contact; touch delay 5; freeze at onset; and the current-vs-history
    split for touch;
  - 50 expert-checked seeds;
  - starts only after G-native (section 7).
- **E4 (shift):**
  - levels: nominal, identity (a patch control: every factor 1), friction ×0.5/×2, mass ×0.3/×3, gel modulus ×0.5/×2,
    light ×0.3, random texture, and client-side camera occlusion (lower 30%), with tactile and camera noise and gain;
  - each level × {native, touch no-contact, vision no-contact} on the same seeds.
  - Object compliance is not supported (UniVTAC objects are affine bodies); gel compliance is a *sensor* shift and is
    labelled so.
  - A physical occluder is not implemented; occlusion is rendering-level.
- **E5 (cross-model, minimal):** UniVTAC's released ACT checkpoints, a `univtac` (tactile) and `vision_only` pair
  trained on the same data:
  - the factorial on the tactile ACT, plus vision_only native, on insert_hole and pull_out_key, 30 seeds;
  - the released per-seed eval logs (seeds 1000000-1000099; tactile / vision-only 39/19 insert_hole, 48/39
    pull_out_key, 14/13 insert_HDMI) are the reproduction target;
  - the vision-only twin answers the question no ablation can: what a policy trained without touch achieves.
  - No new abstraction: `ACTiv` subclasses UniVTAC's own ACT `Policy` and only transforms the observation.

## 6. Alternative explanations and controls

| Alternative | Control |
|---|---|
| Redundancy hides reliance (TacInno) | factorial (I, S); innovation stratification (P6); the vision-only twin (E5) |
| Effects are out-of-distribution artefacts | naturalistic operators as primaries; OOD score; input-normalised sensitivity; the identity-patch control in E4 |
| Label circularity | proprio and geometry labels; sensitivity ratio (section 3) |
| A second camera stands in | "vision" intervenes on every RGB view |
| N0-TWAM's tactile dropout makes removal in-distribution | delay and freeze arms; ACT (no dropout) in E5 |
| Wrong simulator version or setup, so native performance is degraded | G-native: the ACT reproduction and the N0-TWAM version check before any ablation |
| Chunking hides reliance | in-chunk localisation (E1); the exec_slots arm (E3) |
| Training-episode memorisation in open loop | held-back episodes in E1; closed loop |

## 7. Gates

| Gate | Requires | Go | No-go |
|---|---|---|---|
| G-version | `check_sim_version.py` on 3 tasks | one version reproduces N0-TWAM's `samples` within 1% on every task | ask the authors; do not run E3 |
| G-native-ACT | ACT `univtac` native, 30 seeds of 1000000+, on the pinned Isaac 4.5 main | success within the binomial CI of the released log (insert_hole 39%), per-seed agreement reported | the simulator stack differs from UniVTAC's; fix before anything closed-loop |
| G-native-N0 | N0-TWAM native, 5-10 seeds per task | success ≥ 30% on ≥ 2 tasks | the diagnostic in EXPERIMENT_QUEUE.md, step 3 |
| G-identity | E4 identity vs nominal, 30 seeds | paired difference equivalent to 0 within 10 points | the patch mechanism changes behaviour: fix it |
| G-E1 | E1 primaries | any primary detected after Holm on ≥ 1 task, or equivalence shown | both are reportable; nothing downstream depends on E1 |

## 8. Related work and novelty conflicts

Unchanged from revision 1, with a sharper statement of what we do differently:
- 2607.03372 (visual history in VLAs): we add touch, contact phases, the factorial and closed loop.
- TacInno 2611.26405: we measure where touch is used, not how to make a model use it.
- 2610.20750 (VLA activation patching): consistent with C-002's late layers.
- 2607.14943 (WAM steering under shift): activation-space, not modality reliance.

The novelty sentence should be written only after a full-text pass over these four, and over the references of
2607.03372 for tactile follow-ups.
