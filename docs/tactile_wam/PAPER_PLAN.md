# When do tactile world action models causally rely on touch? Paper plan (RSS)

2026-11-29. Branch `claude/tactile-wam-temporal`, cut from `direction/low-compute-tactile` at `d5622bc`. Labels:
**verified** (code, data or full text checked), **abstract** (abstract or model card only), **open**.

## 0. Research question and the claim we can defend

> When, where, and under what physical conditions do tactile WAMs causally rely on tactile information for action
> generation?

The novelty claim is kept conditional on the related-work audit (section 5). **Defensible core:** a contact-phase-
and time-resolved causal audit of touch use in tactile WAMs, with three ingredients no paper we found combines:
- matched camera and proprio controls for every intervention;
- naturalistic (sensor-fault-like) input interventions, kept separate from internal activation patches;
- open-loop *and* closed-loop evidence on more than one model, including physical and sensor shift.

**Not** claimed: that tactile WAMs ignore touch (TacInno already reports weak reliance for visuo-tactile VLAs; our
C-001/C-004 shows it open-loop for VTAM), or a new architecture.

## 1. Claims, experiments and status

| # | Claim (to test, not assumed) | Experiment | Status |
|---|---|---|---|
| C1 | In open loop, VTAM's actions depend on current touch no more than on a same-size camera input, and on predicted future touch no more than on future camera rows | C-001, C-002, C-004, C-006 (done) | **existing evidence** (REPORT.md); open loop, probably training episodes |
| C2 | Reliance on touch is phase-specific: it appears (or is larger) at contact onset and loss than in sustained contact or free motion, relative to the same intervention on a camera view and on proprio | **E1** (VTAM, `scripts/vtam/temporal.py`) | ready, needs GPU |
| C3 | Within the tactile stream, the *current* frame carries most of the effect and history is a redundant copy, except when the current frame is degraded (the "Present but Not Remembered" pattern, tested for touch) | **E1** (stale_cur vs no_hist vs per-slot reference frames; freeze) | ready |
| C4 | Touch information is *encoded* in the model's representations (probe) far more than it is *used* (intervention effect), and use concentrates where touch is not predictable from vision and proprio (TacInno's innovation) | **E2** (analysis of E1 outputs plus C-003 probes) | ready (CPU on E1 output) |
| C5 | In closed loop, removing, delaying or freezing touch changes task success and failure type for N0-TWAM on contact-decisive UniVTAC tasks more than the matched camera intervention, and the current-tactile pathway matters more than the history pathway | **E3** (`univtac_twam.py`, configs/tw_closed_loop.yaml) | ready, needs ≥40 GB GPU + RTX for Isaac |
| C6 | Reliance on touch grows under unfamiliar contact or sensor conditions (friction, sensor type, tactile degradation), relative to nominal and to matched visual shifts | **E4** | partly ready (sensor arms ready; friction and mass need a UniVTAC task patch, section 4) |
| C7 | The phase and shift patterns replicate across model families: N0-TWAM (WAM), UniVTAC's own visuo-tactile policy vs its vision-only twin, TacInno-VLA | **E5** | design only (needs adapters per model, section 6) |

C1 is the published-negative anchor. C2-C4 are cheap (one GPU, open loop). C5-C6 are the closed-loop core. C7 is
what would make it an RSS paper rather than a single-model case study.

## 2. Experiments in detail

### E1: temporal and phase-resolved interventions (VTAM, open loop)

- **Windows:** chosen per contact phase (free, pre-contact, onset, sustained, loss, recovery) from hindsight GelSight
  deformation labels (`phases.py`); 3 per phase per episode on chip and wipe (peel excluded as in REPORT).
  - Use the C-004 episode set (8 per task) to stay comparable; also add held-back episodes if any remain unused, to
    address the training-episode caveat.
- **Input interventions** (naturalistic unless marked; identical operators on GelSight, on realsense_0 and on the
  proprio history token):
  - delay d ∈ {5, 10, 20, 40} frames;
  - freeze at the last pre-contact frame, and freeze at the window's oldest frame;
  - no-contact (the episode's reference frame);
  - stale current frame (d = 20, 40) with history untouched;
  - no history (history slots = current frame);
  - per-slot reference frame (slot 0 = oldest ... 3 = current);
  - shuffle (*unnatural*, a contrast only).
- **Internal interventions:** pilot.py's buffer-row donor swaps of current-touch, future-touch and the same-size
  camera rows, with the donor taken from the *same contact phase* of another episode. The C-series matched phase
  position, not contact phase, so this is not a repeat. `native_rep` (new world-model noise) is the internal noise
  reference.
- **Measures** (`analysis.py`), all in sampler-noise-floor units, per channel group (joints, gripper, flow-force):
  - median effect over windows with an episode-bootstrap CI;
  - per-phase effect;
  - peak and first-above-floor step within the 54-step chunk (temporal localisation);
  - endpoint deviation at the 30th executed step (trajectory change);
  - touch − camera and touch − proprio contrasts per operator and phase;
  - an out-of-distribution score per condition: diagonal Mahalanobis distance of frame-to-frame latent changes
    against the native windows, 1 = typical.

### E2: encoded vs used, and the innovation control

- **Encoded:** a leave-one-episode-out probe of contact state from the native current-touch rows (late layers).
- **Used:** E1's effects.
- **Innovation:** the part of touch change that camera and proprio change do not predict (leave-one-episode-out
  linear residual). Effects are reported separately for the top third of innovation vs the rest. This directly
  tests TacInno's redundancy explanation.

### E3: closed-loop temporal interventions (N0-TWAM in UniVTAC)

- **Tasks:** insert_hole, pull_out_key and insert_HDMI (contact decides the outcome). 50 expert-checked seeds per
  task, the same for every arm.
- **Arms** (`configs/tw_closed_loop.yaml`):
  - native;
  - tactile no-contact at current / history / both;
  - tactile delay 5 and freeze-at-onset (both);
  - camera no-contact and camera delay 5 (both), as matched controls.
- **Current vs history:** N0-TWAM has a local current-tactile input (`train_meta.json`: `use_local_tactile`,
  `local_tactile_mode: current`) and a streaming tactile history in its KV cache, re-grounded at commit. The adapter
  intervenes on what is sent at inference and at commit separately.
- **Measures:** success; failure category (never contacted, contact lost, stalled in contact, timeout in contact,
  execution failure, protocol error); per-step contact and actions; chunks and steps per episode.

### E4: distribution-shift interpretability

The hypothesis is that reliance on touch is weak under familiar conditions and rises under unfamiliar contact.
We test it, not assume it.

- **Sensor shift, no simulator change:**
  - tactile noise (σ = 10 grey levels) and gain 0.7, vs the same noise on the camera;
  - `sensor_type` swap in the task config (gsmini → ViTai GF225 / XenseWS; a strong sensor-domain shift).
- **Physical shift (needs a task patch, section 4):** friction (UniVTAC sets `physics_material` static/dynamic
  friction and `uipc_sim.contact.default_friction_ratio` in the task classes; pull_out_key uses 2.0), object mass,
  and gel compliance if TacEx exposes it (**open**).
- **Design:** for each shift level, run native, tactile no-contact (both) and camera no-contact (both) on the same
  seeds. The quantity is the interaction (touch ablation effect under shift) − (touch ablation effect nominal),
  minus the same difference for the camera ablation, with a paired seed bootstrap.

### E5: cross-model replication

Same E3/E4 arms on other policies that UniVTAC can run (section 6). Only the observation-to-policy adapter differs;
the intervention operators are shared (`interventions.StreamIntervention`).

## 3. Alternative explanations and the control for each

| Alternative | Control |
|---|---|
| Touch is redundant with vision and actions (TacInno) | E2 innovation stratification; the camera-matched contrast |
| Effects are out-of-distribution artefacts of the intervention | Naturalistic operators as primaries; an OOD score per condition; conclusions only from conditions whose OOD score is within the native range; shuffle reported separately |
| The wrist camera sees contact too, so touch looks unnecessary | Camera interventions on each view separately (E1 uses realsense_0; add realsense_1 if an effect appears) |
| Reliance is hidden by chunking (actions committed before touch changes) | Temporal localisation within the chunk; E3 replanning arm (exec_slots 6) |
| Open loop on training episodes overstates reliance | Held-back episodes in E1; closed loop E3 |
| N0-TWAM was trained with tactile dropout, so "touch removed" is in-distribution for it | Report it explicitly; delay and freeze are not covered by that dropout and are the primary N0-TWAM arms |
| Gripper actions saturate, so no change is visible | Gripper reported separately with its own floor; flow-force channels on VTAM |
| Sampler or world-model noise | Sampler floor and `native_rep` |
| Episode clustering | Episode (E1) and seed (E3) bootstraps; no window-level p-values |

## 4. Infrastructure gaps (what is and is not built)

Built, and tested with mocks or synthetic data (31 tests pass, including the existing 23):
- intervention operators (window remaps and causal streams);
- phase labels and window planning;
- the E1 GPU runner (reuses pilot.py) with a CPU `--dry_plan`;
- the analysis;
- the UniVTAC ↔ N0-TWAM adapter, UniVTAC deploy wrapper and arm generator.

Not built:
1. The UniVTAC **physics-shift patch** (friction, mass): a few lines in the task config path (`envs/_base_task.py`
   sim cfg, or per task as `pull_out_key` does). It belongs in the UniVTAC fork Praneeth runs, with values fixed
   before any run.
2. **Adapters for E5 models** (UniVTAC ACT-family checkpoints already have UniVTAC deploy files; TacInno-VLA needs its
   own deploy).
3. **Step-count arms** for N0-TWAM need one server instance per `num_inference_steps` setting (the server reads it
   from its config at startup).

## 5. Related-work audit (targeted, 2026-11-29) and novelty conflicts

| Work | What it does | Conflict |
|---|---|---|
| **Present but Not Remembered** ([2607.03372](https://arxiv.org/abs/2607.03372)), abstract | Layer-wise probing and causal interchange on frozen VLAs: visual history is decodable but mostly a redundant copy of the present, and is used only when the current frame is degraded | **High, methodological.** Our temporal axis must be cited as the tactile analogue. The new parts are touch (sparse, event-like), contact phases, predicted future touch in WAMs, closed loop and shift. C3 explicitly tests their pattern for touch |
| **TacInno** ([2611.26405](https://arxiv.org/abs/2611.26405)), abstract | Visuo-tactile VLAs rely little on touch because much tactile change is predictable from vision and actions; a tactile-off test; fixes it by training on the unpredictable part | **High, explanatory.** Weak reliance is not new. Our contribution must be where, when and under which conditions it is used. E2 adopts their innovation idea as a control |
| Causal Analysis of Robot Foundation Models ([2610.20750](https://arxiv.org/abs/2610.20750)), abstract | Activation patching in three VLAs: causally relevant information enters the action expert through mid-to-late cross-attention layers | Medium. Consistent with C-002 (late layers); not tactile |
| Steering Robustness into WAMs via Mechanistic Interpretability ([2607.14943](https://arxiv.org/abs/2607.14943)), abstract | WAM activations under distribution shift; contrastive steering, WA-LQR | Medium for E4: WAM interpretability under shift, but not tactile and not about reliance |
| N0-TWAM ([2607.23783](https://arxiv.org/abs/2607.23783)), abstract + model card | Tactile-native WAM; tactile-condition dropout; expects graceful degradation under visual shift | Low (our object of study); its dropout changes how ablations must be read |
| Tactile-WAM ([2606.26663](https://arxiv.org/abs/2606.26663)), UniTacVLA ([2606.31723](https://arxiv.org/abs/2606.31723)), TacVLA ([2603.12665](https://arxiv.org/abs/2603.12665)) | Architectural gating or attention ("tactile pollution", contact-aware gates, attention rising with contact) | Low; attention is not causal use. They motivate C2 |

No paper found that does contact-phase-resolved causal tactile interventions with matched modality controls in WAMs,
in open and closed loop, under shift. The search covered three queries and was not exhaustive. A deeper pass
through these papers' references is needed before the novelty sentence is written.

## 6. Cross-model candidates (Priority 4)

| Model | Checkpoints | Architecture access | Simulator | Data | Compute | Use |
|---|---|---|---|---|---|---|
| VTAM | released real-robot (chip, peel, wipe; full and latefuse arms) **verified** | full code; pilot.py internals | none (open loop only); UniVTAC needs training | released episodes | 4090 (5 GB) | E1, E2 |
| N0-TWAM | `NeoteAI/n0-twam-univtac-{absee,delta}` (8 UniVTAC tasks, Apache-2.0, ungated) **verified** | server code public; internal patching possible but not built | UniVTAC (adapter here) | UniVTAC HDF5 → LeRobot conversion released | ≥ 40 GB (model card) + RTX for Isaac | E3, E4 |
| UniVTAC policies | `byml/UniVTAC/checkpoints/<task>/{univtac, vision_only}` **verified** (listing) | UniVTAC code (ACT-family) | native | yes | small | E5: a built-in tactile vs vision-only twin |
| TacInno-VLA | `Lisavila/TacInno-VLA` sim (6 UniVTAC tasks) and real **verified** (listing; Gemma licence) | code on GitHub (not audited) | UniVTAC | yes | VLA-scale (not checked) | E5: a VLA trained to use unpredictable touch |
| Dream-Tac / HapticWAM | checkpoints exist (listing) | not audited | own setups | partial | not checked | lower priority |

**Open:** which Isaac Sim version N0-TWAM's UniVTAC data used. Neither its card nor its repo says, and UniVTAC's
4.5 and 5.1 data are not cross-compatible. Check `train_meta.json` paths or ask the authors before E3.

## 7. Minimum viable package and go/no-go

**MVP (one RSS paper):** E1 + E2 on VTAM chip and wipe, plus E3 on N0-TWAM for two tasks, plus the sensor-shift half
of E4. That supports C2-C5 and part of C6. **Stronger submission:** add the physics-shift half of E4 and E5 with the
UniVTAC tactile/vision-only twin.

| Gate | After | Go if | Else |
|---|---|---|---|
| G-E1 | E1 (about 2.5 GPU-h, 4090 eager, 2 tasks) | some naturalistic tactile operator shows a phase-specific effect: onset or loss median above 1.5× the floor, **and** a touch − camera contrast with CI excluding 0 in that phase | report C2 as negative (touch is not phase-specifically used in open loop) and go straight to E3. A null here does not decide closed loop |
| G-E3a | E3 smoke (2 tasks × native × 5 seeds) | native success ≥ 30% on both tasks (the model must work before ablations mean anything) and the logged chunk time is known | fix the adapter mapping (keys, tactile representation, Isaac version) before any ablation |
| G-E3 | E3 (2-3 tasks × 8 arms × 50 seeds) | the tactile no-contact (both) success drop exceeds the camera one by ≥ 15 points on ≥ 1 task (paired seeds, CI excluding 0) | the closed-loop C5 is negative; still publishable with E1 as "touch is not causally used in closed loop either" |
| G-E4 | E4 | the interaction (tactile effect under shift − nominal) exceeds the camera interaction, CI excluding 0 | C6 false: report it |

## 8. Compute estimates (Praneeth's infrastructure)

- **E1:** 41 conditions (36 input + native_rep + 4 internal) × 4 sampler seeds × about 120 windows per task. About 0.8 s per condition-window eager
  (VAE + world model 53 ms + 4 × 10-step action calls ≈ 4 × 190 ms; D-001), so about 75 min per task and **about
  2.5 GPU-h** for chip and wipe on a 4090. Halved with 2 seeds, or about 4× faster compiled.
- **E3:** unmeasured. VTAM's authors report N0-TWAM at 3.4 s per chunk eager (FINDINGS). At 20-40 chunks per episode,
  that is 1-2 min per episode, so 3 tasks × 8 arms × 50 seeds ≈ 1200 episodes ≈ **20-40 GPU-h** on a ≥ 40 GB GPU,
  plus Isaac on an RTX GPU. MVP (2 tasks × 6 arms × 30 seeds) ≈ 6-12 h. G-E3a measures the real cost first.
- **E4:** about 3 arms × shift levels × tasks × 30 seeds, similar per-episode cost.
