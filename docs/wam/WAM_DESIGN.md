# #11: touch-conditioned WAM inference: design, open-loop scorer, closed-loop protocol

For Praneeth. It builds on REPORT.md (C-001 to C-006, D-001, D-002), `reports/`, and issues #6, #10-#13, and is
independent of the reflex work (PR #14) and of #8. Audit of existing code: `scripts/vtam/pilot.py` scores windows
and swaps buffer rows; nothing on the branch schedules calls or dumps per-frame chunks, so nothing here duplicates
it. The GPU dump reuses pilot.py's loaders and sampler and stays Praneeth's.

## Hypothesis (publishable either way)

**H11:** at a matched compute budget, deciding *when* to call a tactile WAM, and *how many denoising steps* to
spend, from a causal touch signal reduces action error around contact onset (open loop) and raises task success at
equal latency (closed loop). It does so **beyond what vision and proprioception already tell the scheduler**.

FINDINGS found no paper that re-calls the model on touch or sets the step count from touch. FA-RDP switches steps on
vision and proprioception, which is why vision- and proprio-conditioned schedules are mandatory baselines, not
extras. A clear negative ("touch adds nothing beyond vision+proprio for scheduling") is also reportable: it would
match C-004's finding that VTAM's actions use touch no more than a camera view.

## Controls and axes (`scripts/wam/schedule_eval.py`)

| | Frequency axis (when to call; k fixed) | Steps axis (how many steps; calls every `step_call_period` frames) |
|---|---|---|
| fixed | fixed period at the budget | always k_lo, always k_hi |
| random | random calls, same count | random k_hi share, same rate |
| vision | camera frame change (same statistic, same size) | camera-gated k_hi |
| proprio | joint and gripper change | proprio-gated k_hi |
| touch | GelSight frame change (Dream-Tac statistic) | touch-gated k_hi |
| vision+proprio, vision+proprio+touch | combined causal logistic score (fitted leave-one-episode-out) | (benefit AUROC) |
| **privileged** | calls exactly at true onsets (no trigger latency) + the rest periodic | k_hi at true onsets ±2 frames |

The two axes are scored separately and never mixed in one comparison.

**Leakage rules (enforced in code and tested):** a decision at frame t reads signals up to t − `trigger_latency` only.
Every threshold and every combined model is fitted on the other episodes and applied unchanged to the held-out one,
so the realised budget varies and is reported (`freq_calls_per_frame_*`, `steps_hi_share_*`). Only the privileged
arm reads hindsight onsets.

**Execution realism:** `infer_latency` frames from a call to its chunk arriving. The old chunk keeps executing until
then, and the new chunk interrupts it with its first `infer_latency` actions skipped. Past a chunk's end the last
action is held (`freq_stale_frac_*`). Compute is modelled as T(k) = a + b·k ms per call. **Use compiled timings from
#10**; the defaults are the eager VTAM fit (53 + 18.9·k), under which step savings are overstated.

**Incremental information:** `benefit_incremental_touch` is the leave-one-episode-out AUROC of vision+proprio+touch
minus vision+proprio for predicting the frames where k_hi helps most; `freq_incremental_touch` is the same contrast
as trigger schedules. A test checks that a touch signal that copies proprio yields about 0.

## W2/W3 open loop: what Praneeth runs (GPU), then the CPU scoring

1. **Dump** (GPU, about 12-20 GPU-minutes on a 4090 for 10 chip + 10 wipe episodes; extends #11's estimate to two
   step counts and 2 seeds). For every frame t of each episode, run the full VTAM call at k = 3 and k = 10 with
   sampler seeds 42 and 43, using the 4-frame memory ending at t (the deploy loop's rolling buffer, `eval_xarm.py`).
   Save `chunks_3`, `chunks_3_s1`, `chunks_10`, `chunks_10_s1` (shape [T, 30, 10], the 30 executed actions × 10
   action channels) and `recorded` (the recorded actions). Use episodes **not** used in C-001 to C-006 if possible.
   The C-series windows were probably training episodes; record which is which.
2. **Signals** (CPU): `python scripts/wam/signals.py EP.parquet --out sig.npz`, then merge into the dump's `.npz`.
3. **Score** (CPU):

```bash
python scripts/wam/schedule_eval.py DUMPS_DIR --k-lo 3 --k-hi 10 --budget-frac 0.033 --trigger-latency 1 --infer-latency 3 --lat-a A_COMPILED --lat-b B_COMPILED --window 15 --out results/w011/open_loop.json
```

`--budget-frac 0.033` matches the deploy loop's one call per 30 frames; also report 0.066. `--infer-latency 3`
(110 ms at 30 Hz) is the eager 3-step call; set it from compiled timings.

**Open-loop go/no-go for closed loop** (all CIs over episodes, chip and wipe separately; peel excluded as in REPORT):
- **Go (frequency):** `freq_touch_minus_camera`, `_proprio` and `_random` all < 0 with CI upper bound < 0,
  **and** `freq_incremental_touch (vpt − vp)` < 0 with CI upper bound < 0.
- **Go (steps):** `steps_touch_minus_*` < 0 for all three controls, and `benefit_incremental_touch` > 0.05 with CI
  lower bound > 0.
- **No-go:** if touch is not better than vision+proprio on either axis, report it (it extends C-004 to scheduling)
  and do not spend closed-loop GPU time on touch scheduling.
- `freq_touch_minus_privileged` gives the headroom left for any trigger.

These are open-loop diagnostics: error against recorded actions, with no closed-loop drift and no change in what
the robot would have seen. They gate GPU time; they are never task results.

## Closed-loop protocol (C-011, after an open-loop go)

- **Platform:** UniVTAC (Isaac Lab + TacEx; public), tasks `insert_hole`, `insert_HDMI`, `pull_out_key` (outcomes
  depend on contact). **Model:** N0-TWAM's public UniVTAC checkpoints (`NeoteAI/n0-twam-univtac-*`; ≥ 40 GB GPU; its
  server exposes `num_inference_steps` and `action_num_inference_steps`). VTAM needs UniVTAC training first (#6).
- **Arms** (same initial states, 50 episodes per arm per task): for the frequency axis, fixed at the deploy rate,
  fixed at the matched budget, random, vision, proprio, touch, vision+proprio, vision+proprio+touch, and privileged
  (the simulator's contact state: a ceiling). For the steps axis, always-lo, always-hi, random, vision, proprio,
  touch, and privileged. Thresholds are calibrated on 20 separate calibration episodes per task, then frozen.
- **Primary:** success at matched mean latency (median and p95 of measured, compiled call latency). Secondary:
  contact-phase force peaks, time to seat, calls per episode, stale-action time.
- **Decision:** touch scheduling is supported if it beats the best of vision, proprio and vision+proprio by ≥ 10
  success points on at least one insertion task (paired, CI excluding 0), at equal or lower mean latency, and is not
  worse on the others. A Pareto plot (success vs latency) is the main figure.

## Infrastructure needed for UniVTAC (not built; listed so it can be scoped)

1. A **policy-server client** for N0-TWAM in UniVTAC: its documented client targets NeoSim, which returns 404.
   Observation packing (RGB views, GelSight, state), chunk decoding and action rate.
2. An **asynchronous execution loop**: call while the previous chunk runs, interrupt on arrival, skip stale actions.
   This is the same execution model as the scorer, so the scheduling code (`causal_triggers`, LOEO-calibrated
   thresholds) can be ported unchanged.
3. **Per-step logging**: signals, decisions, call issue and arrival times, compiled latency per call, the
   simulator's contact state (for the privileged arm and for evaluation only).
4. **Compiled timing** of the server (`torch.compile` with CUDA graphs), measured before any latency-matched
   comparison (#10).
5. An RTX-class GPU for Isaac Sim plus ≥ 40 GB for N0-TWAM. The scheduling and analysis code is CPU-only and ready.

## W1 and W4 (unchanged from the earlier design)

- **W1, causal touch reliance in contact-critical phases:** closed loop only (open loop is exhausted, C-001 to
  C-006). In UniVTAC: touch zeroed, touch donor-swapped, touch frozen at its pre-contact value from onset, plus
  same-size camera ablations; supports reliance if freezing touch at onset costs ≥ 15 points more than the camera
  ablation on insertion.
- **W4, OOD:** repeat W1's frozen-touch arm and the best W3 gate on held-out objects and any physical shift UniVTAC
  exposes (whether it exposes friction or stiffness is **open**; check its task configs). Report the interaction
  (OOD − in-distribution effect).

## Order

#10 compile → W2/W3 open-loop dump and scoring → (go) the UniVTAC client and smoke test (#13) → C-011 closed loop →
W1/W4.
