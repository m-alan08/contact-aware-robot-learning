# C-007: where encoded touch reaches VTAM's actions, and whether steering that pathway raises tactile reliance

Owner: Aarav. Execution: Praneeth (one GPU, about 1 GPU-h per task). Open loop, frozen released weights. Decision rules
below were fixed before any GPU run; `scripts/vtam/analyze_pathway.py` applies them verbatim.

## Question

> Why does VTAM underuse touch despite encoding it, and does amplifying the internal touch pathway make its actions
> more touch-sensitive, specifically where touch is not predictable from vision?

**What is already known** (do not re-test):
- Touch is encoded: late touch rows predict GelSight change far better than state (C-003).
- It is not used more than a camera view: swapping touch moves actions no more than a same-size camera swap (C-001,
  C-004, C-006), and the effect sits in late layers for every view (C-002).
- Why, at the data level: much tactile change is predictable from vision and actions (TacInno, arXiv 2611.26405); VTAM
  itself names "modality collapse". Encoded-but-redundant has been shown for visual history in VLAs (2607.03372).
- Steering exists at the action/sampling level (TouchGuide 2601.20239, ViTaL 2606.14981) and at the activation level in
  VLAs without a modality focus (RoboIRS 2610.04681; 2610.20750; WAM steering under shift 2607.14943).

**What is new here:** the mechanism-level "why" (which internal route touch takes to the action expert) and an
activation-level intervention aimed specifically at tactile reliance, with same-size camera controls. A three-search
literature check (2026-11-30) found no prior work on that combination; read TacInno and 2610.20750 in full before
claiming novelty.

## Mechanism being tested

VTAM's world model runs once per call and caches 28 per-layer buffers, each `[3 views, 288 rows, 2048]`. Action-expert
layer i cross-attends to the flattened buffer of WM layer i (keys 0-287 realsense_0, 288-575 realsense_1, 576-863
GelSight) at each of the 10 denoising steps (`scripts/vtam/NOTES.md`). 10 of the 28 WM layers attend across views, so
touch information can reach the action expert two ways:

- **direct**: the action expert attends to the GelSight rows;
- **indirect**: touch is mixed into the camera rows by the cross-view layers and read from there.

If touch is mostly indirect, single-view ablations (C-004) measure the wrong thing, and amplifying attention to the
GelSight keys should do little. If it is direct but weakly weighted, amplifying those keys should raise touch
sensitivity more than amplifying a camera view's keys does.

## Design (`scripts/vtam/pathway.py`)

Windows: E1's contact-phase plan (`vtam_plan.plan_episode`, 2 windows per phase per episode), C-004's 8 episodes per
task, donor = same contact phase in another episode (`vtam_plan.phase_donors`). World-model passes with identical
WM noise: native (N), donor GelSight memory frames (Dt), donor realsense_0 memory frames (Dc); plus N re-seeded (R).
4 sampler seeds, paired across conditions.

**Q1, route (buffer row patching):**

| condition | buffer | measures |
|---|---|---|
| `tac_total` | Dt | whole effect of the touch swap |
| `tac_direct` | N with Dt's GelSight rows | what the action expert reads off the touch rows |
| `tac_indirect` | Dt with N's GelSight rows | what leaked into the camera rows |
| `tac_direct_{early,mid,late}` | direct swap in one third of the layers | where the direct read happens |
| `cam_*` | the same with realsense_0 (288 rows, same size) | control |

**Q2, steering (`scripts/vtam/steer.py`):** add log(alpha) to the action expert's attention logits for one view's
keys (touch, or realsense_0 as the same-size control) in all or late layers; alpha 0 (knockout), 2, 4. Run each on N,
Dt and Dc. "null" (hook installed, zero bias) is the reference, so every comparison uses the same attention kernel.

- touch sensitivity S_T = d(a(Dt), a(N)); camera sensitivity S_C = d(a(Dc), a(N)); distortion = d(a_steered(N), a_null(N))
- gain = median over windows of S under steering / median under null

**Descriptive:** per-layer leakage (RMS change of camera rows under the touch swap, relative to the re-seed change),
and per-layer probes (LOEO AUROC of contact from each view's pooled rows).

Distance: RMS over the 54-step chunk of the per-step norm over the 6 joints, median over seeds, in units of the
window's seed-pair noise floor (C-series convention). CIs: 95% episode bootstrap.

## Decision rules (fixed)

**Q1 route** (per task, touch and camera separately):
1. Precondition: `tac_total` CI lower bound > 1 x floor. Otherwise "no effect to decompose".
2. Shares = median(E_direct) / median(E_total), same for indirect.
   - "direct" if the direct share CI is > 0.5 and the indirect share CI upper bound < 0.5;
   - "indirect" if the reverse;
   - "both" if both CIs are > 0.5 (redundant routes);
   - else mixed / inconclusive.
3. Specificity: indirect share, touch minus camera (CI reported).

**Q2 steering (primary: touch keys, all layers, alpha 2; control: realsense_0 keys, same):**
- **Supports** if the touch gain CI lower bound > 1.1 **and** CI of [log gain(touch steer) - log gain(camera steer)] > 0.
- **Contradicts (not steerable)** if the touch gain CI upper bound < 1.1.
- **Contradicts (not specific)** if the log-gain difference CI upper bound < log 1.1.
- Otherwise inconclusive.

**Secondary (TacInno prediction):** the primary gain is larger in high-innovation windows (touch change not explained
by camera and proprio change, `analysis.innovation`) than in low-innovation ones. Reported with CIs, by contact phase
too. Not a decision rule.

**Consistency check:** the touch knockout's sensitivity (alpha 0) should approach the `tac_indirect` share. A large
mismatch means attention scaling and row patching disagree about the route; report it rather than pick one.

## What each outcome means

| Q1 | Q2 | Reading |
|---|---|---|
| indirect | not steerable | touch is used through vision's rows; the "underuse" in C-004 is partly a measurement artefact of row-level ablations |
| direct | supports | the action expert reads touch directly but weights it little; the pathway can be turned up (restoring *reliance*, not yet *task-appropriate* reliance) |
| direct | not specific | any amplified view raises sensitivity: general instability, not a touch pathway |
| no effect | any | touch does not reach actions open loop on this task; Q2 gains would be amplifying noise |

"Task-appropriate" needs closed loop (E3/E5 in `PAPER_PLAN.md`) and is not claimed here.

## Run (Praneeth)

```bash
bash scripts/vtam/run_pathway.sh dry     # CPU: plan.json, window count, GPU-h estimate
bash scripts/vtam/run_pathway.sh smoke   # 4 windows; prints the hook check (must pass) and every code path
bash scripts/vtam/run_pathway.sh chip    # primary
bash scripts/vtam/run_pathway.sh wipe    # replication (phase-independent readouts only)
python scripts/vtam/analyze_pathway.py /workspace/out/c7_main_chip /workspace/out/c7_main_wipe --dest results/c7
```

Cost: (14 decompose + 13 steer x 3 inputs) x 4 seeds = 212 action calls per window, about 0.2 s each on a 4090 (eager),
so about 43 s per window. About 80 windows per task, so about 1 GPU-h per task, 2 GPU-h for both tasks. Increase
`--steer_layers` (e.g. add `early mid`) only after the primary is read.

Check before reading anything else: the smoke log line `hook check` (the zero-bias hook must reproduce the original
processor to < 0.1 x seed floor; the script stops otherwise), and `native_rep` near the floor.

## Limitations

- Open loop on replayed real-robot data: "more touch-sensitive actions" is not "better task outcomes".
- Donor swaps are in-distribution inputs, but row patching and attention scaling create states the model never saw;
  distortion is reported for every steer, and the camera-steer control absorbs generic instability.
- Rows are not modality-pure even within a view: within-view self-attention mixes current and future frames, so
  "touch rows" means rows of the GelSight view, both current and future.
- Wipe phase labels are unreliable (EXPERIMENT_QUEUE.md audit); wipe is replication only.
- Head-level localisation (brief step 4) only if Q1 finds a route and Q2 supports.
