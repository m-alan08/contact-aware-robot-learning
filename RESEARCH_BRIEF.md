# Research brief

Received 2026-11-27. Text below is verbatim. Amendments by the PI are listed at the end.

```text
PROJECT: LOW-COMPUTE PRELIMINARY EXPERIMENTS FOR TACTILE ROBOTICS

Act as an autonomous research engineer. Inspect existing code,
implement small changes, run controlled preliminary experiments,
and submit bounded jobs to already available compute.

The goal is to identify a promising research direction with the
least GPU use possible. We are not trying to reproduce every paper
or build a complete new robotics system.

Complete useful work rather than stopping at a plan. Keep a record
of evidence, failures, blockers, and resource use.

============================================================
1. RESEARCH CONTEXT
============================================================

We are exploring four related but separate directions:

A. Agentic exploration frameworks:
Can contact feedback and reusable local responses reduce the time,
physical trials, and LLM tokens needed to learn a manipulation task?

B. Harness infrastructure:
Can better contact reporting, probe execution, or failure localization
help an agent choose useful corrections with less wasted exploration?

C. Tactile WAM interpretability:
How much does action generation causally rely on predicted future
touch? Which pathways matter, and how do they affect behavior beyond
binary task completion?

D. Efficient tactile prediction:
Can strategies used to reduce or remove future-video computation
transfer to tactile models without losing useful control behavior?

These are competing research directions. Do not combine all four
into one architecture.

Our preferred agentic philosophy:
Provide useful capabilities and reliable evidence while leaving
experiment selection flexible. Avoid hand-writing an elaborate
search procedure that merely compensates for a weaker agent.

A possible framework improvement is letting an agent discover,
validate, and retain contact-response routines. These run locally
when appropriate rather than requiring an LLM decision at every
small correction.

However, executable skills and fast force primitives already exist.
Simply adding a skill library, tactile input, or a local controller
is not sufficient novelty.

RAX's air-fryer example reports a 72-minute agent session and an
18-second compiled program. Treat that as motivation, not a matched
baseline for our experiments or a universal task-learning time.

Our target is total acquisition cost at comparable reliability,
not just fast execution after the skill has already been learned.

The shared literature review:
https://docs.google.com/document/d/1pQM9RT8lYsrFsEhNqv0bwV3WVRf7RspNpocH1YcG_EA

Read it if available through existing access. Some older sections
prioritize forecast mismatch; this brief additionally includes the
recent agentic exploration and inference-efficiency directions.

============================================================
2. AUTONOMY AND RESOURCE LIMITS
============================================================

Inspect available hardware, existing environments, mounted datasets,
checkpoints, scheduler access, and authorized API access first.

Use this priority order:
1. Code inspection and CPU tests.
2. Recorded-trajectory analysis.
3. Small CPU-capable simulation experiments.
4. Frozen-model inference on one GPU.
5. Small training experiments only if earlier evidence warrants them.

Defaults:
- No multi-GPU jobs.
- No model pretraining or full-backbone fine-tuning.
- No local hosting of a large LLM.
- No cloud GPU rental or new paid services.
- Use existing authorized compute and API budgets.
- Do not assume a ChatGPT subscription supplies API credits.
- Prefer CPU; otherwise try a single available 16–24 GB GPU.
- If the actual model cannot fit, report the measured requirement.
  Do not promise that all tactile WAMs fit in 24 GB.
- Initial GPU allowance: at most 2 GPU-hours total for feasibility
  and frozen-model pilot work on already allocated resources.
- Checkpoints and data: inspect manifests and sizes before download.
  Prefer existing local copies and selected episodes.
- Do not automatically download complete multi-task datasets.

Build budget limits into scripts. Count unsuccessful runs and retries.
Once the allowance is exhausted, summarize results and prepare the
next jobs without silently expanding the budget.

Simulation only. Do not move physical hardware.

Submit jobs autonomously within these limits if an existing account
and scheduler are configured. Otherwise run locally where feasible.
Never report queued jobs as completed experiments.

============================================================
3. REPOSITORIES TO INSPECT
============================================================

Clone source only, avoiding automatic LFS weight downloads.
Read repository instructions before setup. Record exact commit SHAs.
Use separate environments where dependency versions conflict.

PRIMARY EXECUTION BASE:
https://github.com/showlab/ForceHarness.git

FRAMEWORK REFERENCES:
https://github.com/robot-agent-exploration/rax.git
https://github.com/robot-agent-exploration/skills-lib.git
https://github.com/NVlabs/ASPIRE.git
https://github.com/NVlabs/ENPIRE.git

VIDEO / GENERATION REFERENCES:
https://github.com/pairlab/TAPESTRY.git
https://github.com/hustvl/FasterWAM.git
https://github.com/yuantianyuan01/FastWAM.git

TACTILE MODEL CANDIDATE:
https://github.com/dextacwam/DexTacWAM.git

ADDITIONAL CANDIDATE LINKS TO VERIFY BEFORE SETUP:
https://github.com/LogosIntelligenceLab/TacPAC
https://github.com/NTUMARS/Contact-Harness

Do not install every repository.
ForceHarness is the first runnable infrastructure target.
The other framework repos are initially design references.

RAX main is an index. Its actual implementations live on branches.
Inspect branch documentation before choosing one. Do not install
Isaac Sim or a large benchmark merely to borrow a skill schema.

For TacDyn-WAM, auxiliary tactile prediction, T-Rex, and other papers:
follow official paper/project links to locate code. Do not invent
repository URLs or assume checkpoints are released.

If an existing WAM interpretability workspace is present, inspect
and reuse its working logging/evaluation infrastructure before
building another copy.

============================================================
4. INITIAL FEASIBILITY REPORT
============================================================

Create a short table for each track:
- Runnable baseline
- Required assets
- Available evaluation setting
- CPU/GPU requirements
- Estimated setup effort
- Cheapest informative experiment
- Blockers

For neural models, explicitly check:
- Correct checkpoint and configuration
- Required camera/tactile inputs
- Sensor representation and embodiment
- Whether data support open-loop analysis
- Whether a compatible closed-loop simulator actually exists

A real-robot checkpoint plus recorded data does not automatically
provide a simulated task-success benchmark.

Choose one runnable baseline for the agentic tracks and at most
one tactile neural model for the first GPU pilot.

============================================================
5. TRACK A: FRAMEWORK / EXECUTABLE RESPONSE REUSE
============================================================

Hypothesis:
Agent-generated contact-response routines reduce total skill
acquisition cost compared with ordinary persistent agent memory.

First inspect whether the baseline already has equivalent
executable reuse. If it does, identify a specific missing capability
rather than rebuilding the same feature.

Minimal feature:
Allow the agent to register and invoke a bounded routine using
existing primitives. Store:
- Observable applicability conditions
- Parameters
- Success and failure conditions
- Timeout
- Provenance from attempts that produced it

The agent chooses and constructs the routine.
Do not hand-code a task solution.

Comparison:
A0. Existing agent with its normal history and available skills.
A1. Same agent with the proposed additional reuse mechanism.

Keep observations, primitives, model, reasoning settings, and
exploration budgets equal.

Start with one supported contact-rich ForceHarness task.
Prefer insertion if it is usable; otherwise select the smallest
supported task with repeated recoverable contact failures.

Pilot:
- One paired session first.
- Then three paired sessions total if the implementation works.
- At most five attempts per session per condition.
- Fresh memory at each session's start.
- Persistent memory within each session.
- No cross-condition sharing of learned routines.

Measure:
- Total acquisition wall time
- Tokens and model calls
- Physical action attempts and resets
- Routine creation/debugging costs
- Success over the exploration sequence
- Success on five fresh initial states after freezing the library

Do not claim faster learning from a method that succeeds less often.
Report acquisition cost and held-out success together.

============================================================
6. TRACK B: HARNESS / CONTACT EVIDENCE
============================================================

Hypothesis:
A specific improvement in contact evidence reduces wasted retries.

Inspect ForceHarness's existing physics translation and primitives.
They already handle local contact regulation and physical summaries.

Use baseline failure traces to identify ONE gap, such as:
- Commanded motion versus actual progress being hard to compare
- Contact evidence not clearly associated with a program stage
- Missing uncertainty or timing needed to interpret an event

Possible intervention:
A compact, time-aligned report describing the relevant contact
transition, measured progress, and uncertainty.

Only implement it if this information is not already adequately
available.

Comparison:
B0. Original tool result.
B1. Modified tool result.

Keep sensing, control, tools, and available underlying information
fixed if testing presentation. If adding new sensor information,
label that as a separate sensing intervention.

Start with CPU tests on recorded traces:
- Correctness
- No hidden-state leakage
- Report size
- Time alignment
- Handling missing/noisy observations

Then use the same small paired-session protocol as Track A.
Do not combine A and B until their individual effects are measured.

If reset cost dominates, investigate reset verification or replayable
initialization as an alternative infrastructure intervention.
Measure that bottleneck before building it.

============================================================
7. TRACK C: INTERPRETABILITY
============================================================

Hypothesis:
Predicted tactile features causally influence particular action
properties, and their usefulness depends on contact conditions.

Use a frozen released model. No backbone training.

Start with 20–50 short trajectory windows from a small number of
episodes. Split by episode, not adjacent frames.

Step 1: Cache compact features in one inference pass.
Save selected layers, pooled features, or selected token groups.
Do not dump every attention matrix at every layer and timestep.

Step 2: Train cheap linear probes on CPU.
Use quantities the dataset actually supports, such as contact state,
slip labels, or measured force.
Do not fabricate labels or equate all tactile-image variation with slip.

Compare probes against simple current-observation/history baselines.
Predictability alone does not prove causal use.

Step 3: Pathway-level interventions.
Alter future-tactile information while preserving current tactile,
visual, language, and proprioceptive inputs where possible.

Use matched donors/controls. Check whether the representation mixes
modalities before calling an intervention tactile-specific.

Measure immediate changes in:
- Gripper commands
- Translation/rotation
- Action smoothness
- Other observable action properties

Only make task-success or recovery claims with a compatible
closed-loop evaluator.

Step 4: Head localization only if a pathway effect exists.
Screen groups first, then a few candidate heads.
Validate candidates on separate episodes against random-head controls.
Attention weights alone are not head-importance evidence.

Denoising pilot:
Vary video, tactile, and action steps separately where supported.
Start with the default and one lower supported setting.
Add more settings only if the result is informative.

A one-pass predictor may have no denoising-step parameter.
Zero future-token computation is an architectural change, not
necessarily setting an existing sampler's step count to zero.

============================================================
8. TRACK D: VIDEO STRATEGIES APPLIED TO TACTILE MODELS
============================================================

Hypothesis:
Useful contact-dynamics knowledge can remain in action generation
without explicitly computing future tactile tokens at deployment.

First profile:
- Observation encoding
- Future visual computation
- Future tactile computation
- Action sampling
- Peak GPU memory
- Full model-call latency

Use batch size one, warmup, synchronized timings, and the same
precision/configuration across comparisons.

Identify whether future tactile computation is a meaningful
bottleneck. If not, do not frame its removal as a major speed win.

Distinguish:
1. Fewer iterative tactile prediction steps.
2. One-pass predictive tactile features.
3. No future-tactile computation.
4. Merely omitting the final tactile-image decoder.

These are not interchangeable.

Cheapest first experiment:
Use supported sampling settings on an existing checkpoint and
measure runtime plus action changes. This is diagnostic evidence,
not proof that an untrained sampling regime is a good method.

Training comparison, only if justified:
D0. Predictive tactile baseline.
D1. Training-only auxiliary tactile prediction.
D2. Shared predictive/action training with an explicit action-only
    branch matching deployment.

Keep live tactile inputs in every condition.
Match data and training budgets.

Do not present deleting tokens from an unchanged checkpoint as a
fair evaluation of a retrained action-only architecture.

If large-model training exceeds our budget:
Use frozen encoders and a small controlled model to test the training
objective. Clearly label this a small-scale feasibility study,
not a reproduction of TAPESTRY or a large tactile WAM.

Do not assume LoRA is always cheapest: account for activation memory
and backward-pass cost. Linear probes and frozen-feature experiments
come first.

============================================================
9. FAIRNESS AND COMPUTE-SAVING RULES
============================================================

- CPU tests before simulator tests; simulator tests before API runs.
- Use the same model in both sides of an agent comparison.
- Do not replace the baseline with a weaker model to save money.
- No large sweeps of prompts, tasks, seeds, or architectures.
- Inspect one factor at a time.
- Pair initial conditions across treatments.
- Separate development seeds from confirmation seeds.
- Keep final test outcomes out of the agent's learning context.
- Include timeouts, failed attempts, and invalid routines.
- Measure tokens directly; shorter wall time does not imply fewer tokens.
- Keep simulation-time, wall-time, and reset-time measurements separate.
- Use recorded traces to debug interfaces, not to claim counterfactual
  closed-loop success.
- Disable optional video recording, not observations required by a model.
- Cache frozen encoder outputs for compatible offline experiments.
- Do not reuse caches after changing inputs or weights they depend on.
- Do not quantize one condition but not the other.
- If memory optimizations alter numerics, validate against a small
  reference run before interpreting the result.
- Prefer sequential GPU jobs and free memory between experiments.
- Do not keep a GPU allocated during CPU analysis or agent API waits.
- Stop deterministic failure loops after diagnosis.

Physical OOD means held-out physical conditions such as friction or
compliance. New colors or random initial states do not establish it.

Force feedback is not automatically fingertip tactile sensing.
Treat the first harness pilot as force/contact infrastructure unless
an actual tactile input is implemented and tested.

============================================================
10. PAPER AND PROJECT READING MAP
============================================================

Read methods, relevant ablations, limitations, and code availability.
Do not read every paper cover to cover before starting.
Prioritize sources relevant to the currently runnable experiment.

PRIMARY AGENTIC / HARNESS REFERENCES

ForceHarness:
https://showlab.github.io/ForceHarness/
https://arxiv.org/abs/2611.21099

RAX:
https://robot-agent-exploration.com/
https://arxiv.org/abs/2610.22496

ASPIRE:
https://research.nvidia.com/labs/gear/aspire/
https://arxiv.org/abs/2607.00272

ENPIRE:
https://research.nvidia.com/labs/gear/enpire/
https://arxiv.org/abs/2606.19980

Contact Harness, a distinct paper from ForceHarness:
https://ntumars.github.io/ContactHarness/
https://arxiv.org/abs/2611.29377

VLA-Touch:
https://arxiv.org/abs/2507.17294

Tactile-ETA:
https://no-518.github.io/tactile-eta/

Error Identification and Recovery in Robotic Snap Assembly:
https://arxiv.org/abs/2103.13532

Playful Agentic Robot Learning / RATs:
https://playful-rats.github.io/

CLIMB:
https://arxiv.org/abs/2410.13756

Pigey:
https://arxiv.org/abs/2607.21725

SARM2:
https://arxiv.org/abs/2606.10305

Hyperband, only if rollout allocation becomes the bottleneck:
https://arxiv.org/abs/1603.06560

VIDEO / GENERATION REFERENCES

TAPESTRY:
https://tapestry-wam.github.io/
https://arxiv.org/abs/2610.36823

Faster-WAM, the future-conditioning paper:
https://arxiv.org/abs/2608.04404

Fast-WAM:
https://arxiv.org/abs/2603.16666

DreamZero:
https://arxiv.org/abs/2602.15922

AW-0:
https://arxiv.org/abs/2610.30136

Additional background previously discussed:
FloMo, OpenVLA, OpenWAM, Long-WAM, and work examining whether
additional denoising improves robot actions.
Resolve exact primary sources before using them. They are not
mandatory dependencies for the first experiments.

TACTILE PREDICTION / CONTROL REFERENCES

DexTacWAM:
https://dextacwam.github.io/
https://arxiv.org/abs/2609.24976

TacDyn-WAM:
https://enyi-bean.github.io/TacDyn-WAM-Page/
https://arxiv.org/abs/2610.00638

Visuo-tactile Diffusion Policy with Auxiliary Tactile Dynamics Prediction:
https://arxiv.org/abs/2611.02677

TacPAC:
https://arxiv.org/abs/2609.05266

T-Rex:
https://arxiv.org/abs/2606.17055

Reactive Diffusion Policy:
https://reactive-diffusion-policy.github.io/

TouchWorld:
https://arxiv.org/abs/2607.07287

ForeTac-VLA:
https://arxiv.org/abs/2609.20980

ForeTac:
https://arxiv.org/abs/2610.18118

ViTacWorld:
https://vitacworld.github.io/

Inference-time Policy Steering via Vision and Touch / ViTaL:
https://arxiv.org/abs/2606.14981

VT-WAM:
https://arxiv.org/abs/2607.02503

Tactile-WAM:
https://arxiv.org/abs/2606.26663

Being-H0.8 project report:
https://research.beingbeyond.com/being-h08

SUPPORTING REPRESENTATION / INTERPRETABILITY REFERENCES

MuSe:
https://jadenvc.github.io/multisensory-continual-learning/
https://arxiv.org/abs/2606.30988

TactileJEPA:
https://arxiv.org/abs/2609.24385

V-JEPA 2:
https://arxiv.org/abs/2506.09985

RoboPack:
https://arxiv.org/abs/2407.01418

Dexterous Tactile World Model:
https://arxiv.org/abs/2609.34286

Causal analysis of robot foundation models:
https://docs.goodfire.com/assets/reports/vla-interface.html

MultiModal PolicyConsensus:
https://arxiv.org/abs/2509.23468

PCGrad:
https://arxiv.org/abs/2001.06782

LLM4Robot-Bench / earlier PhysLadder reference:
https://arxiv.org/abs/2610.34527

UNVERIFIED ITEM FROM EARLIER DISCUSSION

"TacHarness: Agentic Infrastructure for Continually Improving
Visuotactile Robot Policies" appeared in a secondary listing.
We did not verify its manuscript. Do not confuse it with ForceHarness
or Contact Harness, and do not rely on unverified technical claims.

Validate titles and links when reading. This bibliography is a
starting map, not proof that every earlier summary was correct.

============================================================
11. DELIVERABLES AND JOB SUBMISSION
============================================================

Maintain:
- RESEARCH_BRIEF.md
- feasibility.csv
- experiment_registry.csv
- configs/
- scripts/
- results/
- REPORT.md

For each experiment record:
- Hypothesis
- Baseline and treatment
- Commit/configuration/data versions
- Seeds and budgets
- Expected falsifying outcome
- Actual result and limitations

Before submitting a GPU job:
- Run the smallest local smoke test.
- Measure peak memory on a representative input.
- Request one GPU only, with a short wall-time limit.
- Set a unique output directory and resume behavior.
- Record scheduler job ID.
- Check for duplicates before resubmitting.

Finish with:
1. What actually ran.
2. Resource use, including failed runs.
3. Results with paired differences and uncertainty where feasible.
4. Which claim each result supports, and which it does not.
5. Continue / revise / stop for each track.
6. The cheapest next experiment.

A null result is useful. Do not keep increasing complexity until
something appears positive. Do not claim novelty or publication
readiness from these preliminary tests.
```

## Amendments

| Date | Amendment |
|---|---|
| 2026-11-27 | Compute: use the PI's existing RunPod credits (prepaid balance $140.39 at start) for GPU pods, CPU pods and the agent LLM. This replaces "No cloud GPU rental or new paid services" for RunPod only; the 2 GPU-hour initial allowance still applies. The GT cluster (Futurama) is unreachable (College of Computing network outage since 2026-11-26). |
