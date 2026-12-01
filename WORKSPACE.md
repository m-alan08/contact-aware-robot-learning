# Workspace

Shared status and handoff for the low-compute tactile robotics direction ([RESEARCH_BRIEF.md](RESEARCH_BRIEF.md)).
Anyone picking this up: read Board, Open decisions and Next steps, then the latest Log entries. Add a dated line to
the Log when you change anything. Branch: `direction/low-compute-tactile`.

## Board

| Track | State | Since | Next step | Waiting on |
|---|---|---|---|---|
| A routines vs memory | stop (A-008 inconclusive; A-009 ceiling) | 2026-11-28 | GLM: A-003 contradicts. Kimi: A-005 held-out lead did not replicate (A-006 contradicts: 10/30 vs 15/30 and 7/30) | - |
| B contact evidence | stop | 2026-11-28 | GLM: B-001 contradicts. Kimi: A-005 B rule contradicts (fewer false claims in 1 of 4 sessions) | - |
| C VTAM interpretability | done (stop touch-specific angle, open loop) | 2026-11-28 | neither future touch (C-001) nor current touch (C-004) moves actions more than a same-size camera swap; late layers carry every view | user: closed-loop sim? |
| D VTAM efficiency | done | 2026-11-28 | future touch small on all 3 tasks; D-002: 3 action steps within noise, ~55% faster (open loop) | - |

## Where things are

| What | Where |
|---|---|
| Brief (verbatim) and amendments | [RESEARCH_BRIEF.md](RESEARCH_BRIEF.md) |
| Feasibility per track and candidate | [feasibility.csv](feasibility.csv) |
| Experiments (planned, running, done) | [experiment_registry.csv](experiment_registry.csv) |
| Cloned repos and commit SHAs | [third_party.csv](third_party.csv) (clones live in `third_party/`, git-ignored) |
| Earlier H1/H2 results | [prior_results/](prior_results/) |
| Results page (anyone with the link) | https://claude.ai/artifact/BsoRRYK8tFB6sC54tdQfJB |
| Findings summary (private; ask Praneeth for access) | https://claude.ai/artifact/6J62B3pSDrCRmLyp2Ztwyp |
| Final write-up | [REPORT.md](REPORT.md) |

Setup to reproduce the clones: `GIT_LFS_SKIP_SMUDGE=1 git clone <repo> third_party/<name>` then
`git -C third_party/<name> checkout <commit>` from [third_party.csv](third_party.csv).

## Compute and budget

| Resource | Source | Cap | Used |
|---|---|---|---|
| GPU | RunPod pods, 1 GPU, 16-24 GB preferred | 2 GPU-h (brief) | 0 |
| CPU (sim, agent sessions) | RunPod CPU pod `k0h7ls24iwzm8f` (cpu3c, 8 vCPU, $0.24/h), created 2026-11-27 22:24 UTC | stop when idle | running |
| Agent LLM | RunPod public endpoint GLM-5.3 (`b1dd8hy2hqo1nb`), $0.77/M in, $2.42/M out, $0.143/M cached in | set per experiment | $0 |
| RunPod balance | prepaid | - | $140.39 at start (2026-11-27) |

Futurama (GT cluster) is unreachable since 2026-11-26 (College of Computing network outage). Nothing runs on the
laptop beyond seconds-long checks.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-27 | ForceHarness HiddenPhys `peg_in_hole_hard` is the A/B baseline | Insertion, CPU-only MuJoCo, typed contact events, paired seeds, cost logging already in the episode record |
| 2026-11-27 | Agent model GLM-5.3 on both sides of every agent comparison | Only LLM reachable with existing credits; supports function calling. Paper results used GPT-6 Astra, so absolute numbers are not comparable |
| 2026-11-27 | VTAM (not on the brief's list) is the one tactile model for the GPU pilot | DexTacWAM releases only its stage-1 encoder; TacPAC releases nothing; TAPESTRY/Fast-WAM/Faster-WAM have no tactile input. VTAM has frozen stage-2 checkpoints (full and latefuse arms) and per-episode data on HF |
| 2026-11-27 | Tracks C/D are open-loop only | No simulator released for VTAM; no task-success claims |

## What the baseline already has (Track A novelty check)

- ForceHarness: self-terminating force primitives (`search`, `insert`, `press`, `slide`, ...), typed contact events
  and quantities with sigma. Each episode is a fresh conversation; nothing carries over except an optional static
  playbook. Code-as-Policies baseline writes a whole program per episode.
- RAX / skills-lib: agent-written `SKILL.md` + `run.py`; applicability and checks are prose; "verified" is
  self-reported runs; no timeout field. README: air fryer 72 min agent vs 18 s program; skills-lib's own air-fryer
  SKILL.md says whole episodes took 168-210 s.
- ENPIRE: `@skill` registry with versions, call counts, success rate, pending/verified/deprecated; no
  applicability conditions, no timeout; library is per run.
- ASPIRE: markdown skill library; independent verifier re-solves on 5 seeds.
- Not covered anywhere: routines whose applicability, success, failure and timeout are typed conditions over contact
  events that the harness checks while running them, and an A/B of retention vs plain memory on acquisition cost.

## How to run Track A

Code: [scripts/forceharness/](scripts/forceharness/) (`routines.py`, `session.py`), tests in [tests/](tests/), config
[configs/a001.yaml](configs/a001.yaml). Locally: install ForceHarness `[dev,sim]` in `third_party/ForceHarness/.venv`, then
`third_party/ForceHarness/.venv/bin/python -m pytest -q tests`. On a CPU pod: `scripts/forceharness/setup_pod.sh`, then put
`FH_API_KEY` (RunPod key) and `FH_API_BASE=https://api.runpod.ai/v2/b1dd8hy2hqo1nb/openai/v1` in
`/workspace/ForceHarness/.env` (never commit it; the pod's own `RUNPOD_API_KEY` gets 403 on public endpoints), and run
`cd /workspace/car/scripts/forceharness && MUJOCO_GL=osmesa /workspace/venv/bin/python session.py --config ../../configs/a001.yaml --cond A0 --block calib --session 0 --out /workspace/runs/a001`.

## A-001 pre-registration (2026-11-27, before any pilot session)

- **Claim tested:** with the same model, observations, primitives and budgets, letting the agent define routines that
  the harness runs (A1) lowers practice-phase acquisition cost versus notes memory alone (A0), without lowering
  held-out success.
- **Unit:** a session (5 practice attempts with feedback and review, then 5 frozen held-out attempts). A0 and A1 share
  seeds within a session. Sessions 0-2 use seeds 9100-9129 (none used in development).
- **Primary (reported together):** (1) held-out successes out of 5; (2) practice-phase cost: input tokens, output
  tokens, model calls, executed primitives, wall time (reset and sim time reported separately).
  Secondary: practice successes, routine definitions and rejected definitions, routine runs and their statuses,
  held-out cost, false success claims.
- **Calibration (exploratory, dev seeds 9000-9002, A0 single attempts):** 1/3 success; $0.015-0.044, 10-12 model
  calls, 65-256 s wall per attempt. Per-attempt cost varies about 3x, so 3 sessions can only show large effects.
- **Smallest effect of interest:** 25% lower practice input tokens or executed primitives.
- **Rules (descriptive pilot, n = 3 sessions, no significance test):** *supports* if A1 practice cost is lower by
  at least 25% in at least 2 of 3 sessions and A1 held-out success is at most 1 episode below A0 in every session;
  *contradicts* if A1 held-out success is 2 or more below A0 in 2 of 3 sessions, or A1 practice cost is not lower in
  any session; otherwise *inconclusive*. *Mechanism check:* if A1 runs no routine in held-out attempts, A1 did not use
  the capability and the comparison says nothing about it.
- **Session 0 is the implementation check.** If it exposes a bug in the runner or routine tool, its results are
  marked invalid, the bug is fixed with a test, and the pilot uses sessions 1-3 on new seeds (9130-9139).
- **Budget:** $8 cap per session (enforced in `session.py`); expected about $0.5 per session.
- **Amendment 1 (2026-11-28, after session 0, before sessions 1-3).** Session 0 ran without errors, but the A1 agent
  defined no routine in 5 practice reviews; it wrote its whole working procedure into notes instead. The mechanism
  check failed, so session 0 says nothing about routines. Change, A1 only: the review message now says what
  define_routine does ("saves a sequence of steps that the harness then runs with one run_routine call"). Nothing else
  changes. The pilot is sessions 1-3 (seeds 9110-9139); session 0 is reported separately as the implementation check.
  If A1 still adopts no routine, that non-adoption is the result and Track A stops with this model. Analysis
  `analyze_a001.py --pilot 1 2 3`, frozen at sha256 `5f11c0457aebe94d...` before sessions 1-3.

## B-001 pre-registration (2026-11-28, before any B1 session; A0 pilot results not yet read)

- **Gap (from 23 recorded A0/A1 attempts, CPU):** search/insert report `dropped`/`seated` relative to their own start,
  so a free-air descent reads like insertion. 4 of 5 A0 failures were released after a free-air `seated` and claimed
  success; 4 A0 "successes" were lucky drops (released above an aligned hole, true depth before release -10 to -30 mm).
  The tool heights needed to see this are in the results but have to be compared across primitives by hand.
- **B1 (presentation only; sensing, control, tools unchanged):** every primitive result gets one line, e.g.
  `surface reference: tool ends 17 mm ABOVE the highest surface touched from above (tool z 0.900 m, during search, 4
  primitives ago)` ([evidence.py](scripts/forceharness/evidence.py)). Built from contact_start positions already in
  the reports. Replay check: inserted attempts read 30-31 mm below; not-inserted ones read -17 to +25 mm.
  CPU tests: correctness, no truth input, < 140 characters, highest-contact time alignment, no-contact case, A0 output
  byte-identical to ForceHarness. The first design (most recent contact) failed the replay check and was dropped.
- **Comparison:** B0 = the A0 arms of A-001 sessions 1-3 (same code path and seeds; shared, not rerun). B1 = A0 + the
  line, sessions 1-3, same seeds. Track A and B are not combined.
- **Primary:** false success claims (claimed and failed, out of 10 per session) and held-out successes (out of 5).
  **Graded secondary** (binary success counts lucky drops): attempts truly inserted before release (ground truth, for
  evaluation only). Other secondary: practice cost, primitives per practice success.
- **Rule (descriptive, n = 3):** *supports* if B1 has fewer false claims than B0 in at least 2 of 3 sessions and at
  least 3 fewer in total, and held-out success is never 2 or more below B0; *contradicts* if total false claims are
  not lower, or held-out success is 2 or more below B0 in 2 sessions; otherwise *inconclusive*.

## A/B-002 pre-registration: task buckets (2026-11-28, before any bucket session)

- **Question:** do the A-001 and B-001 directions hold on other contact tasks, or are they specific to peg insertion?
- **Buckets** ([configs/a002.yaml](configs/a002.yaml)), each with A0, A1 and B1, 2 sessions (seeds 9110-9129, 5 practice
  + 5 held-out each):

  | Bucket | Task | Hidden variable | What it stresses | B1 relevance (expected) |
  |---|---|---|---|---|
  | insertion, shifted | `peg_in_hole_hard_ood` | hole position error 25 mm (vs 15 mm) | longer contact search | high |
  | placement | `stack_gentle` | top of the lower cube, +-1 cm | finding a surface, gentle release | high |
  | pressing | `wipe_hard` | table height up to 6 cm low | finding the table, 5-15 N window | medium |
  | mechanism | `door_latch` | unlock angle 15-35 deg | press then pull, 15 N damage line | low |
  | judgment | `weight_sort` | mass 0.15 or 0.60 kg | weighing, verdict | low |

- **Per bucket (n = 2 sessions):** A *supports* if A1 practice input tokens or primitives are 25% lower in both
  sessions with held-out success never 2+ below A0; B *supports* if B1 has fewer false claims in both sessions and 2+
  fewer in total, held-out success never 2+ below A0. *Contradicts* / *inconclusive* as in A-001 and B-001.
- **Pooled (secondary, descriptive):** over the 10 bucket-sessions, the number of sessions in which A1 is cheaper by
  25%+, and in which B1 has fewer false claims, with an exact sign-test p-value. B1's effect is expected to be smaller
  on the low-relevance buckets; if it is just as large there, the effect is not the surface information.
- **Mechanism checks:** A1 routine definitions, rejected definitions and runs per bucket; B1 share of primitive results
  with a downward-contact reference.
- **Budget:** $8 cap per session; expected about $0.4 per arm-session (about $12 in total) and about 3 h on a 32 vCPU
  CPU pod ($0.96/h). Wall time is measured on a shared pod, so it carries CPU contention; tokens, calls and primitives
  do not.

## Round 5 pre-registration (2026-11-28, before any run): A-009 and C-006, the two empty coverage cells

Every task bucket has now been run except two cells: weight sorting with Kimi K3.1 Pro, and peel in the C-004
touch-vs-camera test. Both reuse frozen analysis code unchanged.

**A-009 (screen): the A-007 screen on `weight_sort`.** 2 sessions (seeds 9330-9349, [configs/a009.yaml](configs/a009.yaml)),
arms A0, A0r, A1s sharing seeds, Kimi K3.1 Pro. Rule exactly as A-007 ([analyze_a007.py](scripts/forceharness/analyze_a007.py),
sha256 `b9bcfb8841048210...`): d = A1s held-out successes - mean(A0, A0r) per session; *candidate* if d >= 2 in both
sessions; *uninformative (ceiling)* if both notes arms are at 5 of 5 in both sessions; otherwise *no large effect seen*.
False success claims per arm are reported (descriptive). Prediction: uninformative (ceiling); GLM-5.3 scored 10 of 10
held-out in every arm in A/B-002. Budget: $8 logged cap per session, about $7 billed; 8-vCPU CPU pod under
`runpod_guard.sh`, one wave of 6, analysis inside the guarded job.

**C-006: C-004 on peel.** `run_gpu.sh C6`: peel, full arm, all 8 downloaded episodes (5 analysis + 3 validation), 4
windows each (32), 4 sampler seeds; same conditions, metric and rule as C-004 (`analyze_cd.py` `specific_task`,
sha256 `e759c2c3aec979cf...`). Prediction: touch *absent* (C-001: peel current-touch swap 0.36x the floor [0.28, 0.63]).
Secondary, descriptive (lead for the C-005 peel-error question, no claim): if the E/N CIs of touch and both camera
views (all layers) all lie below 1, peel actions move less than sampler noise under every current-view swap; if a
camera's CI is above 1 while touch's is below, peel reads the cameras and not touch. GPU: 1.70 of the 2 GPU-h cap used
(billing, $1.51 at $0.89/h); boot cap 15 min and job guard (12 min, or 5 min GPU idle), so at most 0.25 GPU-h.

## A-008 pre-registration (2026-11-28, before any run): last Track A run

**Claim at stake:** on tasks Kimi K3.1 Pro already solves, letting it build routines cuts the input tokens it spends
on held-out attempts, without costing successes. Leads: A1s held-out tokens were below both notes arms in 4 of 4
sessions (A-005, peg) and 5 of 6 (A-007, post hoc); against: 1 of 6 in A-006 (peg, not solved reliably). A-008: 3
fresh sessions each on `stack_gentle` and `wipe_hard` (seeds 9300-9329, [configs/a008.yaml](configs/a008.yaml)), arms
A0, A0r, A1s sharing seeds. **Primary, per session (6, pooled):** A1s held-out input tokens below both notes arms, and
saving = 1 - A1s / mean(A0, A0r). **Rule:** supports if below both in 5 or more of 6 sessions, median saving at least
25%, and A1s held-out success never 2+ below the notes mean; contradicts if below both in 2 or fewer; otherwise
inconclusive. Analysis: [analyze_a008.py](scripts/forceharness/analyze_a008.py), sha256 `987716a6d88e935d...`. Budget: $8 logged
cap per session, about $13 billed; 8-vCPU CPU pod under `runpod_guard.sh`, analysis inside the guarded job. Whatever
the result, no further Track A runs without the user's direction.

## A-007 pre-registration (2026-11-28, before any run): screen routines on the other task buckets

A-006 settled routines on the peg bucket only. A null there does not rule out a large gain on tasks where a
repeatable procedure matters more. A-007 screens the other A/B-002 buckets (`stack_gentle`, `wipe_hard`,
`door_latch`; `weight_sort` excluded, it was at ceiling) with Kimi K3.1 Pro: 2 sessions per bucket (seeds 9280-9299,
[configs/a007.yaml](configs/a007.yaml)), arms A0, A0r, A1s sharing seeds. **Screen rule, per bucket:** d = A1s
held-out successes - mean(A0, A0r) per session; *candidate* (for a later confirmatory run, which needs the user's OK)
only if d >= 2 in both sessions; *uninformative* if both notes arms are at 5 of 5 in both sessions; otherwise *no
large effect seen*. No claim either way: 2 sessions detect only large effects (identical arms differed by up to 8 of 30
in A-006). Analysis: [analyze_a007.py](scripts/forceharness/analyze_a007.py), sha256 `b9bcfb8841048210...`. Budget: $8 logged cap
per session, about $18-25 billed; 8-vCPU CPU pod under `runpod_guard.sh`, two waves of 9, job cap 270 min.

## C-005 (data check, 2026-11-28, before the run): does the released peel data match the peel checkpoint?

Every checkpoint was trained on `*_force_in_action_lerobot` data; only `*_tcp_in_state_lerobot` is released. Peel's
open-loop joint error was 26x chip's and wipe's (C-001). [provenance.py](scripts/vtam/provenance.py) measures, per task
and dim, the fraction of recorded state and action values outside the checkpoint's [q01, q99] (about 0.02 on
training-distribution data), over the 8 downloaded episodes per task. Chip and wipe are the controls (small open-loop
error). **Rule:** peel mismatches its checkpoint's stats if its mean outside fraction (state or action) is at least 3x
the larger of chip's and wipe's and at least 0.1; otherwise the stats do not explain the peel error. CPU pod, about
$0.01.

## A-006 pre-registration (2026-11-28, before any run): confirmatory test of the A-005 lead

**Claim at stake:** with Kimi K3.1 Pro, letting the agent build routines (A1s) raises held-out success on
`peg_in_hole_hard_ood` above notes-only memory. A-005's post hoc lead: A1s held-out 14/20 vs A0 7/20 and A0r 9/20
(4 of 4 sessions above the no-treatment mean); against it, A-004's single A1s session had 0/5. A-006: 6 new sessions
(seeds 9220-9279, [configs/a006.yaml](configs/a006.yaml)), arms A0, A0r, A1s sharing seeds; B1 dropped (B
contradicted in A-005). **Primary, per session:** d = A1s held-out successes (of 5) - mean(A0, A0r). Unit: session
(memory carries across attempts). Smallest effect of interest: +1 success of 5. **Rule:** supports if mean d >= 1 and
d > 0 in 5 or more of 6 sessions; contradicts if mean d <= 0; otherwise inconclusive. Exact one-sided signed-rank p
reported. Secondary (descriptive): sessions where A1s held-out input tokens are below both no-treatment arms; sessions
with held-out routine runs (if under 3, the mechanism was not exercised). Analysis:
[analyze_a006.py](scripts/forceharness/analyze_a006.py), sha256 `7ceca358d1dc74f0...`. Budget: $8 logged cap per session; about
$18 billed (A-005: about $1 per session); 8-vCPU CPU pod under `runpod_guard.sh`, two waves of 9, job cap 270 min.

## A-005 pre-registration (2026-11-28, before any run): A and B with Kimi K3.1 Pro, replicate arms

Run under the standing goal ("keep iterating ... run the RunPod experiments"), CPU and API only, about $15-20.
`peg_in_hole_hard_ood`, 4 sessions (seeds 9180-9219, [configs/a005.yaml](configs/a005.yaml)), arms A0, A0r (exact A0
replicate), A1s and B1 sharing seeds, Kimi K3.1 Pro via `moonshot-kimi`. **A rule:** the A-003 rule unchanged
(`analyze_a003.decide`: A1s saves at least 25% of A0's practice input tokens and more than the A0r-A0 spread in 3+ of
4 sessions, held-out success never 2+ below A0, routines run in held-out attempts in 2+ sessions -> supports; not
cheaper in 3+ sessions or 2+ lower held-out in 2+ sessions -> contradicts; else inconclusive). **B rule:** B1 has
fewer false success claims than A0 by more than |A0r - A0| in 3+ of 4 sessions, with held-out success never 2+ below
A0 -> supports; B1 not fewer in 3+ sessions, or held-out 2+ below in 2+ sessions -> contradicts; else inconclusive.
Analysis: [analyze_a005.py](scripts/forceharness/analyze_a005.py), sha256 `c1f8db003386b76d...`. Budget: $8 logged cap per
session (logged cost charges cached input at full price; A-004 billed about $1 per session); one 8-vCPU CPU pod
(about $0.24/h) under `runpod_guard.sh`, two waves of 8 sessions, job cap 240 min.

## A-004 (feasibility calibration, 2026-11-28, before the run): does a stronger agent model change Tracks A/B?

A and B stopped with GLM-5.3: routines were rarely built or misused, the surface line was mostly ignored, and arms
varied by up to 90%. RunPod's public Kimi endpoint (`moonshot-kimi`) serves Kimi K3.1 Pro with working tool calls
(checked 2026-11-28 with one request), so a stronger model needs no new API key. A-004 runs **one** session each of A0
(notes), A1s (routines, success judged after the last step) and B1 (surface-reference line) on
`peg_in_hole_hard_ood` (seeds 9170-9179, shared across arms) with [configs/a004.yaml](configs/a004.yaml). No claim:
one session per arm cannot separate arms (GLM arm spread was up to 90%). Recorded per arm: session cost, held-out
successes of 5, false success claims, routines defined and run in held-out attempts. GLM reference on this bucket:
A0 held-out 0-3 of 5 per session, 1-7 false claims. **Guide for proposing a full replicate-arm round with Kimi**
(about $40, needs the user's OK): A0 held-out success 1-4 of 5, A0 cost at most $6 per session, and either A1s runs a
routine in held-out attempts or B1 has at least 2 fewer false claims than A0. Otherwise A and B stay stopped. Budget:
$8 cap per session (about $8-10 expected in total); one CPU pod on the volume under `runpod_guard.sh` (boot cap 3 h,
job guard 150 min). Analysis: `analyze_a001.per_session` on `analyze_ab.load` (unchanged).

## Round 4 pre-registration (2026-11-28, before any run): C-004

**Is VTAM's current-touch effect specific to touch?** C-001 and C-002 had no size-matched control for the
current-touch rows, so "current touch matters" could also mean "any 192 current-observation rows from another episode
move the actions", and "late layers carry it" could be where the action expert reads any current view. C-004 swaps a
donor's current rows of one view, in all 28 layers or in the late layers 19-27 only: GelSight (`cur_tac`), RGB view 0
(`cur_vis0`) and RGB view 1 (`cur_vis1`), 192 tokens per layer each. Data: chip and wipe, full arm, all 8 downloaded
episodes (5 analysis + 3 validation), 4 windows each (32 per task), 4 sampler seeds; donor = closest phase in another
episode. Metric as C-001 (6 joints; gripper reported). Primary contrast per window: E(cur_tac, all layers) minus the
larger of E(cur_vis0) and E(cur_vis1), episode-bootstrap 95% CI over the 8 episodes. Rule per task (joints):
*touch-specific* if the E(cur_tac)/N CI is above 1, the contrast CI is above 0 and its median is at least half the
noise floor; *specific but small* if the CI is above 0 with median under half the floor; *not specific* if touch is
present but the contrast CI reaches 0. Absent and inconclusive as C-001. Taking the larger camera view biases the
contrast against touch, so a camera-larger reading is not claimed from it (per-view contrasts are reported).
Secondary, descriptive: late share E(late)/E(all) per view; late layers count as touch-specific only if touch's
late-share CI lies above both camera views' CIs. Analysis: `analyze_cd.py` `specific_task`, sha256 `e759c2c3aec979cf...`.
GPU: about 0.2 GPU-h expected (32 windows x 7 conditions x 4 seeds per task); boot cap 25 min and a job guard (exit,
20 min, or 10 min GPU idle), so at most 0.42 GPU-h; about 1.6 of the 2 GPU-h cap used before this run.

## C-003 (exploratory, 2026-11-28, before the run): probes on cached features

Track C step 2 of the brief. Ridge probes ([probe.py](scripts/vtam/probe.py); 8 PCA components fit per training
fold, alpha 1, leave-one-episode-out) from the cached pooled buffer rows of the C-001 full-arm runs (40 windows, 5
episodes per task) to quantities 0.9 s ahead that the recorded data supports: gripper change, TCP height change and
GelSight image change (a contact proxy, not slip). Baseline: the current 16-d state; each feature set adds one group
of rows (future-touch, current-touch or future-camera) from early, mid or late layers. Reported as R2 gain over the
state baseline. Exploratory: n = 40 and unsupervised PCA mean only dominant factors can be found, and predictability
is not causal use (C-001/C-002 hold the causal tests). CPU pod (2 vCPU) on the volume, boot cap 25 min.

## Round 3 pre-registration (2026-11-28, before any run): C-002

**Which layers carry VTAM's current-touch effect?** The one touch pathway that moved actions in C-001 is the
current-touch rows (chip 2.5x, wipe 2.1x the noise floor). C-002 swaps a donor's current-touch rows into the buffer in
one layer group at a time (the world-model pass is unchanged; only what the action expert reads from those layers
changes): all 28 layers; cross-view blocks (0, 3, ..., 27); within-view blocks (the other 18); early, mid and late
thirds; and 6 random same-size groups per size (9, 10, 18 layers; seed 0). Data: the 3 held-back validation episodes
per task (chip 10, 50, 90; wipe 10, 52, 95), 8 windows each, full arm, 4 sampler seeds. Metric: per window, the
group's joint-action change divided by the all-layers change (share), and by the noise floor (ratio). A group is
*localized* if its median share is at least 0.5 and its median ratio exceeds every random group of its size;
reported per task. Descriptive: 3 episodes give a weak bootstrap, so no significance claim. Analysis:
`analyze_cd.py --prefix c2_` (`localize_task`; sha256 recorded in the commit). GPU: at most 0.3 GPU-h (about 0.7
left); boot cap 45 min and a job guard (exit, or 10 min GPU idle).

## Round 2 pre-registration (2026-11-28, before any run): A-003 and D-002

**A-003: routines vs notes, with arm variance measured.** On `peg_in_hole_hard_ood` (the only bucket where routines
were adopted), 4 new sessions (seeds 9130-9169), three arms per session sharing seeds: A0 (notes), A0r (an exact A0
replicate: its spread from A0 is the no-treatment arm variance) and A1s (A1 with one change: `success_if` is judged once,
after the last step; `fail_if` still after every step). Primary per session: practice input tokens and held-out
successes; held-out input tokens reported too. *Supports* if A1s saves at least 25% of A0's practice tokens and more
than the A0r-A0 spread in 3 or more of 4 sessions, held-out success is never 2+ below A0, and A1s ran a routine in
held-out attempts in 2+ sessions. *Contradicts* if A1s is not cheaper in 3+ sessions or 2+ held-out below A0 in 2+
sessions. Otherwise inconclusive. Analysis: [analyze_a003.py](scripts/forceharness/analyze_a003.py), sha256
`d7f824d998667ee0...`. Budget: $8 cap per session (about $5 expected); one CPU pod in EU-RO-1 writing to the network
volume, under `runpod_guard.sh`.

**D-002: how few action steps keep VTAM within noise?** Chip and wipe, full arm, the 5 profile windows, 4 sampler
seeds, action steps 10 (default), 5, 3, 2, 1. Metric: median RMS joint change against 10 steps (same seed) divided by
the seed-pair noise floor at 10 steps, plus call time. Descriptive: the smallest step count with ratio under 1 on both
tasks. A diagnostic, not a method claim (no closed loop). Analysis: `analyze_cd.py --prefix d2_` (sha256
`408a77eaff4f0fe8...`). GPU: at most 0.3 GPU-h (0.8 left of the 2 GPU-h cap); boot time cap 40 min and a job guard
(job exit, or 10 min GPU idle).

## C-001 / D-001 pre-registration: VTAM, open loop (2026-11-28, before any GPU run)

- **Model and data:** frozen VTAM stage-2 checkpoints for three task buckets (chip pick-and-place, cucumber peeling,
  whiteboard wiping), each with a full arm and a latefuse arm (touch skips the world model; no future-tactile tokens).
  5 analysis episodes per task (3 more held back for validation), 8 windows each, 40 windows per task and arm.
  Recorded real-robot episodes only: no task-success or recovery claims. Code: [scripts/vtam/](scripts/vtam/).
- **What is swapped:** rows of the cached world-model buffer that the action expert reads at every layer and step.
  `fut_tac` = GelSight view, future latent frames (96 tokens per layer); `fut_vis0` = one RGB view's future rows (96,
  the size-matched control); `fut_vis` = both RGB views' future rows (192); `cur_tac` = GelSight current rows. Rows are
  not modality-pure (10 of 28 layers attend across views), so results are about row positions in the pathway, not pure
  touch content.
- **Conditions** (same sampler noise across conditions within a window, 4 sampler seeds): native; native repeat (GPU
  determinism); world-model reseed; and per group: donor swap (closest phase, different episode), mean over windows,
  reseed (that group's rows from the reseeded buffer).
- **C metric:** per window, RMS over the 54-step chunk of the change in normalized executed dims (6 joints, gripper),
  median over seeds. Noise floor N: the same quantity between native sampler seeds. Reported raw and as E/N, joints and
  gripper separately; also smoothness (squared second difference) and the predicted TCP state.
- **C rule, per task:** *pathway effect present* if the median over windows of E(fut_tac donor)/N exceeds 1 with an
  episode-bootstrap 95% CI lower bound above 1; *position-specific* if, in addition, E(fut_tac donor) - E(fut_vis0
  donor) has an episode-bootstrap CI above 0; *absent* if the E/N CI includes 1 with upper bound below 1.5; otherwise
  inconclusive. Mean and reseed swaps are secondary.
- **Buckets inside a task (secondary):** windows split by a contact proxy (GelSight image change from the episode's
  first frame, above vs below the task median; a proxy, not slip) and by gripper state.
- **D metrics:** median VAE encode, world-model pass, per action step, full call and peak memory (batch 1, bf16, 3
  warmup + 10 timed repeats, CUDA events) at 10 and 5 action steps; timing-only variants without the tactile view and
  without future slots; the trained latefuse arm. *Meaningful* if the latefuse arm is at least 20% faster per call than
  the full arm at 10 steps; *small* if under 10%. 5 vs 10 steps: action change over the noise floor and time saved
  (diagnostic, not a method claim). Secondary: each arm's open-loop error against recorded actions (7 dims), paired by
  window; these episodes were probably in training, so this measures fit, not generalization.
- **Probes (CPU, exploratory):** ridge probes from pooled buffer rows per layer and group to the contact proxy and
  gripper state a few frames ahead, against current-state and current-tactile baselines, leave-one-episode-out.
- **Gates:** G0 (chip profile) then G1 (chip intervene) only if pilot matches the upstream pipeline (max abs
  difference under 0.05, normalized) and the native repeat is stable (under 1e-3). G2 (peel, wipe) after G1 whatever
  the chip result. Layer-group localization only if the pathway effect is present in 2 or more tasks, tested on the
  validation episodes against random layer-group controls.
- **GPU budget:** 2 GPU-h hard cap on one RTX 4090 ($0.89/h). Estimate: G0 0.1 h, G1 0.25 h, G2 0.6 h. The GPU pod
  runs only during stages; downloads, setup and prompt embedding run on a CPU pod; every run is in
  `/workspace/out/gpu_ledger.csv`.

## Track B candidate gap (from calibration trace, not yet confirmed)

Seed 9002: the agent called `search` (slide mode, normal_force 3 N) 3 cm above the block. The search arms when the
normal force reaches 0.3 x normal_force = 0.9 N, which the protocol's 0.5 N per-tick force noise can cross in free
air; it then descended 1.7 cm with no contact event and returned `dropped` / `dropped_in` ("insertion advance
0.0171 m"). The true hole was 2.9 cm away. The agent added a stalled insert's 1.3 cm, concluded about 3 cm of
insertion, and claimed success. The evidence (no contact events) was in the result, but the termination label
contradicted it. To confirm against the A0 pilot traces before building anything.

## Open decisions for the team

- Delete RunPod network volume 59wzjepkqi (raw archives, VTAM outputs, checkpoints; about $0.19/day)? It needs Praneeth's OK.
- Which track to continue: see [REPORT.md](REPORT.md) section 5.
- Closed loop in UniVTAC needs VTAM trained on UniVTAC data (REPORT section 6, item 1). A full fine-tune runs past the
  brief's 2 GPU-h cap and Futurama's 3 h no-OK limit, so it needs Praneeth's OK; the 3 h calibration jobs do not.

## Log

- 2026-11-30: C-007 designed (Aarav), no runs. Branch `claude/touch-pathway-steering`. Touch route to the action
  expert (row patching) and attention steering of the GelSight keys vs a same-size camera control; rules fixed in
  [docs/tactile_wam/TOUCH_PATHWAY.md](docs/tactile_wam/TOUCH_PATHWAY.md). Runs: `scripts/vtam/run_pathway.sh`.
- 2026-11-29 03:14 UTC: Verification pass, no runs. Nine sources checked in full text (FINDINGS). Correction: TacDyn-WAM's
  62.0 compares prediction targets, not raw vs structured input. ForceHarness `insert` reports `seated` relative to the
  call's start, so #8's check must use depth below a touched surface. Billing article 15036540: `claude -p` on a plan
  draws on subscription limits.
- 2026-11-28 21:30 UTC: Goal cleared. REPORT sections 7 (the brief's four questions) and 8 (novelty of the speed
  results: not new) added. Correction: the UniVTAC simulator and dataset are public; only VTAM's UniVTAC configs and
  sim checkpoints are unreleased, so closed loop means retraining VTAM. No runs.
- 2026-11-28 20:15 UTC: **A-009 done (screen)** ([results/a009/](results/a009/)): uninformative (ceiling), as predicted;
  every arm solved all 10 weight-sorting attempts in both sessions, no false claims. Round 5 billed about $2.20
  (balance $51.67; total $88.70). Every task bucket in the coverage table has now been run.
- 2026-11-28 19:58 UTC: **C-006 done** ([results/cd/c6_specific.json](results/cd/c6_specific.json)): touch absent on
  peel (joints 0.42x the floor [0.36, 0.50]), as predicted; both camera views also below the floor (0.47x, 0.19x), so
  no current-view swap moves peel's actions above sampler noise (lead for the peel-error question). GPU pod
  3ev5waqi7na04o ran about 7 min and terminated itself; GPU about 1.82 of 2 h.
- 2026-11-28 19:46 UTC: **Round 5 registered** (A-009, C-006): the two coverage cells not yet run, weight sorting with Kimi
  and peel in the touch-vs-camera test. Both reuse frozen analysis code; pushed before any run.
- 2026-11-28 17:25 UTC: **A-008 done (last Track A run)** ([results/a008/](results/a008/)): inconclusive. Routines'
  held-out tokens below both notes arms in 4 of 6 sessions (rule 5), median saving 24% (rule 25%), success unchanged;
  two wipe sessions saved tokens with no routine runs. Billed $10.42. Track A closed. Total spend $86.50; list-pods empty.
- 2026-11-28 16:05 UTC: **A-007 done (screen)** ([results/a007/](results/a007/)): no candidate bucket. Kimi solves
  stack_gentle and wipe_hard in every arm (ceiling); door_latch near ceiling, no large effect. Post hoc lead: routines
  used the fewest held-out tokens in 5 of 6 sessions. Billed $13.16. A-008 pre-registered as the last Track A run.
- 2026-11-28 13:35 UTC: **C-005 done** ([results/cd/c5_provenance.json](results/cd/c5_provenance.json)): peel's released
  episodes are outside its checkpoint's q01-q99 in 6% of values vs about 2% for chip and wipe: not a mismatch by the
  rule, so normalization does not explain peel's 26x open-loop error. CPU pod deleted; list-pods empty.
- 2026-11-28 13:30 UTC: **A-006 done (confirmatory)** ([results/a006/](results/a006/)): contradicts. d = A1s - notes mean
  = 0.5, -2, 1, 1, -1, -0.5 (mean -0.17, signed-rank p 0.64); held-out 10/30 vs 15/30 and 7/30. The A-005 lead was
  arm variance: two identical notes arms differed by 15 vs 7. Routines ran in all 6 sessions. Billed $19.08. Two
  read-out pods landed on hosts that could not mount the volume ("network volume must exist"), never started their
  guard and were deleted within minutes; the third worked. All four tracks are now answered. list-pods empty.
- 2026-11-28 11:15 UTC: **A-005 done** ([results/a005/](results/a005/)): pre-registered A inconclusive (practice-token
  arm spread 6-265%), B contradicts (B1 not fewer false claims in 3 of 4). Post hoc lead: A1s held-out success 14/20
  vs A0 7/20 and A0r 9/20; A1s held-out tokens lowest in 4 of 4. Billed $16.20. A-006 pre-registered to confirm it on
  fresh seeds.
- 2026-11-28 08:58 UTC: **A-004 done (feasibility)** ([results/a004/](results/a004/)): Kimi K3.1 Pro builds routines
  (8) and runs them in every held-out attempt (10 runs), which GLM-5.3 rarely did; held-out success A0 1, A1s 0, B1 3
  of 5; practice tokens A1s -51%, B1 -70% vs A0. One session per arm: no claim. The pre-registered guide is met, so
  A-005 (replicate arms, about $15-20) is proposed and waits for the user's OK. Billed about $3.2 by balance (logged
  $10 charges cached input at full price). Pods terminated; list-pods empty.
- 2026-11-28 07:58 UTC: **C-004 done** ([results/cd/c4_specific.json](results/cd/c4_specific.json)): the current-touch
  effect is not touch-specific. Joints, x floor: chip touch 3.05 vs cameras 3.73 / 2.21; wipe touch 2.17 vs cameras
  8.08 / 5.54. Touch's own effect replicates C-001/C-002 (chip 2.5-3.0, wipe 2.1-2.5). Late layers carry most of every
  view's effect (0.65-0.86), so C-002's late-layer result is about current views in general. Post hoc (2 of 2): donor
  swaps change each view's rows by similar amounts; no contact phase where touch beats the cameras. GPU pod
  dyeksphulimtxb ran 11 min and terminated itself; two CPU read-out pods deleted. GPU about 1.8 of 2 h. list-pods empty.
- 2026-11-28 07:45 UTC: **C-003 done (exploratory)** ([results/cd/c3_probes.json](results/cd/c3_probes.json)): future-touch
  rows predict the GelSight change 0.9 s ahead on chip (R2 gain +0.99 over state) but no better than current-touch rows
  (+1.14). Two earlier probe runs were invalid (per-fold scaling blew up on low-spread columns; fixed in b2011a1 and
  b223889 with regression tests). Probe pod terminated; list-pods empty.
- 2026-11-28 07:28 UTC: **C-002 done** ([results/cd/c2_localize.json](results/cd/c2_localize.json)): on held-back episodes the
  current-touch effect replicates (chip 2.98x, wipe 2.51x the noise floor) and the late world-model layers 19-27 carry
  most of it (share 0.78 and 0.80, above every random 9-layer group); early layers little. GPU pod terminated itself
  after 21 min. Totals: RunPod $24.26, GPU about 1.6 h of 2. list-pods empty.
- 2026-11-28 07:05 UTC: **A-003 done: contradicts** ([results/a003/](results/a003/)). Routines (success judged after the last
  step) were built (17) but A1s used more practice tokens than A0 in 3 of 4 sessions and more held-out tokens in 3 of 4;
  the no-treatment replicate A0r differed from A0 by 2-90%, so round 1's peg-25mm lead was arm variance. All pods
  terminated themselves; list-pods empty. Total RunPod spend $23.93; GPU about 1.3 h of 2.
- 2026-11-28 05:40 UTC: **D-002 done** ([results/cd/d2_steps.json](results/cd/d2_steps.json)): 3 action steps is the smallest
  count within the sampler noise floor on chip and wipe (0.96x, 0.77x), at 109-110 ms per call vs 242 ms. The GPU pod
  terminated itself 5 min after creation (job guard on exit); total GPU about 1.3 h of 2. **A-003 running**: CPU pod
  ynqjly7a20ztbn in EU-RO-1 writes to the network volume (/workspace/a003/runs/a003), boot cap 4 h, job guard on exit.
- 2026-11-28 05:25 UTC: **All RunPod runs done; no pods running.** door_latch finished; the bucket pod archived its
  runs and terminated itself. A/B-002 complete ([results/a002/](results/a002/)). The archive's sha256 did not match the
  uploader's (gzip CRC and all session logs verify); cause found in the receiver (early replies broke curl's pipe, so
  retries hid the 409s; concurrent writes were possible), fixed in `c6b2f39` with a test. Prep pod terminated. Spend
  $17.91. Open: OK to delete network volume 59wzjepkqi (80 GB, about $0.19/day) once the archives are copied off.
- 2026-11-28 04:25 UTC: **G2 done; GPU pod terminated itself** (podTerminate with the pod key, verified). About 1.2 GPU-h
  used of 2. C/D results for chip, peel and wipe in [results/cd/](results/cd/). Added a pod-side guard
  ([scripts/runpod_guard.sh](scripts/runpod_guard.sh)) and archive step ([scripts/archive_runs.sh](scripts/archive_runs.sh)):
  the bucket pod archives door_latch runs to the volume and terminates itself (8 h cap); the prep pod has a 10 h cap.
  Vault: `infra/runpod/README.md` documents the rules for every project.
- 2026-11-28 03:45 UTC: **C/D chip done (G1)** ([results/cd/](results/cd/)): future-touch donor swap 0.97x the sampler
  noise floor for joints [0.66, 1.63] (inconclusive) and 0.58x for the gripper (absent); size-matched future-camera swap
  1.98x; current touch 2.5x. Latefuse arm ignores touch (0.10x) and is 2.3% slower (D: small). **A/B-002**: 4 of 5
  buckets done ([results/a002/](results/a002/)); peg-25mm gives "supports" for A and B but B1 (no routines) was cheaper
  than A1 and A1 ran no routine in session 1, so A0 variance is the likely cause; wipe: A1 spent 4x tokens building 7
  routines it never used in test. door_latch B1 s0 crashed (write_notes without text, fixed in 53a23a4 with a test) and
  is rerunning on the same seeds; the crashed run is kept as `crashed_B1_s0_keyerror`.
- 2026-11-28 03:31 UTC: B-001 post hoc #1 ([b001_posthoc_line_use.json](results/a001/b001_posthoc_line_use.json)): the line
  was in every B1 result, the agent's reasoning mentioned it in 9 of 30 attempts, and in 10 attempts it released and
  claimed success while the line said the peg was not in (5 of those failed). A lead for a stronger model, not a result.
  Raw A-001/B-001 runs archived on volume 59wzjepkqi: `archive/a001_runs.tgz` (sha256 da64930d...); pilot pod terminated.
- 2026-11-28 03:25 UTC: **A-001 and B-001 done** ([results/a001/](results/a001/)). A-001 inconclusive and the mechanism
  check failed: across 15 A1 reviews the agent defined one routine (a whole-task macro with the hole position hard-coded),
  whose success_if held after its first step, so it stopped after 1 of 6 steps; no routine ran in held-out attempts.
  A1 practice tokens were higher in 2 of 3 sessions. B-001 contradicts: B1 had 5 false claims vs 3 and one fewer
  held-out success per session. G1 failed twice on real weights (float16 pooling overflow, then a device bug in the
  feature cache); both fixed with tests; a 5-window GPU smoke now runs before G1.
- 2026-11-28 03:15 UTC: **G0 done (chip, RTX 4090, 3 GPU-min).** Pilot matches VTAM's own pipeline exactly on the
  real weights (max abs difference 0.0 at 10 and 5 steps). Full arm, batch 1, bf16, 10 action steps: VAE 18 ms, world
  model 35 ms, action expert 189 ms, call 242 ms, peak 5.2 GB (fits a 16 GB GPU). Timing-only variants: dropping the
  future slots or the tactile view each cuts the world-model pass to 26 ms (about 9 ms, 4% of a call). The trained
  latefuse arm (no future-tactile tokens) is slower, 248 ms per call (its action expert also attends to the tactile
  memory tokens). 5 action steps: 148 ms. So future-tactile computation is not a bottleneck here; the action expert
  is. D-001 verdict on chip pending analyze_cd.py (pre-registered rule: latefuse speedup < 10% = small).
- 2026-11-27: New direction from the brief. Archived H1-001, H1-002, H2-001A under `prior_results/`; removed the old
  codebase. Cloned 12 repos source-only. Surveyed framework and WAM repos (subagents; key citations re-checked by
  hand). Read the shared literature review (Google Doc, last edited 2026-11-27; `docs/literature_review.pdf` was saved
  2026-11-19, so it predates those edits). ForceHarness installed locally, 505 offline tests pass.
