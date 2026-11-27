# Workspace

Shared status and handoff for the low-compute tactile robotics direction ([RESEARCH_BRIEF.md](RESEARCH_BRIEF.md)).
Anyone picking this up: read Board, Open decisions and Next steps, then the latest Log entries. Add a dated line to
the Log when you change anything. Branch: `direction/low-compute-tactile`.

## Board

| Track | State | Since | Next step | Waiting on |
|---|---|---|---|---|
| A routines vs memory | calibrating | 2026-11-27 | 3 independent A0 attempts on dev seeds 9000-9002 (first-attempt success, cost); then pre-register A-001 | - |
| B contact evidence | waiting | 2026-11-27 | pick one gap from A0 failure traces | A0 traces |
| C VTAM interpretability | designing | 2026-11-27 | read VTAM inference path; write cache/intervention script; GPU smoke | - |
| D VTAM efficiency | designing | 2026-11-27 | profiling script, same GPU session as C | C setup |

## Where things are

| What | Where |
|---|---|
| Brief (verbatim) and amendments | [RESEARCH_BRIEF.md](RESEARCH_BRIEF.md) |
| Feasibility per track and candidate | [feasibility.csv](feasibility.csv) |
| Experiments (planned, running, done) | [experiment_registry.csv](experiment_registry.csv) |
| Cloned repos and commit SHAs | [third_party.csv](third_party.csv) (clones live in `third_party/`, git-ignored) |
| Earlier H1/H2 results | [prior_results/](prior_results/) |
| Final write-up | `REPORT.md` (not written yet) |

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

## Open decisions for the team

None yet.

## Log

- 2026-11-27: New direction from the brief. Archived H1-001, H1-002, H2-001A under `prior_results/`; removed the old
  codebase. Cloned 12 repos source-only. Surveyed framework and WAM repos (subagents; key citations re-checked by
  hand). Read the shared literature review (Google Doc, last edited 2026-11-27; `docs/literature_review.pdf` was saved
  2026-11-19, so it predates those edits). ForceHarness installed locally, 505 offline tests pass.
