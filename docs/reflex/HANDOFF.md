# Handoff: reflex and verification experiments (for Praneeth)

Branch `claude/autonomous-contact-reflexes` (from `direction/low-compute-tactile` at `d5622bc`). Existing files changed: only appended rows in
`experiment_registry.csv` and one FINDINGS entry. New code is under `scripts/reflex/` and `scripts/wam/`, configs `configs/r00*.yaml`, tests
`tests/test_reflex.py` and `tests/test_schedule_eval.py`, development data `results/r000_dev/`. Read
[AUDIT.md](AUDIT.md) section 0 first: **on development seeds no condition needs reactive control, even for a privileged oracle**, so
stage 0 decides whether this track is worth any more money. The expected answer, from dev seeds, is no.

What has been run (all local CPU): tests (47 pass, including your 23), dev-seed stage-0 cells on the constructed
family, one method-neutral dev run on the absolute family (oracles and matched non-reactive baselines only), an
18-cell window calibration, 1-seed execution checks of `tune.py`, `stage0.py --tuned` and `calibrate.py`, and
`--mock` LLM sessions. No LLM calls, no GPU, no pods.

## Files

| File | What |
|---|---|
| `scripts/reflex/slip_task.py` | slip-transport tasks (7 conditions), grip setpoint, disturbances, fragility, ground truth |
| `scripts/reflex/sensors.py` | sensor models (tactile, wrist, proprio, slow camera, clock) + truth labels |
| `scripts/reflex/reflexes.py` | reflex specs, validation, per-tick engine, `recover_once`, `ReflexPrimitives` |
| `scripts/reflex/harness.py` | `Arm` switches, presets, `ReflexEpisode` (Episode + gate), sensor and oracle gates |
| `scripts/reflex/scripted.py` | the no-LLM transport policy for stage 0 |
| `scripts/reflex/tune.py`, `stage0.py` | equal-budget tuning; stage-0 runner (multiprocess, resumable) |
| `scripts/reflex/calibrate.py` | window calibration (constructed family; reference only) |
| `scripts/reflex/reflex_session.py`, `launch_sessions.sh` | LLM sessions (your session.py protocol), pod launcher |
| `scripts/reflex/analyze_reflex.py` | go/no-go gate, pre-registered contrasts, Holm, session-level stats, amortized cost |
| `scripts/wam/schedule_eval.py` | separate: CPU scorer for #11 / W2 / W3 (docs/wam/) |

## 0. Setup (CPU pod, as for the A series)

```bash
bash scripts/forceharness/setup_pod.sh /workspace
```

```bash
git -C /workspace/car fetch origin claude/autonomous-contact-reflexes && git -C /workspace/car checkout claude/autonomous-contact-reflexes
```

```bash
cd /workspace/car && MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa /workspace/venv/bin/python -m pytest -q tests
```

Expected: 47 passed (the MuJoCo tests take about 10 s). Locally on macOS, leave `MUJOCO_GL` unset.

## 1. Stage T: equal-budget tuning (dev seeds, about 0.9 CPU-h)

```bash
cd /workspace/car && MUJOCO_GL=osmesa /workspace/venv/bin/python scripts/reflex/tune.py --config configs/r000_stage0.yaml --out results/r000_tune --seeds 0:24 --workers 16
```

Output: `results/r000_tune/tuned.json` (best setting per controller) and `tuning_table.json` (every setting). Commit
both before stage 0. Do not change any benchmark parameter after seeing them.

## 2. Stage 0: the decision run (about 33 CPU-h; about 1 h on 32 vCPU, about $1-2)

```bash
cd /workspace/car && MUJOCO_GL=osmesa /workspace/venv/bin/python scripts/reflex/stage0.py --config configs/r000_stage0.yaml --out results/r000 --tuned results/r000_tune/tuned.json --workers 32
```

```bash
/workspace/venv/bin/python scripts/reflex/analyze_reflex.py stage0 results/r000/episodes.jsonl > results/r000/analysis.json
```

Resumable. Read `go_no_go` first:
- `per_condition.<task>`: `oracle_anticipate`, `oracle_static`, `best_matched_nonreactive(_success)`, `need`
  (+ CI), `need_full_info`, `headroom_over_established`, `feasible`, `need_reactive`.
- `go_llm_stage1_gate` false (the expected outcome, as on dev seeds): **stop**. Record R-000 as "no need for
  reactive control in this family" and do not start any LLM stage.
- `go_llm_stage1_gate` true: read `contrasts` for the passing conditions (PROTOCOL H0.1-H0.5); `go_llm_stage2` says
  whether R-002 may start. Check that P0_none = P0r_none and `engine_or_tool_errors` = 0.

The constructed family (`slip_transport*`) is in the same run for comparison with the first design; it never enters
the gate.

The old window calibration (`calibrate.py`) is kept for reference on the constructed family only. It is not part of
the decision.

## 3. LLM stages: blocked unless stage 0 opens the gate

The runner refuses paid runs while the gate key in `results/r000/analysis.json` is false (`--bypass-gate` overrides
and is recorded; please don't use it without agreeing on it first). A wiring check that needs no API calls:

```bash
/workspace/venv/bin/python scripts/reflex/reflex_session.py --config configs/r004_verification.yaml --arm V_sensor --session 0 --out /tmp/mock --mock
```

Only if the gate is open (stage 1 needs only arms L0, L0r, V_sensor and V_oracle):

```bash
bash scripts/reflex/launch_sessions.sh /workspace configs/r004_verification.yaml r004 0 11 3
```

```bash
/workspace/venv/bin/python scripts/reflex/analyze_reflex.py sessions /workspace/runs/r004 --treat V_sensor --ref L0 --replicate L0 L0r
```

Read `treat_vs_ref.false_claims` (H1), then `replicate_noise`. The gate's false-rejection rate is in each attempt's
`gate_log` (`ok: false` with `truth_success: true`).

### Stage 2 (R-002) and stage 3 (R-003): only if `go_llm_stage2`

```bash
bash scripts/reflex/launch_sessions.sh /workspace configs/r002_llm_mechanism.yaml r002 0 11 3
```

```bash
/workspace/venv/bin/python scripts/reflex/analyze_reflex.py sessions /workspace/runs/r002 --treat L_man --ref L_inv --replicate L0 L0r
```

```bash
bash scripts/reflex/launch_sessions.sh /workspace configs/r003_llm_acquisition.yaml r003 0 11 3
```

```bash
/workspace/venv/bin/python scripts/reflex/analyze_reflex.py sessions /workspace/runs/r003 --treat L_acq --ref L0 --replicate L0 L0r
```

For R-003 check adoption first: `library.json` per session and `reflex_fires` on held-out rows (PROTOCOL stage 3).
`amortized_cost_per_success_usd` gives the cost per held-out success after 6, 30, 100 and 1000 attempts.

## 4. WAM scorer (separate; #11)

See [docs/wam/SCHEDULE_EVAL.md](../wam/SCHEDULE_EVAL.md) and [docs/wam/WAM_DESIGN.md](../wam/WAM_DESIGN.md).

## Known limitations (say these when reporting)

- The tactile slip-speed signal is idealised in both modes (AUDIT section 4); `marker` only degrades it.
- Pad force is about 0.5-0.85 × the grip setpoint depending on motion; harness caps assume 0.8 × (conservative at
  rest). Damage is always judged on the true pad force.
- 100 Hz control is required; at FH's default 20 Hz no per-tick reflex can act in time on this task.
- The scripted policy is one fixed policy. Stage 0 measures the harness mechanism under that policy, not an agent.
- `ReflexEpisode.run` is a copy of ForceHarness 733407c `Episode.run` with the gate added; if ForceHarness is
  upgraded, re-diff it.
