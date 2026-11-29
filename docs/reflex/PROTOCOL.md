# Staged protocol: reflexes and external verification (R-000 to R-004)

Rules fixed here before any test-seed run. Current status: **gate G0 is closed on development seeds**
([AUDIT.md](AUDIT.md) section 0), and all LLM stages are blocked in code until a full stage-0 run opens it.

Seeds: development block 19000+ (tuning and diagnostics only, never reported); stage-0 test block 20000+; LLM blocks
30000+ (R-002), 31000+ (R-003) and 32000+ (R-004). Comparisons are paired by seed (stage 0) or by session (LLM stages:
the same seeds in every arm of a session).

## 1. Benchmark (scripts/reflex/slip_task.py)

Lift and carry a cube to a zone; success = resting in the zone, released, not broken. Control at 100 Hz.

| Family | Conditions | Status |
|---|---|---|
| **absolute (primary)** | `slip_ul` (practice / in-distribution), `slip_ul_calm`, `slip_ul_lowfric`, `slip_ul_heavy`, `slip_ul_fragile` | specified a priori; gate conditions |
| relative (constructed) | `slip_transport`, `_window`, `_fragile`, `_calm`, `_lowfric`, `_heavy`, `_disturb` | diagnostic only: the stated limits leak the hidden need (AUDIT section 1) |

Sensors and their realism classes: AUDIT section 4. Privileged values reach only oracles and evaluation.

## 2. Metrics (per attempt)

Task success; false success claims; drops and re-grasps (physical retries); max slip; crush and its reason; peak pad
force; completion sim time; reflex fires, false triggers (no true slip in the last 3 ticks and no pulse acting),
anticipatory fires, recoveries, escalations, median reaction latency from true slip onset, time paused; invoked
recoveries; gate rejections and forced accepts; model calls and tokens (attempt and review separately); practice tokens
(acquisition cost); USD; amortized cost per held-out success after N attempts.

## 3. Stages and go/no-go criteria

### Stage T: equal-budget tuning (dev seeds, `slip_ul` only)

`tune.py`: 6 settings per tunable controller (R_tactile_marker, H_friction_cone, H_slip_pi, P_slip_probe, P0_none's
friction prior), 24 dev seeds, best by success then lower peak force. No benchmark parameter changes.

### Stage 0: is reactive control needed, and does the mechanism help? (R-000, no LLM)

16 arms × 8 conditions × 200 test seeds, using `--tuned`.

**Gate G0 (method-neutral; only oracles and matched non-reactive baselines enter it):**

| Quantity | Definition | Required |
|---|---|---|
| feasible | O_anticipate success | ≥ 0.6 on a primary condition |
| need | O_anticipate − best of {P0_none, P_safe, P_static_mid, P_slip_probe}, paired by seed | ≥ 0.15 with bootstrap lower bound > 0.05, on the same condition |
| need_full_info | O_anticipate − O_static | reported (does reactive control matter even with perfect static information?) |
| headroom | O_anticipate − best of {H_friction_cone, H_slip_pi} | reported (room for anything beyond established control) |

**G0 fails → stop the reflex track.** Report: in this task family, static or adaptive-static grip control suffices.
This is the outcome on dev seeds.

**If G0 passes**, the pre-registered contrasts (`analyze_reflex.STAGE0_CONTRASTS`; exact McNemar, paired-bootstrap CI,
Holm within condition) are evaluated on the conditions that passed:

| ID | Question | Decision |
|---|---|---|
| H0.1 | R_tactile_marker − P_invoked (timing) | ≥ 0.15 with Holm p < 0.05, else stop: invocation suffices |
| H0.2 | R_tactile_marker − best of R_wrist, R_vision, R_periodic (period rate-matched in a rerun) | ≥ 0.10 and fewer false fires per held minute, else "any frequent boost" |
| H0.3 | R_tactile_marker vs H_friction_cone, H_slip_pi, P_slip_probe | descriptive. If an established controller is within 0.05 of O_anticipate, no manual or acquired reflex can show more than parity, and stage 3 can only test "parity without hand tuning" |
| H0.4 | R_tactile_forces and R_tactile_ideal vs R_tactile_marker | sensing sensitivity; claims that need `ideal` get reported as an upper bound |
| H0.5 | false fires per held minute on `slip_ul_calm` | ≤ 0.5/min for tactile arms |

P0_none and P0r_none must be identical (determinism); `engine_or_tool_errors` must be 0.

### Stage 1: external verification (R-004 arms L0, L0r, V_sensor, V_oracle)

Blocked by `go_llm_stage1_gate` on this benchmark. Verification does not depend on reflexes, but there is no reason to
spend LLM money on a benchmark that has not shown it is worth studying. The cheaper route to the same question is #8
on peg, starting from the $0 offline count over logged A-series sessions.
- H1: V_sensor held-out false claims ≤ 50% of L0's (session-paired), held-out success not more than 1 of 6 lower,
  beyond the L0 − L0r gap; the gate's false-rejection rate < 10% (from `gate_log`, against truth).

### Stage 2: automatic vs invoked recovery with an LLM (R-002; blocked by `go_llm_stage2`)

Arms L0, L0r, L_inv, L_rout (A1s routines), L_man (tuned manual reflex), L_man_wrist, L_fc (established friction-cone
controller, always on). H2: L_man − L_inv ≥ 1 of 6 held-out successes per session (sign test p < 0.05, above the
replicate gap); L_man vs L_fc reported. Stop if L_man ≤ L_inv, or if L_fc ≥ L_man (the established controller already
does it).

### Stage 3: acquisition (R-003; blocked by `go_llm_stage2`, run only if stage 2 passes)

Arms L0, L0r, L_man, L_fc, L_acq, L_acq_nontac. First, adoption: a reflex defined and fired in held-out in ≥ 9 of 12
sessions, else "not adopted". H3a: L_acq − L0 ≥ 1 on shifted held-out. H3b: L_acq non-inferior to L_man and L_fc
(margin 1 of 6); this is the only defensible contribution. H3c: amortized cost per held-out success below L0's at
N = 30 and 100. H3d: L_acq − L_acq_nontac ≥ 1.

### Stage 4: reflex × gate (R-004 remaining arms; only if stages 1 and 2 pass)

## 4. Variance and sample size

- Stage 0 is deterministic per seed (tested). To detect a paired difference of 0.15 with a discordant share of 0.25
  at α = 0.05/11 (Holm worst case) and power 0.8 needs about 150 seeds; we use **200 per condition**. The gate's need
  test at 200 seeds has a bootstrap CI half-width of about ±0.07.
- LLM stages: the unit is the session. A-006 gave a per-session SD of about 1.2 held-out successes of 5. With 6
  held-out attempts (SD about 1.3), d = 1 at α = 0.05 and power 0.8 needs about 14 sessions; **12 gives about 0.75**.
  Every config has a replicate arm (L0r).

## 5. Compute

| Stage | Size | CPU | Cost |
|---|---|---|---|
| T tuning | 5 controllers × 6 settings × 24 dev seeds = 720 episodes | about 0.9 CPU-h | about $0.10 |
| 0 | 16 arms × 8 conditions × 200 = 25,600 episodes (4.6 s each, measured) | about 33 CPU-h, about 1 h on 32 vCPU | about $1-2 |
| 1+4, 2, 3 (each) | 6-7 arms × 12 sessions × 11 attempts ≈ 790-920 attempts | about 8-10 h wall | about $80-130 each (Kimi, about $0.10 per attempt in A-006) |

No GPU anywhere in this track.
