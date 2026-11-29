# #8: contact-grounded completion verification on peg (V-000, V-001)

Branch `claude/peg-completion-gate`, cut from `direction/low-compute-tactile` at `d5622bc`. It is independent of PR #14.
New files: `scripts/forceharness/completion_gate.py`, `replay_gate.py`, `gate_session.py`,
`gate_scripted_episodes.py`, `launch_v001.sh`, `configs/v001.yaml`, `tests/test_completion_gate.py`. Existing files
are unchanged, apart from appended rows in `experiment_registry.csv`. `session.py` is reused as is; `gate_session.py`
only swaps in a subclass of `SessionEpisode`.

## Hypothesis and why it matters

B-001 and A-005 showed that *presenting* contact evidence does not stop false success claims. In B-001 the agent
claimed success against the depth line in 10 of 30 attempts. External verification helps where self-critique does
not (2402.08115, full text, FINDINGS). The publishable question is: **does an externally enforced, sensor-grounded
completion check cut false success claims, and convert some of them into real successes, where the same information
given as text (B1) did not?** It is decided by V1/V2 vs B1 at the same seeds, against the A0-A0r replicate gap.

## Code facts that shaped the design (verified on scripted MuJoCo episodes; `tests/test_completion_gate.py`)

1. **Success is decided after the release.** A peg released over the opening falls in. With the expert on seed 9000
   the peg was 10.7 mm below the scene's hole height at release, and the episode succeeded.
2. **`hole_top()` (the scene's z and the success check) is 2 cm below the block's real top surface**
   (`custom_envs.py`, `hole_top` vs `hole_top_true`; a code comment already says so). So "2 cm below the contacted
   surface" and "2 cm below the scene hole" are different criteria. This matters for B1: its line measures from the
   contacted surface.
3. **The first downward contact can already be inside the hole**, so the rule proposed in #8's comment (tool ≥ 20 mm
   below the highest downward contact) can read 0 mm on a true success. That rule is kept as a candidate so the data
   can show it, not dropped by assertion.
4. The scene's hole z is not noised (only x and y are). Together with the stated 4 cm tool-to-peg offset, it
   reproduced the true depth to the millimetre in the checks above.

## The gate (sensor-grounded; the oracle is separate)

`completion_gate.facts` uses only the agent-visible reports and the scene JSON: release present, tool height at
release, highest downward contact, retract distance, re-grasp after release. Six candidate rules were fixed in code
*before* any replay on agent logs (`RULES`): R_contact20, R_surface10, R_surface20, R_scene0, R_scene20 and
R_release_only. On rejection the attempt continues. V1 sends a one-line verdict; V2 lists the failed checks with
their measured values; at most 3 rejections, then done is accepted and flagged. `oracle` (the simulator's task check)
is the labelled ceiling VO.

**Known blind spot:** the rule reads the tool, not the peg. A peg slipping in the fingers, or one that does not fall
in after release (for example, jammed on the rim), passes the sensor rule. The replay counts these as `missed`.

## V-000: offline count on the archived logs ($0 of model cost; a CPU pod or a local copy)

The A-series transcripts are on RunPod volume `59wzjepkqi` (`/workspace/*/runs/...`), not in git. Development split =
A-001 to A-004 peg runs; held-out split = A-005 and A-006 (Kimi K3.1 Pro, `peg_in_hole_hard_ood`).

```bash
cd /workspace/car/scripts/forceharness && /workspace/venv/bin/python replay_gate.py --dev /workspace/runs/a001 /workspace/runs/a002/peg_in_hole_hard_ood /workspace/runs/a003 /workspace/runs/a004 --test /workspace/runs/a005 /workspace/runs/a006 --out ../../results/v000
```

(Adjust the paths to where each round's runs sit on the volume.) Output: `results/v000/replay_rows.csv` (one row per
attempt × rule, with the measured depths) and `replay_summary.json` (blocked / false_reject / missed / accepted_ok per
rule and split, `chosen_on_dev`, `test_decision`).

**Pre-registered selection and decision.** On dev, among rules with false-rejection rate ≤ 10%, pick the one that
blocks the most false claims. On test it must block ≥ 50% of false claims with ≤ 10% false rejections. **Go** →
V-001 may run with that rule (the runner reads it). **No-go** → no sensor rule from the agent-visible data is sound
enough. Report that as the #8 result and stop, unless a new rule is motivated *a priori*; it would then be tested on
new logs, never by re-fitting on these.

**Local validation (not agent data).** Scripted episodes (`gate_scripted_episodes.py`: expert and a "naive" policy
that releases at first contact and always claims success), 40 seeds, split 20/20, both runs on this machine:

| Rule | dev blocked / false claims | dev false rejects / correct | test blocked | test false rejects |
|---|---|---|---|---|
| R_contact20 (#8 comment) | 21/23 | 3/17 | 20/20 | 3/20 |
| R_surface10 | 19/23 | 3/17 | 19/20 | 2/20 |
| R_scene0 (selected on dev) | 21/23 | **1/17** | 20/20 | **2/20** |
| R_scene20 (task threshold, at release) | 23/23 | 17/17 | 20/20 | 20/20 |
| R_release_only | 0/23 | 0/17 | 0/20 | 0/20 |

This only shows the code works and that the code facts above matter: applying the task's threshold at release rejects
every success, and the contact-referenced rule rejects 15-18%. Agent false claims may look different. V-000 is the
test.

## V-001: online experiment (only after V-000 says go)

`configs/v001.yaml`: Kimi K3.1 Pro, `peg_in_hole_hard_ood`, 12 fresh sessions (seeds 9400-9519) × 6 conditions
(A0, A0r, B1, V1, V2, VO), 5 practice + 5 held-out attempts each, all conditions on the same seeds per session.

```bash
bash scripts/forceharness/launch_v001.sh /workspace
```

**Metrics per attempt:** final false claim (claimed and failed); true success; gate rejections and false rejections
(rejected while the simulator said success: evaluation only); forced accepts; primitives, model calls and input
tokens after the first rejection (physical retries and token overhead); and all of session.py's fields.

**Pre-registered rules (unit: session, paired by seeds):**
- **H8a (primary):** false claims summed over all 10 attempts. V2 ≤ 50% of the mean of A0 and A0r in total, and lower
  than that mean in ≥ 8 of 12 sessions, with A0 − A0r reported as the noise yardstick.
- **H8b:** V2 − B1 (enforcement vs the same information as text). V2 has fewer false claims in ≥ 8 of 12 sessions.
  This is the contrast that separates "verification" from "evidence".
- **H8c:** true held-out success: V2 not lower than A0 by more than 1 of 5 per session on average. Any gain is
  reported as conversion of rejected claims into successes (from `gate_log`).
- **H8d:** V2 − V1 (structured feedback vs verdict only): descriptive. 2402.08115 predicts a small gap.
- **Validity:** online false rejections ≤ 10% of correct claims. VO − V2 measures what the sensor rule loses
  against the oracle.
- **Cost:** model calls and tokens per attempt vs A0. Overhead is acceptable if it is below 25% per attempt.

**Sample size.** Kimi's A0 arms made about 1-3 false claims per 10-attempt session (A-004, A-005), so about 24 over
12 sessions. A halving (to about 12) gives z ≈ 2 under a Poisson approximation, which is borderline. Use 16 sessions
if the budget allows (add seeds 9520+).

**Cost.** 6 × 12 × 10 = 720 attempts at about $0.10 each (A-006) ≈ $75, about 4 waves of 18 processes ≈ 4-6 h on one
CPU pod. Dropping VO saves a sixth; keep it, because without the ceiling a null V2 cannot be attributed.

## Status

- Ready: the gate, the replay, the online runner (blocked in code until V-000's `test_decision.go`), the config, the
  launcher, and tests (FakeSim loop tests, a MuJoCo check of the code facts, and a check that the runner refuses to
  run without the replay).
- Waiting on Praneeth: V-000 on the volume, a CPU pod at about $0.12/h for under an hour, or a local copy of the
  archives.
