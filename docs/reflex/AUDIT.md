# Autonomous contact reflexes: audit, negative findings, novelty

2026-11-29. Branch `claude/autonomous-contact-reflexes`, from `origin/direction/low-compute-tactile` at `d5622bc`.
Labels: **verified** (checked in code, data or the source), **dev** (development seeds 19000+, n = 8 per cell,
never reported as results), **recall** (prior work from memory, not re-fetched; check before citing), **open**.

## 0. Headline: the development results do not support the hypothesis

The question was whether agent-acquired, autonomously triggered contact reflexes add value. On everything run so far
(CPU, dev seeds, no LLM), they do not.

1. **In the physically motivated benchmark, reactive grip control has no headroom even with perfect information.**
   On `slip_ul` (absolute break force, hidden friction and mass, random disturbances; section 2) the perfectly timed,
   privileged grip schedule (O_anticipate) solves 7/8. So does the privileged best fixed grip (O_static), and so does
   a static grip with *matched* information (P_static_mid, 7/8). Estimated need for reactive control: 0.00
   [−0.38, 0.38]. On the shifted variants (low friction, heavy, more fragile), the oracles solve only 1-2 of 8: most
   seeds are physically infeasible for any grip controller (the needed force exceeds the break force). The
   method-neutral gate is closed on every primary condition **dev**
   ([ul_neutral_analysis.json](../../results/r000_dev/ul_neutral_analysis.json)). No reflex arm was run on this
   family.
2. **The first benchmark design was flawed.** It stated damage limits that were drawn as multiples of the hidden
   static need, so the stated limit told every method the mass and friction to within about ±10% (section 1). Its
   apparent result, "a static grip at the stated limit solves everything", is partly an artefact of that leak.
3. **The "window" condition was constructed to require reactive control and is infeasible.** No setting in an
   18-cell grid lets the privileged oracle succeed while static gripping fails (oracle ≤ 0.5) **dev**.
4. What did hold, on the constructed family only (**dev**, idealised slip channel): with the identical recovery, the
   fingertip-triggered reflex had no false fires, while wrist, slow-camera and periodic triggers fired falsely about 89%
   of the time and failed. Recovery invoked between primitives was too slow to matter: slip to loss took about 2
   ticks at 20 Hz. These are statements about trigger design and timing, which are known from the slip-control
   literature. They are not evidence for agent-acquired reflexes.

**Recommendation: no-go for the LLM stages.** They are blocked in code (section 6). The next spend is the full-scale
stage-0 run (about $2 of CPU), whose purpose is to confirm or overturn the no-go at n = 200 per condition. If it
confirms, stop this direction and move to #11 (section 8).

## 1. Information audit of the baselines (concern 1)

| Baseline | What it reads | Matched with the reflex? | Privileged? |
|---|---|---|---|
| P_safe (first design) | the scene's stated sustained limit | yes: the reflex caps read the same stated values | **effectively yes**: in the first ("relative") family, F_soft = (1.8-2.2) × F_req and F_hard = (3.0-3.5) × F_req are drawn from the hidden need and stated exactly, so the statement leaks mass and friction to every method, static grips most usefully (`slip_task.py`, `Condition` docstring) **verified** |
| P_safe, P_static_mid (absolute family) | the stated class range of the break force (4-10 N), identical for every seed | yes | no: the range carries no per-seed information (test `test_absolute_family_scene_does_not_leak_hidden_physics`) |
| P0_none (payload) | lift payload estimate (wrist F/T) and a fixed friction prior | yes | no |
| P_slip_probe | slip channel during a probing hold | yes (same channel as the reflex) | no, but the slip channel is idealised (section 4) |
| O_static | true mass, friction, break force, largest pulse | no | **yes**: oracle baseline, never a method (`harness.oracle_static_grip`) |
| O_anticipate | true values above plus pulse times | no | **yes**: oracle baseline, never a method |

The harness caps (`sustained_cap`, `hard_cap`) read only the scene's *stated* information. A test checks that
changing every hidden value leaves them unchanged.

## 2. Is the force-window benchmark artificial? (concern 2)

Yes. The "relative" family, the damage integral and the "window" condition are constructs. The window was introduced
*after* seeing static gripping succeed, with the explicit aim of creating a need for reactive control. Its calibration
was gated only on oracle and static arms, but choosing to build it was itself outcome-motivated. It stays only as a
labelled diagnostic.

**Physically motivated alternative** (`ul_*`, the primary family). Ranges were fixed a priori for a small 4 cm
paper, plastic or rubber-coated object and a gripper with up to about 16 N of pad force, committed before any arm ran
on them, and never changed afterwards:
friction 0.3-0.9; mass 0.1-0.5 kg; an absolute per-object break force of 4-10 N, independent of mass and friction,
with only that class range stated; fragility as a peak threshold (no damage integral); 0-3 disturbance pulses at
random times, 0.3-1.0 × the weight. Held-out variants shift friction (0.2-0.35), mass (0.5-0.8 kg) or the break force
(2.5-6 N).

What this family shows **dev**: when the break force is a peak threshold, a static grip near the right level is as
good as a perfectly timed schedule, because a boost cannot exceed the threshold either. Reactive control would only
add value if (a) the need varies over time by more than the margin a static grip can carry below the threshold,
(b) sustained force has a cost (creep or bruising, energy, heat), or (c) the right static level cannot be inferred.
In our ranges, (a) rarely holds where the task is feasible, (b) is the damage integral we decided was artificial,
and (c) was answered by a matched static grip at the middle of the stated range. **Unresolved:** whether physically
grounded versions of (a)-(c) exist in realistic manipulation (section 7).

## 3. Calibration independence (concern 3): what was looked at, in order

Disclosed so the reader can judge selection effects:

1. Reflex trigger thresholds, step and decay, and the 100 Hz control rate, were set on dev seeds of the relative
   family *after* looking at reflex results there.
2. The relative family's damage limits were re-scaled twice after seeing that every arm failed (benchmark too hard).
   The window condition was added after seeing static gripping succeed.
3. The absolute family was specified a priori and run only with oracles and matched non-reactive baselines. One
   correctness bug (the anticipatory oracle engaged only once the object was already held, so a weak initial grasp
   never picked it up) was fixed after seeing an oracle result. That is a code fix, not a parameter choice.
4. From here on: `tune.py` gives every tunable controller (the manual reflex, friction-cone, slip PI, slip probe, the
   payload prior) the same budget of 6 settings on the same dev seeds of `slip_ul`. No benchmark parameter may change
   in response to any controller's result, and the gate (`analyze_reflex.go_no_go`) reads only oracles and matched
   non-reactive baselines. A test checks that a reflex arm's success cannot open it.

## 4. Sensor realism (concern 4)

| Signal | Class | Basis | Main gaps to a real sensor |
|---|---|---|---|
| `tactile.slip_speed`, `slip_model=ideal` | **idealised** | true object-hand relative speed + 2 mm/s noise | everything below |
| `tactile.slip_speed`, `slip_model=marker` | **idealised, degraded** | the same, plus 20 ms delay, 20 ms low-pass, 4 mm/s noise and a 3 mm/s dead zone | no gel or marker physics; no incipient (partial) slip; no marker-tracking failures; contact geometry ignored; real optical sensors run at 30-60 Hz |
| `tactile.fn_min`, `shear_ratio`, `shear_rise` | **proxy** | MuJoCo pad contact forces + 0.15 N noise | soft-contact model; no sensor dynamics |
| `wrist.load_change` | **proxy** | ForceHarness wrist F/T (noise 0.5 N, per-episode bias) | |
| `proprio.opening_rate`, `vision.obj_drop_mm` | **proxy** | finger joints; 2 Hz camera, 3 mm noise, one-sample delay | camera noise model is generic |
| `truth_*`, `task_state`, pulse times, hidden parameters | **privileged** | simulator | used only by oracles and evaluation; tests check that none reaches an agent transcript |

Rule: the primary reactive arms use the `marker` channel; `ideal` is an upper bound; `R_tactile_forces` uses force
proxies only. A claim that survives only with `ideal` gets reported as a sensing upper bound. On dev seeds of the
constructed family the force-only variant was much worse than the ideal one (1/8 vs 8/8).

## 5. Baselines (concern 5)

Established controllers, all with the same tuning budget (section 3): **friction-cone grip tracking** with an online
friction estimate (in the spirit of Romano et al. 2011's load-proportional grip with slip response; **recall**),
**continuous slip feedback** (PI on the slip signal, leaking back to the base grip), and **minimum-grip slip probing**
(lower the grip until slip, then hold at a margin above it). Matched static grips (safe, mid-range, payload prior)
and two privileged oracles complete the set. Our "manual reflex" is itself a conventional event-triggered
slip-feedback controller. **Beating a slow LLM, or the no-reflex baseline, establishes nothing.** The only
contribution left open is acquisition: an agent reaching the tuned established controllers' performance without hand
tuning, or adapting beyond them on shifted physics. Section 0 shows there is currently no headroom above the
oracles' static level in which to show either.

## 6. Gates (concern 6)

`analyze_reflex.py stage0` writes `go_no_go` into `analysis.json`:

- feasible: O_anticipate ≥ 0.6 on a primary (`slip_ul*`) condition;
- need: O_anticipate − best matched non-reactive baseline ≥ 0.15, paired-bootstrap lower bound > 0.05;
- `go_llm_stage1_gate` = some primary condition is feasible with need; `go_llm_stage2` additionally requires H0.1
  (automatic beats invoked recovery, ≥ 0.15, Holm p < 0.05) on such a condition.

`reflex_session.py` refuses to start a paid run (configs carry `requires_go`) unless the gate key is true. `--mock`
(no API) is always allowed; `--bypass-gate` exists and is recorded in the run's `config.json`. The dev gate is
closed.

## 7. Prior work, novelty and what remains open

**recall** unless marked. Reflexive grip control is old (Johansson and Westling, 1984-87; Romano et al. 2011; Veiga,
Peters and Hermans 2015-2018; GelSight slip detection, Yuan and colleagues, Dong and colleagues 2015-2019). Fast
loops under slow planners are old (subsumption, Brooks 1986; event-triggered control, Tabuada 2007) and present in
tactile WAMs (OmniVTA 2603.19201, RDP 2503.02881, both **verified** in FINDINGS). LLM-written skills and monitors exist
(Code as Policies, Voyager, Code-as-Monitor). Not defensible as contributions: automatic slip recovery, a fast loop
under an LLM, an LLM-written trigger.

**Open scientific questions** (not to be pursued without an a priori physical motivation):
- Is there a realistic regime where the need for reactive grip control is large and feasible? Candidates: load
  changes faster than a static margin allows (fast transport with unknown inertia; pouring or filling), friction
  that changes during the hold (wet or oily surfaces), rotational slip under off-centre loads, and grippers whose
  force is limited relative to the load. Each must be specified before running any controller.
- Does a time-dependent damage model (creep, bruising) have a physical basis for the target objects? If so, it would
  legitimately reward minimal-force strategies.
- Can a physically simulated tactile sensor (TacEx in UniVTAC) replace the idealised slip channel?

## 8. Better bets (unchanged ranking, now with stronger reason)

1. **#11: touch-triggered WAM calls and touch-gated step counts.** Event-triggered compute for the expensive model.
   FINDINGS found no paper doing it, and the scorer is ready (`scripts/wam/`, [docs/wam/](../wam/)). It is separate
   from this reflex work.
2. **#8: done-gate on peg** (absolute depth below a measured surface), starting with the $0 offline count from logged
   sessions. The gate mechanism here transfers; only the check differs.
3. This reflex track only if the full stage-0 run overturns section 0.
