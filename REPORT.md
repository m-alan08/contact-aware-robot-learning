# Report: low-compute preliminary experiments

2026-11-28. Brief: [RESEARCH_BRIEF.md](RESEARCH_BRIEF.md). Every rule below was committed before its run
([WORKSPACE.md](WORKSPACE.md), pre-registrations). Results files: [results/](results/). Registry:
[experiment_registry.csv](experiment_registry.csv). All runs finished; no pods are running.

## 1. What ran

| ID | Setting | Conditions | Size |
|---|---|---|---|
| A-001, B-001 | ForceHarness HiddenPhys `peg_in_hole_hard`, MuJoCo, GLM-5.3 agent | A0 notes; A1 notes + routines; B1 notes + surface-reference line | 3 paired sessions (+ session 0 as implementation check) x 10 attempts |
| A/B-002 | 5 task buckets: peg with 25 mm hole error, stacking, wiping, door latch, weight sorting | A0, A1, B1 | 2 paired sessions per bucket x 10 attempts |
| C-001 | VTAM stage-2 checkpoints, chip / cucumber peel / whiteboard wipe, open loop on recorded episodes | native; donor, mean and reseed swaps of future-touch, future-camera and current-touch rows | 40 windows from 5 episodes per task and arm, 4 sampler seeds |
| D-001 | same | full vs latefuse arm; 10 vs 5 action steps; timing-only variants | batch 1, bf16, 3 warmup + 10 timed calls |

Agent model: GLM-5.3 on a RunPod public endpoint, chosen as the only LLM reachable with the RunPod credits (Claude
Code on the subscription was not considered; section 6), used on both sides of
every comparison. Absolute success rates are not comparable to the ForceHarness paper (GPT-6 Astra).

## 2. Resources

| Item | Used | Note |
|---|---|---|
| RunPod total | $88.70 (round 1 $17.91, round 2 $6.02, round 3 $0.33, round 4 $62.24, round 5 $2.20) | prepaid balance $140.39 to $51.67; the 80 GB network volume (about $0.19/day) still holds the raw archives |
| GPU | about 1.81 GPU-h of the 2 GPU-h cap (billing: $1.61 at $0.89/h), one RTX 4090 ($0.89/h) | includes 3 failed G1 runs (float16 overflow in the feature cache, then a host/device bug); both fixed with tests before reruns |
| CPU pods | 8-vCPU pilot pod (5 h), 32-vCPU bucket pod (about 2.4 h), 8-vCPU prep pod | all terminated after their runs were archived to the network volume; the bucket pod terminated itself |
| Agent LLM | about $12 | about 3 cents per attempt; door latch attempts cost 10-17 cents |
| Failed or invalid runs | A-001 session 0 (routine tool unused, amendment 1); door latch B1 session 0 crashed on a runner bug (kept as `crashed_B1_s0_keyerror`, rerun on the same seeds) | |

Pods terminate themselves with [scripts/runpod_guard.sh](scripts/runpod_guard.sh) on job exit, GPU idle or a time cap.
The A/B-002 archive's sha256 did not match the uploader's; gzip's CRC passes and every session log parses, so it is
treated as intact. The receiver bug behind the retries is fixed (`c6b2f39`): uploads are now released only on a
server-side checksum match.

## 3. Results

**A: agent-built routines vs notes.** Practice input tokens; test successes of 5; false success claims; A0 / A1 / B1.

| Bucket | Sessions | Practice tokens (k) | Test successes | False claims | Routines defined / run in test | Verdict (pre-registered) |
|---|---|---|---|---|---|---|
| Peg (pilot) | 3 | 937 / 1173 / 1267 | 13 / 13 / 10 | 3 / 1 / 5 | 1 / 0 | A inconclusive, mechanism unused; B contradicts |
| Peg, 25 mm error | 2 | 1428 / 628 / 443 | 6 / 7 / 7 | 5 / 3 / 3 | 9 / 10 (session 0 only) | A supports, B supports; likely A0 variance (below) |
| Stacking | 2 | 554 / 579 / 742 | 10 / 9 / 9 | 1 / 0 / 0 | 0 / 0 | A, B inconclusive |
| Wiping | 2 | 930 / 892 / 549 | 10 / 8 / 10 | 2 / 4 / 0 | 7 / 0 | A, B inconclusive |
| Weight sorting | 2 | 427 / 424 / 448 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 | A inconclusive; B "contradicts" with nothing to reduce |
| Door latch | 2 | 2285 / 1702 / 3255 | 6 / 5 / 6 | 4 / 0 / 0 | 0 / 0 | A, B inconclusive |

- Pooled over the 10 bucket-sessions (descriptive): A1 used fewer practice tokens than A0 in 7 (sign test p 0.34); B1
  had fewer false claims than A0 in 5, never more, 5 ties (p 0.06). In the peg pilot B1 had more (5 vs 3).
- Red-team of the peg 25 mm bucket: B1, which has no routines, was cheaper than A1 in both sessions, and A1 ran no
  routine in session 1. The paired "supports" verdicts are best explained by an unlucky A0 arm (one arm per session).
- Inside A1, peg 25 mm session 0, once the agent built `find_hole` and `seat_peg`, each test attempt took 3 model
  calls and about 15k input tokens, against 7-12 calls without routines, at 3 of 5 successes. One session: a lead.
- Routine building cost: wiping session 0, A1 spent about 4x A0's practice tokens defining 7 routines, none used in test.
- The only peg-pilot routine stopped after its first step: its `success_if` (termination "completed") held after
  the first move. Checking success after every step is easy to misuse.
- B-001 post hoc (labeled): the surface line was in every B1 result; the agent's reasoning mentioned it in 9 of 30
  attempts; in 10 attempts it released and claimed success while the line said the peg was not in.

**C: does VTAM use predicted future touch?** Change in executed actions as a multiple of the sampler noise floor,
median over 40 windows [episode-bootstrap 95% CI]. Joints unless noted.

| Task | Future touch, donor | Same-size future camera, donor | Current touch, donor | Gripper, future touch | Verdict (joints / gripper) |
|---|---|---|---|---|---|
| Chip | 0.97 [0.66, 1.63] | 1.98 [1.73, 2.81] | 2.52 [2.07, 14.56] | 0.58 [0.38, 1.30] | inconclusive / absent |
| Peel (low confidence) | 0.68 [0.45, 0.92] | 0.58 [0.46, 0.83] | 0.36 [0.28, 0.63] | 0.31 [0.24, 0.46] | absent / absent |
| Wipe | 1.83 [1.57, 1.95] | 4.64 [4.24, 5.55] | 2.09 [1.79, 2.35] | 0.68 [0.54, 1.09] | present, not specific / absent |

- Resampling the world model's future noise moves joint actions only 0.06-0.13x (gripper up to 0.32x on wipe): the predicted rows follow context.
- No contact dependence: on chip the future-touch effect is 1.01x in high-contact windows and 0.96x in low.
- The latefuse arm (touch skips the world model) barely uses touch: current-touch swaps move it 0.09-0.14x. It fits
  recorded joints better than the full arm on chip and wipe (paired difference about -0.0023 rad, CIs below 0).
- Peel caution: open-loop joint error 0.20 rad (chip and wipe 0.0076-0.0078) and every swap stays below noise. C-005: the
  released peel episodes mostly sit inside the checkpoint's normalization range (6% of values outside vs 2%), so the
  cause is unknown; peel is excluded from claims. C-006: same-size swaps of either camera view also stay below noise
  (0.47x, 0.19x; touch 0.42x), so in open loop peel's actions follow the action sampler, not any current view.

**D: where the time goes** (RTX 4090, batch 1, bf16). Full arm at 10 action steps: VAE 18 ms, world model 35 ms,
action expert 189-206 ms, call 242-260 ms, peak 5.2 GB. Dropping future slots or the touch view saves about 9 ms
(about 4% of a call). The retrained latefuse arm is -2.3%, +2.8% and +8.2% faster on chip, peel and wipe: "small" by
the pre-registered rule. 5 instead of 10 action steps is 39-41% faster and moves joint actions 0.38-0.94x the noise floor.

## 4. Claims

| Claim | Status |
|---|---|
| VTAM's actions depend on its predicted future-touch rows more than on a same-size future-camera swap | Not supported on any task. The rows do hold information about upcoming contact (C-003, chip), but no more than the current-touch rows |
| VTAM relies on touch more than on a camera view | Not supported (C-004). Swapping current-touch rows moves the joints 2-3x the noise floor, but swapping the same number of rows of one camera view moves them as much on chip and 2.5-3.7x more on wipe, in every contact phase. Late layers carry most of the effect for every view, not just touch |
| Removing future-touch computation is a meaningful VTAM speed-up | Not supported: small on all three tasks |
| Fewer action-denoising steps keep actions within noise | Suggestive only (diagnostic; no closed loop) |
| Agent-built contact routines reduce acquisition cost, raise test success or cut test-time tokens | Not supported. GLM-5.3 rarely built them and they cost more when it did (A-003). Kimi K3.1 Pro builds and runs them, but neither practice cost (A-005) nor held-out success (A-006, confirmatory) improved. On tasks Kimi already solves (A-007, A-008), routines cut held-out tokens in some sessions but missed the pre-registered bar (4 of 6, median 24%) |
| A depth-below-surface line reduces false success claims | Not supported with GLM-5.3 (B-001) or Kimi K3.1 Pro (A-005: fewer in 1 of 4 sessions) |
| Anything about real robots, closed-loop success, or physical shift (friction, compliance) | Not tested |

## 5. Continue, revise or stop

| Track | Decision | Why |
|---|---|---|
| A routines | Stop | Round 1: rarely adopted. Round 2 (A-003): with success checked after the last step, routines were built (17) but cost more in 3 of 4 sessions; the no-treatment replicate arm varies by up to 90%, so the round-1 lead was arm variance. With Kimi K3.1 Pro: routines are built and run, but A-005's held-out lead did not replicate on 6 fresh sessions (A-006 contradicts: 10/30 vs 15/30 and 7/30) |
| B contact evidence | Stop | No effect with GLM-5.3. With Kimi K3.1 Pro and replicate arms (A-005), B1 did not reduce false success claims (fewer in 1 of 4 sessions): contradicts |
| C interpretability | Stop the touch-specific angle (open loop) | Neither predicted future touch (C-001) nor current touch (C-004) moves VTAM's actions more than a same-size camera swap. Only a closed-loop test with touch-dependent outcomes could still change this |
| D efficiency | Stop the future-touch angle | Small speed share; the action expert dominates. D-002: 3 action steps stay within sampler noise on chip and wipe (about 55% faster per call), a known lever that needs closed-loop validation |

## Rounds 2-5 (after the report above, same rules; C-003 exploratory, A-004 feasibility, A-006 and A-008 confirmatory)

| ID | Question | Result |
|---|---|---|
| A-003 | Do routines cut cost once the success-check misuse is removed, beyond arm-to-arm variance? (peg 25 mm, 4 sessions, A0 / A0r replicate / A1s) | **Contradicts.** A1s practice tokens vs A0: -85%, -115%, -111%, +17% saving; held-out success 0 or 1 lower; 17 routines defined, used in test in 2 sessions. A0r vs A0 (no treatment) differs by 2-90%. [results/a003/](results/a003/) |
| D-002 | How few action steps keep VTAM within sampler noise? (chip, wipe) | Joint change vs 10 steps, x noise floor: 5 steps 0.47 / 0.39, 3 steps 0.96 / 0.77, 2 steps 1.24 / 1.19, 1 step 2.90 / 2.87. 3 steps: 109-110 ms per call vs 242. Open loop. [results/cd/d2_steps.json](results/cd/d2_steps.json) |

| C-002 | Which layers carry the current-touch effect? (chip, wipe; held-back episodes) | Late layers 19-27: share of the all-layers effect 0.78 [0.65, 0.83] and 0.80 [0.72, 0.88], above every random 9-layer group. Cross-view blocks: chip only. Early layers: 0.04, 0.29. The effect itself replicates (2.98x, 2.51x the floor). [results/cd/c2_localize.json](results/cd/c2_localize.json) |

| C-003 (exploratory) | Do cached rows predict quantities 0.9 s ahead beyond the current state? (linear probes, CPU) | Chip: late touch rows predict GelSight change far better than state (R2 gain +0.99 future-touch, +1.14 current-touch, +0.60 camera); future-touch adds nothing over current-touch. Wipe: all groups similar. Peel not interpretable. [results/cd/c3_probes.json](results/cd/c3_probes.json) |

| C-004 | Is the current-touch effect specific to touch? (same-size current-camera control; chip, wipe; 8 episodes) | No. Joints, x floor: chip touch 3.05 [1.98, 8.56] vs cameras 3.73 and 2.21; wipe touch 2.17 [2.00, 2.45] vs cameras 8.08 and 5.54. Late share 0.65-0.86 for every view. Post hoc: no contact phase where touch beats the cameras. [results/cd/c4_specific.json](results/cd/c4_specific.json) |

| A-004 (feasibility) | Does a stronger agent model (Kimi K3.1 Pro) behave differently? (one session per arm, peg bucket) | Routines are built (8) and run in every held-out attempt (10 runs), unlike GLM-5.3. Held-out success A0 1, A1s 0, B1 3 of 5; practice tokens A1s -51%, B1 -70% vs A0. One session per arm: no claim. [results/a004/](results/a004/) |

| A-005 | Routines (A) and surface line (B) with Kimi K3.1 Pro and replicate arms (peg bucket, 4 sessions) | Pre-registered: A inconclusive (practice-token arm spread 6-265%), B contradicts. Post hoc lead: A1s held-out success 14/20 vs 7/20 and 9/20 for the two notes-only arms; A1s held-out tokens lowest in 4 of 4 sessions. [results/a005/](results/a005/) |

| A-006 (confirmatory) | Do routines raise held-out success with Kimi? (6 fresh sessions; primary pre-registered from the A-005 lead) | Contradicts: d = A1s - notes mean = 0.5, -2, 1, 1, -1, -0.5 (mean -0.17, p 0.64). Held-out 10/30 vs 15/30 and 7/30. The two identical notes arms differed by 15 vs 7. [results/a006/](results/a006/) |

| C-005 (data check) | Do the released peel episodes match the peel checkpoint's stats? | Mostly: 6% of values outside its q01-q99 vs about 2% for chip and wipe, under the mismatch threshold. Peel's large open-loop error stays unexplained. [results/cd/c5_provenance.json](results/cd/c5_provenance.json) |

| A-007 (screen) | Routines on stack, wipe and door with Kimi (2 sessions per bucket) | No candidate: Kimi solves stack and wipe in every arm (ceiling); door near ceiling, no large effect. [results/a007/](results/a007/) |
| A-008 (confirmatory, last A run) | On solved tasks, do routines cut held-out tokens? (stack, wipe; 6 fresh sessions) | Inconclusive: below both notes arms in 4 of 6 (rule 5), median saving 24% (rule 25%); two sessions saved tokens without running routines. [results/a008/](results/a008/) |
| A-009 (screen) | Routines on weight sorting with Kimi (the last empty agent cell; 2 sessions) | Uninformative (ceiling), as predicted: every arm solved all 10 attempts in both sessions; no false claims. [results/a009/](results/a009/) |
| C-006 | C-004 on peel (the last empty VTAM cell; 8 episodes) | Touch absent, as predicted: joints 0.42x the floor [0.36, 0.50]. Both camera views also below the floor (0.47x [0.42, 0.62], 0.19x [0.14, 0.22]): no current-view swap moves peel's actions above sampler noise (lead for the peel error, no claim). [results/cd/c6_specific.json](results/cd/c6_specific.json) |

Main methodological lesson: with one arm per condition and 2-4 sessions, agent cost comparisons are dominated by
arm-to-arm variance; future agent experiments need replicate arms or many more sessions.

## 6. Cheapest next experiments

1. C and D in closed loop: VTAM in a simulator where touch decides the outcome (slip, insertion force), with touch and
   same-size camera ablations and 3 vs 10 action steps. The UniVTAC simulator (Isaac Lab + TacEx) and its dataset are
   public ([univtac/UniVTAC](https://github.com/univtac/UniVTAC)). VTAM's UniVTAC configs and simulation checkpoints
   are not, and the released checkpoints are real-robot (xArm), so this means training VTAM on UniVTAC data ourselves
   and evaluating through VTAM's `vtam_server.py`. Training on Futurama's H200; evaluation on L40S (Isaac Sim needs
   RTX-class GPUs). First step: a 3 h H200 calibration job and a UniVTAC smoke job, to measure the training cost.
   Open-loop tests on these checkpoints are exhausted.
2. A and B are stopped with both agent models. Any future agent-memory study needs far more sessions per arm: two
   identical notes-only Kimi arms differed by 15 vs 7 held-out successes out of 30 (A-006).
   Cheapest route for that (not yet built): run Claude Code headless (`claude -p`) as the agent, with the sim's
   primitives as an MCP server. On a subscription it draws on usage limits instead of per-token billing (about $80 of
   the $88.73 here was agent-model calls). Anthropic's support article 15036540 (checked 2026-11-28) confirms this:
   the announced separate billing was paused. Max, Ultra and Team plans also include monthly API credits that cover
   `claude -p` with a Console key. `--bare` needs an API key; without it the run loads
   CLAUDE.md and hooks, so use a clean config with Bash and Read off. Results would not compare to the GLM/Kimi runs.
3. Peel: the released episodes are only mildly outside the checkpoint's normalization range (6% vs 2%, C-005), so the
   26x open-loop error is unexplained; peel stays out of claims until the authors' training data are released. Lead
   (C-006): no current view moves peel's actions above sampler noise.

Every touch-pathway comparison needs a same-size control from another modality: C-002's "late layers carry the touch
effect" read as touch-specific until C-004 showed the camera rows behave the same way.

## 7. The brief's four questions

| Question | Answer | Not tested |
|---|---|---|
| Can tactile feedback reduce the cost of learning a new task (reused contact responses)? | Not shown. Kimi builds and reuses routines (`find_hole`, `seat_peg`); GLM rarely does. No saving in practice tokens (A-003), held-out success (A-006) or test-time tokens (A-008) beyond the gap between identical arms (15 vs 7 of 30) | A touch-off arm (every arm had the same force readings); slip recovery; friction or compliance shifts |
| What infrastructure helps an agent use touch? | Not shown for the one tool tested: the depth-below-surface line did not cut false success claims (B-001; A-005). The agent mentioned it in 9 of 30 attempts. A per-step success check stopped routines early (fixed in A-003) | Probing tools, failure localization, choice of correction |
| How much does action generation rely on predicted future touch? | No more than on a same-size future-camera swap (C-001). Gripper below the noise floor on every task. The rows add nothing over current touch (C-003). Late layers carry the effect for every view (C-002, C-004) | Single attention heads; closed-loop grip, motion and recovery |
| Can tactile prediction be reduced or removed at inference? | Removing it saves little: about 4% of a call, latefuse arm under 10% faster (D-001). 3 action steps are about 55% faster and stay within sampler noise (D-002, open loop) | A training-only future-touch variant; closed-loop success; unfamiliar contact conditions |

## 8. Are the speed results new?

No. Prior work below is read from abstracts only.

- Fewer action-denoising steps is a standard lever for flow and diffusion policies.
- Future prediction used only in training is Fast-WAM's idea for video ([2603.16666](https://arxiv.org/abs/2603.16666)).
  Tactile WAMs cover nearby ground: DexTacWAM uses force only as a training target
  ([2609.24976](https://arxiv.org/abs/2609.24976)), TacDyn-WAM predicts compact tactile dynamics instead of future
  tactile images ([2610.00638](https://arxiv.org/abs/2610.00638)), and Dream-Tac reports 1.8x faster inference
  ([2606.08737](https://arxiv.org/abs/2606.08737)).
- "Future touch is about 4% of a VTAM call" is a measurement on one model: its world model is a single pass, so there
  is little imagination cost to remove.
- Possibly new, a lead only: causal row swaps against a same-size camera control (C-001, C-004). No paper found that
  does this (search not exhaustive). Closed loop in UniVTAC would settle it.
