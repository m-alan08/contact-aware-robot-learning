# Findings

Running log of what we have learned, newest first within each section. Each entry is dated and marked:
**verified** (checked against the primary source or our own code and data), **abstract** (read from an abstract or a
search summary only), or **open** (a hypothesis, not yet checked). Experiment results live in [REPORT.md](REPORT.md);
proposed work is tracked as GitHub issues using the experiment template.

## From our experiments (2026-11-27 to 11-28, verified)

- Agent side (A, B): agents can build and reuse contact routines (Kimi K3.1 Pro does, GLM-5.3 rarely), but no saving
  in practice tokens, held-out success or test-time tokens beat the gap between two identical arms (15 vs 7 of 30
  held-out successes, A-006). A depth-below-surface line did not cut false success claims. REPORT section 7.
- VTAM (C, D, open loop): actions use predicted future touch no more than a same-size future-camera swap. Current
  touch is not used more than a camera view either. Future touch costs about 4% of a call; the action expert about 78%.
  3 action steps instead of 10 are about 55% faster and stay within sampler noise. REPORT sections 3, 7.
- Speed results are not new (REPORT section 8). The one possibly new piece is the causal swap test against a
  same-size camera control.

## Literature and tooling

- 2026-11-29, dev (development seeds, n = 8 per cell, not a claim; [docs/reflex/AUDIT.md](docs/reflex/AUDIT.md)): slip benchmark for autonomous reflexes, a **negative** so far. In a physically motivated family (absolute break force 4-10 N, hidden friction and mass, random disturbances), a perfectly timed privileged grip schedule did no better than the best static grip: 7/8 for both on slip_ul, and a static grip with matched information also 7/8. The shifted variants are mostly infeasible for any grip controller. The first benchmark design leaked the hidden need through its stated damage limits, and its 'window' condition is infeasible even for the oracle. The LLM stages are blocked in code until a method-neutral stage-0 gate opens.

- 2026-11-28, open (geometry only, not simulated): on peg_in_hole_hard, `search`'s default 4 mm pitch is about twice as
  dense as the 4.5 mm clearance needs. The hole error is 15 mm sigma per axis, and the agent is told "off by up to about
  3 cm" and "about 4 mm" clearance. If the peg drops only within 4.5 mm of the hole centre, the median number of hop
  probes before the drop is 47 at 4 mm pitch, 25 at 6 mm, and 18 on a 7.8 mm hex grid visited nearest-first
  ([scripts/forceharness/spiral_coverage.py](scripts/forceharness/spiral_coverage.py), 3 s on CPU). One search at the
  tool defaults (20 mm radius) finds the hole 67% of the time, and the next call re-covers the same ground because
  `search` keeps no memory between calls. So #9's baseline should be a re-spaced spiral, which needs no contact model;
  the contact model has to beat that by remembering ruled-out areas across calls and using rim-reaction direction.
- 2026-11-28, verified (arXiv HTML): a ready-made trigger signal for touch-triggered calls (#11). Dream-Tac 2606.08737
  computes tactile change as the mean absolute pixel difference between consecutive fingertip frames, divided by 255
  (median 1.73e-3, 90th percentile 6.08e-3 over 874 Peel Cucumber steps). It uses this only to scale an attention
  bias, not to decide when to call the model. FA-RDP's switch (multi-step before contact, one-step after) runs in the
  same direction as #11's touch-gated step count, but it decides from vision and proprioception.
- 2026-11-28, verified (Hugging Face and arXiv APIs): N0-TWAM (2607.23783) is the only tactile WAM with public UniVTAC
  checkpoints: `NeoteAI/n0-twam-univtac-absee`, `n0-twam-univtac-delta` and `n0-twam-task-specific`, all public,
  ungated and Apache-2.0. It fully denoises future frames, so its step counts (`num_inference_steps`,
  `action_num_inference_steps`, default 10 each, per its server config, fetched) are the video-WAM speed axes, testable
  in closed loop without retraining. It needs a GPU with at least 40 GB and ships no UniVTAC client; its documented
  client targets NeoSim, whose repo returns 404 (fetched). VTAM's authors measured it at 3.4 s eager per chunk, against
  VTAM's 588 ms.
- 2026-11-28, partial (37-paper audit, mostly full text): tactile WAMs have measured a speed result on only five
  axes, one paper each: denoising-step cache (Dream-Tac), tactile token merging (DexTacWAM 363 to 282 ms), a cached
  fast tactile correction (TacPAC 30 vs 629 ms), dropping video generation (OmniVTA 480 to 230 ms) and compilation
  (VTAM). None found for step distillation, visual token pruning, tactile frame rate or resolution, early exit, layer
  skipping, quantization, a vision-to-touch rate sweep, or dropping tactile prediction at inference.
- 2026-11-28, verified (VTAM paper, Table 8: one L40S, bf16, batch 1): 10 action steps take 588 ms eager and 145 ms
  compiled; the real robot uses 5 steps at 141 ms per chunk; Fast-WAM is 127 ms compiled. Trained on 4 A100s, batch 16
  per GPU. **Caveat on our D-001/D-002:** our timings were eager (call = 53 + 18.9 x steps ms on a 4090, fitting 242 ms
  at 10 and 110 ms at 3). How much fewer steps save after compilation is unmeasured, and compilation (about 4x in the
  paper) is the larger training-free lever, one the authors already use.
- 2026-11-28, verified (arXiv API): two different 2026 papers are titled Faster-WAM. 2608.02365 ("Do World Action
  Models Need Deep Action Modules?", one-layer action expert) and 2608.04404 ("Efficient Inference-Time Future
  Conditioning", the one in RESEARCH_BRIEF.md). 2608.02365's full text reports 3.7-3.8x lower latency than Fast-WAM
  (196.0 vs 52.0 ms on LIBERO, 196.8 vs 53.2 ms on RoboTwin; checked in the arXiv HTML), though its abstract says only
  "substantially lower". Correction: an earlier version of this entry said the figure came only from a search summary.
- 2026-11-28, verified (arXiv HTML, Appendix G, Table 8): SnapFlow (2604.05656) distills pi0.5 to one action step,
  3.38x lower batch-one latency on an A800 (274 to 81.0 ms), with LIBERO success 98.75% vs 97.75% for the 10-step
  teacher. pi0.5's 10-step action expert is 214 of 274 ms (78%), about 23 ms per step, like VTAM's.
- 2026-11-28, verified (VTAM config): VTAM samples flow time uniformly in training (`flow_weighting_scheme: none`).
  Open: Let It Be Simple (2606.05737, abstract) links uniform training and long chunks to weak one-step decoding, which
  may explain our 1-step drift (2.9x the noise floor). Untested on VTAM.
- 2026-11-28, verified (VTAM code): two exact savings are available.
  - The attention processor recomputes `to_k` and `to_v` from `encoder_hidden_states` on every call
    (`ltx_attention_processor.py` lines 639-640), so the action expert re-projects the cached 864-row world-model
    features at each of its 10 Euler steps. Precomputing them once per call: estimated 10-30 ms eager, not profiled.
  - The deploy loop's rolling buffer adds one new frame per view each call (`eval_xarm.py` lines 333-339), yet all 12
    memory images are VAE-encoded every call. Caching the 9 repeats saves an estimated 9-13 of the VAE's 18 ms.
- 2026-11-28, open (FLOP estimate, not profiled): an action step is about 115 GFLOP (1-2 ms of GPU work) but takes about
  19 ms eager, so the action expert looks launch-bound. The world-model pass looks compute-bound: it scales with
  rows (35 ms at 864, 26 ms at 576). That is why token pruning, merging or resolution changes save at most about 9 ms
  (4-7%) before compiling.
  - Verified (2611.06710, Table 4, RTX 4090, eager / compiled with CUDA graphs): pi0.5 takes 19 / 2.3 ms per step and
    61 / 32 ms outside the loop; GR00T N1.7's DiT action loop 27 / 8.3 ms per step. The paper states that compiling
    "reduces the slope for pi0.5 and SmolVLA, leaving less time to save by removing steps".
  - Open estimate: if VTAM compiles like these, its 10-to-3-step saving falls from 55% eager to about 30-40%.
  - Partly explained: VTAM's 588 ms (Table 8) is on UniVTAC observations, averaged over eight UniVTAC task models,
    not the xArm chip/wipe models we profiled at 242-260 ms. Whether the inputs differ in size is unchecked.
- 2026-11-28, verified (arXiv HTML, Table A3): Faster-WAM 2608.04404 (not 2608.02365, as first written here) has the
  action expert interact with the world model only every few layers: 339.00 ms dense vs 252.95 ms sparse, average success
  69.78% vs 73.57%. For VTAM this needs retraining; late layers 19-27 carry about 80%
  of each view's effect, but on wipe early layers carry 0.29. Efficient-WAM 2606.10040 distills a 0.8B, 12-layer video
  expert from Wan-2.2-5B with no success loss (98 ms per chunk on a 4090). No tactile WAM found varies layer skipping,
  memory-frame count, resolution, quantization or world-model distillation. DexTacWAM merges 5 fingertip latents into 1
  (1.29x); TacDyn-WAM pools tactile tokens to 10 per sensor. No paper prunes patches within a GelSight image.
- 2026-11-28, partial: in tactile WAMs, only one-step shortcuts without step ablations (FBI, Agile-WAM; summaries) and
  step caching were found. Dream-Tac's cache cuts effective denoising steps from 10 to 2: 1109 to 619 ms, 85% success
  in both, one task (Peel Cucumber; verified, arXiv HTML section 4.3). The GPU for those figures is not stated; the
  paper's "5 Hz on an A800" at 10 steps does not match 1109 ms. Consistency, MeanFlow or reflow
  distillation and real-time-chunking-style async execution were not found in any tactile WAM.
- 2026-11-28, verified (arXiv API): the ForceHarness paper is 2611.21099. From its fetched full text: it varied whether
  force is shown, how it is rendered, the model, and one program vs turn-by-turn calls. It never varied memory across
  episodes, number of practice attempts, verification tools, or exploratory routines; every episode is zero-shot. On
  peg, a one-shot program with force scored 0/5 vs 2/5 turn-by-turn.
- 2026-11-28, verified (our numbers): identical arms at 15/30 vs 7/30 give Fisher p = 0.06. Open estimate: a 20-point
  effect needs about 28-43 five-attempt sessions per arm unpaired, or about 60-80 seed-paired attempts (attempts, not
  sessions; corrected). How many sessions that takes depends on within-session clustering, which is unmeasured.
- 2026-11-28, verified (full text): an external verifier helps where self-critique does not. 2402.08115 (GPT-4 on
  Game of 24, graph coloring and STRIPS planning) finds "performance collapse with self-critique and significant
  performance gains with sound external verification", and re-prompting with only a sound verifier keeps most of the
  gain. Code-as-Monitor and AHA: abstracts only. That fits B-001, where the agent claimed success while the depth line
  said the peg was not in: the information was there, but nothing enforced it. Haptic exploration that picks the next
  movement by expected information needs fewer movements (Fishel and Loeb 2012, Table 5: 95.4% correct with a median of
  5 vs 84.1% with 8 for random choice). That is texture identification over 117 textures, replayed offline from
  recorded trials, not hole finding. No LLM-agent paper found picks probes this way.
- 2026-11-28, verified (ForceHarness code): the `insert` result the agent sees is relative to where the call started.
  `seated` means "advanced by `depth`" from the start position (`library.py` lines 926-987), and the reported
  `insertion_depth` is start-to-end advance (`estimators.py` lines 254-276). The tool description says so. Both prove
  insertion only if the call starts at the hole opening; started 2 cm above the block in free space, `insert(0.02)`
  reports seated. The task's own test is absolute: peg bottom more than 20 mm below the hole top, and within clearance
  plus 3 mm in x and y (`custom_envs.py` lines 103-108). A sound check for #8 therefore needs absolute depth below a
  measured surface. Our B1 line (`scripts/forceharness/evidence.py`) already computes tool depth below the highest
  downward contact. Neither catches a peg slipping in the fingers, since both read the tool, not the peg.
- 2026-11-28, verified (`claude --help`): `--bare` authenticates only with `ANTHROPIC_API_KEY`, never the
  subscription. Without `--bare`, `claude -p` loads CLAUDE.md, hooks and plugins, so an agent run needs a clean
  config, with Bash and Read disabled so the agent cannot read the simulator or `ContactReport.truth`. Verified
  (Anthropic support article 15036540, fetched 2026-11-28): signed in with a Claude plan, `claude -p` and the Agent SDK
  "still draw from your subscription limits" (the June 15 change was paused). Since Oct 7, 2026, Max, Ultra and Team
  plans also include monthly API credits that cover `claude -p` run with a key from the linked Console organization,
  so `--bare` runs can use those credits. [Article](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)
- 2026-11-28, verified (VTAM code, `experiments/eval_xarm.py`): VTAM's real-robot loop is synchronous. Each call is
  followed by 30 predicted actions at 30 Hz (`exec_step` 30), so touch is read about once per second. The script already
  has a GelSight optical-flow force estimator. Touch reaction time, not call latency, is the open lever: a cache-and-refresh
  design saves at most the 35 ms world-model pass, because VTAM's expensive part is the action expert.
- 2026-11-28, verified (OmniVTA 2603.19201, arXiv HTML): the closest analog to VTAM. It is a visuo-tactile world model
  plus a 60 Hz reflex controller that corrects the gap between predicted and observed touch. On an RTX 4090D the slow
  policy takes 230 ms (480 ms with video generation) and the fast policy 3.5 ms. Code not released.
- 2026-11-28, partial: every GelSight-type fast loop found reads a low-dimensional marker or flow summary, not raw
  images (RDP 2503.02881, VLA-Touch 2507.17294, OmniVTA; summaries). Force-only dual-rate designs report large
  closed-loop gains (verified, arXiv HTML): ForceWAM 2610.18852 reaches 85-95% against 10-65% for Fast-WAM (Table 1, 20
  trials per cell); FA-RDP 2607.28596 reaches 81.7% against 51.7% for ImplicitRDP, the best baseline. FA-RDP's switch
  from multi-step sampling before contact to one-step after is the only adaptive-compute design found. It switches on
  "slow visual-proprioceptive tokens", not force, and beats its always-one-step policy 81.7% vs 61.7%.
- 2026-11-28, open (none found, search not exhaustive): no paper re-calls the expensive model when touch changes, or
  sets the number of denoising steps from touch. Both can be tried on VTAM: touch-triggered calls (open loop on
  released episodes at equal call counts), and 10 steps off contact vs 3 in contact.
- 2026-11-28, verified (VTAM paper, arXiv HTML): VTAM's own closed-loop ablations explain our open-loop picture.
  Table 5: the frozen-VAE-touch-to-expert arm scores 0% on chip, wipe and Hanoi. Its config is
  `ablation_tactile_vae_to_expert.yaml`, which the released latefuse checkpoint plausibly matches (scripts/vtam/NOTES.md);
  in our open-loop test that checkpoint barely used touch (0.09-0.14x). Removing the flow-force proxy target drops success from 90% to 10% (chip) and 95% to 10% (wipe). Fig. 8:
  the action expert's attention share on touch at layer 25 is 0.26 in contact vs 0.22 outside, and 0.21 vs 0.20
  without the proxy, below an even third across three views. So touch acting like one more camera is expected; the
  proxy loss is what keeps it in use. The paper also reports VTAM on eight UniVTAC tasks (configs unreleased).
- 2026-11-28, partial: structured touch beats raw tactile RGB as an input in three comparisons (ContactWorld
  2606.13877, ViTacMotor 2606.29941, RDP 2503.02881; summaries). Training-objective and attention changes give larger
  and more consistent gains (verified, arXiv HTML):
  - TacDyn-WAM 2610.00638 predicts future touch as TacRep features and scores 81.5 on UniVTAC. Predicting Cosmos-VAE
    latents instead scores 62.0, 5.9 points below predicting no touch at all (67.9). VTAM predicts future touch in a
    video-VAE latent. Correction: this entry first called the 62.0 a raw-input result; it is a prediction-target result.
  - Dream-Tac 2606.08737: adding touch lifts a visual WAM from 51.7 to 74.2; its contact-gated attention bias lifts
    74.2 to 83.3.
  No tactile WAM found ablates difference images, markers vs image, tactile frame rate or tactile tokens per frame
  against success.
- 2026-11-28, open: the touch view is 288 of the world model's 864 tokens per call (6 frames x 48 patches: 4 memory,
  2 predicted). Pooling them
  would save an estimated 3-8% (DexTacWAM's 3.67x token cut gave 1.29x speed), so this is a reliance test more than a
  speed lever.
- 2026-11-28, verified: the UniVTAC simulator (Isaac Lab + TacEx, simulated GelSight Mini, ViTai GF225, Xense WS;
  tasks include insert_hole, insert_HDMI, pull_out_key, grasp_classify) and its dataset are public
  ([univtac/UniVTAC](https://github.com/univtac/UniVTAC)). VTAM's README lists its UniVTAC configs and checkpoints as
  unreleased; it ships training code and `vtam_server.py`, which it used for UniVTAC evaluation.
- 2026-11-28, verified: VTAM's world model runs one pass per call (no video or tactile denoising loop); only the action
  expert iterates. This is why removing future touch buys little time.
- 2026-11-28, verified: Fast-WAM ([2603.16666](https://arxiv.org/abs/2603.16666)) keeps video co-training and drops
  test-time imagination (190 ms, over 4x faster); dropping co-training hurts more than dropping imagination.
- 2026-11-28, abstract: tactile WAMs already cover nearby speed ground. DexTacWAM uses force only as a training
  target; TacDyn-WAM predicts compact tactile dynamics, 81.5% on UniVTAC; Dream-Tac reports 1.8x faster inference
  from denoising-step caching. IDs in REPORT section 8.
- 2026-11-28, abstract: RoboTwin 2.0 has no tactile sensing; EgoVerse is human egocentric video and hand poses with
  no touch. Neither can test a touch question.
- 2026-11-28, verified (code): ForceHarness already has exploratory primitives: `probe` (tap; returns contact found,
  distance and position), `search` (spiral hop, or force-guided slide that follows rim reactions toward the hole),
  `move_until_contact`, `slide`, `push`, `insert`. Each returns a `ContactReport` (events, up to `max_rows` wrench
  rows, derived stiffness and payload, physics quantities).
- 2026-11-28, open: what ForceHarness lacks is a structured, persistent contact model (accumulated probe points,
  surface heights, a hole estimate with uncertainty) and a built-in exploratory routine. The agent composes probes
  itself and carries free-text notes or code between attempts. Whether such a model saves attempts or tokens is
  untested.

## Research in progress

Started 2026-11-28; all six threads returned and were checked the same day. Ranked report:
[reports/Tactile WAM speed and sensing axes.md](reports/Tactile%20WAM%20speed%20and%20sensing%20axes.md). Tracking issues: #4 (tactile WAM axes),
#5 (agent side). Proposals: #6-#13.
Notes in `research_notes/Tactile WAM speed and sensing axes/`; the report will go in `reports/`.

| Thread | Question |
|---|---|
| Action sampling | Few-step and one-step action generation, step caching, real-time chunking: what carries over to touch |
| World-model compute | Token pruning or merging, caching across replans, early exit, resolution, quantization |
| Tactile WAM audit | What each tactile WAM has varied for speed and touch; who has UniVTAC checkpoints |
| Dual-rate and reflex | Slow WAM plus a fast tactile loop; touch-triggered replanning |
| Tactile representation | Raw GelSight image vs marker, shear, flow or force features; where touch is fused |
| Agent side | Skill and memory formats, active exploration ("feel before insert"), compact reports, variance control |
