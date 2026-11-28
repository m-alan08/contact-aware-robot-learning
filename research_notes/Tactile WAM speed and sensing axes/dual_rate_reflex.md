# Dual-rate, hierarchical and reflex designs as speed levers for tactile WAMs (VTAM)

Read-depth legend used below. **Full** = arXiv HTML full text read (through a page summarizer, so table cells should be spot-checked before quoting in a final report). **Partial** = only part of the full text was read. **Abstract** = arXiv abstract only (via the arXiv API). **Snippet** = search-engine snippet only, unverified. Code status was checked against GitHub on 2026-11-28 with `gh api`.

VTAM facts used for the mapping were checked in this repo, not taken from the brief:
- Deploy loop: [eval_xarm.py](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/third_party/VTAM/experiments/eval_xarm.py) (VTAM 10f6731) is synchronous: "Press Enter to trigger, capture images, read robot state, run model inference, execute predicted actions at 30Hz (direct send, no smoothing), wait for next Enter" (lines 8-16). Defaults are `--exec_step 30` and `--fps 30` (lines 396, 409). Actions are sent as joint position targets with `arm.set_servo_angle_j` (lines 696-707), with no compliance layer. A `GelSightForceEstimator` is built when `state_dim == 19` (lines 505-516).
- Model internals: [NOTES.md](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/scripts/vtam/NOTES.md). The world model (WM) blocks run only at denoising step 0 and fill a per-layer KV buffer. The action expert runs N Euler steps (default 10) and cross-attends to that buffer. The 26 output channels are 10 action channels (6 joints, gripper, 3 flow-force) plus 16 predicted state channels. In the latefuse arm, touch memory frames are appended to every layer's KV instead of entering the WM.
- Step count: [REPORT.md](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/REPORT.md) D-002. With 3 action steps a call takes 109-110 ms instead of 242 ms, and the actions stay within sampler noise (open loop). With 1 step the change is 2.90x / 2.87x the noise floor.
- Touch sensitivity: REPORT.md C-001 and C-004. In open loop, swapping either predicted future touch or current touch moves VTAM's actions no more than a same-size camera swap does.

## Q1. Dual-system, hierarchical and reflex visuo-tactile/force policies: rates, gains, closed loop, code

### Takeaway
Every tactile or force dual-rate design found keeps the expensive model slow (1-15 Hz, or 100-230 ms per call). Reactivity comes from a small fast part: a GRU or MLP decoder, a correction head or an IDM. Stated fast-loop rates run from 8 Hz (VLA-Touch) to 60 Hz (OmniVTA), with 500 Hz for an admittance layer, and per-call costs from under 1 ms to about 60 ms. The gains are largest under post-contact perturbation. OmniVTA (2603.19201) is the closest analog to VTAM. It is a visuo-tactile world model that predicts future tactile latents, paired with a 60 Hz reflex MLP. Its slow policy takes 230 ms on an RTX 4090D and its fast policy 3.5 ms. Under perturbation the reflex roughly doubles or triples success (0.20-0.30 to 0.40-0.65). Its code was not on the repo's main branch as of 2026-11-28.

### Cited Findings

**A. Slow policy + fast learned tactile/force loop (separate models)**

| Design | arXiv | Slow loop | Fast loop | Touch / force input to fast loop | Closed loop | Reported gains | Code (2026-11-28) | Read |
|---|---|---|---|---|---|---|---|---|
| OmniVTA | 2603.19201 | Visuo-tactile WM + fusion policy; actions at 15 FPS; slow policy 230 ms, 480 ms with visual generation (RTX 4090D) | Reflexive Latent Tactile Controller (RLTC), 3-layer MLP, 60 Hz, 3.5 ms | Xense optical sensor, 35x20 3D marker displacement at 60 Hz; uses predicted minus current tactile features | Yes, real robot | See table below | Repo [MrSecant/OmniVTA](https://github.com/MrSecant/OmniVTA) main branch has only "Initial commit" + LICENSE; dataset linked on HF | Full |
| RDP | 2503.02881 | Latent Diffusion Policy, 1-2 Hz, about 100 ms on RTX 4090 | Asymmetric Tokenizer decoder (GRU), 20-30 Hz (24 FPS in experiments), under 1 ms | PCA-15 of marker field (GelSight Mini 25 FPS, MCTac 30 FPS) or 6-D wrench (120 Hz, downsampled to 24 FPS) | Yes, real robot | Peel 0.44 (DP) to 0.90 (GelSight) / 0.95 (force); Wipe 0.57 to 0.77 / 0.87; Bimanual lift 0.00 to 0.48 / 0.70 | Released | Full |
| VLA-Touch | 2507.17294 | RDT-1B VLA, chunk 64 (first 48 refined); GPT-4o planner with Octopi tactile-language model | Interpolant (BRIDGeR) refiner, at most 8 Hz | GelSight Mini, low-dim marker force vector (X, Y, M), not raw images | Yes, real robot | Wipe 5/20 to 12/20, Peel 6/20 to 10/20, Cup 7/20 to 10/20 (RDT vs refiner) | Released | Full |
| ForceDelta-VLA | 2609.18242 | Temporal Teacher (ForceVLA-based), 176-190 ms per pass, chunk 50 | Correction head, 2.43 ms; robot commands capped at 100 Hz | Joint-torque-based wrench estimate, 100 Hz, no F/T sensor | Yes, real robot, 9 tasks | 82.2% vs 54.4% (ForceVLA); reference-only 62.5 / 50.0; about 26% lower peak force | No repo found | Full |
| ForceWAM | 2610.18852 | Force WM (Cosmos Predict 2B init), 1 denoising step, about 100 ms; refresh every 6 actions | IDM, 5 DDIM steps, about 60 ms, re-denoised each step with growing measured-wrench prefix | 6-axis F/T | Yes, real robot | 85/95/85/90 vs RDP 15/40/30/45, ImplicitRDP 20/45/25/55, Fast-WAM 10/50/25/65 (Slide/Flip/Flip-D/Hanoi) | README only | Full |
| CR-DAgger | 2506.16685 | Base policy about 1 Hz, 32 poses at 0.1 s | Residual policy 50 Hz (delta pose + target wrench) over a 500 Hz admittance controller | ATI 6-D F/T | Yes, real robot | +64% average over base on 4 tasks (abstract) | Admittance controller released | Full |
| TactileReflex | 2605.23568 | Any high-level policy (VLA, teleop) | Three hand-set reflex channels at about 12 Hz, thresholds from sensor-noise statistics | Dual vision-based tactile sensors, image-level shear / normal / CoP proxies | Yes, real robot | 5/5 vs at most 1/5 (partial channels); pouring 9/10 vs 0/10 | Webpage repo only | Abstract |

- OmniVTA Table IV, w/o RLTC to full model (O = object diversity, G = generalization, P = perturbation): Wipe 0.66/0.40/0.25 to 0.80/0.58/0.60. Peel 0.40/0.30/0.20 to 0.55/0.48/0.63. Cut 0.50/0.50/0.20 to 0.85/0.83/0.60. Assembly 0.40/0.35/0.20 to 0.60/0.50/0.40. Last group 0.70/0.40/0.30 to 0.90/0.65/0.65. The last group's column labels were garbled in the extracted text — [OmniVTA](https://arxiv.org/html/2603.19201)
- The OmniVTA reflex is learned with MSE on residual targets: the expert recovery action minus the slow-policy action, or zero during normal contact. Its output is added to the slow action with a predefined weight. Its inputs are the current tactile frame (encoded by TactileVAE), the chunk's predicted tactile latents upsampled from 15 to 60 Hz, and recent delta actions — [OmniVTA](https://arxiv.org/html/2603.19201)
- In OmniVTA's ablations, predicted tactile features at a 6-step horizon raise average success from 0.09 (current touch only) to 0.40. Generated visual features add nothing (0.54 vs 0.53), so the final policy uses only current visual observations — [OmniVTA](https://arxiv.org/html/2603.19201)
- OmniVTA's paper says it uses "a 60Hz reflexive controller that corrects deviations between predicted and observed tactile signals in a closed loop". The project page does not mention 60 Hz — [OmniVTA abstract](https://arxiv.org/abs/2603.19201); [project page](https://mrsecant.github.io/OmniVTA)
- RDP ablation: raising the slow policy's replanning rate does not substitute for the fast loop. On Wiping with perturbation after contact, DP with tactile embedding scores 0.15 at chunk 8, 0.10 at chunk 2 and 0.00-0.15 with temporal ensembling, against 0.50 for RDP (GelSight). Concatenating action and tactile inputs in the tokenizer encoder drops the average from 0.95 to 0.58 — [RDP](https://arxiv.org/html/2503.02881)
- The ForceDelta-VLA reference pass is 189.7 ± 6.8 ms. The paper calls this "approximately 55 Hz for serial inference", which looks like a typo for about 5 Hz. With 0-200 ms of added reference latency, success drops 15 points for ForceDelta-VLA and 25 for the teacher alone — [ForceDelta-VLA](https://arxiv.org/html/2609.18242v2)
- ForceWAM caches the generated reference, the slow tokens, the initial IDM noise and the base TCP pose at each refresh. Between refreshes it executes only the current action token. With visual + wrench futures it scores 85/95/85/90; with visual futures only, 15/40/30/70 — [ForceWAM](https://arxiv.org/html/2610.18852v1)
- VLA-Touch's Peel number differs between Table 1 (10/20) and Table 2 (7/20) — [VLA-Touch](https://arxiv.org/html/2507.17294v2)

**B. One model with slow-fast structure (no separate reflex model)**

| Design | arXiv | Rates | Mechanism | Sensor | Closed loop | Reported gains | Code | Read |
|---|---|---|---|---|---|---|---|---|
| ImplicitRDP | 2512.10946 | Vision "1-2 Hz under action chunking"; force at 10 Hz or more; data at 10 Hz | Slow tokens and initial noise cached per chunk. Force tokens (GRU, causal mask) re-encoded each control step; the last denoised action is executed | 6-axis F/T, no tactile images | Yes | Box flip 18/20, switch 18/20 vs RDP 16/20, 10/20 and DP 0/20, 8/20 | Code, data and checkpoints released | Full |
| FA-RDP | 2607.28596 | 10 Hz multi-step DDIM (chunk 16) or 30 Hz one-step distilled (chunk 48); slow refresh every 1 s; command layer at 100 Hz; under 50 ms / 30 ms (RTX 5090) | A learned indicator on visual-proprio tokens (not force) picks the sampler by threshold | F/T at 30 Hz | Yes | 81.7% vs ImplicitRDP 51.7%, RDP 35.0%, DP 10.0%. One-step high-frequency alone: 61.7% distilled, 20.0% undistilled | Repo created 2026-11-26 with train/eval scripts | Full |
| ForceVLA | 2505.22159 | Not stated | Force token fused by a MoE after the VLM, added to action-expert embeddings at each flow step; no separate fast loop described | 6-axis F/T (TCP wrench) | Yes | Average 60.5% vs 37.3% for pi0-base without force | "Will be released" | Full |
| FoAR | 2411.15753 | Actions at about 10 Hz; F/T at about 100 Hz | A contact predictor (RGB + F/T window) gates force features. When contact probability is 0.9 or more and F/T is below 8 N / 5 N·m, actions are nudged 0.006 m; contact and non-contact phases use separate temporal-ensemble buffers | OptoForce F/T | Yes | Wiping 0.875 vs RISE 0.500; Peeling 0.756 vs 0.377 | Not mentioned | Full |
| Tactile-VLA | 2507.09160 | Tactile at 100 Hz, downsampled to 20 Hz; controller rate not stated | The VLA outputs target position + target force. The hybrid controller adds K·ΔF only when the force error exceeds a threshold | "Dual high-resolution tactile sensors" (normal + shear), type not stated | Not explicitly labeled | USB 5% to 35%, charger 40% to 90%, whiteboard wipe 40% to 80% | Not found | Full |
| TA-VLA | 2509.07962 | Not in abstract | Torque adapters in the decoder; auxiliary torque prediction | Joint torque | Not in abstract | "Extensive experiments" | Not checked | Abstract |
| TacVLA | 2603.12665 | Not in abstract | Contact-aware gate turns tactile tokens on only when contact is detected | Tactile, type not in abstract | Yes (recovery under disturbance) | +20% disassembly, +60% in-box picking, 2.1x under occlusion | Not checked | Abstract |
| ResTacVLA | 2607.03387 | Not in abstract | Residual tactile representation (touch minus visual prior), VQ codes, gated by visual-prior uncertainty | Tactile, type not in abstract | Not in abstract | "Outperforms all baselines" | Repo has docs only | Abstract |

- FA-RDP and ImplicitRDP come from the same group but report different RDP numbers: 5/20 on Box in FA-RDP vs 16/20 on Box Flipping in ImplicitRDP. The task setups differ — [FA-RDP](https://arxiv.org/html/2607.28596); [ImplicitRDP](https://arxiv.org/html/2512.10946v1)
- ImplicitRDP's critique of RDP is that the fast policy "is effectively 'blind' to the spatial geometry, relying solely on compressed latent actions", and that the hand-over is "rigidly hand-designed" — [ImplicitRDP](https://arxiv.org/html/2512.10946v1)
- ForceVLA's text calls its 37.3% baseline "π0-base w/ F", but the table labels that number w/o F (60.5 − 37.3 = 23.2) — [ForceVLA](https://arxiv.org/html/2505.22159v3)

**C. Generic dual-system VLAs (no touch or force)**

| Design | Source | Slow | Fast | Notes | Read |
|---|---|---|---|---|---|
| Figure Helix | [blog, no paper](https://www.figure.ai/news/helix) | S2, 7B VLM, 7-9 Hz | S1, 80M transformer, 200 Hz, 35-DoF | Asynchronous, on separate embedded GPUs; S2 passes one latent vector; S1 reads image + state; no success or latency numbers; no touch | Primary page |
| GR00T N1 | 2503.14734 | System 2 VLM, 10 Hz on L40 | System 1 DiT, 120 Hz | 16-action chunk in 63.9 ms (L40, bf16); paper does not say whether the systems run asynchronously; no touch | Partial |
| Hi Robot | 2502.19417 | High-level VLM, re-run "when one second has elapsed, or when a new interaction with the user takes place" | pi0, 73 ms per step on-board (RTX 4090), 50 Hz control with chunking | Event + timer trigger on language, not touch | Full |
| RoboDual | 2410.08001 | OpenVLA generalist | 20M DiT specialist | "3.8 times higher control frequency", +26.7% real-world vs OpenVLA | Abstract |
| HiRT | 2410.05273 | VLM at low frequency | Fast vision policy | Dynamic tasks 48% to 75% | Abstract |
| FiS-VLA | 2506.01953 | VLM System 2 | System 1 inside the VLM (shared parameters), asynchronous | Rates not in abstract | Abstract |

**D. Impedance / admittance layers**
- CR-DAgger runs a 50 Hz residual policy that outputs delta pose plus target wrench over a 500 Hz admittance controller, using an ATI F/T sensor. No tactile sensor; tactile is listed as future work — [CR-DAgger](https://arxiv.org/html/2506.16685v5)
- ACP (Adaptive Compliance Policy) learns spatially and temporally varying compliance from demonstrations and reports "over 50% performance improvement". Rates and sensor were not checked — [ACP abstract](https://arxiv.org/abs/2410.09309)
- VIDP predicts pose and stiffness jointly without force sensors — [VIDP abstract](https://arxiv.org/abs/2608.06210)
- Tactile-VLA's hybrid position-force rule (above) is the only touch-driven correction found that needs no learned fast model — [Tactile-VLA](https://arxiv.org/html/2507.09160v1)
- No paper was found that drives impedance or stiffness from a GelSight-type image. One search turned up only compliance estimation or vision-predicted stiffness — [search results incl. 2603.14068, 2406.15304](https://arxiv.org/abs/2603.14068)

### Inferences
- **Cost split (inferred from repo facts).** VTAM's per-call cost runs the opposite way to the cache-and-refresh designs. ImplicitRDP, ForceWAM and FA-RDP cache an expensive slow encoding and re-run a cheap part. In VTAM the cacheable WM buffer is the cheap part (35 ms), and the per-call action expert is the expensive part (189-206 ms, about 19-20 ms per Euler step). Caching the WM buffer therefore saves at most about 35 ms per call. Faster touch reaction has to come from a separate small head, or from fewer or distilled action steps.
- **OmniVTA mapping (estimate).** OmniVTA's RLTC maps most directly. VTAM already writes predicted future-touch latents into its buffer, two future latent frames per call. An RLTC-style MLP (about 3.5 ms in OmniVTA) could read predicted minus current touch latents plus recent joint deltas and add a residual to each of the 30 executed actions at 30 Hz.
  - This needs a current GelSight latent at every step. VTAM's VAE per-frame cost is not measured.
  - It also needs recovery-labelled residual targets, which VTAM's released episodes do not have. OmniVTA trained on expert recovery actions.
  - The repo's C-001 result shows VTAM's actions ignore its predicted future touch in open loop. Whether those latents are accurate enough to serve as a reflex target is unknown.
- **RDP mapping (estimate).** An RDP-style fast decoder would read VTAM's 54-step chunk plus a low-dimensional touch signal and decode corrected actions at 30 Hz. VTAM's 3 flow-force channels are the natural low-dim signal, since RDP used PCA-15 marker fields or a 6-D wrench, not images. The decoder can be trained offline on demonstrations, but its value only shows in closed loop.
- **ForceDelta / ForceWAM mapping (estimate).**
  - A ForceDelta-style correction head (about 2.4 ms) could adjust VTAM's cached chunk from recent flow-force history between VTAM calls.
  - VTAM has no force-agnostic mode. Zeroing or swapping the GelSight view to build one is an untested assumption.
  - VTAM's 54-step predicted flow-force trajectory is the counterpart of ForceWAM's predicted wrench future. A small IDM conditioned on it plus the measured flow-force is the ForceWAM-style variant.
- **FA-RDP mapping.** FA-RDP fits VTAM's existing step knob. D-002 already shows 3 steps within noise in open loop. FA-RDP's ablation shows that one-step high-frequency sampling without distillation collapses: 20.0% undistilled vs 61.7% distilled. VTAM's 1-step drift of 2.9x the noise floor points the same way, so a 1-step contact mode would likely need distillation.
- **Calls vs reflexes.** None of these papers make the expensive model itself faster. They make success insensitive to a low call rate. For VTAM the speed benefit would be fewer or less frequent full calls at equal success, and that has to be measured in closed loop.

### Gaps
- No OmniVTA code for the RLTC on main as of 2026-11-28. Its RLTC weighting coefficient, and whether the WM runs once per chunk or every 15 Hz step, were not found in the paper text read.
- ForceWAM states no Hz rates, F/T rate or GPU. It reports no ablation of world-model update frequency or of IDM reuse.
- Rates and sensor types for TA-VLA, TacVLA and ResTacVLA were read from abstracts only. ACP rates were not checked.
- Helix and GR00T N1 report no touch input. Helix has no paper and gives no success or latency numbers.
- GR00T N1 was read only in part (first 100k characters), so whether its two systems run asynchronously is unconfirmed.

## Q2. Event-triggered re-planning and touch-driven adaptive compute

### Takeaway
No paper found re-queries the expensive model when touch changes (search not exhaustive). The nearest designs fall into four groups:
- Hi Robot and VLA-Touch trigger the high-level planner on events: language interactions, or subtask completion and failure.
- SmolVLA triggers new chunks from a queue threshold and skips near-duplicate observations by a joint-space change filter.
- FA-RDP switches between 10 Hz multi-step and 30 Hz one-step sampling with a learned indicator. The indicator reads vision and proprioception, not force.
- Several models gate how touch is used (FoAR, TacVLA, ResTacVLA, Tactile-VLA's threshold) rather than when the model is called.

"Touch-triggered re-query of a WAM" appears to be open.

### Cited Findings
- Hi Robot re-runs its high-level VLM "either when one second has elapsed, or when a new interaction with the user takes place". User interventions trigger it immediately — [Hi Robot](https://arxiv.org/html/2502.19417v2)
- VLA-Touch calls its Octopi tactile-language planner "upon completion of an instruction or exceeding the maximum execution steps", on 6 tactile frames. It is event-triggered at subtask granularity — [VLA-Touch](https://arxiv.org/html/2507.17294v2)
- SmolVLA async inference requests a new chunk when the remaining queue fraction falls below a threshold g. It skips observations within joint-space distance ε of the previous one; no numeric ε is given. Async vs sync: task time 9.70 s vs 13.75 s (about 30% faster); 19 vs 9 cubes in 60 s; average success 73.3% vs 78.3% (Sorting 50 vs 70) — [SmolVLA](https://arxiv.org/html/2506.01844v1)
- FA-RDP's multimodality indicator reads only slow visual-proprioceptive tokens. Above a fixed threshold τ (value not given) it switches to the one-step 30 Hz sampler — [FA-RDP](https://arxiv.org/html/2607.28596)
- In FoAR, contact prediction switches the temporal-ensemble buffer and nudges actions; it does not trigger re-planning — [FoAR](https://arxiv.org/html/2411.15753v2)
- Tactile-VLA applies force correction only when the force error exceeds τ. Its CoT reasoning "is triggered at fixed intervals", not on touch — [Tactile-VLA](https://arxiv.org/html/2507.09160v1)
- TacVLA "selectively activates tactile tokens only when contact is detected" — [TacVLA abstract](https://arxiv.org/abs/2603.12665)
- ResTacVLA uses "the uncertainty of the visual prior to adaptively gate tactile integration" and calls tactile signals sparse — [ResTacVLA abstract](https://arxiv.org/abs/2607.03387)
- ForceDelta-VLA's correction policy responds "to contact changes between reference-action updates without regenerating complete action chunks". Its reference refresh is periodic, and the interval is not specified — [ForceDelta-VLA](https://arxiv.org/html/2609.18242v2)
- RTC generates the next chunk while executing the current one. It freezes actions that are certain to execute and inpaints the rest, works with "any diffusion- or flow-based VLA out of the box with no re-training", and is robust to inference delay — [RTC abstract](https://arxiv.org/abs/2506.07339)
- RA-DP replans at every denoising step using an action queue and training-free guidance — [RA-DP abstract](https://arxiv.org/abs/2503.04051)
- Adaptive compute guided by touch, abstract-level evidence:
  - TouchGuide samples the early steps from vision only, then steers later sampling with a tactile Contact Physical Model — [TouchGuide abstract](https://arxiv.org/abs/2601.20239)
  - ForeTac backpropagates a contact-quality objective through a tactile-latent predictor during generation. SR goes from 36.3% to 71.3% vs vision-only DP — [ForeTac abstract](https://arxiv.org/abs/2610.18118)
  - A search snippet says ForeTac takes about 261 ms per replan vs about 132 ms for DP on an RTX 4090. Unverified (snippet) — [ForeTac PDF](https://arxiv.org/pdf/2610.18118)
- Evetac, an event-based optical tactile sensor, is processed online at 1000 Hz, senses vibrations up to 498 Hz, and feeds learned slip models for a closed-loop grasp controller — [Evetac abstract](https://arxiv.org/abs/2312.01236)

### Inferences
- **Trigger design (estimate).** For VTAM, a touch-change trigger could re-query when the flow-force proxy or the GelSight latent change exceeds a threshold, and otherwise keep executing the 54-action chunk (1.8 s at 30 Hz) instead of the fixed 30.
  - At the default exec_step of 30, VTAM's deploy loop spends about 0.25 s inferring and 1.0 s executing per cycle, so about 20% of wall time is a pause.
  - Chip episodes average about 274 frames (27359 frames / 100 episodes), about 9.1 s at 30 Hz. That gives about 9-10 calls per episode at exec_step 30 and about 5-6 at 54.
  - So touch-gating chunk length could cut at most about 45% of calls if no contact triggers fire. Contact triggers would add calls back.
- **Async execution (inferred).** VTAM's action expert is flow matching with Euler steps, so RTC-style async execution should apply in principle. Async alone would remove the pause without reducing calls, which is orthogonal to touch.
- **Adaptive steps (estimate).** Touch-gated step counts fit VTAM's N knob directly: N=10 in free space and N=3 (about 110 ms) during contact. One caution: FA-RDP spends more compute before contact (multimodality) and less after. The intuitive "more compute when touch changes" may be the wrong direction, and only closed loop can settle it.

### Gaps
- Not found: a paper that uses a vision-based tactile signal to trigger re-query of a VLA or WAM, or to choose the number of denoising steps. The search covered general web, arXiv HTML and abstracts; it is not exhaustive.
- No numeric thresholds were reported for SmolVLA's ε, FA-RDP's τ or Tactile-VLA's τ.
- ForeTac's latency is from a snippet only.

## Q3. Cheapest open-loop and closed-loop tests for "slow WAM + fast tactile reflex" or "touch-triggered replanning"

### Takeaway
The cheapest informative test needs no training. Precompute VTAM predictions at every frame of the released xArm episodes once (an estimated 10-15 GPU-minutes for about 10 episodes). Then score fixed-interval and touch-triggered call schedules post hoc at a matched call budget. Closed-loop evidence needs either the robot or UniVTAC. UniVTAC is public, with GelSight Mini, 8 tasks, ACT baselines and parallel eval scripts, but needs VTAM retrained on its data. The scheduling logic can first be validated on UniVTAC's released ACT-with-tactile baseline.

### Cited Findings
- UniVTAC is built on Isaac Lab and TacEx, with GelSight Mini, ViTai GF225 and XenseWS models. "Data collection and evaluation are now only supported on the GelSight Mini sensor."
  - Tasks: Lift Bottle, Lift Can, Insert HDMI, Insert Hole, Insert Tube, Pull Out Key, Put Bottle in Shelf, Grasp & Classify.
  - Data: 100 HDF5 episodes per task.
  - Baselines: ACT with and without tactile, and ViTAL.
  - Scripts: `eval_policy.sh` / `parallel_eval.sh` log success rates.
  - Licence: the README says MIT, but the GitHub API reports Apache-2.0.
  - Sim and tactile render rates are not stated.
  - [UniVTAC repo](https://github.com/univtac/UniVTAC); [UniVTAC paper 2602.10093](https://arxiv.org/abs/2602.10093)
- Released code usable as reference implementations:
  - [RDP](https://github.com/xiaoxiaoxh/reactive_diffusion_policy): fast tactile decoder, including GelSight.
  - [ImplicitRDP](https://github.com/Chen-Wendi/ImplicitRDP): data and checkpoints on HF.
  - [FA-RDP](https://github.com/zhuolifeng/frequency_adaptive_policy): multi-frequency sampler, includes `benchmark_inference_time.py`.
  - [VLA-Touch](https://github.com/jxbi1010/VLA-Touch).
  - [CR-DAgger's admittance controller](https://github.com/yifan-hou/force_control).
- VTAM's deploy script already has a `GelSightForceEstimator`, used when `state_dim == 19` — [eval_xarm.py](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/third_party/VTAM/experiments/eval_xarm.py)
- VTAM's released chip data has 7-D actions equal to `state[:, :7]`, so there is no force ground truth for the 3 flow-force channels — [NOTES.md](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/scripts/vtam/NOTES.md)
- RDP's evidence that faster slow-policy calls (smaller chunk, temporal ensembling) do not recover reactivity came from closed-loop perturbation trials, not open-loop error — [RDP](https://arxiv.org/html/2503.02881)

### Inferences (all estimates; costs are mine, not reported)
1. **Open loop, no training: schedule test.**
   - Run VTAM at every frame of 5 chip and 5 wipe episodes (about 274 frames × 0.25 s ≈ 70 s per episode on an RTX 4090, so about 12 GPU-minutes) and store the 54-step chunks.
   - Compute a touch-change signal from GelSight frame differences or the flow-force estimator.
   - Compare schedules post hoc at equal call counts: fixed exec_step 30, fixed 54, and touch-triggered. Score each by joint error to recorded actions, overall and in windows around contact onset.
   - This answers whether touch change predicts where chunk error grows. It cannot show success, and open-loop error to a single demo is a weak proxy. Peel's open-loop error is already unexplained (REPORT C-005).
2. **Open loop, no training: step schedule.** Combine the D-002 step sweep with the touch-change signal, using N=10 off contact and N=3 on contact, and report latency and error. This is cheap because the D-002 infrastructure exists.
3. **Closed loop, no training (robot or sim): hybrid position-force.**
   - A Tactile-VLA-style rule, ΔF = predicted flow-force − measured flow-force, applying K·ΔF to the joint target above a threshold, needs no retraining. VTAM already outputs the predicted channels and the deploy script can measure the proxy.
   - It assumes both quantities share units. The predicted channel comes from training-time optical flow and the estimator is a deploy-time tool, so this is unverified.
4. **Closed loop, small training: reflex head.** An RDP decoder or an OmniVTA-style MLP on VTAM's chunk plus the flow-force proxy is cheap to train (small GRU or MLP). An OmniVTA-style residual needs perturbation or recovery data, which UniVTAC could script.
5. **UniVTAC sequencing.**
   - First validate the touch-triggered scheduler on UniVTAC's ACT+tactile baseline. It is cheap to train and policy-agnostic, so it tests the trigger logic.
   - Then retrain VTAM on UniVTAC (cost per REPORT section 6: a calibration job first).
   - Once VTAM is trained, the inference-time variants (trigger schedule, adaptive N, hybrid force rule) need no further training. One trained checkpoint can test several speed variants, measured in success per wall-clock second and calls per episode.

### Gaps
- UniVTAC's control and tactile render rates were not found. Whether its GelSight simulation provides marker or flow fields comparable to VTAM's flow-force proxy was not checked.
- The units and calibration of VTAM's predicted flow-force vs the deploy `GelSightForceEstimator` were not checked.
- No measured cost for VTAM's per-frame VAE encode of one GelSight frame, which a 30 Hz reflex would need.

## Q4. Force/torque-only vs vision-based tactile (GelSight-type)

### Takeaway
Most dual-rate or reactive designs with closed-loop gains use F/T or joint-torque wrench only: ImplicitRDP, FA-RDP, ForceWAM, ForceDelta-VLA, ForceVLA, FoAR and CR-DAgger. Those with vision-based tactile are OmniVTA (Xense markers, 60 Hz reflex), RDP (GelSight Mini / MCTac, 24 Hz decoder), VLA-Touch (GelSight Mini, 8 Hz refiner) and TactileReflex (about 12 Hz hand-set reflex).

Every vision-based fast loop found reads a low-dimensional tactile summary at the fast rate, never raw images through a large model. In RDP the force variant matched or beat the GelSight variant on all three tasks.

### Cited Findings
- F/T or torque only:
  - ImplicitRDP: 6-axis F/T, "no tactile images" — [ImplicitRDP](https://arxiv.org/html/2512.10946v1)
  - FA-RDP: end-effector F/T at 30 Hz — [FA-RDP](https://arxiv.org/html/2607.28596)
  - ForceWAM: 6-axis F/T — [ForceWAM abstract](https://arxiv.org/abs/2610.18852)
  - ForceDelta-VLA: "robot-provided joint-torque-based wrench estimates without additional wrist force/torque sensors" — [ForceDelta-VLA](https://arxiv.org/html/2609.18242v2)
  - ForceVLA: 6-axis TCP wrench — [ForceVLA](https://arxiv.org/html/2505.22159v3)
  - FoAR: OptoForce F/T — [FoAR](https://arxiv.org/html/2411.15753v2)
  - CR-DAgger: ATI F/T, 500 Hz admittance — [CR-DAgger](https://arxiv.org/html/2506.16685v5)
  - TA-VLA: joint torque — [TA-VLA abstract](https://arxiv.org/abs/2509.07962)
- Vision-based tactile:
  - OmniVTA: Xense optical sensor, 35x20 3D marker displacement at 60 Hz, encoded by TactileVAE — [OmniVTA](https://arxiv.org/html/2603.19201)
  - RDP: GelSight Mini at 25 FPS and MCTac at 30 FPS; the fast loop reads PCA-15 marker embeddings — [RDP](https://arxiv.org/html/2503.02881)
  - VLA-Touch: GelSight Mini, marker force vector (X, Y, M) — [VLA-Touch](https://arxiv.org/html/2507.17294v2)
  - TactileReflex: vision-based tactile, shear / normal / CoP image proxies at about 12 Hz — [TactileReflex abstract](https://arxiv.org/abs/2605.23568)
  - Evetac: event-based optical tactile at 1000 Hz — [Evetac abstract](https://arxiv.org/abs/2312.01236)
- Type not stated or not checked: Tactile-VLA ("dual high-resolution tactile sensors", normal + shear, 100 Hz) — [Tactile-VLA](https://arxiv.org/html/2507.09160v1). TacVLA and ResTacVLA were read from abstracts only — [TacVLA](https://arxiv.org/abs/2603.12665); [ResTacVLA](https://arxiv.org/abs/2607.03387)
- RDP's force variant vs its GelSight variant (All column): Peel 0.95 vs 0.90; Wipe 0.87 vs 0.77; Bimanual lift 0.70 vs 0.48 (GelSight + MCTac) — [RDP](https://arxiv.org/html/2503.02881)
- No touch or force at all: Helix ([blog](https://www.figure.ai/news/helix)), GR00T N1 ([paper](https://arxiv.org/html/2503.14734v2)), Hi Robot, SmolVLA, RTC, RoboDual, HiRT and FiS-VLA (abstracts above).
- World-model + fast-loop designs by sensing:
  - ForceWAM (F/T): video and wrench futures plus a reactive IDM — [ForceWAM](https://arxiv.org/html/2610.18852v1)
  - OmniVTA (vision-based tactile): tactile-latent futures plus a 60 Hz RLTC — [OmniVTA](https://arxiv.org/html/2603.19201)

### Inferences
- **The paired combination is untested (inferred).** OmniVTA (vision-based tactile, tactile-latent WM + reflex) and ForceWAM (F/T, WM + reactive IDM) are the two WAM-plus-fast-loop precedents. The VTAM-specific combination is untested: a GelSight-view WAM paired with a touch-change call trigger, or with a flow-force reflex.
- **Low-dim fast signal (inferred).** Fast loops on GelSight-type sensors consistently use marker or flow summaries. VTAM's 3-channel flow-force proxy is therefore the natural fast-loop signal. Running VTAM's VAE on GelSight frames at 30 Hz may be unnecessary.
- **Sensor choice is confounded (inferred).** RDP's force ≥ GelSight result is one paper with one fast-loop architecture. It does not show that GelSight is worse for reflexes in general, but a WAM-touch speed study should keep an F/T or flow-force baseline.

### Gaps
- Sensor types for TacVLA, ResTacVLA, ForeTac, TouchGuide (TacUMI "rigid fingertips") and Tactile-VLA were not confirmed from full text.
- No study was found comparing GelSight-image and F/T fast loops under the same dual-rate architecture, apart from RDP's in-paper variants.
