# Action-generation (sampler) speed axes for tactile WAMs, with VTAM as the target

Scope: inference speed axes that act on the action expert or the action sampler in video WAMs and flow or diffusion
policies (VLAs), and how each would carry over to VTAM. Literature through November 2026. Searched 2026-11-28.

How the sources were read:
- "Full text" means the arXiv HTML was read through a summarising fetch tool. Numbers come from its extraction, so
  spot-check any number before publishing it.
- "Abstract" means only the arXiv abstract was read, through the arXiv API.
- Every arXiv ID below was checked against the arXiv API (title and date).
- "Est." marks my own estimates. Everything else is reported by the cited source.

VTAM baseline used for every estimate, from our D-002 run (open loop, RTX 4090, batch 1, bf16, eager mode, no
`torch.compile` in [scripts/vtam](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/scripts/vtam)):
- Call time: 1 step 71.8 ms, 2 steps 90.6 ms, 3 steps 109.4 ms, 5 steps 147.1 ms, 10 steps 241.7 ms (chip task)
  ([d2_steps.json](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/results/cd/d2_steps.json)).
- A linear fit gives T(N) ≈ 53.0 + 18.9·N ms. The 53 ms intercept matches VAE 18 ms plus world model 35 ms.
- So 53 ms (4.6x faster than the 10-step call) is the floor for any axis that touches only the action side.

## Q1. Few-step and one-step action generation (consistency, shortcut, flow maps, MeanFlow, reflow, distillation)

### Takeaway
At VLA and WAM scale, one-step action generation now costs little or no success.
- pi0.5 decoded in one plain Euler step loses about 1 point on LIBERO.
- Noise-biased training or self-distillation closes the remaining gap.
- Flash-WAM shows that WAMs need modality-aware distillation: naive consistency distillation collapses.

For VTAM, 1 step would cut a call from 242 to about 72 ms (est. 3.4x).
- VTAM's action expert is trained with uniform flow time (a code fact).
- This is the regime where naive one-step decoding is weakest. It plausibly explains our 1-step drift (2.9x the
  noise floor).
- No tactile WAM has distilled or one-stepped its action sampler. Two visuo-tactile policies (FBI, Agile-WAM) use
  one- or few-step samplers, but neither ablates the step count.

### Cited Findings

**VTAM facts (paper and local code at commit 10f6731)**
- VTAM has a 28-layer action expert. Each layer has self-attention over the joint prediction tokens and
  cross-attention to the backbone's cached per-layer features. One backbone pass yields features that are cached and
  reused across Euler steps. Chunks are 54 steps of [7 action, 3 flow-force, 16 state]
  ([VTAM full text](https://arxiv.org/html/2603.23481v2)).
- Latency benchmark (L40S, bf16, batch 1, 10 Euler steps): VTAM 588 ms eager and 145 ms compiled; Fast-WAM 548 and
  127 ms; N0-TWAM 3,393 ms eager. The real robot uses 5 Euler steps, "141 ms per chunk", at 1 Hz, executing 30
  actions per chunk ([VTAM full text](https://arxiv.org/html/2603.23481v2)). VTAM reports no ablation of step count.
- Expert size in code: width 512 (16 heads × 32), cross-attention K/V projected from 2048-d backbone features
  ([patches.py](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/third_party/VTAM/models/action_patches/patches.py)).
  The action query is [1, 55, 512] (one history token plus 54 actions). The KV per layer is [1, 864, 2048]
  (3 views × 288 tokens) ([NOTES.md](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/scripts/vtam/NOTES.md)).
- The sampler uses `sigmas = linspace(1, 1/N, N)` with FlowMatchEulerDiscrete and shift 1, so step placement is
  uniform
  ([custom_pipeline.py](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/third_party/VTAM/models/pipeline/custom_pipeline.py),
  lines 774-798; [NOTES.md](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/scripts/vtam/NOTES.md)).
- Training samples action flow time uniformly: `flow_weighting_scheme: none`
  ([stage2_vtam.yaml](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/third_party/VTAM/configs/real_world/chip_pick_and_place/stage2_vtam.yaml),
  line 82; [ge_trainer.py](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/third_party/VTAM/runner/ge_trainer.py),
  lines 687-697).
- Our D-002 drift from the 10-step output, in multiples of the noise floor (chip / wipe): 5 steps 0.47 / 0.39,
  3 steps 0.96 / 0.77, 2 steps 1.24 / 1.19, 1 step 2.90 / 2.87. Open loop, joints only
  ([d2_steps.json](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/results/cd/d2_steps.json)).

**VLA-scale action experts have the same profile as VTAM**
- pi0.5 (A800, batch 1): the 10-step action expert takes "roughly 78% of model latency (about 214 ms out of
  274 ms)", about 23 ms per step. The VLM prefix costs about 60 ms
  ([SnapFlow 2604.05656, full text](https://arxiv.org/html/2604.05656v2)).
- pi0 (RTX 4090, 3 cameras): image encoders 14 ms, observation forward 32 ms, 10 action forward passes 27 ms, 73 ms
  on board. The prefix KV is computed once and reused across the 10 flow steps. H=50; 16 or 25 actions are executed
  before re-inference ([pi0, full text](https://arxiv.org/html/2410.24164v4)).
- Fast-WAM (L20): action 276.56 ms of 320.97 ms overall. Faster-WAM (2608.04404): action 192.11 of 252.95 ms. Joint-WAM:
  559.84 ms. The 2608.04404 paper describes the action expert as 30 layers of width 1024
  ([Faster-WAM 2608.04404, full text](https://arxiv.org/html/2608.04404v1)).
- GR00T N1: K=4 flow steps, H=16, "63.9ms on an L40 GPU using bf16" per chunk
  ([GR00T N1, full text](https://arxiv.org/html/2503.14734v2)).

**Training-free one-step or non-uniform steps on pretrained flow VLAs**
- Let It Be Simple (2606.05737) swaps iterative decoding for one forward pass with no retraining
  ([full text](https://arxiv.org/html/2606.05737v4)):

  | Model and benchmark | Multi-step | 1 step |
  |---|---|---|
  | pi0.5 LIBERO (Spatial / Object / Goal / Long) | 99.0 / 99.4 / 98.0 / 94.2 | 99.4 / 99.4 / 98.8 / 95.6 |
  | pi0 LIBERO-Long | 85.6 | 82.2 |
  | Qwen2.5-pi SimplerEnv Eggplant | 83.3 | 70.8 |
  | X-VLA CALVIN | 4.30 | 4.26 |

  - Biasing the training timestep toward noise (α=4) gives 1-step results above the 10-step uniform baseline on 3 of
    4 suites (Tiny model).
  - One-step degrades systematically as the chunk grows (H ∈ {20, 30, 40}) on LIBERO-Long. Noise shifting delays the
    crossover.
  - Real robot (pi0.5 fine-tune, 15 trials): Tower of Hanoi 40.0% at 1 step vs 50.0% at 10 steps (unpaired
    baseline).
  - Latency falls about 1.5-3.4x.
- SnapFlow reports pi0.5 naive 1-step 96.75% vs teacher 97.75% on LIBERO. On offline MSE to ground truth, the teacher
  gets better as steps fall: 1/2/3/5/10 NFE = .00892/.00918/.00957/.01116/.01238
  ([SnapFlow, full text](https://arxiv.org/html/2604.05656v2)).
- Two-stage non-uniform denoising on pi0.5 cuts steps from 10 to 2 and inference from 61.557 to 21.956 ms. This gives
  "a small reduction in task performance" on real garment folding
  ([2609.39822, abstract](https://arxiv.org/abs/2609.39822)).
- FASTER uses a horizon-aware schedule that compresses the immediate action's denoising "by tenfold … into a single
  step" (pi0.5, X-VLA) while keeping the long horizon ([2603.19199, abstract](https://arxiv.org/abs/2603.19199)).

**Distillation or one-step objectives on VLAs (closed-loop sim unless noted)**
- SnapFlow self-distillation (a shortcut target is its own 2-step Euler endpoint; no teacher network):
  - pi0.5 1-NFE 98.75% vs teacher 97.75%.
  - pi0 paired: 81.00% vs teacher 70.50% (that teacher is below the published 96.6).
  - 3.3x batch-1 latency cut, about 12 h on one A800 for pi0.5.
  - Only qualitative real-robot results ([full text](https://arxiv.org/html/2604.05656v2)).
- VLA-SSD (Itô flow-map one-step): pi0 action-head forward pass 7.7x faster, "5.5% relative decrease" on LIBERO
  ([2611.20460, abstract](https://arxiv.org/abs/2611.20460)).
- IMLE-VLA (single-step cIMLE head on pi0.5): 55 Hz vs 15 Hz (3.67x), 98.0% LIBERO, smoother real-robot motion
  ([2609.10915, abstract](https://arxiv.org/abs/2609.10915)).
- DriftingVLA (native one-step): 98.32% LIBERO, 81.09% RoboTwin 2.0, 3.36x faster chunk generation
  ([2608.29749, abstract](https://arxiv.org/abs/2608.29749)).
- MeanFlow one-step VLA: "8.7 times" faster generation than SmolVLA on a real robot
  ([2603.01469, abstract](https://arxiv.org/abs/2603.01469)).
- One-Step Flow Policy (self-distillation plus warm start): beats 100-step diffusion and flow on 56 sim tasks.
  One-step OFP in pi0.5 beats the 10-step original on RoboTwin 2.0
  ([2603.12480, abstract](https://arxiv.org/abs/2603.12480)).

**Small visuomotor policies (pre-VLA)**
- Consistency Policy (real world, laptop 3070 Ti): DDIM-15 192 ms vs CP 1-step 21 ms.
  - Sim Tool Hang: DDPM .79, CP 1-step .70, CP 3-step .77.
  - Both teacher and CP lose some multimodality on Push-T.
  - Real Plug Insertion: DDIM 0.6, CP 0.7 ([full text](https://arxiv.org/html/2405.07503v2)).
- OneDP (KL distillation along the diffusion chain): 1.5 Hz to 62 Hz, 2-10% extra pre-training cost
  ([2410.21257, abstract](https://arxiv.org/abs/2410.21257)).
- SDM Policy: 6x speed-up ([2412.09265, abstract](https://arxiv.org/abs/2412.09265)).
- ManiCM: 10x ([2406.01586, abstract](https://arxiv.org/abs/2406.01586)).
- FlowPolicy (consistency flow matching): 7x ([2412.04987, abstract](https://arxiv.org/abs/2412.04987)).
- MP1 (MeanFlow, 1-NFE): 6.8 ms, 19x faster than DP3, +10.2% success
  ([2507.10543, abstract](https://arxiv.org/abs/2507.10543)).
- AdaFlow (variance-adaptive solver): reduces to one step when the action distribution is unimodal
  ([2402.04292, abstract](https://arxiv.org/abs/2402.04292)).
- RCAF/DTFC/CFM one-step policy: 1 NFE matches strong 10-step baselines on RoboTwin, Adroit and DexArt
  ([2607.03865, abstract](https://arxiv.org/abs/2607.03865)).
- Base methods: shortcut models ([2410.12557](https://arxiv.org/abs/2410.12557)), MeanFlow
  ([2505.13447](https://arxiv.org/abs/2505.13447)). Titles verified only.

**WAMs**
- Flash-WAM (LingBot-VA teacher at 25 video / 50 action steps) on RoboTwin 2.0
  ([full text](https://arxiv.org/html/2606.05254v2)):

  | Configuration (video/action steps) | RoboTwin 2.0 success |
  |---|---|
  | Teacher (25/50) | 91.25 |
  | Flash-WAM (1/1) | 81.41 |
  | Flash-WAM (1/2) | 85.54 |
  | Naive joint LCM (1/1) | 36.32 |
  | Naive joint LCM (1/2) | 23.97 |

  - Real G1 (teacher 3/10 steps): 66.7% for the teacher. At 1/2 steps: Flash 60.0%, undistilled 40.0%. At 1/1:
    Flash 50.0%, undistilled 23.3%.
  - Latency 8.1 s to 347 ms (L40S). The abstract says 348 ms.
  - About 24 h on 4×H100 per LIBERO suite.
  - The action consistency function is f = x_σ − σ·v ("linear gradient scaling" for the action stream's low-noise
    regime). Action-only distillation was not ablated.
- DreamZero-Flash biases video timesteps toward noise (Beta(7,1)), with uniform action timesteps.
  - Steps 4→1, about 350→150 ms.
  - Real table bussing: 83% at the 4-step baseline, 52% at the 1-step baseline, 74% with 1-step Flash
    ([DreamZero, full text](https://arxiv.org/html/2602.15922v1)).
- TAPESTRY generates actions "in a single DDIM step from pure noise" (zero terminal SNR, v-prediction, no
  distillation): 84 ms per 16-action chunk on an RTX 5090. No step-count success ablation was found
  ([full text](https://arxiv.org/html/2610.36823v1)).
- Efficient-WAM [video, action] step ablation, RoboTwin 2.0 clean average
  ([full text](https://arxiv.org/html/2606.10040v3)):

  | [video, action] steps | Success |
  |---|---|
  | [10, 10] | 87.1 |
  | [2, 10] | 86.3 |
  | [2, 2] | 84.1 |
  | [1, 2] | 77.4 |
  | [1, 1] | 77.2 |

  - Deployed variant: 2 video and 10 action steps, 98 ms per 16-action chunk on an RTX 4090.
- Motubrain uses SNR-based timestep sampling (shift 6 for video, 1 for action) to cut steps from 50 to 30 "without
  performance degradation" ([full text](https://arxiv.org/html/2604.27792v5)).

**Expert depth (acts on per-step cost, not on step count)**
- Faster-WAM (2608.02365) uses a single-layer action DiT that reads all video layers through Lite KV-Fusion. The KV
  is prefilled "once per action chunk".
  - Action generation drops from about 150 ms (Fast-WAM) to 6 ms.
  - Overall latency 52.0 ms vs Fast-WAM 196.0 ms vs pi0.5 67.7 ms on a 24 GiB consumer GPU.
  - Real Franka: 81.3% vs Fast-WAM 80.0%, at 129 vs 502 ms.
  - No depth search was run ([full text](https://arxiv.org/html/2608.02365v2)).

**Tactile precedent**
- FBI (visuotactile, Shadow Hand) uses a shortcut model for one-step generation. Visuotactile inference takes
  17.4 ms on an RTX 4090 vs DP3 137.9 ms. No step ablation ([full text](https://arxiv.org/html/2508.14441v1)).
- Agile-WAM (tactile WAM) uses the fused observation latent as the flow source and "an explicit Euler solver with 6
  steps". Latency is 10.35 ms in Table III and 11.9 ms in the abstract (RTX 4090, FP32); the paper does not explain
  the gap. H=16, h=8. No step ablation ([full text](https://arxiv.org/html/2609.20761v2)).
- Dream-Tac runs 10 denoising steps and caches down to 2 effective steps (Q2) ([full text](https://arxiv.org/html/2606.08737v1)).
- VT-WAM uses 10 action denoising steps. TacPAC uses ten flow steps. Neither ablates steps
  ([VT-WAM](https://arxiv.org/html/2607.02503v1); [TacPAC](https://arxiv.org/html/2609.05266v1)).
- Search for consistency, MeanFlow or reflow distillation in any tactile WAM: none found.

### Inferences

**Per-axis catalogue**

T(N) = 53 + 18.9·N ms. All speed-ups are est. and per call against 242 ms at 10 steps.

| Axis | Primary evidence | Tactile precedent | Applying it to VTAM | Expected speed-up (est.) | Cheapest test | Contact-rich risk |
|---|---|---|---|---|---|---|
| Plain fewer steps (uniform) | Efficient-WAM [2,10]→[2,2] −2.2 pts; GR00T K=4 | VTAM real robot at 5 steps; no ablation | Already done (D-002). Our lab also ran 5 and 20 steps on video WAMs | 3 steps 2.2x; 2 steps 2.7x | Done (open loop); closed loop pending | Force-proxy and gripper channels unmeasured in D-002 |
| Non-uniform step placement | 2609.39822 10→2 steps (61.6→22.0 ms); FASTER | None found | Change one array (the sigmas, line 774). Try N=2 with σ₂ ∈ {0.2…0.8}, and N=3 | 2 steps 2.7x | Open-loop sweep with the D-002 harness (minutes of GPU) | Terminal-step correction matters for gripper transitions ([2606.05737](https://arxiv.org/html/2606.05737v4) notes sharp gripper ridges) |
| One plain Euler step (no retraining) | pi0.5 −1 pt LIBERO; pi0 −3.4 pts LIBERO-Long | None | Already measured: 2.9x the noise floor (open loop) | 3.4x | Run UniVTAC closed loop at N=1 vs 3 vs 10 before rejecting | Mode averaging; long chunk (H=54) is the regime where one-step degrades |
| Noise-biased training timestep, then 1 step | Let It Be Simple α=4: 1 step ≥ 10-step uniform | None | Stage-2 fine-tune with shifted action-t sampling. VTAM currently trains uniform | 3.4x | Short fine-tune on one task, then the D-002 metric plus UniVTAC | Same as above, milder |
| Self-distillation to 1-2 NFE | SnapFlow (12 h, 1 A800); OFP; VLA-SSD | None | Train the expert only, with the 28-layer buffer as fixed input. Cache buffers once to make training cheap | 3.4x at 1 NFE; 2.7x at 2 NFE | SnapFlow recipe on one task | Distilled maps blur multimodal contact choices (CP Push-T) |
| Consistency distillation (WAM-aware) | Flash-WAM 1/2 steps 85.54 vs teacher 91.25 | None | VTAM has no video steps, so only the action-stream parametrisation (f = x − σv) matters | 3.4x | Only if self-distillation fails | Naive LCM collapses (24-36%) |
| One-step-native objectives (MeanFlow, shortcut, IMLE, drifting) | MP1, FBI, IMLE-VLA, DriftingVLA | FBI (shortcut, visuotactile) | Retrain stage 2 with a new objective | 3.4x | Expensive; after the two rows above | Unknown at H=54 × 26 channels |
| Observation-latent flow source | Agile-WAM (6 steps) | Agile-WAM | Would need a new expert input design | Unclear | Not cheap | Unknown |
| Expert depth (28 → 1-4 layers plus layer-mixed KV) | Faster-WAM: action about 150→6 ms, real-robot parity | None | The new expert reads all 28 buffer layers through learned per-head layer weights (Lite KV-Fusion) | 1 layer at 10 steps: about 60 ms (4.0x); with 1-3 steps, near the 53 ms floor | Retrain stage 2 (most expensive) | Shallow expert may under-read touch. VTAM's tactile modelling sits in the WM, so less risk (inference) |

**Additional inferences**
- **Why VTAM's 1-step result is worse than pi0.5's.** VTAM samples action time uniformly in training. pi0 and
  SmolVLA sample from a Beta biased toward noise ([SmolVLA](https://arxiv.org/html/2506.01844v1);
  [2606.05737](https://arxiv.org/html/2606.05737v4)). VTAM's chunk is also long (54 actions).
  - Let It Be Simple finds both factors hurt one-step decoding.
  - This is a hypothesis, untested on VTAM.
- **D-002's metric needs caution.** Its drift-from-10-step metric is not an error metric. SnapFlow shows offline MSE
  to ground truth *falls* as steps fall (regression to the conditional mean). So in open loop, both "within noise"
  and "past noise" can mislead about success. Only closed loop (UniVTAC) settles it.
- **Per-step cost looks like overhead, not compute.** VTAM's 18.9 ms per Euler step is far above its compute
  needs (est.):
  - Compute: about 110 GFLOP per step (28 layers; K/V projection of 864×2048 to 512 dominates; 55 query tokens).
    That is about 1 ms at realistic 4090 bf16 throughput.
  - Memory: about 160M expert parameters to read, about 0.3 ms.
  - The gap fits launch and Python overhead in eager diffusers attention.
  - Implications: step-count and depth savings scale almost linearly in eager mode. Also, `torch.compile` with CUDA
    graphs may beat any sampler change. VTAM's own L40S numbers show 588→145 ms from compiling.
  - Verify with `torch.profiler` before relying on this.
- **SnapFlow is the closest analogue.** The pi0.5 profile (78% action expert, about 23 ms per step) nearly matches
  VTAM's (78%, 18.9 ms per step). The reported 3.3x from 1-NFE is what the profile predicts for VTAM (3.4x).

### Gaps
- No paper tests one-step or distilled samplers on contact-rich, force-sensitive tasks with tactile input and paired
  step ablations. FBI and Agile-WAM use one or few steps but do not ablate them.
- No tactile WAM reports success against step count. VTAM itself reports no step ablation.
- D-002 measured joint channels only. Drift on the 3 flow-force proxy channels and the gripper with fewer steps is
  unmeasured. Our run log does not record whether those channels were captured; I did not check the probe code.
- Let It Be Simple's α maps to a VTAM config change only roughly. VTAM uses diffusers' `compute_density_for_timestep_sampling`.
  The exact equivalent setting (for example logit-normal with a shifted mean, or a mode scale) needs a derivation
  that I did not do.
- Several items are abstract-only: OneDP, SDM, ManiCM, FlowPolicy, MP1, AdaFlow, VLA-SSD, IMLE-VLA, DriftingVLA,
  MeanFlow-VLA, OFP, 2607.03865, 2609.39822, FASTER. Their success numbers beyond the abstract are not verified.

## Q2. Caching across denoising steps and across replans

### Takeaway
Exact caching of the world-model context across action steps is already in VTAM. It computes the backbone once and
reuses it, as do pi0, Faster-WAM, Efficient-WAM and N0-TWAM.

Two items remain open for VTAM:
- An exact cache of the cross-attention K/V projections across Euler steps. VTAM recomputes them every step; est.
  small, about 4-9%.
- Approximate step caching (Dream-Tac, DreamZero, Motubrain, BAC). For VTAM this mostly duplicates what 3 Euler
  steps already give.

Dream-Tac caches an unnamed "expensive intermediate computation g_θ" of its joint video-action DiT:
- Full compute runs only at steps 1 and 3 of 10, and the cache is reused for the rest.
- Latency 1109 → 619 ms.
- Closed-loop success is identical (85%) on one task only.

Caching across replans has one tactile precedent, TacPAC. It reuses the plan's KV for a 20.7x cheaper tactile
correction pass.

### Cited Findings

**Dream-Tac, verified from full text** ([full text](https://arxiv.org/html/2606.08737v1))
- Backbone: Cosmos-Predict2-2B Video2World. Action tokens are "jointly noised and denoised in a single forward pass"
  with the future tokens. H=20. Two Xense Photon sensors.
- Section 3.5: "the video backbone must process the full model for each denoising step". The cache "reduces the
  number of effective inference steps to 2".
- Appendix B.2 decomposes ε_θ = h_θ(g_θ(x_t, t, c)): "Instead of recomputing g_θ at every step, we cache its output".
  The paper does "full forward computation only at the first step and at the third step" and reuses cached results
  for all remaining steps.
- The paper does not say what g_θ is (residual, block outputs or velocity).
- The design rests on a neighbouring-step cosine similarity of about 0.997. TeaCache-style timestep-embedding
  indicators were found unreliable.
- Latency 1109 → 619 ms (1.8x). The hardware is not stated for this table; A800 is mentioned for the 10-step, 5 Hz
  figure.
- Success: "maintains the same 85% success rate" on Peel Cucumber only, real robot, 20 trials.

**Exact context caches**
- pi0 computes the prefix KV once per chunk and reuses it across 10 flow steps
  ([full text](https://arxiv.org/html/2410.24164v4)).
- Faster-WAM (2608.02365) prefills the backbone KV once per chunk. Lite KV-Fusion adds 720 parameters
  ([full text](https://arxiv.org/html/2608.02365v2)).
- Efficient-WAM: "each joint forward caches the video keys and values used at every MoT layer"; afterwards "only the
  action stream runs" ([full text](https://arxiv.org/html/2606.10040v3)).
- N0-TWAM: once video and tactile are denoised, "their per-layer keys and values remain unchanged throughout the
  subsequent action loop". No latency is reported ([full text](https://arxiv.org/html/2607.23783v1)).
- Faster-WAM (2608.04404) evaluates the video expert once at τv=1 and caches fused KV.
  - Ablation of video steps, LIBERO-Plus: 1 step 73.57, 2 steps 73.24, 5 steps 70.72, 10 steps 68.33. More video
    steps were slightly worse ([full text](https://arxiv.org/html/2608.04404v1)).
- VTAM runs the WM blocks at step 0 only and stores a buffer of 28 × [3, 288, 2048] (99 MB bf16).
  - At every Euler step, each action block still re-projects that buffer through `attn2` K/V. This is visible in the
    code: `_build_action_kv` and the action block are called per step
    ([transformer_ltx_multiview.py](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/third_party/VTAM/models/ltx_models/transformer_ltx_multiview.py),
    lines 826-866; [NOTES.md](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/scripts/vtam/NOTES.md)).

**Approximate caching across denoising steps**
- DreamZero DiT caching reuses cached velocities when cosine similarity exceeds a threshold.
  - Effective DiT steps fall from 16 to 4 (cumulative 5.5x on H100), "with minimal quality loss on action
    prediction".
  - The paper does not reconcile its 16-step and 4-step baselines ([full text](https://arxiv.org/html/2602.15922v1)).
- Motubrain DiT cache skips up to k evaluations when consecutive velocities have cosine above γ. It can run on the
  action velocity in action-only mode.
  - Latency 0.88 → 0.20 s. Then V2A-style action-only steps on frozen video KV: 0.20 → 0.09 s.
  - Success "fluctuate[s] within sub-percent margins" with no per-component table
    ([full text](https://arxiv.org/html/2604.27792v5)).
- BAC (block-wise adaptive caching of action features in DiT diffusion policies and VLAs): up to 3x, training-free,
  claims lossless. It notes cache errors surge across FFN blocks ([2506.13456, abstract](https://arxiv.org/abs/2506.13456)).
- EfficientVLA caches action-head intermediate features across diffusion steps, together with layer pruning and token
  selection. On CogACT: 1.93x total, −0.6% on SIMPLER ([2506.10100, abstract](https://arxiv.org/abs/2506.10100)).
- FORA caches attention and MLP outputs across DiT steps ([2407.01425, abstract](https://arxiv.org/abs/2407.01425)).
  DeepCache is the U-Net precursor ([2312.00858](https://arxiv.org/abs/2312.00858); title only).

**Caching across replans or frames**
- VLA-Cache reuses KV of static visual tokens across frames: up to 1.7x CUDA latency, +15% control frequency
  ([2502.02175, abstract](https://arxiv.org/abs/2502.02175)).
- TacPAC (tactile WAM) runs one extra clean pass at τ=0 after denoising a chunk, then caches per-layer tactile-view
  and action-token keys and values ([full text](https://arxiv.org/html/2609.05266v1)).
  - A tactile expert reads each new tactile frame against the cache and adds a delta to the unexecuted actions.
  - Cost: correction 30.4 ms, cache prefill 62.6 ms, chunk generation 628.6 ms (ten flow steps), hence "20.7×
    cheaper".
  - Success over 5 real tasks: vision-only 22%, prediction only 37%, correction without the cache 47%, full 64%.
  - It was not compared against replanning more often at equal compute.
- TacDyn-WAM: 484 ms per 50-action chunk on an A100, constant over the episode. LingBot-VA's latency grows with
  history ([full text](https://arxiv.org/html/2610.00638v1)). A search summary claimed it reuses blocks across 10
  action steps; the full text I read does not state that.
- DexTacWAM's tactile compressor gives 1.29x faster inference through fewer tokens, not through the sampler
  ([2609.24976, abstract](https://arxiv.org/abs/2609.24976)).

### Inferences

**Per-axis catalogue**

| Axis | Primary evidence | Tactile precedent | Applying it to VTAM | Expected speed-up (est.) | Cheapest test | Contact-rich risk |
|---|---|---|---|---|---|---|
| WM context computed once, reused across action steps | pi0, Faster-WAM, Efficient-WAM | N0-TWAM, VTAM, TacPAC | Already in VTAM | 0 (done) | n/a | n/a |
| Precompute cross-attention K/V of the buffer once per call | Implied by pi0 and Faster-WAM prefill-once | None explicit | Project the 28 buffers through each block's `attn2` K/V at step 0 and pass the K/V in at later steps. This is exact | Removes 56 GEMMs per step (est. 1-3 ms of 18.9 eager); about 1.04-1.09x per call at 10 steps, more after compiling | Timing plus parity (max abs diff 0 under bf16), minutes on one GPU | None (exact) |
| Approximate step caching (velocity or block reuse) | Dream-Tac 1.8x, one task; DreamZero 16→4; BAC up to 3x | Dream-Tac | VTAM's WM is already single-pass, so only the 28-layer expert's features can be cached | At 10 steps, comparable to running 2-4 steps (1.9-2.7x). On top of 3 steps, about 1.1-1.3x | Reuse deep-block outputs at alternate steps; D-002 noise-floor metric | Cache staleness is across noise levels, not time, so contact timing is not directly at risk. Errors could still concentrate in sharp action dims (gripper, force proxy) |
| Compiled or CUDA-graph action step | VTAM paper 588→145 ms on L40S (whole call, compiled) | VTAM | Capture one Euler step (fixed shapes: [1,55,26] input, 28×[1,864,2048] context) as a CUDA graph, or `torch.compile(mode="reduce-overhead")` | Per step perhaps 18.9 → 2-5 ms; 10 steps → about 75-105 ms per call (2.3-3.2x); with 3 steps → about 60-70 ms | Timing plus parity, minutes | None if parity holds |
| Across-replan tactile correction on cached plan KV | TacPAC: 30.4 vs 628.6 ms; 22→64% | TacPAC | Train a small expert that reads VTAM's buffer plus the current GelSight latent and outputs deltas for unexecuted actions | One correction ≈ one expert step plus a tactile VAE encode: about 20-35 ms eager, about 7-12x cheaper than a call, enough for about 30 Hz | Needs training; TacPAC code is cloned, without weights | The base plan stays stale for vision |
| Reuse WM latents across replans | VLA-Cache (frames); TacDyn-WAM constant cost | None for WAM latents | VTAM recomputes the buffer every call (35 ms). Reusing memory-frame tokens would need causal structure VTAM lacks (blocks attend within and across views over current plus future frames) | At most about 35 ms of 242 | Not cheap; low priority | Stale contact state if tactile tokens are reused |

**Additional inferences**
- Dream-Tac's 1.8x comes from a joint video-action DiT that re-runs the full backbone every step. Its gain is mostly
  the video compute that VTAM already skips. Carried to VTAM's action expert alone, the same idea would save at most
  about 189 → 40-60 ms at 10 steps (est.). That is about what 2-3 plain steps already give.
- For VTAM, the CUDA-graph and K/V-precompute rows are the only exact, training-free levers left. Both are timing-only
  tests and could run before any closed-loop work.
- Dream-Tac's "step 3 exhibits the largest variation" suggests a check for VTAM: measure the cosine between
  consecutive Euler-step velocities per layer from the existing D-002 runs. A high, flat similarity would predict
  that caching (or fewer steps) is safe.

### Gaps
- Dream-Tac does not say what g_θ is or what the skipped steps compute. It reports with-or-without-cache success on
  one task only, and does not state the hardware for the 1109 → 619 ms table. Its GitHub code
  (github.com/LYFCLOUDFAN/Dream-Tac) was not read; it would settle what is cached.
- No tactile paper reports step caching with force or tactile-channel fidelity metrics.
- The K/V-projection share of VTAM's 18.9 ms step is my estimate, not profiled.

## Q3. Asynchronous or real-time chunking, speculative or warm-started sampling, chunk-length trade-offs

### Takeaway
Asynchronous execution hides latency rather than reducing compute.
- RTC (inference-time inpainting) adds about 28% per call on pi0.5 (76 → 97 ms, 5 steps, RTX 4090). In exchange it
  removes pauses and resists +100 to +200 ms delays.
- Training-time RTC and VLASH remove the overhead but need fine-tuning.
- The 2026 comparison favours A2C2 residual correction and training-time RTC at long delays.

For contact-rich tactile control, the strongest pattern is slow-fast: a slow chunk planner plus a fast correction
pass at the tactile rate (RDP, ImplicitRDP, TacPAC, DAM-VLA). Tactile WAMs use it only in TacPAC. No tactile WAM uses
RTC inpainting or async chunk blending (none found).

Speculative draft-and-verify exists for diffusion VLAs (Realtime-VLA FLASH, 3.04x). VTAM's floor limits it: any
fresh observation must pass through the 53 ms VAE and WM.

### Cited Findings

**Asynchronous execution and real-time chunking**
- RTC (pi0.5, H=50, Δt=20 ms, n=5 steps) ([full text](https://arxiv.org/html/2506.07339v2)):
  - Inference: RTC 97 ms vs vanilla 76 ms on an RTX 4090 in bf16. The overhead comes from backpropagating through each
    denoising step.
  - Delay d ≈ 6 controller steps over LAN, d ≈ 11 at +100 ms injected, d ≈ 16 at +200 ms.
  - "RTC is completely robust to injected delay". Temporal ensembling triggered protective stops at +100 and +200 ms.
  - BID latency is 2.3x RTC's on pi0.5 (batch 16).
  - Real throughput numbers appear only in a figure.
- Training-time RTC simulates delay in training and conditions on action prefixes, with zero inference overhead. It
  holds parity with inference-time RTC on pi0.6 (box building, espresso) and does better at high delay in sim
  ([2512.05964, abstract](https://arxiv.org/abs/2512.05964)).
- VLASH rolls the state forward with the previous chunk. Reaction latency falls "by up to 11.8x" vs synchronous, and
  completion is 1.5-2.0x faster with action quantisation ([2512.01031v2, abstract](https://arxiv.org/abs/2512.01031)).
  A search snippet of v1 quoted 17.4x; v2 says 11.8x.
- A controlled comparison of IT-RTC, TT-RTC, VLASH and A2C2 (Kinetix plus LIBERO with SmolVLA, d up to 20)
  ([2605.08168, abstract](https://arxiv.org/abs/2605.08168)):
  - A2C2 holds above 90% up to d=8 and leads LIBERO from d=4.
  - IT-RTC "degrades sharply under long chunks (H=30) and high delays".
  - TT-RTC is the most robust training-based method.
- SmolVLA async (queue threshold g=0.7, merged on overlapping steps), real robot sync vs async
  ([full text](https://arxiv.org/html/2506.01844v1)):

  | Metric | Sync | Async |
  |---|---|---|
  | Mean completion time | 13.75 s | 9.70 s ("∼30% faster") |
  | Cubes completed in fixed time | 9 | 19 |
  | Success (pick-place / stack / sort) | 75 / 90 / 70 | 80 / 90 / 50 |

- FASTER shows reaction time follows a uniform distribution set by time-to-first-action and execution horizon
  ([2603.19199, abstract](https://arxiv.org/abs/2603.19199)).
- FutureRTC predicts execution-time observations ([2607.24008, abstract](https://arxiv.org/abs/2607.24008)).
  EagleVLA reports 14.71x control frequency on Jetson Orin ([2607.12659, abstract](https://arxiv.org/abs/2607.12659)).
- VLA-Feedback "retains its final denoising step as a lightweight feedback interface", so each action can be
  corrected with the latest observation. Dynamic sim 27.5 → 85.0%, real 51 → 73%
  ([2609.21022, abstract](https://arxiv.org/abs/2609.21022)).
- DreamZero runs inference concurrently with execution, unquantified, with a target latency below about 200 ms
  ([full text](https://arxiv.org/html/2602.15922v1)).
- Motubrain uses an "RTC-inspired strategy": it freezes the first d = ⌈δ/Δt⌉ actions and soft-blends the overlap
  ([full text](https://arxiv.org/html/2604.27792v5)).

**Tactile slow-fast and asynchronous designs**
- RDP: a slow latent diffusion policy at 1-2 Hz (100 ms) and a fast asymmetric tokenizer at 24 Hz (<1 ms) that decodes
  each action from the latent chunk plus the latest tactile or force frame (RTX 4090)
  ([full text](https://arxiv.org/html/2503.02881v3)).
  - Peeling: DP 0.44, RDP 0.90-0.95.
  - Table V (wiping, perturbation after contact, DP with tactile embedding): chunk 8 scores 0.15; chunk 2 scores 0.10
    with grasp 20%; temporal ensembling τ=0.5 scores 0.00. RDP scores 0.50.
- ImplicitRDP processes asynchronous visual and force tokens with causal attention for "rapid force control at the
  action rate" ([2512.10946, abstract](https://arxiv.org/abs/2512.10946)).
- DAM-VLA keeps per-modality latent buffers refreshed at sensor rates and read continuously by the action head:
  95.2% vs 40.95%, 100 Hz control ([2606.12105, abstract](https://arxiv.org/abs/2606.12105)).
- TacMamba compresses tactile history in 0.45 ms, alongside a pi0.5 planner at about 1 Hz
  ([2603.01700, abstract](https://arxiv.org/abs/2603.01700)).
- TacPAC corrections run asynchronously at about 32.9 Hz. "1.6% of tactile-expert calls" let the robot advance during
  computation, with "no correction-induced jerks" ([full text](https://arxiv.org/html/2609.05266v1)).

**Warm start, noise relaying and speculative sampling**
- Falcon reuses partially denoised actions from history: 2-7x, training-free
  ([2503.00339, abstract](https://arxiv.org/abs/2503.00339)).
- RNR-DP keeps a noise-relaying buffer: +18% on response-sensitive tasks, +6.9% over DDIM
  ([2502.12724, abstract](https://arxiv.org/abs/2502.12724)).
- Streaming Flow Policy starts from a narrow Gaussian around the last action and streams actions during integration
  ([2505.21851, abstract](https://arxiv.org/abs/2505.21851)).
- OFP adds a warm-start mechanism to one-step generation ([2603.12480, abstract](https://arxiv.org/abs/2603.12480)).
- Realtime-VLA FLASH uses a draft model with parallel verification through the main model's action expert.
  Speculative rounds take 7.8 ms vs 58.0 ms full rounds, for a 19.1 ms average (3.04x) on LIBERO
  ([2605.13778, abstract](https://arxiv.org/abs/2605.13778)).
- Draft-and-Target Sampling (video-generation policy): up to 2.1x ([2603.13438, abstract](https://arxiv.org/abs/2603.13438)).

**Chunk length and execution horizon**
- pi0 executes 16 of 50 actions (20 Hz robots) or 25 of 50 (50 Hz robots), open loop within the chunk
  ([full text](https://arxiv.org/html/2410.24164v4)).
- VTAM executes 30 of 54 at 1 Hz; Put Bottle uses 24 ([full text](https://arxiv.org/html/2603.23481v2)).
- TacDyn-WAM executes the first 32 of 50 on Insert Hole and Lift Can, "which we found to give more stable contact".
  No numbers ([full text](https://arxiv.org/html/2610.00638v1)).
- Agile-WAM: H=16, h=8 ([full text](https://arxiv.org/html/2609.20761v2)).
- BID: chunking captures temporal dependencies "at the cost of reduced reactivity"
  ([2408.17355, abstract](https://arxiv.org/abs/2408.17355)).
- DVAC (already run by our lab): pi0.5 LIBERO 94.75 → 98.00%, with 43.0% less replanning
  ([2606.03847, abstract](https://arxiv.org/abs/2606.03847)).
- CA³C commits while futures imagined by an action-conditioned world model agree: up to 71.8% relative fewer failures
  ([2610.07949, abstract](https://arxiv.org/abs/2610.07949)).

### Inferences

**Per-axis catalogue**

Already varied by our lab on video WAMs: replan interval, ACT ensembling, warm start, prefix inpainting, best-of-N,
DVAC.

| Axis | Primary evidence | Tactile precedent | Applying it to VTAM | Expected effect (est.) | Cheapest test | Contact-rich risk |
|---|---|---|---|---|---|---|
| Async execution, no blending | SmolVLA ~30% faster completion, sorting 70→50 | None for tactile WAMs | VTAM runs at 1 Hz executing 30 actions (about 1 s at 30 Hz). A 242 ms call is about 7 control steps (est. d≈7) and fits inside the window | Removes the stall; no per-call saving | UniVTAC closed loop, sync vs async, timing logged | Stale tactile: contact onset during the ~240 ms in flight is unseen |
| Inference-time RTC (guided inpainting) | +21 ms on pi0.5 (76→97); robust to +200 ms | None | Needs backprop through the 28-layer expert each step | Per call perhaps +25-50% (est.), but stalls hidden | Our lab tried prefix inpainting; RTC-style soft masking is the delta | IT-RTC degrades at long H (H=30), and VTAM's H is 54 |
| Training-time RTC or VLASH | Zero overhead; VLASH reaction up to 11.8x | None | Stage-2 fine-tune with simulated delay prefixes (TT-RTC) or rolled-forward state (VLASH). VTAM already has a history-state token | Same as async, no overhead | Fine-tune on one task, then UniVTAC | Rolled-forward state ignores contact reaction forces |
| Fast tactile correction within a chunk (slow-fast) | RDP 24 Hz <1 ms; TacPAC 30.4 ms; DAM-VLA 100 Hz | RDP, ImplicitRDP, TacPAC, DAM-VLA | Add a correction head on the cached buffer, or re-run only the last Euler step with fresh tactile (VLA-Feedback style) | Full arm: re-run VAE (tactile view) + WM + 1 step ≈ 55-70 ms. Latefuse arm (tactile goes straight to KV): tactile VAE + 1 step ≈ 25-35 ms. Both well below a 242 ms call | Last-step refresh on the latefuse arm is training-free; test open loop first, then UniVTAC | Low; this is the contact-rich use case |
| Warm start from the previous chunk | Falcon 2-7x; Streaming Flow; OFP | None | Our lab already did 2 or 4 of 10 steps. VTAM's 24-action overlap (54 − 30) is the warm-start region | 4 of 10 steps ≈ 1.9x | Done on video WAMs; repeat on VTAM with the D-002 harness | Wrong warm start at contact transitions biases toward the pre-contact plan |
| Speculative draft plus verification | FLASH 7.8 vs 58.0 ms rounds, 3.04x | None | Verification needs fresh WM features (53 ms floor), so each accepted round still costs ≥ 53 + ~19 ms | At most about 3.4x, same ceiling as 1-step | Not cheap; low priority | Fallback logic must catch contact-phase drafts |
| Execution horizon and chunk length | pi0 16-25 of 50; TacDyn 32 of 50; RDP chunk 8 > 2 | TacDyn-WAM, RDP | Horizon changes calls per second, not per-call cost. At 242 ms VTAM can replan up to about 4 Hz | n/a | UniVTAC sweep of executed actions {15, 30, 54} | Long open-loop execution is blind to slip; very short chunks plus ensembling hurt (RDP Table V) |
| WM-imagined commitment (CA³C) | Up to 71.8% relative fewer failures | None | VTAM predicts future camera and GelSight latents, so it could gate the horizon on agreement of future tactile latents | Fewer calls, if gating cuts replans | Needs multiple samples per call (cost ×N) | Untested for touch |

**Additional inferences**
- VTAM's chunk (54) is long and its call is slow relative to tactile dynamics. That makes the slow-fast correction
  family a better fit than RTC-style blending for contact-rich tasks.
  - The latefuse arm already routes tactile from the VAE straight to the expert's KV. So a last-step tactile refresh
    needs no WM re-run there.
  - However, VTAM reports that latefuse-like feeding "fails on every tested task" when tactile world modelling is
    bypassed ([VTAM](https://arxiv.org/html/2603.23481v2)). The full arm would need the WM re-run.
- RDP Table V is the only contact-rich, real-robot evidence I found that varies chunk size and temporal ensembling.
  Both shorter chunks and ensembling hurt there. That matches RTC's finding that temporal ensembling is the weakest
  option.

### Gaps
- No tactile WAM reports RTC, TT-RTC, VLASH or A2C2. No paper measures how asynchronous staleness interacts with
  tactile-onset events.
- TacPAC does not compare correction against replanning more often at equal compute.
- RTC's real-world success and throughput numbers appear only in figures, not text. A2C2's own paper was not located
  or read (seen only via 2605.08168).
- AT-VLA (CVPR 2026, high-frequency tactile into the action expert) was seen only as a CVF search result. Its arXiv
  ID and claims are not verified.
- Several items are abstract-only: Falcon, RNR-DP, Streaming Flow Policy, FLASH, Draft-and-Target, CA³C, VLASH,
  TT-RTC, FutureRTC, EagleVLA, VLA-Feedback, ImplicitRDP, DAM-VLA, TacMamba.

## Q4. Which axes the named WAMs and VLAs tried (IDs and claims verified)

### Takeaway
All IDs resolve on arXiv.

One ID conflict needs a decision. There are two different "Faster-WAM" papers:
- [2608.02365](https://arxiv.org/abs/2608.02365) is "Do World Action Models Need Deep Action Modules?" It is the
  one-layer action expert paper, and it is the ID in this brief.
- [2608.04404](https://arxiv.org/abs/2608.04404) is "Efficient Inference-Time Future Conditioning". It is the ID
  listed in [RESEARCH_BRIEF.md](/Users/praneethsamineni/Documents/GitHub/contact-aware-robot-learning/RESEARCH_BRIEF.md).

Across these models, the levers used are:
- Skipping or shortening video denoising: Fast-WAM, Faster-WAM, Efficient-WAM, TAPESTRY, DreamZero-Flash.
- Caching context once per chunk: nearly all of them.
- Step distillation: Flash-WAM and DreamZero-Flash.
- Step caching: DreamZero, Motubrain, Dream-Tac.
- Async execution: DreamZero, Motubrain, pi0.5 through RTC.

Only Efficient-WAM and Flash-WAM report action-step ablations with success numbers. Only Faster-WAM (2608.02365)
attacks expert depth.

### Cited Findings

**Fast-WAM** [2603.16666](https://arxiv.org/html/2603.16666v2), full text
- Skips future video at test time. The video backbone runs once.
- 1B action expert (d_a=1024, MoT).
- "10 denoising steps with classifier-free guidance (CFG) scale set to 1.0".
- 190 ms on an RTX 5090D. h=32.
- No caching, distillation, async or step ablation.

**Faster-WAM (deep action modules)** [2608.02365](https://arxiv.org/html/2608.02365v2), full text
- Single-layer action DiT with Lite KV-Fusion, prefilled once per chunk. 10 steps; chunk 32.
- 52.0 ms vs Fast-WAM 196.0 ms vs pi0.5 67.7 ms (LIBERO).
- Real robot: 81.3% at 129 ms vs Fast-WAM 80.0% at 502 ms.
- No step or depth ablation.

**Faster-WAM (future conditioning)** [2608.04404](https://arxiv.org/html/2608.04404v1), full text
- Video expert runs once at τv=1, with Interval KV-Fusion (M=8 stages). 10 action steps.
- L20 latency: Fast-WAM 320.97 ms, Faster-WAM 252.95 ms, Joint-WAM 559.84 ms.
- Video-steps ablation 1→10: 73.57 → 68.33.
- Action steps not ablated.

**Efficient-WAM** [2606.10040](https://arxiv.org/html/2606.10040v3), full text
- Asymmetric video and action steps; deployment uses 2 video and 10 action steps.
- KV cache for action-only steps.
- 98 ms per 16-action chunk on an RTX 4090.
- Step ablation in Q1.
- Async and quantisation not mentioned.

**Flash-WAM** [2606.05254](https://arxiv.org/html/2606.05254v2), full text
- Modality-aware consistency distillation of LingBot-VA to 1 video and 1-2 action steps.
- 8.1 s → 347 ms on an L40S.
- The paper does not label its evaluations closed or open loop. They are simulator rollouts and real G1 trials.

**DreamZero** [2602.15922](https://arxiv.org/html/2602.15922v1), full text
- Levers: CFG parallelism (−47% per step), DiT caching (16→4 effective steps), async execution, torch.compile plus
  CUDA Graphs, kernels, NVFP4, and DreamZero-Flash (4→1 step).
- Cumulative 38x on GB200; 7 Hz on 2 GB200s.
- H=48 at 30 Hz.

**TAPESTRY** [2610.36823](https://arxiv.org/html/2610.36823v1), full text
- No separate action expert: actions are single-patch tokens in the video DiT.
- One DDIM step through zero terminal SNR.
- 84 ms per chunk on an RTX 5090, H=16.
- Part of the appendix was truncated in my read, so any step-count success table there was not seen.

**pi0** [2410.24164](https://arxiv.org/html/2410.24164v4), full text
- 10 flow steps, prefix KV reuse. 73 ms on an RTX 4090.
- Execution horizon 16 or 25 of H=50.

**pi0.5** [2504.16054](https://arxiv.org/abs/2504.16054), title verified only
- 10 Euler steps, per [IMLE-VLA](https://arxiv.org/abs/2609.10915) and [SnapFlow](https://arxiv.org/html/2604.05656v2).
- RTC used pi0.5 at n=5 (76 ms on an RTX 4090) ([RTC](https://arxiv.org/html/2506.07339v2)).
- One-step results come from third parties (SnapFlow, Let It Be Simple, IMLE-VLA).

**GR00T N1** [2503.14734](https://arxiv.org/html/2503.14734v2), full text
- K=4 flow steps, H=16, 63.9 ms on an L40.
- The paper implies VLM features are fixed across steps but does not state that they are cached.

**Motubrain** [2604.27792](https://arxiv.org/html/2604.27792v5), full text (vision WAM, not on the list)
- The full stack in Q2 and Q3, reported as cumulative latency.

**Tactile WAMs**
- VTAM [2603.23481](https://arxiv.org/html/2603.23481v2): single WM pass, cached per-layer features, 10 steps in the
  benchmark and 5 on the real robot, compiled 145 ms.
- Dream-Tac [2606.08737](https://arxiv.org/html/2606.08737v1): step cache, 1.8x.
- TacPAC [2609.05266](https://arxiv.org/html/2609.05266v1): async tactile correction on a cached plan.
- N0-TWAM [2607.23783](https://arxiv.org/html/2607.23783v1): KV reuse in the action loop with a slim action expert
  (1.13B, width 1024, 30 layers). No latency reported.
- VT-WAM [2607.02503](https://arxiv.org/html/2607.02503v1): skips future visual tokens, 10 steps, no latency
  reported.
- TacDyn-WAM [2610.00638](https://arxiv.org/html/2610.00638v1): one-pass tactile prediction, 484 ms per chunk.
- Agile-WAM [2609.20761](https://arxiv.org/html/2609.20761v2): 6 Euler steps, about 10-12 ms.
- DexTacWAM [2609.24976](https://arxiv.org/abs/2609.24976), abstract: compressor, 1.29x inference.
- Tactile-WAM [2606.26663](https://arxiv.org/abs/2606.26663), abstract: no speed claims.

### Inferences
- **Nearest neighbours for VTAM.** For the sampler questions, the closest models are Faster-WAM (2608.02365) and
  Fast-WAM. Both have a once-computed world model and an expert-dominated, 10-step flow call, like VTAM. Our lab's
  Fast-WAM results on the step, warm-start and inpainting axes should transfer directionally. That is an inference;
  VTAM's chunk is longer (54 vs 32) and its output is touch-supervised (flow-force proxy).
- **Ranking of untried axes for VTAM, by speed gained per unit cost (est.):**

  | Rank | Axis | Cost | Expected gain |
  |---|---|---|---|
  | 1 | CUDA graphs or compile, plus K/V precompute | Exact, minutes | Perhaps 2-3x |
  | 2 | Non-uniform 2-step schedule | Training-free, open-loop minutes | 2.7x if within noise |
  | 3 | Closed-loop UniVTAC check of 1/2/3 steps | Needs the UniVTAC setup the report already plans | Settles whether D-002's open-loop drift matters |
  | 4 | Noise-biased fine-tune or SnapFlow self-distillation to 1 NFE | Hours of single-GPU training per task | 3.4x |
  | 5 | Last-step or correction-head tactile refresh | Training-free variant exists for the latefuse arm | A contact-rich fit; reacts faster rather than computing less |
  | 6 | Shallow expert (Faster-WAM style) | Full stage-2 retrain | Up to 4x; combined with few steps, reaches the 53 ms floor |

- **Once the action side is optimised, VAE and WM dominate.** The 53 ms floor (VAE 18 ms, WM 35 ms eager) becomes the
  bottleneck. VTAM's compiled L40S figure suggests compiling the WM also pays.

### Gaps
- The pi0.5 paper was not read directly; its step count comes from third-party papers.
- TAPESTRY's appendix (G.5), DreamZero's last ~47k characters, and Faster-WAM (2608.02365) appendices C-E were
  truncated in my reads. Step ablations there, if any, are unverified.
- None of these papers runs a closed-loop contact-rich test of reduced action steps with tactile inputs. Efficient-WAM
  and Flash-WAM are vision-only, tested on RoboTwin, LIBERO and G1.
