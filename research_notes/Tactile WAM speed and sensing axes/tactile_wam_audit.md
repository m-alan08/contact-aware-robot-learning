# Tactile WAM speed and sensing axes: per-paper audit and efficiency coverage matrix

Checked on 2026-11-28. Every arXiv ID and title below was checked against the arXiv abstract page. The version used is the latest one served on that date (noted per paper).

**How each paper was read.**
- **Full text:** the arXiv HTML of the latest version, read end to end including appendices. This applies to every paper unless marked otherwise.
- **PDF:** ForeTac (2610.18118) has no HTML version and was read from the PDF.
- **Abstract only:** the auxiliary-tactile-dynamics DP (2611.02677).
- **Search snippet only:** non-tactile WAM efficiency papers. They are marked where cited.
- Load-bearing numbers (latencies, UniVTAC results, release status) were re-checked by grep against the downloaded text. Code and checkpoint status comes from the GitHub API and the Hugging Face API on 2026-11-28.

**Matrix legend.**
- **S** = the axis is varied and a latency or throughput number is reported.
- **A** = the axis is varied, but only accuracy or quality is reported (no timing).
- **D** = present as a fixed design choice, never varied.
- **·** = not mentioned.
- **fig** = the numbers exist only in a figure, not in the text.

**Axes.**
- a: denoising steps or distillation.
- b: caching (step cache, KV or feature cache, or reuse across replans).
- c: token pruning or merging.
- d: tactile frame rate or resolution.
- e: memory or history length.
- f: early exit or layer skipping.
- g: asynchronous or dual-rate touch vs vision.
- h: reflex or low-level tactile controller.
- i: quantization.
- j: dropping tactile prediction at inference.
- Two extra columns were added because papers vary them: **k** = dropping future-video generation at inference; **l** = compilation or runtime (torch.compile, CUDA Graph, TensorRT).

## Which efficiency axes has at least one tactile WAM varied, and which has none?

### Takeaway
Among tactile WAMs proper (models that jointly predict future observations and actions), speed has been measured on five axes, each by a single paper:
- step caching (Dream-Tac)
- tactile token merging (DexTacWAM)
- a cached fast tactile pass running asynchronously (TacPAC)
- dropping video generation at inference (OmniVTA)
- compilation (VTAM)

Agile-WAM shows a sixth route, a small from-scratch backbone (about 10 ms per chunk), but only as a cross-method comparison. Its vision vs touch "multi-horizon" design concerns training targets only, and its ablation reports accuracy, in a figure.

No tactile WAM varies any of the following with a speed result:
- step distillation
- visual token pruning
- tactile frame rate or resolution
- early exit or layer skipping
- quantization
- dropping tactile prediction at inference only

The one measured speed result for training-only tactile prediction comes from a policy, not a WAM: SimpleTouch, at 0.623 s vs 1.020 s per chunk.

### Cited Findings

#### Coverage matrix

Group 1: tactile WAMs. These jointly predict future observations (video and/or touch) and actions.

| Paper | a steps | b cache | c tokens | d tac rate/res | e history | f exit | g dual-rate | h reflex | i quant | j drop tac pred | k drop video | l compile |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VTAM 2603.23481 | D | D | · | D | D | · | · | · | · | D | D | **S** |
| Dream-Tac 2606.08737 | **S** (fig sweep) | **S** | · | D | · | · | · | · | · | · | · | · |
| VT-WAM 2607.02503 | D | D | · | D | A | · | · | · | · | · | D | · |
| DexTacWAM 2609.24976 | D | · | **S** | D | D | · | · | · | · | D | D | · |
| TacDyn-WAM 2610.00638 | D | D | D | D | A | · | D | · | · | D/A | D | · |
| Tactile-WAM 2606.26663 | · | · | · | D | D | · | · | · | · | · | · | · |
| TacWAM 2607.28391 | D | · | · | D | A | · | D | · | · | D/A | · | · |
| ME-Dex 1.0 2609.21449 | · | · | · | · | D | · | · | · | · | · | · | · |
| N0-TWAM 2607.23783 | D | D | · | D | D | · | D | A | D | A | · | · |
| HiTac-WAM 2608.19574 | · | D | · | D | D | · | · | · | · | · | · | · |
| TacPAC 2609.05266 | D | **S** | · | D | D | · | **S** | **S** | · | · | · | · |
| OmniVTA 2603.19201 (cascade: world model + policy) | · | · | D | D | D | · | D | A | · | A | **S** | · |
| Agile-WAM 2609.20761 (no video backbone; ResNet-18 + MLP flow) | D | · | · | D | · | · | A fig (prediction horizons only) | · | · | D | · | · |
| TF²-Steering 2611.01483 (LTX-Video WAM + tactile world model steering) | D | A (with g) | · | D | · | · | A | D | · | A | · | · |
| FAWAM 2606.08555 (force/torque only) | · | · | · | D | D | · | D | A | · | · | · | · |

Group 2: tactile world models with no action output. They are used for planning, evaluation, subgoals or data.

| Paper | a | b | c | d | e | f | g | h | i | j | k | l |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Visuo-Tactile World Models 2602.06001 | · | · | · | D | D | · | D | · | · | D | · | · |
| TouchWorld 2607.07287 (world model as subgoal generator + policy) | · | D | · | · | A | · | D | A fig | · | A fig | · | · |
| Physical Canvas 2610.28613 | D | · | · | D | D | · | · | · | · | · | · | · |
| Dexterous Tactile World Model 2609.34286 | D | · | · | A | D | · | · | · | · | A (input off) | · | · |
| FeelWorld 2607.24267 | D | · | · | D | D | · | · | · | · | · | · | · |
| ViTacWorld 2607.22530 | · | · | · | D | D | · | · | · | · | · | · | · |
| ACTS 2610.24285 | D | · | · | D | D | · | · | · | · | · | · | · |
| DexTouch-WM 2609.20649 | · | · | · | D | D | · | D | · | · | · | · | · |
| TacForeSight 2606.11184 (tactile-latent world model + policy) | · | · | · | D | D | · | D | · | · | A | · | · |
| HapticWorld 2609.31924 (joint torque) | D | · | · | D | D | · | · | · | · | · | · | · |

Group 3: tactile policies that use tactile prediction or steering, plus platforms.

| Paper | a | b | c | d | e | f | g | h | i | j | k | l |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SimpleTouch 2610.02784 (policy) | D | D | A | A | D | · | · | · | · | **S** | · | · |
| T-WLA 2610.28814 (policy) | A | D | · | A | A | · | **S** (cross-method) | A | D | D/A | · | D |
| T-Rex 2606.17055 (policy) | A fig | D | · | D | A | · | A | A | · | · | · | · |
| TacMind-0 2611.00455 (policy + tactile latent world model) | **S** (refine rounds) | **S** | · | · | A | · | · | · | · | A | · | **S** |
| ViTaL 2606.14981 (steering) | D | D | · | D | D | · | D | · | · | **S** (fig) | · | · |
| ForeTac-VLA 2609.20980 (policy) | · | · | · | D | D | · | · | · | · | · | · | · |
| ForeTac 2610.18118 (gradient steering of DP/π0.5; PDF) | D | · | · | · | · | · | · | · | · | **S** (adding tactile foresight) | · | · |
| Disentangling VT foresight 2608.00547 (ACT with oracle futures) | · | · | D | · | D | · | · | · | · | A | · | · |
| Aux-tactile-dynamics DP 2611.02677 (abstract only) | · | · | · | · | D | · | · | · | · | D | · | · |
| UniVTAC 2602.10093 (platform; ACT + encoder) | · | · | · | D | D | · | · | D (data collection only) | · | D | · | · |
| OpenViTac 2610.10384 (platform; OpenVTLA policy) | · | · | · | · | A | · | · | · | · | · | · | · |
| FELT 2607.20683 (vision-to-touch generator) | D | · | · | D | D | · | · | · | · | A (sensor replaced) | · | · |

#### Per-paper audit: group 1, tactile WAMs

**VTAM: Efficient Visuo-Tactile World-Action Models for Contact-Rich Manipulation without Tactile Pretraining (2603.23481v2), full text** ([arXiv HTML](https://arxiv.org/html/2603.23481v2))
- **Architecture.** Genie Envisioner GE-base on an LTX-Video backbone, flow matching, 28 blocks. Table 8 lists 7.29B params. A 28-layer action expert attends to backbone features.
- **Touch input.** Tactile frames (GelSight Mini, Xense Photon, or simulated GelSight on UniVTAC) "enter the pretrained video DiT as an additional view" through the shared frozen video VAE.
- **Touch prediction.** Stage I predicts future tactile latents. Stage II adds a 3-D flow-force proxy target. "At deployment, iterative video denoising is not run; it serves only as a self-supervised training objective."
- **Latency.** Table 8, on one NVIDIA L40S (BF16, batch 1), per 54-step chunk on UniVTAC observations: 588 ms eager, 145 ms compiled. This is one backbone pass plus 10 Euler steps of the action expert. On the real robot, 5 Euler steps take 141 ms (GPU not stated). Evaluation uses "1 Hz policy inference", which "sets the tactile feedback rate to 1 Hz".
- **Speed comparisons.** Cross-method only (Table 8, eager/compiled ms):
  - LingBot-VA 9,380/10,404
  - Fast-WAM 548/127
  - Tactile-VLA 364/230
  - FTP-1 345/187
  - N0-VTLA 335/225
  - N0-TWAM 3,393/5,136
  - No internal ablation of steps, cache or video.
- **Touch ablations.**
  - Feeding frozen-VAE tactile features directly to the action expert gives 0/0/0 on Chip/Wipe/Hanoi.
  - Dropping the flow-force proxy gives 10/10/55 vs 90/95/75 for full VTAM.
  - Removing Stage I lowers the UniVTAC 8-task average from 83.4% to 65.8%.
  - The vision-only counterpart GE-Act scores a 0.8% real-robot average vs 90.0%.
  - Tactile rate, resolution and loss weight are not varied.
- **Benchmarks.** UniVTAC, 8 tasks, "100 seeds per task with the official 300-step budget", with rollouts in the simulator. Real robot: 4 tasks on xArm6 and Flexiv.
- **What "efficient" means.** Inference ("without video generation at inference") and data. It does not mean training compute.

**Dream-Tac: A Unified Tactile World Action Model (2606.08737v1), full text** ([arXiv HTML](https://arxiv.org/html/2606.08737v1))
- **Architecture.** Cosmos-Predict2-2B Video2World. States and actions are inserted as latent-frame tokens and jointly denoised with future video and future tactile latents. Contact-Aware Self-Attention bias with gate g_t computed from tactile frame differences.
- **Touch input.** Two Xense Photon sensors, encoded by the Wan VAE, at 30 Hz.
- **Latency.**
  - "with 10 denoising steps, our method runs at only 5Hz on an A800 GPU".
  - Separately, "reducing inference latency from 1109 ms to 619 ms" with diffusion-step caching on Peel Cucumber (GPU not stated).
  - These two figures are not reconciled in the paper: 5 Hz is about 200 ms.
- **Speed ablations.**
  - Step cache (full compute only at steps 1 and 3 of 10): 85% → 85% success, 1109 → 619 ms, i.e. 1.8×.
  - A step-count sweep exists only in Fig. 5 (right).
  - FlashBias-style kernel speeds up training (97 → 29 ms/iter on H200; training only).
- **Touch ablations.** Six-task average: visual WAM 51.7%, visuo-tactile WAM 74.2%, plus CASA bias 83.3%.
- **Benchmarks.** Real Franka only, 6 tasks × 20 trials. No UniVTAC.

**VT-WAM: Visual-Tactile World Action Model (2607.02503v1), full text** ([arXiv HTML](https://arxiv.org/html/2607.02503v1))
- **Architecture.** Wan2.2-5B video expert plus 1B-scale tactile and action experts, Mixture-of-Transformers, flow matching.
- **Touch input.** Two Xense sensors give 35×20 3-D deformation fields at 30 Hz, encoded by a tactile VAE.
- **Touch prediction.** Future deformation fields, needed at inference. "During inference, future visual tokens are removed" (this is the "visual-cache inference mode").
- **Latency.** Not reported. The model runs "on a remote NVIDIA A100 inference server and uses 10 denoising steps".
- **Speed ablations.** None. The text says symmetric fusion "increases the computational cost", without numbers.
- **Touch ablations** (Table III, Wipe Vase/Insert Tube):
  - Fast-WAM (vision only) 55/25
  - symmetric attention 65/40
  - action reads only the first tactile frame 40/30
  - asymmetric with the full tactile sequence 70/50
  - full model 85/55
- **Benchmarks.** Real xArm7 only, 6 tasks × 20 trials, average 71.67%. No UniVTAC.

**DexTacWAM: A Visuo-Tactile World-Action Model for Dexterous Manipulation (2609.24976v1), full text** ([arXiv HTML](https://arxiv.org/html/2609.24976v1))
- **Architecture.** 2B world-model backbone plus a 160M action expert, LTX VAE, flow matching. Same lead author and recipe as VTAM.
- **Touch input.** Ten Sharpa fingertip marker images pass through the frozen LTX VAE. A finger- and pose-aware compressor maps them to two hand-level latents (6×8×128), appended along the view axis.
- **Touch prediction.** Future tactile latents plus per-finger force. Inference is "a single world-model forward pass, without requiring fully denoised future visual or tactile observations". "Force enters only during training."
- **Latency.** On one RTX 4090, end-to-end latency per chunk drops from 363.0 to 281.6 ms. A chunk takes 1.8 s to execute.
- **Speed ablation.** Tactile token merging: views 11 → 3, tokens 3168 → 864. This gives 1.29× faster inference and 2.26× faster training (3.87 → 1.71 s/iter) while keeping 89.4% of contact recall.
- **Touch ablations.** Removing tactile world modeling (condition the expert directly on tactile features) drops the 4-task average from 74.7 to 26.6. The vision-only GE baseline averages 27.3.
- **Benchmarks.** Real 22-DoF bimanual robot only, 6 tasks × 20 trials, closed loop. No UniVTAC.

**TacDyn-WAM: Learning Implicit Tactile Dynamics in a Heterogeneous Visuo-Tactile WAM (2610.00638v1), full text** ([arXiv HTML](https://arxiv.org/html/2610.00638v1))
- **Architecture.** InternVLA-A1 3B (a Qwen3-VL-2B understanding expert plus visual and action experts) plus a 0.4B tactile dynamics expert, about 3.6B total.
- **Prediction formulation.** Actions use flow matching. The visual future is a single regressed Cosmos latent. The tactile future is predicted as representations at h ∈ {5, 15, 25} "in a single forward pass" with no iterative denoising.
- **Touch input.** GelSight Mini (UniVTAC) or Xense. Four-frame tactile clips go through a frozen TacRep encoder (V-JEPA 2.1 init, 32 tokens per sensor) plus AnyTouch2 (10 tokens).
- **Latency.** Table 4 ("one A100 GPU with batch size 1"): 484 ms per 50-action chunk, 9.7 ms per action. The prefix, memory, visual block and tactile block are computed once and reused across the 10 action denoising steps. LingBot-VA takes 2,211 ms naive and 1,338 ms optimized for a 40-action chunk.
- **Touch ablations** (UniVTAC 8-task average):
  - full model 81.5
  - without the tactile world model 67.9
  - without tactile memory 71.3
  - TacRep replaced by the Cosmos VAE 62.0
  - TacRep replaced by DINOv2 74.0
  - The tactile readouts are training-only. The tactile expert still runs at test time.
- **Benchmarks.** UniVTAC, 8 tasks × 100 rollouts, closed loop. Real Franka, 5 tasks × 20.

**Tactile-WAM: Touch-Aware World Action Model with Tactile Asymmetric Attention (2606.26663v3), full text** ([arXiv HTML](https://arxiv.org/html/2606.26663v3))
- **Architecture.** Wan2.2-TI2V-5B jointly predicts future visual latents, tactile latents and 24-step action chunks. A VideoClean mask blocks video→tactile attention.
- **Latency.** Inference steps, latency, Hz and GPU are all not reported.
- **Touch ablations** (ManiFeel):
  - DreamZero (vision only) 15.6%
  - naive visuo-tactile WAM 15.1%
  - plus VideoClean 28.4%
  - full model 32.7%
- **Benchmarks.** UniVTAC 8 tasks × 20 trials (Tactile-WAM 30.0% vs π0.5 43.1%). ManiFeel 9 tasks × 50. Real robot 120 trials.

**TacWAM: Anchor-Guided WAM with Mechanics-Aware Tactile Prediction (2607.28391v2), full text** ([arXiv HTML](https://arxiv.org/html/2607.28391v2))
- **Architecture.** Tri-modal Mixture-of-Transformers initialized from Wan2.2-TI2V-5B, 20 flow-matching steps, H=32. Tactile futures are aligned to the action horizon; the action–video frequency ratio is 4.
- **Touch prediction.** "Action tokens cannot read future visual or tactile prediction tokens."
- **Latency.** Not reported (A800 GPU).
- **Touch ablations** (Chip + Wiping average):
  - full model 82.5
  - without tactile history 55.0
  - plus action→predicted-touch attention 37.5
  - plus visual→touch attention 7.5
- **Benchmarks.** Real robot only, 4 tasks × 20 trials. No UniVTAC.

**ME-Dex 1.0: Bringing Heterogeneous Tactile Sensing into World Action Modeling (2609.21449v2), full text** ([arXiv HTML](https://arxiv.org/html/2609.21449v2))
- **Architecture.** Mixture-of-Transformers with Video (Wan2.2-5B), Tactile and Action experts, flow matching. An "H-Bridge" restricts cross-modal attention to intermediate layers.
- **Touch input.** Force grids are mapped onto a canonical hand and passed through a unified tactile autoencoder.
- **Touch prediction.** Future tactile states, predicted at inference.
- **Latency.** Not reported.
- **Touch ablations** (RoboTwin Clean/Random):
  - no touch 88.74/86.90
  - full model 91.56/91.92
  - zero tactile input 91.70/91.74 ("limited sensitivity to current tactile input")
- **Benchmarks.** RoboTwin, DexJoCo and ManiFeel in simulation, closed loop. Real robot qualitative only. Single training seed.

**N0-TWAM: Scaling Tactile-Native World-Action Model (2607.23783v1), full text** ([arXiv HTML](https://arxiv.org/html/2607.23783v1))
- **Architecture.**
  - Three-expert Mixture-of-Transformers on Wan2.2-TI2V-5B: video 5.00B, action 1.13B, tactile 1.03B, total 7.16B.
  - Flow matching, autoregressive over chunks.
  - Tactile is "VAE-encoded … so touch enters the backbone as ordinary latent tokens". There is also an observed-touch force-map path cross-attended into the action stream.
- **Efficiency features** (all described, none measured):
  - "The action branch can therefore adopt a shorter denoising schedule"
  - "we cache these keys and values", plus a rolling history cache and an asynchronous pipeline
  - observed-touch conditioning "can be refreshed at sensor rate between chunk-level re-predictions"
  - FP8, or NVFP4 on Blackwell-class GPUs
  - "The additional computational cost introduced by the tactile modality is negligible"
- **Latency.** Not reported in the paper. VTAM measured it at 3,393 ms eager and 5,136 ms compiled per chunk on an L40S, listing 13.59B params ([VTAM Table 8](https://arxiv.org/html/2603.23481v2)).
- **Touch ablations** (UniVTAC/NeoSim):
  - full model 84.5/49.4
  - predicted touch zeroed during training ("we zero the predicted tactile latent before it is noised") 71.8/41.1
  - observed-touch path removed 70.5/29.6
- **Benchmarks.** UniVTAC 8 tasks × 100 trials, closed loop, average 84.5. NeoSim (in-house) 12 tasks. Real robot 8 tasks × 20.

**HiTac-WAM: A Hierarchical Tactile World Action Model (2608.19574v1), full text** ([arXiv HTML](https://arxiv.org/html/2608.19574v1))
- **Architecture.** DreamZero plus a tactile branch with deterministic heads for contact, 3-D deformation and slip over 24 steps. It ranks K=4 candidate chunks in one batched evaluation.
- **Latency.** Not reported.
- **Results.** Closed loop, real robot only, 3 tasks × 30 trials: DreamZero 31.1, reactive tactile 40.0, selection 61.1, full model 72.2.
- **Note.** The tactile branch raises video LPIPS by 1.4% and action MAE by 0.9%.

**TacPAC: Tactile Prediction and Real-Time Action Correction in WAMs (2609.05266v1), full text** ([arXiv HTML](https://arxiv.org/html/2609.05266v1))
- **Architecture.** Video, action and tactile experts in a Mixture-of-Transformers (30 layers; widths 3072/1024/1024), flow matching, H=48.
- **Touch input.** InTac S1 images tiled as extra 128×128 views.
- **Correction mechanism.** One clean pass fills a KV cache of predicted tactile and action tokens. A tactile expert then reads each live tactile frame as queries and outputs delta actions.
- **Latency** (Table 2):
  - chunk generation (10 flow steps) 628.6 ms / 1.59 Hz
  - cache prefill 62.6 ms / 15.97 Hz
  - tactile correction 30.4 ms / 32.90 Hz, "20.7× cheaper than regenerating the chunk"
  - Commands run at 30 Hz. "In only 1.6% of tactile-expert calls does the robot advance by one or more control steps" during a correction. GPU not reported.
- **Touch ablations** (5-task average):
  - vision only 22
  - prediction only, no tactile expert 37
  - no tactile prediction 33
  - no tactile cache 47
  - full model 64
- **Benchmarks.** Real Flexiv only, 5 tasks × 20 trials. No UniVTAC.

**OmniVTA: Visuo-Tactile World Modeling for Contact-Rich Robotic Manipulation (2603.19201v3), full text** ([arXiv HTML](https://arxiv.org/html/2603.19201v3))
- **Architecture.** 600.52M total: TactileVAE 1.96M, two-branch diffusion world model 271.57M, CNN diffusion fusion policy 326.89M, reflexive controller (RLTC) 0.10M.
- **Touch input.** Xense 35×20 marker displacement at 60 Hz; vision at 15 Hz.
- **Inference design.** "the world model predicts future tactile signals without generating visual observations during inference". The RLTC "outputs fine-grained corrective actions at 60 Hz".
- **Latency** (Table X, RTX 4090D): slow policy 230 ms; slow policy with visual generation 480 ms; fast policy 3.5 ms. Chunks of 6 actions at 15 FPS, interpolated to 60 Hz.
- **Speed ablation.** Visual generation off vs on: 230 vs 480 ms, average success 0.53 vs 0.54.
- **Touch ablations.**
  - Prediction length 0/2/4/6: average 0.09/0.33/0.38/0.40.
  - Reflexive controller off → on in the perturbation setting: Wipe 0.25→0.60, Peel 0.20→0.63, Cut 0.20→0.60, Assembly 0.20→0.40.
- **Benchmarks.** Real robot only, closed loop. No UniVTAC.

**Agile-WAM: An Agile Tactile World Action Model for Contact-Rich Robot Control (2609.20761v2), full text** ([arXiv HTML](https://arxiv.org/html/2609.20761v2))
- **Architecture.** No video backbone: "a vision-tactile-to-action flow-matching backbone trained from scratch". Parts: ResNet-18 visual and tactile encoders, an MLP action autoencoder, and an MLP velocity field.
- **Flow formulation.** The flow starts from the fused observation latent (VITA-style) and generates action plus future visual and tactile latents. Inference uses "an explicit Euler solver with 6 steps".
- **Touch input.** 10×14 TacFF in ManiFeel; 32×32 piezoresistive at 30 Hz on the real robot. Current frame only.
- **Touch prediction.** "tactile prediction focuses on the next future frame, i.e., h_tac=1, while visual prediction uses a longer temporal offset h_vis=h". The future latents are generated at test time, but only actions are decoded.
- **Latency.** Table III ("single NVIDIA RTX 4090 in FP32 with a batch size of 1", H=16):

  | Method | Latency (ms) | Rate (Hz) |
  |---|---|---|
  | Agile-WAM | 10.35 ± 0.14 | 96.62 |
  | VITA | 9.71 | — |
  | VITA-VT | 10.52 | — |
  | DP | 408.59 | — |
  | DP-VT | 420.34 | — |
  | TAAM | 636.34 | — |

  - TAAM is Tactile-WAM's attention re-implemented inside a ManiFeel diffusion policy, not the Wan-based model.
  - The abstract's "11.9 ms" gives no hardware and does not match Table III.
- **Ablations.** "using the same prediction horizon for vision and tactile consistently degrades performance" (Fig. 5c, figure-only numbers). No ablation of steps, cache or rate.
- **Benchmarks.** ManiFeel, 9 tasks × 50 rollouts, closed loop. Its reported success is the best checkpoint during training, averaged over 3 seeds. Real Flexiv, 5 tasks × 20. No UniVTAC.

**TF²-Steering: Action Refinement with Tactile Forecasts and Feedback via Velocity-Field Steering (2611.01483v1), full text** ([arXiv HTML](https://arxiv.org/html/2611.01483v1))
- **Architecture.** An LTX-Video world-action model (Q-Former compression plus a flow-matching action expert), and a separate tactile world model of about 500M params on LTX-Video.
  - Both world models "perform inference with a single forward pass".
  - A tactile expert adds Δv to the base action velocity field.
- **Touch prediction.** At inference the model uses "the feature from the final layer of the tactile world model as the tactile-world prior", not decoded images.
- **Latency.** "the model generates an action chunk in 240 ms on a single NVIDIA RTX 4090". This covers the backbone only; the full system is not timed.
- **Ablations** (real robot, retrained, average PSR):
  - full model 72.3
  - without asynchronous inference 66.7
  - without predicted tactile 69.7
  - without real-time tactile 63.0
  - without both 61.7
- **Benchmarks.** UniVTAC, 6 tasks × 50 trials, closed loop, average 68.3 vs FTP-1 57.7. Real robot, 6 tasks × 20.
- **Release.** Project page only.

**FAWAM: Force-Aware World Action Models (2606.08555v3), full text** ([arXiv HTML](https://arxiv.org/html/2606.08555v3))
- **Sensing.** Force/torque only (ATI 6-axis at 120 Hz), not tactile.
- **Design.** A GE-based "Force-Envisioned Action Model running at 1 Hz and a Force-Guided Residual Corrector running at 10 Hz" (three-layer MLP).
- **Results** (4-task average): no force 48.75, observed force 56.25, observed plus predicted 73.75, full model with corrector 85.00.
- **Latency.** Not reported in ms.

#### Per-paper audit: group 2, tactile world models

- **Visuo-Tactile World Models (2602.06001v1)** ([arXiv HTML](https://arxiv.org/html/2602.06001v1))
  - 173M params (96M trained), deterministic autoregressive transformer. Digit 360 sensors encoded with Sparsh-X, Cosmos vision tokenizer.
  - Rates: 6 FPS; 2 tactile frames vs 9 visual.
  - Planning: CEM with P=36 particles, N=10 iterations, H=2 s; plans executed open loop.
  - Latency not reported. "Planning with world models via CEM remains computationally expensive" (App E).
  - Vision+touch vs vision-only planning: +10, +35, +31 and +11 points on four tasks.
- **TouchWorld (2607.07287v2)** ([arXiv HTML](https://arxiv.org/html/2607.07287v2))
  - Components: a Qwen3-VL-4B planner, a Wan2.2-TI2V-5B tactile world model (17-frame visual-tactile subgoals), a diffusion-transformer policy, and a residual refiner that refreshes every C=4 steps.
  - Fixed design: "reuses the previous predicted goal" if the phase is unchanged.
  - Latency and GPU not reported. Ablation numbers are in Fig. 5 only.
  - Real robot, 6 tasks × 100 rollouts.
- **Physical Canvas (2610.28613v1)** ([arXiv HTML](https://arxiv.org/html/2610.28613v1))
  - Wan2.2-TI2V-5B canvas world model for policy evaluation and GRPO. It generates 8 frames with "5 flow-matching steps".
  - Tactile at 10 Hz (400×700 images and 35×20 markers).
  - Latency not reported. No speed ablation.
- **Dexterous Tactile World Model (2609.34286v1)** ([arXiv HTML](https://arxiv.org/html/2609.34286v1))
  - Video-only output: Wan2.2-Fun-5B-InP with LoRA, conditioned on glove pressure. 30 flow steps.
  - It predicts no touch and no actions, and is not used for control.
  - Tactile-granularity ablation (ID LPIPS): full 0.4157, per-taxel binary 0.4200, one bit per hand 0.4307.
  - Tactile pathway disabled at inference: 0.4208. Vision-only: 0.4243.
- **FeelWorld (2607.24267v1)** ([arXiv HTML](https://arxiv.org/html/2607.24267v1))
  - V-JEPA 2 plus a FG-CLTP tactile encoder, deterministic latent dynamics.
  - CEM with N=400, 8 iterations, horizon 6. "CEM-based planning remains computationally expensive and is not suitable for high-frequency real-time control."
  - CEM success, Chip/Fruit/USB: visual-only 40/70/37.5 vs contact-aware 82.5/87.5/75.
- **ViTacWorld (2607.22530v2)** ([arXiv HTML](https://arxiv.org/html/2607.22530v2))
  - Action-conditioned visuo-tactile diffusion world model for data generation and policy evaluation. 13-frame windows at 15 Hz.
  - Latency and backbone name not reported.
- **ACTS (2610.24285v1)** ([arXiv HTML](https://arxiv.org/html/2610.24285v1))
  - Cosmos3-Nano 15.2B with LoRA (45.3M trainable), rectified flow, 35 UniPC steps, 15 fps at 256×256.
  - Open-loop prediction only. Latency not reported.
- **DexTouch-WM (2609.20649v2)** ([arXiv HTML](https://arxiv.org/html/2609.20649v2))
  - Wan2.2-TI2V-5B visual expert plus a lightweight tactile expert. Taxels at 60 Hz.
  - Tactile tokenization keeps the observation rate while video is compressed 4×.
  - Latency not reported.
- **TacForeSight (2606.11184v1)** ([arXiv HTML](https://arxiv.org/html/2606.11184v1))
  - 11.8M tactile-latent world model (no video) feeding a 68.9M flow-matching policy.
  - "real-time inference rate of 20 Hz on an RTX 4090D GPU". F/T at 120 Hz vs tactile and vision at 30 Hz.
  - Without predicted tactile: 65/15/15 vs 100/85/90 (Wiping / Wiping-P / Swiping-P).
- **HapticWorld (2609.31924v1)** ([arXiv HTML](https://arxiv.org/html/2609.31924v1))
  - Joint-torque readout from an interactive world simulator: "the haptic channel adds no inference cost, and the loop runs at 10 Hz".

#### Per-paper audit: group 3, policies, steering and platforms

- **SimpleTouch (2610.02784v1), a policy, not a WAM** ([arXiv HTML](https://arxiv.org/html/2610.02784v1))
  - π0.5 plus a tactile expert whose layerwise KV cache "is encoded once per policy query and reused during action denoising". Frozen T3-large encoder, 394 tokens.
  - Future tactile latents are a training-only target. At inference "The auxiliary future-prediction branch is omitted".
  - Table 12, mean over 4 UniVTAC tasks, one A100, 10 Euler steps:

    | Formulation | Latency per 50-action chunk | Success |
    |---|---|---|
    | Fast (training-only prediction) | 0.623 s | 74.3% |
    | Joint (predict touch at inference) | 1.020 s | 70.3% |
    | IDM | 1.463 s | 67.3% |

  - Tactile tokens 0/1/197 give 39.0/57.5/74.3% (no latency given).
  - UniVTAC, 6 tasks × 100 episodes: 77.5% average.
- **T-WLA (2610.28814v2), a policy, not a WAM** ([arXiv HTML](https://arxiv.org/html/2610.28814v2))
  - Slow visual branch plus fast tactile residual editor. Future image and pressure heads are "removed at inference".
  - Rates: tactile correction 119.1 Hz and visual 39.7 Hz "on a single NVIDIA H100 GPU". Hardware-in-the-loop on an RTX 4070 Laptop: visual 3.31 Hz, editor 9.94 Hz; P50/P95 latency 36/57 ms.
  - Other methods' tactile rates: VITRA+tactile 58.2 Hz, SmolVLA+tactile 69.0, MemoryVLA+tactile 15.0, T-Rex 17.16.
  - Tactile editor off → on: 44.25 → 51.0 success.
- **T-Rex (2606.17055v2), a VLA without tactile prediction** ([arXiv HTML](https://arxiv.org/html/2606.17055v2))
  - Slow action denoising (6 steps) and fast tactile refinement (4 steps), with a cached vision-language context.
  - Async vs sync: 65 vs 60 average success. Latency not reported in the paper. The repo README states "~5 Hz" slow and "~20 Hz" fast ([GitHub](https://github.com/ZhuoyangLiu2005/T-Rex)).
- **TacMind-0 (2611.00455v1): a policy plus a JEPA-style tactile latent world model used for "reflection"** ([arXiv HTML](https://arxiv.org/html/2611.00455v1))
  - Streaming tactile encoder: 18.36 → 10.33 ms at batch 1.
  - Action integration only, on a synthetic 8-layer model on an RTX 5090:
    - one round: PyTorch 115.4 ms → TensorRT + CUDA Graph 4.9 ms
    - three reflection rounds: 300.9 → 14.0 ms
  - Reflection off → on: 29.8/15.9 → 32.3/20.7 (InD/OOD).
- **ViTaL (2606.14981v1): steering a diffusion policy with a visuo-tactile latent world model** ([arXiv HTML](https://arxiv.org/html/2606.14981v1))
  - Table 13, ms per 8-action step: sampling 69, world model + policy 121, visual verification 216, tactile verification 65, total 471. Base policy 3 ms.
  - "The main bottleneck is visual reward inference from VLM-based ROBOMETER."
  - Vision-only steering takes 295 ms (8 steps) or 405 ms (16 steps).
- **ForeTac-VLA (2609.20980v1)** ([arXiv HTML](https://arxiv.org/html/2609.20980v1))
  - π0.5 plus a tactile forecaster (7×4 arrays at 60 Hz, K=10 history). The forecast is used at inference.
  - Latency not reported. Forecasting alone adds 1.25 points (80.00 → 81.25).
- **ForeTac: Predictive Contact Guidance for Generative Robot Policies (2610.18118v2), PDF full text read by a subagent; quotes not re-grepped** ([arXiv](https://arxiv.org/abs/2610.18118))
  - Gradient guidance through a tactile-latent predictor steers a frozen DP or π0.5.
  - Latency: "On an NVIDIA RTX 4090, batch-one replanning takes 261.26 ± 5.16 ms for ForeTac and 132.46±1.39 ms for DP". That is +128.80 ms per replan, "mainly due to repeated tactile prediction, scoring, and gradient computation".
  - Success: DP 36.3 → DP+ForeTac 71.3 (SR).
  - Prediction horizon L=1 → 16 on one task: SR 60 → 85 (untimed).
  - Real robot only, 4 tasks × 20.
- **Disentangling Visuo-Tactile Foresight (2608.00547v1), full text** ([arXiv HTML](https://arxiv.org/html/2608.00547v1))
  - Not a world model. It uses "the ACT implementation and task checkpoints distributed with UniVTAC" with oracle future frames (12 slots).
  - UniVTAC, 7 tasks × 50 rollouts, Isaac Sim 4.5.0: Oracle 32.0%, Forced-Zero at evaluation 19.4%, UniVTAC-ACT* 14.9%.
  - The per-task table is missing from the HTML.
- **Auxiliary tactile dynamics DP (2611.02677), abstract only** ([arXiv abstract](https://arxiv.org/abs/2611.02677))
  - The auxiliary fingertip-change prediction "is used only during training and adds no inference-time computation".
  - MuJoCo, 59.0% vs 42.7% for vision only.
- **UniVTAC (2602.10093v1), a platform** ([arXiv HTML](https://arxiv.org/html/2602.10093v1))
  - Benchmarks ACT with and without touch. The encoder's "decoders are discarded at deployment time".
  - Latency not reported.
  - Table I average: ACT 30.9, VITaL 40.5, ACT+UniVTAC 48.0.
- **OpenViTac (2610.10384v1), a platform** ([arXiv HTML](https://arxiv.org/html/2610.10384v1))
  - OpenVTLA (π0.5 plus AnyTouch2 tokens). Tactile history vs repeated current frame: 68.7 vs 58.4.
  - Latency not reported.
- **FELT (2607.20683v2)** ([arXiv HTML](https://arxiv.org/html/2607.20683v2))
  - Vision-to-touch generator, "approximately 20 ms generator latency on a single NVIDIA RTX 4090".

### Inferences
- **Varied with a speed number, by a tactile WAM:**
  - step caching (a/b): Dream-Tac
  - tactile token merging (c): DexTacWAM
  - KV-cache reuse plus an asynchronous fast tactile pass (b/g/h): TacPAC
  - dropping video generation (k): OmniVTA
  - compilation (l): VTAM
  - Each axis has exactly one paper, and none reports variance across seeds for latency.
- **Varied for accuracy only:**
  - history (e): TacWAM, TacDyn-WAM, VT-WAM
  - reflex or corrector (h): OmniVTA, N0-TWAM's in-model observed path, and FAWAM for force
  - removing tactile prediction (j): OmniVTA, TacWAM, TF²-Steering, and N0-TWAM, which zeroes it during training
  - async on/off (g): TF²-Steering 72.3 vs 66.7, and T-Rex (a policy) 65 vs 60
  - vision vs touch prediction horizon: Agile-WAM, figure only
- **Untouched for any tactile WAM:**
  - step distillation (one-step, consistency, shortcut)
  - visual token pruning
  - tactile frame rate as a knob
  - tactile resolution as a knob (only SimpleTouch, a policy, varies tactile token count, and for accuracy only)
  - early exit or layer skipping
  - measured quantization (N0-TWAM only offers FP8/NVFP4)
  - measured caching across replans
  - a sweep of the vision:touch rate ratio with latency and success
  - removing tactile prediction at inference only, on an already-trained WAM
- **The VTAM test in this repo fills one of those cells**, though it is unpublished. [REPORT.md](../../REPORT.md) records that future-touch computation is about 4% of a VTAM call (D-001), and that 3 action steps stay within sampler noise at 109–110 ms vs 242 ms (D-002, open loop). These are our own unpublished open-loop measurements, not literature.
- **Distillation is untouched only for tactile WAMs.** Search snippets (not verified in full text) show it is active for vision WAMs: Flash-WAM 2606.05254, DriftWAM 2611.33797, Anchored Path Matching 2611.22592 and TrajWAM 2610.25763. A "VTP-WAM" GitHub repo applies training-free visual token pruning to WAMs ([GitHub search](https://github.com/airman-and/VTP-WAM), unverified).
- **The cheapest tactile prediction does not need a WAM.** The fastest designs avoid both iterative tactile denoising and video generation at inference:
  - VTAM: one backbone pass
  - DexTacWAM: a single pass
  - TacDyn-WAM: a regressed latent
  - OmniVTA: tactile-only prediction
  - SimpleTouch and T-WLA: training-only targets

### Gaps
- **Dream-Tac's step sweep** and the absolute success values behind TouchWorld's and ViTaL's ablations exist only in figures and could not be read from the text.
- **No tactile WAM reports latency variance or warmup protocol**, except TacDyn-WAM (median of 30 runs after warmup).
- **Several WAMs report no latency at all:** VT-WAM, Tactile-WAM, TacWAM, ME-Dex, HiTac-WAM, N0-TWAM (own paper).
- **Agile-WAM's headline claims could not be reconciled.** Its abstract latency (11.9 ms) does not match Table III (10.35 ms), and its claimed 29.4% relative gain could not be reproduced from Table II (the subagent's arithmetic gives +31.3%; unverified).
- **ForeTac was read from the PDF by a subagent.** Its quotes were not re-checked by grep.

## What latency do tactile WAMs report, and where does the time go?

### Takeaway
Tactile WAMs built on video backbones that skip video generation at inference report roughly 140–630 ms per action chunk on one data-centre or RTX GPU. Models that fully denoise future frames take several seconds; N0-TWAM measured about 3.4 s on an L40S by VTAM's authors. Agile-WAM, which has no video backbone, reports about 10 ms on an RTX 4090.

Only three papers break latency into components: TacPAC, OmniVTA and ViTaL (TacMind gives partial numbers). In each, the slow planning pass dominates, and the tactile correction or reflex path costs 3.5–65 ms.

### Cited Findings

| Model | Latency or rate | Hardware | What is timed | Source |
|---|---|---|---|---|
| VTAM | 588 ms eager / 145 ms compiled per 54-step chunk; 141 ms for 5 steps on the real robot; policy run at 1 Hz in evaluation | L40S, BF16, batch 1 | 1 backbone pass + 10 Euler steps; no breakdown | [arXiv](https://arxiv.org/html/2603.23481v2) |
| N0-TWAM (measured by VTAM) | 3,393 ms eager / 5,136 ms compiled per chunk | L40S | full future-frame denoising | [VTAM Table 8](https://arxiv.org/html/2603.23481v2) |
| Dream-Tac | 1109 ms (10 steps) → 619 ms (step cache); also "5Hz on an A800" with 10 steps | GPU not stated for the 1109/619 numbers | full model per step, plus caching | [arXiv](https://arxiv.org/html/2606.08737v1) |
| DexTacWAM | 363.0 → 281.6 ms per chunk | RTX 4090 | end-to-end, before/after tactile token merging | [arXiv](https://arxiv.org/html/2609.24976v1) |
| TacDyn-WAM | 484 ms per 50-action chunk (9.7 ms/action) | A100, batch 1, median of 30 | GPU compute from input tensors to actions | [arXiv](https://arxiv.org/html/2610.00638v1) |
| TacPAC | chunk 628.6 ms; prefill 62.6 ms; tactile correction 30.4 ms | not stated | per inference stage | [arXiv](https://arxiv.org/html/2609.05266v1) |
| OmniVTA | slow policy 230 ms; 480 ms with visual generation; fast reflex 3.5 ms | RTX 4090D | per component | [arXiv](https://arxiv.org/html/2603.19201v3) |
| Agile-WAM (no video backbone) | 10.35 ± 0.14 ms per 16-step chunk (96.62 Hz); abstract says 11.9 ms with no hardware | RTX 4090, FP32, batch 1, mean of 50 runs | 6 Euler steps; no breakdown | [arXiv](https://arxiv.org/html/2609.20761v2) |
| TF²-Steering | 240 ms per chunk | RTX 4090 | backbone only; steering not timed | [arXiv](https://arxiv.org/html/2611.01483v1) |
| ForeTac (steering) | 261.26 ms vs 132.46 ms for plain DP per replan | RTX 4090, batch 1 | +128.8 ms for tactile prediction, scoring and gradient | [arXiv](https://arxiv.org/abs/2610.18118) (PDF) |
| TacForeSight (tactile world model + policy) | 20 Hz | RTX 4090D | whole system, no breakdown | [arXiv](https://arxiv.org/html/2606.11184v1) |
| SimpleTouch (policy) | 0.623 s per 50-action chunk (Fast) vs 1.020 s (Joint) vs 1.463 s (IDM) | A100, 10 Euler steps | includes tactile encoding | [arXiv](https://arxiv.org/html/2610.02784v1) |
| T-WLA (policy) | tactile 119.1 Hz, visual 39.7 Hz; laptop 9.94 / 3.31 Hz | H100; RTX 4070 Laptop (FP16) | per branch | [arXiv](https://arxiv.org/html/2610.28814v2) |
| ViTaL (steering) | 471 ms per 8 actions: sampling 69, world model + policy 121, visual verifier 216, tactile verifier 65 | not stated | per stage | [arXiv](https://arxiv.org/html/2606.14981v1) |
| TacMind-0 | tactile encoder 10.33 ms (streaming); action integration 4.9 ms (TensorRT + CUDA Graph, synthetic model) | RTX 5090 (integration) | components only; the VLM is excluded | [arXiv](https://arxiv.org/html/2611.00455v1) |
| FAWAM (force) | 1 Hz model + 10 Hz corrector | not stated | loop rates only | [arXiv](https://arxiv.org/html/2606.08555v3) |
| HapticWorld (torque world simulator) | 10 Hz loop | not stated | loop rate | [arXiv](https://arxiv.org/html/2609.31924v1) |
| VT-WAM, Tactile-WAM, TacWAM, ME-Dex, HiTac-WAM, N0-TWAM (own paper), TouchWorld, Physical Canvas, DTWM, FeelWorld, ViTacWorld, ACTS, DexTouch-WM, VT-WM, ForeTac-VLA, UniVTAC, OpenViTac | not reported | — | — | per-paper entries above |

- **Where the time goes, as reported.**
  - TacPAC: planning a chunk is 20.7× the cost of one tactile correction ([arXiv](https://arxiv.org/html/2609.05266v1)).
  - OmniVTA: visual generation roughly doubles slow-policy time, 230 → 480 ms ([arXiv](https://arxiv.org/html/2603.19201v3)).
  - Dream-Tac: "the video backbone must process the full model for each denoising step" ([arXiv](https://arxiv.org/html/2606.08737v1)).
  - DexTacWAM: tactile views drive cost; 11 views → 3 views cuts latency 22% ([arXiv](https://arxiv.org/html/2609.24976v1)).
  - ViTaL: the VLM verifier dominates ([arXiv](https://arxiv.org/html/2606.14981v1)).
- **N0-TWAM's cost claim is unmeasured.** It says the tactile modality adds "negligible" cost but gives no measurement ([arXiv](https://arxiv.org/html/2607.23783v1)).
- **N0-TWAM serving needs a large GPU.** Its deploy docs ask for a GPU of 40 GB or more: transformer about 14 GB, VAE about 3 GB, umT5 about 11 GB. Defaults are `num_inference_steps = 10` and `action_num_inference_steps = 10` ([DEPLOY.md](https://github.com/neoteai/N0-TWAM/blob/main/docs/DEPLOY.md)).

### Inferences
- **Hardware differs too much for a speed ranking.** Numbers span L40S, A100, RTX 4090/4090D, H100 and unstated GPUs, with different chunk lengths (16–54 actions) and compiled vs eager runs. VTAM's Table 8 is the only same-hardware comparison across tactile models.
- **Touch adds little compute where it has been measured.** In every reported breakdown the touch-specific pass is small relative to the planning pass: TacPAC 30.4 vs 628.6 ms, OmniVTA 3.5 vs 230 ms, ViTaL 65 vs 471 ms. Speed work on tactile WAMs is therefore mostly speed work on the shared backbone pass. This is consistent with this repo's VTAM measurement of about 4% of a call for future touch ([REPORT.md](../../REPORT.md)).

### Gaps
- **Missing breakdowns.**
  - No paper splits VTAM-style single-pass latency into encoder, backbone and action-expert time.
  - TacPAC's GPU is unstated.
  - Dream-Tac's 5 Hz and 1109 ms figures conflict.
  - N0-TWAM's own latency is unreported.

## Which tactile WAMs release code and checkpoints, and which are trained or evaluated on UniVTAC?

### Takeaway
**N0-TWAM is the only tactile WAM with public UniVTAC checkpoints.** It offers multi-task checkpoints for all 8 UniVTAC tasks (absolute-EE and delta-EE) and per-task checkpoints, plus an inference server. Its streaming server exposes the video/tactile and action denoising-step counts as config knobs.

**Gaps against the closed-loop goal:**
- N0-TWAM ships no UniVTAC evaluation client. Its documented closed-loop client targets NeoSim, whose GitHub repo returned 404 on 2026-11-28.
- VTAM trains and evaluates on UniVTAC but has released only real-robot checkpoints.
- TacDyn-WAM, Tactile-WAM and TF²-Steering also use UniVTAC but release no checkpoints.
- SimpleTouch (a π0.5 policy, not a WAM) and N0-VTLA (a VTLA) do have UniVTAC checkpoints.

### Cited Findings

| Model | Code | Checkpoints | UniVTAC use | UniVTAC checkpoint |
|---|---|---|---|---|
| N0-TWAM | [neoteai/N0-TWAM](https://github.com/neoteai/N0-TWAM) (pushed 2026-11-23; README badge CC-BY-NC-SA-4.0) | base, UniVTAC-8 absEE and delta, NeoSim-12, per-task ([HF NeoteAI](https://huggingface.co/NeoteAI)) | train + eval, 8 tasks × 100, 84.5% ([arXiv](https://arxiv.org/html/2607.23783v1)) | **Yes**: [n0-twam-univtac-absee](https://huggingface.co/NeoteAI/n0-twam-univtac-absee), [n0-twam-univtac-delta](https://huggingface.co/NeoteAI/n0-twam-univtac-delta) (14.4 GB transformer each), [n0-twam-task-specific](https://huggingface.co/NeoteAI/n0-twam-task-specific) |
| VTAM | [PLAN-Lab/VTAM](https://github.com/PLAN-Lab/VTAM). README: "[ ] UniVTAC simulation configs", "[ ] Checkpoints" | Real-robot only on HF: [VTAM_tactile_latefuse_ablation](https://huggingface.co/JensenYuan/VTAM_tactile_latefuse_ablation) (chip, cucumber_peel, hard_wipe; full and latefuse) plus two no-force ablations | train + eval, 8 tasks × 100 seeds, 83.4% ([arXiv](https://arxiv.org/html/2603.23481v2)) | No. `vtam_server.py` is described as "used for our UniVTAC simulation evaluation" |
| TacDyn-WAM | "core code are provided as supplementary material"; no public repo found | none found | train + eval, 8 tasks × 100, 81.5% ([arXiv](https://arxiv.org/html/2610.00638v1)) | No |
| Tactile-WAM | [wusiyu66/Tactile-WAM](https://github.com/wusiyu66/Tactile-WAM): architecture only, "Pretrained weights and data are not included". Not linked from the paper | none | train + eval, 8 tasks × 20, 30.0% ([arXiv](https://arxiv.org/html/2606.26663v3)) | No |
| SimpleTouch (policy) | [PIER-Lab/SimpleTouch](https://github.com/ccyydd/SimpleTouch) (README: "UniVTAC simulation training, evaluation, and pretrained student checkpoints") | [cyang203912/SimpleTouch](https://huggingface.co/cyang203912/SimpleTouch): 6 UniVTAC tasks at step 20k | train + eval, 6 tasks × 100, 77.5% ([arXiv](https://arxiv.org/html/2610.02784v1)) | Yes (policy, not WAM) |
| N0-VTLA (VTLA, outside this audit) | [neoteai/N0-VTLA](https://github.com/neoteai/N0-VTLA) | [n0_VTLA_univtac_single8](https://huggingface.co/NeoteAI/n0_VTLA_univtac_single8), [n0_VTLA_insert_hole](https://huggingface.co/NeoteAI/n0_VTLA_insert_hole) | 83.1% in VTAM's Table 1 ([arXiv](https://arxiv.org/html/2603.23481v2)) | Yes (VTLA, not WAM) |
| UniVTAC baselines | [univtac/UniVTAC](https://github.com/univtac/UniVTAC): Isaac Lab + TacEx; `main` targets Isaac Sim 4.5, plus an `isaac51` branch | `checkpoints/` per task plus `encoder.pth` in [byml/UniVTAC](https://huggingface.co/datasets/byml/UniVTAC); "trained for the Isaac Sim 4.5 dataset only" | — | ACT baselines only |
| Dream-Tac | [LYFCLOUDFAN/Dream-Tac](https://github.com/LYFCLOUDFAN/Dream-Tac), including the diffusion-step-cache model | none (no HF account) | no | — |
| DexTacWAM | [dextacwam/DexTacWAM](https://github.com/dextacwam/DexTacWAM) | stage-1 tactile encoder and data only; "Not included: stage 2 world models and stage 3 action experts" | no | — |
| TacPAC | [LogosRoboticsGroup/TacPAC](https://github.com/LogosRoboticsGroup/TacPAC) (redirects to LogosIntelligenceLab) | "Datasets and checkpoints are being prepared for public release" | no | — |
| ME-Dex 1.0 | [MachEmbodied/ME-Dex-1.0](https://github.com/MachEmbodied/ME-Dex-1.0) | [RoboTwin checkpoints](https://huggingface.co/liuxuetao/ME-Dex-1.0-RoboTwin-Clean2Random-Leaderboard) (simulated, closed-loop RoboTwin; README: released config uses "zero observed tactile force") | no | — |
| OmniVTA | [MrSecant/OmniVTA](https://github.com/MrSecant/OmniVTA) contains only a LICENSE | none; dataset [tars-robotics/OmniVitac](https://huggingface.co/datasets/tars-robotics/OmniVitac) | no | — |
| VT-WAM | none from the authors (an unaffiliated empty repo `Char1esFu/VT-wam` exists) | none; data [ShuaiTian/VTWAM_OXT](https://huggingface.co/datasets/ShuaiTian/VTWAM_OXT) | no | — |
| TacWAM | none; "trained checkpoints … are not released" ([arXiv](https://arxiv.org/html/2607.28391v2)) | none | no | — |
| HiTac-WAM, ForeTac-VLA, FeelWorld, ViTacWorld, DexTouch-WM, VT-WM | none found | none | no | — |
| Agile-WAM | project page says "Code (coming soon)" ([page](https://hanchuzhou.github.io/TARO_project_page/)) | none | no (ManiFeel) | — |
| TF²-Steering | project page only ([page](https://yiming-cc.github.io/tf2-steering/)) | none found | eval, 6 tasks × 50, 68.3% ([arXiv](https://arxiv.org/html/2611.01483v1)) | No |
| Disentangling VT foresight (ACT, not a world model) | none | uses UniVTAC's own ACT checkpoints | 7 tasks × 50 ([arXiv](https://arxiv.org/html/2608.00547v1)) | UniVTAC ACT only |
| Physical Canvas | [OpenPhoenix-Team/PhysCanvas](https://github.com/OpenPhoenix-Team/PhysCanvas): inference, evaluation, RL post-training | world-model weights on ModelScope (README); the HF mirror listing showed evaluation data only | no | — |
| DTWM | [Adonis-galaxy/Dexterous-Tactile-World-Model](https://github.com/Adonis-galaxy/Dexterous-Tactile-World-Model), including a `GATE_SCALE=0` switch that turns touch off at inference | none found | no | — |
| HapticWorld | [capy8ra/HapticWorld](https://github.com/capy8ra/HapticWorld) with world-model and policy checkpoints | yes (via `download_assets.py`) | no | — |
| T-WLA | [kaichen-z/TWLA](https://github.com/kaichen-z/TWLA) | visual policy and world head on HF; "No final W3 editor download is currently linked" | no | — |
| T-Rex | [ZhuoyangLiu2005/T-Rex](https://github.com/ZhuoyangLiu2005/T-Rex) | pretrain and midtrain on HF | no | — |
| TacForeSight | [TacForeSight/TacForeSight](https://github.com/TacForeSight/TacForeSight): "[ ] Release pretrained checkpoints" | none | no | — |
| FAWAM | [HaotianHehaha/FAWAM](https://github.com/HaotianHehaha/FAWAM): corrector "will be released in a future update" | none; data on HF | no | — |
| TacMind | [Tacmind-Bench/TacMind](https://github.com/Tacmind-Bench/TacMind) | none found; dataset on HF | cites UniVTAC only | — |
| OpenViTac | [FVL-Repo/OpenViTac](https://github.com/FVL-Repo/OpenViTac) | none found; dataset on HF | cites UniVTAC only | — |
| ViTaL | [yilin-wu98/vital](https://github.com/yilin-wu98/vital): world-model weights "supplied separately" | dataset on HF | no | — |

- **N0-TWAM serving specifics.**
  - The UniVTAC checkpoints are multi-task and must be served with `multitask_server` and per-task normalization ([model card](https://huggingface.co/NeoteAI/n0-twam-univtac-absee)).
  - The server is stateful: after each executed chunk the client must "send back what was actually observed, so its KV cache is re-grounded on reality".
  - A numpy-only `example_client/closed_loop_client.py` speaks this protocol ([DEPLOY.md](https://github.com/neoteai/N0-TWAM/blob/main/docs/DEPLOY.md)).
  - The repo file tree contains no UniVTAC client. The README's NeoSim link (github.com/neoteai/NeoSim) returned 404 via the GitHub API, and the neoteai org lists only N0-Foundation, N0-TWAM and N0-VTLA.
- **UniVTAC versioning.** UniVTAC's released checkpoints and data are tied to the Isaac Sim version, and the README warns that versions "are not interchangeable" ([README](https://github.com/univtac/UniVTAC)).
- **UniVTAC licence conflict.** The GitHub API reports Apache-2.0 while the README states MIT.

### Inferences
- **N0-TWAM is the only route to closed-loop speed tests without retraining.** It is the one tactile WAM with which speed axes can be tested in UniVTAC closed loop as-is:
  - video/tactile and action denoising steps, via config
  - KV-cache use
  - FP8 is described in the paper, but whether the released server exposes it is unverified
- **The work this route needs:**
  - writing a UniVTAC-side websocket client that follows its re-grounding protocol (inferred from DEPLOY.md mentioning a client-side `UNIVTAC_TAC_KEY`, which suggests NeoSim wraps UniVTAC tasks; unverified)
  - a GPU of 40 GB or more
  - matching the Isaac Sim version the checkpoint's data came from, which is not stated
- **Rough evaluation cost (assumptions, not measured).** At VTAM's measured 3.4 s per chunk on an L40S, with a 300-step budget and a 24-step action horizon (about 13 chunks per episode), model time alone would be about 45 s per episode. That is about 10 GPU-hours for 8 tasks × 100 episodes per setting, before simulator time.
- **VTAM is the cheaper model, but closed loop needs retraining.** VTAM is about 6× faster than N0-TWAM eager and reaches similar UniVTAC success (83.4 vs 84.5). Using it in closed loop still requires training on UniVTAC, as REPORT.md already concludes.
- **SimpleTouch tests policy axes only.** Its UniVTAC checkpoints allow closed-loop tests of tactile-token count and execution horizon in a policy, not a WAM.

### Gaps
- **N0-TWAM details not stated:**
  - which Isaac Sim version its UniVTAC data used
  - whether its multi-task UniVTAC checkpoints reproduce 84.5% under the public UniVTAC simulator; the paper's numbers may come from NeoSim's copy of the tasks
- **Released, so not checked:**
  - VTAM's `vtam_server.py` protocol, and whether it could serve a self-trained UniVTAC model without code changes
  - TacDyn-WAM's supplementary code, which could not be checked (it is not public)
