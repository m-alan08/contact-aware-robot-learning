# Tactile sensing pipeline in tactile WAMs and visuo-tactile policies: representation, encoding, fusion

Read status, applied to every source below:
- **Full text** means the arXiv HTML was read through a fetch tool that summarizes the page. Numbers come from that summary. Pages over 100k characters were cut off, so the last appendix pages of Dream-Tac, DexTacWAM, TacDyn-WAM, Sparsh, RDP, ViTacMotor and ContactWorld were not read.
- **Abstract** means only the arXiv abstract page was read.
- **Snippet** means only a search-result snippet was seen. Those claims are unverified.
- VTAM facts not in the paper (6x8 latent patches per tactile frame, 4 memory frames, the 242 ms call, the noise-floor results) come from this repo's own runs ([REPORT.md](../../REPORT.md), C-001 to C-004, D-001, D-002).

## Q1. Which tactile representations make touch more used or more decisive, and what fixes "vision dominates touch"?

### Takeaway
Evidence that a structured physical signal is used more than a raw tactile image exists but is modest. Force or wrench fields, flow-derived features and dynamics-trained tactile features beat raw RGB or reconstruction-VAE latents by about 7-20 points in four controlled comparisons. One counter-result: raw-image and marker-PCA inputs perform the same in a plain diffusion policy.

The larger, more consistent gains come from changing the objective or the attention rather than the input:
- an auxiliary tactile or force target (VTAM 10% to 90%, AdapTac 67% to 93%);
- a contact-gated attention bias toward tactile keys (Dream-Tac +9.1, VT-WAM +15/+5);
- asymmetric masks or a separate tactile expert.

Several papers, including VTAM itself, report outright that vision dominates touch.

### Cited Findings
**Vision-dominance reports**
- VTAM says a policy "may underuse touch when richer, faster-changing visual features already explain much of the demonstration data", and calls the failure without its proxy "modality collapse". Its tactile attention share in contact vs. outside contact is 0.26 vs 0.22 with the flow-force proxy and 0.21 vs 0.20 without it (Fig. 8). Full text. — [VTAM 2603.23481](https://arxiv.org/html/2603.23481)
- VT-WAM argues that joint training makes networks favor visual evidence, because the objective can lower loss mainly from visual context. Without its AVTAG term the vase-wiping policy stays "dominated by visual tokens throughout the trial" (Fig. 6). Full text. — [VT-WAM 2607.02503](https://arxiv.org/html/2607.02503)
- AdapTac: "the visual feature is typically prioritized over the tactile feature across all tasks, likely due to the data imbalance" (Sec. V-D). This comes from attention-weight inspection only, with no numbers. The sensors are PaXini taxel arrays, not GelSight. Full text. — [AdapTac 2505.13982](https://arxiv.org/html/2505.13982)
- Multi-Modal Policy Consensus says "dominant modalities such as vision can overwhelm sparse but critical signals like touch". Its fix is separate per-modality diffusion policies plus a learned router. Abstract only, no numbers seen. — [2509.23468](https://arxiv.org/abs/2509.23468)
- ME-Dex 1.0 (RoboTwin): full model 91.56 / 91.92 (Clean / Random) vs. the same model with zero tactile input 91.70 / 91.74. The paper notes "limited sensitivity to current tactile input in this setting". π0.5+Tac (52.60 / 57.66) scores below π0.5 (52.76 / 60.74). Full text. — [ME-Dex 2609.21449](https://arxiv.org/html/2609.21449)
- DexTacWAM: "visual latents are dense and carry global scene information, while tactile latents are sparse". Without per-modality K/V RMS normalization "the action expert fails to converge". Full text. — [DexTacWAM 2609.24976](https://arxiv.org/html/2609.24976)
- Dream-Tac says symmetric tactile tokens risk "diluting the precise interaction cues", and that ForceVLA tends "to rely on visual observations and robot state priors" (qualitative). Full text. — [Dream-Tac 2606.08737](https://arxiv.org/html/2606.08737)
- Two more claims seen in snippets only, unverified:
  - Touch in the Wild: without cross-attention the policy can over-rely on one modality. — [2507.15062](https://arxiv.org/pdf/2507.15062)
  - ViTaL: visual reward dominates selection under naive reward fusion. — [2606.14981](https://arxiv.org/html/2606.14981v1)

**Representation comparisons (same policy, different tactile input or target)**
- TacDyn-WAM, UniVTAC average success, Table 2:
  - full model with TacRep as the tactile prediction target: 81.5;
  - TacRep swapped for the Cosmos VAE (a reconstruction latent): 62.0;
  - swapped for single-frame DINOv2: 74.0;
  - without the tactile world model: 67.9.
  - Largest per-task drop: Pull-out Key, 97 to 61 with the VAE.
  - This swaps the prediction-target encoder, not only the input. Full text. — [TacDyn-WAM 2610.00638](https://arxiv.org/html/2610.00638)
- ContactWorld, latent vision-tactile world model plus CEM planning:
  - Real Panda + GelSight Mini, 30 trials per cell (Table IX): point cloud only 31.7%, +TacRGB 45.0%, +TacFF (force field) 55.8%.
  - Simulation (Table III): gains are small and mixed. Wrist camera: only 20.7, +TacDepth 24.3, +TacRGB 23.2, +TacFF 23.3. Point cloud: 32.1, 30.2, 30.7, 36.1.
  - Full text. — [ContactWorld 2606.13877](https://arxiv.org/html/2606.13877)
- ViTacMotor ("Seeing Touch from Motion"), Whiteboard Erasing, 15 trials (Table 3):
  - ACT: raw tactile image 60.0, cumulative flow from the no-contact frame 53.3, Tactile Motion Correlation (dot product of transient and cumulative flow) 73.3.
  - DP: 53.3, 40.0, 66.7 in the same order.
  - One trial is 6.7 points. Full text. — [2606.29941](https://arxiv.org/html/2606.29941)
- RDP, Peeling (Table II):
  - DP vision only 0.44, DP + tactile image 0.41, DP + marker-PCA embedding 0.39;
  - RDP with GelSight marker PCA 0.90, RDP with 6-D wrench 0.95.
  - Normal force alone scores 0.48 vs the full wrench 0.95 (Table VI).
  - The gain is in the fast-loop architecture: raw image and PCA are equal in plain DP. Full text. — [RDP 2503.02881](https://arxiv.org/html/2503.02881)
- Unverified snippets:
  - GelFusion: RGB tactile beats depth (and RGB+depth) for normal grasp-force estimation. ResearchGate copy. — [GelFusion](https://www.researchgate.net/publication/391677245_GelFusion_Enhancing_Robotic_Manipulation_under_Visual_Constraints_via_Visuotactile_Fusion)
  - The cable-plugging paper cites prior GelSight work where processed strain beat raw RGB. — [2403.11898](https://arxiv.org/html/2403.11898v1)

**Fixes for touch under-use, with measured effects**
- Auxiliary tactile or force target:
  - VTAM without the flow-force proxy: chip 90 to 10, wipe 95 to 10, Hanoi 75 to 55 (Table 5). — [VTAM](https://arxiv.org/html/2603.23481)
  - AdapTac future-force prediction guidance: average 67% to 93% (Table II). — [AdapTac](https://arxiv.org/html/2505.13982)
  - Visuo-tactile DP with auxiliary prediction of fingertip-image change 2 steps ahead (training only): 59.0 ± 2.6% vs vision-only 42.7 ± 1.5%. The abstract reports no vision+touch arm without the auxiliary loss. Abstract only; the HTML returned 404. — [2611.02677](https://arxiv.org/abs/2611.02677)
- Contact-gated attention bias on tactile keys:
  - Dream-Tac (six tasks): visual WAM 51.7, visuo-tactile WAM 74.2, + contact-aware bias 83.3 (Table 1). The gate uses per-frame mean absolute tactile-image differences. — [Dream-Tac](https://arxiv.org/html/2606.08737)
  - VT-WAM, Wipe Vase / Insert Tube: M3 70/50, + AVTAG 85/55 (Table III). — [VT-WAM](https://arxiv.org/html/2607.02503)
  - Tactile-WAM, force supervision + touch-aware bias: +4.3 points on ManiFeel. — [Tactile-WAM 2606.26663](https://arxiv.org/html/2606.26663)
- Asymmetric masks or separate experts:
  - VT-WAM, Wipe Vase / Insert Tube: symmetric 65/40, asymmetric with first frame only 40/30, asymmetric with tactile sequence 70/50. — [VT-WAM](https://arxiv.org/html/2607.02503)
  - Tactile-WAM VideoClean (visual queries blocked from tactile keys): ManiFeel 0.151 to 0.284; UniVTAC 26.3% to 30.0%. — [Tactile-WAM](https://arxiv.org/html/2606.26663)
  - TacWAM, attention-variant ablations without history: 37.5% (Attn-AT) and 7.5% (Attn-VT), vs 55.0% without history and 82.5% for the full model (Table 3). — [TacWAM 2607.28391](https://arxiv.org/html/2607.28391)
  - ViTacMotor fusion (Table 4): concatenation 70.0, cross-attention 66.7, Mixture-of-Transformers 80.0. — [2606.29941](https://arxiv.org/html/2606.29941)
- Modality dropout:
  - Multi-Tactile Dropout (V+GelSight, Table 3): per-task effects from −35 to +35 points. Key in Lock drops 55 to 20, because dropout disrupted the GelSight features used for in-hand localization. Full text. — [2606.06281](https://arxiv.org/html/2606.06281)
  - M3L masked multimodal learning: vision-touch representations improve sample efficiency and also help vision-only policies at test time. Abstract only, no numbers. — [2311.00924](https://arxiv.org/abs/2311.00924)

### Inferences
- Our VTAM finding fits VTAM's own Fig. 8. With three views, a uniform share would be about 0.33. Touch receives 0.22-0.26 of attention and rises only 0.04 in contact, so touch behaving like "one more camera" is the design's expected regime. The proxy is what stops it falling to 0.20.
- VTAM's Table 5 "Tactile VAE → expert" arm scores 0/0/0. It is probably the same arm as the released `VTAM_tactile_latefuse_ablation` checkpoint (inferred from the HF repo name, unverified). If so, our 0.09-0.14x noise-floor result for latefuse is the open-loop counterpart of a published 0% success.
- Every tactile WAM that sends tactile images through a frozen video VAE adds an extra mechanism to keep touch alive:
  - VTAM: flow-force proxy;
  - Dream-Tac: contact bias;
  - Tactile-WAM: VideoClean plus bias;
  - DexTacWAM: K/V normalization plus a force target.
  The WAMs that use physical fields (VT-WAM, TacWAM, ME-Dex) use a dedicated tactile encoder and expert instead. Neither group shows that the input representation alone fixes under-use.
- No paper measures "use" causally (intervention sensitivity per representation). All report task success. A row-swap or noise-floor comparison across representations, like C-004, would be new (search not exhaustive).

### Gaps
- None of the papers ablates difference images against raw images. Sparsh says background subtraction "helps models generalize" but gives no numbers.
- None ablates marker fields against images on the same sensor inside a WAM.
- PolicyConsensus numbers, AnyTouch 2 policy numbers and Tac2Pix's saliency ablation were abstract-only reads, with no numbers.
- The GelFusion depth-vs-RGB claim was not read from the primary source.

## Q2. Which representations are cheaper to compute or tokenize without losing contact information?

### Takeaway
Tactile preprocessing is cheap in every option. Background subtraction is one subtraction, and dense DIS flow runs about 600 Hz on one CPU core. Token count is the real lever: options range from 15 numbers (marker PCA) and 1 latent (TacWAM) to 32+10 tokens per sensor (TacDyn-WAM) and 192 tokens per frame (MiTaS, and VTAM at 48 x 4 frames).

For VTAM the compute payoff is small. Touch has already been removed from VTAM's world model at less than 10% speed-up (latefuse arm, D-001), and the action expert dominates. Fewer tactile tokens are therefore worth more for balance than for speed. Compact representations lose in-hand localization and texture. Evetac alone scores 0% where localization matters, and Multi-Tactile Dropout hurt the localization task.

### Cited Findings
**Compute cost**
- DIS optical flow "can achieve a runtime of 600Hz on a single-core CPU at a resolution of 1024×436" (ViTacMotor appendix). — [2606.29941](https://arxiv.org/html/2606.29941)
- RDP's fast tactile policy takes "<1ms" per inference, against 100 ms for the slow policy. Marker-field PCA with d=15 is "enough for reconstruction without losing much details", and its first four components map to tangential force, torsion and normal force. — [RDP](https://arxiv.org/html/2503.02881)

**Token counts per frame**
- TacDyn-WAM context: each sensor's two temporal TacRep feature maps (2x24x24 at 384 px input) are average-pooled to 4x4 and projected, giving 32 context tokens per sensor. The AnyTouch2 memory adds 10 pooled tokens per sensor and about 1% of parameters. — [TacDyn-WAM](https://arxiv.org/html/2610.00638)
- TacDyn-WAM prediction: compact dynamics take 16 future queries per horizon (48 total) and need no iterative denoising. Latency is 484 ms per 50-action chunk on an A100, vs 1,338-2,211 ms for LingBot-VA. — [TacDyn-WAM](https://arxiv.org/html/2610.00638)
- DexTacWAM pools five fingers into one 6x8x128 hand latent per hand. View tokens drop 3168 to 864 (3.67x) and latency 363.0 to 281.6 ms per chunk (1.29x) on an RTX 4090. With 5:1 self-attention pooling, retrieval Recall@9 is 0.575 for self-attention pooling alone and 0.725 (89.4% retention) for the full compressor. — [DexTacWAM](https://arxiv.org/html/2609.24976)
- TacWAM's SAF encoder is "strictly single-frame". It pools appearance (Wan VAE), the 35x20x3 force field and the 35x20x3 mesh flow into one 128-d tactile latent per step. — [TacWAM](https://arxiv.org/html/2607.28391)
- Tactile-WAM mosaics left and right tactile images and encodes them with the frozen Wan2.2 VAE using 2x2 latent patches. By my derivation from the stated 320x160 input and 16x downsampling, that is about 50 tokens per latent frame; the paper does not give this number. — [Tactile-WAM](https://arxiv.org/html/2606.26663)
- MiTaS:
  - GelSight Mini at 25 Hz, 120x160: 12x16 = 192 tokens per frame. Vision gives 256 tokens.
  - Evetac at 200 Hz: 16 event frames stacked per 15 Hz step, also 192 tokens.
  - V+G+E 80% vs V+G 51% vs V+E 37%. Evetac alone gets 0% on Gear and Key, where in-hand localization matters.
  - Full text. — [2606.06281](https://arxiv.org/html/2606.06281)
- VT-WAM's tactile input is a 35x20 3D deformation field per sensor (6 channels for two sensors), encoded by a pretrained tactile VAE (OmniVTA). The paper does not state tokens per frame. — [VT-WAM](https://arxiv.org/html/2607.02503)

**Pretrained encoder input cost**
- Sparsh's input is two frames stacked on channels (I_t ⊕ I_{t−5}, about 80 ms apart at 60 FPS), resized to 224x224 for ViT-B/14. Background is removed for markerless DIGIT and GelSight Mini. — [Sparsh 2410.24090](https://arxiv.org/html/2410.24090)
- Sparsh force RMSE on GelSight Mini: end-to-end 57.21 vs Sparsh (DINO) 20.25 mN with full data; 82.42 vs 53.43 at 1/100 data. SSL beats end-to-end by 95.1% on average with 33-50% of labels. — [Sparsh](https://arxiv.org/html/2410.24090)

**VTAM cost (this repo plus paper)**
- Repo: removing future touch is about 4% of a call, the latefuse arm is under 10% faster, and the 10-step call takes 242 ms. With 3 action steps a call takes 109-110 ms and stays within sampler noise (open loop). — [REPORT.md](../../REPORT.md)
- Paper: 588 ms eager and 145 ms compiled per chunk (L40S, BF16), 7.29B parameters. — [VTAM](https://arxiv.org/html/2603.23481)

### Inferences
These are my estimates, not reported numbers.
- **Token share.** With 6x8 = 48 tactile patches x 4 memory frames = 192 of 576 view tokens, touch is a third of VTAM's world-model view tokens.
- **Speed bound.** The latefuse arm, which removes touch from the world model entirely, is under 10% faster. Pooling tactile tokens 48 to 4 per frame should therefore save under 10% of a call; my rough guess is 3-8%. DexTacWAM's 3.67x token cut giving only a 1.29x speed-up is consistent with sublinear savings.
- **Cheapest contact-preserving options.** Background-subtracted residuals keep the token count but concentrate variance on the contact region. A 3-d flow-force proxy (already computed by VTAM) or a 15-d marker or flow PCA is 1 token. The risk is losing contact location and shape. MiTaS's Evetac-only 0% on localization tasks and RDP's normal-only 0.48 vs wrench 0.95 show that low-dim summaries must keep shear and torsion and still miss geometry.
- **Pretrained ViT encoders.** A Sparsh or AnyTouch-style ViT at 224 px with patch 14 gives about 256 patches per frame, more than VTAM's 48 unless pooled. TacDyn-WAM's 4x4 pooling is the reference recipe.

### Gaps
- No paper sweeps tokens per tactile frame against task success at fixed architecture. DexTacWAM reports retrieval metrics and latency, not success, for its compressor.
- VTAM's tactile memory-frame spacing in seconds was not found in the paper.

## Q3. What do the 2026 tactile WAMs choose, and do they ablate the representation?

### Takeaway
Four of the eight models (VTAM, Dream-Tac, Tactile-WAM, DexTacWAM) feed tactile images through the same frozen video VAE as the cameras. Three (VT-WAM, TacWAM, ME-Dex) feed physical fields (deformation, force or flow) through a dedicated tactile encoder and expert. TacDyn-WAM uses background-subtracted residual clips with a dynamics-trained encoder (TacRep).

Only TacDyn-WAM ablates the tactile representation itself: a VAE target drops it from 81.5 to 62.0. The others ablate fusion or attention (Dream-Tac, VT-WAM, Tactile-WAM, TacWAM), the presence of tactile world modeling (DexTacWAM, TacDyn-WAM), or the auxiliary target (VTAM). None ablates difference images, marker vs image, tactile frame rate, or tokens per frame against success.

### Cited Findings
| Model | Sensor and tactile input | Encoder / tokens | Fusion | Representation-relevant ablations (reported) |
|---|---|---|---|---|
| VTAM [2603.23481](https://arxiv.org/html/2603.23481) | GelSight Mini (Xense Photon on Hanoi). Raw RGB, 192x256. Policy runs at 1 Hz, so "tactile feedback rate 1 Hz" | Shared frozen LTX-Video VAE (Genie Envisioner). Paper gives no token count (repo: 6x8 x 4 frames) | Third view in the video DiT (cross-view attention); action expert cross-attends to backbone features | Table 5, Chip / Wipe / Hanoi: full 90/95/75; without flow-force proxy 10/10/55; Tactile VAE → expert 0/0/0. UniVTAC without Stage I: 65.8 vs 83.4 (8 tasks). No no-touch arm |
| Dream-Tac [2606.08737](https://arxiv.org/html/2606.08737) | 2x Xense Photon. Raw RGB, recorded at 30 Hz | Same Wan VAE as cameras. Tokens not reported | Tactile latents in the conditioning prefix and also predicted. Joint bidirectional self-attention plus a contact-aware bias on non-tactile-query → tactile-key logits, gated by mean absolute frame difference | Table 1: visual WAM 51.7, + touch 74.2, + bias 83.3. No representation or encoder ablation. 1.8x inference speed-up (1109 to 619 ms) comes from diffusion-step caching, not from touch |
| VT-WAM [2607.02503](https://arxiv.org/html/2607.02503) | 2x Xense. 35x20 3D deformation field per sensor, 30 Hz | Pretrained tactile VAE (OmniVTA), separate from the Wan2.2 camera VAE | Separate 1B tactile expert. Asymmetric MoT attention: action → visual anchor + tactile sequence; visual masked from tactile and action. AVTAG gating. Visual-cache inference drops future video | Table III fusion only (M0 to M4 above). No representation ablation. No latency numbers |
| DexTacWAM [2609.24976](https://arxiv.org/html/2609.24976) | Sharpa dexterous-hand sensors. Per fingertip, a grayscale image of a marker grid | 1x1 gray→RGB adapter, frozen LTX VAE, 5:1 finger pooling to one 6x8x128 latent per hand. Stage 1 trained on about 4 h of data | Appended as views. Action expert with per-modality K/V RMS norm. 60-d force is a training-only action target ("no force input" at deployment) | Table 2: without tactile world modeling 74.7 to 26.6. Table 3: encoder aggregation (retrieval). Token cut 3168 to 864 gives 363 to 282 ms |
| TacDyn-WAM [2610.00638](https://arxiv.org/html/2610.00638) | GelSight Mini (sim, UniVTAC), Xense (real). Background-subtracted RGB residual + 130/255 offset, 4-frame clips | TacRep: V-JEPA 2.1 ViT-B init, masked spatio-temporal prediction + DINOv2 relational distillation. 32 context tokens per sensor. AnyTouch2 read-only memory, 10 tokens per sensor | Implicit Tactile Dynamics Expert predicts future TacRep features and deltas at h = 5/15/25 frames in one pass. Block-wise joint attention with staged masks | Table 2 (UniVTAC): full 81.5; TacRep → Cosmos VAE 62.0; → DINOv2 74.0; without tactile world model 67.9; without memory 71.3. Insert HDMI flat (demonstrations have little tactile variation) |
| Tactile-WAM [2606.26663](https://arxiv.org/html/2606.26663) | Vision-based tactile (model not named). L/R mosaic 320x160 | Frozen Wan2.2 VAE, 2x2 patches (about 50 tokens per latent frame, my derivation) | Shared Wan DiT (DreamZero base). VideoClean mask: visual queries blocked from tactile keys. Touch-aware bias on action → tactile from observed tactile changes | Table 6 ManiFeel: RGB-only 0.156, naive VT 0.151, + VideoClean 0.284, full 0.327. UniVTAC 30.0% vs 26.3% without VideoClean. Encoder and representation not ablated. No latency |
| TacWAM [2607.28391](https://arxiv.org/html/2607.28391) | 2x Xense G1-WS, 30 Hz. Per side: rectified image (224x128), dense force field (35x20x3), mesh deformation flow (35x20x3) | SAF encoder: appearance via frozen Wan VAE, force and flow via conv, fused into one 128-d latent per step. Decoder targets: force field, flow, bilateral wrench; contact-event head | Tactile expert; AGT tri-modal attention; history through adaptive norm. Action stream reads V0, T0, action | Table 3 (Chip / Wipe): full 90/75, without history 50/60, + Attn-AT 30/45, + Attn-VT 10/5. No SAF-branch ablation |
| ME-Dex 1.0 [2609.21449](https://arxiv.org/html/2609.21449) | Heterogeneous: grippers, dex hands, Paxini PX6AX. Normal + 2 tangential force field per surface | Canonical Hand Model + Unified Tactile Autoencoder → N region tokens (N, d not given) | Tactile expert DiT, H-Bridge shared attention with video and action experts (Wan2.2-5B) | Table 1 (RoboTwin, Clean / Random): no tactile 88.74/86.90; tactile as condition 89.04/89.54; no H-Bridge 89.36/90.60; full 91.56/91.92; zero tactile input 91.70/91.74 |

Related non-WAM results:
- SimpleTouch adds a tactile expert to π0.5, using "all tokens from a frozen pretrained tactile encoder" plus multi-horizon future-latent prediction. It scores 77.5% on UniVTAC (six tasks, 50 demonstrations) vs FTP-1 66.7%. Abstract only. — [2610.02784](https://arxiv.org/abs/2610.02784)
- FTP-1 uses heterogeneous image, array and state tactile encoders feeding a shared tactile Transformer expert, pretrained on about 3,000 h from 21 sensors. Abstract only. — [2606.13102](https://arxiv.org/abs/2606.13102)

### Inferences
- UniVTAC numbers are not comparable across papers. VTAM uses an 8-task average (83.4), TacDyn-WAM 81.5, SimpleTouch six tasks with 50 demonstrations (77.5), and Tactile-WAM 160 trials at 100K steps (30.0%). Task sets and protocols differ.
- The trend in mid-to-late 2026 models (VT-WAM, TacWAM, TacDyn-WAM, ME-Dex, SimpleTouch) is away from "tactile as one more video view" and toward a dedicated tactile encoder or expert with compact tokens and controlled attention. VTAM, Dream-Tac and Tactile-WAM are the "same VAE as cameras" camp.

### Gaps
- Tactile-WAM's sensor model and TacDyn-WAM's TacRep feature width were not stated in the text read.
- DexTacWAM's and Dream-Tac's appendices were cut off past 100k characters. A representation ablation there cannot be ruled out.
- ME-Dex's N and d were not given.

## Q4. Which changes can be tested open loop on the released VTAM checkpoints, and which need retraining (UniVTAC)?

### Takeaway
Without retraining, the valid open-loop tests are measurements, not input changes:
1. a contact-gated attention bias on tactile keys at inference (Dream-Tac / Tactile-WAM style);
2. tactile token masking or pooling, to find the minimum token set that keeps actions within noise;
3. VAE-fidelity and linear-probe tests, which check whether the LTX VAE keeps contact quantities and whether residual or flow inputs carry more.

Feeding difference images, flow maps or force renderings into the trained checkpoint is out of distribution and tests only sensitivity. Any input-representation change needs retraining. UniVTAC can host that retraining: it is public, simulates GelSight Mini, ships 8 tasks x 100 HDF5 episodes, and TacDyn-WAM, Tactile-WAM and SimpleTouch report results on it.

### Cited Findings
- The UniVTAC README:
  - lists simulated GelSight Mini, ViTai GF225 and XenseWS, but says "data collection and evaluation are now only supported on the GelSight Mini sensor";
  - ships 8 tasks x 100 HDF5 episodes plus 638 contact episodes, a "shared tactile encoder" checkpoint, and ACT baselines with and without touch, including ViTAL (CLIP-pretrained) variants;
  - targets Isaac Sim 4.5 / Isaac Lab 2.1.1, and Isaac Sim 5.1 supports RTX 40/50.
  - It does not list which tactile channels (RGB, depth, markers, force) are stored.
  - [UniVTAC](https://github.com/univtac/UniVTAC)
- TacDyn-WAM built background-subtracted residual inputs from UniVTAC's GelSight Mini. — [TacDyn-WAM](https://arxiv.org/html/2610.00638)
- VTAM's flow-force proxy is dense optical flow between the no-contact reference I_ref and the current image, reduced to mean x and y displacement plus mean divergence (Eq. 5). — [VTAM](https://arxiv.org/html/2603.23481)
- Dream-Tac's bias gate uses mean absolute tactile-image differences, and Tactile-WAM's bias uses "observed tactile proxy changes". Both are computable at inference from current inputs. — [Dream-Tac](https://arxiv.org/html/2606.08737); [Tactile-WAM](https://arxiv.org/html/2606.26663)

### Design-space map
Columns: option | primary evidence (arXiv, reported effect) | used or ablated by a tactile WAM? | change to VTAM cost or accuracy (my estimates) | cheapest test.

Abbreviation: "OL" = open loop on the released checkpoints; "RT" = needs retraining, in UniVTAC.

| Option | Primary evidence | Tactile WAM use / ablation | VTAM cost / accuracy (estimate) | Cheapest test |
|---|---|---|---|---|
| Raw GelSight RGB as a video view | TacDyn-WAM VAE target 62.0 vs TacRep 81.5 ([2610.00638](https://arxiv.org/html/2610.00638)). RDP: DP + tactile image 0.41 < vision 0.44 ([2503.02881](https://arxiv.org/html/2503.02881)). ContactWorld real: TacRGB 45.0 < TacFF 55.8 ([2606.13877](https://arxiv.org/html/2606.13877)) | Used by VTAM, Dream-Tac, Tactile-WAM, DexTacWAM (marker-grid grayscale). Ablated (as target) only by TacDyn-WAM | Baseline: 192 of 576 view tokens. Touch is used like one camera (C-004) | Done (C-001, C-004). Add: VAE-fidelity check, i.e. encode/decode GelSight frames and compare the flow-force proxy on reconstructed vs original images. GPU minutes |
| Difference vs no-contact frame | Sparsh removes background, "helps generalize", no numbers ([2410.24090](https://arxiv.org/html/2410.24090)). TacDyn-WAM inputs are residuals + 130 offset ([2610.00638](https://arxiv.org/html/2610.00638)). Dream-Tac gate uses frame differences ([2606.08737](https://arxiv.org/html/2606.08737)) | Used (TacDyn-WAM input, Dream-Tac gate, VTAM proxy reference). Ablated by none | Zero token or compute change. May raise contact contrast in latents (unmeasured). OL input is out of distribution | OL probe: C-003-style linear probes of LTX latents from raw vs residual frames for the proxy and GelSight change 0.9 s ahead. RT: VTAM on UniVTAC with residual input |
| Marker displacement / shear fields | RDP marker PCA (d=15) + fast loop 0.90 vs DP 0.44, but raw image = PCA in plain DP ([2503.02881](https://arxiv.org/html/2503.02881)) | VT-WAM 35x20 3D deformation field. TacWAM mesh flow + force field. Not ablated vs images | 1 to 15 tokens per frame if PCA-pooled. Needs markers: Sparsh calls GelSight Mini markerless ([2410.24090](https://arxiv.org/html/2410.24090)), so on VTAM's data use dense flow instead (inferred; VTAM's gel variant unverified) | RT only. First check whether UniVTAC/TacEx exports marker or force fields |
| Tactile optical flow | VTAM flow-force proxy as auxiliary target: 90 vs 10 without ([2603.23481](https://arxiv.org/html/2603.23481)). ViTacMotor TMC 73.3 vs raw 60.0 vs cumulative flow 53.3 ([2606.29941](https://arxiv.org/html/2606.29941)). DIS 600 Hz on one CPU core | VTAM (target only). No WAM uses flow as input | Flow is cheap on CPU. As input: 1 token (3-d proxy) or a downsampled flow map. Raw cumulative flow alone underperformed raw images in ViTacMotor | OL: check VTAM's predicted proxy against the true proxy per contact phase (no new forward passes if cached). RT: flow or TMC map as the tactile view |
| Depth or normal reconstruction | ContactWorld sim: TacDepth best with wrist/front cameras (24.3 / 24.5 vs TacRGB 23.2 / 23.0; only 20.7 / 22.0) ([2606.13877](https://arxiv.org/html/2606.13877)). GelFusion RGB > depth for force (snippet, unverified) | None | Needs GelSight Mini calibration and Poisson integration per frame. Same token count as an image view | RT. UniVTAC depth export unverified |
| Force / wrench estimates | RDP wrench 0.95; normal only 0.48 ([2503.02881](https://arxiv.org/html/2503.02881)). ContactWorld TacFF 55.8 real ([2606.13877](https://arxiv.org/html/2606.13877)). AdapTac future-force guidance 67 to 93 ([2505.13982](https://arxiv.org/html/2505.13982)). UniForce latent force (abstract, [2602.01153](https://arxiv.org/abs/2602.01153)) | DexTacWAM force as training-only target. TacWAM wrench decoding target. ME-Dex force-field input. Not ablated | 1 token per sensor. VTAM's 3-d proxy is already force-like | OL: probe whether VTAM's flow-force proxy head output moves the action expert (swap proxy-relevant rows). RT: proxy as an input token |
| Low-dim contact features | RDP PCA 15-d. Tac2Pix: contact location alone is a strong prior (snippet); +26.7 points under occlusion (abstract, [2606.08765](https://arxiv.org/abs/2606.08765)) | TacWAM contact-event head (target). None as input | About 1 token. Loses geometry: MiTaS Evetac-only 0% on localization tasks ([2606.06281](https://arxiv.org/html/2606.06281)) | RT. OL proxy: probe-based upper bound (C-003) |
| Learned tactile encoders | Sparsh force RMSE 57.2 → 20.3 mN on GelSight Mini ([2410.24090](https://arxiv.org/html/2410.24090)). TacRep 81.5 vs VAE 62.0. ContactWorld: task-trained IMPALA > AnyTouch2 / Sparsh for TacRGB (figure only). SimpleTouch frozen encoder 77.5 UniVTAC (abstract). T3 [2406.13640](https://arxiv.org/abs/2406.13640), UniTouch (CLIP-aligned, semantic) [2401.18084](https://arxiv.org/abs/2401.18084), ViTaMIn [2504.06156](https://arxiv.org/abs/2504.06156), AnyTouch 2 [2602.09617](https://arxiv.org/abs/2602.09617): abstract or snippet only, no policy numbers seen | TacDyn-WAM (TacRep target + AnyTouch2 memory). VT-WAM (OmniVTA tactile VAE). Only TacDyn ablates it | A ViT-B/14 at 224 px is about 256 patches per frame unless pooled (TacDyn: 4x4 per temporal map). Small extra encoder cost (~86M parameters for ViT-B, my estimate) | OL: probes of Sparsh / AnyTouch2 features vs LTX latents on VTAM's GelSight frames (no policy change). RT: encoder swap in UniVTAC |
| Tokens per tactile frame | DexTacWAM 3.67x fewer view tokens → 1.29x faster ([2609.24976](https://arxiv.org/html/2609.24976)). TacDyn-WAM 32 + 10 per sensor | No success-vs-tokens sweep anywhere | Under 10% of a call (bounded by latefuse arm, D-001) | OL: mask or average-pool tactile patches (48 → 12 → 4 → 1; 4 → 1 memory frames), measure joint change vs noise floor. Same harness as C-004 |
| Tactile frame rate | VTAM feedback 1 Hz ([2603.23481](https://arxiv.org/html/2603.23481)). RDP fast loop at 24 FPS on low-dim tactile ([2503.02881](https://arxiv.org/html/2503.02881)). MiTaS 200 Hz Evetac + GelSight 80 vs 51 (adds a sensor too) ([2606.06281](https://arxiv.org/html/2606.06281)). Dream-Tac, TacWAM, VT-WAM record at 30 Hz | No WAM ablates it | VTAM at 145 ms compiled could run about 7 Hz, or about 9 Hz with 3 action steps (D-002). Not tested closed loop | Closed loop only (UniVTAC). Open loop cannot test reactivity |
| Where touch is fused | Early view: VTAM. Late to expert: VTAM 0/0/0, repo latefuse 0.09-0.14x noise floor. Cross-attention 66.7 < concatenation 70.0 < MoT 80.0 ([2606.29941](https://arxiv.org/html/2606.29941)). Separate expert + asymmetric masks: VT-WAM 70/50 → 85/55. ContactWorld: late concatenation favorable in a latent WM | All WAMs above. Fusion is the most-ablated axis | Inference-time attention bias: zero cost. Separate expert or masks: retraining | OL: contact-gated logit bias b·gate on action → tactile keys (b sweep), measured as action change and open-loop action error vs recorded actions in contact windows. RT: VideoClean-style mask or K/V RMS norm |

### Inferences
- **Recommended open-loop order.** All three are my judgment, and all reuse the C-001/C-004 harness on chip and wipe.
  1. VAE-fidelity and probe tests: does the LTX VAE keep the flow-force proxy, and do residual or Sparsh/AnyTouch2 features carry more? About 1 GPU-hour.
  2. Tactile token pooling or masking: the minimum tactile token count that stays within the noise floor. About 1-2 GPU-hours.
  3. Inference-time contact-gated tactile bias: does upweighting touch move actions toward the recorded demonstrations in contact windows? About 1-2 GPU-hours.
- **What the open-loop bias test can and cannot show.** A bias trained in (Dream-Tac +9.1, VT-WAM +15/+5) is not the same as one added at inference. Untrained biases may only perturb actions. Open-loop action error against demonstrations is the only accuracy signal available without closed loop, and it is weak.
- **Retraining candidates in UniVTAC.** Most direct evidence first:
  1. Swap the tactile prediction target or encoder from the LTX VAE to TacRep / AnyTouch2 (TacDyn-WAM: +19.5 points).
  2. Add a contact-gated bias during training.
  3. Feed a residual or flow-map tactile view.
  4. Add the 3-d proxy or a force token as input.
- **Retraining cost.** VTAM on UniVTAC data is a full fine-tune ([REPORT.md](../../REPORT.md) section 6). Each representation arm multiplies that cost, so run one arm (residual input, the zero-cost change) against the baseline first.

### Gaps
- Whether UniVTAC/TacEx exports marker fields, force fields or depth, beyond GelSight RGB, was not confirmed from the README.
- Whether VTAM's GelSight Mini gel has markers was not verified.
- Whether the released latefuse checkpoint is VTAM's Table 5 "Tactile VAE → expert" arm was not verified.
- Load-bearing numbers come from a summarizing fetch tool and should be spot-checked in the PDFs before they go in a report: TacDyn-WAM Table 2, VTAM Table 5 and Fig. 8, ContactWorld Table IX, VT-WAM Table III, Dream-Tac Table 1.
- T3, ViTaMIn, UniTouch, AnyTouch (2502.12191), AnyTouch 2 and Touch in the Wild were not read in full. Their policy-level effects are unknown here.
