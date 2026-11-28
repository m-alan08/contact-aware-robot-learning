# World-model, token and backbone inference-speed axes for tactile WAMs (VTAM as the target)

Scope: axes that act on the world model (WM), its tokens, the backbone, the VAE, or how the action expert (AE) reads WM features. The action sampler (step count, solver, step distillation of the action stream) is excluded; where an axis overlaps it, this is flagged.

Reading status. Every arXiv ID below was resolved through the arXiv API on 2026-11-28 and its title matched. "(full text)" means the arXiv HTML was downloaded and the cited passage or table was read; "(abstract only)" means only the abstract was read. All numbers are reported by the paper unless marked **estimate**. "Closed-loop" means policy rollouts in sim or on a robot; "open-loop" means replay on recorded data.

Units used for every VTAM estimate: the lab's eager profile on an RTX 4090 (batch 1, bf16, 10 action steps). The call is 242-260 ms: VAE 18 ms, WM 35 ms, AE 189-206 ms, peak 5.2 GB ([REPORT.md](../../REPORT.md); [results/cd/README.md](../../results/cd/README.md)).

## Q1. Token pruning or merging, including modality-specific and tactile token reduction

### Takeaway
In eager mode VTAM's action expert is bound by kernel launches, not by tokens. The lab's own data show this: cutting the WM's rows by a third left the AE's time unchanged. WM token pruning can therefore save at most about 4-7% of an eager call. Nobody has pruned or merged GelSight patches inside a WAM. The closest work merges whole tactile streams: DexTacWAM pools 5 fingertip latents into 1 per hand (1.29x faster inference), and TacDyn-WAM pools hundreds of tactile tokens down to 10 per sensor.

### Cited Findings
**VTAM token layout and cost (code and lab data)**
- The WM is a 28-layer LTX DiT, 32 heads x 64 = 2048 wide, patch size 1. The AE is 28 layers, 16 heads x 32 = 512 wide, with 26-dim actions — [stage2_vtam.yaml](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/configs/real_world/chip_pick_and_place/stage2_vtam.yaml)
- The action chunk is 54 steps and the video chunk is 9 frames. There are 4 memory frames (`n_previous: 4`) from views `realsense_0`, `realsense_1`, `gelsight` at 192x256 — [stage2_vtam.yaml](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/configs/real_world/chip_pick_and_place/stage2_vtam.yaml)
- Rows per view per layer: current/memory rows `cur_tac` 192 (4 frames x 48), future rows `fut_tac` 96 (2 latent frames x 48). That gives 864 WM rows per layer across 3 views. 10 of 28 layers attend across views; the rest attend within a view — [WORKSPACE.md](../../WORKSPACE.md) (C-001/C-004 pre-registrations); cross-view on `block_idx%3==0` in [transformer_ltx_multiview.py](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/ltx_models/transformer_ltx_multiview.py)
- The WM runs once per call (`compute_video = i == 0`, `store_buffer = i == 0`) and stores per-layer hidden states. AE layer *i* cross-attends to WM layer *i*'s buffer at every one of the 10 steps — [custom_pipeline.py](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/pipeline/custom_pipeline.py); [transformer_ltx_multiview.py](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/ltx_models/transformer_ltx_multiview.py). The paper says the same: "A single backbone forward pass ... yields per-layer features that are cached" — [VTAM (full text)](https://arxiv.org/html/2603.23481v2)
- Dropping the future slots (864 to 576 rows) or the GelSight view (864 to 576) cuts the WM pass from 35 to 26 ms. The whole call drops by about 9 ms, about 4% — [REPORT.md](../../REPORT.md)
- The latefuse arm (touch skips the WM; its tokens are appended to the AE's KV) is -2.3%, +2.8% and +8.2% faster on chip, peel and wipe — [REPORT.md](../../REPORT.md)

**Token pruning and merging in VLAs (mostly LLM-backbone VLAs)**
- FastV prunes visual tokens after layer 2 and reports about a 45% FLOPs reduction on LLaVA-1.5-13B — [FastV 2403.06764 (abstract only)](https://arxiv.org/abs/2403.06764)
- SparseVLM reports 54% fewer FLOPs and 37% lower CUDA latency on LLaVA at 97% of accuracy — [SparseVLM 2410.04417 (abstract only)](https://arxiv.org/abs/2410.04417)
- Applied to OpenVLA on LIBERO (RTX 4090, bf16), neither one is faster than the base model:

  | Method | Latency (ms) | Avg success (%) |
  |---|---|---|
  | OpenVLA | 51.91 | 75.0 |
  | + FastV | 53.28 | 73.3 |
  | + SparseVLM | 83.39 | 64.7 |
  | + VLA-Cache | 31.83 | 74.7 |

  The paper's explanation: "these methods target long output sequences, whereas VLA models generate short action outputs" — [VLA-Cache 2502.02175 Table 2 (full text)](https://arxiv.org/html/2502.02175v2)
- ToMe merges similar tokens training-free and gives 2x ViT throughput at a 0.2-0.3% accuracy drop — [ToMe 2210.09461 (abstract only)](https://arxiv.org/abs/2210.09461). ToMe for SD merges up to 60% of tokens for up to 2x faster generation — [ToMe-SD 2303.17604 (abstract only)](https://arxiv.org/abs/2303.17604)
- EfficientVLA on CogACT, SIMPLER visual matching:

  | Config | FLOPs | Speed-up | Avg success (%) |
  |---|---|---|---|
  | baseline | 100% | 1.00x | 74.8 |
  | L=28, T=112 | 45.1% | 1.59x | 76.4 |
  | L=22, T=56 | 28.9% | 1.93x | 74.2 |
  | Random dropping, 112 tokens | 58.5% | 1.20x | 20.9 |

  L is retained LLM layers and T is visual tokens. The paper also notes that token pruning's "efficacy quickly diminishes as the system becomes memory-bound" — [EfficientVLA 2506.10100 Table 2 (full text)](https://arxiv.org/html/2506.10100v1)
- SP-VLA: 1.5x lossless on LIBERO and 2.4x on SimplerEnv, from token pruning plus model scheduling — [SP-VLA 2506.12723 (abstract only)](https://arxiv.org/abs/2506.12723). SpecPrune-VLA: up to 1.57x on LIBERO and 1.70x on real tasks — [2509.05614 (abstract only)](https://arxiv.org/abs/2509.05614). FlashVLA: -55.7% FLOPs and -36.0% latency at -0.7% success on LIBERO — [2505.21200 (abstract only)](https://arxiv.org/abs/2505.21200)
- APS-VLA (learned selector, frozen VLA): real-robot latency 137.25 to 93.25 ms (1.47x) at 61% vs 60% success — [2611.13030 (abstract only)](https://arxiv.org/abs/2611.13030). VLA-ACL prunes up to 87.5% of visual tokens for a 1.5x speed-up — [2610.08133 (abstract only)](https://arxiv.org/abs/2610.08133)
- A cross-GPU study found that token pruning saves little when removed tokens do not empty a GEMM tile, and that some points get slower. In eager mode, pruning "can also stop helping once CPU launches, rather than GPU work, set the latency". FastV-style selection also needs unfused attention, which adds its own cost — [Where Is VLA Inference Time Spent? 2611.06710 §4.2 (full text)](https://arxiv.org/html/2611.06710v1)

**Token pruning in WAMs (future-frame tokens under multi-step joint denoising)**
- CF-Prune (training-free, prunes future-frame tokens): 1.19-1.27x at 35% pruning with higher success; 1.29-1.33x at 50% within 1.0 point of baseline — [2610.19957 (abstract only)](https://arxiv.org/abs/2610.19957)
- Sparse-WAM (action-guided future-token selection): about 2.0x on FastWAM-Joint/LIBERO and 1.8x on Cosmos 3 Edge/RoboLab-120 over dense eager inference on an RTX 4090. It keeps all observation and action tokens — [2609.38984 (abstract; method section skimmed)](https://arxiv.org/abs/2609.38984)
- Efficient-WAM-RT downsamples only the future frames (192x160 vs 384x320 current), giving 4x fewer future tokens. On A800:

  | Future tokens | Clean / Rand. success (%) | Latency (ms) |
  |---|---|---|
  | 240 | 87 / 86 | 430 |
  | 126 | 85 / 84 | 396 |
  | 60 | 83 / 82 | 377 |

  [Efficient-WAM 2606.10040v3 Table 4b (full text)](https://arxiv.org/html/2606.10040v3)

**Tactile token reduction (the specific question)**
- DexTacWAM's "finger- and pose-aware tactile compressor" maps five per-finger VAE latent grids into one per-hand grid. At each spatio-temporal cell, self-attention pools 1 hand query and 5 finger tokens. The paper says this "reduces computational cost, yielding 2.26x faster training and 1.29x faster inference". Contact-recall retention @9 is 0.894 for the full compressor vs 0.629 for cross-attention pooling — [DexTacWAM 2609.24976 §3.2, Table 3, A.5 (full text)](https://arxiv.org/html/2609.24976v1). It merges across fingertip streams, not patches within one pad. Its backbone is Genie Envisioner-sized (2B WM + 160M AE), the same lineage as VTAM's code — [DexTacWAM A.2](https://arxiv.org/html/2609.24976v1); [VTAM memory_utils.py header "From Genie-Envisioner"](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/utils/memory_utils.py)
- TacDyn-WAM: TacRep feature maps are average-pooled to 32 context tokens per sensor. A "Compact Attentive Pooler" compresses the AnyTouch2 output ("several hundred tokens per sensor") into 10 tokens, exposed "only as keys and values". The tactile expert is 0.4B and takes 80 tokens per sensor — [TacDyn-WAM 2610.00638 §2.3-2.4 (full text, sections)](https://arxiv.org/html/2610.00638v1). No latency ablation of the pooling was found in the passages read.
- An ICASSP 2026 visuo-tactile paper uses "Importance-aware Token Retention" that "prunes non-salient tokens" at inference. The abstract does not say which modality, gives no retention ratio or timing, and evaluates representation tasks, not a policy — [Ruan et al., ICASSP 2026, eprints record (abstract only; PDF not parsed)](https://eprints.gla.ac.uk/378316/)
- Touch in the Wild masks most tactile patches during pretraining. That is a training-time masking step, not inference pruning — [2507.15062 (abstract only; search snippet for the masking detail)](https://arxiv.org/abs/2507.15062)

### Inferences
**VTAM cost model (estimates from config and code; used by every question)**
- WM FLOPs: about 67M params per layer x 28 = 1.9B. At 864 rows, one pass is about 3 TFLOP (**estimate**). 35 ms then means about 85 TFLOPS achieved, and time scaled almost linearly with rows (864 to 576 rows: 35 to 26 ms; linear predicts 23 ms plus overhead). So the WM pass is plausibly **compute-bound**.
- AE FLOPs per step (54 action tokens, width 512, 864 WM rows, 28 layers), about 115 GFLOP in total (**estimate**):
  - K/V projections of the WM buffer, 2048 to 512, recomputed each step: about 101 GFLOP
  - everything else: about 14 GFLOP

  At about 50% of 4090 tensor throughput this is about 1-2 ms per step, yet the measured step takes about 19-20 ms. So about 90% of AE time is outside GPU math, mostly launches and small kernels (**estimate**). This matches π0.5 on an RTX 4090 at 19 ms per step in eager vs 2.3 ms with compilation and graphs ([2611.06710 Table 4](https://arxiv.org/html/2611.06710v1)). The lab's measurement agrees: removing 288 of 864 rows, a third of the AE's K/V tokens, saved only the WM's 9 ms ([REPORT.md](../../REPORT.md)).
- Consequence: before compilation, VAE + WM is about 21% of the call and token axes are capped near that. After compilation the AE shrinks several-fold, and VAE + WM become an estimated 50-70% of the call. Token axes matter only after compilation.

**Axis cards**

*Axis 1a: WM token pruning or merging (random, attention-guided, ToMe)*
- **VTAM application:** prune or merge rows before the WM blocks. Fewer rows also shrink the AE's per-step K/V work.
- **Expected speed-up (estimate):**
  - Removing a whole view or all future rows: 9 ms (measured), 4% of an eager call.
  - 50% of all rows: about 15-17 ms of WM time, 6-7% eager.
  - After compilation, the same cuts are about 15-25% of the call.
- **Tactile WAM varied it?** Whole-stream merging only (DexTacWAM, TacDyn-WAM). Within-pad patch pruning: **none found**.
- **Cheapest test:** timing only, a latency-vs-row-count curve with random rows dropped (864/720/576/432) under eager and compiled modes. This follows 2611.06710's random-selection method. Look at accuracy only if the compiled curve shows ≥10% call savings. About 0.05 GPU-h.
- **Contact risk:** high for GelSight. Contact appears as a small, transient patch. Similarity or attention criteria built for static scenes would drop pre-contact gel patches exactly at onset. Static VLA-Cache reuse alone cost 10 points on LIBERO-Spatial (84.4 to 74.2) until task-relevant tokens were exempted ([VLA-Cache Table 1](https://arxiv.org/html/2502.02175v2)).

*Axis 1b: modality-specific reduction (GelSight rows only)*
- **VTAM application:** GelSight is 288 of 864 rows. In non-contact frames the gel image is near-uniform, which suits merging; dropping it entirely is the measured 9 ms bound.
- **Expected speed-up:** ≤9 ms eager (measured bound), about 10-15% of a compiled call (**estimate**).
- **Cheapest test:** ToMe-merge only the GelSight memory rows to 48/96/144 and measure the action change against the sampler noise floor on chip and wipe, with the C-001 harness.
- **Contact risk:** C-004 found current-touch rows no more influential than same-size camera rows in open loop ([results/cd/README.md](../../results/cd/README.md)). Open-loop risk therefore looks low, but closed-loop onset and slip response are untested.

*Axis 1c: future-row pruning (CF-Prune, Sparse-WAM)*
- **VTAM application:** these methods target future tokens reprocessed across many video denoising steps. VTAM processes future rows once, so the bound is the measured 9 ms for all future slots, and the axis is already almost exhausted.

### Gaps
- No paper found that prunes or merges patches within a single GelSight or other optical tactile image inside a WAM or VLA (searched 2025-2026; not exhaustive).
- The ICASSP visuo-tactile token-retention paper's numbers and pruned modality are unknown; its PDF could not be parsed here.
- TacDyn-WAM's speed effect of pooling 10 or 32 tactile tokens, rather than hundreds, was not found in the passages read.
- The AE launch-bound diagnosis is an estimate from FLOP counts and the 9 ms result. A profiler trace (kernel count and GPU idle share per AE step) would confirm it.

## Q2. KV or feature caching across replans and frames; how much is static between control steps

### Takeaway
VTAM already caches WM features across its 10 action steps. Two exact (lossless) caches remain unused:
1. The AE recomputes its K/V projections of the same buffer at every step.
2. The VAE re-encodes all 12 memory images per call although 9 are unchanged.

Cross-call reuse of WM features (the VLA-Cache style) is approximate for a bidirectional DiT. In WAMs it has cost 1-6 points of success.

### Cited Findings
**VTAM code facts**
- The AE's cross-attention calls `attn.to_k(encoder_hidden_states)` / `attn.to_v(...)` on every call, with no cache in the processor. `_build_action_kv` also runs per block on every step — [ltx_attention_processor.py L639-640](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/ltx_models/ltx_attention_processor.py); [transformer_ltx_multiview.py](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/ltx_models/transformer_ltx_multiview.py).
- The VAE encodes every memory frame of every view as a separate 1-frame clip, `(bv t) c h w`, on every call — [custom_pipeline.py L751-761](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/pipeline/custom_pipeline.py)
- The deploy window keeps `n_prev=4` frames. Each call either overwrites only the last frame or, at the threshold, pops the oldest, moves the previous current frame back and appends the new one — [MVActor.py L294-309](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/web_infer_utils/MVActor.py)
- The deploy path passes `noise_seed=42`, which seeds the action and video generators and sets the VAE to `argmax` (deterministic) — [MVActor.py](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/web_infer_utils/MVActor.py); [custom_pipeline.py L752, L764-768, L816-819](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/pipeline/custom_pipeline.py)
- WM self-attention is bidirectional (`is_causal=False`, `video_attention_mask = None`) — [transformer_ltx_multiview.py L132](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/ltx_models/transformer_ltx_multiview.py); [custom_pipeline.py L820](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/pipeline/custom_pipeline.py)

**Cross-frame reuse in VLAs**
- VLA-Cache reuses KV of raw-pixel patches whose cosine similarity to the previous frame exceeds τ=0.996, keeping the top-k=100 most stable of 256 OpenVLA tokens. So at most 39% are reused, minus task-relevant tokens (τ_task=0.5); the real robot uses τ=0.85. Results:
  - OpenVLA LIBERO: 51.91 to 31.83 ms at 75.0 to 74.7% success.
  - OpenVLA-OFT: 79.05 to 62.59 ms, 96.8 to 97.4%.
  - Naive static reuse without the relevance filter drops LIBERO-Spatial from 84.4 to 74.2%.

  [VLA-Cache 2502.02175 Tables 1-2, §E (full text)](https://arxiv.org/html/2502.02175v2)
- TTF-VLA fuses past and current visual tokens via pixel-difference and attention cues, and finds that "selective Query matrix reuse ... enhances rather than compromises performance" (+4.0 points LIBERO). This is an accuracy method, not a speed method — [2508.19257 (abstract only)](https://arxiv.org/abs/2508.19257)
- SpecPrune-VLA: "input images in consecutive steps exhibit high similarity" — [2509.05614 (abstract only)](https://arxiv.org/abs/2509.05614)

**Reuse in WAMs**
- RealtimeWAM refreshes observation positions whose mean absolute RGB change exceeds a threshold, fills the rest from a feature-change ranking up to hardware "execution capacities", and reuses FFN outputs for the other positions. Attention is fully recomputed.
  - OpenWAM capacities are 16, 80 and 120 tokens; full refresh is included in the set, so 120 is presumably the full count (inferred).
  - Token reuse on top of graphs, compilation and parallel execution: FastWAM 33.52 to 29.47 ms, OpenWAM 223.27 to 217.24 ms.
  - OpenWAM/RoboTwin ablation: no reuse gives 93.8% at 72.10 ms vs 93.4% at 63.76 ms with reuse. Random positions (same count) give 91.3%.

  [RealtimeWAM 2610.10079 §3.3, Tables 2-3, App. (full text)](https://arxiv.org/html/2610.10079v1)
- VLA-Cache transferred to WAMs, closed-loop sim, compiled baselines:

  | Model | Native SR / latency | + VLA-Cache SR / latency |
  |---|---|---|
  | FastWAM | 82.77% / 214.33 ms | 77.20% / 115.55 ms |
  | OpenWAM | 87.94% / 672.83 ms | 86.10% / 400.26 ms |

  [RealtimeWAM Table 1](https://arxiv.org/html/2610.10079v1)
- Faster-WAM "computes future representations once and reuses them through cached intermediate representations during action denoising". Using one video step for the cached context is best: 73.57% LIBERO-Plus at 1 video step vs 68.33% at 10 — [Faster-WAM 2608.04404 §Efficient Inference, App. table (full text)](https://arxiv.org/html/2608.04404v1)
- Efficient-WAM-RT runs 2 video and 10 action steps: video updates at the first two action iterations, and the remaining eight reuse "cached video keys and values". [10,10] 87.1% vs [2,10] 86.3%; latency about 430 to 139 ms (A800) — [Efficient-WAM Table 7 (full text)](https://arxiv.org/html/2606.10040v3)

**Tactile WAMs that cache**
- TacPAC runs one extra clean pass after planning and stores per-layer K/V of the tactile views and action tokens. "Visual keys are not retained." A tactile expert then corrects the unexecuted chunk from each new tactile image against that cache.
  - Chunk generation (10 flow steps) 628.6 ms; cache prefill 62.6 ms; one correction 30.4 ms ("20.7x cheaper than regenerating the chunk").
  - Real-robot average success 22% (vision-only base) to 64%. Ablation: "w/o tactile cache" 47% vs 64%.

  [TacPAC 2609.05266 §3.2, Table 2, ablation (full text, sections)](https://arxiv.org/html/2609.05266v1)
- VT-WAM's "visual-cache inference mode" keeps "the current visual observation ... as a first-frame anchor" and removes future visual prediction; only tactile and action latents are denoised. No latency is reported. Real-world control uses this mode; analysis uses joint mode — [VT-WAM 2607.02503 §III-D-2 (full text)](https://arxiv.org/html/2607.02503v1)
- Dream-Tac's diffusion-step cache computes the full forward only at steps 1 and 3 of 10 and reuses cached results otherwise. Peel Cucumber stays at 85% success while latency falls from 1109 to 619 ms (1.8x) on A800. The paper measures adjacent-step cosine similarity as "consistently high" — [Dream-Tac 2606.08737 §4, App. B.2 (full text)](https://arxiv.org/html/2606.08737v1)

### Inferences
**Static fraction between consecutive VTAM calls (from code; not measured)**
- At the input, per view, 3 of 4 memory latents are byte-identical to the previous call. That holds both when the last frame is overwritten and when the window slides, because the moved frame was encoded last call. The 2 future latent frames start from the same seeded noise.
- So about 144 of 864 rows (17%) change at the input per call.
- Hidden states of all rows still change, because attention is bidirectional. A window slide also shifts RoPE time positions, which invalidates post-RoPE K caches.
- For comparison, VLA-Cache reuses ≤39% of tokens and RealtimeWAM refreshes about 13-100% per request.

**Axis cards**

*Axis 2a: cache the AE's cross-attention K/V across the 10 steps (exact)*
- **VTAM application:** compute `to_k`/`to_v` and `_build_action_kv` once per layer at step 0 and reuse them. The other researcher's step count is untouched; this changes only how tokens are read.
- **Expected speed-up (estimate):** removes about 88% of AE math per step.
  - Eager (launch-bound): about 10-30 ms of AE time.
  - After compilation, when math dominates: about 1 ms per step, so about 10 ms of a compiled call.
- **Tactile WAM varied it?** Not as such. Faster-WAM and Efficient-WAM cache K/V; VTAM caches hidden states, not K/V.
- **Cheapest test:** CPU unit test that cached and uncached outputs match within bf16 tolerance, then a 4090 timing run (minutes).
- **Contact risk:** none (exact). Check only that `action_kv_rmsnorm` and any timestep-dependent K/V path are step-invariant.

*Axis 2b: VAE latent cache for memory frames (exact)*
- **VTAM application:** encode 3 new images per call instead of 12.
- **Expected speed-up (estimate):** VAE 18 to about 5-9 ms, saving about 9-13 ms (4-5% eager, about 10-15% compiled). This assumes VAE time scales with batch, which is unverified.
- **Tactile WAM varied it?** **None found**. Long-WAM's "streaming observation encoding" is the nearest vision analogue ([2610.10528](https://arxiv.org/html/2610.10528v1)).
- **Cheapest test:** CPU test of the window bookkeeping plus a latent-equality check, then 4090 timing.
- **Contact risk:** none, given `argmax` VAE sampling.

*Axis 2c: cross-call WM feature reuse (VLA-Cache or RealtimeWAM FFN reuse on unchanged rows)*
- **VTAM application:** FFNs are about half the WM FLOPs, and 83% of input rows are unchanged.
- **Expected speed-up (estimate):** upper bound about 14 ms; realistic 5-10 ms, since attention stays full and the slide/RoPE positions need refreshing.
- **Tactile WAM varied it?** **None found**.
- **Cheapest test:** offline, using buffers the C-001 harness already saves (feats.npz on the RunPod volume): per-layer cosine similarity of rows between consecutive calls, split by view and by the contact proxy. CPU only, if consecutive-call buffers exist; otherwise a short 4090 run.
- **Contact risk:** medium-high. GelSight rows change exactly at contact. Reuse must use a gel-specific change threshold, because RGB-change selection would miss gel changes. The WAM transfers lost 1.8-5.6 points (above).

*Axis 2d: TacPAC-style correction against cached tactile+action KV*
- **VTAM application:** run full VTAM calls less often, and between them run a light tactile corrector over cached WM rows. VTAM's latefuse KV-append path is architecturally close. This is a control-rate lever that needs a trained corrector.
- **Expected cost per correction (estimate):** about one AE pass, about 19 ms eager or about 2-8 ms compiled.
- **Contact risk:** this axis targets contact, so the risk is low, but it needs new training data at execution offsets.

*Axis 2e: diffusion-step caching (Dream-Tac, TeaCache)*
- Already exhausted for VTAM's WM, which is a single pass. The AE-side version belongs to the sampler researcher.

### Gaps
- No measured fraction of static GelSight patches between consecutive control steps was found in any paper. VTAM's 17% input-change figure comes from code reading.
- How much VTAM's buffer rows change between consecutive calls in hidden-state space is unmeasured.
- Whether Faster-WAM's reuse is exact or approximate across steps was not checked in detail.

## Q3. Early exit, layer skipping, intermediate-layer readout, and depth or width pruning of the WM

### Takeaway
VTAM cannot exit the WM early: the late layers 19-27 are the ones that carry about 80% of each view's effect on actions. The applicable version is the reverse, Faster-WAM's SparseMoT: the AE reads WM features at fewer layers. Faster-WAM measured 339 to 252 ms from this change and better out-of-distribution success at stride 4. Depth or width pruning of the WM with distillation (Efficient-WAM: 30 to 12 layers, 5B to 0.8B, no success loss) works for video WAMs but needs retraining. For VTAM it saves at most about 17 ms.

### Cited Findings
- VTAM C-002: late layers 19-27 carry 0.78 [0.65, 0.83] (chip) and 0.80 [0.72, 0.88] (wipe) of the all-layers current-touch effect, above every random 9-layer group. The early-layer share is 0.04 (chip) and 0.29 (wipe). C-004: late layers carry 0.65-0.86 of every view's effect — [REPORT.md](../../REPORT.md); [results/cd/README.md](../../results/cd/README.md) (open-loop).
- Faster-WAM SparseMoT restricts the video reads of the action pathway to a fixed layer stride. Interval KV-Fusion takes a softmax-weighted sum of the video K/V within each interval, "without increasing attention complexity".
  - Stride sweep, LIBERO-Plus average: 69.78% (dense) / 71.65% (2) / 73.57% (4) / 71.05% (7) / 70.05% (14).
  - Latency (L20, bf16, 10 action steps): w/o SparseMoT 339.00 ms vs 252.00 ms with it. Removing KV-Fusion changes latency by under 1 ms.
  - Component latency:

    | Model | VAE (ms) | Visual (ms) | Action (ms) | Overall (ms) |
    |---|---|---|---|---|
    | Fast-WAM | 10.47 | 27.67 | 276.56 | 320.97 |
    | Faster-WAM | 10.55 | 43.04 | 192.11 | 252.95 |
    | Joint-WAM | | | | 559.84 |

  [Faster-WAM 2608.04404 §SparseMoT, Interaction Sparsity, Table 1, App. latency (full text)](https://arxiv.org/html/2608.04404v1). Closed-loop simulation.
- Efficient-WAM builds a 12-layer, 2048-wide, 16-head video expert from WAN-2.2-5B (30 layers) by structured slicing, keeping anchor layers 1, 4, 8, 14, 20, 30 and others, plus hidden-state and motion distillation. Results on A800, RoboTwin (100 trials per task):

  | Variant | Params | Clean / Rand. (%) | Latency (ms) |
  |---|---|---|---|
  | Full WAN | 5B | 86.4 / 85.5 | 2013 |
  | Compact, random init | 0.8B | 69 / 68 | 432 |
  | Compact, sliced, no distillation | 0.8B | 82 / 81 | 426 |
  | Efficient-WAM (sliced + distilled) | 0.8B | 87 / 86 | 430 |

  [Efficient-WAM Table 4a (full text)](https://arxiv.org/html/2606.10040v3)
- GR00T N1: "using middle-layer instead of final-layer LLM embeddings resulted in both faster inference speed and higher downstream policy success rate"; it uses the 12th layer for GR00T-N1-2B — [GR00T N1 2503.14734 (full text, passage)](https://arxiv.org/html/2503.14734v2)
- SmolVLA, LIBERO average by number of VLM layers kept: N=8: 75.0, N=16: 78.5, N=24: 79.5, N=32: 80.3; skipping every second layer: 75.5. "Skipping layers from a large VLM ... yields better results than downsizing the VLM" — [SmolVLA 2506.01844 Table 8 (full text)](https://arxiv.org/html/2506.01844v1)
- DeeR-VLA (dynamic early exit): 5.2-6.5x lower LLM compute and 2-6x lower GPU memory on CALVIN "without compromising performance" — [2411.02359 (abstract only)](https://arxiv.org/abs/2411.02359). MoLe-VLA (router-based layer skipping with self-distillation): up to 5.6x lower compute and +8% mean success on RLBench — [2503.20384 (abstract only)](https://arxiv.org/abs/2503.20384)
- EfficientVLA prunes LLM layers 32 to 28 or 22 training-free, as part of its 1.59-1.93x (Q1 table) — [EfficientVLA Table 2](https://arxiv.org/html/2506.10100v1)
- VPP conditions an inverse-dynamics policy on "predicted future representations inside VDMs" rather than on denoised video — [VPP 2412.14803 (abstract only)](https://arxiv.org/abs/2412.14803)
- PAB broadcasts attention outputs across diffusion steps, up to 10.5x on video DiTs — [2408.12588 (abstract only)](https://arxiv.org/abs/2408.12588). This is cross-step reuse, not applicable to a single WM pass.

### Inferences
*Axis 3a: SparseMoT-style reading of fewer WM layers by the AE*
- **VTAM application:** keep cross-attention only at layers 19-27, or at a stride of 3-4, optionally with Interval KV-Fusion for the skipped layers. The WM still runs all 28 layers. The AE skips attn2 and the K/V build at the other layers, and the WM no longer needs to buffer them.
- **Expected speed-up (estimate):**
  - Eager: cross-attention plus K/V build is about a third of each AE block's kernels, and removing it at 19 of 28 layers saves about 20-25% of AE time, about 40-50 ms (17-20% of the call).
  - Compiled: since K/V projections dominate compiled AE math, this also saves about 2/3 of that, about 10-20 ms.
- **Tactile WAM varied it?** **None found.** C-002/C-004 (the lab) is the only layer localization on a tactile WAM.
- **Cheapest test:** training-free. Zero attn2's output at layers 0-18 in the frozen checkpoint and measure the action change against the noise floor on chip and wipe with the C-001 harness (about 0.1 GPU-h). If within noise, time it. If not, short stage-2 fine-tuning with the sparse pattern, which is how Faster-WAM trains.
- **Contact risk:** medium. Wipe's early-layer share is 0.29, so early cross-attention may carry wipe-specific contact force cues, and the residual stream was trained with all 28 reads.

*Axis 3b: early exit of the WM*
- **Not applicable as-is.** The AE needs the late WM layers (C-002). An early exit that feeds the AE only from layers ≤18 contradicts the localization. GR00T's and SmolVLA's middle-layer results come from VLM backbones, not video-DiT WMs.

*Axis 3c: depth or width pruning plus distillation of the WM (Efficient-WAM recipe)*
- **VTAM application:** a 14-layer WM would cut the 35 ms pass to about 17 ms, and the AE would read 14 layers.
- **Expected speed-up (estimate):** about 17 ms eager (7%), about 20% compiled. Requires stage I and stage II retraining.
- **Tactile WAM varied it?** **None found.**
- **Cheapest test:** none cheap. The minimum is slicing every second layer, distilling against the current WM's per-layer buffers on the released episodes, and re-running C-001-style open-loop checks.
- **Contact risk:** high. The late layers build the touch-relevant features. Efficient-WAM's no-loss result is for RoboTwin vision tasks.

### Gaps
- Whether VTAM's AE needs early-layer reads for contact onset in closed loop is unknown; C-002 is open-loop and 3 episodes per task.
- DeeR-VLA and MoLe-VLA latency, as opposed to FLOPs, was not read (abstract only).
- No WM depth-pruning result exists for any tactile WAM.

## Q4. Memory-frame count, spatial and temporal resolution, and VAE cost

### Takeaway
Fewer memory frames or a lower resolution each cut at most about 9 ms of VTAM's WM pass, and both need retraining. The exact VAE latent cache (Q2b) gets similar savings for free. No published lightweight encoder exists for LTX-Video; the fast VAEs are decoders, and VTAM does not decode at inference.

### Cited Findings
- VTAM uses 4 memory frames, each encoded as its own single-frame latent, and 2 future latent frames from a 9-frame chunk. The grid is 6x8 per view at 192x256 — [stage2_vtam.yaml](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/configs/real_world/chip_pick_and_place/stage2_vtam.yaml); [custom_pipeline.py](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/models/pipeline/custom_pipeline.py); [MVActor.py chunk computation](https://github.com/PLAN-Lab/VTAM/blob/10f673199d14107b5a37b55f722a038fa1a8fc52/web_infer_utils/MVActor.py). The VTAM paper reports no ablation of memory frames, future frames, resolution or layer count — [VTAM (full text)](https://arxiv.org/html/2603.23481v2)
- The LTX-Video VAE compresses 32x32x8 pixels per token (1:192) — [LTX-Video 2501.00103 (abstract only)](https://arxiv.org/abs/2501.00103)
- Long-WAM: "8x more history raises RTX 5090 latency 3.2x (107.4 to 341.0 ms)"; 74.6 ms without history. On RoboCasa GR-1, longer context helps with autoregressive pretraining (63.3 to 78.7%), "whereas a bidirectionally pretrained initialization shows no net gain" — [Long-WAM 2610.10528 (full text, passages)](https://arxiv.org/html/2610.10528v1)
- MemoryWAM (recent frames + anchor frames + gist tokens) claims lower latency and memory than persistent-memory WAMs — [2606.20562 (abstract only)](https://arxiv.org/abs/2606.20562). MaP-WAM keeps the executor context fixed — [2609.11561 (abstract only)](https://arxiv.org/abs/2609.11561)
- Efficient-WAM's future-resolution ablation (future tokens 240 to 60: 430 to 377 ms, -4 points) is tabulated in Q1 — [Efficient-WAM Table 4b](https://arxiv.org/html/2606.10040v3)
- Faster-WAM VAE encode is 10.5 ms of 253 ms (L20) — [Faster-WAM Table 1](https://arxiv.org/html/2608.04404v1)
- Flash-VAED (decoder pruning and distillation for Wan and LTX-Video VAEs): about 6x decoder speed-up, reconstruction up to 96.9% — [2602.19161 (abstract only)](https://arxiv.org/abs/2602.19161). Turbo-VAED keeps the encoder frozen and distills a mobile decoder — [2508.09136 (abstract only)](https://arxiv.org/abs/2508.09136)
- TAEHV offers tiny video autoencoders "cheaper (in time & memory) than the full-size video VAEs", with weights listed for Wan 2.1/2.2 and LTX-2 — [TAEHV GitHub (search snippet, not opened)](https://github.com/madebyollin/taehv)
- In VTAM, feeding frozen-VAE tactile features straight to the AE (bypassing tactile world modeling) "fails on every tested task" (0% on Chip, Wipe, Hanoi) — [VTAM (full text)](https://arxiv.org/html/2603.23481v2)

### Inferences
*Axis 4a: memory frames 4 to 2*
- **VTAM application:** rows go from 864 to 576 per layer (3 views x 4 frames x 48), with VAE encodes from 12 to 6 if uncached.
- **Expected speed-up (estimate):** WM about 9 ms, matching the measured 576-row case. VAE about 9 ms if Q2b is not used, overlapping with it otherwise. About 4-7% eager. Needs stage-2 retraining for the new position layout.
- **Tactile WAM varied it?** **None found.**
- **Cheapest test:** train-free probe first. Duplicate the most recent memory frame into the 2 oldest slots and measure action change against the noise floor. This tests reliance on history without retraining.
- **Contact risk:** medium. Slip and force build-up are temporal GelSight cues. The weak hint against this comes from Long-WAM: bidirectional initializations gain little from history, and LTX is bidirectional.

*Axis 4b: lower spatial resolution*
- **VTAM application:** 6x8 is already coarse for GelSight; 3x4 would erase contact geometry (inference). For cameras, downsampling only the future frames follows Efficient-WAM.
- **Expected speed-up (estimate):** ≤6-7 ms (192 future camera rows to 48), and it needs retraining.
- **Tactile WAM varied it?** **None found.**
- **Contact risk:** high for GelSight, low for future camera rows.

*Axis 4c: lighter VAE encoder*
- **VTAM application:** no off-the-shelf LTX-Video-latent encoder was found. TAEHV's LTX-2 weights target a different latent space (inferred).
- **Expected speed-up (estimate):** ≤18 ms bound. Not worth it when the exact cache (Q2b) gives about 9-13 ms. Asynchronous encoding of the newest frame during chunk execution (Long-WAM-style streaming) would hide the rest.
- **Contact risk:** a cheaper GelSight encoder may lose fine deformation, and VTAM's ablation shows the tactile path is fragile.

### Gaps
- VAE time vs batch size (12 vs 3 images) on the 4090 is unmeasured.
- Long-WAM's memory-latency numbers are for a causal AR model with streaming encoding; the transfer to bidirectional LTX is not established.

## Q5. Quantization and compilation for DiT and VLA policies

### Takeaway
Compilation with CUDA graphs is the largest world-model-side lever for VTAM. The VTAM paper itself reports 588 ms eager vs 145 ms compiled per chunk (L40S, 10 Euler steps), 4.06x, and VTAM's AE has the launch-bound signature that compilation fixes. Quantization (FP8/INT8) helps only compute-bound GEMMs, here the 864-row WM pass. It should be stacked after compilation and evaluated closed-loop, because measured gains change sign across hardware and compile modes.

### Cited Findings
- VTAM Table 8 (one L40S, BF16, batch 1, per chunk):

  | Model | Eager (ms) | Compiled (ms) | UniVTAC avg (%) |
  |---|---|---|---|
  | VTAM | 588 | 145 | 83.4 |
  | Fast-WAM | 548 | 127 | 48.0 |
  | Tactile-VLA | 364 | 230 | 45.4 |
  | FTP-1 | 345 | 187 | 64.8 |
  | N0-VTLA | 335 | 225 | 83.1 |
  | N0-TWAM | 3,393 | 5,136 | 84.5 |
  | LingBot-VA | 9,380 | 10,404 | 31.4 |

  Compiled is slower than eager for N0-TWAM and LingBot-VA. The compile method is not named. On the real robot, five Euler steps take 141 ms per chunk — [VTAM 2603.23481 Table 8 (full text)](https://arxiv.org/html/2603.23481v2)
- RealtimeWAM cumulative stages (RTX 4090, bf16, batch 1, full 10F request, closed-loop rollouts):

  | Stage | FastWAM (ms) | OpenWAM (ms) |
  |---|---|---|
  | Native | 214.33 | 672.83 |
  | + CUDA Graph | 104.09 | 524.69 |
  | + Compile | 99.68 | 450.90 |
  | + Parallel execution | 33.52 | 223.27 |
  | + Token reuse | 29.47 | 217.24 |

  Full method: FastWAM 24.09 ms (8.90x), 82.75% vs 82.77% native success — [RealtimeWAM 2610.10079 Tables 1-2 (full text)](https://arxiv.org/html/2610.10079v1)
- One denoising step on an RTX 4090, eager / compiled with graphs:

  | Model | One step (ms) | Rest of the inference (ms) |
  |---|---|---|
  | π0.5 | 19 / 2.3 | 61 / 32 |
  | SmolVLA | 37 / 2.6 | 55 / 55 |
  | GR00T N1.7 | 27 / 8.3 | 52 / 51 |

  "In eager execution, small action heads issue many short kernels, leaving the GPU waiting for CPU launches." Compiling GR00T on Jetson Thor lengthens steps. In 29 of 32 flow-model comparisons, eager-measured percentage savings did not carry over after compilation — [2611.06710 Table 4, §4-5 (full text)](https://arxiv.org/html/2611.06710v1)
- Same study, on quantization:
  - Weight-only int8/int4 speeds memory-bound stages such as decode. FP8 and int8-compute speed dense prefill GEMMs "with enough tokens".
  - FP8 needs FP8 tensor cores (absent on A10G).
  - Static FP8 is fastest only under compilation; under graphs alone it was the slowest (33.5 vs 31.0-31.5 ms for OpenVLA-OFT on H100).
  - Holding one CUDA graph per token-count shape reserves extra memory pools (11-13 GB at batch 8 for four pruning levels).

  [2611.06710 §4.1-4.2 (full text)](https://arxiv.org/html/2611.06710v1)
- FoldQuantVLA (W4A4 via TensorRT plugins in the language backbone and the iterative action expert): 1.25-1.52x over floating-point TensorRT on desktop and 1.20-1.33x on Orin. Keeping two projection types at W8A8 raised GR00T N1.7 real-robot success from 80.0% to 92.5% over 80 trials, for 1 ms extra latency — [2609.24433 (abstract only)](https://arxiv.org/abs/2609.24433)
- A SmolVLA ONNX study found that the "requested-INT8" artifact was byte-identical to an FP32 graph, and that faster ONNX variants dropped LIBERO-Spatial success from 70% to 40-41% — [2609.14146 (abstract only)](https://arxiv.org/abs/2609.14146)
- SQIL: 4-bit weight QAT of a VLA, with saliency weighting of "mission-critical states", gives up to 2.5x speed-up on an edge GPU — [2505.15304 (abstract only)](https://arxiv.org/abs/2505.15304). BitVLA (1.58-bit) matches OpenVLA-OFT with 4.4x lower end-to-end latency — [2506.07530 (abstract only)](https://arxiv.org/abs/2506.07530)
- Video and image DiTs:
  - ViDiT-Q W8A8 gives 1.4-1.7x end-to-end latency — [2406.02540 (abstract only)](https://arxiv.org/abs/2406.02540)
  - SVDQuant W4A4 gives 3.0x over W4A16 on a laptop 4090 (FLUX 12B) — [2411.05007 (abstract only)](https://arxiv.org/abs/2411.05007)
  - SageAttention's 8-bit attention reaches about 2.1x FlashAttention2 OPS — [2410.02367 (abstract only)](https://arxiv.org/abs/2410.02367)
  - Sparse VideoGen gives 2.28-2.33x through sparse attention on long videos — [2502.01776 (abstract only)](https://arxiv.org/abs/2502.01776)
- Video-DiT step-feature caches: TeaCache up to 4.41x — [2411.19108 (abstract only)](https://arxiv.org/abs/2411.19108); ToCa 2.36x on OpenSora — [2410.05317 (abstract only)](https://arxiv.org/abs/2410.05317); TaylorSeer 5.00x on HunyuanVideo — [2503.06923 (abstract only)](https://arxiv.org/abs/2503.06923)

### Inferences
*Axis 5a: torch.compile (reduce-overhead) plus CUDA graphs over the AE loop and WM pass*
- **VTAM application:** static shapes already hold (864 rows, 54 actions, fixed views).
- **Expected speed-up (estimate):**
  - AE per step about 19-20 ms to about 2-8 ms, by analogy with π0.5 and GR00T rows on the same GPU, so AE 189-206 to about 25-80 ms.
  - WM 35 ms to about 28-33 ms (compute-bound, fusion only).
  - Call 242-260 to about 70-130 ms, about 2-3.5x, consistent with VTAM's own 4.06x on L40S.
  - This is the only axis with a reported tactile-WAM number.
- **Tactile WAM varied it?** Yes: VTAM Table 8, plus three tactile VLAs in the same table.
- **Cheapest test:** compile the existing pipeline on the 4090 and time it with the D-001 protocol (3 warmup + 10 timed). Compare actions to eager as a multiple of the noise floor. About 0.1 GPU-h.
- **Contact risk:** low; it is numerically near-identical. The trade-off is that a graph per shape fixes token counts, which conflicts with dynamic token pruning.

*Axis 5b: FP8/INT8 activation quantization of WM GEMMs (after 5a)*
- **VTAM application:** the WM is compute-bound at 864 rows, and the RTX 4090 (Ada) has FP8 tensor cores (from memory; unverified here).
- **Expected speed-up (estimate):** WM 35 to about 20-25 ms (ViDiT-Q-like 1.4-1.7x), saving 10-15 ms, about 15-20% of a compiled call. Little or no AE gain: its GEMMs run on 54 action tokens and are tiny, except the K/V projection, which Q2a removes.
- **Tactile WAM varied it?** **None found** for any tactile policy.
- **Cheapest test:** timing-only FP8 (torchao or ModelOpt) on the WM linear layers; then the open-loop action change against the noise floor on chip and wipe.
- **Contact risk:** medium. Quantization error may concentrate on rare contact states (SQIL's motivation), and FoldQuantVLA needed mixed precision to keep real-robot success.

*Axis 5c: quantized or 8-bit attention*
- Negligible for VTAM: attention is an estimated <6% of WM FLOPs at 864 rows.

### Gaps
- VTAM's paper does not name its compile method, and it gives no per-component compiled breakdown.
- The gap between VTAM's eager 588 ms (L40S, UniVTAC models) and the lab's 242-260 ms (RTX 4090, real-robot models) is unexplained. Candidate causes are GPU, host CPU, per-task configs, or whether text encoding is included; all unverified.
- No FP8 or INT8 result for a video-DiT WAM, tactile or not, with closed-loop success was found.

## Q6. Flash-WAM, Efficient-WAM and VT-WAM, plus the other tactile WAMs' inference modes: what each one changes

### Takeaway
- **Flash-WAM:** changes only the training loss. It step-distills both streams of LingBot-VA to 1 video and 1-2 action steps (23x). Its video half buys VTAM nothing, because VTAM's video is already a single pass; the action half belongs to the sampler researcher.
- **Efficient-WAM:** stacks a distilled 0.8B 12-layer video expert, quarter-token future latents, and 2 video / 10 action steps with K/V caching, for 98 ms per chunk on a 4090.
- **VT-WAM:** its "visual-cache mode" drops future camera prediction but keeps future tactile denoising. It reports no latency.

None of the three uses tactile token reduction.

### Cited Findings
**Flash-WAM 2606.05254**
- What changes:
  - Teacher LingBot-VA at 25 video / 50 action steps (RoboTwin), 20/50 (LIBERO) and 33/10 (real robot); student at 1/2 or 1/1.
  - Video keeps the standard consistency function; the action stream uses f(x,σ) = x − σ·v (linear-gradient scaling); SNR shifts s_v=5.0, s_a=1.0.
  - "changes only the training loss", requiring "no change to the architecture or to the per-step compute".
  - KV caching is not discussed.

  [Flash-WAM (full text)](https://arxiv.org/html/2606.05254v2)
- Speed: per-chunk latency from 8.1 s to 348 ms on one L40S in the abstract ([abstract](https://arxiv.org/abs/2606.05254)). The HTML body is reported to say 347 ms (read through the fetch tool; minor inconsistency). Speed-ups are given as 19.0x and 23.3x (RoboTwin) and 13.7x and 16.8x (LIBERO). No per-component breakdown, precision or compile mode is reported — [Flash-WAM (full text)](https://arxiv.org/html/2606.05254v2)
- Success:

  | Setting | Teacher | Naive joint LCM | Flash-WAM |
  |---|---|---|---|
  | RoboTwin avg, 1v/2a | 91.25 | 23.97 | 85.54 |
  | RoboTwin avg, 1v/1a | 91.25 | 36.32 | 81.41 |
  | LIBERO avg | 98.6 | | 96.1 (1/2), 95.1 (1/1) |
  | Unitree G1 real robot, 1/2 | 66.7% (33/10 steps) | 40.0% (reduced steps, no distillation) | 60.0% |

  Real robot uses 20 rollouts × 3 tasks. Table 4 disagrees with Table 1 on the teacher and naive numbers. No tactile input — [Flash-WAM Tables 1-4 (full text)](https://arxiv.org/html/2606.05254v2)

**Efficient-WAM 2606.10040 (v3)**
- What changes:
  - Video expert sliced from WAN-2.2-5B (30 to 12 layers, width 2048, FFN 8192, 16 heads, 0.8B) with hidden-state and motion distillation.
  - Action expert has 12 layers at width 768; the whole model is about 1B.
  - "Token-sparse" means future frames are downsampled to 192x160 before VAE encoding, not tokens dropped; that gives 4x fewer future tokens. Whether it is trained at low resolution is not stated.
  - Video steps are cut to 2 while actions keep 10, with cached video K/V for the 8 action-only iterations.

  [Efficient-WAM (full text)](https://arxiv.org/html/2606.10040v3)
- Speed: 98 ms per 16-action chunk on an RTX 4090, vs π0.5 113.0 ms and Motus 3215.0 ms. Timing includes current-observation VAE encode and all denoising; it excludes T5, decode and transfer. Precision and compile mode are not stated. The A800 ablations are in Q1 and Q3. Closed-loop: RoboTwin 100 trials per task; real robot 20 trials × 5 tasks. No tactile input — [Efficient-WAM Tables 2, 4, 7 (full text)](https://arxiv.org/html/2606.10040v3)

**VT-WAM 2607.02503**
- Architecture: Wan2.2-5B visual backbone, with 1B-scale tactile and action DiT experts. Inputs are a 128x128 wrist RGB camera and two Xense sensors, each giving a 35x20 3-D deformation field at 30 Hz, encoded by a pretrained tactile VAE. 10 action steps; inference runs on a remote A100.
- Asymmetric MoT masks: visual queries cannot see tactile or action keys. Tactile queries see only the first-frame visual anchor. Action queries see the anchor plus the full tactile sequence.
- "Visual-cache inference mode": the current visual observation is the anchor, future visual prediction is removed, and only tactile and action latents are denoised. It is used for all real-world control; joint mode is used only for prediction analysis.
- No latency, FLOPs or with/without-mode comparison is reported. 71.67% average over 6 real tasks × 20 trials vs Fast-WAM 45.00%.

[VT-WAM §III-B, §III-D-2, Table I (full text)](https://arxiv.org/html/2607.02503v1)

**Other tactile WAMs' inference-time designs (for the "has any tactile WAM varied it?" column)**
- **VTAM:** one WM pass plus AE, eager vs compiled (Q5).
- **DexTacWAM:** tactile compressor 1.29x, plus a "single world-model forward pass without requiring fully denoised future observations" — [DexTacWAM](https://arxiv.org/html/2609.24976v1)
- **TacDyn-WAM:** a tactile expert that predicts multi-horizon futures "in a single forward pass", plus read-only compact tactile memory as K/V — [TacDyn-WAM](https://arxiv.org/html/2610.00638v1)
- **Dream-Tac:** step cache, 1.8x, plus FlashBias training 97 to 29 ms per iteration (H200) — [Dream-Tac](https://arxiv.org/html/2606.08737v1)
- **TacPAC:** cached tactile+action K/V, 30.4 ms correction — [TacPAC](https://arxiv.org/html/2609.05266v1)
- **Fast-WAM** (vision-only) skips future prediction at test time and reports 190 ms, over 4x faster than imagine-then-execute WAMs — [2603.16666 (abstract only)](https://arxiv.org/abs/2603.16666)

### Inferences
- **Flash-WAM for VTAM:** nothing on the WM side. Video is already one pass, with no denoising to distill. The modality-aware action parametrization is a sampler-side tool. Contact risk of the action half: Flash-WAM's real-robot drop (66.7 to 60.0% at 1/2) is non-trivial, and its tasks are not contact-rich.
- **Efficient-WAM for VTAM:**
  - Its K/V cache across action steps is the Q2a lever; VTAM caches hidden states but not K/V.
  - Its future-resolution cut is worth ≤7 ms here (Q4b).
  - Its WM slicing plus distillation is the Q3c lever (about 17 ms, retraining, high contact risk).
  - Its 4.7x WM speed-up (2013 to 430 ms) comes from a multi-step video branch, which VTAM does not have.
- **VT-WAM visual-cache for VTAM:** the analogue drops the future camera rows (192) and keeps future GelSight (96). Expected saving about 6 ms (**estimate**; the measured 9 ms for all future slots, scaled). The lab's C-001/C-003 found future-touch rows add little over current touch. So the opposite choice, dropping future GelSight and keeping cameras, is equally cheap and better supported for VTAM. Neither is a meaningful speed lever.

**Catalogue summary (VTAM, eager baseline 242-260 ms; all savings are estimates unless marked measured)**

| # | Axis | Exact? | Saving, eager | Saving, after compile | Retrain? | Contact risk | Cheapest test |
|---|---|---|---|---|---|---|---|
| 1 | Compile + CUDA graphs (5a) | ~yes | 110-190 ms (VTAM reports 4.06x on L40S) | n/a | no | low | D-001 timing + action-vs-noise check, ~0.1 GPU-h |
| 2 | Cache AE cross-attn K/V across steps (2a) | yes | 10-30 ms | ~10 ms | no | none | CPU equality test, then 4090 timing |
| 3 | VAE memory-latent cache (2b) | yes | 9-13 ms | 9-13 ms | no | none | CPU window test + latent equality |
| 4 | AE reads fewer WM layers, SparseMoT (3a) | no | 40-50 ms | 10-20 ms | maybe | medium (wipe early share 0.29) | zero attn2 at layers 0-18, C-001 harness |
| 5 | FP8 WM GEMMs (5b) | no | ~0 (AE-bound) | 10-15 ms | no | medium | timing-only FP8, then open-loop check |
| 6 | WM row pruning or merging; GelSight-only (1a/1b) | no | ≤9 ms measured (view); 15-17 ms at 50% of rows | 15-25% of call | no | high (GelSight onset) | latency-vs-rows curve, random drop |
| 7 | Cross-call WM FFN reuse (2c) | no | 5-14 ms | similar | no | medium-high | offline buffer-similarity analysis on CPU |
| 8 | Memory frames 4 to 2 (4a) | no | ~9 ms (+VAE) | ~9 ms | yes | medium | duplicate-frame probe |
| 9 | WM depth pruning + distillation (3c) | no | ~17 ms | ~17 ms | yes (I+II) | high | none cheap |
| 10 | Lower resolution (4b) | no | ≤7 ms | ≤7 ms | yes | high for GelSight | n/a |
| 11 | Drop future rows, VT-WAM-like (Q6) | no | 6-9 ms (9 ms measured for all) | same | yes | low-medium | done (D-001) |
| 12 | TacPAC-style tactile correction (2d) | no | control-rate lever (correction ≈ one AE pass) | 2-8 ms per correction | yes | targets contact | needs training data |
| 13 | WM early exit (3b) | n/a | not applicable (late layers carry ~80%) | | | | |

- The ordering is robust to the uncertainty in the estimates. Items 1-3 are training-free and lossless or nearly so, and together should take the eager call from about 250 ms to about 60-110 ms. Only after that do the WM and token axes (5-9) become 15-25% levers each.

### Gaps
- None of Flash-WAM, Efficient-WAM or VT-WAM reports a tactile token reduction or a tactile-specific speed ablation.
- VT-WAM gives no latency for its visual-cache mode, so its speed benefit is unquantified.
- The compiled VTAM breakdown on an RTX 4090 is unmeasured. All post-compile figures above are estimates until axis 5a is run.
- Searches covered 2025-2026 arXiv and the named repositories. Venue versions (for example the ICASSP tactile token-retention paper) and non-arXiv industry reports were not covered exhaustively.
