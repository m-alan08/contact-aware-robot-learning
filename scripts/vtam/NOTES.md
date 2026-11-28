# VTAM inference notes (VTAM 10f6731, chip pick-and-place, 2026-11-27)

Files under third_party/VTAM: P = models/pipeline/custom_pipeline.py, X = models/ltx_models/transformer_ltx_multiview.py, AP = models/action_patches/patches.py, D = utils/data_utils.py, TR = runner/ge_trainer.py, L = data/libero_dataset.py, E = experiments/eval_xarm.py.
Sizes from configs/real_world/chip_pick_and_place/stage2_vtam.yaml: v=3 views (realsense_0, realsense_1, gelsight), m=4 memory frames, chunk 9 -> 2 future latent frames, f=6, 192x256 px -> h=6, w=8, c=128, d=2048, 28 layers, 54 actions x 26 channels.

## Call path (deploy: E:290 play -> E:347 P.infer)
1. Pixels: uint8 -> Resize(192, 256) -> Normalize(0.5) (E:300-303, same ops as L:616-628) -> '(b v) c t h w' [3, 3, 4, 192, 256].
2. VAE encode per frame, mode() since noise_seed is set (P:752-756): '(v m) c 1 h w' [12, 3, 1, 192, 256] -> [12, 128, 1, 6, 8], normalized, -> 'v c m h w' [3, 128, 4, 6, 8] (P:761).
3. Action noise [1, 54, 26] from Generator(seed) (P:763-768). Timesteps: sigmas linspace(1, 1/N, N) for both schedulers (P:774-798).
4. Future slots: D:274 copies the 4 memory frames and fills 2 future frames with noise -> packed [3, 288, 128]; timestep = t * (1 - cond_mask) [3, 288]: 0 on memory tokens, t on future tokens (P:824, P:889).
5. Step 0 only: WM blocks run and the buffer is stored (P:844-845, P:896-922). Inside: proj_in, time and view embeddings, caption_projection [1, 128, 4096] -> [1, 128, 2048] (X:691-729); block i, then buffer.append (X:826-839). Blocks 0, 3, ..., 27 (block_idx % 3 == 0) attend across views via '(b v) l c -> b (v l) c'; the other 18 attend within a view (X:835, X:75-109).
6. Every step: action tokens cat(history [1, 1, 26], noisy [1, 54, 26]) -> [1, 55, 26] (X:737) -> action_proj_in [1, 55, 512] (AP:285). Layer i: KV = rearrange(buffer[i], '(b v) l c -> b (v l) c') [1, 864, 2048] (X:654, X:841-849) -> action block i: RoPE self-attn, then cross-attn to KV (AP:129-185, X:861).
7. Output: drop the history token, action_proj_out -> velocity [1, 54, 26] (X:884-896), Euler step in float32 (P:937). 26 = 10 action (6 joints, gripper, 3 flow-force) + 16 predicted state (L:611). Denormalize with q01/q99 (E:660-665); E:702 sends actions[:6] to the arm as joint targets.
History token = cat(zeros(10), norm(state_t)) (E:641-644, L:612). Prompt = T5 bf16, 128 tokens (D:81).

## Buffer layout (full arm)
buffer = 28 x [(b v)=3, (f h w)=288, 2048] -> 'l v (f h w) d' [28, 3, 288, 2048], 99 MB bf16 per window. Token index in a view = f*48 + y*8 + x.
| group | views | latent frames -> tokens | WM input |
|---|---|---|---|
| current visual | 0, 1 | 0-3 (f=3 is frame t) -> 0-191 | clean latents, t=0 |
| current tactile | 2 | 0-3 -> 0-191 | clean latents, t=0 |
| future visual | 0, 1 | 4-5 -> 192-287 | pure noise, t=1000 |
| future tactile | 2 | 4-5 -> 192-287 | pure noise, t=1000 |
Rows are not modality-pure: the 10 cross-view blocks mix views, and self-attention within a view mixes current and future frames. VTAM has no _split_action_kv (that is DexTacWAM). Its action expert reads the whole flattened KV of every layer (X:635-657), so there is no separate future-tactile read path to hook. The pilot swaps buffer rows instead.

## Action-step knob
One N drives both schedulers (P:774-798). With return_video=False, though, the WM runs only at step 0, at t = timesteps[0] = 1000 for every N. sigmas start at 1.0, and the default FlowMatchEulerDiscreteScheduler (TR:362) has shift 1 and no dynamic shifting, so the pipeline's mu is ignored (checked for N=10 and 5). N therefore sets only the action Euler steps; the WM cost and buffer do not depend on N. This matches training: future tokens are always at sigma 1 (TR:699-707, TR:753-754). There is no video or tactile step parameter (one-pass predictor). Config default is N=10.

## Latefuse arm
Config ablation_tactile_vae_to_expert.yaml: tactile_late_fuse true, tactile_late_fuse_views 1, model tactile_late_fuse/max_view 1. The trainer peels gelsight off the view stack (TR:618-672). The WM then runs at v=2, giving 28 x [2, 288, 2048]. The 4 memory tactile frames [1, 192, 128] go through proj_in plus a learned marker and are appended to every layer's KV: [1, 576 + 192, 2048] (X:590-657). It has no future-tactile tokens.
The HF latefuse/chip checkpoint plausibly matches this config:
- its train_config.yaml differs from full/chip only in these flags, train_steps and the warm start;
- its header has one extra tensor, tactile_late_fuse_view_embed [1, 2048], which accounts for the 4200 B size delta;
- that tensor is non-zero (mean |x| 0.0079, read with a 4 KB range request), so the late path was trained.
P.infer has no tactile_late_fuse_latents argument, so it cannot run this arm. pilot.py reimplements the loop.

## Pretrained files needed
- Stage-2 safetensors, 4.22 GB each. They hold the whole DiT and action expert, so GE_base_fast (3.9 GB) is not needed.
- LTX-Video rev 8984fa2: vae/ (1.68 GB), tokenizer/ (0.8 MB), text_encoder/ (T5-XXL fp32, 19.05 GB). The text encoder is only used once to cache the prompt. One [1, 128, 4096] embedding and mask serve every window, because the prompt is fixed and there is no CFG (guidance 1).
- scheduler/ is not used; the scheduler is built with defaults.
- Build the DiT from the yaml config and load it strictly. HF config.json lacks the action_* keys (14-d default), and VTAM's loader drops mismatched keys silently (utils/model_utils.py:60). Checked on the meta device: keys and shapes match exactly (1429 full, 1430 latefuse).

## Data vs checkpoint (JensenYuan/chip_tcp_in_state_lerobot rev c6a075e)
| item | checkpoint expects | dataset has | status |
|---|---|---|---|
| dataset | chip_pick_place_force_in_action_lerobot (run_config.json) | 100 episodes, 27359 frames | MISMATCH. Same episodes inferred: same frame count as VTAM_OXT chip, state means within ~0.01 of stats.json |
| cameras | realsense_0, realsense_1, gelsight, images in parquet | same + realsense_2; PNG 320x240 | OK. 320x240 -> 256x192 is the same 0.8 scale on both axes |
| state | 16: 6 joints, gripper, TCP xyz (mm), rot6d (E:618-627) | 16 in the same layout (from values) | OK |
| actions | 10: 6 joints, gripper, 3 flow-force | 7, exactly state[:, :7] (episode 0 parquet; per-episode stats equal for all 100) | MISMATCH. No force ground truth. Inference unaffected: actions are not an input |
| gripper stats | q01 0, q99 850, mean 425, std 212.5 (looks hand-set, inferred) | range 598-844 | Use stats.json (what the model saw); maps to about [0.41, 0.99] |
| other stats | stats.json min ~ q01 | raw range wider (joint 1: -0.416 vs q01 -0.208) | Some states normalize outside [-1, 1]; pilot saves state_norm |
| stat_file | configs/ltx_model/task_chip_force_in_action/..._stats.json (unreleased) | repo stats.json has the same domain keys | Assumed identical (inferred) |
| HF card | "action(10) = xyz + rpy + gripper + force" | values are joint angles in rad; TCP xyz sits in state[7:10] in mm | Card label wrong (inferred) |
| prompt | "pick up the chip and place it on the plate" | tasks.jsonl: same, 1 task | OK |
| memory frames | train: 3 random earlier frames + frame t (L:347); deploy: rolling buffer (E:325-337) | pilot: fixed stride t-3s..t | Choice, not a reproduction |
