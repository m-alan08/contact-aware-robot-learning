# Consolidated experiment queue (tactile WAM paper)

> **Pre-experiment audit (2026-11-30): read `results/predictability/REPORT.md`, last two sections, first.** Changes that
> affect execution:
> 1. E1 delays are now whole 10 Hz GelSight updates (3/6/15/30 frames; stale-current 15/30; P2 = delay 15).
> 2. Report input-normalised sensitivity next to every raw touch-vs-camera contrast (on chip, tactile perturbations
>    are 5-10x smaller in pixels).
> 3. Read no-contact and reference-frame operators in contact phases only.
> 4. Wipe phase claims are not supported (labels unreliable); run wipe for phase-independent primaries only.
> 5. After running E1, run `link_c4.py` on the volume (section 4b).
>
> **Recommended priority:**
> 1. Steps 1-2 (version check, native ACT reproduction): they decide whether any closed-loop result is interpretable.
> 2. Step 4 (E1, about 2.5-3 GPU-h): the cheapest test of whether VTAM uses touch at all, phase- and time-resolved.
> 3. `link_c4.py` (CPU, minutes) on C-004's arrays.
> 4. Step 3 (N0-TWAM native) and the closed-loop factorial, only after the gates.
> 5. Shifts last.

Run in this order. Each step names its gate (PAPER_PLAN.md section 7) and its expected output. Everything here is
Praneeth's execution. Steps 0-1 are CPU. Paths: `$CAR` = this repo at `claude/tactile-wam-temporal`; `$UNIVTAC` = a
clean UniVTAC checkout; `$N0` = an N0-TWAM clone (`f8b606b` audited); `$DATA` = UniVTAC dataset root; `$CKPT` =
`NeoteAI/n0-twam-univtac-delta`.

**Pins.** UniVTAC `main` = `0dafa10` (Isaac Sim 4.5.0, Isaac Lab 2.1.1), and `isaac51` = `d541e55` (Isaac Sim 5.1).
`eval_shift.py` refuses any other commit or a dirty tree. UniVTAC's released ACT checkpoints are 4.5 only (dataset
README), so **G-native-ACT always runs on `main`**. N0-TWAM runs on whichever version G-version picks.

## 0. Tests (CPU, 1 minute)

```bash
cd $CAR && N0TWAM_ROOT=$N0 python -m pytest -q tests
```

Expected: 42 passed (39 + 3 skipped without `N0TWAM_ROOT`; `pip install h5py websockets msgpack`).

## 1. G-version: Isaac Sim version of N0-TWAM's training data (CPU; downloads about 12 GB + 22 GB for insert_hole)

```bash
cd $UNIVTAC && bash data/download.sh --task insert_hole --version 45 && bash data/download.sh --task insert_hole --version 51
```

```bash
python $CAR/scripts/tactile_wam/check_sim_version.py --norm $CKPT/norm --data $DATA --tasks insert_hole
```

**Output:** per version, the predicted `samples` (N0-TWAM's own counting rule) vs the reported one, plus a quantile
error, then `verdict.version`. Exact (< 1%) agreement for one version decides it. Repeat with pull_out_key if
disk allows. If neither matches, ask the authors; do not run E3.

## 2. G-native-ACT: is our simulator stack UniVTAC's? (Isaac on an RTX GPU, about 4 min per episode)

1. Place the released checkpoints where `policy/ACT` expects them:
   `$UNIVTAC/policy/ACT/act_ckpt/act-insert_hole/demo-50/train_config/` ← `checkpoints/insert_hole/univtac/*`, and
   `.../train_config_vision/` ← `checkpoints/insert_hole/vision_only/*`.
2. Copy `$CAR/scripts/tactile_wam/univtac_policy/ACTiv` into `$UNIVTAC/policy/`.
3. Run:

```bash
cd $UNIVTAC && CAR_ROOT=$CAR TRAIN_CONFIG=train_config EP_NUM=50 python scripts/eval_policy.py insert_hole demo ACTiv/deploy --start_seed 1000000 --total_num 30 2>&1 | tee eval_result/act_univtac_native.log
```

```bash
python $CAR/scripts/tactile_wam/closed_loop_stats.py --arm native=$UNIVTAC/eval_result/act_univtac_native.log --reference released=<downloaded checkpoints/insert_hole/univtac/log.log>
```

**Go** if our success is inside the Wilson CI of the released 39% and per-seed agreement is high (report it). If
not, the stack differs: check the Isaac and TacEx versions, the task config (`demo`) and `sensor_type`.

## 3. G-native-N0: N0-TWAM native smoke (≥ 40 GB GPU server + RTX GPU for Isaac)

1. Start the server for insert_hole (CLOSED_LOOP_AUDIT.md; `multitask_server`, `TWAM_SERVE_TASK=insert_hole`, port
   29601).
2. Copy `univtac_policy/N0TWAM` into `$UNIVTAC/policy/`, then:

```bash
cd $UNIVTAC && N0TWAM_ROOT=$N0 CAR_ROOT=$CAR python scripts/eval_policy.py insert_hole demo N0TWAM/deploy --start_seed 100000 --total_num 10
```

**Read:** `eval_result/n0twam_logs/native/episodes.jsonl` (success, category, chunks) and `steps_seed*.jsonl`
(contact turning on, actor poses).

**If success is near 0, check in order (each is a silent failure):**
1. Simulator version (step 1).
2. Tactile representation: `tactile_key: rgb` (the card's marker-less rgb), not `rgb_marker`.
3. The prompt, verbatim from `norm/PROMPTS.json`.
4. The action mode: `TWAM_SERVE_ACTION_MODE` must match the checkpoint (delta).
5. Camera mapping top←head, wrist_l←wrist (convert script).
6. Quaternion order wxyz and gripper = joint[7].
7. The first chunk starting at frame 1 (adapter log `frame`).
8. Server timing: if a chunk takes longer than its execution time, the task's step limit, not the policy, ends
   episodes.

## 4. E1: VTAM temporal and factorial (one 4090, about 2.5-3 GPU-h for chip + wipe)

CPU plan check first (`--dry_plan`), then the GPU run, per task:

```bash
cd $CAR && VTAM_ROOT=/workspace/VTAM python scripts/vtam/temporal.py --arm full --config /workspace/VTAM/configs/real_world/chip_pick_and_place/stage2_vtam.yaml --ckpt /workspace/assets/ckpt/full/chip/step_30000/diffusion_pytorch_model.safetensors --ltx /workspace/assets/ltx --prompt_file /workspace/assets/prompt_chip.pt --device cuda --episodes $(for e in 0 20 40 60 80 10 50 90; do printf "/workspace/assets/data/chip/data/chunk-000/episode_%06d.parquet " $e; done) --wm_seeds 42 43 --seeds 42 43 44 45 --per_phase 3 --proprio_label gripper --out /workspace/out/t1_chip_full
```

For wipe: `whiteboard_wiping`, `hard_wipe/step_30000`, episodes `0 21 42 63 84 10 52 95`, `--proprio_label tcp_z`.
Check `plan.json` first: phase counts, and `kappa_gelsight_vs_proprio` per episode (low kappa makes phase claims
label-dependent).

```bash
python scripts/tactile_wam/analysis.py /workspace/out/t1_chip_full /workspace/out/t1_wipe_full --out results/t1/summary.json
```

**Read:** `primary` (P1-P6: verdict, mean, CIs, Holm p), then `primary_alt_labels`, `factorial`,
`input_sensitivity`, and `descriptive`.

## 4b. Predictability vs causal use on C-004 (CPU, on the volume)

```bash
cd /workspace/car && python scripts/tactile_wam/link_c4.py --task chip --c4 /workspace/out/c4_specific_chip_full --cache results/predictability --out results/predictability/link_chip.json
```

Repeat for wipe. If `results/predictability/feat_*.npz` is missing, regenerate it with
`scripts/tactile_wam/run_predictability.sh` (downloads only the 16 C-004 episodes, about 1.4 GB).
**Read:** `cur_tac_all.slope_std` with `p_within_episode_perm`, compared with the camera rows. An association that
also holds for the camera swaps means "harder windows", not tactile use.

## 5. E3 + E5 factorial, closed loop (after the gates in steps 2-3)

**N0-TWAM:** generate the arms with `make_arms.py --stage E3` (configs/tw_closed_loop.yaml already includes the
factorial `tac_none_both` / `vis_none_both` / `touchvis_none_both`). Then 50 seeds per arm per task.

**ACT (minimal cross-model):** one deploy file per arm in `$UNIVTAC/policy/ACTiv/`, differing only in
`interventions`:
- `native` (none);
- `T` `[{kind: no_contact, modality: tactile}]`;
- `V` `[{kind: no_contact, modality: vision}]`;
- `TV` (both entries).

Run with `TRAIN_CONFIG=train_config`, seeds 1000000+ (30), plus the vision-only twin native with
`TRAIN_CONFIG=train_config_vision`.

```bash
python $CAR/scripts/tactile_wam/closed_loop_stats.py --arm native=LOG_native --arm T=LOG_T --arm V=LOG_V --arm TV=LOG_TV --out results/e5/insert_hole_act.json
```

**Output:** per-arm success with Wilson CIs, paired drops with McNemar p and the equivalence verdict, and the
`factorial` (D_T, D_V, D_TV, interaction with CI).

## 6. E4: shifts (after G-identity)

```bash
cd $UNIVTAC && CAR_ROOT=$CAR N0TWAM_ROOT=$N0 python $CAR/scripts/tactile_wam/eval_shift.py --shift identity --branch main -- insert_hole demo ACTiv/deploy --start_seed 1000000 --total_num 30
```

1. **G-identity:** `identity` vs `nominal` must be equivalent within 10 points.
2. Then each level (`friction_low`, `friction_high`, `mass_low`, `mass_high`, `gel_soft`, `gel_stiff`, `light_dim`,
   `texture_random`) × arms {native, T, V} on the same seeds. ACT first (cheaper), then N0-TWAM.
3. Applied values: `eval_result/shift_<level>_<task>.json` and each episode's metadata. Q3 and Q4 are the shift ×
   touch interactions.

## Cost summary (estimates; steps 2-3 measure the real per-episode cost)

| Step | Compute |
|---|---|
| 0, 1 | CPU; step 1 downloads about 34 GB |
| 2 | 30 episodes × about 4 min ≈ 2 h of Isaac (RTX GPU) |
| 3 | 10-20 episodes; ≥ 40 GB GPU + RTX |
| 4 | about 2.5-3 GPU-h on a 4090 |
| 5 | ACT: 5 arms × 30 seeds × 2 tasks × about 4 min ≈ 20 h of Isaac (parallelisable with `parallel_eval.sh`). N0-TWAM: 6-8 arms × 50 seeds × 2 tasks, unmeasured, about 20-40 GPU-h |
| 6 | ACT: 10 levels × 3 arms × 30 seeds ≈ 60 h of Isaac per task: run the 4 physical levels first (about 24 h) |

**After these are queued, no further implementation is planned until results come back.**
