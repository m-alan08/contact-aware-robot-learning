# Handoff: tactile WAM interpretability (E1-E5) for Praneeth

> **Revision 2: the run order and exact commands are in [EXPERIMENT_QUEUE.md](EXPERIMENT_QUEUE.md).** It supersedes
> the sections below where they differ: the version check and the native-reproduction gates now come first; E1 needs
> `--proprio_label`; E4 runs through `eval_shift.py`; E5 uses UniVTAC's released ACT checkpoints through `ACTiv`.

Branch `claude/tactile-wam-temporal` (from `direction/low-compute-tactile` at `d5622bc`). New files only:
`scripts/tactile_wam/`, `scripts/vtam/temporal.py`, `configs/tw_closed_loop.yaml`, `tests/test_tactile_wam.py`, and
`docs/tactile_wam/`. `pilot.py` is imported, not modified. PRs #14, #15 and #16 are untouched. Design and go/no-go
rules: [PAPER_PLAN.md](PAPER_PLAN.md). Audit: [CLOSED_LOOP_AUDIT.md](CLOSED_LOOP_AUDIT.md).

## 0. Tests (CPU)

```bash
python -m pytest -q tests
```

Expected: 31 passed when `N0TWAM_ROOT` points to an N0-TWAM clone (the adapter tests use its pure-numpy client;
`pip install websockets msgpack`), otherwise 28 passed and 3 skipped.

## 1. E1: VTAM temporal and phase interventions (one 4090, about 2.5 GPU-h for chip + wipe)

First a CPU-only check of the plan (windows per phase, indices, donors); no model is loaded:

```bash
cd /workspace/car && VTAM_ROOT=/workspace/VTAM /workspace/venv-vtam/bin/python scripts/vtam/temporal.py --dry_plan --arm full --config /workspace/VTAM/configs/real_world/chip_pick_and_place/stage2_vtam.yaml --ckpt X --ltx X --prompt_file X --device cpu --episodes $(for e in 0 20 40 60 80 10 50 90; do printf "/workspace/assets/data/chip/data/chunk-000/episode_%06d.parquet " $e; done) --wm_seeds 42 43 --seeds 42 43 44 45 --per_phase 3 --out /workspace/out/t1plan_chip
```

Check `plan.json`: the phase counts are printed. If a phase has no windows on a task (for example, no recovery), it
is simply absent. Then the GPU run (same paths as `run_gpu.sh` C4):

```bash
cd /workspace/car && VTAM_ROOT=/workspace/VTAM /workspace/venv-vtam/bin/python scripts/vtam/temporal.py --arm full --config /workspace/VTAM/configs/real_world/chip_pick_and_place/stage2_vtam.yaml --ckpt /workspace/assets/ckpt/full/chip/step_30000/diffusion_pytorch_model.safetensors --ltx /workspace/assets/ltx --prompt_file /workspace/assets/prompt_chip.pt --device cuda --episodes $(for e in 0 20 40 60 80 10 50 90; do printf "/workspace/assets/data/chip/data/chunk-000/episode_%06d.parquet " $e; done) --wm_seeds 42 43 --seeds 42 43 44 45 --per_phase 3 --out /workspace/out/t1_chip_full
```

Repeat for wipe (`whiteboard_wiping`, `hard_wipe/step_30000`, episodes `0 21 42 63 84 10 52 95`). Output
`temporal.npz` holds the actions `[N, 41, 4, 54, 26]`, conditions, realism tags, phases, latents for the
out-of-distribution score, innovation inputs, and probe features.

## 2. E1/E2 analysis (CPU)

```bash
python scripts/tactile_wam/analysis.py /workspace/out/t1_chip_full /workspace/out/t1_wipe_full --out results/t1/summary.json
```

**How to read it:**
1. `conds.native_rep.joints.median` should be about 1 (the internal noise reference).
2. For each `tactile:*` condition, read `joints.by_phase` and `gripper.by_phase` together with its `ood_median`.
   Effects from conditions with `ood_median` well above the native range (about 1-2) are artefacts until shown
   otherwise.
3. `contrasts.*touch_minus_camera` / `*touch_minus_proprio` by phase: G-E1 needs one naturalistic operator with a
   phase-specific effect and a touch − camera CI above 0 in that phase.
4. `joints_high_innovation` vs `joints_low_innovation`: TacInno's prediction is that effects sit in high-innovation
   windows.
5. `encoded_vs_used.probe_auroc_contact` against the effects.

## 3. E3: N0-TWAM in UniVTAC (≥ 40 GB GPU for the server, RTX GPU for Isaac)

1. **Server** (per task; N0-TWAM `docs/DEPLOY.md`):
   - Build the serve bundle: `python script/make_serve_bundle.py --checkpoint <n0-twam-univtac-delta> --base <Wan2.2 base> --bundle <bundle>`.
   - Prepare the pool layout from the checkpoint's `norm/` (`script/build_task_pool.py`).
   - Launch:

   ```bash
   TWAM_SERVE_POOL=<pool> TWAM_SERVE_TASK=insert_hole TWAM_SERVE_ACTION_MODE=delta TWAM_SERVE_BUNDLE=<bundle> TWAM_SERVE_OUT=<out> python -m n0_twam.n0_twam_server --config-name multitask_server --port 29601
   ```

2. **UniVTAC side:**
   - Copy the policy folder:

   ```bash
   cp -r scripts/tactile_wam/univtac_policy/N0TWAM $UNIVTAC/policy/
   ```

   - Export `N0TWAM_ROOT` (N0-TWAM clone) and `CAR_ROOT` (this repo).
   - Generate the arm files:

   ```bash
   python scripts/tactile_wam/make_arms.py --config configs/tw_closed_loop.yaml --univtac $UNIVTAC --stage E3
   ```

   - It prints one `python scripts/eval_policy.py <task> demo N0TWAM/deploy_E3_<task>_<arm> --start_seed 100000 --total_num 50`
     per arm. Run them from `$UNIVTAC`. Check that `scripts/eval_policy.py` on your branch accepts `--start_seed`
     and `--total_num` (it does on `isaac51`).
3. **G-E3a smoke first:** native arm only, 5 seeds, insert_hole and pull_out_key. Check:
   - success ≥ 30%;
   - `eval_result/n0twam_logs/.../episodes.jsonl` has categories and chunk counts;
   - `steps_seed*.jsonl` shows contact flags turning on during insertion.

   If success is near 0, check, in this order:
   - the Isaac Sim version of the training data;
   - `tactile_key` (rgb vs rgb_marker);
   - the prompt (verbatim);
   - absee vs delta action mode on both the server and the checkpoint.
4. **Outputs:** per arm `episodes.jsonl` (success, category, chunks, steps, contact frames) and per seed
   `steps_seed*.jsonl` (per-slot action, EE, contact, keyframes, active interventions). The E3 analysis compares
   arms on paired seeds; success differences use a seed bootstrap.

## 4. E4

- **Sensor degradation:** run `--stage E4_sensor` alongside native. No simulator change is needed.
- **Sensor type:** a task config with `sensor_type: gf225` (or XenseWS), run as a separate condition. It is a strong
  domain shift; report native success first.
- **Friction and mass:** need a UniVTAC patch. Set `cfg.sim.physics_material.{static,dynamic}_friction` and
  `cfg.uipc_sim.contact.default_friction_ratio` (as `envs/pull_out_key.py` does) from task-config keys. Fix the
  levels before running: nominal, ×0.5 and ×2.

## 5. Not ready / open

- E5 adapters (UniVTAC's own `univtac` vs `vision_only` checkpoints already have UniVTAC deploy files; TacInno-VLA
  needs one).
- Internal (activation) patching on N0-TWAM is not built. E3 uses input interventions only.
- The Isaac Sim version of N0-TWAM's UniVTAC training data: ask or check before E3.
