# Closed-loop audit: UniVTAC + N0-TWAM (2026-11-29)

Code read at UniVTAC `0dafa10` (main; `isaac51` and `dev-sensors` branches exist) and N0-TWAM `f8b606b`;
checkpoints from the Hugging Face API. All **verified** unless marked.

## What exists

| Piece | Where | Notes |
|---|---|---|
| Simulator + tasks | UniVTAC (Isaac Lab + TacEx/UIPC) | insert_hole, insert_HDMI, insert_tube, pull_out_key, lift_bottle, lift_can, put_bottle_in_shelf, grasp_classify. Main targets Isaac Sim 4.5; isaac51 targets 5.1. Data are not cross-compatible |
| Policy interface | `policy/_base_policy.py`, `docs/Deploy.md`, `scripts/eval_policy.py` (on main per the GitHub API; my shallow clone missed `scripts/`) | `Policy(args)` with `eval(task, obs)` called until success or `step_lim`; `task.take_action(a, 'qpos' \| 'ee' \| 'delta_ee')`; seeds expert-checked and stored in `seeds.json` |
| Observations | `envs/_base_task.py::_get_observations` | `observation.{head,wrist}.rgb`, `tactile.{left,right}_tactile.{rgb, rgb_marker, marker, depth, pose}`, `embodiment.{ee (xyz + wxyz), joint}`, `actor` |
| N0-TWAM server | `n0_twam/n0_twam_server.py`, `docs/DEPLOY.md` | websocket; `multitask_server` config for the released UniVTAC checkpoints (per-task norm, keys, prompt); needs ≥ 40 GB; `num_inference_steps` and `action_num_inference_steps` are fixed per server config; per-episode `seed` on reset (`deterministic_episode_seed`) |
| N0-TWAM client | `example_client/closed_loop_client.py` (numpy + websockets + msgpack) | the streaming protocol: reset → infer → execute → `compute_kv_cache`; `exec_slots`, `is_keyframe_slot` override points |
| Checkpoints | `NeoteAI/n0-twam-univtac-{absee,delta}` (Apache-2.0, ungated) | `train_meta.json`: cams `top`, `wrist_l`; tactile `tactile_a`, `tactile_b`; `use_local_tactile: true`, `local_tactile_mode: current`. Conversion script and per-task norm stats and prompts in `norm/` |
| NeoSim clients | `github.com/neoteai/NeoSim` | **404** (checked again 2026-11-29) |

## What was missing, and what this branch adds

UniVTAC had no N0-TWAM policy, and N0-TWAM had no UniVTAC client. Added:
- `scripts/tactile_wam/univtac_twam.py`: the adapter core (no torch, Isaac or UniVTAC imports).
  - **Mapping:** taken from the checkpoint's own conversion script.
  - **Seeding:** reproducible episode seeds (UniVTAC seed → server reset seed).
  - **Interventions:** on current and history frames separately.
  - **Scheduling:** chunk-level hooks (exec_slots, touch keyframes).
  - **Logging:** per-step action, EE and contact (from the simulated gel depth image: a sensor-level signal, not
    privileged state).
  - **Failure categories:** as listed in PAPER_PLAN E3.
- `scripts/tactile_wam/univtac_policy/N0TWAM/{deploy_policy.py, deploy.yml}`: the UniVTAC wrapper.
- `scripts/tactile_wam/make_arms.py` + `configs/tw_closed_loop.yaml`: one deploy file per arm, with identical seeds.
- Tests (`tests/test_tactile_wam.py`) drive the **real** `TwamClient` through a fake transport and a fake UniVTAC
  task. They check:
  - the protocol order (reset with seed, cold chunk starts at frame 1, KV commit after each completed chunk);
  - the state encoding (rot6d, gripper = joint[7]);
  - that current-only and history-only interventions touch only their stream;
  - the never-contacted and protocol-error categories.

## Constraints that change the experiments

1. **No mid-chunk interruption.** An aborted chunk is not committed, and the episode must then end (client
   docstring). PR #16's touch-triggered re-calls cannot be run as designed on N0-TWAM. The adapter supports
   chunk-level frequency (`exec_slots`) and touch-triggered *observation keyframes* (re-grounding on contact) instead.
2. **Step count per server.** A step-count arm means another server instance with a different config.
3. **Tactile dropout in training.** "Touch removed" is closer to in-distribution for N0-TWAM than delay or freeze.
4. **Tactile representation must match training.** The model card says marker-less `rgb`; `tactile_key: rgb` is the
   default. A mismatch fails silently.
5. **Isaac Sim version of the training data: open, now with a decisive CPU check.** N0-TWAM's `norm/*_raw_report.json`
   records the exact number of action rows its builder sampled per task. `check_sim_version.py` recomputes that
   count from each dataset version's HDF5 frame counts, using N0-TWAM's own counting rule, and compares quantiles. The
   per-version `metadata.json` episode lengths alone did not decide it: `cost_step` includes the scripted pre-move
   and is not the saved frame count.
6. **A free reproduction target.** UniVTAC's released ACT checkpoints ship their eval logs (seeds 1000000-1000099,
   Isaac Sim 4.5, task config `demo`): insert_hole 39% tactile / 19% vision-only, pull_out_key 48/39, insert_HDMI 14/13.
   Reproducing these on our stack validates the simulator before any N0-TWAM run.
7. **Physics shifts** are applied at launch (`univtac_shift.py`, `eval_shift.py`) by wrapping BaseTask.__init__
   (friction, light, texture), ActorManager.add_from_usd_file (manipulated-object density) and create_tactile_cfg
   (gel Young's modulus). UniVTAC files are not edited, and `nominal` installs nothing.

## Needs Praneeth's GPU infrastructure

- An N0-TWAM server: ≥ 40 GB GPU, serve bundle = checkpoint `transformer/` + Wan2.2 base VAE, tokenizer and text
  encoder (`script/make_serve_bundle.py`).
- UniVTAC with Isaac Sim (RTX GPU), TacEx and cuRobo (`scripts/install.sh`).
- E1 on VTAM (one 4090, as the C-series).
- Everything else (planning, analysis, arm generation, tests) runs on CPU.
