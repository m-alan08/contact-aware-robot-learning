# `scripts/wam/`: CPU tools for #11

- `schedule_eval.py`: scores call schedules (frequency axis) and step gates (steps axis) on per-frame model dumps.
- `signals.py`: computes touch, camera and proprio change from a LeRobot parquet, plus hindsight onsets (privileged).

Independent of `scripts/reflex/` and `scripts/forceharness/`. Design and decision rules: [WAM_DESIGN.md](WAM_DESIGN.md).

## Audit of the first version (now replaced)

The first scorer picked trigger frames as the top-B signal values over the whole episode, and set step-gate
thresholds from the episode's own quantiles. **Both used future information**, and it had no trigger latency,
inference latency, vision-only, proprio-only, combined or privileged arms, and no test of incremental information.
The rewrite fixes all of these. The tests check:
- decisions at t do not change when frames after t change;
- each episode's thresholds are fitted without that episode;
- the latency, interrupt and stale-action execution model;
- a planted touch effect is recovered on both axes;
- a touch signal that copies proprio adds no incremental information.

## Input `.npz` (one per episode)

| Key | Shape | Source |
|---|---|---|
| `chunks_3`, `chunks_10` (+ `_s1`) | [T, H, A] | GPU dump: the chunk predicted at every frame at each step count and seed |
| `recorded` | [T, A] | recorded actions |
| `touch_change`, `camera_change` | [T] | `signals.py` |
| `proprio_change` or `state` | [T] or [T, S] | `signals.py` |
| `onset` | [n] | `signals.py` (hindsight, PRIVILEGED) or simulator contact state |

## Output keys

`freq_err_onset_<arm>`, `freq_err_all_<arm>`, `freq_calls_per_frame_<arm>`, `freq_stale_frac_<arm>`;
`steps_dev_onset_<arm>` (deviation from always-k_hi, in noise-floor units), `steps_ms_per_call_<arm>`,
`steps_hi_share_<arm>`; `benefit_auroc_<signal|combo_vp|combo_vpt>`; and `contrasts` (touch minus each control,
incremental touch, touch minus privileged). Each is a mean with an episode-bootstrap 95% CI.
