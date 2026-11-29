# `scripts/wam/schedule_eval.py`: CPU scorer for touch-triggered WAM compute (#11)

Independent of the reflex code (no imports from `scripts/reflex/`). Tests: `tests/test_schedule_eval.py`
(synthetic episodes with a planted touch effect and an unrelated camera signal: the scorer must find the first and
not the second, and every call schedule must use exactly the same number of calls).

## Input (one `.npz` per episode, produced on the GPU)

| Key | Shape | Meaning |
|---|---|---|
| `chunks_<k>` | [T, H, A] | action chunk predicted at frame t with k denoising steps (e.g. `chunks_3`, `chunks_10`) |
| `chunks_<k>_s<j>` | [T, H, A] | optional extra sampler seeds (noise floor; dispersion predictor) |
| `recorded` | [T, A] | recorded actions |
| `touch_change` | [T] | tactile change per frame (e.g. Dream-Tac: mean abs frame difference / 255) |
| `camera_change` | [T] | the same statistic on one RGB view (same-size control) |
| `onset` | [n] | contact-onset frame indices |

Producing the dumps means running the model once per frame at each step count (about 12 GPU-minutes for #11 on
VTAM chip/wipe, using the existing `scripts/vtam/pilot.py` loaders and sampler).

## What it computes (episode bootstrap)

- **benefit** (W2): Spearman and AUROC of each predictor (touch, camera, sampler dispersion) against the frames where
  10 steps differ most from 3, normalised by the noise floor; touch-minus-camera contrast.
- **gate** (W3, open-loop proxy): at a matched mean step count, error near onsets for touch-, camera- and
  random-gated step counts.
- **calls** (#11): equal call budget B; error vs recorded actions near onsets for fixed-period, touch-triggered,
  camera-triggered and random schedules (chunks executed open loop between calls).

```bash
python scripts/wam/schedule_eval.py DUMPS_DIR --k-lo 3 --k-hi 10 --window 15 --budget-frac 0.1 --out w2w3.json
```

Decision rules are in [WAM_DESIGN.md](WAM_DESIGN.md) (W2: tactile AUROC ≥ 0.65 with a CI excluding the camera AUROC;
W3: the touch gate beats both the camera and random gates). All of this is open loop and gates closed-loop GPU time;
it is never a task result.
