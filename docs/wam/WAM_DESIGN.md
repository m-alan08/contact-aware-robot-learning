# Tactile WAM interpretability and adaptive compute: experiment design

For Praneeth. It builds on REPORT.md (C-001 to C-006, D-001, D-002), the ranked report in `reports/`, and issues #6 and
#10-#13. Nothing here repeats an experiment already run. It is independent of the reflex work in `docs/reflex/` and
shares no code with it. The only new code is a CPU scorer, `scripts/wam/schedule_eval.py` ([SCHEDULE_EVAL.md](SCHEDULE_EVAL.md);
tested on synthetic data with a planted effect), which #11 needs and which did not exist.

## Ground rules from the open-loop results

1. **Every touch intervention gets a same-size camera control** (C-002 read as touch-specific until C-004 showed the
   cameras behave the same). Every adaptive-compute gate gets a camera-driven gate and a random gate at the same rate.
2. **Compile first** (#10). Eager timings (ours: T = 53 + 18.9·N ms) overstate step savings; after compiling, the
   action expert may stop dominating. Time every schedule compiled, with CUDA graphs, batch 1, and report both.
3. **Open loop answers "does the model's output depend on X"; only closed loop answers "does it matter for the task"**.
   Open-loop results gate closed-loop GPU-hours; they are never reported as task results.
4. **Checkpoints:** VTAM's released checkpoints are real-robot (xArm) only. Closed loop without retraining is possible
   only with N0-TWAM's public UniVTAC checkpoints (#13: needs ≥ 40 GB GPU and a UniVTAC client we would write).
   VTAM in closed loop needs training on UniVTAC (#6, over the 2 GPU-h cap).

## W1. Does touch causally drive actions during contact-critical phases?

- **Open loop (done, negative):** C-001/C-004/C-006: touch moves VTAM's joints no more than a same-size camera swap,
  in every contact phase tested. No more open-loop swaps.
- **Closed loop (the only remaining test):** N0-TWAM on UniVTAC `insert_hole`, `insert_HDMI`, `pull_out_key`
  (insertion and extraction outcomes depend on contact). Arms per task: native; touch zeroed; touch donor-swapped from
  another episode; one camera view zeroed and donor-swapped (same token count); touch frozen at its pre-contact value
  from contact onset on (a phase-specific ablation, the "contact-critical" test). 50 paired episodes per arm (same
  initial states).
- **Primary:** success difference (touch ablation − camera ablation), paired by initial state, episode bootstrap.
  **Supports touch reliance** if the touch-frozen-at-onset arm loses ≥ 15 points more than the camera arm on
  insertion. **Contradicts** if the CI on the difference includes 0 and its upper bound is < 10 points.
- Secondary: peak insertion force and time from contact to seat (touch should matter for force even if success holds).

## W2. Does tactile or temporal uncertainty predict when more denoising helps? (open loop, cheap)

Run the model at every frame of about 10 released episodes per task, at k = 3 and k = 10 action steps, with 2 sampler
seeds (#11's "run at every frame once", about 12 GPU-minutes on VTAM chip/wipe). Save the per-frame chunks, the
recorded actions, the tactile change (Dream-Tac's mean |frame diff| / 255) and the same statistic on one RGB view.

- **Benefit** b_t = |a₁₀ − a₃| at the first chunk step, divided by the k = 10 sampler noise floor.
- **Predictors:** tactile change; camera change (same-size control); sampler dispersion at k = 3 (|a₃ seed a −
  seed b|, a temporal or model-uncertainty signal); and time since contact onset.
- **Test:** Spearman and AUROC for the top-quartile benefit frames, per predictor, episode bootstrap, plus the
  touch-minus-camera contrast (`schedule_eval.py`, "benefit").
- **Decision:** go to W3 if tactile AUROC ≥ 0.65 and its CI excludes the camera AUROC. If dispersion predicts benefit
  better than touch, the adaptive-compute story is about uncertainty, not touch; run W3 with a dispersion gate (FA-RDP
  switched on vision and proprioception, so dispersion is the stronger prior baseline).

## W3. Contact-conditioned adaptive denoising: success-latency trade-off

- **Open-loop proxy** (`schedule_eval.py`, "gate" and "calls"). At a matched mean step count (half the frames at 10
  and half at 3), compare touch-gated, camera-gated, random-gated and fixed schedules. Score the error against the
  always-10 reference in ±15 frames around contact onsets. Call schedules (#11) use exactly B calls each: fixed
  period, touch-triggered, camera-triggered, random. Go to closed loop only if the touch gate beats both the camera
  and random gates (CI excludes 0).
- **Closed loop** (N0-TWAM or a UniVTAC-trained VTAM; compiled): fixed 10, fixed 3, fixed at the matched mean, touch
  gate, camera gate, random gate, dispersion gate. Plot success against median and p95 latency; the claim is a Pareto
  improvement of the touch gate over the fixed schedule at matched mean latency. 50 paired episodes per arm.
  **Supports** if the touch gate's success is within 5 points of fixed 10 at ≤ 60% of its compiled latency, and ≥ 10
  points above fixed at the same mean latency.
- Prior work to position against: FA-RDP (vision/proprio-gated multi-step to one-step), Dream-Tac (step cache, touch
  used only as attention bias), SnapFlow and Flash-WAM (distillation: a stronger efficiency baseline than gating,
  needs training).

## W4. Out-of-distribution physical conditions

UniVTAC randomises object pose. Whether it exposes friction or stiffness should be checked in its task configs before
committing (it uses TacEx gel simulation; physical parameters of the objects should be editable in Isaac Lab, but
**open**). Repeat W1's touch-frozen arm and W3's best gate on (a) held-out object instances and (b) any physical
shift that exists. The question is whether the touch reliance or gate benefit grows under shift (the usual argument
for touch), measured as the interaction (ablation effect OOD − in-distribution), session bootstrap.

## Order and cost

1. #10 compile and caches (already proposed, gates all timing work).
2. W2 open loop on VTAM chip/wipe: about 12-20 GPU-minutes plus CPU scoring. **This is the cheapest new information.**
3. W3 open-loop proxy from the same dumps: $0 extra.
4. Only if W2/W3 pass: #13 N0-TWAM UniVTAC client and smoke test (L40S or larger), then W1 and W3 closed loop.

Expected output of `schedule_eval.py`: JSON with mean and 95% CI per metric, and `*_touch_minus_camera` contrasts. Read
`benefit_auroc_touch` against `benefit_auroc_camera` first, then `gate_err_onset_*` (lower is better), then
`calls_err_onset_*` at equal `calls_n_*`.
