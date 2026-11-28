# Findings

Running log of what we have learned, newest first within each section. Each entry is dated and marked:
**verified** (checked against the primary source or our own code and data), **abstract** (read from an abstract or a
search summary only), or **open** (a hypothesis, not yet checked). Experiment results live in [REPORT.md](REPORT.md);
proposed work is tracked as GitHub issues using the experiment template.

## From our experiments (2026-11-27 to 11-28, verified)

- Agent side (A, B): agents can build and reuse contact routines (Kimi K3.1 Pro does, GLM-5.3 rarely), but no saving
  in practice tokens, held-out success or test-time tokens beat the gap between two identical arms (15 vs 7 of 30
  held-out successes, A-006). A depth-below-surface line did not cut false success claims. REPORT section 7.
- VTAM (C, D, open loop): actions use predicted future touch no more than a same-size future-camera swap. Current
  touch is not used more than a camera view either. Future touch costs about 4% of a call; the action expert about 78%.
  3 action steps instead of 10 are about 55% faster and stay within sampler noise. REPORT sections 3, 7.
- Speed results are not new (REPORT section 8). The one possibly new piece is the causal swap test against a
  same-size camera control.

## Literature and tooling

- 2026-11-28, verified: the UniVTAC simulator (Isaac Lab + TacEx, simulated GelSight Mini, ViTai GF225, Xense WS;
  tasks include insert_hole, insert_HDMI, pull_out_key, grasp_classify) and its dataset are public
  ([univtac/UniVTAC](https://github.com/univtac/UniVTAC)). VTAM's README lists its UniVTAC configs and checkpoints as
  unreleased; it ships training code and `vtam_server.py`, which it used for UniVTAC evaluation.
- 2026-11-28, verified: VTAM's world model runs one pass per call (no video or tactile denoising loop); only the action
  expert iterates. This is why removing future touch buys little time.
- 2026-11-28, verified: Fast-WAM ([2603.16666](https://arxiv.org/abs/2603.16666)) keeps video co-training and drops
  test-time imagination (190 ms, over 4x faster); dropping co-training hurts more than dropping imagination.
- 2026-11-28, abstract: tactile WAMs already cover nearby speed ground. DexTacWAM uses force only as a training
  target; TacDyn-WAM predicts compact tactile dynamics, 81.5% on UniVTAC; Dream-Tac reports 1.8x faster inference
  from denoising-step caching. IDs in REPORT section 8.
- 2026-11-28, abstract: RoboTwin 2.0 has no tactile sensing; EgoVerse is human egocentric video and hand poses with
  no touch. Neither can test a touch question.
- 2026-11-28, verified (code): ForceHarness already has exploratory primitives: `probe` (tap; returns contact found,
  distance and position), `search` (spiral hop, or force-guided slide that follows rim reactions toward the hole),
  `move_until_contact`, `slide`, `push`, `insert`. Each returns a `ContactReport` (events, up to `max_rows` wrench
  rows, derived stiffness and payload, physics quantities).
- 2026-11-28, open: what ForceHarness lacks is a structured, persistent contact model (accumulated probe points,
  surface heights, a hole estimate with uncertainty) and a built-in exploratory routine. The agent composes probes
  itself and carries free-text notes or code between attempts. Whether such a model saves attempts or tokens is
  untested.

## Research in progress

Started 2026-11-28. Tracking issues: #4 (tactile WAM axes), #5 (agent side), #6 (closed-loop VTAM in UniVTAC).
Notes in `research_notes/Tactile WAM speed and sensing axes/`; the report will go in `reports/`.

| Thread | Question |
|---|---|
| Action sampling | Few-step and one-step action generation, step caching, real-time chunking: what carries over to touch |
| World-model compute | Token pruning or merging, caching across replans, early exit, resolution, quantization |
| Tactile WAM audit | What each tactile WAM has varied for speed and touch; who has UniVTAC checkpoints |
| Dual-rate and reflex | Slow WAM plus a fast tactile loop; touch-triggered replanning |
| Tactile representation | Raw GelSight image vs marker, shear, flow or force features; where touch is fused |
| Agent side | Skill and memory formats, active exploration ("feel before insert"), compact reports, variance control |
