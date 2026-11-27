# prior_results/

Results from the earlier forecast-mismatch direction (H1, H2), kept unchanged. The current direction is in
[RESEARCH_BRIEF.md](../RESEARCH_BRIEF.md).

| ID | Finding (from the reports) | Report | Code |
|---|---|---|---|
| H1-001 | Refreshing a forecast after a grip correction cut error 0.49 N to 0.18 N; event-triggered refresh raised success 83.5% to 99.8% in one slow-gripper scenario | [H1-001.md](reports/H1-001.md), [summary](reports/H1_PRELIMINARY_RESULTS.md) | `main` at `d490470` |
| H1-002 | A simple analytic anticipation model matched the learned forecaster (+0.003 [-0.002, +0.010]); the anticipation benefit grows with sensing latency | [H1-002.md](reports/H1-002.md), [summary](reports/H1_002_RESULTS.md) | branch `claude/h1-002-learned-forecast-necessity` at `7e04665` |
| H2-001 | Baseline audit only, no run: no public learned tactile policy with a forecast pathway, checkpoints and a runnable simulator | [H2-001_BASELINE_SELECTION.md](reports/H2-001_BASELINE_SELECTION.md) | branch `claude/h2-001a-local-interference` at `d3f4137` |
| H2-001A | H2 contradicted in a MuJoCo imitation policy: weak forecast dependence; a reactive grip rule beat all learned conditions (0.997 vs 0.905) | [H2-001A.md](reports/H2-001A.md), [summary](reports/H2_001A_RESULTS.md) | branch `claude/h2-001a-local-interference` at `d3f4137` |

Paths inside the reports (`src/`, `results/h1/`, `docs/experiments/`) refer to the code commits above. In this tree,
`results/h1/` and `results/h2/` are `h1/` and `h2/` here. The old registry is
[reports/experiment_registry.md](reports/experiment_registry.md).

All of these come from simplified MuJoCo tasks with net contact force as the "tactile" signal. None are real-robot
or tactile-sensor results.
