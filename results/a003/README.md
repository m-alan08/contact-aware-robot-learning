# results/a003/

A-003 on `peg_in_hole_hard_ood` ([configs/a003.yaml](../../configs/a003.yaml)), GLM-5.3, commit `9758549`, RunPod CPU pod
ynqjly7a20ztbn writing to network volume 59wzjepkqi (`/workspace/a003/runs/a003`). `decision.json` is the output of
`scripts/forceharness/analyze_a003.py` (sha256 `d7f824d998667ee0...`, as pre-registered); `per_session.csv` a column
subset of its per-session table.

- Verdict `contradicts`: A1s (routines, success judged after the last step) used more practice tokens than A0 in 3 of
  4 sessions (-85%, -115%, -111%, +17% saving) and more held-out tokens in 3 of 4, with held-out success 0 or 1 lower.
  17 routines were defined; routines ran in held-out attempts in 2 sessions.
- The replicate A0r, with no treatment, differs from A0 by 2-90% in practice tokens. Single-arm comparisons at this
  sample size cannot detect cost effects smaller than about that, which accounts for the round-1 peg-25mm "supports".
