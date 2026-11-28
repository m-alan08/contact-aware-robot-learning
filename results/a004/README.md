# A-004: Kimi K3.1 Pro calibration (feasibility, no claim)

One session each of A0 (notes), A1s (routines) and B1 (surface line) on `peg_in_hole_hard_ood`, seeds 9170-9179,
[configs/a004.yaml](../../configs/a004.yaml). Pre-registered in WORKSPACE.md.

| Arm | Held-out success | False claims (all / held-out) | Practice input tokens | Routines defined / held-out runs | Logged cost |
|---|---|---|---|---|---|
| A0 | 1 of 5 | 3 / 1 | 951k | - | $5.80 |
| A1s | 0 of 5 | 1 / 1 | 463k | 8 / 10 | $3.05 |
| B1 | 3 of 5 | 2 / 2 | 285k | - | $1.17 |

Logged cost charges cached input at the full rate; the balance fell $3.19 for the whole run. With GLM-5.3, routines
were rarely built (1 in 15 reviews); Kimi builds and runs them, but they did not help held-out success here. One
session per arm, so no comparison is evidence (GLM arms varied by up to 90%).
