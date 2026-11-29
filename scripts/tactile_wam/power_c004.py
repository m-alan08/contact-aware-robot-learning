"""Episode counts for 80% power, from C-004's actual result structure (results/cd/c4_specific.json).

C-004 reports, per task (8 episodes, 32 windows): for each condition the median over windows of E / floor
(ratio_median) with an episode-bootstrap 95% CI (ratio_ci), and the paired touch-specificity contrast
spec = E(cur_tac_all) - max(E(cur_vis0_all), E(cur_vis1_all)) in raw units (spec_median, spec_ci), with the floor
(floor_median) to convert to floor units. Per-episode values are not stored locally, so the episode-level SD is
back-calculated from the CI. Assumptions (stated in the output):
  1. SE of the episode-level statistic ~ CI half-width / 1.96; SD_episode = SE * sqrt(8).
     The CIs are asymmetric (chip touch [1.98, 8.56]), so both the lower and upper half-widths are used:
     a liberal and a conservative estimate.
  2. A paired one-sample t-test over episodes (each episode contributes one mean difference), two-sided alpha 0.05,
     power 0.8, solved exactly for n with the noncentral t distribution.
  3. Window-level noise is already averaged within episodes. More windows per episode do not substitute for episodes.
  4. These are medians over windows, while the test uses episode means; treat the numbers as order-of-magnitude.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats


def n_for(delta, sd, alpha=0.05, power=0.8, nmax=2000):
    if sd <= 0 or delta <= 0:
        return None
    for n in range(3, nmax):
        df, nc = n - 1, delta / (sd / np.sqrt(n))
        tc = stats.t.ppf(1 - alpha / 2, df)
        if 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc) >= power:
            return n
    return f">{nmax}"


def main():
    d = json.loads((Path(__file__).resolve().parents[2] / "results/cd/c4_specific.json").read_text())
    out = dict(assumptions=__doc__.split("Assumptions")[1].strip(), tasks={})
    for r in d["results"]:
        task, J = r["task"], r["joints"]
        n_ep, fl = len(r["episodes"]), J["floor_median"]
        row = {}
        for cond, v in J["conds"].items():
            m, (lo, hi) = v["ratio_median"], v["ratio_ci"]
            sd_lib, sd_con = (m - lo) / 1.96 * np.sqrt(n_ep), (hi - m) / 1.96 * np.sqrt(n_ep)
            row[cond] = dict(ratio_median=m, ci=[lo, hi], sd_episode=[round(sd_lib, 3), round(sd_con, 3)],
                             episodes_needed={f"effect {e} x floor": [n_for(e, sd_lib), n_for(e, sd_con)] for e in (0.5, 1.0, 2.0)})
        sm, (slo, shi) = J["spec_median"] / fl, [x / fl for x in J["spec_ci"]]
        sd_lib, sd_con = min(sm - slo, shi - sm) / 1.96 * np.sqrt(n_ep), max(sm - slo, shi - sm) / 1.96 * np.sqrt(n_ep)
        row["touch_minus_best_camera (floor units)"] = dict(observed=round(sm, 3), ci=[round(slo, 3), round(shi, 3)],
                                                           sd_episode=[round(sd_lib, 3), round(sd_con, 3)],
                                                           episodes_needed={f"difference {e} x floor": [n_for(e, sd_lib), n_for(e, sd_con)] for e in (0.25, 0.5, 1.0)})
        out["tasks"][task] = row
    print(json.dumps(out["tasks"], indent=1))
    p = Path(__file__).resolve().parents[2] / "results/predictability/power_c004.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
