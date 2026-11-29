"""Equal-budget tuning of every tunable controller, before stage 0 (dev seeds, primary practice condition only).

Each controller (the manual reflex and each established baseline) gets the same number of parameter settings (6),
evaluated on the same development seeds of `slip_ul` only. The best setting per controller (success, then lower
peak pad force) is written to OUT/tuned.json, which stage0.py and the LLM configs load with --tuned. This tunes
controllers, not the benchmark: no task or condition parameter is changed here, and the result does not feed back
into the benchmark. Held-out conditions and test seeds are never used.

  python scripts/reflex/tune.py --config configs/r000_stage0.yaml --out results/r000_tune --seeds 0:24 --workers 16
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage0  # noqa: E402

# 6 settings per controller. Preset overrides are merged into harness.PRESETS; policy settings into the policy.
GRID = {
    "R_tactile_marker": [dict(reflex_overrides={"tactile_step_fast": dict(trigger=dict(above=a), action=dict(step_N=s), decay=dict(after_s=d))})
                         for a, s, d in [(6, 1.0, 0.2), (10, 1.0, 0.2), (6, 2.0, 0.2), (10, 2.0, 0.5), (8, 1.5, 0.5), (14, 1.5, 0.2)]],
    "H_friction_cone": [dict(reflex_overrides={"friction_cone": dict(action=dict(margin=m, mu_init=u))})
                        for m, u in [(1.2, 0.8), (1.4, 0.8), (1.6, 0.8), (1.2, 0.5), (1.4, 0.5), (1.6, 0.5)]],
    "H_slip_pi": [dict(reflex_overrides={"slip_pi": dict(action=dict(kp=kp, ki=ki, leak_N_s=lk))})
                  for kp, ki, lk in [(0.05, 0.3, 0.5), (0.1, 0.5, 1.0), (0.2, 0.5, 1.0), (0.1, 1.0, 1.0), (0.2, 1.0, 2.0), (0.05, 1.0, 0.5)]],
    "P_slip_probe": [dict(policy_params=dict(probe_margin=m, probe_slip_mm_s=t))
                     for m, t in [(1.3, 8), (1.6, 8), (2.0, 8), (1.3, 12), (1.6, 12), (2.0, 12)]],
    "P0_none": [dict(policy_params=dict(mu_prior=u, margin=m)) for u, m in [(0.4, 1.3), (0.6, 1.3), (0.8, 1.3), (0.4, 1.6), (0.6, 1.6), (0.8, 1.6)]],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0:24"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--task", default="slip_ul")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    arms = {x["name"]: x for x in cfg["arms"]}
    lo, hi = map(int, a.seeds.split(":"))
    jobs, keys = [], []
    for name, settings in GRID.items():
        base = arms[name]
        pn = base.get("policy", cfg["default_policy"])
        for k, st_ in enumerate(settings):
            arm = {kk: v for kk, v in base.items() if kk != "policy"}
            arm["reflex_overrides"] = {**arm.get("reflex_overrides", {}), **st_.get("reflex_overrides", {})}
            pol = dict(cfg["policies"][pn], name=pn, **st_.get("policy_params", {}))
            for s in range(cfg["dev_seed_base"] + lo, cfg["dev_seed_base"] + hi):
                jobs.append((a.task, s, arm, pol, dict(cfg["episode"]), a.out)); keys.append((name, k))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for key, rec in zip(keys, pool.map(stage0.run_one, jobs)):
            res.setdefault(key, []).append(rec)
    tuned, table = {}, []
    for name, settings in GRID.items():
        scored = []
        for k in range(len(settings)):
            rs = res[(name, k)]
            scored.append((sum(r["success"] for r in rs) / len(rs), -sum(r["peak_pad_N"] for r in rs) / len(rs), k))
            table.append(dict(controller=name, setting=settings[k], success=scored[-1][0], mean_peak_pad_N=-scored[-1][1]))
        best = max(scored)
        tuned[name] = settings[best[2]]
    (Path(a.out) / "tuning_table.json").write_text(json.dumps(table, indent=1))
    (Path(a.out) / "tuned.json").write_text(json.dumps(tuned, indent=1))
    print(json.dumps(tuned, indent=1))


if __name__ == "__main__":
    main()
