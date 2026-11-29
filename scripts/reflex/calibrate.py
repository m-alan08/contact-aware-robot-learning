"""Stage 0a: calibrate the "window" condition with a method-neutral gate (dev seeds only).

For each cell of a small grid over the window's disturbance and damage parameters, run the static-squeeze arm
(P_safe) and the privileged anticipatory oracle (O_anticipate) on the development seed block. A cell is valid when
P_safe <= 0.2 (static grip cannot solve it) and O_anticipate >= 0.8 (it is solvable by a correctly timed boost). No
reflex arm is run, so the benchmark is not tuned towards the method under test. Pick the valid cell closest to the
grid centre, write it into slip_task.CONDITIONS["window"] in a commit, then run R-000 on the test seed block.

  python scripts/reflex/calibrate.py --config configs/r000_stage0.yaml --out results/r000a --seeds 0:16 --workers 16
"""
import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage0  # noqa: E402

GRID = dict(disturb_g=[[0.8, 1.0], [1.0, 1.2], [1.2, 1.4]], damage_max=[1.2, 2.5, 5.0], soft=[[1.2, 1.35], [1.35, 1.5]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0:16"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    lo, hi = map(int, a.seeds.split(":"))
    arms = {x["name"]: x for x in cfg["arms"]}
    cells = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = []
    for ci, cell in enumerate(cells):
        ep = dict(cfg["episode"], condition_override={"window": cell})
        for an in ("P_safe", "O_anticipate"):
            arm = {k: v for k, v in arms[an].items() if k != "policy"}
            pn = arms[an].get("policy", cfg["default_policy"])
            for s in range(cfg["dev_seed_base"] + lo, cfg["dev_seed_base"] + hi):
                jobs.append((ci, ("slip_transport_window", s, arm, dict(cfg["policies"][pn], name=pn), ep, a.out)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for (ci, _), rec in zip(jobs, pool.map(stage0.run_one, [j for _, j in jobs])):
            res.setdefault(ci, {}).setdefault(rec["arm"], []).append(rec)
    rows = []
    for ci, cell in enumerate(cells):
        rate = lambda arm: sum(r["success"] for r in res[ci][arm]) / len(res[ci][arm])
        why = lambda arm: dict(dropped=sum(r["drops"] > 0 for r in res[ci][arm]), crushed_hard=sum(r["crush_reason"] == "hard_limit" for r in res[ci][arm]),
                               crushed_damage=sum(r["crush_reason"] == "damage" for r in res[ci][arm]))
        ps, po = rate("P_safe"), rate("O_anticipate")
        rows.append(dict(cell=cell, p_safe=round(ps, 3), oracle=round(po, 3), valid=ps <= 0.2 and po >= 0.8,
                         p_safe_fail=why("P_safe"), oracle_fail=why("O_anticipate")))
        print(json.dumps(rows[-1]), flush=True)
    (Path(a.out) / "calibration.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
