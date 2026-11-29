"""Closed-loop analysis for E3/E4/E5 (paired seeds), CPU.

Inputs per arm: either the N0-TWAM adapter's episodes.jsonl, or a UniVTAC eval log (scripts/eval_policy.py writes
lines like "[  3] Seed 1000002 success after ..."), parsed here.

  python scripts/tactile_wam/closed_loop_stats.py --arm native=PATH --arm T=PATH --arm V=PATH --arm TV=PATH \\
      [--reference released_log=PATH] --out summary.json

Reports per arm success with a Wilson 95% CI, and paired (same-seed) differences with a paired bootstrap CI and an
exact McNemar p. The factorial decomposition (PAPER_PLAN.md section 3), with drop D_X = success(native) - success(X):
  unique touch       D_T > 0                    touch matters with vision intact (it need not exceed D_V)
  redundancy         I = D_TV - D_T - D_V > 0   removing both hurts more than the sum (each can stand in for the other)
  complementarity    I < 0 with D_T, D_V > 0     each is necessary; removing one already loses what both give
Equivalence (TOST): "no effect" is claimed only if the 90% CI of a difference lies inside +/- sesoi (default 0.10 success).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict

import numpy as np

LOG_RE = re.compile(r"Seed (\d+) (success|failed)")


def load(path: str) -> Dict[int, bool]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return {int(r["seed"]): bool(r["success"]) for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())}
    out = {}
    for m in LOG_RE.finditer(p.read_text()):
        out[int(m.group(1))] = m.group(2) == "success"            # a re-run seed keeps its last outcome
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def boot(fn, seeds, n=5000, rng=None, alpha=0.05):
    rng = rng or np.random.default_rng(0)
    s = np.asarray(seeds)
    vals = [fn(s[rng.integers(0, len(s), len(s))]) for _ in range(n)]
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def summarize(arms: Dict[str, Dict[int, bool]], sesoi=0.10):
    out = dict(arms={}, paired={}, factorial=None)
    for a, d in arms.items():
        k = sum(d.values())
        out["arms"][a] = dict(n=len(d), success=round(k / max(len(d), 1), 3), wilson95=wilson(k, len(d)))
    if "native" in arms:
        nat = arms["native"]
        for a, d in arms.items():
            if a == "native":
                continue
            seeds = sorted(set(nat) & set(d))
            drop = lambda s: float(np.mean([nat[i] - d[i] for i in s]))
            b = sum(nat[i] and not d[i] for i in seeds); c = sum(d[i] and not nat[i] for i in seeds)
            ci90 = boot(drop, seeds, alpha=0.10)
            out["paired"][a] = dict(n=len(seeds), drop=round(drop(seeds), 3), ci95=boot(drop, seeds), mcnemar_p=round(mcnemar(b, c), 4),
                                    equivalent_within_sesoi=bool(-sesoi < ci90[0] and ci90[1] < sesoi), sesoi=sesoi)
        if all(k in arms for k in ("T", "V", "TV")):
            seeds = sorted(set(nat) & set(arms["T"]) & set(arms["V"]) & set(arms["TV"]))
            D = lambda a, s: np.mean([nat[i] - arms[a][i] for i in s])
            I = lambda s: float(D("TV", s) - D("T", s) - D("V", s))
            out["factorial"] = dict(n=len(seeds), D_T=round(float(D("T", seeds)), 3), D_V=round(float(D("V", seeds)), 3),
                                    D_TV=round(float(D("TV", seeds)), 3), interaction=round(I(seeds), 3), interaction_ci95=boot(I, seeds),
                                    D_T_ci95=boot(lambda s: float(D("T", s)), seeds))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=path")
    ap.add_argument("--reference", action="append", default=[], help="name=path of a released eval log (reproduction check)")
    ap.add_argument("--sesoi", type=float, default=0.10); ap.add_argument("--out")
    a = ap.parse_args()
    arms = {k: load(v) for k, v in (x.split("=", 1) for x in a.arm)}
    res = summarize(arms, a.sesoi)
    for x in a.reference:                       # reproduction: our native vs the released per-seed outcomes
        k, v = x.split("=", 1)
        ref, nat = load(v), arms.get("native", {})
        seeds = sorted(set(ref) & set(nat))
        agree = float(np.mean([ref[s] == nat[s] for s in seeds])) if seeds else None
        res.setdefault("reproduction", {})[k] = dict(n=len(seeds), ref_success=round(np.mean([ref[s] for s in seeds]), 3) if seeds else None,
                                                    our_success=round(np.mean([nat[s] for s in seeds]), 3) if seeds else None,
                                                    per_seed_agreement=agree)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
