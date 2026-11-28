"""A-008 analysis (confirmatory, pre-registered in WORKSPACE.md): on tasks Kimi K3.1 Pro already solves, do routines
(A1s) cut held-out input tokens? Unit: session, pooled over the buckets. Per session: saving = 1 - A1s held-out
tokens / mean(A0, A0r); below_both = A1s under both notes arms; guard: A1s held-out success not 2+ below their mean.

  python analyze_a008.py --runs RUNS_DIR --out DIR      (RUNS_DIR holds <task>/{A0,A0r,A1s}_sessions{0,1,2})
"""
import argparse, json
from pathlib import Path

import pandas as pd

from analyze_a001 import per_session
from analyze_ab import load


def decide(ps) -> dict:
    """ps: per_session rows with a 'task' column; sessions are (task, session) pairs."""
    w = ps.pivot(index=["task", "session"], columns="cond")
    tok, ho = w["heldout_tokens_in"], w["heldout_success"]
    notes = (tok["A0"] + tok["A0r"]) / 2
    saving = 1 - tok["A1s"] / notes
    below = int((tok["A1s"] < tok[["A0", "A0r"]].min(axis=1)).sum())
    guard = bool((ho["A1s"] - (ho["A0"] + ho["A0r"]) / 2 > -2).all())
    n = len(w)
    if below <= n // 3:
        v = "contradicts"
    elif below >= n - 1 and saving.median() >= 0.25 and guard:
        v = "supports"
    else:
        v = "inconclusive"
    return dict(verdict=v, n_sessions=n, below_both=below, saving_median=float(saving.median()),
                saving=saving.round(3).tolist(), success_guard=guard, heldout_success={c: ho[c].tolist() for c in ("A0", "A0r", "A1s")},
                sessions=[f"{t}:{s}" for t, s in w.index])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ps = pd.concat([per_session(load(p, [0, 1, 2])).assign(task=p.name) for p in sorted(Path(a.runs).iterdir()) if p.is_dir()])
    ps.to_csv(out / "per_session.csv", index=False)
    d = decide(ps)
    (out / "decision.json").write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
