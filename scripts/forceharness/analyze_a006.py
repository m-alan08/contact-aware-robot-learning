"""A-006 analysis (confirmatory, pre-registered in WORKSPACE.md): do routines (A1s) raise held-out success with
Kimi K3.1 Pro? Unit: session (memory carries across attempts). d = A1s held-out successes - mean(A0, A0r).

  python analyze_a006.py --runs RUNS_DIR --out DIR      (RUNS_DIR holds {A0,A0r,A1s}_sessions{0..5})
"""
import argparse, json
from itertools import product
from pathlib import Path

from analyze_a001 import per_session
from analyze_ab import load


def signed_rank_p(d) -> float:
    """One-sided exact Wilcoxon signed-rank p (H1: d > 0); zeros dropped, ties get average ranks."""
    d = [x for x in d if x != 0]
    a = sorted(abs(x) for x in d)
    rank = {v: sum(i + 1 for i, u in enumerate(a) if u == v) / a.count(v) for v in set(a)}
    obs = sum(rank[abs(x)] for x in d if x > 0)
    tot = [sum(rank[abs(x)] for x, s in zip(d, signs) if s) for signs in product([0, 1], repeat=len(d))]
    return sum(t >= obs for t in tot) / len(tot)


def decide(ps) -> dict:
    w = ps.pivot(index="session", columns="cond")
    ho, tok = w["heldout_success"], w["heldout_tokens_in"]
    d = ho["A1s"] - (ho["A0"] + ho["A0r"]) / 2
    if d.mean() <= 0:
        v = "contradicts"
    elif d.mean() >= 1 and (d > 0).sum() >= 5:
        v = "supports"
    else:
        v = "inconclusive"
    return dict(verdict=v, d=d.tolist(), d_mean=float(d.mean()), sessions_d_positive=int((d > 0).sum()),
                signed_rank_p=signed_rank_p(d.tolist()), heldout_success={c: ho[c].tolist() for c in ("A0", "A0r", "A1s")},
                heldout_tokens_below_both=int((tok["A1s"] < tok[["A0", "A0r"]].min(axis=1)).sum()),
                sessions_with_heldout_routine_runs=int((w["heldout_routine_runs"]["A1s"] > 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ps = per_session(load(Path(a.runs), list(range(6))))
    ps.to_csv(out / "per_session.csv", index=False)
    d = decide(ps)
    (out / "decision.json").write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
