"""A-001 analysis: per-session practice cost and held-out success, A1 minus A0, with the pre-registered rule.

  python scripts/forceharness/analyze_a001.py --runs results/a001/runs --out results/a001 --pilot 1 2 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

COST = ["tokens_in", "tokens_out", "tokens_cached", "model_calls", "prims", "wall_s", "sim_s", "reset_s", "cost_usd"]


def load(runs: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(runs.glob("A*_sessions*/attempts.jsonl")):
        s = int(f.parent.name.split("sessions")[1])
        rows += [dict(json.loads(l), session=s) for l in f.read_text().splitlines()]
    return pd.DataFrame(rows)


def per_session(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["session", "cond"])
    pr = df[df.phase == "practice"].groupby(["session", "cond"])
    ho = df[df.phase == "heldout"].groupby(["session", "cond"])
    out = pr[COST].sum().add_prefix("practice_")
    out["practice_success"] = pr.success.sum()
    out["heldout_success"] = ho.success.sum()
    out["heldout_n"] = ho.size()
    out["heldout_tokens_in"] = ho.tokens_in.sum()
    out["false_claims"] = g.apply(lambda x: int(((x.claimed == True) & (x.success == False)).sum()))
    out["routine_defs"] = g.routine_defs.sum()
    out["routine_def_errors"] = g.routine_def_errors.sum()
    out["heldout_routine_runs"] = ho.routine_runs.sum()
    out["incomplete"] = g.apply(lambda x: int(x.stop_reason.eq("session_budget_exhausted").sum() + x.error.notna().sum()))
    return out.reset_index()


def decide(ps: pd.DataFrame) -> dict:
    """Pre-registered rule (WORKSPACE.md, A-001)."""
    w = ps.pivot(index="session", columns="cond")
    red_tok = 1 - w["practice_tokens_in"]["A1"] / w["practice_tokens_in"]["A0"]
    red_prim = 1 - w["practice_prims"]["A1"] / w["practice_prims"]["A0"]
    dho = w["heldout_success"]["A1"] - w["heldout_success"]["A0"]
    cheaper = (red_tok >= 0.25) | (red_prim >= 0.25)
    n = len(w)
    if (dho <= -2).sum() >= 2 or not ((red_tok > 0) | (red_prim > 0)).any():
        verdict = "contradicts"
    elif n >= 3 and cheaper.sum() >= 2 and (dho >= -1).all():
        verdict = "supports"
    else:
        verdict = "inconclusive"
    used = bool((w["heldout_routine_runs"]["A1"] > 0).any())
    return dict(n_sessions=n, token_reduction=red_tok.round(3).tolist(), prim_reduction=red_prim.round(3).tolist(),
                heldout_diff=dho.tolist(), verdict=verdict, a1_used_routines_heldout=used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pilot", type=int, nargs="+", required=True, help="sessions the decision uses (amendment 1: 1 2 3)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(Path(a.runs))
    df.to_csv(out / "attempts.csv", index=False)
    ps = per_session(df)
    ps.to_csv(out / "per_session.csv", index=False)
    d = decide(ps[ps.session.isin(a.pilot)])
    (out / "decision.json").write_text(json.dumps(d, indent=1))
    print(ps.T.to_string())
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
