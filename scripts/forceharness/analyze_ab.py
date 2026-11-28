"""B-001, A-002 and B-002 analysis with the pre-registered rules (WORKSPACE.md). Reuses analyze_a001's per-session table.

  python analyze_ab.py --b001 RUNS_A001 --a002 RUNS_A002 --out DIR
RUNS_A001 holds {A0,A1,B1}_sessions{1,2,3}; RUNS_A002 holds <task>/{A0,A1,B1}_sessions{0,1}.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from analyze_a001 import per_session


def load(runs: Path, sessions) -> pd.DataFrame:
    rows = []
    for f in sorted(runs.glob("*_sessions*/attempts.jsonl")):
        s = int(f.parent.name.split("sessions")[1])
        if s in sessions:
            rows += [dict(json.loads(l), session=s) for l in f.read_text().splitlines()]
    return pd.DataFrame(rows)


def depth_before_release(runs: Path) -> pd.DataFrame:
    """Peg tasks: ground-truth peg depth (mm) just before the last release, per attempt (evaluation only)."""
    rows = []
    for d in runs.glob("*_sessions*/transcripts/*/transcripts/*/"):
        reps, rec = json.loads((d / "reports.json").read_text()), json.loads((d / "record.json").read_text())
        rel = [i for i, r in enumerate(reps) if r["primitive"] == "release"]
        if rel and rel[-1] > 0:
            rows.append(dict(cond=d.parents[3].name.split("_")[0], session=int(d.parents[3].name.split("sessions")[1]),
                             seed=rec["seed"], depth_mm=reps[rel[-1] - 1]["truth"]["task"]["depth_mm"]))
    return pd.DataFrame(rows)


def b_rule(ps: pd.DataFrame, need_sessions: int, need_total: int) -> dict:
    w = ps.pivot(index="session", columns="cond")
    fc, ho = w["false_claims"], w["heldout_success"]
    fewer, tot, dho = (fc["B1"] < fc["A0"]), int(fc["A0"].sum() - fc["B1"].sum()), ho["B1"] - ho["A0"]
    if tot <= 0 or (dho <= -2).sum() >= 2:
        v = "contradicts"
    elif fewer.sum() >= need_sessions and tot >= need_total and (dho > -2).all():
        v = "supports"
    else:
        v = "inconclusive"
    return dict(verdict=v, false_claims_A0=fc["A0"].tolist(), false_claims_B1=fc["B1"].tolist(), fewer_total=tot,
                heldout_diff=dho.tolist())


def a_rule_bucket(ps: pd.DataFrame) -> dict:
    w = ps.pivot(index="session", columns="cond")
    rt = 1 - w["practice_tokens_in"]["A1"] / w["practice_tokens_in"]["A0"]
    rp = 1 - w["practice_prims"]["A1"] / w["practice_prims"]["A0"]
    dho = w["heldout_success"]["A1"] - w["heldout_success"]["A0"]
    if (dho <= -2).all() or not ((rt > 0) | (rp > 0)).any():
        v = "contradicts"
    elif ((rt >= 0.25) | (rp >= 0.25)).all() and (dho > -2).all():
        v = "supports"
    else:
        v = "inconclusive"
    return dict(verdict=v, token_reduction=rt.round(3).tolist(), prim_reduction=rp.round(3).tolist(), heldout_diff=dho.tolist(),
                a1_routine_defs=int(w["routine_defs"]["A1"].sum()), a1_heldout_routine_runs=int(w["heldout_routine_runs"]["A1"].sum()))


def sign_test(diffs) -> dict:
    pos, neg = int((np.array(diffs) > 0).sum()), int((np.array(diffs) < 0).sum())
    return dict(favourable=pos, unfavourable=neg, ties=len(diffs) - pos - neg,
                p_two_sided=float(binomtest(pos, pos + neg).pvalue) if pos + neg else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b001", required=True)
    ap.add_argument("--a002", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    ps = per_session(load(Path(a.b001), [1, 2, 3]))
    res["B-001"] = b_rule(ps[ps.cond.isin(["A0", "B1"])], need_sessions=2, need_total=3)
    dep = depth_before_release(Path(a.b001))
    res["B-001"]["depth_before_release_median_mm"] = dep[dep.session > 0].groupby("cond").depth_mm.median().round(1).to_dict()
    tables, a_tok, b_fc = [], [], []
    for td in sorted(p for p in Path(a.a002).iterdir() if p.is_dir()):
        ps = per_session(load(td, [0, 1]))
        ps.insert(0, "task", td.name)
        tables.append(ps)
        res.setdefault("A-002", {})[td.name] = a_rule_bucket(ps[ps.cond.isin(["A0", "A1"])])
        res.setdefault("B-002", {})[td.name] = b_rule(ps[ps.cond.isin(["A0", "B1"])], need_sessions=2, need_total=2)
        w = ps.pivot(index="session", columns="cond")
        a_tok += (w["practice_tokens_in"]["A0"] - w["practice_tokens_in"]["A1"]).tolist()
        b_fc += (w["false_claims"]["A0"] - w["false_claims"]["B1"]).tolist()
    res["pooled"] = dict(A1_fewer_practice_tokens=sign_test(a_tok), B1_fewer_false_claims=sign_test(b_fc))
    pd.concat(tables).to_csv(out / "a002_per_session.csv", index=False)
    (out / "ab_decisions.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
