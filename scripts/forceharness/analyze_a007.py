"""A-007 analysis (screen, pre-registered in WORKSPACE.md): per bucket, d = A1s held-out successes - mean(A0, A0r)
per session. A bucket is a candidate for a confirmatory run only if d >= 2 in both sessions; this screen can only
flag large effects and makes no claim. Uninformative if both notes arms are at 5 of 5 (ceiling) in both sessions.

  python analyze_a007.py --runs RUNS_DIR --out DIR      (RUNS_DIR holds <task>/{A0,A0r,A1s}_sessions{0,1})
"""
import argparse, json
from pathlib import Path

from analyze_a001 import per_session
from analyze_ab import load


def screen(ps) -> dict:
    w = ps.pivot(index="session", columns="cond")
    ho = w["heldout_success"]
    d = ho["A1s"] - (ho["A0"] + ho["A0r"]) / 2
    if ((ho["A0"] == 5) & (ho["A0r"] == 5)).all():
        v = "uninformative (ceiling)"
    elif (d >= 2).all():
        v = "candidate"
    else:
        v = "no large effect seen"
    return dict(verdict=v, d=d.tolist(), heldout_success={c: ho[c].tolist() for c in ("A0", "A0r", "A1s")},
                sessions_with_heldout_routine_runs=int((w["heldout_routine_runs"]["A1s"] > 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for t in sorted(p.name for p in Path(a.runs).iterdir() if p.is_dir()):
        ps = per_session(load(Path(a.runs) / t, [0, 1]))
        ps.to_csv(out / f"per_session_{t}.csv", index=False)
        res[t] = screen(ps)
    (out / "decision.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
