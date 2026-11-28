"""A-003 analysis (pre-registered in WORKSPACE.md): A1s vs A0, with the replicate A0r giving arm-to-arm variance.

  python analyze_a003.py --runs RUNS_DIR --out DIR      (RUNS_DIR holds {A0,A0r,A1s}_sessions{0..3})
"""
import argparse, json
from pathlib import Path

from analyze_a001 import per_session
from analyze_ab import load


def decide(ps) -> dict:
    w = ps.pivot(index="session", columns="cond")
    tok, ho = w["practice_tokens_in"], w["heldout_success"]
    red = 1 - tok["A1s"] / tok["A0"]                   # A1s saving vs A0
    arm = (tok["A0r"] - tok["A0"]).abs() / tok["A0"]   # arm-to-arm spread with no treatment
    dho = ho["A1s"] - ho["A0"]
    used = int((w["heldout_routine_runs"]["A1s"] > 0).sum())
    cheaper = (red >= 0.25) & (red > arm)
    if (red <= 0).sum() >= 3 or (dho <= -2).sum() >= 2:
        v = "contradicts"
    elif cheaper.sum() >= 3 and (dho >= -1).all() and used >= 2:
        v = "supports"
    else:
        v = "inconclusive"
    ho_tok = w["heldout_tokens_in"]
    return dict(verdict=v, saving_vs_A0=red.round(3).tolist(), arm_spread=arm.round(3).tolist(),
                saving_vs_A0r=(1 - tok["A1s"] / tok["A0r"]).round(3).tolist(), heldout_diff=dho.tolist(),
                heldout_success={c: ho[c].tolist() for c in ("A0", "A0r", "A1s")},
                heldout_tokens={c: ho_tok[c].tolist() for c in ("A0", "A0r", "A1s")},
                sessions_with_heldout_routine_runs=used, routine_defs=int(w["routine_defs"]["A1s"].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ps = per_session(load(Path(a.runs), [0, 1, 2, 3]))
    ps.to_csv(out / "per_session.csv", index=False)
    d = decide(ps)
    (out / "decision.json").write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
