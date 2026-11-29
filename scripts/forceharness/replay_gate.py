"""#8 offline count ($0 test): replay logged peg attempts through every candidate completion rule.

  python scripts/forceharness/replay_gate.py --dev RUNS_A001 RUNS_A002/peg_in_hole_hard_ood RUNS_A003 RUNS_A004 \\
                                             --test RUNS_A005 RUNS_A006 --out results/v000

Each RUNS dir is a session root as written by session.py (<cond>_<block><s>/transcripts/.../{record,reports,
transcript}.json). For every attempt that ended with done(success=true), each rule is evaluated on the reports and
scene the agent had at that moment, and compared with the simulator outcome (record.success, evaluation only):

  blocked      rule rejects, outcome failure   (a false claim the gate would have stopped)
  false_reject rule rejects, outcome success   (a correct claim the gate would have refused)
  missed       rule accepts, outcome failure
  accepted_ok  rule accepts, outcome success

Pre-registered selection (docs/agent/PEG_GATE.md): on the DEV split, among rules with false-rejection rate <= 10%
of correct claims, pick the one that blocks the most false claims (ties: fewer false rejections, then the order in
completion_gate.RULES). It is confirmed on the TEST split: go if it blocks >= 50% of false claims there with
false rejections <= 10%. The replay is counterfactual for the first done only; whether a rejected agent then fixes the
attempt is what the online experiment (V-001) measures.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import completion_gate as cg


def attempts(root: Path):
    for d in sorted(root.glob("*/transcripts/*/transcripts/*/")):
        rec_p, rep_p, tr_p = d / "record.json", d / "reports.json", d / "transcript.json"
        if not (rec_p.exists() and rep_p.exists() and tr_p.exists()):
            continue
        rec = json.loads(rec_p.read_text())
        if not str(rec.get("task", "")).startswith("peg_in_hole"):
            continue
        yield d, rec, json.loads(rep_p.read_text()), json.loads(tr_p.read_text())


def score(roots, split):
    rows = []
    for root in roots:
        for d, rec, reps, msgs in attempts(Path(root)):
            sess_dir = d.parents[3].name
            base = dict(split=split, root=str(root), session_dir=sess_dir, cond=sess_dir.split("_")[0], seed=rec["seed"],
                        phase=d.parent.parent.name, success=bool(rec["success"]), claimed=rec.get("claimed_success"))
            if rec.get("claimed_success") is not True:
                rows.append(dict(base, rule=None, verdict="no_success_claim"))
                continue
            scene = cg.scene_from_transcript(msgs)
            for rule in cg.RULES:
                res = cg.check(rule, reps, scene)
                v = ("accepted_ok" if base["success"] else "missed") if res["ok"] else ("false_reject" if base["success"] else "blocked")
                f = res["facts"]
                rows.append(dict(base, rule=rule, verdict=v, depth_contact_mm=_mm(f.get("depth_below_contact_m")),
                                 depth_surface_mm=_mm(f.get("depth_below_surface_m")), depth_scene_mm=_mm(f.get("depth_below_scene_hole_m")),
                                 retract_mm=_mm(f.get("retract_m")), failed="; ".join(res["failed"])))
    return rows


def _mm(x):
    return None if x is None else round(1000 * float(x), 1)


def summarize(rows):
    out = {}
    for rule in cg.RULES:
        r = [x for x in rows if x["rule"] == rule]
        c = {k: sum(x["verdict"] == k for x in r) for k in ("blocked", "false_reject", "missed", "accepted_ok")}
        fc, ok = c["blocked"] + c["missed"], c["false_reject"] + c["accepted_ok"]
        out[rule] = dict(**c, false_claims=fc, correct_claims=ok,
                         blocked_share=round(c["blocked"] / fc, 3) if fc else None,
                         false_reject_rate=round(c["false_reject"] / ok, 3) if ok else None)
    return out


def select(dev):
    ok = [(v["blocked"], -v["false_reject"], -i, k) for i, (k, v) in enumerate(dev.items())
          if v["false_reject_rate"] is not None and v["false_reject_rate"] <= 0.10]
    return max(ok)[3] if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = score(a.dev, "dev") + score(a.test, "test")
    with open(out / "replay_rows.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    dev = summarize([r for r in rows if r["split"] == "dev"])
    test = summarize([r for r in rows if r["split"] == "test"])
    chosen = select(dev)
    res = dict(dev=dev, test=test, chosen_on_dev=chosen,
               n_attempts=dict(dev=len({(r["root"], r["session_dir"], r["seed"]) for r in rows if r["split"] == "dev"}),
                               test=len({(r["root"], r["session_dir"], r["seed"]) for r in rows if r["split"] == "test"})))
    if chosen and test.get(chosen, {}).get("false_claims"):
        t = test[chosen]
        res["test_decision"] = dict(rule=chosen, blocked_share=t["blocked_share"], false_reject_rate=t["false_reject_rate"],
                                    go=bool(t["blocked_share"] >= 0.5 and (t["false_reject_rate"] or 0) <= 0.10))
    (out / "replay_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
