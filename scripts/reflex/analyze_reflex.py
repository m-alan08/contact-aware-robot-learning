"""Analysis for R-000 (stage 0, scripted) and R-002..R-004 (LLM sessions). Pre-registered contrasts are listed in
docs/reflex/PROTOCOL.md; this script computes exactly those and prints a JSON summary.

  python scripts/reflex/analyze_reflex.py stage0 results/r000/episodes.jsonl
  python scripts/reflex/analyze_reflex.py sessions results/r002 --treat L_man --ref L_inv --replicate L0 L0r

stage0: per condition and arm, success rate with a seed-bootstrap 95% CI, and every pre-registered paired contrast
(same seeds) as a success difference with paired-bootstrap CI and an exact McNemar p, Holm-corrected within the
family. Plus drops, damage, false-trigger rate per fire and per minute held, median latency.
sessions: the unit is the session (memory makes attempts within a session dependent). Per session: held-out
successes, false claims, held-out model calls and input tokens per attempt, practice tokens (acquisition cost), and
the amortized cost per held-out success after N attempts. Treatment effects are paired by session (same seeds) and
compared with the replicate-arm difference |L0 - L0r|, the noise yardstick (A-006 showed 15 vs 7 of 30 between
identical arms).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

STAGE0_CONTRASTS = [   # (treatment, reference, question); treatment is the manual reflex with the degraded slip channel
    ("R_tactile_marker", "P0_none", "does the autonomous tactile reflex help at all"),
    ("R_tactile_marker", "P_invoked", "automatic vs between-primitive invocation of the same recovery"),
    ("R_tactile_marker", "P_safe", "reactive grip vs the safest static grip the stated information allows"),
    ("R_tactile_marker", "P_slip_probe", "reactive grip vs established adaptive minimum-grip probing"),
    ("R_tactile_marker", "H_friction_cone", "packaged reflex vs established friction-cone controller"),
    ("R_tactile_marker", "H_slip_pi", "packaged reflex vs established continuous slip feedback"),
    ("R_tactile_marker", "R_wrist", "tactile vs wrist-F/T trigger"),
    ("R_tactile_marker", "R_vision", "tactile vs slow-camera trigger"),
    ("R_tactile_marker", "R_periodic", "contact-conditioned vs blind trigger"),
    ("R_tactile_forces", "R_tactile_marker", "pad forces only vs degraded slip channel"),
    ("R_tactile_ideal", "R_tactile_marker", "idealised vs degraded slip channel (sensing sensitivity)"),
]
NONREACTIVE_MATCHED = ["P0_none", "P_safe", "P_static_mid", "P_slip_probe"]     # realistic, no per-tick control
ESTABLISHED_REACTIVE = ["H_friction_cone", "H_slip_pi"]
ORACLES = ["O_static", "O_anticipate"]
PRIMARY = ["slip_ul", "slip_ul_lowfric", "slip_ul_heavy", "slip_ul_fragile"]   # gate conditions (absolute family)
FEASIBLE_MIN = 0.6         # the anticipatory oracle must solve at least this share of seeds
NEED_MIN = 0.15            # O_anticipate - best matched non-reactive baseline, paired-bootstrap lower bound > 0.05


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [None, None]
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return [round(float(np.quantile(m, 0.025)), 3), round(float(np.quantile(m, 0.975)), 3)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def stage0(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], r["arm"])][r["seed"]] = r
    out = dict(arms={}, contrasts={})
    for (task, arm), d in sorted(by.items()):
        v = list(d.values())
        held_s = sum(r["sim_time_s"] for r in v) / 60
        fires = sum(r["reflex_fires"] for r in v)
        lat = [r["reflex_latency_med_s"] for r in v if r["reflex_latency_med_s"] is not None]
        out["arms"][f"{task}/{arm}"] = dict(
            n=len(v), success=round(np.mean([r["success"] for r in v]), 3), success_ci=boot_ci([r["success"] for r in v]),
            drops_per_ep=round(np.mean([r["drops"] for r in v]), 3), crushed=round(np.mean([r["crushed"] for r in v]), 3),
            damage_mean=round(np.mean([r["damage"] for r in v]), 3), max_slip_mm_med=round(float(np.median([r["max_slip_mm"] for r in v])), 2),
            fires_per_ep=round(fires / len(v), 2), false_per_fire=round(sum(r["reflex_false"] for r in v) / fires, 3) if fires else None,
            false_per_min=round(sum(r["reflex_false"] for r in v) / max(held_s, 1e-9), 3),
            latency_med_s=round(float(np.median(lat)), 3) if lat else None,
            sim_time_med_s=round(float(np.median([r["sim_time_s"] for r in v])), 1),
            engine_or_tool_errors=sum(bool(r.get("error")) for r in v))
    tasks = sorted({t for t, _ in by})
    for task in tasks:
        fam, ps = [], []
        for t_arm, r_arm, q in STAGE0_CONTRASTS:
            a, b = by.get((task, t_arm)), by.get((task, r_arm))
            if not a or not b:
                continue
            seeds = sorted(set(a) & set(b))
            d = [int(a[s]["success"]) - int(b[s]["success"]) for s in seeds]
            bb = sum(x == 1 for x in d); cc = sum(x == -1 for x in d)
            p = mcnemar_exact(bb, cc)
            fam.append(dict(treat=t_arm, ref=r_arm, question=q, n=len(seeds), diff=round(float(np.mean(d)), 3),
                            ci=boot_ci(d), b_treat_only=bb, c_ref_only=cc, p=round(p, 4)))
            ps.append(p)
        for f, pa in zip(fam, holm(ps)):
            f["p_holm"] = round(pa, 4)
        out["contrasts"][task] = fam
    out["go_no_go"] = go_no_go(by, out, tasks)
    return out


def paired_diff(a, b):
    seeds = sorted(set(a) & set(b))
    d = [int(a[s]["success"]) - int(b[s]["success"]) for s in seeds]
    return (float(np.mean(d)) if d else None), boot_ci(d), len(seeds)


def go_no_go(by, out, tasks):
    """PROTOCOL section 3, gate G0. Method-neutral: only oracles and matched NON-reactive baselines enter the
    feasibility and need tests; no reflex or reactive-controller result can open the gate.
      feasible: O_anticipate success >= FEASIBLE_MIN
      need:     O_anticipate - (best matched non-reactive baseline) >= NEED_MIN, paired-bootstrap lower bound > 0.05
      need_full_info: O_anticipate - O_static (does reactive control matter even with perfect static information?)
      headroom: O_anticipate - best established reactive controller (room left for anything new; descriptive)
    go_llm = some PRIMARY condition is feasible with need. H0.1 (autonomy) additionally gates R-002."""
    res = {}
    for task in tasks:
        orc = by.get((task, "O_anticipate"))
        if not orc:
            continue
        rate = lambda arm: out["arms"].get(f"{task}/{arm}", {}).get("success")
        nonre = {arm: rate(arm) for arm in NONREACTIVE_MATCHED if rate(arm) is not None}
        best_nonre = max(nonre, key=nonre.get) if nonre else None
        need = paired_diff(orc, by[(task, best_nonre)]) if best_nonre else (None, [None, None], 0)
        est = {arm: rate(arm) for arm in ESTABLISHED_REACTIVE if rate(arm) is not None}
        r = dict(oracle_anticipate=rate("O_anticipate"), oracle_static=rate("O_static"), best_matched_nonreactive=best_nonre,
                 best_matched_nonreactive_success=nonre.get(best_nonre), need=need[0], need_ci=need[1],
                 need_full_info=(paired_diff(orc, by[(task, "O_static")])[0] if by.get((task, "O_static")) else None),
                 best_established_reactive=(max(est.values()) if est else None),
                 headroom_over_established=((rate("O_anticipate") - max(est.values())) if est else None))
        r["feasible"] = bool(r["oracle_anticipate"] is not None and r["oracle_anticipate"] >= FEASIBLE_MIN)
        r["need_reactive"] = bool(need[0] is not None and need[0] >= NEED_MIN and need[1][0] is not None and need[1][0] > 0.05)
        res[task] = r
    prim = [t for t in PRIMARY if t in res]
    go = any(res[t]["feasible"] and res[t]["need_reactive"] for t in prim)
    h01 = {}
    for t in prim:
        c = next((x for x in out["contrasts"].get(t, []) if x["treat"] == "R_tactile_marker" and x["ref"] == "P_invoked"), None)
        if c:
            h01[t] = bool(c["diff"] >= 0.15 and c["p_holm"] < 0.05)
    return dict(per_condition=res, go_llm_stage1_gate=go, h0_1_autonomy=h01,
                go_llm_stage2=bool(go and any(h01.get(t) for t in prim if res[t]["feasible"] and res[t]["need_reactive"])),
                rule="go_llm_stage1_gate: some primary condition feasible (oracle >= 0.6) with need >= 0.15 (CI lower > 0.05); "
                     "go_llm_stage2 additionally needs H0.1 on such a condition. Stage 1 (verification) does not depend on this.")
    return out


def sessions(root, treat, ref, replicate):
    per = defaultdict(dict)
    for f in Path(root).glob("*_s*/attempts.jsonl"):
        arm, s = f.parent.name.rsplit("_s", 1)
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        pr = [r for r in rows if r["phase"] == "practice" and "tokens_in" in r]
        ho = [r for r in rows if r["phase"] == "heldout" and "tokens_in" in r]
        if not ho:
            continue
        succ = sum(r["success"] for r in ho)
        per[arm][int(s)] = dict(
            heldout_success=succ, heldout_n=len(ho), heldout_shifted_success=sum(r["success"] for r in ho if r["task"] != "slip_transport"),
            false_claims=sum(bool(r["false_claim"]) for r in ho), drops=sum(r["drops"] for r in ho),
            heldout_calls_per_attempt=np.mean([r["attempt_calls"] for r in ho]), heldout_tin_per_attempt=np.mean([r["attempt_tin"] for r in ho]),
            practice_tin=sum(r["tokens_in"] for r in pr), practice_cost=sum(r["cost_usd"] for r in pr),
            heldout_cost=sum(r["cost_usd"] for r in ho), reflex_fires=sum(r["reflex_fires"] for r in ho),
            reflex_false=sum(r["reflex_false"] for r in ho), gate_rejects=sum(r["gate_rejects"] for r in ho),
            n_reflexes=ho[-1].get("n_reflexes", 0))
    out = dict(arms={a: dict(sessions=len(v), **{k: round(float(np.mean([x[k] for x in v.values()])), 3)
                                              for k in next(iter(v.values()))}) for a, v in per.items()})

    def paired(a, b, key):
        s = sorted(set(per.get(a, {})) & set(per.get(b, {})))
        d = [per[a][i][key] - per[b][i][key] for i in s]
        if not d:
            return None
        sign_p = mcnemar_exact(sum(x > 0 for x in d), sum(x < 0 for x in d))
        return dict(n_sessions=len(s), mean_diff=round(float(np.mean(d)), 3), ci=boot_ci(d), sign_p=round(sign_p, 4), d=[round(x, 3) for x in d])

    keys = ("heldout_success", "heldout_shifted_success", "false_claims", "heldout_tin_per_attempt", "heldout_calls_per_attempt", "practice_tin")
    out["treat_vs_ref"] = {k: paired(treat, ref, k) for k in keys} if treat and ref else {}
    if replicate and len(replicate) == 2:
        out["replicate_noise"] = {k: paired(replicate[0], replicate[1], k) for k in keys}
    # amortized cost per held-out success after N attempts: (practice cost + N * held-out cost per attempt) / (N * rate)
    am = {}
    for a, v in per.items():
        rate = np.mean([x["heldout_success"] / x["heldout_n"] for x in v.values()])
        pc = np.mean([x["practice_cost"] for x in v.values()])
        hc = np.mean([x["heldout_cost"] / x["heldout_n"] for x in v.values()])
        am[a] = {str(N): (round(float((pc + N * hc) / (N * rate)), 4) if rate > 0 else None) for N in (6, 30, 100, 1000)}
    out["amortized_cost_per_success_usd"] = am
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stage0", "sessions"])
    ap.add_argument("path")
    ap.add_argument("--treat"); ap.add_argument("--ref"); ap.add_argument("--replicate", nargs="*")
    a = ap.parse_args()
    res = stage0(a.path) if a.mode == "stage0" else sessions(a.path, a.treat, a.ref, a.replicate)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
