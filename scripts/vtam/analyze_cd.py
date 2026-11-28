"""C-001 / D-001 analysis on CPU (pre-registered in WORKSPACE.md). Reads pilot.py outputs under --out_root.

  python analyze_cd.py --out_root /workspace/out --data_root /workspace/assets/data --tasks chip peel wipe --dest DIR
"""
import argparse, io, itertools, json, os

import numpy as np
import pandas as pd
from PIL import Image

J, G = slice(0, 6), slice(6, 7)  # normalized executed dims: 6 joints, gripper
GROUPS = ["fut_tac", "fut_vis0", "fut_vis", "cur_tac"]


def rms(d):  # [..., 54, dims] -> [...]: RMS over the chunk of the per-step vector norm
    return np.sqrt((d ** 2).sum(-1).mean(-1))


def effects(norm, conds, dims):
    """norm [N, C, K, 54, 26] -> E [N, C] (median over seeds of RMS change vs native), floor [N] (seed-pair noise)."""
    nat = norm[:, conds.index("native")][..., dims]                                     # [N, K, 54, d]
    E = np.median(rms(norm[..., dims] - nat[:, None]), axis=2)                          # [N, C]
    pairs = list(itertools.combinations(range(nat.shape[1]), 2))
    floor = np.median(np.stack([rms(nat[:, i] - nat[:, j]) for i, j in pairs], 1), axis=1)  # [N]
    return E, floor


def boot(ep, vals, stat, n=2000, seed=0):
    """Episode bootstrap 95% CI of stat(vals over windows); vals [N]."""
    rng, u = np.random.default_rng(seed), np.unique(ep)
    out = [stat(np.concatenate([vals[ep == e] for e in rng.choice(u, len(u))])) for _ in range(n)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def jsonable(o):  # numpy scalars (e.g. int64 step counts from pandas) -> Python numbers
    return o.item()


def verdict(ratio_ci, spec_ci):
    if ratio_ci[0] > 1:
        return "present, position-specific" if spec_ci[0] > 0 else "present, not specific to tactile rows"
    if ratio_ci[1] < 1.5:
        return "absent"
    return "inconclusive"


def contact_proxy(data_root, task, win):
    """GelSight image change at frame t vs the episode's first frame (mean abs pixel difference). A proxy, not slip."""
    out, cache = [], {}
    for p, t in zip(win["parquet"], win["t"]):
        if p not in cache:
            cache[p] = pd.read_parquet(os.path.join(data_root, task, "data/chunk-000", str(p)), columns=["gelsight"])["gelsight"].to_list()
        im = lambda k: np.asarray(Image.open(io.BytesIO(cache[p][k]["bytes"])), np.float32)
        out.append(float(np.abs(im(int(t)) - im(0)).mean()))
    return np.array(out)


def intervene_task(a, task, arm):
    d = os.path.join(a.out_root, f"intervene_{task}_{arm}")
    z, win = np.load(os.path.join(d, "actions.npz")), np.load(os.path.join(d, "windows.npz"))
    norm, raw, conds = z["norm"], z["raw"], list(z["conds"])
    ep = win["ep"]
    res = dict(task=task, arm=arm, n_windows=int(len(ep)), episodes=sorted(map(int, np.unique(ep))), conds=conds,
               native_repeat_max_abs=float(np.abs(norm[:, conds.index("native_rep")] - norm[:, conds.index("native")]).max()))
    prox = contact_proxy(a.data_root, task, win)
    hi = prox >= np.median(prox)
    grip = win["state_norm"][:, 6]
    res["buckets"] = dict(contact_proxy_median=float(np.median(prox)), n_high=int(hi.sum()))
    for name, dims in (("joints", J), ("gripper", G)):
        E, floor = effects(norm, conds, dims)
        r = dict(floor_median=float(np.median(floor)), conds={})
        for k, c in enumerate(conds):
            ratio = E[:, k] / floor
            r["conds"][c] = dict(E_median=float(np.median(E[:, k])), ratio_median=float(np.median(ratio)),
                                 ratio_ci=boot(ep, ratio, np.median),
                                 ratio_contact_high=float(np.median(ratio[hi])), ratio_contact_low=float(np.median(ratio[~hi])),
                                 ratio_grip_high=float(np.median(ratio[grip >= np.median(grip)])),
                                 ratio_grip_low=float(np.median(ratio[grip < np.median(grip)])))
        if "fut_tac_donor" in conds:
            spec = E[:, conds.index("fut_tac_donor")] - E[:, conds.index("fut_vis0_donor")]
            r["spec_median"], r["spec_ci"] = float(np.median(spec)), boot(ep, spec, np.median)
            r["verdict"] = verdict(r["conds"]["fut_tac_donor"]["ratio_ci"], r["spec_ci"])
        res[name] = r
    nat = norm[:, conds.index("native")]
    sm = lambda x: float(np.median((np.diff(x[..., J], 2, axis=-2) ** 2).sum(-1).mean(-1)))
    res["smoothness"] = {c: sm(norm[:, k]) for k, c in enumerate(conds)}
    gt = win["gt_act"]                                                                   # [N, 54, 7] raw
    err = np.sqrt(((np.median(raw[:, conds.index("native")], axis=1)[..., :7] - gt) ** 2).mean(-2))  # [N, 7]
    res["open_loop_rmse_raw"] = dict(joints=float(np.median(err[:, :6].mean(-1))), gripper=float(np.median(err[:, 6])))
    res["_err"] = err
    return res


def localize_task(a, task):
    """C-002: share of the all-layers current-touch effect carried by each layer group, vs random same-size groups."""
    d = os.path.join(a.out_root, f"c2_localize_{task}_full")
    z, win = np.load(os.path.join(d, "localize.npz")), np.load(os.path.join(d, "windows.npz"))
    norm, conds, groups, ep = z["norm"], list(z["conds"]), json.loads(str(z["groups"])), win["ep"]
    E, floor = effects(norm, conds, J)                                                 # [N, C], [N]
    allE = E[:, conds.index("all")]
    assert (allE > 0).all() and (floor > 0).all(), "zero denominator"
    res = dict(task=task, n_windows=int(len(ep)), episodes=sorted(map(int, np.unique(ep))), floor=float(np.median(floor)), groups={})
    for g, ls in groups.items():
        e = E[:, conds.index(g)]
        res["groups"][g] = dict(layers=ls, ratio=float(np.median(e / floor)), share_of_all=float(np.median(e / allE)),
                                share_ci=boot(ep, e / allE, np.median))
    for g in ("cross_view", "within_view", "early", "mid", "late"):
        q, k = res["groups"][g], len(groups[g])
        q["random_max_ratio"] = max(res["groups"][r]["ratio"] for r in groups if r.startswith(f"random{k}_"))
        q["localized"] = bool(q["share_of_all"] >= 0.5 and q["ratio"] > q["random_max_ratio"])
    return res


def specific_task(a, task):
    """C-004: current-touch rows vs each RGB view's current rows (same size), all layers and late layers."""
    d = os.path.join(a.out_root, f"c4_specific_{task}_full")
    z, win = np.load(os.path.join(d, "specific.npz")), np.load(os.path.join(d, "windows.npz"))
    norm, conds, ep = z["norm"], list(z["conds"]), win["ep"]
    res = dict(task=task, n_windows=int(len(ep)), episodes=sorted(map(int, np.unique(ep))))
    for name, dims in (("joints", J), ("gripper", G)):
        E, floor = effects(norm, conds, dims)                                          # [N, C], [N]
        e = {c: E[:, k] for k, c in enumerate(conds)}
        assert (floor > 0).all() and all((e[f"{g}_all"] > 0).all() for g in ("cur_tac", "cur_vis0", "cur_vis1")), "zero denominator"
        r = dict(floor_median=float(np.median(floor)),
                 conds={c: dict(E_median=float(np.median(v)), ratio_median=float(np.median(v / floor)), ratio_ci=boot(ep, v / floor, np.median))
                        for c, v in e.items() if c != "native"})
        spec = e["cur_tac_all"] - np.maximum(e["cur_vis0_all"], e["cur_vis1_all"])    # touch minus the larger camera view
        r |= dict(spec_median=float(np.median(spec)), spec_ci=boot(ep, spec, np.median), spec_floor_median=float(np.median(spec / floor)),
                  spec_by_view={v: boot(ep, e["cur_tac_all"] - e[f"{v}_all"], np.median) for v in ("cur_vis0", "cur_vis1")},
                  late_share={g: dict(median=float(np.median(e[f"{g}_late"] / e[f"{g}_all"])), ci=boot(ep, e[f"{g}_late"] / e[f"{g}_all"], np.median))
                              for g in ("cur_tac", "cur_vis0", "cur_vis1")})
        v = verdict(r["conds"]["cur_tac_all"]["ratio_ci"], r["spec_ci"])
        r["verdict"] = "present, specific but under half the noise floor" if v == "present, position-specific" and r["spec_floor_median"] < 0.5 else v
        res[name] = r
    return res


def profile_task(a, task, arm):
    d = os.path.join(a.out_root, f"{a.prefix}profile_{task}_{arm}")
    P = json.load(open(os.path.join(d, "profile.json")))
    rows = pd.DataFrame(P["rows"])
    tab = rows.groupby(["variant", "steps"])[["vae_ms", "wm_ms", "act_ms", "total_ms", "peak_mb"]].median().round(2)
    S = np.load(os.path.join(d, "steps_actions.npz"))
    norm, steps = S["norm"], list(S["steps"])                                            # [W, S, K, 54, 26]
    full, low = norm[:, 0], norm[:, 1]
    pairs = list(itertools.combinations(range(full.shape[1]), 2))
    floor = np.median(np.stack([rms(full[:, i, :, J] - full[:, j, :, J]) for i, j in pairs], 1))
    change = np.median(rms(low[..., J] - full[..., J]))
    by_steps = {int(n): float(np.median(rms(norm[:, k, :, :, J] - full[..., J]))) for k, n in enumerate(steps)}   # D-002
    return dict(task=task, arm=arm, table=tab.reset_index().to_dict("records"), pipeline=P["pipeline"], weights_mb=P["weights_mb"],
                steps=steps, low_vs_default_joint_change=float(change), joint_noise_floor=float(floor),
                joint_change_by_steps=by_steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--tasks", required=True, nargs="+")
    p.add_argument("--dest", required=True)
    p.add_argument("--prefix", required=True, help="profile-directory prefix of the stage: '' for G0-G2, 'd2_' for D-002")
    a = p.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    out = dict(intervene=[], profile=[], paired_open_loop={})
    for t in a.tasks:
        arms = {}
        for arm in ("full", "latefuse"):
            if os.path.exists(os.path.join(a.out_root, f"{a.prefix}profile_{t}_{arm}", "profile.json")):
                out["profile"].append(profile_task(a, t, arm))
            if os.path.exists(os.path.join(a.out_root, f"intervene_{t}_{arm}", "actions.npz")):
                arms[arm] = intervene_task(a, t, arm)
        if len(arms) == 2:                         # same windows in both arms: paired open-loop error, latefuse - full
            dj = arms["latefuse"]["_err"][:, :6].mean(-1) - arms["full"]["_err"][:, :6].mean(-1)
            ep = np.load(os.path.join(a.out_root, f"intervene_{t}_full", "windows.npz"))["ep"]
            out["paired_open_loop"][t] = dict(joint_rmse_diff_median=float(np.median(dj)), ci=boot(ep, dj, np.median))
        for r in arms.values():
            r.pop("_err")
            out["intervene"].append(r)
    out["specific"] = [specific_task(a, t) for t in a.tasks if os.path.exists(os.path.join(a.out_root, f"c4_specific_{t}_full", "specific.npz"))]
    out["localize"] = [localize_task(a, t) for t in a.tasks if os.path.exists(os.path.join(a.out_root, f"c2_localize_{t}_full", "localize.npz"))]
    full = {r["task"]: r for r in out["profile"] if r["arm"] == "full"}
    late = {r["task"]: r for r in out["profile"] if r["arm"] == "latefuse"}
    for t in set(full) & set(late):              # D-001 rule: trained latefuse arm vs full arm, total call at default steps
        tot = lambda r: next(x["total_ms"] for x in r["table"] if x["variant"] == "native" and x["steps"] == r["steps"][0])
        s = 1 - tot(late[t]) / tot(full[t])
        out.setdefault("d_rule", {})[t] = dict(latefuse_speedup=round(s, 3),
                                              verdict="meaningful" if s >= 0.2 else ("small" if s < 0.1 else "between"))
    json.dump(out, open(os.path.join(a.dest, "cd_summary.json"), "w"), indent=1, default=jsonable)
    print(json.dumps(out, indent=1, default=jsonable)[:6000])


if __name__ == "__main__":
    main()
