"""C-007 analysis (CPU). Decision rules are fixed in docs/tactile_wam/TOUCH_PATHWAY.md before any GPU run.

  python scripts/vtam/analyze_pathway.py OUT_chip [OUT_wipe ...] --dest results/tp001
Reads OUT/pathway.npz from scripts/vtam/pathway.py. Distances: RMS over the 54-step chunk of the per-step norm over the
6 normalised joint dims (C-series convention; gripper reported too), median over sampler seeds, paired by seed. Scale:
the window's seed-pair noise floor. CIs: episode bootstrap (2000 resamples), 95%.
"""
import argparse, itertools, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tactile_wam"))
import analysis as an  # noqa: E402  (innovation, probe_auroc: shared with E1)

J, G = slice(0, 6), slice(6, 7)
MIN_GAIN = 1.1  # smallest steering gain of interest (10% more touch sensitivity)


def rms(d):  # [..., 54, dims] -> [...]
    return np.sqrt((d ** 2).sum(-1).mean(-1))


def dist(X, Y, dims=J):  # [N, K, 54, 26] x2 -> [N]: median over seeds of the paired RMS distance
    return np.median(rms(X[..., dims] - Y[..., dims]), axis=-1)


def floor(nat, dims=J):  # [N, K, 54, 26] -> [N]: median seed-pair distance (sampler noise)
    K = nat.shape[1]
    return np.median(np.stack([rms(nat[:, i, :, dims] - nat[:, j, :, dims]) for i, j in itertools.combinations(range(K), 2)], 1), 1)


def boot(ep, fn, n=2000, seed=0):
    """fn(index array) -> scalar. Returns [point, lo, hi] with an episode bootstrap."""
    u = np.unique(ep)
    by = {e: np.where(ep == e)[0] for e in u}
    rng = np.random.default_rng(seed)
    pt = float(fn(np.arange(len(ep))))
    bs = [fn(np.concatenate([by[e] for e in rng.choice(u, len(u))])) for _ in range(n)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return [pt, float(lo), float(hi)]


def ratio_of_medians(a, b):
    return lambda ix: np.median(a[ix]) / max(np.median(b[ix]), 1e-12)


def route_verdict(total_e, d_share, i_share):
    """Q1. total_e: CI of the total effect in floor units; shares: CIs of direct / indirect share of the total."""
    if total_e[1] <= 1:
        return "no effect to decompose (total not above the sampler floor)"
    if d_share[1] > 0.5 and i_share[1] > 0.5:
        return "both (either path alone carries most of the effect: redundant routes)"
    if d_share[1] > 0.5 and i_share[2] < 0.5:
        return "direct (the action expert reads touch off the touch rows)"
    if i_share[1] > 0.5 and d_share[2] < 0.5:
        return "indirect (touch reaches the action through camera rows)"
    return "mixed / inconclusive"


def steer_verdict(g_tac, delta):
    """Q2. g_tac: CI of the touch-sensitivity gain under touch steering; delta: CI of log gain (touch steer) - log gain
    (same-size camera steer)."""
    if g_tac[1] > MIN_GAIN and delta[1] > 0:
        return "supports: steering the touch keys raises touch sensitivity, more than steering a camera view"
    if g_tac[2] < MIN_GAIN:
        return "contradicts: touch steering does not raise touch sensitivity by the smallest gain of interest"
    if delta[2] < np.log(MIN_GAIN):
        return "contradicts: the gain is not specific to the touch keys (a camera steer does as much)"
    return "inconclusive"


def decompose(Z, ep, dims=J):
    D, conds = Z["decomp"], list(Z["decomp_conds"])
    nat = D[:, conds.index("native")]
    fl = floor(nat, dims)
    E = {c: dist(D[:, i], nat, dims) for i, c in enumerate(conds) if c != "native"}
    out = {"floor_median": float(np.median(fl)),
           "effect_x_floor": {c: boot(ep, lambda ix, e=E[c]: np.median(e[ix] / fl[ix])) for c in E}}
    for m in ("tac", "cam"):
        tot = E[f"{m}_total"]
        out[f"{m}_share"] = {k: boot(ep, ratio_of_medians(E[f"{m}_{k}"], tot))
                             for k in ("direct", "indirect", "direct_early", "direct_mid", "direct_late")}
        out[f"{m}_route"] = route_verdict(out["effect_x_floor"][f"{m}_total"], out[f"{m}_share"]["direct"], out[f"{m}_share"]["indirect"])
    out["indirect_share_tac_minus_cam"] = boot(ep, lambda ix: ratio_of_medians(E["tac_indirect"], E["tac_total"])(ix)
                                               - ratio_of_medians(E["cam_indirect"], E["cam_total"])(ix))
    return out, E, fl


def steering(Z, ep, fl, innov_res, phase, dims=J):
    St, grid, inp = Z["steer"], list(Z["steer_grid"]), list(Z["inputs"])
    iN, iT, iC = inp.index("N"), inp.index("Dt"), inp.index("Dc")
    null = grid.index("null|all|1")
    ST = {g: dist(St[:, s, iT], St[:, s, iN], dims) for s, g in enumerate(grid)}
    SC = {g: dist(St[:, s, iC], St[:, s, iN], dims) for s, g in enumerate(grid)}
    DS = {g: dist(St[:, s, iN], St[:, null, iN], dims) for s, g in enumerate(grid)}
    gain = lambda a, b: (lambda ix: np.median(a[ix]) / max(np.median(b[ix]), 1e-12))
    out = {"configs": {}}
    for g in grid:
        out["configs"][g] = dict(touch_gain=boot(ep, gain(ST[g], ST["null|all|1"])), camera_gain=boot(ep, gain(SC[g], SC["null|all|1"])),
                                 distortion_x_floor=boot(ep, lambda ix, d=DS[g]: np.median(d[ix] / fl[ix])),
                                 selectivity_log=boot(ep, lambda ix, g=g: np.log(gain(ST[g], ST["null|all|1"])(ix))
                                                      - np.log(gain(SC[g], SC["null|all|1"])(ix))))
    p_tac, p_cam = "tac|all|2", "cam0|all|2"
    if p_tac in grid and p_cam in grid:
        g_tac = out["configs"][p_tac]["touch_gain"]
        delta = boot(ep, lambda ix: np.log(gain(ST[p_tac], ST["null|all|1"])(ix)) - np.log(gain(ST[p_cam], ST["null|all|1"])(ix)))
        out["primary"] = dict(config=p_tac, control=p_cam, touch_gain=g_tac, log_gain_minus_camera_steer=delta,
                              verdict=steer_verdict(g_tac, delta))
        hi = innov_res > np.median(innov_res)
        out["innovation"] = {}
        for name, m in (("high", hi), ("low", ~hi)):
            idx = np.where(m)[0]
            out["innovation"][name] = boot(ep[idx], lambda ix, idx=idx: gain(ST[p_tac][idx], ST["null|all|1"][idx])(ix))
        out["phase"] = {}
        for ph in np.unique(phase):
            idx = np.where(phase == ph)[0]
            if len(np.unique(ep[idx])) >= 2:
                out["phase"][str(ph)] = boot(ep[idx], lambda ix, idx=idx: gain(ST[p_tac][idx], ST["null|all|1"][idx])(ix))
    return out


def leakage(Z):
    """Median over windows, per layer: RMS change of current rows relative to their own RMS."""
    lk = Z["leak"]  # [N, 4 (Dt, Dc, R, N_scale), L, V, 2 (cur, fut)]
    rel = lk[:, :3] / np.maximum(lk[:, 3:4], 1e-12)
    cur = rel[..., 0]  # [N, 3, L, V]
    med = lambda x: np.median(x, 0).round(4).tolist()
    return {"touch_to_camera_rows": med(cur[:, 0, :, :2].mean(-1)), "touch_to_touch_rows": med(cur[:, 0, :, 2]),
            "camera0_to_touch_rows": med(cur[:, 1, :, 2]), "camera0_to_camera0_rows": med(cur[:, 1, :, 0]),
            "reseed_camera_rows": med(cur[:, 2, :, :2].mean(-1)), "reseed_touch_rows": med(cur[:, 2, :, 2])}


def probes(Z, ep):
    """Descriptive 'encoded' curves: LOEO AUROC of contact at t from each view's pooled current rows, per layer."""
    F_, y = Z["feats"], np.asarray(Z["contact"], bool)  # [N, L, V, 2, d]
    if y.all() or not y.any():
        return {"note": "contact has one class only"}
    return {v: [round(an.probe_auroc(F_[:, l, k, 0], y, ep), 3) for l in range(F_.shape[1])]
            for k, v in enumerate(["cam0", "cam1", "tac"])}


def analyse(d):
    Z = np.load(os.path.join(d, "pathway.npz"))
    ep, phase = np.asarray(Z["ep"]), np.asarray(Z["phase"])
    res = an.innovation(np.asarray(Z["innov"], float), ep)
    dec, E, fl = decompose(Z, ep)
    out = dict(run=os.path.basename(os.path.normpath(d)), n_windows=int(len(ep)), episodes=sorted(map(int, np.unique(ep))),
               decompose=dec, gripper_effect_x_floor=decompose(Z, ep, G)[0]["effect_x_floor"],
               steer=steering(Z, ep, fl, res, phase), leak=leakage(Z), probes=probes(Z, ep))
    return out


def fmt(ci):
    return f"{ci[0]:.2f} [{ci[1]:.2f}, {ci[2]:.2f}]"


def markdown(R):
    L = ["# C-007 summary", ""]
    for r in R:
        d, s = r["decompose"], r["steer"]
        L += [f"## {r['run']} ({r['n_windows']} windows, episodes {r['episodes']})", "",
              "| | touch | camera (realsense_0) |", "|---|---|---|",
              f"| total effect (x floor) | {fmt(d['effect_x_floor']['tac_total'])} | {fmt(d['effect_x_floor']['cam_total'])} |",
              f"| direct share | {fmt(d['tac_share']['direct'])} | {fmt(d['cam_share']['direct'])} |",
              f"| indirect share | {fmt(d['tac_share']['indirect'])} | {fmt(d['cam_share']['indirect'])} |",
              f"| route (Q1) | {d['tac_route']} | {d['cam_route']} |", "",
              f"native_rep: {fmt(d['effect_x_floor']['native_rep'])} x floor. "
              f"Indirect share, touch - camera: {fmt(d['indirect_share_tac_minus_cam'])}.", ""]
        if "primary" in s:
            p = s["primary"]
            L += [f"**Q2 ({p['config']} vs {p['control']}):** touch gain {fmt(p['touch_gain'])}; "
                  f"log gain minus camera steer {fmt(p['log_gain_minus_camera_steer'])}. **{p['verdict']}**", "",
                  f"Innovation (TacInno): high {fmt(s['innovation']['high'])}, low {fmt(s['innovation']['low'])}.", ""]
        L += ["| steer config | touch gain | camera gain | distortion (x floor) |", "|---|---|---|---|"]
        L += [f"| {g} | {fmt(c['touch_gain'])} | {fmt(c['camera_gain'])} | {fmt(c['distortion_x_floor'])} |" for g, c in s["configs"].items()]
        L += [""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--dest", required=True)
    a = p.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    R = [analyse(d) for d in a.runs]
    json.dump(R, open(os.path.join(a.dest, "summary.json"), "w"), indent=1)
    open(os.path.join(a.dest, "summary.md"), "w").write(markdown(R))
    print(markdown(R))


if __name__ == "__main__":
    main()
