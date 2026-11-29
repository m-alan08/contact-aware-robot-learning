"""Is tactile information that is harder to predict from vision + proprio associated with larger causal action
sensitivity to tactile interventions? (C-004 windows; CPU.) Needs C-004's per-window arrays, which are on the RunPod
volume (/workspace/out/c4_specific_<task>_full/{specific.npz, windows.npz}); only summaries are in git.

  python scripts/tactile_wam/link_c4.py --task chip --c4 /workspace/out/c4_specific_chip_full --cache results/predictability \\
      --out results/predictability/link_chip.json

Per window w (episode e, time t):
  effect_X(w)   median over sampler seeds of RMS(normalised joints of swap X - native) / sampler floor(w), for
                X = cur_tac_all (touch) and the same-size camera swaps (control);
  unpred(w)     |out-of-episode residual| of predicting the current GelSight (episode-relative, PCA-3) from vision +
                proprio at t-2..t (ridge, nested alpha selection; episode w is never in the training set);
  magnitude(w)  intervention size: mean |GelSight(t) - GelSight_donor(t_donor)| (episode-relative);
  phase(w)      GelSight contact label (chip; wipe labels are unreliable, so the phase covariate is dropped there).
Model: effect ~ unpred + magnitude + phase, with episode fixed effects (within-episode centring). Inference: the
unpred slope, by permuting unpred WITHIN episodes (5000 draws), and an episode-cluster bootstrap CI. The camera-swap
effect is fitted the same way: if it also rises with tactile unpredictability, the association reflects "harder
windows", not tactile utilisation. Low predictability alone is not evidence of unique tactile information.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phases as ph  # noqa: E402


def window_effects(norm, conds):
    nat = norm[:, conds.index("native")]                       # [N, K, 54, 26]
    K = nat.shape[1]
    rms = lambda a, b: np.sqrt(((a[..., :6] - b[..., :6]) ** 2).mean((-1, -2)))
    floor = np.median([rms(nat[:, i], nat[:, j]) for i in range(K) for j in range(i + 1, K)], axis=0)
    return {c: np.median(rms(norm[:, ci], nat), axis=1) / floor for ci, c in enumerate(conds) if c != "native"}


def unpredictability(eps_feat, W_ep, W_t):
    out = np.zeros(len(W_t))
    ids = sorted(set(W_ep))
    for e in ids:
        tr = [x for x in ids if x != e]
        tref = {x: eps_feat[x]["tac"] - eps_feat[x]["tac"][0] for x in ids}
        cref = {x: eps_feat[x]["cam"] - eps_feat[x]["cam"][0] for x in ids}
        pt = PCA(3).fit(np.concatenate([tref[x] for x in tr])); pc = PCA(16).fit(np.concatenate([cref[x] for x in tr]))
        def XY(x):
            s = eps_feat[x]["state"]; t = np.arange(3, len(s))
            X = np.c_[pc.transform(cref[x])[t], pc.transform(cref[x])[t - 2], s[t], s[t] - s[t - 2]]
            return X, pt.transform(tref[x])[t], t
        Xs, Ys = zip(*[XY(x)[:2] for x in tr])
        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(np.concatenate(Xs), np.concatenate(Ys))
        X, Y, t = XY(e)
        res = np.linalg.norm(m.predict(X) - Y, axis=1)
        for i in np.where(np.asarray(W_ep) == e)[0]:
            k = np.searchsorted(t, W_t[i]); out[i] = res[max(0, k - 2):k + 1].mean()
    return out


def within(x, g):
    x = np.asarray(x, float).copy()
    for e in np.unique(g):
        x[g == e] -= x[g == e].mean()
    return x


def slope(y, X, g):
    Xc = np.column_stack([within(c, g) for c in X.T]); yc = within(y, g)
    return np.linalg.lstsq(Xc, yc, rcond=None)[0]


def analyse(effect, unpred, mag, phase, g, n_perm=5000, seed=0):
    r = np.random.default_rng(seed)
    cols = [unpred, mag] + ([(phase == p).astype(float) for p in np.unique(phase)[1:]] if phase is not None else [])
    X = np.column_stack(cols)
    b = slope(effect, X, g)[0]
    perm = []
    for _ in range(n_perm):
        u = unpred.copy()
        for e in np.unique(g):
            m = g == e; u[m] = r.permutation(u[m])
        perm.append(slope(effect, np.column_stack([u] + cols[1:]), g)[0])
    eps = np.unique(g); boots = []
    for _ in range(2000):
        pick = r.choice(eps, len(eps))
        idx = np.concatenate([np.where(g == e)[0] for e in pick])
        gg = np.concatenate([np.full((g == e).sum(), k) for k, e in enumerate(pick)])
        boots.append(slope(effect[idx], X[idx], gg)[0])
    sd = lambda v: np.std(v) + 1e-12
    return dict(slope_std=float(b * sd(within(unpred, g)) / sd(within(effect, g))), slope=float(b),
                p_within_episode_perm=float(np.mean(np.abs(perm) >= abs(b))),
                ci95_cluster=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))])


def main():
    ap = argparse.ArgumentParser()
    for k in ("task", "c4", "cache", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    W = np.load(Path(a.c4) / "windows.npz", allow_pickle=True); S = np.load(Path(a.c4) / "specific.npz", allow_pickle=True)
    conds = [str(c) for c in S["conds"]]
    eff = window_effects(S["norm"], conds)
    ep, t, donor = np.asarray(W["ep"]), np.asarray(W["t"]), np.asarray(W["donor"])
    feats = {int(e): dict(np.load(Path(a.cache) / f"feat_{a.task}_{int(e)}.npz")) for e in np.unique(ep)}
    unp = unpredictability(feats, ep, t)
    tr = lambda e, tt: feats[int(e)]["tac"][tt] - feats[int(e)]["tac"][0]
    mag = np.array([np.abs(tr(ep[i], t[i]) - tr(ep[donor[i]], t[donor[i]])).mean() for i in range(len(t))])
    phase = None
    if a.task == "chip":
        phase = np.array([ph.label(ph.contact_mask(np.abs(feats[int(e)]["tac"] - feats[int(e)]["tac"][0]).mean(1)))[tt] for e, tt in zip(ep, t)])
    res = dict(task=a.task, n_windows=int(len(t)), n_episodes=int(len(np.unique(ep))), phase_covariate=phase is not None)
    for c in ("cur_tac_all", "cur_vis0_all", "cur_vis1_all"):
        if c in eff:
            res[c] = analyse(eff[c], unp, mag, phase, ep)
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
