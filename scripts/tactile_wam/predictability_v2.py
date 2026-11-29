"""Tactile predictability from vision + proprio, and the incremental information in tactile history (VTAM's released
C-004 episodes, CPU). Supersedes predictability.py (whose results are kept in results/predictability/invalid_v1/).

Design (all choices fixed here, before looking at v2 results):
  data      per-episode cache from predictability.py: GelSight and realsense_0 as 24x32 grayscale, state [T, 16].
            Episode-relative images (frame t minus the episode's frame 0) remove cross-episode brightness offsets;
            frame 0 precedes every sample, so this uses no future information.
  targets   D = mean |GelSight_t - GelSight_0| (deformation); C = mean |GelSight_t - GelSight_{t-1}| (change);
            PC = top-3 principal components of the episode-relative GelSight image (PCA fitted on training episodes
            only). Each target is predicted at the current frame (t) and at t + 9 (0.3 s, the future).
  inputs    V = PCA(k) of the episode-relative camera image at t (fit on training episodes only) + camera change at t;
            P = state_t, state_t - state_{t-1}, state_t - state_{t-3};
            H = the target's own history: lags 1, 3, 9 for current-touch prediction; lags 0, 1, 3, 9 for future.
  models    ridge (alpha, k chosen by inner CV) and gradient-boosted trees (HistGradientBoosting; depth, rate by
            inner CV); feature sets V+P, V+P+H, H only.
  baselines training-set mean; persistence (current: y_{t-1}; future: y_t).
  CV        outer leave-one-episode-out; inner 3-fold grouped by episode on the 7 training episodes; standardisation,
            PCA and hyperparameters fit on training folds only.
  metrics   per held-out episode: MAE, NRMSE (RMSE / the held-out episode's std), whole-episode R2, skill vs mean,
            skill vs persistence; per contact phase: MSE normalised by the WHOLE episode's variance, and skill vs
            persistence inside the phase. Incremental history = paired per-episode difference of normalised MSE
            between V+P and V+P+H; the episode is the unit (exact sign-flip test, n = 8).

  python scripts/tactile_wam/predictability_v2.py --cache results/predictability --out results/predictability/v2 \\
      [--res 24x32|12x16] [--alphas 0.1,1,10,100,1000] [--tag main]
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phases as ph  # noqa: E402
from analysis import sign_flip_p  # noqa: E402

TASKS = {"chip": ([0, 20, 40, 60, 80, 10, 50, 90], "gripper"), "wipe": ([0, 21, 42, 63, 84, 10, 52, 95], "tcp_z")}
H = 9
LAGS_NOW, LAGS_FUT, LMAX = (1, 3, 9), (0, 1, 3, 9), 9
KS = (8, 32)
HGB_GRID = ((3, 0.1), (6, 0.05))


def load_episode(cache, task, e, res):
    d = np.load(cache / f"feat_{task}_{e}.npz")
    tac, cam, st = d["tac"].reshape(-1, 24, 32), d["cam"].reshape(-1, 24, 32), d["state"].astype(np.float64)
    if res == "12x16":
        tac = tac.reshape(-1, 12, 2, 16, 2).mean((2, 4)); cam = cam.reshape(-1, 12, 2, 16, 2).mean((2, 4))
    tac, cam = tac.reshape(len(tac), -1).astype(np.float64), cam.reshape(len(cam), -1).astype(np.float64)
    tref, cref = tac - tac[0], cam - cam[0]
    D = np.abs(tref).mean(1)
    C = np.r_[0.0, np.abs(np.diff(tac, axis=0)).mean(1)]
    dcam = np.r_[0.0, np.abs(np.diff(cam, axis=0)).mean(1)]
    lab_g = ph.label(ph.contact_mask(D))
    lab_p = ph.label(ph.proprio_contact(st, TASKS[task][1]))
    return dict(tref=tref, cref=cref, D=D, C=C, dcam=dcam, st=st, T=len(D), lab_g=lab_g, lab_p=lab_p)


def samples(ep, horizon):
    t = np.arange(LMAX, ep["T"] - H)
    return t, t + horizon


def design(eps, idx, target, horizon, pca_t, pca_c, k):
    """Build X blocks and y for the episodes in idx. PCA objects are already fit on training episodes."""
    out = []
    lags = LAGS_FUT if horizon else LAGS_NOW
    for i in idx:
        ep = eps[i]
        t, ty = samples(ep, horizon)
        if target == "PC":
            Z = pca_t.transform(ep["tref"])[:, :3]
        else:
            Z = ep[target][:, None]
        V = np.c_[pca_c.transform(ep["cref"])[:, :k][t], ep["dcam"][t]]
        s = ep["st"]
        P = np.c_[s[t], s[t] - s[t - 1], s[t] - s[t - 3]]
        Hh = np.concatenate([Z[t - l] for l in lags], 1)
        y = Z[ty]
        persist = Z[ty - 1] if horizon == 0 else Z[t]
        out.append(dict(V=V, P=P, H=Hh, y=y, persist=persist, ep=np.full(len(t), i),
                        lab_g=ep["lab_g"][ty], lab_p=ep["lab_p"][ty]))
    return out


def stack(blocks, fs):
    X = np.concatenate([np.concatenate([b[f] for f in fs], 1) for b in blocks])
    y = np.concatenate([b["y"] for b in blocks])
    g = np.concatenate([b["ep"] for b in blocks])
    return X, y, g


def fit_predict(model, params, Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    if model == "ridge":
        return Ridge(alpha=params).fit(A, ytr).predict(B).reshape(len(B), -1)
    preds = [HistGradientBoostingRegressor(max_depth=params[0], learning_rate=params[1], max_iter=200, random_state=0)
             .fit(A, ytr[:, j]).predict(B) for j in range(ytr.shape[1])]
    return np.stack(preds, 1)


def outer_fold(eps, test, target, horizon, fs, model, alphas):
    train = [i for i in range(len(eps)) if i != test]
    grid = [(a, k) for a in alphas for k in (KS if "V" in fs else (0,))] if model == "ridge" else \
           [(p, k) for p in HGB_GRID for k in (KS[:1] if "V" in fs else (0,))]
    best, best_err = None, np.inf
    for params, k in grid:                                   # inner CV: 3 folds grouped by episode
        errs = []
        for itr, iva in GroupKFold(3).split(np.zeros(len(train)), groups=train):
            tr = [train[j] for j in itr]; va = [train[j] for j in iva]
            pt = PCA(8).fit(np.concatenate([eps[j]["tref"] for j in tr]))
            pc = PCA(max(KS)).fit(np.concatenate([eps[j]["cref"] for j in tr]))
            Xa, ya, _ = stack(design(eps, tr, target, horizon, pt, pc, max(k, 1)), fs)
            Xb, yb, _ = stack(design(eps, va, target, horizon, pt, pc, max(k, 1)), fs)
            errs.append(np.mean((fit_predict(model, params, Xa, ya, Xb) - yb) ** 2))
        if np.mean(errs) < best_err:
            best, best_err = (params, k), np.mean(errs)
    params, k = best
    pt = PCA(8).fit(np.concatenate([eps[j]["tref"] for j in train]))
    pc = PCA(max(KS)).fit(np.concatenate([eps[j]["cref"] for j in train]))
    btr, bte = design(eps, train, target, horizon, pt, pc, max(k, 1)), design(eps, [test], target, horizon, pt, pc, max(k, 1))
    Xa, ya, _ = stack(btr, fs); Xb, yb, _ = stack(bte, fs)
    return dict(pred=fit_predict(model, params, Xa, ya, Xb), y=yb, persist=bte[0]["persist"], train_mean=ya.mean(0),
                lab_g=bte[0]["lab_g"], lab_p=bte[0]["lab_p"], chosen=dict(params=params, k=k))


def metrics(r):
    y, p = r["y"], r["pred"]
    sst = ((y - y.mean(0)) ** 2).sum()
    var = sst / y.size
    mse = ((p - y) ** 2).mean()
    mse_mean = ((r["train_mean"] - y) ** 2).mean()
    mse_per = ((r["persist"] - y) ** 2).mean()
    out = dict(mae=float(np.abs(p - y).mean()), nrmse=float(np.sqrt(mse / var)), r2=float(1 - mse * y.size / sst),
               skill_vs_mean=float(1 - mse / mse_mean), skill_vs_persist=float(1 - mse / mse_per), nmse=float(mse / var),
               phases={})
    for key in ("lab_g", "lab_p"):
        for ph_ in ph.PHASES:
            m = r[key] == ph_
            if m.sum() < 5:
                continue
            e = ((p[m] - y[m]) ** 2).mean(); ep_ = ((r["persist"][m] - y[m]) ** 2).mean()
            out["phases"].setdefault(key, {})[ph_] = dict(n=int(m.sum()), nmse=float(e / var), skill_vs_persist=float(1 - e / (ep_ + 1e-12)))
    return out


def summarize_metric(vals):
    v = np.asarray(vals, float)
    r = np.random.default_rng(0)
    bs = [r.choice(v, len(v)).mean() for _ in range(4000)]
    return dict(mean=float(v.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], per_episode=v.round(4).tolist())


def run(cache, out, res, alphas, tag, models):
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for task, (ids, _) in TASKS.items():
        eps = [load_episode(cache, task, e, res) for e in ids]
        for target in ("D", "C", "PC"):
            for horizon in (0, H):
                key = f"{task}|{target}|{'future' if horizon else 'current'}"
                f = out / f"{tag}_{key.replace('|', '_')}.json"
                if f.exists():
                    results[key] = json.loads(f.read_text()); continue
                t0 = time.time()
                cell = {}
                for model in models:
                    for fs in (("V", "P"), ("V", "P", "H"), ("H",)):
                        name = f"{model}:{'+'.join(fs)}"
                        rs = [outer_fold(eps, i, target, horizon, fs, model, alphas) for i in range(len(eps))]
                        ms = [metrics(r) for r in rs]
                        cell[name] = dict(chosen=[r["chosen"] for r in rs], **{m: summarize_metric([x[m] for x in ms])
                                          for m in ("mae", "nrmse", "r2", "skill_vs_mean", "skill_vs_persist", "nmse")},
                                          phases_raw=[x["phases"] for x in ms])
                    # incremental history: paired per-episode difference of normalised MSE (positive = history helps)
                    a, b = cell[f"{model}:V+P"]["nmse"]["per_episode"], cell[f"{model}:V+P+H"]["nmse"]["per_episode"]
                    d = np.array(a) - np.array(b)
                    inc = dict(**summarize_metric(d), sign_flip_p=sign_flip_p(d), n_pos=int((d > 0).sum()), phases={})
                    for lk in ("lab_g", "lab_p"):
                        for ph_ in ph.PHASES:
                            pa = [x.get(lk, {}).get(ph_) for x in cell[f"{model}:V+P"]["phases_raw"]]
                            pb = [x.get(lk, {}).get(ph_) for x in cell[f"{model}:V+P+H"]["phases_raw"]]
                            dd = np.array([u["nmse"] - w["nmse"] for u, w in zip(pa, pb) if u and w])
                            if len(dd) >= 3:
                                inc["phases"].setdefault(lk, {})[ph_] = dict(**summarize_metric(dd), sign_flip_p=sign_flip_p(dd), n=len(dd))
                    cell[f"{model}:incremental_history"] = inc
                cell["elapsed_s"] = round(time.time() - t0, 1)
                f.write_text(json.dumps(cell, indent=1, default=float))
                results[key] = cell
                print(tag, key, cell["elapsed_s"], "s", flush=True)
    (out / f"{tag}_ALL.json").write_text(json.dumps(results, indent=1, default=float))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--res", default="24x32"); ap.add_argument("--alphas", default="0.1,1,10,100,1000")
    ap.add_argument("--models", default="ridge,hgb"); ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    run(Path(a.cache), Path(a.out), a.res, [float(x) for x in a.alphas.split(",")], a.tag, a.models.split(","))


if __name__ == "__main__":
    main()
