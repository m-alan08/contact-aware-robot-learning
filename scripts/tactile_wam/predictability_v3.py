"""Robustness checks for predictability v2 (CPU): unique GelSight updates, physical-time horizons, dynamic targets,
stronger vision/proprio/action baselines, autoregressive baselines, history x horizon sweep. v2 results are kept.

Audit that motivated it: GelSight frames are byte-identical 2 of every 3 frames (10 Hz sensor recorded at 30 Hz).
v3 samples only at frames where the GelSight image changes ("updates"), and defines horizons and history in seconds.

Inputs per update time t (all causal, frames <= t):
  V  both RGB views (realsense_0, realsense_1): HOG-style gradient-orientation histograms (6x8 cells x 8 bins) and a
     48x64 grayscale image, episode-relative, PCA fitted on training episodes; per-view change over the last 3 frames
  P  state_t, state_t - state_{t-3}, state_t - state_{t-9}
  A  recorded actions at t-1, t-3, t-9 (commands already issued; a_t itself is excluded)
  H  tactile summary z = [D, PC1-3 of the episode-relative GelSight image] at the current update and the previous L s
Targets (dynamic, from update k to the first update >= t + h):
  dD  = D(t+h) - D(t)                         deformation change
  dPC = PC(t+h) - PC(t)                       temporal residual of the tactile image (3 components)
  trans = contact state changes in (t, t+h]   transition (GelSight contact mask; chip only for inference)
Models: zero-change (persistence), AR-lin (ridge on H only), AR-nl (trees on H only), VPA (ridge), VPA+H (ridge),
VPA+H trees. Ridge alpha and vision PCA size by inner 3-fold episode-grouped CV; outer leave-one-episode-out.
Primary (fixed in advance; h = 0.3 s, L = 0.5 s, target dD; Holm over 4 contrasts x 2 tasks):
  Q1 AR-lin vs zero           (do tactile dynamics beyond persistence exist?)
  Q2 VPA vs zero              (do vision+proprio+actions predict tactile change?)
  Q3 VPA+H vs VPA             (incremental tactile history)
  Q4 VPA+H vs AR-lin          (do vision+proprio+actions add to tactile history?)
Unit: episode (paired per-episode difference of normalised MSE); exact sign-flip p; Cohen's dz; bootstrap CI.

  python scripts/tactile_wam/predictability_v3.py extract --data ~/data/vtam --cache results/predictability/v3cache
  python scripts/tactile_wam/predictability_v3.py run --cache results/predictability/v3cache --out results/predictability/v3
"""
import argparse, hashlib, io, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TASKS = {"chip": [0, 20, 40, 60, 80, 10, 50, 90], "wipe": [0, 21, 42, 63, 84, 10, 52, 95]}
FPS, SENSOR_HZ = 30.0, 10.0
HORIZONS = (0.1, 0.2, 0.3, 0.5, 1.0)
HISTORY = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0)


# ---------------------------------------------------------------- extraction
def hog(g, cells=(6, 8), bins=8):
    gy, gx = np.gradient(g)
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    H, W = g.shape; ch, cw = H // cells[0], W // cells[1]
    b = np.minimum((ang / np.pi * bins).astype(int), bins - 1)
    out = np.zeros((cells[0], cells[1], bins))
    for i in range(cells[0]):
        for j in range(cells[1]):
            sl = (slice(i * ch, (i + 1) * ch), slice(j * cw, (j + 1) * cw))
            out[i, j] = np.bincount(b[sl].ravel(), mag[sl].ravel(), bins)
    out /= np.linalg.norm(out, axis=2, keepdims=True) + 1e-6
    return out.ravel()


def extract(data, cache):
    import pyarrow.parquet as pq
    from PIL import Image
    cache.mkdir(parents=True, exist_ok=True)
    for task, ids in TASKS.items():
        for e in ids:
            f = cache / f"{task}_{e}.npz"
            if f.exists():
                continue
            t = pq.read_table(data / task / "data" / "chunk-000" / f"episode_{e:06d}.parquet",
                              columns=["gelsight", "realsense_0", "realsense_1", "state", "actions", "timestamp"])
            g = t.column("gelsight").to_pylist()
            dup = np.r_[False, [hashlib.md5(g[i]["bytes"]).digest() == hashlib.md5(g[i - 1]["bytes"]).digest() for i in range(1, len(g))]]
            dec = lambda b, s: np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("L").resize(s[::-1]), np.float32) / 255.0
            tac = np.stack([dec(b, (48, 64)).ravel() for b in g])
            views = {}
            for v in ("realsense_0", "realsense_1"):
                imgs = [dec(b, (96, 128)) for b in t.column(v).to_pylist()]
                views[v + "_hog"] = np.stack([hog(i) for i in imgs]).astype(np.float32)
                views[v + "_img"] = np.stack([i[::2, ::2].ravel() for i in imgs]).astype(np.float32)
            np.savez_compressed(f, tac=tac.astype(np.float32), dup=dup, state=np.stack(t.column("state").to_pylist()).astype(np.float32),
                                actions=np.stack(t.column("actions").to_pylist()).astype(np.float32),
                                ts=np.asarray(t.column("timestamp").to_pylist(), np.float64), **views)
            print("extracted", f, "updates", int((~dup).sum()), "of", len(dup), flush=True)


# ---------------------------------------------------------------- analysis
def load(cache, task, e):
    d = dict(np.load(cache / f"{task}_{e}.npz"))
    upd = np.where(~d["dup"])[0]                               # frames where the GelSight image is new
    tref = d["tac"] - d["tac"][0]
    d.update(upd=upd, tref=tref, D=np.abs(tref).mean(1))
    for v in ("realsense_0", "realsense_1"):
        d[v + "_imgref"] = d[v + "_img"] - d[v + "_img"][0]
    return d


def contact_on_updates(d):
    import phases as ph
    return ph.contact_mask(d["D"][d["upd"]], smooth=3)


def build(d, pcs, h, L):
    """Rows at update index k (frame f = upd[k]); returns dict of blocks and targets."""
    from sklearn.decomposition import PCA  # noqa (type only)
    upd = d["upd"]; m = int(round(h * SENSOR_HZ)); lmax = int(round(max(HISTORY) * SENSOR_HZ))
    k = np.arange(max(lmax, 1), len(upd) - m)
    k = k[upd[k] >= 9]
    f = upd[k]
    Z = np.c_[d["D"], pcs["tac"].transform(d["tref"])[:, :3]]          # tactile summary at every frame
    zu = Z[upd]
    lags = [0] + [l for l in (1, 2, 5, 10, 20) if l <= int(round(L * SENSOR_HZ))]
    Hb = np.concatenate([zu[k - l] for l in lags], 1)
    vis = []
    for v in ("realsense_0", "realsense_1"):
        vis += [pcs[v + "_hog"].transform(d[v + "_hog"])[f], pcs[v + "_img"].transform(d[v + "_imgref"])[f],
                np.abs(d[v + "_img"][f] - d[v + "_img"][f - 3]).mean(1, keepdims=True)]
    s, a = d["state"], d["actions"]
    P = np.c_[s[f], s[f] - s[f - 3], s[f] - s[f - 9]]
    A = np.c_[a[f - 1], a[f - 3], a[f - 9]]
    cont = contact_on_updates(d)
    trans = np.array([(cont[kk:kk + m + 1] != cont[kk]).any() for kk in k])
    return dict(V=np.concatenate(vis, 1), P=P, A=A, H=Hb, dD=(zu[k + m, 0] - zu[k, 0])[:, None],
                dPC=zu[k + m, 1:] - zu[k, 1:], trans=trans.astype(float))


def fit_pcs(eps, train, k_vis):
    from sklearn.decomposition import PCA
    pcs = {"tac": PCA(3).fit(np.concatenate([eps[i]["tref"] for i in train]))}
    for v in ("realsense_0", "realsense_1"):
        pcs[v + "_hog"] = PCA(k_vis).fit(np.concatenate([eps[i][v + "_hog"] for i in train]))
        pcs[v + "_img"] = PCA(k_vis).fit(np.concatenate([eps[i][v + "_imgref"] for i in train]))
    return pcs


def predict(model, Xa, ya, Xb, alpha):
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xa); A, B = sc.transform(Xa), sc.transform(Xb)
    if model == "ridge":
        return Ridge(alpha=alpha).fit(A, ya).predict(B).reshape(len(B), -1)
    return np.stack([HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
                     .fit(A, ya[:, j]).predict(B) for j in range(ya.shape[1])], 1)


FEATS = {"AR-lin": ("ridge", ("H",)), "AR-nl": ("hgb", ("H",)), "VPA": ("ridge", ("V", "P", "A")),
         "VPA+H": ("ridge", ("V", "P", "A", "H")), "VPA+H-nl": ("hgb", ("V", "P", "A", "H")),
         "VPA-nl": ("hgb", ("V", "P", "A"))}   # capacity-matched non-tactile control (audit, 2026-11-30)


def cv_cell(eps, target, h, L, models, alphas=(0.1, 1, 10, 100, 1000), kvis=(8, 32)):
    from sklearn.model_selection import GroupKFold
    n = len(eps); res = {m: [] for m in models}; zero, y_all, tr_all = [], [], []
    for test in range(n):
        train = [i for i in range(n) if i != test]
        for mname in models:
            model, fs = FEATS[mname]
            grid = [(a, k) for a in (alphas if model == "ridge" else (0,)) for k in (kvis if "V" in fs else (8,))]
            best, be = grid[0], np.inf
            if len(grid) > 1:
                for a, kv in grid:
                    err = []
                    for itr, iva in GroupKFold(3).split(np.zeros(len(train)), groups=train):
                        tr = [train[j] for j in itr]; va = [train[j] for j in iva]
                        pcs = fit_pcs(eps, tr, kv)
                        Ba = [build(eps[i], pcs, h, L) for i in tr]; Bb = [build(eps[i], pcs, h, L) for i in va]
                        X = lambda B: np.concatenate([np.concatenate([b[f] for f in fs], 1) for b in B])
                        Y = lambda B: np.concatenate([b[target] if b[target].ndim == 2 else b[target][:, None] for b in B])
                        err.append(np.mean((predict(model, X(Ba), Y(Ba), X(Bb), a) - Y(Bb)) ** 2))
                    if np.mean(err) < be:
                        best, be = (a, kv), np.mean(err)
            pcs = fit_pcs(eps, train, best[1])
            Ba = [build(eps[i], pcs, h, L) for i in train]; bt = build(eps[test], pcs, h, L)
            X = lambda B: np.concatenate([np.concatenate([b[f] for f in fs], 1) for b in B])
            Y = lambda b: b[target] if b[target].ndim == 2 else b[target][:, None]
            p = predict(model, X(Ba), np.concatenate([Y(b) for b in Ba]), X([bt]), best[0])
            res[mname].append((Y(bt), p, best))
        zero.append(Y(bt)); tr_all.append(np.concatenate([Y(b) for b in Ba]).mean(0))
    return res, zero, tr_all


def episode_scores(res, zero, trm, target):
    out = {}
    for m, rows in res.items():
        nm, sz, auc = [], [], []
        for (y, p, _), z, mu in zip(rows, zero, trm):
            var = ((y - y.mean(0)) ** 2).mean() + 1e-12
            mse = ((p - y) ** 2).mean()
            nm.append(mse / var); sz.append(1 - mse / ((y ** 2).mean() + 1e-12))     # skill vs zero change
            if target == "trans" and 0 < y.mean() < 1:
                from analysis import _boot_mean  # noqa
                r = np.argsort(np.argsort(np.r_[p[y[:, 0] == 1, 0], p[y[:, 0] == 0, 0]])) + 1
                n1, n0 = int((y == 1).sum()), int((y == 0).sum())
                auc.append((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        out[m] = dict(nmse=np.array(nm), skill_zero=np.array(sz), auroc=np.array(auc) if auc else None)
    return out


def paired(a, b):
    from analysis import sign_flip_p, _boot_mean
    d = np.asarray(a) - np.asarray(b)
    return dict(mean=float(d.mean()), ci95=_boot_mean(d), dz=float(d.mean() / (d.std(ddof=1) + 1e-12)),
                p=sign_flip_p(d), n_pos=int((d > 0).sum()), n=len(d))


def run(cache, out):
    from analysis import holm
    out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for task, ids in TASKS.items():
        eps = [load(cache, task, e) for e in ids]
        rate = [float(len(e["upd"]) / (e["ts"][-1] - e["ts"][0] + 1 / FPS)) for e in eps]
        R = dict(sensor_rate_hz=rate, primary={}, cells={}, sweep={})
        for target in ("dD", "dPC", "trans"):
            f = out / f"{task}_{target}_primary.json"
            if f.exists():
                R["cells"][target] = json.loads(f.read_text()); continue
            t0 = time.time()
            res, zero, trm = cv_cell(eps, target, 0.3, 0.5, list(FEATS))
            sc = episode_scores(res, zero, trm, target)
            cell = {m: {k: (v.tolist() if v is not None else None) for k, v in s.items()} for m, s in sc.items()}
            cell["contrasts"] = {
                "Q1 AR-lin vs zero (skill)": paired(sc["AR-lin"]["skill_zero"], np.zeros(len(ids))),
                "Q2 VPA vs zero (skill)": paired(sc["VPA"]["skill_zero"], np.zeros(len(ids))),
                "Q3 VPA+H vs VPA (nMSE reduction)": paired(sc["VPA"]["nmse"], sc["VPA+H"]["nmse"]),
                "Q4 VPA+H vs AR-lin (nMSE reduction)": paired(sc["AR-lin"]["nmse"], sc["VPA+H"]["nmse"]),
                "AR-nl vs AR-lin (nMSE reduction)": paired(sc["AR-lin"]["nmse"], sc["AR-nl"]["nmse"]),
                "VPA+H-nl vs VPA+H (nMSE reduction)": paired(sc["VPA+H"]["nmse"], sc["VPA+H-nl"]["nmse"])}
            if target == "trans" and sc["VPA"]["auroc"] is not None:
                cell["contrasts"]["AUROC VPA+H vs VPA"] = paired(sc["VPA+H"]["auroc"], sc["VPA"]["auroc"])
            cell["elapsed_s"] = round(time.time() - t0, 1)
            f.write_text(json.dumps(cell, indent=1)); R["cells"][target] = cell
            print(task, target, "primary done", cell["elapsed_s"], "s", flush=True)
        f = out / f"{task}_sweep.json"
        if f.exists():
            R["sweep"] = json.loads(f.read_text())
        else:
            for L in HISTORY:
                for h in HORIZONS:
                    res, zero, trm = cv_cell(eps, "dD", h, L, ["AR-lin", "VPA", "VPA+H"], alphas=(1, 100), kvis=(8,))
                    sc = episode_scores(res, zero, trm, "dD")
                    R["sweep"][f"L={L}|h={h}"] = dict(ar_skill=paired(sc["AR-lin"]["skill_zero"], np.zeros(len(ids))),
                                                      inc_history=paired(sc["VPA"]["nmse"], sc["VPA+H"]["nmse"]),
                                                      vpa_skill=paired(sc["VPA"]["skill_zero"], np.zeros(len(ids))))
                    print(task, "sweep", L, h, flush=True)
            f.write_text(json.dumps(R["sweep"], indent=1))
        allres[task] = R
    fam = [(t, c) for t in allres for c in allres[t]["cells"]["dD"]["contrasts"] if c.startswith("Q")]
    adj = holm([allres[t]["cells"]["dD"]["contrasts"][c]["p"] for t, c in fam])
    allres["holm_primary_dD"] = {f"{t}: {c}": a for (t, c), a in zip(fam, adj)}
    (out / "ALL.json").write_text(json.dumps(allres, indent=1, default=float))
    (out / "DONE").write_text(time.ctime())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["extract", "run"]); ap.add_argument("--data"); ap.add_argument("--cache", required=True); ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "extract":
        extract(Path(a.data).expanduser(), Path(a.cache))
    else:
        run(Path(a.cache), Path(a.out))


if __name__ == "__main__":
    main()
