"""C-003 (exploratory, CPU): ridge probes from cached VTAM world-model features to quantities 0.9 s ahead.

  python probe.py --out_root /workspace/out --data_root /workspace/assets/data --tasks chip wipe --dest DIR
Targets come from the recorded episodes only: gripper change and TCP height change (state), and GelSight image change
(mean absolute pixel difference; a contact proxy, not slip). Baseline: the current 16-d state. Each feature set adds
one group of pooled buffer rows. Leave-one-episode-out; R2 pooled over the held-out predictions.
"""
import argparse, io, json, os

import numpy as np
import pandas as pd
from PIL import Image

H = 27                                         # steps ahead (0.9 s at 30 fps; the middle of the 54-step chunk)
THIRDS = {"early": slice(0, 10), "mid": slice(10, 19), "late": slice(19, 28)}
ROWS = {"fut_tac": (slice(2, 3), slice(4, 6)), "cur_tac": (slice(2, 3), slice(0, 4)), "fut_vis": (slice(0, 2), slice(4, 6))}


def gel_change(data_root, task, win):
    """GelSight change between frame t and t + H (mean absolute pixel difference)."""
    out, cache = [], {}
    for p, t in zip(win["parquet"], win["t"]):
        if p not in cache:
            cache[p] = pd.read_parquet(os.path.join(data_root, task, "data/chunk-000", str(p)), columns=["gelsight"])["gelsight"].to_list()
        im = lambda k: np.asarray(Image.open(io.BytesIO(cache[p][k]["bytes"])), np.float32)
        out.append(float(np.abs(im(int(t) + H) - im(int(t))).mean()))
    return np.array(out)


def loeo_r2(X, y, ep, k, alpha):
    """Leave-one-episode-out ridge on features standardized over all windows (label-free, so no target leakage; per-fold
    scaling blew up on columns that barely vary in the training episodes), reduced to k PCA components fit on the
    training fold."""
    pred = np.zeros_like(y)
    sd = X.std(0)
    Xs = (X[:, sd > 1e-4] - X[:, sd > 1e-4].mean(0)) / sd[sd > 1e-4]
    for e in np.unique(ep):
        tr, te = ep != e, ep == e
        mu = Xs[tr].mean(0)
        Z = Xs[tr] - mu
        V = np.linalg.svd(Z, full_matrices=False)[2][: min(k, Z.shape[1])]
        P, Pt = Z @ V.T, (Xs[te] - mu) @ V.T
        w = np.linalg.solve(P.T @ P + alpha * np.eye(P.shape[1]), P.T @ (y[tr] - y[tr].mean()))
        pred[te] = Pt @ w + y[tr].mean()
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def feature_sets(buf, state):
    """buf [N, 28, v, 6, 2048] pooled per latent frame; state [N, 16]. Returns {name: [N, d]}."""
    sets = {"state": state}
    for r, (v, f) in ROWS.items():
        for g, ls in THIRDS.items():
            sets[f"state+{r}_{g}"] = np.concatenate([state, buf[:, ls, v, f].mean(axis=(1, 2, 3))], 1)
    return sets


def probe_task(a, task):
    d = os.path.join(a.out_root, f"intervene_{task}_full")
    buf, win = np.load(os.path.join(d, "feats.npz"))["buf_pool"], np.load(os.path.join(d, "windows.npz"))
    st, gt, ep = win["state"], win["gt_state"], win["ep"]                # raw [N, 16], [N, 54, 16]
    targets = {"gripper": gt[:, H - 1, 6] - st[:, 6], "tcp_z": gt[:, H - 1, 9] - st[:, 9], "gelsight": gel_change(a.data_root, task, win)}
    sets = feature_sets(buf, win["state_norm"])
    r2 = {t: {s: loeo_r2(X, y, ep, a.k, a.alpha) for s, X in sets.items()} for t, y in targets.items()}
    gain = {t: {s: round(v - r2[t]["state"], 3) for s, v in r.items() if s != "state"} for t, r in r2.items()}
    return dict(task=task, n_windows=int(len(ep)), episodes=sorted(map(int, np.unique(ep))), r2=r2, gain_over_state=gain)


def main():
    p = argparse.ArgumentParser()
    for k in ["out_root", "data_root", "dest"]:
        p.add_argument("--" + k, required=True)
    p.add_argument("--tasks", required=True, nargs="+")
    p.add_argument("--k", required=True, type=int, help="PCA components")
    p.add_argument("--alpha", required=True, type=float, help="ridge penalty")
    a = p.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    res = [probe_task(a, t) for t in a.tasks]
    json.dump(res, open(os.path.join(a.dest, "probes.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
