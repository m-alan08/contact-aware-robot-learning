"""Analysis for the temporal intervention runs (E1/E2 in docs/tactile_wam/PAPER_PLAN.md). Pure numpy, CPU.

  python scripts/tactile_wam/analysis.py RUN_DIR [RUN_DIR ...] --out summary.json

RUN_DIR is a scripts/vtam/temporal.py output: temporal.npz with
  norm    [N, C, K, 54, 26]  normalised action chunks (windows x conditions x sampler seeds)
  conds   [C]                condition names (Spec.name; "native" first; "native_rep" = same input, new world-model noise)
  realism [C]
  ep, phase, t               per window
  lat     [N, C, V, M, 128]  pooled VAE latents of the inputs the model actually saw (for out-of-distribution scores)
  innov   [N, 3]             touch, camera and proprio change at the window (for the TacInno-style stratification)
  feat_tac [N, D]            pooled late-layer current-touch rows of the native buffer (probe input), optional
  contact [N]                hindsight contact flag at the window (probe target), optional

Effect of condition c on window i (C-series convention): mean over paired sampler seeds of the per-step action
distance to native over the executed steps, divided by the sampler noise floor (mean distance between two seeds of
the native condition). Channel groups: joints 0-5, gripper 6, flow-force 7-9.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

GROUPS = {"joints": slice(0, 6), "gripper": slice(6, 7), "force": slice(7, 10)}
EXEC = 30                     # VTAM's deploy loop executes 30 of the 54 predicted actions (eval_xarm.py exec_step)


def noise_floor(native: np.ndarray, sl: slice) -> np.ndarray:
    """native [N, K, 54, 26] -> [N]: mean over seed pairs of the mean per-step distance."""
    K = native.shape[1]
    ds = [np.linalg.norm(native[:, a, :EXEC, sl] - native[:, b, :EXEC, sl], axis=-1).mean(-1)
          for a in range(K) for b in range(a + 1, K)]
    return np.mean(ds, axis=0) + 1e-12


def effects(norm: np.ndarray, conds: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """-> {group: {cond: [N] effect in noise-floor units}} plus per-step curves under key 'curve'."""
    nat = norm[:, 0]
    out = {}
    for g, sl in GROUPS.items():
        fl = noise_floor(nat, sl)
        out[g] = {c: np.linalg.norm(norm[:, i, :, :EXEC, sl] - nat[:, :, :EXEC, sl], axis=-1).mean(axis=(1, 2)) / fl
                  for i, c in enumerate(conds)}
        out[g + "_curve"] = {c: (np.linalg.norm(norm[:, i, :, :, sl] - nat[:, :, :, sl], axis=-1).mean(axis=1) / fl[:, None])
                             for i, c in enumerate(conds)}                   # [N, 54]: temporal localisation in the chunk
        out[g + "_endpoint"] = {c: np.linalg.norm(norm[:, i, :, EXEC - 1, sl] - nat[:, :, EXEC - 1, sl], axis=-1).mean(1) / fl
                                for i, c in enumerate(conds)}
    return out


def ep_boot(values: np.ndarray, eps: np.ndarray, n=2000, seed=0, stat=np.median):
    """Episode-bootstrap CI of a statistic over windows (episodes resampled with replacement)."""
    r = np.random.default_rng(seed)
    u = np.unique(eps)
    if len(values) == 0:
        return [None, None]
    by = [values[eps == e] for e in u]
    bs = [stat(np.concatenate([by[j] for j in r.integers(0, len(u), len(u))])) for _ in range(n)]
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def ood_scores(lat: np.ndarray, conds: List[str]) -> Dict[str, np.ndarray]:
    """Out-of-distribution score per window and condition: Mahalanobis distance (diagonal) of the temporal
    difference of the pooled tactile, camera and proprio latents, against the native windows' distribution. Reported
    as a ratio to the native windows' median distance (1 = typical)."""
    def feat(x):                                    # x [N, V, M, 128] -> [N, V*(M-1)*128] frame-to-frame changes
        return np.diff(x, axis=2).reshape(len(x), -1)
    f0 = feat(lat[:, 0])
    mu, sd = f0.mean(0), f0.std(0) + 1e-6
    d = lambda f: np.sqrt((((f - mu) / sd) ** 2).mean(1))
    base = np.median(d(f0)) + 1e-12
    return {c: d(feat(lat[:, i])) / base for i, c in enumerate(conds)}


def innovation(innov: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """TacInno's control: the part of touch change that camera and proprio change do not predict (leave-one-episode-
    out linear fit), as |residual|. High-innovation windows are where touch carries unique information."""
    y, X = innov[:, 0], np.c_[np.ones(len(innov)), innov[:, 1:]]
    res = np.zeros(len(y))
    for e in np.unique(eps):
        tr = eps != e
        w = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        res[~tr] = y[~tr] - X[~tr] @ w
    return np.abs(res)


def probe_auroc(X: np.ndarray, y: np.ndarray, eps: np.ndarray, k: int = 16, l2: float = 1.0) -> float:
    """Encoded: leave-one-episode-out ridge probe on the top-k principal components, AUROC for binary y."""
    y = np.asarray(y, bool)
    sc = np.zeros(len(y))
    for e in np.unique(eps):
        tr = eps != e
        mu = X[tr].mean(0)
        U, S, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
        P = Vt[:k].T
        Z, Zt = (X[tr] - mu) @ P, (X[~tr] - mu) @ P
        Z1 = np.c_[np.ones(len(Z)), Z]
        w = np.linalg.solve(Z1.T @ Z1 + l2 * np.eye(Z1.shape[1]), Z1.T @ (y[tr] * 2.0 - 1))
        sc[~tr] = np.c_[np.ones(len(Zt)), Zt] @ w
    pos, neg = sc[y], sc[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def summarize(d: Dict[str, np.ndarray]) -> Dict:
    norm, conds = d["norm"], [str(c) for c in d["conds"]]
    eps, phase = np.asarray(d["ep"]), np.asarray(d["phase"]).astype(str)
    E = effects(norm, conds)
    out = dict(n_windows=int(len(eps)), n_episodes=int(len(np.unique(eps))), conds={}, contrasts={}, phases=sorted(set(phase)))
    ood = ood_scores(d["lat"], conds) if "lat" in d else {}
    inn = innovation(d["innov"], eps) if "innov" in d else None
    real = dict(zip(conds, [str(r) for r in d["realism"]])) if "realism" in d else {}
    for c in conds:
        row = dict(realism=real.get(c))
        for g in GROUPS:
            v = E[g][c]
            row[g] = dict(median=float(np.median(v)), ci=ep_boot(v, eps),
                          by_phase={p: dict(median=float(np.median(v[phase == p])), ci=ep_boot(v[phase == p], eps[phase == p]),
                                            n=int((phase == p).sum())) for p in out["phases"]})
            row[g + "_endpoint_median"] = float(np.median(E[g + "_endpoint"][c]))
            curve = np.median(E[g + "_curve"][c], axis=0)
            row[g + "_peak_step"] = int(np.argmax(curve))
            above = np.where(curve > 1.0)[0]
            row[g + "_first_step_above_floor"] = int(above[0]) if len(above) else None
        if c in ood:
            row["ood_median"] = float(np.median(ood[c]))
        if inn is not None:
            hi = inn >= np.quantile(inn, 2 / 3)
            v = E["joints"][c]
            row["joints_high_innovation"] = dict(median=float(np.median(v[hi])), ci=ep_boot(v[hi], eps[hi]))
            row["joints_low_innovation"] = dict(median=float(np.median(v[~hi])), ci=ep_boot(v[~hi], eps[~hi]))
        out["conds"][c] = row
    # matched controls: the same operator on touch vs camera vs proprio, per phase
    for c in conds:
        if not c.startswith("tactile:"):
            continue
        op = c.split(":", 1)[1]
        for ctrl in ("camera", "proprio"):
            cc = f"{ctrl}:{op}"
            if cc not in conds:
                continue
            for g in ("joints", "gripper"):
                diff = E[g][c] - E[g][cc]
                out["contrasts"][f"{g}:{op}:touch_minus_{ctrl}"] = dict(
                    median=float(np.median(diff)), ci=ep_boot(diff, eps),
                    by_phase={p: dict(median=float(np.median(diff[phase == p])), ci=ep_boot(diff[phase == p], eps[phase == p]))
                              for p in out["phases"]})
    if "feat_tac" in d and "contact" in d:
        out["encoded_vs_used"] = dict(probe_auroc_contact=probe_auroc(d["feat_tac"], d["contact"], eps),
                                      note="encoded = probe AUROC on native touch rows; used = intervention effects above")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for r in a.runs:
        z = np.load(Path(r) / "temporal.npz", allow_pickle=True)
        res[Path(r).name] = summarize({k: z[k] for k in z.files})
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {c: v["joints"]["median"] for c, v in s["conds"].items()} for k, s in res.items()}, indent=1))


if __name__ == "__main__":
    main()
