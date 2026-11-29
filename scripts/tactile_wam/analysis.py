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
        dd = {k: z[k] for k in z.files}
        res[Path(r).name] = dict(primary=primaries(dd), primary_alt_labels=(primaries(dd, "phase_alt") if "phase_alt" in dd else None),
                                 factorial=factorial_table(dd), input_sensitivity=(input_sensitivity(dd) if "lat" in dd else None),
                                 descriptive=summarize(dd))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: s["primary"] for k, s in res.items()}, indent=1))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- pre-registered primaries (PAPER_PLAN.md section 4)
SESOI = 0.5          # smallest effect of interest, in noise-floor units (open loop)


def _episode_means(x: np.ndarray, eps: np.ndarray, mask: np.ndarray):
    u = [e for e in np.unique(eps) if (mask & (eps == e)).any()]
    return np.array([x[mask & (eps == e)].mean() for e in u])


def sign_flip_p(m: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation test of mean(m) = 0 over episodes (2^n sign patterns; n <= 16)."""
    m = np.asarray(m, float)
    n = len(m)
    if n == 0:
        return float("nan")
    obs = abs(m.mean())
    if n > 16:
        r = np.random.default_rng(0)
        flips = r.choice([-1, 1], size=(20000, n))
    else:
        flips = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    return float(np.mean(np.abs((flips * m).mean(1)) >= obs - 1e-12))


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.zeros(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def _boot_mean(m, n=5000, alpha=0.05, seed=0):
    r = np.random.default_rng(seed)
    if len(m) == 0:
        return [None, None]
    b = [r.choice(m, len(m)).mean() for _ in range(n)]
    return [float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))]


def primaries(d: Dict[str, np.ndarray], phase_key: str = "phase") -> Dict:
    """The six pre-specified open-loop primary contrasts, per task run. Unit = episode (window values averaged within
    an episode first). Exact sign-flip p, Holm across the six; 95% bootstrap CI; equivalence (TOST) claimed only if
    the 90% CI lies inside +/- SESOI. A non-significant result is reported as 'not detected', never as 'absent'."""
    norm, conds = d["norm"], [str(c) for c in d["conds"]]
    eps, phase = np.asarray(d["ep"]), np.asarray(d[phase_key]).astype(str)
    E = effects(norm, conds)
    j, g = E["joints"], E["gripper"]
    onset, free = phase == "onset", phase == "free"
    inn = innovation(d["innov"], eps) if "innov" in d else None
    rows = {}

    def add(name, x, mask, ref=None, ref_mask=None, paired_within=False):
        if ref is None:
            m = _episode_means(x, eps, mask)
        elif paired_within:                                            # within-episode difference of two window sets
            u = [e for e in np.unique(eps) if (mask & (eps == e)).any() and (ref_mask & (eps == e)).any()]
            m = np.array([x[mask & (eps == e)].mean() - ref[ref_mask & (eps == e)].mean() for e in u])
        else:
            m = _episode_means(x - ref, eps, mask)
        rows[name] = dict(n_episodes=int(len(m)), mean=float(m.mean()) if len(m) else None, ci95=_boot_mean(m),
                          ci90=_boot_mean(m, alpha=0.10), p=sign_flip_p(m))

    have = lambda *cs: all(c in conds for c in cs)
    if have("tactile:no_contact", "native_rep"):
        add("P1 touch no-contact at onset, joints (vs native_rep)", j["tactile:no_contact"], onset, j["native_rep"])
        add("P3 touch no-contact at onset, gripper (vs native_rep)", g["tactile:no_contact"], onset, g["native_rep"])
        add("P5 phase specificity: touch no-contact onset minus free, joints", j["tactile:no_contact"], onset, j["tactile:no_contact"], free, True)
    if have("tactile:delay_15", "native_rep"):
        add("P2 touch delay 15 frames (0.5 s, 5 sensor updates) at onset, joints (vs native_rep)", j["tactile:delay_15"], onset, j["native_rep"])
    if have("tactile:no_contact", "vision:no_contact", "touchvision:no_contact", "native_rep"):
        # each distance contains the sampler noise floor (~1 unit under no effect), so use excesses over native_rep:
        # (d_TV - r) - (d_T - r) - (d_V - r) = d_TV - d_T - d_V + r
        S = j["touchvision:no_contact"] - j["tactile:no_contact"] - j["vision:no_contact"] + j["native_rep"]
        add("P4 synergy (TV - T - V) for no-contact at onset, joints", S, onset)
    if inn is not None and have("tactile:no_contact"):
        hi = inn >= np.quantile(inn, 2 / 3)
        add("P6 innovation: touch no-contact high minus low innovation, joints", j["tactile:no_contact"], hi, j["tactile:no_contact"], ~hi, True)
    names = list(rows)
    for n_, ph in zip(names, holm([rows[n]["p"] for n in names])):
        r = rows[n_]
        r["p_holm"] = ph
        lo, hi_ = r["ci90"]
        r["verdict"] = ("detected" if ph < 0.05 else
                        ("equivalent to 0 within SESOI" if lo is not None and -SESOI < lo and hi_ < SESOI else "not detected (inconclusive)"))
    return dict(sesoi=SESOI, contrasts=rows,
                note="n_episodes is the unit; with 8 episodes the smallest attainable exact p is 2/256 = 0.0078")


def factorial_table(d: Dict[str, np.ndarray]) -> Dict:
    """Descriptive 2x2 per operator and phase: d_T, d_V, d_TV and synergy S = (d_TV-r) - (d_T-r) - (d_V-r), r = native_rep
    (joints, floor units). Distances are not additive vectors, so S is a sign test of redundancy (S > 0) vs
    complementarity (S < 0), not a variance decomposition; the closed-loop success factorial is the primary."""
    conds = [str(c) for c in d["conds"]]
    E = effects(d["norm"], conds)["joints"]
    eps, phase = np.asarray(d["ep"]), np.asarray(d["phase"]).astype(str)
    out = {}
    for op in ("no_contact", "freeze_onset", "delay_15"):
        T, V, TV = f"tactile:{op}", f"vision:{op}", f"touchvision:{op}"
        if not all(c in conds for c in (T, V, TV, "native_rep")):
            continue
        S = E[TV] - E[T] - E[V] + E["native_rep"]          # excess over the noise floor in each term
        out[op] = {p: dict(d_T=float(np.median(E[T][phase == p])), d_V=float(np.median(E[V][phase == p])),
                           d_TV=float(np.median(E[TV][phase == p])), synergy_median=float(np.median(S[phase == p])),
                           synergy_ci=ep_boot(S[phase == p], eps[phase == p])) for p in sorted(set(phase))}
    return out


def input_sensitivity(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Output change per unit input change (circularity control): median over windows of joints effect divided by the
    intervened input's latent distance from native, normalised by the native windows' median frame-to-frame latent
    change. Effects that only track how much an intervention changes the input are flat in this ratio."""
    conds = [str(c) for c in d["conds"]]
    E = effects(d["norm"], conds)["joints"]
    lat = d["lat"]
    scale = np.median(np.linalg.norm(np.diff(lat[:, 0], axis=2), axis=-1)) + 1e-9
    out = {}
    for i, c in enumerate(conds):
        dist = np.linalg.norm(lat[:, i] - lat[:, 0], axis=-1).mean(axis=(1, 2)) / scale
        ok = dist > 1e-6
        out[c] = float(np.median(E[c][ok] / dist[ok])) if ok.any() else None
    return out
