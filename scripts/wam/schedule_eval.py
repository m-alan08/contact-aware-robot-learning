"""CPU scorer for touch-conditioned WAM inference (#11; docs/wam/WAM_DESIGN.md W2/W3). Open loop only.

Two independent axes:
  frequency  WHEN to call the model (fixed k): fixed period, random, vision-, proprio-, touch-triggered, combined
             vision+proprio and vision+proprio+touch triggers, and a PRIVILEGED contact-event ceiling, all at a
             matched mean call budget.
  steps      HOW MANY denoising steps per call (fixed call frequency): always-k_lo, always-k_hi, and gates that use
             k_hi when a signal fires, reported with their mean compute under a latency model T(k) = a + b*k (use
             COMPILED timings).

No future information. Every scheduling decision at frame t reads signals up to frame t - trigger_latency only. Each
threshold (and each combined-trigger model) is fitted on the OTHER episodes (leave-one-episode-out) and applied
unchanged to the held-out episode, so the realised budget varies and is reported. The privileged ceiling is the
only exception and is labelled: it reads contact onsets from hindsight labels (on released real-robot data there is
no force ground truth, so they come from a two-sided, non-causal detector or annotation; in simulation, from the
simulator's contact state).

Execution model (frequency axis): a call issued at frame c returns its chunk at c + infer_latency. Until then the
previous chunk keeps executing. On arrival the new chunk interrupts the old one, and its first infer_latency actions
are skipped (they are already in the past). Past a chunk's end the last action is held, and those frames count as
"stale".

Input: one .npz per episode (the GPU per-frame dump):
  chunks_<k>      [T, H, A] chunk predicted at every frame t with k steps (e.g. chunks_3, chunks_10);
                  chunks_<k>_s<j> extra sampler seeds (noise floor)
  recorded        [T, A]    recorded actions
  touch_change    [T]       e.g. Dream-Tac's mean |GelSight frame diff| / 255
  camera_change   [T]       the same statistic on one RGB view (same-size control)
  state [T, S] or proprio_change [T]   proprio_change = |state[t, :7] - state[t-1, :7]| (joints + gripper)
  onset           [n]       PRIVILEGED contact-onset frames (hindsight labels)

  python scripts/wam/schedule_eval.py DUMPS_DIR --k-lo 3 --k-hi 10 --budget-frac 0.1 --trigger-latency 1 \\
      --infer-latency 3 --lat-a 53 --lat-b 18.9 --window 15 --out out.json
(lat-a/lat-b in ms default to the EAGER VTAM fit; replace them with compiled timings from #10 before reporting.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

SIGNALS = ("camera", "proprio", "touch")


def _rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x)); return r


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = _rank(np.concatenate([pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def logistic_fit(X, y, l2=1e-2, iters=50):
    """Small IRLS logistic regression (no sklearn dependency)."""
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def logistic_score(w, X):
    return np.c_[np.ones(len(X)), X] @ w


def load(path) -> Dict[str, np.ndarray]:
    z = np.load(path)
    ep = {k: z[k] for k in z.files}
    if "proprio_change" not in ep and "state" in ep:
        s = ep["state"][:, :7].astype(float)
        ep["proprio_change"] = np.r_[0.0, np.linalg.norm(np.diff(s, axis=0), axis=1)]
    return ep


def signal(ep, name):
    return np.asarray(ep[f"{name}_change"], float) if f"{name}_change" in ep else None


def lagged(x, lag):
    """Causal view: the value usable at frame t is x[t - lag] (0 before the first sample)."""
    x = np.asarray(x, float)
    return np.r_[np.zeros(lag), x[:len(x) - lag]] if lag > 0 else x


def near_onset(T, onset, w):
    m = np.zeros(T, bool)
    for o in np.asarray(onset, int):
        m[max(0, o - w):min(T, o + w + 1)] = True
    return m


def noise_floor(ep, k):
    seeds = [ep[n] for n in ep if n.startswith(f"chunks_{k}_s")]
    ref = ep[f"chunks_{k}"][:, 0]
    if not seeds:
        return 1.0
    return float(np.mean([np.linalg.norm(s[:, 0] - ref, axis=-1).mean() for s in seeds])) or 1.0


def causal_triggers(x, thr, refractory):
    """Call at t when the (already lagged) x[t] exceeds thr, at most once per `refractory` frames. Frame 0 is always called."""
    calls, last = [0], 0
    for t in range(1, len(x)):
        if x[t] > thr and t - last >= refractory:
            calls.append(t); last = t
    return calls


def calibrate_threshold(train: List[np.ndarray], frac, refractory):
    """Threshold whose mean call rate on the calibration episodes is closest to frac (bisection)."""
    pool = np.concatenate(train)
    lo, hi = float(pool.min()) - 1e-9, float(pool.max())
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        rate = np.mean([len(causal_triggers(x, mid, refractory)) / len(x) for x in train])
        lo, hi = (mid, hi) if rate > frac else (lo, mid)
    return 0.5 * (lo + hi)


def execute(chunks, calls, infer_latency):
    """Executed action per frame, and the number of stale frames (nothing arrived yet, or holding past a chunk's end)."""
    T, H, A = chunks.shape
    arrive = sorted((c + infer_latency, c) for c in calls)
    out, stale, cur, j = np.empty((T, A)), 0, None, 0
    for t in range(T):
        while j < len(arrive) and arrive[j][0] <= t:
            cur = arrive[j][1]; j += 1
        if cur is None:
            out[t] = chunks[0, 0]; stale += 1; continue
        i = t - cur
        stale += int(i >= H)
        out[t] = chunks[cur, min(i, H - 1)]
    return out, stale


def score_frequency(ep, thr, a) -> Dict[str, float]:
    hi = ep[f"chunks_{a.k_hi}"]
    T = hi.shape[0]
    B = max(2, int(round(a.budget_frac * T)))
    m = near_onset(T, ep["onset"], a.window)
    rng = np.random.default_rng(a.seed + T)
    sched = dict(fixed=list(range(0, T, max(1, int(round(1 / a.budget_frac))))),
                 random=sorted({0, *rng.choice(np.arange(1, T), B - 1, replace=False).tolist()}))
    for n, th in thr.items():
        x = signal(ep, n) if n in SIGNALS else ep[f"_{n}"]
        sched[n] = causal_triggers(lagged(x, a.trigger_latency), th, a.refractory)
    ons = sorted({int(o) for o in ep["onset"] if 0 <= o < T})          # PRIVILEGED: a call exactly at each true onset
    rest = max(1, B - len(ons))
    sched["privileged_onset"] = sorted(set(range(0, T, max(1, T // rest))) | set(ons))
    out = {}
    for n, calls in sched.items():
        act, stale = execute(hi, calls, a.infer_latency)
        err = np.linalg.norm(act - ep["recorded"], axis=-1)
        out[f"freq_err_onset_{n}"] = float(err[m].mean()) if m.any() else float("nan")
        out[f"freq_err_all_{n}"] = float(err.mean())
        out[f"freq_calls_per_frame_{n}"] = len(calls) / T
        out[f"freq_stale_frac_{n}"] = stale / T
    return out


def score_steps(ep, thr, a) -> Dict[str, float]:
    lo, hi = ep[f"chunks_{a.k_lo}"], ep[f"chunks_{a.k_hi}"]
    T = lo.shape[0]
    fl = noise_floor(ep, a.k_hi)
    m = near_onset(T, ep["onset"], a.window)
    calls = list(range(0, T, a.step_call_period))
    gates = {n: lagged(signal(ep, n), a.trigger_latency) > th for n, th in thr.items()}
    gates["random"] = np.random.default_rng(a.seed + 7 * T).random(T) < a.steps_frac
    gates["privileged_onset"] = near_onset(T, ep["onset"], 2)
    gates["always_lo"], gates["always_hi"] = np.zeros(T, bool), np.ones(T, bool)
    ref, _ = execute(hi, calls, 0)
    out = {}
    for n, g in gates.items():
        act, _ = execute(np.where(g[:, None, None], hi, lo), calls, 0)
        d = np.linalg.norm(act - ref, axis=-1) / fl
        out[f"steps_dev_onset_{n}"] = float(d[m].mean()) if m.any() else float("nan")
        out[f"steps_dev_all_{n}"] = float(d.mean())
        out[f"steps_ms_per_call_{n}"] = float(np.mean([a.lat_a + a.lat_b * (a.k_hi if g[c] else a.k_lo) for c in calls]))
        out[f"steps_hi_share_{n}"] = float(np.mean([g[c] for c in calls]))
    return out


def run(paths, a):
    eps = [load(p) for p in paths]
    names = [n for n in SIGNALS if all(signal(e, n) is not None for e in eps)]
    feats = []
    for e in eps:
        F = np.stack([np.log1p(lagged(signal(e, n), a.trigger_latency)) for n in names], axis=1)
        b = np.linalg.norm(e[f"chunks_{a.k_hi}"][:, 0] - e[f"chunks_{a.k_lo}"][:, 0], axis=-1) / noise_floor(e, a.k_hi)
        feats.append((F, b >= np.quantile(b, 0.75)))
    sets = {"combo_vp": [names.index(n) for n in ("camera", "proprio") if n in names],
            "combo_vpt": [names.index(n) for n in ("camera", "proprio", "touch") if n in names]}
    per = [dict() for _ in eps]
    for i in range(len(eps)):                      # LOEO combined models: causal scores for the held-out episode
        tr = [j for j in range(len(eps)) if j != i]
        for key, cols in sets.items():
            if not cols:
                continue
            w = logistic_fit(np.concatenate([feats[j][0][:, cols] for j in tr]), np.concatenate([feats[j][1] for j in tr]).astype(float))
            eps[i][f"_{key}"] = logistic_score(w, feats[i][0][:, cols])
            per[i][f"benefit_auroc_{key}"] = auroc(eps[i][f"_{key}"], feats[i][1])
        for k, n in enumerate(names):
            per[i][f"benefit_auroc_{n}"] = auroc(feats[i][0][:, k], feats[i][1])
    for i, e in enumerate(eps):
        tr = [eps[j] for j in range(len(eps)) if j != i]
        get = lambda x, n: signal(x, n) if n in SIGNALS else x.get(f"_{n}")
        keys = names + [k for k in sets if sets[k]]
        thr_f = {n: calibrate_threshold([lagged(get(x, n), a.trigger_latency) for x in tr], a.budget_frac, a.refractory) for n in keys}
        thr_s = {n: float(np.quantile(np.concatenate([lagged(get(x, n), a.trigger_latency) for x in tr]), 1 - a.steps_frac)) for n in names}
        per[i].update(score_frequency(e, thr_f, a))
        per[i].update(score_steps(e, thr_s, a))
    return per


CONTRASTS = {   # negative = touch better (lower error) or, for AUROC, positive = touch adds information
    "benefit_incremental_touch (auroc vpt - vp)": ("benefit_auroc_combo_vpt", "benefit_auroc_combo_vp"),
    "freq_touch_minus_camera": ("freq_err_onset_touch", "freq_err_onset_camera"),
    "freq_touch_minus_proprio": ("freq_err_onset_touch", "freq_err_onset_proprio"),
    "freq_touch_minus_random": ("freq_err_onset_touch", "freq_err_onset_random"),
    "freq_touch_minus_fixed": ("freq_err_onset_touch", "freq_err_onset_fixed"),
    "freq_incremental_touch (vpt - vp)": ("freq_err_onset_combo_vpt", "freq_err_onset_combo_vp"),
    "freq_touch_minus_privileged": ("freq_err_onset_touch", "freq_err_onset_privileged_onset"),
    "steps_touch_minus_camera": ("steps_dev_onset_touch", "steps_dev_onset_camera"),
    "steps_touch_minus_proprio": ("steps_dev_onset_touch", "steps_dev_onset_proprio"),
    "steps_touch_minus_random": ("steps_dev_onset_touch", "steps_dev_onset_random"),
}


def summarize(per, boot, seed=0):
    rng = np.random.default_rng(seed)

    def ci(x):
        x = np.asarray(x, float); x = x[~np.isnan(x)]
        if not len(x):
            return dict(mean=None, ci=[None, None], n=0)
        bs = [np.mean(rng.choice(x, len(x))) for _ in range(boot)]
        return dict(mean=float(x.mean()), ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], n=len(x))
    out = {k: ci([p.get(k, np.nan) for p in per]) for k in sorted({k for p in per for k in p})}
    out["contrasts"] = {name: ci([p.get(x, np.nan) - p.get(y, np.nan) for p in per]) for name, (x, y) in CONTRASTS.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes")
    ap.add_argument("--k-lo", type=int, default=3); ap.add_argument("--k-hi", type=int, default=10)
    ap.add_argument("--budget-frac", type=float, default=0.1, help="frequency axis: calls per frame")
    ap.add_argument("--steps-frac", type=float, default=0.3, help="steps axis: share of calls at k_hi")
    ap.add_argument("--step-call-period", type=int, default=10, help="steps axis: frames between calls")
    ap.add_argument("--trigger-latency", type=int, default=1, help="frames from a signal sample to a usable decision")
    ap.add_argument("--infer-latency", type=int, default=3, help="frames from a call to its chunk arriving")
    ap.add_argument("--refractory", type=int, default=3)
    ap.add_argument("--lat-a", type=float, default=53.0); ap.add_argument("--lat-b", type=float, default=18.9)
    ap.add_argument("--window", type=int, default=15); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out")
    a = ap.parse_args()
    paths = sorted(Path(a.episodes).glob("*.npz"))
    if len(paths) < 3:
        raise SystemExit("need at least 3 episodes (thresholds are calibrated leave-one-episode-out)")
    res = summarize(run(paths, a), a.boot, a.seed)
    res["settings"] = vars(a)
    txt = json.dumps(res, indent=1, default=float)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
