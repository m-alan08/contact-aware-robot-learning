"""CPU scorer for WAM compute schedules (issue #11 and docs/reflex/WAM_DESIGN.md W2/W3, open loop).

Input: one .npz per episode, produced on the GPU by running the model once per frame (the GPU part is Praneeth's
scripts/vtam/pilot.py machinery; this file only scores):
  chunks_<k>   [T, H, A]  the action chunk the model predicts at frame t with k denoising steps (k in e.g. 3, 10),
                          one array per step count; chunks_10_s<j> optional extra sampler seeds for the noise floor
  recorded     [T, A]     recorded actions
  touch_change [T]        tactile change signal per frame (e.g. Dream-Tac mean |diff| / 255 of GelSight frames)
  camera_change[T]        the same statistic on one RGB view, rescaled to the same quantiles (same-size control)
  onset        [n]        frame indices of contact onsets (from the flow-force proxy or gripper current)

Analyses (all with an episode bootstrap; the episode is the unit):
  benefit   W2: does a signal predict where more steps help? benefit_t = |chunk_10[t,0] - chunk_3[t,0]| / noise floor.
            Spearman(signal, benefit) and AUROC for the top-quartile benefit frames, for touch, camera and seed
            dispersion (|chunk_3 seed a - seed b|), plus the camera-minus-touch contrast.
  gate      W3 (open-loop proxy): at a matched mean step count, use k_hi on frames whose signal is above a quantile and
            k_lo elsewhere; error vs the always-k_hi reference in the +-W frames around onsets. Gates: touch, camera,
            random (same rate), and fixed k at the matched mean (rounded schedule).
  calls     #11: with a call budget B, execute chunks open loop between calls; error vs recorded actions near onsets.
            Schedules: fixed period, touch-triggered (top-B signal frames with a refractory gap), camera-triggered,
            random. All schedules use exactly B calls.

  python scripts/wam/schedule_eval.py EPISODES_DIR --k-lo 3 --k-hi 10 --window 15 --budget-frac 0.1 --out out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def _rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x)); return r


def spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def auroc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = _rank(np.concatenate([pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def near_onset(T, onset, w):
    m = np.zeros(T, bool)
    for o in np.asarray(onset, int):
        m[max(0, o - w):min(T, o + w + 1)] = True
    return m


def floor_of(ep, k_hi):
    seeds = [ep[n] for n in ep.files if n.startswith(f"chunks_{k_hi}_s")]
    if not seeds:
        return 1.0
    ref = ep[f"chunks_{k_hi}"][:, 0]
    return float(np.mean([np.linalg.norm(s[:, 0] - ref, axis=-1).mean() for s in seeds])) or 1.0


def trigger_frames(signal, budget, gap):
    """Top-signal frames, greedily, at least gap frames apart; frame 0 always called (the model must start)."""
    chosen = [0]
    for t in np.argsort(-signal):
        if len(chosen) >= budget:
            break
        if all(abs(int(t) - c) >= gap for c in chosen):
            chosen.append(int(t))
    return sorted(chosen)


def execute(chunks, calls):
    """Executed action at each frame: the latest call's chunk, indexed by frames since that call (held at the end)."""
    T, H, _ = chunks.shape
    out = np.empty((T, chunks.shape[-1]))
    calls = sorted(calls)
    j = 0
    for t in range(T):
        while j + 1 < len(calls) and calls[j + 1] <= t:
            j += 1
        c = calls[j]
        out[t] = chunks[c, min(t - c, H - 1)]
    return out


def score_episode(ep, k_lo, k_hi, w, budget_frac, rng) -> Dict[str, float]:
    lo, hi = ep[f"chunks_{k_lo}"], ep[f"chunks_{k_hi}"]
    T = lo.shape[0]
    fl = floor_of(ep, k_hi)
    sig = dict(touch=ep["touch_change"].astype(float), camera=ep["camera_change"].astype(float))
    seeds_lo = [ep[n] for n in ep.files if n.startswith(f"chunks_{k_lo}_s")]
    if seeds_lo:
        sig["dispersion"] = np.linalg.norm(seeds_lo[0][:, 0] - lo[:, 0], axis=-1)
    benefit = np.linalg.norm(hi[:, 0] - lo[:, 0], axis=-1) / fl
    top = benefit >= np.quantile(benefit, 0.75)
    res = {}
    for n, s in sig.items():
        res[f"benefit_spearman_{n}"] = spearman(s, benefit)
        res[f"benefit_auroc_{n}"] = auroc(s, top)
    m = near_onset(T, ep["onset"], w)
    frac = 0.5                                      # half of the frames at k_hi: matched mean (k_lo + k_hi) / 2
    for n, s in {**sig, "random": rng.random(T)}.items():
        g = s >= np.quantile(s, 1 - frac)
        a = np.where(g[:, None], hi[:, 0], lo[:, 0])
        res[f"gate_err_onset_{n}"] = float(np.linalg.norm(a[m] - hi[m, 0], axis=-1).mean() / fl) if m.any() else float("nan")
    B = max(2, int(round(budget_frac * T)))
    gap = max(1, T // (2 * B))
    sched = dict(fixed=list(range(0, T, max(1, T // B)))[:B], touch=trigger_frames(sig["touch"], B, gap),
                 camera=trigger_frames(sig["camera"], B, gap), random=sorted({0, *rng.choice(np.arange(1, T), B - 1, replace=False).tolist()}))
    rec = ep["recorded"]
    for n, calls in sched.items():
        a = execute(hi, calls)
        res[f"calls_err_onset_{n}"] = float(np.linalg.norm(a[m] - rec[m], axis=-1).mean()) if m.any() else float("nan")
        res[f"calls_n_{n}"] = len(calls)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes"); ap.add_argument("--k-lo", type=int, default=3); ap.add_argument("--k-hi", type=int, default=10)
    ap.add_argument("--window", type=int, default=15); ap.add_argument("--budget-frac", type=float, default=0.1)
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    per = [score_episode(np.load(p), a.k_lo, a.k_hi, a.window, a.budget_frac, rng) for p in sorted(Path(a.episodes).glob("*.npz"))]
    keys = per[0].keys()
    out = {}
    for k in keys:
        x = np.array([p[k] for p in per], float)
        x = x[~np.isnan(x)]
        bs = [np.mean(rng.choice(x, len(x))) for _ in range(a.boot)] if len(x) else [np.nan]
        out[k] = dict(mean=float(np.mean(x)) if len(x) else None, ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], n=len(x))
    for base in ("benefit_spearman", "gate_err_onset", "calls_err_onset"):     # touch vs camera contrasts (the same-size control)
        t, c = f"{base}_touch", f"{base}_camera"
        d = np.array([p[t] - p[c] for p in per], float); d = d[~np.isnan(d)]
        if len(d):
            bs = [np.mean(rng.choice(d, len(d))) for _ in range(a.boot)]
            out[f"{base}_touch_minus_camera"] = dict(mean=float(d.mean()), ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], n=len(d))
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
