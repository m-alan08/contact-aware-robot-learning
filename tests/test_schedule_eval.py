"""Synthetic checks of scripts/wam/schedule_eval.py: a planted touch effect must be found, a camera control must not."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "wam"))
import schedule_eval as se  # noqa: E402


def synth(seed, T=200, H=10, A=4):
    r = np.random.default_rng(seed)
    onset = np.array([60, 140])
    touch = r.random(T) * 0.1
    for o in onset:
        touch[o:o + 25] += 1.0                      # touch changes exactly at contact onset
    cam = r.random(T)                               # same-size control, unrelated to contact
    rec = np.cumsum(r.normal(0, 0.01, (T, A)), axis=0)
    for o in onset:
        rec[o:] += 0.5                              # behaviour changes at onset
    hi = np.stack([np.stack([rec[min(t + h, T - 1)] for h in range(H)]) for t in range(T)])
    lo = hi + r.normal(0, 0.002, hi.shape)
    for o in onset:
        lo[o:o + 25] += 0.3                         # few steps are wrong exactly where touch changed
    return dict(chunks_3=lo, chunks_10=hi, chunks_10_s1=hi + r.normal(0, 0.002, hi.shape), recorded=rec,
                touch_change=touch, camera_change=cam, onset=onset)


def test_planted_touch_effect_is_detected_and_camera_is_not():
    rng = np.random.default_rng(0)
    res = [se.score_episode(_Np(synth(s)), 3, 10, 10, 0.05, rng) for s in range(5)]
    m = lambda k: np.mean([r[k] for r in res])
    assert m("benefit_auroc_touch") > 0.8 and abs(m("benefit_auroc_camera") - 0.5) < 0.2
    assert m("gate_err_onset_touch") < m("gate_err_onset_camera")
    assert m("calls_err_onset_touch") < m("calls_err_onset_random")
    assert all(r["calls_n_touch"] == r["calls_n_fixed"] == r["calls_n_random"] for r in res)   # equal call budgets


def test_execute_holds_latest_chunk():
    ch = np.arange(5 * 3 * 1, dtype=float).reshape(5, 3, 1)
    a = se.execute(ch, [0, 3])
    assert a[:, 0].tolist() == [0, 1, 2, 9, 10]


class _Np(dict):
    @property
    def files(self):
        return list(self)
