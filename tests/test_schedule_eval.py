"""scripts/wam/schedule_eval.py: causality (no future information), leave-one-episode-out calibration, the execution
model, and recovery of a planted touch effect (but not of a redundant one)."""
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "wam"))
import schedule_eval as se  # noqa: E402

A = types.SimpleNamespace(k_lo=3, k_hi=10, budget_frac=0.08, steps_frac=0.2, step_call_period=5, trigger_latency=1,
                          infer_latency=2, refractory=3, lat_a=50.0, lat_b=5.0, window=8, boot=200, seed=0)


def synth(seed, T=240, H=12, A_=4, touch_copy_of_proprio=False):
    r = np.random.default_rng(seed)
    onset = np.sort(r.choice(np.arange(30, T - 30), 3, replace=False))
    touch = r.random(T) * 0.05
    for o in onset:
        touch[o:o + 6] += 1.0                         # touch changes AT contact onset (causally detectable after the lag)
    cam, prop = r.random(T), r.random(T)              # unrelated to contact
    if touch_copy_of_proprio:
        prop = touch.copy()
    rec = np.cumsum(r.normal(0, 0.005, (T, A_)), axis=0)
    for o in onset:
        rec[o:] += 0.4                                # behaviour changes at onset: a stale chunk is wrong afterwards
    # a chunk predicted at t has no foresight past t
    hi = np.stack([np.repeat(rec[t][None], H, axis=0) for t in range(T)])   # a chunk holds the action seen at t
    lo = hi + r.normal(0, 0.002, hi.shape)
    for o in onset:
        lo[o:o + 6] += 0.3                            # few steps are wrong exactly where touch changed
    ep = dict(chunks_3=lo, chunks_10=hi, chunks_10_s1=hi + r.normal(0, 0.002, hi.shape), recorded=rec,
              touch_change=touch, camera_change=cam, proprio_change=prop, onset=onset)
    return ep


def write(tmp, eps):
    for i, e in enumerate(eps):
        np.savez(tmp / f"ep{i}.npz", **e)
    return sorted(tmp.glob("*.npz"))


def test_decisions_never_depend_on_the_future():
    x = np.random.default_rng(0).random(100)
    for t in (10, 50, 90):
        y = x.copy(); y[t + 1:] = 10.0                 # change only frames after t
        cx = [c for c in se.causal_triggers(se.lagged(x, 1), 0.7, 3) if c <= t]
        cy = [c for c in se.causal_triggers(se.lagged(y, 1), 0.7, 3) if c <= t]
        assert cx == cy
    y = x.copy(); y[50] = 99.0                         # with a 1-frame lag, a spike at 50 can act at 51 at the earliest
    assert 50 not in se.causal_triggers(se.lagged(y, 1), 50.0, 3)


def test_thresholds_are_calibrated_without_the_held_out_episode(tmp_path, monkeypatch):
    eps = [synth(s) for s in range(4)]
    seen = []
    orig = se.calibrate_threshold
    monkeypatch.setattr(se, "calibrate_threshold", lambda tr, f, r: (seen.append([float(x.sum()) for x in tr]), orig(tr, f, r))[1])
    se.run(write(tmp_path, eps), A)
    held = [float(se.lagged(e["touch_change"], 1).sum()) for e in eps]
    touch_calls = [s for k, s in enumerate(seen) if k % 5 == 2]   # per episode: camera, proprio, touch, combo_vp, combo_vpt
    for i, sums in enumerate(touch_calls):
        assert all(abs(v - held[i]) > 1e-9 for v in sums)


def test_execution_model_latency_interrupt_and_stale():
    ch = np.arange(10 * 4, dtype=float).reshape(10, 4, 1)          # chunk value = 4*c + index
    act, stale = se.execute(ch, [0, 5], infer_latency=2)
    assert act[:2, 0].tolist() == [0.0, 0.0] and stale >= 2        # nothing has arrived for the first 2 frames
    assert act[2, 0] == 2.0 and act[7, 0] == 4 * 5 + 2             # chunk from call 5 arrives at 7, its index 2
    assert act[5, 0] == 3.0                                         # chunk 0 held past its end (stale) until 7


def test_planted_touch_effect_found_on_both_axes(tmp_path):
    res = se.summarize(se.run(write(tmp_path, [synth(s) for s in range(6)]), A), 200)
    c = res["contrasts"]
    assert c["benefit_incremental_touch (auroc vpt - vp)"]["ci"][0] > 0.05
    assert c["steps_touch_minus_camera"]["mean"] < 0 and c["steps_touch_minus_random"]["mean"] < 0
    assert res["freq_calls_per_frame_touch"]["mean"] < 3 * A.budget_frac        # realised budget near the target


def test_redundant_touch_adds_no_incremental_information(tmp_path):
    res = se.summarize(se.run(write(tmp_path, [synth(s, touch_copy_of_proprio=True) for s in range(6)]), A), 200)
    assert abs(res["contrasts"]["benefit_incremental_touch (auroc vpt - vp)"]["mean"]) < 0.05


def test_signals_frame_change_and_hindsight_onsets():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "wam"))
    import signals as sg
    f = [np.zeros((4, 4, 3), np.uint8) for _ in range(5)]
    f[3] = np.full((4, 4, 3), 255, np.uint8)
    assert sg.frame_change(f).tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    touch = np.r_[np.random.default_rng(0).random(100) * 0.01, np.ones(10), np.random.default_rng(1).random(100) * 0.01]
    on = sg.hindsight_onsets(touch)
    assert len(on) == 1 and 95 <= on[0] <= 101
