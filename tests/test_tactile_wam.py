"""Temporal interventions, phase labels, VTAM planning, analysis, and the UniVTAC <-> N0-TWAM adapter (mocks only:
a fake websocket transport behind the REAL N0-TWAM TwamClient, and a fake UniVTAC task). No GPU, no simulator."""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tactile_wam"))
import analysis as an  # noqa: E402
import interventions as iv  # noqa: E402
import phases as ph  # noqa: E402
import vtam_plan as vp  # noqa: E402


# ------------------------------------------------------------------ interventions
def test_remaps_never_read_the_future_and_do_what_they_say():
    mem = 100 - 20 * np.arange(3, -1, -1)                    # [40, 60, 80, 100]
    for s in iv.plan():
        if s.modality == "proprio" or s.kind == "native":
            continue
        out = iv.remap(mem, s, ref=5, onset=70)
        assert (out <= 100).all() and (out >= 0).all(), s.name
    assert iv.remap(mem, iv.Spec("delay", d=10), 5, 70).tolist() == [30, 50, 70, 90]
    assert iv.remap(mem, iv.Spec("freeze"), 5, 70).tolist() == [40, 60, 69, 69]          # stuck at the last pre-onset frame
    assert iv.remap(mem, iv.Spec("stale_cur", d=20), 5, 70).tolist() == [40, 60, 80, 80]
    assert iv.remap(mem, iv.Spec("no_hist"), 5, 70).tolist() == [100] * 4
    assert iv.remap(mem, iv.Spec("ref_frame", slot=0), 5, 70).tolist() == [5, 60, 80, 100]
    assert iv.remap(mem, iv.Spec("shuffle"), 5, 70).tolist() == [100, 80, 60, 40]


def test_stream_interventions_are_causal():
    frames = [np.full((2, 2), t) for t in range(20)]
    d = iv.StreamIntervention(iv.Spec("delay", d=3))
    assert [int(d(f)[0, 0]) for f in frames] == [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    fz = iv.StreamIntervention(iv.Spec("freeze"))
    out = [int(fz(f, in_contact=t >= 8)[0, 0]) for t, f in enumerate(frames)]
    assert out[:8] == list(range(8)) and set(out[8:]) == {7}
    nc = iv.StreamIntervention(iv.Spec("no_contact"))
    assert {int(nc(f)[0, 0]) for f in frames} == {0}
    assert all(s.realism in ("none", "naturalistic", "unnatural") for s in iv.plan())
    g = iv.StreamIntervention(iv.Spec("gain", level=0.5))
    assert int(g(np.full((2, 2), 200, np.uint8))[0, 0]) == 100
    n = iv.StreamIntervention(iv.Spec("noise", level=10.0))
    out = n(np.full((50, 50), 128, np.uint8))
    assert out.dtype == np.uint8 and 5 < out.astype(float).std() < 15


# ------------------------------------------------------------------ phases and planning
def deform_trace(T=400):
    x = np.zeros(T) + np.random.default_rng(0).random(T) * 0.001
    x[120:240] += 0.05                                       # contact 120..239, then a re-contact 270..330
    x[270:330] += 0.05
    return x


def test_phase_labels():
    c = ph.contact_mask(deform_trace())
    lab = ph.label(c)
    assert lab[100] == "free" and lab[110] == "pre" and lab[125] == "onset" and lab[180] == "sustained"
    assert lab[235] == "loss" and lab[275] == "recovery"
    assert ph.reference_frame(c) < 120


def test_vtam_plan_windows_and_indices():
    pl = vp.plan_episode(deform_trace(), M=4, stride=20, A=54, per_phase=2, max_delay=40)
    phs = {p for _, p in pl["windows"]}
    assert {"pre", "onset", "sustained", "loss"} <= phs
    t = next(t for t, p in pl["windows"] if p == "onset")
    views = ["realsense_0", "realsense_1", "gelsight"]
    ix = vp.indices(t, 4, 20, iv.Spec("delay", "tactile", d=10), views, "gelsight", "realsense_0", pl["ref"], ph.onset_of(pl["contact"], t))
    assert (ix["mem"]["gelsight"] == ix["mem"]["realsense_0"] - 10).all() and ix["state_t"] == t
    ix = vp.indices(t, 4, 20, iv.Spec("delay", "proprio", d=10), views, "gelsight", "realsense_0", pl["ref"], None)
    assert ix["state_t"] == t - 10 and (ix["mem"]["gelsight"] == ix["mem"]["realsense_0"]).all()
    win = [dict(ep=e, t=t_, phase=p) for e in (0, 1) for t_, p in pl["windows"]]
    don = vp.phase_donors(win)
    assert all(win[j]["ep"] != w["ep"] and win[j]["phase"] == w["phase"] for w, j in zip(win, don))


# ------------------------------------------------------------------ analysis
def synth_run(N=24, K=3, effect_tac=3.0, effect_cam=0.5):
    r = np.random.default_rng(1)
    conds = ["native", "tactile:delay_10", "camera:delay_10", "native_rep"]
    base = r.normal(0, 1, (N, 1, 1, 54, 26))
    noise = lambda: r.normal(0, 0.1, (N, 1, K, 54, 26))
    phase = np.array(["onset", "sustained", "free"] * (N // 3))
    on = (phase == "onset")[:, None, None, None, None]
    norm = np.concatenate([base + noise(), base + noise() + on * effect_tac * 0.1, base + noise() + effect_cam * 0.1 * on,
                           base + noise()], axis=1)
    lat = r.normal(0, 1, (N, 4, 3, 4, 128))
    return dict(norm=norm, conds=np.array(conds), realism=np.array(["none", "naturalistic", "naturalistic", "none"]),
                ep=np.repeat(np.arange(6), N // 6), phase=phase, t=np.arange(N), lat=lat,
                innov=r.random((N, 3)), feat_tac=r.normal(0, 1, (N, 64)) + on[:, 0, 0, 0, :1] * 3 * (np.arange(64) < 8), contact=phase == "onset")


def test_analysis_localises_a_planted_onset_effect():
    s = an.summarize(synth_run())
    tac = s["conds"]["tactile:delay_10"]["joints"]["by_phase"]
    assert tac["onset"]["median"] > 2 and tac["free"]["median"] < 1.5
    c = s["contrasts"]["joints:delay_10:touch_minus_camera"]["by_phase"]["onset"]
    assert c["median"] > 0 and c["ci"][0] > 0
    assert s["conds"]["native_rep"]["joints"]["median"] < 1.6          # replicate near the noise floor
    assert s["encoded_vs_used"]["probe_auroc_contact"] > 0.8


# ------------------------------------------------------------------ UniVTAC <-> N0-TWAM adapter
N0 = os.environ.get("N0TWAM_ROOT")
needs_n0 = pytest.mark.skipif(not N0 or not Path(N0, "example_client", "closed_loop_client.py").exists(),
                              reason="set N0TWAM_ROOT to an N0-TWAM clone (pure-numpy client)")


class FakeTransport:
    """Stands in for WebsocketClientPolicy: records requests, returns (20, F, H) absolute EE chunks."""

    def __init__(self, fail_commit=False):
        self.requests, self.fail_commit = [], fail_commit

    def get_server_metadata(self):
        return {}

    def infer(self, req):
        self.requests.append(req)
        if req.get("reset") or req.get("compute_kv_cache"):
            if req.get("compute_kv_cache") and self.fail_commit:
                raise ConnectionError("lost")
            return {}
        a = np.zeros((20, 2, 12), np.float32)
        a[0:3] = np.array(req["current_state"][:3])[:, None, None]
        a[2] -= 0.002 * (1 + np.arange(24)).reshape(2, 12)              # descend 2 mm per slot
        a[3:9] = np.array([1, 0, 0, 0, 1, 0])[:, None, None]
        a[9] = 0.5
        return {"action": a}


class FakeTask:
    def __init__(self, seed=7, contact_after=None, step_lim=80):
        self.cfg = types.SimpleNamespace(seed=seed, step_lim=step_lim)
        self.take_action_cnt, self.eval_success, self.device = 0, False, "cpu"
        self.ee = np.array([0.5, 0.0, 0.3, 1, 0, 0, 0], np.float32)
        self.contact_after = contact_after

    def _get_observations(self):
        t = self.take_action_cnt
        touch = self.contact_after is not None and t >= self.contact_after
        img = lambda v: np.full((8, 8, 3), v % 255, np.uint8)
        dep = lambda: np.full((4, 4), 10.0) - (2.0 if touch else 0.0) * (np.arange(16).reshape(4, 4) == 5)
        return {"observation": {"head": {"rgb": img(t)}, "wrist": {"rgb": img(t + 1)}},
                "tactile": {"left_tactile": {"rgb": img(t + 2), "depth": dep()}, "right_tactile": {"rgb": img(t + 3), "depth": dep()}},
                "embodiment": {"ee": self.ee.copy(), "joint": np.r_[np.zeros(7), [0.04, 0.04]]}}

    def take_action(self, a, action_type):
        assert action_type == "ee" and len(a) == 8
        self.take_action_cnt += 1
        self.ee[:3] = a[:3]
        self.eval_success = self.ee[2] < 0.25
        return True, self.eval_success


def run_episode(cfg_kw, task, transport=None):
    sys.path.append(os.path.join(N0, "example_client"))
    import closed_loop_client as clc
    import univtac_twam as ut
    tr = transport or FakeTransport()
    cfg = ut.Config(prompt="Precision peg-in-hole insertion", **cfg_kw)
    client = clc.TwamClient(prompt=cfg.prompt, num_arms=1, video_keyframes_per_frame=4, exec_slots=cfg.exec_slots, client=tr)
    core = ut.TwamUniVTAC(cfg, client=client)
    core.start(task.cfg.seed)
    while True:
        if core.step_chunk(task, task._get_observations()):
            break
    return core.finish(task), core, tr


@needs_n0
def test_episode_runs_commits_and_logs(tmp_path):
    rec, core, tr = run_episode(dict(log_dir=str(tmp_path)), FakeTask(contact_after=5))
    assert rec["success"] and rec["category"] == "success"
    assert tr.requests[0]["reset"] and tr.requests[0]["seed"] == 7                 # reproducible episode seed
    assert any(r.get("compute_kv_cache") for r in tr.requests)                     # the loop is closed (KV re-grounding)
    st = tr.requests[1]["current_state"]
    assert np.allclose(st[3:9], [1, 0, 0, 0, 1, 0]) and np.isclose(st[9], 0.04)    # rot6d of identity, gripper = joint[7]
    assert (tmp_path / "episodes.jsonl").exists() and core.log[0]["frame"] == 1   # cold chunk starts at frame 1


@needs_n0
def test_current_and_history_interventions_are_separate():
    key = "observation.images.tactile_a"
    _, _, tr = run_episode(dict(interventions=[dict(kind="no_contact", modality="tactile", apply_at="current")]), FakeTask(contact_after=5))
    sent = [r for r in tr.requests if "obs" in r and not r.get("compute_kv_cache")]
    commits = [r for r in tr.requests if r.get("compute_kv_cache")]
    assert len({int(r["tactile"][key][0, 0, 0]) for r in sent}) == 1             # current frames all = the reference
    assert len({int(k[key][0, 0, 0]) for r in commits for k in r["tactile"]}) > 1  # history untouched
    _, _, tr = run_episode(dict(interventions=[dict(kind="no_contact", modality="tactile", apply_at="history")]), FakeTask(contact_after=5))
    sent = [r for r in tr.requests if "obs" in r and not r.get("compute_kv_cache")]
    commits = [r for r in tr.requests if r.get("compute_kv_cache")]
    assert len({int(r["tactile"][key][0, 0, 0]) for r in sent}) > 1
    assert len({int(k[key][0, 0, 0]) for r in commits for k in r["tactile"]}) == 1


@needs_n0
def test_failure_categories():
    rec, _, _ = run_episode(dict(), FakeTask(contact_after=None, step_lim=10))
    assert rec["category"] == "never_contacted" and not rec["success"]
    rec, _, _ = run_episode(dict(), FakeTask(contact_after=2), transport=FakeTransport(fail_commit=True))
    assert rec["category"] == "protocol_error"
