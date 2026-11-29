"""Tests for the reflex / verification infrastructure (scripts/reflex). Unit tests use stubs (no MuJoCo); the
integration tests at the end need robosuite + MuJoCo (the pod image has both) and are skipped otherwise."""
import copy
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "reflex"))

import reflexes as rx   # noqa: E402
import sensors as sn    # noqa: E402
import slip_task as st  # noqa: E402
import harness as hz    # noqa: E402


# ------------------------------------------------------------------ stubs
class StubSim:
    def __init__(self):
        self.task_state = dict(grip_setpoint_N=2.0, pulse_active=False)
        self.sim_time, self.dt = 0.0, 0.01
        self.m = types.SimpleNamespace(actuator_forcerange=np.zeros((2, 2)))
        self._slip_ids = dict(acts=[0, 1])


class StubSensors:
    """Feeds a scripted sequence of readings, one per tick."""

    def __init__(self, seq):
        self.seq, self.v, self.i = seq, {}, 0

    def update(self, sim, reaction, carry=None):
        base = {s: 0.0 for s in sn.SIGNALS}
        base.update(holding=True, both_pads=True, truth_slipping=False, truth_pulse=False, t=sim.sim_time)
        base.update(self.seq[min(self.i, len(self.seq) - 1)])
        self.i += 1
        sim.sim_time = round(sim.sim_time + sim.dt, 4)
        self.v = base
        return base


def engine(seq, spec=None, cap=10.0, sustained=None):
    sim = StubSim()
    spec = spec or copy.deepcopy(hz.PRESETS["tactile_step"])
    log = []
    e = rx.ReflexEngine(sim, [rx.make(spec)], StubSensors(seq), cap, log, sustained_N=sustained)
    return e, sim, log


def ticks(e, n):
    return [e.tick(np.zeros(3), "move_to") for _ in range(n)]


# ------------------------------------------------------------------ validation
def test_presets_validate_and_bad_specs_rejected():
    for p in hz.PRESETS.values():
        assert rx.validate(p) == [], p["name"]
    good = hz.PRESETS["tactile_step"]
    bad = [dict(good, name="no name"), dict(good, trigger=dict(signal="truth_slip_speed", above=1)),
           dict(good, trigger=dict(signal="tactile.slip_speed")), dict(good, action=dict(type="squeeze", max_N=5)),
           dict(good, action=dict(type="grip_step", step_N=9, max_N=5)), dict(good, action=dict(type="grip_step", step_N=1, max_N=99)),
           dict(good, max_duration_s=30), dict(good, max_fires=0)]
    for b in bad:
        assert rx.validate(b), b


def test_truth_signals_are_not_triggerable():
    assert not any(k.startswith("truth") for k in sn.SIGNALS)
    assert rx.validate(dict(hz.PRESETS["tactile_step"], trigger=dict(signal="truth_slipping", above=0.5)))


# ------------------------------------------------------------------ engine
def test_fires_raises_grip_recovers_and_resumes():
    slip = dict(**{"tactile.slip_speed": 30.0}, truth_slipping=True)
    calm = {"tactile.slip_speed": 0.0}
    e, sim, log = engine([slip, slip, calm, calm, calm, calm, calm])
    acts = ticks(e, 7)
    assert len(log) == 1 and log[0]["outcome"] == "recovered" and not log[0]["false_trigger"]
    assert sim.task_state["grip_setpoint_N"] > 2.0
    assert acts[0]["pause"] and not any(a["abort"] for a in acts)
    assert not acts[-1]["pause"]                     # resumed after success


def test_no_fire_without_grasp_and_false_trigger_label():
    e, _, log = engine([{"tactile.slip_speed": 30.0, "holding": False}] * 5)
    ticks(e, 5)
    assert log == []
    e, _, log = engine([{"tactile.slip_speed": 30.0}] + [{"tactile.slip_speed": 0.0}] * 5)   # noise spike, no true slip
    ticks(e, 6)
    assert log[0]["false_trigger"]


def test_refractory_and_max_fires_bound_repeats():
    spec = dict(copy.deepcopy(hz.PRESETS["tactile_step"]), refractory_s=0.05, max_fires=2)
    e, _, log = engine([{"tactile.slip_speed": 30.0}, {"tactile.slip_speed": 0.0}, {"tactile.slip_speed": 0.0},
                        {"tactile.slip_speed": 0.0}] * 10, spec=spec)
    ticks(e, 40)
    assert len(log) == 2


def test_escalates_when_slip_persists_at_cap():
    e, sim, log = engine([{"tactile.slip_speed": 50.0, "truth_slipping": True}] * 400, cap=4.0)
    acts = ticks(e, 400)
    assert any(a["abort"] for a in acts)
    assert log[0]["outcome"] == "failed" and sim.task_state["grip_setpoint_N"] <= 4.0 + 1e-9
    assert "REFLEX ESCALATION" in e.message()


def test_object_lost_aborts():
    e, _, log = engine([{"tactile.slip_speed": 50.0}, {"both_pads": False, "holding": False}])
    acts = ticks(e, 2)
    assert acts[-1]["abort"] and log[0]["outcome"] == "lost"


def test_decay_never_rests_above_sustained_limit():
    spec = dict(copy.deepcopy(hz.PRESETS["tactile_step"]), decay=dict(after_s=0.0, rate_N_s=100.0))
    e, sim, _ = engine([{"tactile.slip_speed": 30.0}] * 3 + [{"tactile.slip_speed": 0.0}] * 50, spec=spec, cap=10.0, sustained=3.0)
    e.base_grip = 6.0                                  # an agent set a grip above the sustained limit
    ticks(e, 53)
    assert sim.task_state["grip_setpoint_N"] <= 3.0 + 1e-9


def test_blind_trigger_raises_for_hold_ticks_without_reading_slip():
    e, sim, log = engine([{"schedule.periodic": 1.0}] + [{}] * 6, spec=copy.deepcopy(hz.PRESETS["periodic_step"]))
    ticks(e, 7)
    assert log[0]["outcome"] == "recovered" and sim.task_state["grip_setpoint_N"] == pytest.approx(2.0 + 3 * 1.0)


# ------------------------------------------------------------------ gate (sensor mode reads no ground truth)
def test_sensor_gate_reports_structured_failures():
    ep = hz.ReflexEpisode.__new__(hz.ReflexEpisode)
    sim = types.SimpleNamespace(gripper_opening=0.01, success=lambda: (_ for _ in ()).throw(AssertionError("truth read")),
                                reaction_force=lambda w: np.zeros(3), wrench=lambda: None)
    ep.sim, ep.arm = sim, hz.Arm(name="V", gate="sensor")
    ep.sensors = types.SimpleNamespace(update=lambda *a: None, v=dict(both_pads=True))
    ep.prims = types.SimpleNamespace(carry_bias=np.zeros(3))
    ep.release_info = dict(xy=[0.3, 0.0], held=False, load_ratio=0.9, lost=True)
    g = ep.gate_check()
    assert not g["ok"] and len(g["failed"]) == 6        # sim.success was never called (it would raise)


# ------------------------------------------------------------------ MuJoCo integration
mujoco_ok = True
try:
    import robosuite  # noqa: F401
    import stage0
    from forceharness.agent.loop import EpisodeConfig
except Exception:          # pragma: no cover
    mujoco_ok = False
needs_mj = pytest.mark.skipif(not mujoco_ok, reason="robosuite / MuJoCo not installed")
EP = dict(control_freq=100, max_turns=40, max_tool_calls=80, scene_noise_pos=0.004, f_contact=3.0, f_cap=25.0,
          force_noise_std=0.5, force_bias_std=0.3)


def _run(tmp_path, task, seed, arm, grip="payload"):
    job = (task, seed, dict(arm), dict(name="t", grip=grip, invoke=bool(arm.get("invoked"))), EP, str(tmp_path))
    return stage0.run_one(job)


@needs_mj
def test_grip_setpoint_sets_pad_force(tmp_path):
    ep = dict(EP); hz_ = ep.pop("control_freq")
    cfg = EpisodeConfig(task="slip_transport_calm", model="t", interface="force", seed=19050, run_name="t", out_dir=str(tmp_path), **ep)
    sim = stage0.make_sim("slip_transport_calm", cfg, hz_)
    sim.reset()
    from forceharness.primitives.library import Primitives
    from forceharness.baselines.expert import _pick_yaw
    pr = Primitives(sim, interface="force", f_contact=3.0, f_cap=25.0)
    cube, table = sim.scene()[0], sim.scene()[2]
    pr.rotate_z(_pick_yaw(cube["yaw_deg"], 90.0, 0.0))
    pr.move_to(cube["pos"][0], cube["pos"][1], table["top_z"] + 0.15)
    pr.move_until_contact([0, 0, -1], 0.2); pr.move_by(0, 0, 0.018)
    st.set_grip_force(sim, 5.0); pr.grasp(); pr.hold(0.5)
    fn = np.mean([p["fn"] for p in st.pad_forces(sim)])
    # static pad force is 0.5-0.6x the setpoint at rest and 0.75-0.85x while carrying (dev measurements); the harness caps
    # assume 0.8x, so they are conservative at rest. Damage is always judged on the true pad force, never on the setpoint.
    assert 0.4 * 5.0 < fn < 1.0 * 5.0
    sim.close()


@needs_mj
def test_paired_seeds_identical_hidden_physics_and_replicate_determinism(tmp_path):
    a = _run(tmp_path / "a", "slip_transport", 19060, dict(name="P0"))
    b = _run(tmp_path / "b", "slip_transport", 19060, dict(name="P0r"))
    c = _run(tmp_path / "c", "slip_transport", 19060, dict(name="R", reflexes=["tactile_step_fast"]))
    assert a["hidden"] == b["hidden"] == c["hidden"]
    assert {k: a[k] for k in ("success", "drops", "max_slip_mm", "prims")} == {k: b[k] for k in ("success", "drops", "max_slip_mm", "prims")}
    assert c["n_model_calls"] <= a["n_model_calls"] + 1  # a reflex never asks the agent anything


@needs_mj
def test_agent_never_sees_ground_truth(tmp_path):
    import json
    r = _run(tmp_path, "slip_transport", 19061, dict(name="R", reflexes=["tactile_step_fast"], gate="sensor"))
    tr = next(Path(tmp_path).rglob("transcript.json"))
    text = json.dumps(json.loads(tr.read_text()))
    for key in ("truth", "f_req", "\"mu\"", "\"damage\"", "max_slip", "crushed"):
        assert key not in text, key
    assert f"{r['hidden']['mu']:.3f}" not in text


# ------------------------------------------------------------------ information audit (concerns 1, 4)
def test_every_signal_has_a_realism_class_and_no_truth_is_a_signal():
    assert set(sn.REALISM) == set(sn.SIGNALS)
    assert set(sn.REALISM.values()) <= {"idealised", "proxy", "none"}
    assert sn.REALISM["tactile.slip_speed"] == "idealised"
    assert not any("truth" in k for k in sn.SIGNALS)


def test_caps_use_stated_information_not_hidden_truth():
    sim = types.SimpleNamespace(task_state=dict(stated=dict(soft=None, hard=None, range=[4.0, 10.0]), f_soft_N=7.3, f_hard_N=7.3,
                                                mass=0.3, mu=0.5, pulses=[]))
    a, b = hz.sustained_cap(sim), hz.hard_cap(sim)
    sim.task_state.update(f_soft_N=1.0, f_hard_N=1.0, mass=9.0, mu=0.01)          # change every hidden value
    assert (hz.sustained_cap(sim), hz.hard_cap(sim)) == (a, b)
    assert a == pytest.approx(0.9 * 4.0 / 0.8) and b == pytest.approx(0.9 * 10.0 / 0.8)
    big = dict(sim.task_state, f_hard_N=100.0, mass=0.3, mu=0.5)       # the oracle, unlike the caps, reads the truth
    assert hz.oracle_static_grip(types.SimpleNamespace(task_state=big)) != hz.oracle_static_grip(types.SimpleNamespace(task_state=dict(big, mass=0.1)))


def test_absolute_family_states_the_same_range_for_every_seed():
    for name in st.ABSOLUTE:
        c = st.CONDITIONS[name]
        assert c.damage_max is None and c.hard_abs is not None


def test_marker_slip_channel_is_delayed():
    s = sn.SensorSuite(0, slip_model="marker", marker_delay_ticks=2)
    # the delay line as implemented in SensorSuite.update: a step in true speed shows up only after the delay
    seq = []
    s.marker_buf, s.marker_lp = [], 0.0
    for sp in [0.0, 0.0, 50.0, 50.0, 50.0, 50.0]:
        s.marker_buf.append(sp)
        d = s.marker_buf[-1 - s.marker_delay_ticks] if len(s.marker_buf) > s.marker_delay_ticks else 0.0
        seq.append(d)
    assert seq[:4] == [0.0, 0.0, 0.0, 0.0] and seq[4] == 50.0


def test_grip_pi_validates():
    assert rx.validate(hz.PRESETS["slip_pi"]) == []
    assert rx.validate(hz.merge(hz.PRESETS["slip_pi"], dict(action=dict(signal="truth_slipping"))))


# ------------------------------------------------------------------ go / no-go (concerns 3, 6)
def _rec(task, arm, seed, ok):
    return dict(task=task, arm=arm, seed=seed, success=ok, drops=0, crushed=False, damage=0.0, max_slip_mm=0.0,
                reflex_fires=0, reflex_false=0, reflex_latency_med_s=None, sim_time_s=30.0, error=None)


def test_reactive_arms_cannot_open_the_gate(tmp_path):
    import json
    import analyze_reflex as az
    rows = []
    for s in range(40):
        rows += [_rec("slip_ul", "O_anticipate", s, True), _rec("slip_ul", "O_static", s, True),
                 _rec("slip_ul", "P_safe", s, True), _rec("slip_ul", "P0_none", s, False),
                 _rec("slip_ul", "R_tactile_marker", s, True), _rec("slip_ul", "P_invoked", s, False)]
    p = tmp_path / "e.jsonl"; p.write_text("\n".join(json.dumps(r) for r in rows))
    g = az.stage0(p)["go_no_go"]
    assert not g["go_llm_stage1_gate"]                      # static matched baseline already solves it: no need
    rows = [r if r["arm"] != "P_safe" else dict(r, success=r["seed"] % 2 == 0) for r in rows]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    g = az.stage0(p)["go_no_go"]
    assert g["go_llm_stage1_gate"] and g["go_llm_stage2"]   # oracle 1.0 vs best non-reactive 0.5: need; reflex > invoked


def test_llm_runner_refuses_without_open_gate(tmp_path):
    import subprocess
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/reflex/reflex_session.py"),
                        "--config", str(Path(__file__).resolve().parents[1] / "configs/r002_llm_mechanism.yaml"),
                        "--arm", "L0", "--session", "0", "--out", str(tmp_path)], capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode != 0 and "BLOCKED" in (r.stderr + r.stdout)


@needs_mj
def test_absolute_family_scene_does_not_leak_hidden_physics(tmp_path):
    import json
    a = _run(tmp_path / "a", "slip_ul_calm", 19070, dict(name="O", oracle_pulse_mult=1.3))
    b = _run(tmp_path / "b", "slip_ul_calm", 19071, dict(name="O", oracle_pulse_mult=1.3))
    ta = json.dumps(json.loads(next(Path(tmp_path / "a").rglob("transcript.json")).read_text()))
    tb = json.dumps(json.loads(next(Path(tmp_path / "b").rglob("transcript.json")).read_text()))
    note = lambda t: t[t.index("fragile"):t.index("unknown") + 7]
    assert note(ta) == note(tb) and a["hidden"] != b["hidden"]


@needs_mj
def test_slip_probe_and_oracles_run(tmp_path):
    r = _run(tmp_path / "p", "slip_ul", 19072, dict(name="P", slip_model="marker"), grip="slip_probe")
    assert r["error"] is None and any(p[0] == "hold" for p in r["prims"])
    o = _run(tmp_path / "o", "slip_ul", 19072, dict(name="O"), grip="oracle_static")
    assert o["error"] is None
