"""#8 completion gate: rules on synthetic reports, the gated loop on FakeSim, and (with MuJoCo) the peg code facts."""
import json

import pytest
from forceharness.agent.llm import LLMResponse, ToolCall
from forceharness.agent.loop import EpisodeConfig
from forceharness.backends.fake import FakeSim
from forceharness.hiddenphys.tasks import get_task

import completion_gate as cg
import gate_session as gs
from session import Session

SCENE = [dict(name="hole", kind="target", pos=[0.10, 0.00, 0.840])]


def rep(prim, start_z, end_z, events=()):
    return dict(primitive=prim, start_pos=[0.1, 0.0, start_z], end_pos=[0.1, 0.0, end_z], events=list(events), termination="completed")


def contact(z):
    return dict(kind="contact_start", detail="reaction force mainly along +z", pos=[0.1, 0.0, z], t=0.0, force=4.0)


def test_rules_on_synthetic_attempts():
    surface = 0.900                                    # tool z when the peg tip touched the top face (peg bottom 0.86)
    good = [rep("move_until_contact", 0.95, surface, [contact(surface)]), rep("insert", surface, 0.878),
            rep("release", 0.878, 0.878), rep("move_by", 0.878, 0.94)]
    shallow = [rep("move_until_contact", 0.95, surface, [contact(surface)]), rep("release", 0.899, 0.899), rep("move_by", 0.899, 0.95)]
    no_retract = good[:3]
    assert cg.check("R_scene0", good, SCENE)["ok"]                       # peg bottom 0.838 <= hole z 0.840
    assert not cg.check("R_scene0", shallow, SCENE)["ok"]
    r = cg.check("R_scene0", no_retract, SCENE)
    assert not r["ok"] and any("moved up" in f for f in r["failed"])
    assert not cg.check("R_scene0", good[:2], SCENE)["ok"]               # never released
    assert cg.check("R_contact20", good, SCENE)["ok"] and not cg.check("R_contact20", shallow, SCENE)["ok"]


def test_gate_never_reads_truth():
    reps = [dict(r, truth={"task": {"depth_mm": 99}}) for r in
            [rep("move_until_contact", 0.95, 0.9, [contact(0.9)]), rep("release", 0.899, 0.899), rep("move_by", 0.899, 0.95)]]
    a = cg.check("R_scene0", reps, SCENE)
    b = cg.check("R_scene0", [{k: v for k, v in r.items() if k != "truth"} for r in reps], SCENE)
    assert a["ok"] == b["ok"] and a["failed"] == b["failed"]


def test_feedback_modes_differ_only_in_detail():
    res = cg.check("R_scene0", [rep("release", 0.9, 0.9)], SCENE)
    assert "REJECTED" in cg.feedback(res, False) and res["failed"][0] not in cg.feedback(res, False)
    assert res["failed"][0] in cg.feedback(res, True)


def test_scene_parsed_from_transcript():
    msgs = [{"role": "system", "text": "x"}, {"role": "user", "parts": [{"type": "text", "text": "TASK: t\n\nscene:\n" + json.dumps(SCENE) + "\nrobot state: ..."}]}]
    assert cg.scene_from_transcript(msgs) == SCENE


class Scripted:
    def __init__(self, turns):
        self.turns = list(turns)

    def decide(self, ctx):
        calls = [ToolCall(f"c{i}", n, a) for i, (n, a) in enumerate(self.turns.pop(0))]
        return LLMResponse(text="", tool_calls=calls, usage_in=100, usage_out=10, latency_s=0.0, cache_read=0)


def gated(tmp_path, cond, turns):
    sim = FakeSim(get_task("weight_sort"), seed=1, scene_noise_pos=0.002)
    cfg = EpisodeConfig(task="weight_sort", model="fake", fmt="phys2", vision=False, interface="force", seed=1, run_name="t",
                        out_dir=str(tmp_path), max_turns=10, max_tool_calls=80)
    ep = gs.GatedEpisode(sim, Scripted(turns), cfg, Session(cond=cond, notes="", lib={}, phase="heldout", k=0, n=5, seed=1), notes_max=50)
    return ep, ep.run()


def test_rejected_done_continues_then_forced_accept(tmp_path):
    done = [("done", {"success": True})]
    ep, rec = gated(tmp_path, "V2", [done] * 4)          # weight_sort has no hole: the rule always fails
    assert rec["stop_reason"] == "done" and rec["claimed_success"] is True
    f = gs.gate_fields(ep)
    assert f["gate_rejects"] == 3 and f["gate_forced_accept"] and rec["n_model_calls"] == 4
    texts = [p["text"] for m in ep.messages if m["role"] == "tool" for p in m["parts"]]
    assert sum("REJECTED" in t for t in texts) == 3 and "never released" in texts[0]


def test_failure_claims_and_ungated_conditions_are_untouched(tmp_path):
    ep, rec = gated(tmp_path, "V1", [[("done", {"success": False})]])
    assert rec["n_model_calls"] == 1 and gs.gate_fields(ep)["gate_rejects"] == 0
    ep, rec = gated(tmp_path, "A0", [[("done", {"success": True})]])
    assert rec["n_model_calls"] == 1 and rec["claimed_success"] is True


def test_oracle_condition_uses_the_task_check(tmp_path):
    ep, rec = gated(tmp_path, "VO", [[("done", {"success": True})]] * 4)
    assert all(g["failed"] == ["the task check failed"] for g in ep.gate_log)


def test_runner_blocks_without_replay_go(tmp_path):
    import subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts/forceharness/gate_session.py"), "--config", str(root / "configs/v001.yaml"),
                        "--cond", "V2", "--session", "0", "--out", str(tmp_path)], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode != 0 and "BLOCKED" in r.stderr + r.stdout


try:
    import robosuite  # noqa: F401
    HAVE_MJ = True
except Exception:   # pragma: no cover
    HAVE_MJ = False


@pytest.mark.skipif(not HAVE_MJ, reason="needs MuJoCo")
def test_peg_code_facts_on_a_scripted_success(tmp_path):
    """Seed 9000, ForceHarness expert: success, peg only about 11 mm below the scene's hole z at release (it falls in
    afterwards). R_scene0 accepts it; the task's own 20 mm threshold applied at release (R_scene20) and the
    contact-referenced rule (R_contact20) reject it."""
    import gate_scripted_episodes as g
    import replay_gate as rg
    g.one(("expert", "peg_in_hole_hard", 9000, 0, str(tmp_path)))
    rows = {r["rule"]: r for r in rg.score([tmp_path], "dev") if r["rule"]}
    assert rows["R_scene0"]["success"] and rows["R_scene0"]["verdict"] == "accepted_ok"
    assert rows["R_scene20"]["verdict"] == "false_reject" and rows["R_contact20"]["verdict"] == "false_reject"
