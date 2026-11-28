"""Offline tests of the Track A session code (FakeSim weight_sort, scripted model; no MuJoCo, no API)."""
import copy

from forceharness.agent.llm import LLMResponse, ToolCall
from forceharness.agent.loop import EpisodeConfig
from forceharness.backends.fake import FakeSim
from forceharness.hiddenphys.tasks import get_task

import routines as rt
from session import Session, SessionEpisode, review

DOWN = {"tool": "move_until_contact", "args": {"direction": [0, 0, -1], "max_dist": "$d", "f_threshold": 1.0}}   # FakeSim table reaction stays below the 2 N default
UP = {"tool": "move_by", "args": {"dx": 0, "dy": 0, "dz": 0.05}}
SPEC = dict(name="touch_and_back", purpose="touch the table, come back", params={"d": 0.3}, steps=[DOWN, UP],
            fail_if=[{"event": "force_cap"}], timeout_s=60)


class Scripted:
    """Returns the given responses in order (each a list of (tool, args))."""

    def __init__(self, turns):
        self.turns = list(turns)

    def decide(self, ctx):
        calls = [ToolCall(f"c{i}", n, a) for i, (n, a) in enumerate(self.turns.pop(0))]
        return LLMResponse(text="", tool_calls=calls, usage_in=100, usage_out=10, latency_s=0.0, cache_read=40)


def episode(tmp_path, cond="A1", phase="practice", turns=(), lib=None, max_tool_calls=80, seed=1):
    sim = FakeSim(get_task("weight_sort"), seed=seed, scene_noise_pos=0.002)
    cfg = EpisodeConfig(task="weight_sort", model="fake", fmt="phys2", vision=False, interface="force", seed=seed,
                        run_name="t", out_dir=str(tmp_path), max_turns=10, max_tool_calls=max_tool_calls)
    sess = Session(cond=cond, notes="", lib={} if lib is None else lib, phase=phase, k=0, n=5, seed=seed)
    return SessionEpisode(sim, Scripted(turns), cfg, sess, notes_max=50)


def test_validate_rejects_bad_specs():
    tools = ["move_by", "move_until_contact"]
    assert rt.validate(SPEC, tools) == []
    bad = [dict(SPEC, steps=[{"tool": "teleport"}]), dict(SPEC, timeout_s=500), dict(SPEC, params={}),
           dict(SPEC, fail_if=[{"event": "explode"}]), dict(SPEC, success_if=[{"gripper": "open"}]),
           dict(SPEC, steps=[UP] * (rt.MAX_STEPS + 1)), dict(SPEC, name="not a name")]
    for b in bad:
        assert rt.validate(b, tools), b


def test_tools_per_condition_and_phase(tmp_path):
    names = lambda ep: [t["name"] for t in ep.tools]
    assert {"define_routine", "run_routine"} & set(names(episode(tmp_path, cond="A0"))) == set()
    assert {"define_routine", "run_routine"} <= set(names(episode(tmp_path, cond="A1")))
    held = names(episode(tmp_path, cond="A1", phase="heldout"))
    assert "run_routine" in held and "define_routine" not in held and held[-1] == "done"


def test_routine_runs_steps_and_renders_like_direct_calls(tmp_path):
    ep = episode(tmp_path, turns=[[("define_routine", SPEC)], [("run_routine", {"name": "touch_and_back", "params": {"d": 0.4}})],
                                  [("done", {"success": False})]])
    rec = ep.run()
    assert rec["stop_reason"] == "done"
    assert [r.primitive for r in ep.reports] == ["move_until_contact", "move_by"]
    assert ep.reports[0].termination == "contact" and ep.reports[0].params["max_dist"] == 0.4
    assert ep.n_tool_calls == 3                      # define (1) + two executed steps; the run_routine call itself is free
    run = ep.sess.lib["touch_and_back"].runs[0]
    assert run["status"] == "completed" and run["steps"] == 2
    # the same two calls made directly on an identical sim render identically (no extra information in A1)
    direct = episode(tmp_path, cond="A0", seed=1)
    a = [p["text"] for p in direct.run_tool(ToolCall("x", "move_until_contact", {"direction": [0, 0, -1], "max_dist": 0.4, "f_threshold": 1.0}))]
    tool_msg = [m for m in ep.messages if m["role"] == "tool" and m["name"] == "run_routine"][0]
    b = [p["text"] for p in tool_msg["parts"]]
    assert b[1:1 + len(a)] == a
    assert all("truth" not in t for t in b)


def test_applies_if_false_moves_nothing(tmp_path):
    lib = {"r": rt.make(dict(SPEC, applies_if=[{"gripper": "closed"}]), {})}
    ep = episode(tmp_path, lib=lib)
    p0 = ep.sim.eef_pos.copy()
    out = ep.run_routine({"name": "r"})
    assert "not_applicable" in out[0]["text"] and ep.reports == [] and (ep.sim.eef_pos == p0).all()


def test_success_and_fail_conditions_stop_early(tmp_path):
    lib = {"s": rt.make(dict(SPEC, success_if=[{"termination": ["contact"]}]), {}),
           "f": rt.make(dict(SPEC, name="f", fail_if=[{"progress": [0, 0, -1], "min": 0.01}]), {})}
    ep = episode(tmp_path, lib=lib)
    assert ep.run_routine({"name": "s"})[-1]["text"].startswith("routine s -> success after 1 of 2")
    ep = episode(tmp_path, lib=copy.deepcopy(lib))
    assert "failed (fail_if 0 held at step 0)" in ep.run_routine({"name": "f"})[-1]["text"]


def test_action_budget_counts_routine_steps(tmp_path):
    ep = episode(tmp_path, lib={"r": rt.make(SPEC, {})}, max_tool_calls=1)
    out = ep.run_routine({"name": "r"})
    assert "action_budget after 1 of 2" in out[-1]["text"] and len(ep.reports) == 1


def test_review_updates_notes_and_routines(tmp_path):
    ep = episode(tmp_path, turns=[[("write_notes", {"text": "x" * 80}), ("define_routine", SPEC)], [("end_review", {})]])
    ep.messages = [{"role": "system", "text": "s"}]
    u = review(ep, {"stop_reason": "done", "success": False}, turns=3)
    assert ep.sess.notes == "x" * 50 and "touch_and_back" in ep.sess.lib and u["calls"] == 2 and u["tcache"] == 80
    ep0 = episode(tmp_path, cond="A0", turns=[[("define_routine", SPEC)], [("end_review", {})]])
    ep0.messages = [{"role": "system", "text": "s"}]
    review(ep0, {"stop_reason": "done", "success": True}, turns=3)
    assert ep0.sess.lib == {}
    assert "not available" in [m for m in ep0.messages if m["role"] == "tool"][0]["parts"][0]["text"]


def _fake_sessions(tok_a1, ho_a1, runs_a1=2):
    import pandas as pd
    rows = []
    for s in range(3):
        for c, tok, ho in (("A0", 1000, 4), ("A1", tok_a1, ho_a1[s])):
            for k in range(5):
                rows.append(dict(session=s, cond=c, phase="practice", k=k, tokens_in=tok / 5, tokens_out=10, tokens_cached=0,
                                 model_calls=3, prims=8, wall_s=60, sim_s=30, reset_s=2, cost_usd=0.01, success=k > 2,
                                 claimed=True, routine_defs=0, routine_def_errors=0, routine_runs=0, stop_reason="done", error=None))
            for k in range(5):
                rows.append(dict(rows[-1], phase="heldout", k=k, success=k < ho, routine_runs=runs_a1 if c == "A1" else 0))
    return pd.DataFrame(rows)


def test_decision_rule_known_answers():
    from analyze_a001 import decide, per_session
    d = decide(per_session(_fake_sessions(700, [4, 4, 3])))
    assert d["verdict"] == "supports" and d["token_reduction"] == [0.3, 0.3, 0.3] and d["a1_used_routines_heldout"]
    assert decide(per_session(_fake_sessions(700, [2, 2, 4])))["verdict"] == "contradicts"
    assert decide(per_session(_fake_sessions(1100, [4, 4, 4])))["verdict"] == "contradicts"   # never cheaper
    assert decide(per_session(_fake_sessions(900, [4, 4, 4])))["verdict"] == "inconclusive"   # 10% < 25%
    assert not decide(per_session(_fake_sessions(700, [4, 4, 4], runs_a1=0)))["a1_used_routines_heldout"]


# ----------------------------------------------------------------------------- Track B (evidence.py, condition B1)
def _rep(prim, end_z, events=(), truth=None):
    from forceharness.primitives.report import ContactEvent, ContactReport
    evs = [ContactEvent(t=t, kind=k, force=4.0, detail=d, pos=p) for t, k, d, p in events]
    return ContactReport(primitive=prim, params={}, termination="x", t_start=0, t_end=1, start_pos=[0, 0, 1], end_pos=[0, 0, end_z],
                         commanded_disp=[0, 0, 0], actual_disp=[0, 0, 0], events=evs, wrench_rows=[], final_wrench=[0] * 6,
                         peak_force=4.0, peak_torque=0.0, mean_force_in_contact=0.0, n_steps=1, truth=truth or {})


DOWN_EV = (0.4, "contact_start", "reaction force mainly along +z (|F|=4.7 N)", [0, 0, 0.900])


def test_surface_line_cases():
    import evidence as ev
    assert ev.surface_line([_rep("move_to", 0.95)]) == "surface reference: no downward contact measured yet in this attempt"
    below = ev.surface_line([_rep("search", 0.892, [DOWN_EV])])
    assert "8 mm below" in below and "this primitive" in below
    above = ev.surface_line([_rep("search", 0.892, [DOWN_EV]), _rep("move_to", 0.949), _rep("insert", 0.917)])
    assert "17 mm ABOVE" in above and "search, 2 primitives ago" in above
    # the highest downward contact is the reference (a later, lower contact such as a jam does not replace it); side
    # contacts and events without a position are ignored; the reference records which primitive measured it
    lower = (0.1, "contact_start", "reaction force mainly along +z (|F|=3.1 N)", [0, 0, 0.880])
    side = (0.2, "contact_start", "reaction force mainly along -x (|F|=5 N)", [0, 0, 0.950])
    nopos = (0.3, "contact_start", "reaction force mainly along +z", None)
    s = ev.surface_line([_rep("search", 0.89, [DOWN_EV]), _rep("insert", 0.87, [lower, side, nopos])])
    assert "tool z 0.900" in s and "30 mm below" in s and "search, 1 primitive ago" in s
    assert len(above) < 140


def test_surface_line_ignores_truth():
    import evidence as ev
    a = ev.surface_line([_rep("search", 0.89, [DOWN_EV], truth={"hole_xy": [0.1, 0.2]})])
    b = ev.surface_line([_rep("search", 0.89, [DOWN_EV], truth={"hole_xy": [0.9, -0.5]})])
    assert a == b and "hole" not in a


def test_b1_adds_one_line_and_a0_is_unchanged(tmp_path):
    call = ToolCall("x", "move_until_contact", {"direction": [0, 0, -1], "max_dist": 0.4, "f_threshold": 1.0})
    a0 = [p["text"] for p in episode(tmp_path, cond="A0").run_tool(call)]
    b1 = [p["text"] for p in episode(tmp_path, cond="B1").run_tool(call)]
    plain = episode(tmp_path, cond="A0")
    base = [p["text"] for p in super(SessionEpisode, plain).run_tool(call)]      # ForceHarness's own rendering
    assert a0 == base
    assert len(b1) == len(a0) + 1 and b1[:-2] == a0[:-1] and b1[-1] == a0[-1] and b1[-2].startswith("surface reference:")


def _ps(rows):
    import pandas as pd
    cols = ["session", "cond", "false_claims", "heldout_success", "practice_tokens_in", "practice_prims", "routine_defs",
            "heldout_routine_runs"]
    return pd.DataFrame(rows, columns=cols)


def test_b_rule_known_answers():
    from analyze_ab import b_rule
    base = [(s, "A0", 3, 4, 1000, 40, 0, 0) for s in (1, 2, 3)]
    sup = _ps(base + [(1, "B1", 1, 4, 1000, 40, 0, 0), (2, "B1", 2, 4, 1000, 40, 0, 0), (3, "B1", 3, 3, 1000, 40, 0, 0)])
    assert b_rule(sup, 2, 3)["verdict"] == "supports" and b_rule(sup, 2, 3)["fewer_total"] == 3
    same = _ps(base + [(s, "B1", 3, 4, 1000, 40, 0, 0) for s in (1, 2, 3)])
    assert b_rule(same, 2, 3)["verdict"] == "contradicts"
    worse_ho = _ps(base + [(1, "B1", 0, 2, 1000, 40, 0, 0), (2, "B1", 0, 2, 1000, 40, 0, 0), (3, "B1", 0, 4, 1000, 40, 0, 0)])
    assert b_rule(worse_ho, 2, 3)["verdict"] == "contradicts"
    small = _ps(base + [(1, "B1", 2, 4, 1000, 40, 0, 0), (2, "B1", 3, 4, 1000, 40, 0, 0), (3, "B1", 3, 4, 1000, 40, 0, 0)])
    assert b_rule(small, 2, 3)["verdict"] == "inconclusive"


def test_a_rule_bucket_known_answers():
    from analyze_ab import a_rule_bucket, sign_test
    base = [(s, "A0", 0, 4, 1000, 40, 0, 0) for s in (0, 1)]
    sup = _ps(base + [(s, "A1", 0, 4, 700, 40, 2, 3) for s in (0, 1)])
    r = a_rule_bucket(sup)
    assert r["verdict"] == "supports" and r["a1_routine_defs"] == 4 and r["a1_heldout_routine_runs"] == 6
    assert a_rule_bucket(_ps(base + [(0, "A1", 0, 4, 700, 40, 0, 0), (1, "A1", 0, 4, 900, 40, 0, 0)]))["verdict"] == "inconclusive"
    assert a_rule_bucket(_ps(base + [(s, "A1", 0, 4, 1200, 45, 0, 0) for s in (0, 1)]))["verdict"] == "contradicts"
    assert a_rule_bucket(_ps(base + [(s, "A1", 0, 2, 700, 30, 0, 0) for s in (0, 1)]))["verdict"] == "contradicts"
    st = sign_test([3, 1, 0, -1, 2])
    assert (st["favourable"], st["unfavourable"], st["ties"]) == (3, 1, 1) and 0 < st["p_two_sided"] <= 1


def test_depth_before_release_reads_session_layout(tmp_path):
    """Layout written by session.py: <cond>_sessions<s>/transcripts/<phase><k>/transcripts/<episode_id>/."""
    import json as js
    from analyze_ab import depth_before_release
    d = tmp_path / "B1_sessions2" / "transcripts" / "heldout3" / "transcripts" / "ep"
    d.mkdir(parents=True)
    reps = [{"primitive": "insert", "truth": {"task": {"depth_mm": 9.5}}}, {"primitive": "release", "truth": {"task": {"depth_mm": 40.0}}}]
    (d / "reports.json").write_text(js.dumps(reps))
    (d / "record.json").write_text(js.dumps({"seed": 9123}))
    df = depth_before_release(tmp_path)
    assert df.to_dict("records") == [dict(cond="B1", session=2, seed=9123, depth_mm=9.5)]


def test_review_answers_malformed_write_notes(tmp_path):
    """door_latch B1 session 0 crashed with KeyError: 'text' when the model called write_notes without text."""
    ep = episode(tmp_path, cond="B1", turns=[[("write_notes", {"note": "x"})], [("write_notes", {"text": "ok"}), ("end_review", {})]])
    ep.messages = [{"role": "system", "text": "s"}]
    review(ep, {"stop_reason": "done", "success": False}, turns=3)
    tool = [m["parts"][0]["text"] for m in ep.messages if m["role"] == "tool"]
    assert tool[0].startswith("tool error: write_notes needs a text argument") and ep.sess.notes == "ok"


# ----------------------------------------------------------------------------- A-003 conditions
def test_a1s_judges_success_after_the_last_step(tmp_path):
    spec = dict(SPEC, name="s", success_if=[{"termination": ["contact"]}])
    a1 = episode(tmp_path, cond="A1", lib={"s": rt.make(spec, {})})
    assert a1.run_routine({"name": "s"})[-1]["text"].startswith("routine s -> success after 1 of 2")
    a1s = episode(tmp_path, cond="A1s", lib={"s": rt.make(spec, {})})
    out = a1s.run_routine({"name": "s"})[-1]["text"]
    assert "after 2 of 2" in out and "success_if did not hold after the last step" in out
    last = episode(tmp_path, cond="A1s", lib={"s": rt.make(dict(spec, success_if=[{"termination": ["completed"]}]), {})})
    assert last.run_routine({"name": "s"})[-1]["text"].startswith("routine s -> success after 2 of 2")
    fail = episode(tmp_path, cond="A1s", lib={"f": rt.make(dict(SPEC, name="f", fail_if=[{"progress": [0, 0, -1], "min": 0.01}]), {})})
    assert "failed (fail_if 0 held at step 0)" in fail.run_routine({"name": "f"})[-1]["text"]   # failures still stop early


def test_a0r_matches_a0_and_a1s_describes_its_rule(tmp_path):
    a0, a0r = episode(tmp_path, cond="A0"), episode(tmp_path, cond="A0r")
    assert a0r.system_prompt() == a0.system_prompt() and [t["name"] for t in a0r.tools] == [t["name"] for t in a0.tools]
    desc = {t["name"]: t["description"] for t in episode(tmp_path, cond="A1s").tools}["define_routine"]
    assert "after the last step it succeeds if all success_if hold" in desc and desc != rt.DEFINE_SCHEMA["description"]


def _ps3(tok_a0r, tok_a1s, ho_a1s, runs):
    rows = []
    for s in range(4):
        for c, t, ho, rr in (("A0", 1000, 4, 0), ("A0r", tok_a0r, 4, 0), ("A1s", tok_a1s, ho_a1s, runs)):
            rows.append((s, c, 0, ho, t, 40, 1, rr))
    p = _ps(rows)
    p["heldout_tokens_in"] = 100
    return p


def test_a003_rule_known_answers():
    from analyze_a003 import decide
    assert decide(_ps3(1050, 600, 4, 2))["verdict"] == "supports"           # 40% saving, arm spread 5%, routines used
    assert decide(_ps3(1500, 600, 4, 2))["verdict"] == "inconclusive"       # saving smaller than the arm spread (50%)
    assert decide(_ps3(1050, 600, 4, 0))["verdict"] == "inconclusive"       # cheaper but routines never ran in test
    assert decide(_ps3(1050, 1100, 4, 2))["verdict"] == "contradicts"       # not cheaper
    assert decide(_ps3(1050, 600, 2, 2))["verdict"] == "contradicts"        # test success 2 lower
    d = decide(_ps3(1050, 600, 4, 2))
    assert d["arm_spread"] == [0.05] * 4 and d["saving_vs_A0"] == [0.4] * 4


def _ps5(fc_a0r, fc_b1, ho_b1):
    rows = []
    for s in range(4):
        for c, fc, ho in (("A0", 4, 3), ("A0r", fc_a0r, 3), ("A1s", 4, 3), ("B1", fc_b1, ho_b1)):
            rows.append((s, c, fc, ho, 1000, 40, 1, 1))
    return _ps(rows)


def test_a005_b_rule_known_answers():
    from analyze_a005 import b_decide
    assert b_decide(_ps5(4, 1, 3))["verdict"] == "supports"         # 3 fewer false claims, no arm spread
    assert b_decide(_ps5(1, 1, 3))["verdict"] == "inconclusive"     # gain equals the no-treatment spread
    assert b_decide(_ps5(4, 4, 3))["verdict"] == "contradicts"      # no fewer false claims
    assert b_decide(_ps5(4, 1, 1))["verdict"] == "contradicts"      # held-out success 2 lower
    assert b_decide(_ps5(4, 1, 3))["false_claim_gain"] == [3] * 4


def _ps6(ho_a1s, ho_a0=(2,) * 6, ho_a0r=(2,) * 6):
    rows = []
    for s in range(6):
        for c, ho in (("A0", ho_a0[s]), ("A0r", ho_a0r[s]), ("A1s", ho_a1s[s])):
            rows.append((s, c, 1, ho, 1000, 40, 1, 1))
    p = _ps(rows)
    p["heldout_tokens_in"] = [100 if c == "A1s" else 200 for c in p.cond]
    return p


def test_a006_rule_known_answers():
    from analyze_a006 import decide, signed_rank_p
    assert decide(_ps6((3,) * 6))["verdict"] == "supports"                    # +1 in every session
    assert decide(_ps6((3, 3, 3, 3, 3, 2)))["verdict"] == "inconclusive"      # 5 of 6 positive but mean 0.83 < 1
    assert decide(_ps6((4, 4, 3, 3, 3, 2)))["verdict"] == "supports"          # 5 of 6 positive, mean 1.17
    assert decide(_ps6((4, 4, 4, 2, 2, 2)))["verdict"] == "inconclusive"      # mean 1 but only 3 sessions positive
    assert decide(_ps6((2,) * 6))["verdict"] == "contradicts"                 # no difference
    assert decide(_ps6((2,) * 6, ho_a0=(1,) * 6, ho_a0r=(3,) * 6))["verdict"] == "contradicts"   # equals the arms' mean
    assert abs(signed_rank_p([1, 1, 1, 1, 1, 1]) - 1 / 64) < 1e-12 and signed_rank_p([-1, -1]) == 1.0
    assert decide(_ps6((3,) * 6))["heldout_tokens_below_both"] == 6


def _ps7(a1s, a0=(2, 2), a0r=(2, 2)):
    return _ps([(s, c, 1, ho[s], 1000, 40, 1, 1) for s in (0, 1) for c, ho in (("A0", a0), ("A0r", a0r), ("A1s", a1s))])


def test_a007_screen_known_answers():
    from analyze_a007 import screen
    assert screen(_ps7((4, 4)))["verdict"] == "candidate"                     # +2 in both sessions
    assert screen(_ps7((5, 3)))["verdict"] == "no large effect seen"          # +3 and +1
    assert screen(_ps7((4, 4), a0=(4, 0), a0r=(2, 2)))["verdict"] == "no large effect seen"   # d 1 and 3
    assert screen(_ps7((5, 5), a0=(5, 5), a0r=(5, 5)))["verdict"] == "uninformative (ceiling)"
    assert screen(_ps7((4, 4)))["d"] == [2.0, 2.0]


def _ps8(a1s_tok, a1s_ho=5):
    rows = [(s, c, 0, a1s_ho if c == "A1s" else 5, 1000, 40, 1, 1) for s in (0, 1, 2) for c in ("A0", "A0r", "A1s")]
    out = []
    for t in ("stack_gentle", "wipe_hard"):
        p = _ps(rows)
        p["task"] = t
        p["heldout_tokens_in"] = [a1s_tok[s] if c == "A1s" else 1000 for s, c in zip(p.session, p.cond)]
        out.append(p)
    import pandas as pd
    return pd.concat(out)


def test_a008_rule_known_answers():
    from analyze_a008 import decide
    assert decide(_ps8((600, 600, 600)))["verdict"] == "supports"               # 40% saving, below both in 6 of 6
    assert decide(_ps8((900, 900, 900)))["verdict"] == "inconclusive"           # below both but only 10% saving
    assert decide(_ps8((600, 600, 1100)))["verdict"] == "inconclusive"          # below both in 4 of 6
    assert decide(_ps8((1100, 1100, 600)))["verdict"] == "contradicts"          # below both in 2 of 6
    assert decide(_ps8((600, 600, 600), a1s_ho=3))["verdict"] == "inconclusive" # cheaper but 2 fewer successes
    assert decide(_ps8((600, 600, 600)))["n_sessions"] == 6
