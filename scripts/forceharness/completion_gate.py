"""#8: a harness-side completion check that done(success=true) must pass on peg_in_hole_hard(_ood).

Sensor-grounded: every quantity comes from what the agent was shown (ContactReports: events, start/end positions,
terminations; the scene JSON: hole position, which ForceHarness noises in x and y but not z; the scene's stated
4 cm from tool centre point to peg bottom). ``ContactReport.truth`` and the simulator are never read here. The oracle
verifier (``oracle``) is a separate, labelled ceiling that reads the simulator's own task check.

Facts that shaped the rules (docs/agent/PEG_GATE.md, checked on scripted episodes):
  * success is decided after release: a peg released above the opening falls in, so the check is about the
    state at release, plus release-and-retract;
  * ForceHarness's hole_top() (scene z and success check) is hole_height/2 = 2 cm below the block's real top surface
    (custom_envs.py hole_top / hole_top_true), so "2 cm below the contacted surface" and "2 cm below the scene's hole
    z" are different criteria;
  * the first downward contact can already be inside the hole, so a contact-referenced depth can read 0 on a true
    success (the rule proposed in #8's comment, R_contact20, is kept as a candidate so the replay can show this).

Candidate rules are fixed here BEFORE any replay on agent logs; replay_gate.py scores all of them on a development
split of the archive, one is chosen there, and only that one is confirmed on the held-out split (PEG_GATE.md).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

PEG_TOOL_OFFSET = 0.04     # stated in the scene: "its bottom end is about 4 cm below the tool centre point"
RETRACT_MIN = 0.02         # the task says "release and move up": at least 2 cm up after the last release
RELEASE_PRIMS = ("release",)


def scene_from_transcript(messages: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """The scene JSON the agent saw in the first user message (ForceHarness Episode.run intro)."""
    for m in messages:
        if m.get("role") != "user":
            continue
        for p in m.get("parts", []):
            t = p.get("text", "")
            k = t.find("scene:\n")
            if k >= 0:
                line = t[k + 7:].split("\n", 1)[0]
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    return None
    return None


def _get(rep, key):
    return rep[key] if isinstance(rep, dict) else getattr(rep, key)


def facts(reports: List[Any], scene: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Sensor-only measurements at the moment done is called. reports: ContactReport objects or their dicts."""
    hole = next((o for o in scene or [] if o.get("name") == "hole"), None)
    rel = [i for i, r in enumerate(reports) if _get(r, "primitive") in RELEASE_PRIMS]
    out: Dict[str, Any] = dict(n_reports=len(reports), released=bool(rel), hole_z=(hole["pos"][2] if hole else None))
    # highest downward contact (tool z) before the last release: the B1 / #8-comment reference
    top = None
    upto = rel[-1] if rel else len(reports)
    for r in reports[:upto + 1]:
        for e in _get(r, "events"):
            e = e if isinstance(e, dict) else e.__dict__
            if e["kind"] == "contact_start" and "+z" in e.get("detail", "") and e.get("pos") is not None:
                top = e["pos"][2] if top is None else max(top, e["pos"][2])
    out["top_contact_tool_z"] = top
    if rel:
        r = reports[rel[-1]]
        z_rel = float(_get(r, "start_pos")[2])
        out["tool_z_at_release"] = z_rel
        out["peg_bottom_at_release"] = z_rel - PEG_TOOL_OFFSET
        later = reports[rel[-1] + 1:]
        out["retract_m"] = (max(float(_get(x, "end_pos")[2]) for x in later) - float(_get(r, "end_pos")[2])) if later else 0.0
        out["regrasped_after_release"] = any(_get(x, "primitive") == "grasp" for x in later)
        out["depth_below_contact_m"] = (top - z_rel) if top is not None else None
        out["depth_below_scene_hole_m"] = (out["hole_z"] - out["peg_bottom_at_release"]) if out["hole_z"] is not None else None
        # the real top surface as measured: the peg tip touched it at (top contact tool z - offset)
        out["depth_below_surface_m"] = ((top - PEG_TOOL_OFFSET) - out["peg_bottom_at_release"]) if top is not None else None
    return out


def _depth_rule(key: str, need_m: float):
    def rule(f):
        fails = []
        if not f["released"]:
            return ["the peg was never released"]
        d = f.get(key)
        if d is None:
            fails.append("no reference for the insertion depth was measured (no downward contact)" if "contact" in key or "surface" in key
                         else "no hole height in the scene")
        elif d < need_m:
            fails.append(f"{_DESC[key]} was {d * 1000:.0f} mm at release; {need_m * 1000:.0f} mm needed")
        if f.get("retract_m", 0.0) < RETRACT_MIN:
            fails.append(f"the gripper moved up {f.get('retract_m', 0.0) * 1000:.0f} mm after the release; at least {RETRACT_MIN * 1000:.0f} mm needed")
        if f.get("regrasped_after_release"):
            fails.append("the gripper closed again after the release")
        return fails
    return rule


_DESC = {"depth_below_contact_m": "the tool's descent below the highest surface it touched from above",
         "depth_below_scene_hole_m": "the peg bottom's depth below the scene's hole height",
         "depth_below_surface_m": "the peg bottom's depth below the measured top surface"}

# Pre-specified candidates (do not add or tune after looking at agent logs; PEG_GATE.md).
RULES = {
    "R_contact20": _depth_rule("depth_below_contact_m", 0.020),        # #8 comment's proposal
    "R_surface10": _depth_rule("depth_below_surface_m", 0.010),        # peg tip inside the real opening by 1 cm
    "R_surface20": _depth_rule("depth_below_surface_m", 0.020),
    "R_scene0": _depth_rule("depth_below_scene_hole_m", 0.000),        # peg bottom at or below the scene's hole z
    "R_scene20": _depth_rule("depth_below_scene_hole_m", 0.020),       # the task check's own threshold, from the scene
    "R_release_only": _depth_rule("depth_below_scene_hole_m", -1.0),   # released and retracted, any depth (a weak control)
}


def check(rule: str, reports, scene) -> Dict[str, Any]:
    f = facts(reports, scene)
    fails = RULES[rule](f)
    return dict(ok=not fails, failed=fails, facts=f, rule=rule)


def feedback(result: Dict[str, Any], structured: bool) -> str:
    """V1 (structured=False): the verdict only (2402.08115: a sound verifier's verdict keeps most of the gain).
    V2 (structured=True): the failed checks with their measured values and what would pass."""
    if not structured:
        return "done REJECTED by the external completion check. The attempt continues; call done again when the task is complete."
    return ("done REJECTED by the external completion check: " + "; ".join(result["failed"]) +
            ". The attempt continues: fix this and call done again, or call done with success=false.")


def oracle(sim) -> Dict[str, Any]:
    """PRIVILEGED ceiling: the simulator's own task check. Never part of the proposed method."""
    ok = bool(sim.success())
    return dict(ok=ok, failed=[] if ok else ["the task check failed"], rule="oracle")


def oracle_feedback(result) -> str:
    return "done REJECTED by the (privileged) task check. The attempt continues; call done again when the task is complete."
