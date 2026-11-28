"""Agent-defined contact-response routines (Track A, condition A1).

A routine is a bounded sequence of existing primitives that the harness runs without an LLM call per step. Its
applicability, success and failure conditions are typed checks on ContactReport fields, evaluated by the harness:

  {"termination": ["dropped", "stuck"]}      report.termination is one of these
  {"event": "stall"}                          report has an event of this kind
  {"progress": [0, 0, -1], "min": 0.01}       actual displacement along the direction >= min (m)
  {"peak_force_above": 10.0}                  report.peak_force > value (N)
  {"peak_force_below": 10.0}                  report.peak_force < value (N)
  {"gripper": "closed"}                       (applies_if only) gripper command state

applies_if is checked on the episode's last report before the routine moves; success_if (all must hold) and fail_if
(any) are checked on each step's report; timeout_s bounds the routine's simulated time.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

import numpy as np

MAX_STEPS = 8
MAX_TIMEOUT_S = 120.0
COND_KEYS = {"termination", "event", "progress", "peak_force_above", "peak_force_below", "gripper"}
EVENT_KINDS = {"contact_start", "contact_end", "force_cap", "torque_cap", "stall", "slip", "resistance_drop",
               "target_reached", "timeout"}

DEFINE_SCHEMA = dict(
    name="define_routine",
    description=(
        "Define (or replace) a routine: a bounded sequence of your primitives that the harness runs for you, checking "
        "conditions on each step's contact result, without asking you between steps. Routines persist for the rest of "
        "this session. Conditions are objects with one key: termination (list of termination strings), event (event "
        "kind), progress (direction vector, with min in metres of actual motion along it), peak_force_above / "
        "peak_force_below (N), and, in applies_if only, gripper ('open' or 'closed'). applies_if is checked on your last "
        "primitive result before anything moves; after every step the routine fails if any fail_if holds and succeeds "
        "as soon as all success_if hold. Argument values may be '$name' to use a routine parameter."),
    parameters={"type": "object", "properties": {
        "name": {"type": "string"},
        "purpose": {"type": "string"},
        "params": {"type": "object", "description": "parameter name -> default number"},
        "applies_if": {"type": "array", "items": {"type": "object"}},
        "steps": {"type": "array", "items": {"type": "object", "properties": {
            "tool": {"type": "string"}, "args": {"type": "object"}}, "required": ["tool"]}},
        "success_if": {"type": "array", "items": {"type": "object"}},
        "fail_if": {"type": "array", "items": {"type": "object"}},
        "timeout_s": {"type": "number", "description": f"simulated seconds, at most {MAX_TIMEOUT_S:g}"}},
        "required": ["name", "steps", "timeout_s"]},
)
# A-003 variant: success is judged once, after the last step (the only A-001 routine stopped after its first step
# because its success_if already held there); fail_if is still checked after every step.
_EVERY = "after every step the routine fails if any fail_if holds and succeeds as soon as all success_if hold."
assert _EVERY in DEFINE_SCHEMA["description"]
DEFINE_SCHEMA_LAST = dict(DEFINE_SCHEMA, description=DEFINE_SCHEMA["description"].replace(
    _EVERY, "after every step the routine fails if any fail_if holds; after the last step it succeeds if all success_if hold."))
RUN_SCHEMA = dict(
    name="run_routine",
    description="Run a routine you defined, optionally overriding its parameters. Returns each step's result and why it stopped.",
    parameters={"type": "object", "properties": {"name": {"type": "string"}, "params": {"type": "object"}},
                "required": ["name"]},
)


@dataclasses.dataclass
class Routine:
    name: str
    purpose: str
    params: Dict[str, float]
    applies_if: List[Dict[str, Any]]
    steps: List[Dict[str, Any]]
    success_if: List[Dict[str, Any]]
    fail_if: List[Dict[str, Any]]
    timeout_s: float
    provenance: Dict[str, Any]                      # where it was defined (attempt, seed, phase, turn)
    runs: List[Dict[str, Any]] = dataclasses.field(default_factory=list)   # every run: attempt, seed, status, steps, sim time

    def listing(self) -> str:
        ok = sum(r["status"] == "success" for r in self.runs)
        return (f"- {self.name}({', '.join(f'{k}={v:g}' for k, v in self.params.items())}): {self.purpose} "
                f"[{len(self.steps)} steps, timeout {self.timeout_s:g} s; runs {len(self.runs)}, succeeded {ok}]")


def _check_cond(c: Dict[str, Any], before: bool) -> Optional[str]:
    if not isinstance(c, dict) or len(set(c) & COND_KEYS) != 1:
        return f"condition {c!r} must have exactly one of {sorted(COND_KEYS)}"
    k = next(iter(set(c) & COND_KEYS))
    v = c[k]
    if k == "gripper" and (not before or v not in ("open", "closed")):
        return "gripper condition is only allowed in applies_if, with value 'open' or 'closed'"
    if k == "termination" and not (isinstance(v, list) and v and all(isinstance(s, str) for s in v)):
        return "termination needs a non-empty list of strings"
    if k == "event" and v not in EVENT_KINDS:
        return f"event must be one of {sorted(EVENT_KINDS)}"
    if k == "progress" and not (isinstance(v, list) and len(v) == 3 and isinstance(c.get("min"), (int, float))):
        return "progress needs a 3-vector and a numeric min"
    if k in ("peak_force_above", "peak_force_below") and not isinstance(v, (int, float)):
        return f"{k} needs a number"
    return None


def validate(spec: Dict[str, Any], tool_names: List[str]) -> List[str]:
    """Static checks at define time. Returns a list of errors (empty when valid)."""
    errs = []
    if not str(spec.get("name", "")).isidentifier():
        errs.append("name must be an identifier")
    steps = spec.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        errs.append(f"steps must be a list of 1..{MAX_STEPS} steps")
        steps = []
    params = spec.get("params") or {}
    if not isinstance(params, dict) or not all(isinstance(v, (int, float)) for v in params.values()):
        errs.append("params must map names to numbers")
        params = {}
    for i, s in enumerate(steps):
        if not isinstance(s, dict) or s.get("tool") not in tool_names:
            errs.append(f"step {i}: tool must be one of {tool_names}")
            continue
        for a, v in (s.get("args") or {}).items():
            if isinstance(v, str) and v.startswith("$") and v[1:] not in params:
                errs.append(f"step {i}: argument {a} uses unknown parameter {v}")
    t = spec.get("timeout_s")
    if not isinstance(t, (int, float)) or not 0 < t <= MAX_TIMEOUT_S:
        errs.append(f"timeout_s must be in (0, {MAX_TIMEOUT_S:g}]")
    for key, before in (("applies_if", True), ("success_if", False), ("fail_if", False)):
        for c in spec.get(key) or []:
            e = _check_cond(c, before)
            if e:
                errs.append(f"{key}: {e}")
    return errs


def make(spec: Dict[str, Any], provenance: Dict[str, Any]) -> Routine:
    return Routine(name=spec["name"], purpose=str(spec.get("purpose", "")), params=dict(spec.get("params") or {}),
                   applies_if=list(spec.get("applies_if") or []), steps=list(spec["steps"]),
                   success_if=list(spec.get("success_if") or []), fail_if=list(spec.get("fail_if") or []),
                   timeout_s=float(spec["timeout_s"]), provenance=provenance)


def holds(c: Dict[str, Any], rep, grip_closed: bool) -> bool:
    """Evaluate one condition on a ContactReport (rep may be None before the first primitive)."""
    if "gripper" in c:
        return (c["gripper"] == "closed") == grip_closed
    if rep is None:
        return False
    if "termination" in c:
        return rep.termination in c["termination"]
    if "event" in c:
        return any(e.kind == c["event"] for e in rep.events)
    if "progress" in c:
        d = np.asarray(c["progress"], dtype=float)
        d = d / np.linalg.norm(d)
        return float(np.dot(np.asarray(rep.actual_disp, dtype=float), d)) >= float(c["min"])
    if "peak_force_above" in c:
        return rep.peak_force > float(c["peak_force_above"])
    return rep.peak_force < float(c["peak_force_below"])


def bind(args: Dict[str, Any], params: Dict[str, float]) -> Dict[str, Any]:
    return {k: (params[v[1:]] if isinstance(v, str) and v.startswith("$") else v) for k, v in (args or {}).items()}
