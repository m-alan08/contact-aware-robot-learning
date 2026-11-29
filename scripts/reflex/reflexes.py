"""Autonomous contact-conditioned reflexes: typed trigger -> bounded local recovery -> resume or escalate.

How this differs from the A-series routines (scripts/forceharness/routines.py), on purpose and nothing else:
  * a routine runs only when the agent calls run_routine (one LLM turn to decide), between primitives;
  * a reflex is checked by the harness on every control tick (20 Hz) *inside* whatever primitive is running, and its
    recovery runs there, with no LLM call. The primitive then continues (resume) or is stopped (escalate).
The recovery action set is shared with the agent-invoked ``recover_grip`` tool (``recover_once``) so that explicit vs
automatic triggering can be compared with identical recovery behaviour.

Reflex spec (JSON, validated by ``validate``):
  {"name": "grip_guard",
   "trigger":  {"signal": "tactile.slip_speed", "above": 15, "persist": 2},      # ticks the condition must hold
   "action":   {"type": "grip_step", "step_N": 1.0, "max_N": 7.0, "pause_motion": true},
               # or {"type": "grip_track", "margin": 1.4, "mu_init": 0.6, "max_N": 7.0}   (friction-cone tracking)
   "success":  {"signal": "tactile.slip_speed", "below": 5, "hold": 3},           # default: trigger signal < 1/3 threshold
   "max_duration_s": 1.5, "refractory_s": 0.5, "max_fires": 6,
   "decay": {"after_s": 1.0, "rate_N_s": 1.0}}                                     # optional: grip back to base when calm

Safeguards: ``max_N`` is clamped to the harness cap (``hard_cap_N``, set from the scene's stated damage limit unless
the config overrides it); refractory period after each episode of recovery; ``max_fires`` per attempt; a fired reflex
that fails (duration exceeded at max_N, or object lost) stops the running primitive with termination
``reflex_escalated`` and a structured message for the agent. Reflexes never fire while the gripper is open or the
object is not between both pads (guard).

Every fire is logged with: trigger signal and value, sim time, the modality, the truth label (was the object really
slipping in the last 3 ticks? -> false trigger otherwise), latency from truth slip onset to fire, grip before/after,
ticks paused, outcome. These logs are evaluation data; the agent sees only the short sensor-based message.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

import numpy as np
from forceharness.primitives.library import Primitives

import sensors as sn
import slip_task as st

MAX_REFLEXES = 3
ACTION_TYPES = {"grip_step", "grip_track", "grip_pi"}
CONTINUOUS = {"grip_track", "grip_pi"}       # established continuous controllers: segments end, they do not fail

DEFINE_REFLEX_SCHEMA = dict(
    name="define_reflex",
    description=(
        "Define (or replace) a reflex: a trigger on a sensor signal plus a bounded grip recovery that the harness runs "
        "by itself on every control tick (20 Hz) during every later motion, without asking you. It stays active for the "
        "rest of this session, including test attempts. Signals: " + ", ".join(sorted(sn.SIGNALS)) + ". trigger: "
        "{signal, above, persist (ticks)}. action: {type: grip_step, step_N, max_N, pause_motion} raises the grip by step_N "
        "per tick while the trigger holds (motion paused if pause_motion), or {type: grip_track, margin, mu_init, max_N} "
        "keeps the grip at margin x tangential force / estimated friction. success: {signal, below, hold (ticks)}. "
        "max_duration_s bounds one recovery; refractory_s, max_fires limit repeats; decay {after_s, rate_N_s} lowers "
        f"the grip back to its base once calm. At most {MAX_REFLEXES} reflexes; max_N is capped by the harness at the "
        "object's damage limit. If a recovery fails, the motion stops and you are told."),
    parameters={"type": "object", "properties": {
        "name": {"type": "string"}, "purpose": {"type": "string"},
        "trigger": {"type": "object"}, "action": {"type": "object"}, "success": {"type": "object"},
        "max_duration_s": {"type": "number"}, "refractory_s": {"type": "number"}, "max_fires": {"type": "integer"},
        "decay": {"type": "object"}},
        "required": ["name", "trigger", "action"]},
)
REMOVE_REFLEX_SCHEMA = dict(name="remove_reflex", description="Remove a reflex you defined.",
                            parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
RECOVER_SCHEMA = dict(
    name="recover_grip",
    description=("Run the grip recovery now (between motions): raise the grip by step_N per tick, up to max_N, until the "
                 "tactile slip speed stays below 5 mm/s for 3 ticks or max_duration_s passes. The arm holds still."),
    parameters={"type": "object", "properties": {"step_N": {"type": "number"}, "max_N": {"type": "number"},
                                                  "max_duration_s": {"type": "number"}}},
)
SET_GRIP_SCHEMA = dict(
    name="set_grip_force",
    description=(f"Set the grip force setpoint per finger in N ({st.GRIP_MIN_N:g}-{st.GRIP_MAX_N:g}). Takes effect at once, also "
                 "while holding. grasp closes with the current setpoint."),
    parameters={"type": "object", "properties": {"force_N": {"type": "number"}}, "required": ["force_N"]},
)


@dataclasses.dataclass
class Reflex:
    name: str
    trigger: Dict[str, Any]
    action: Dict[str, Any]
    success: Dict[str, Any]
    max_duration_s: float = 1.5
    refractory_s: float = 0.5
    max_fires: int = 6
    decay: Optional[Dict[str, float]] = None
    purpose: str = ""
    provenance: Dict[str, Any] = dataclasses.field(default_factory=dict)
    fires: List[Dict[str, Any]] = dataclasses.field(default_factory=list)   # across the session (evaluation)

    @property
    def modality(self) -> str:
        return sn.SIGNALS[self.trigger["signal"]]


def validate(spec: Dict[str, Any]) -> List[str]:
    e = []
    if not str(spec.get("name", "")).isidentifier():
        e.append("name must be an identifier")
    tr, ac = spec.get("trigger") or {}, spec.get("action") or {}
    if tr.get("signal") not in sn.SIGNALS:
        e.append(f"trigger.signal must be one of {sorted(sn.SIGNALS)}")
    if not isinstance(tr.get("above"), (int, float)):
        e.append("trigger.above must be a number")
    if not (isinstance(tr.get("persist", 1), int) and 1 <= tr.get("persist", 1) <= 20):
        e.append("trigger.persist must be an integer 1..20")
    if ac.get("type") not in ACTION_TYPES:
        e.append(f"action.type must be one of {sorted(ACTION_TYPES)}")
    if not isinstance(ac.get("max_N"), (int, float)) or not st.GRIP_MIN_N <= ac.get("max_N", 0) <= st.GRIP_MAX_N:
        e.append(f"action.max_N must be in [{st.GRIP_MIN_N:g}, {st.GRIP_MAX_N:g}]")
    if ac.get("type") == "grip_step" and not (isinstance(ac.get("step_N"), (int, float)) and 0 < ac["step_N"] <= 5):
        e.append("grip_step needs step_N in (0, 5]")
    if ac.get("type") == "grip_pi" and not (ac.get("signal") in sn.SIGNALS and all(isinstance(ac.get(k), (int, float)) and ac[k] >= 0
                                                                                 for k in ("kp", "ki", "leak_N_s"))):
        e.append("grip_pi needs a known signal and non-negative kp, ki, leak_N_s")
    if ac.get("type") == "grip_track" and not all(isinstance(ac.get(k), (int, float)) and ac[k] > 0 for k in ("margin", "mu_init")):
        e.append("grip_track needs positive margin and mu_init")
    su = spec.get("success")
    if su is not None and (su.get("signal") not in set(sn.SIGNALS) | {"none"} or not isinstance(su.get("below"), (int, float))):
        e.append("success needs a known signal and a numeric below")
    if not 0 < float(spec.get("max_duration_s", 1.5)) <= 5:
        e.append("max_duration_s must be in (0, 5]")
    if not 0 <= float(spec.get("refractory_s", 0.5)) <= 10:
        e.append("refractory_s must be in [0, 10]")
    if not 1 <= int(spec.get("max_fires", 6)) <= 20:
        e.append("max_fires must be in 1..20")
    return e


def make(spec: Dict[str, Any], provenance: Optional[Dict[str, Any]] = None) -> Reflex:
    tr = dict(spec["trigger"]); tr.setdefault("persist", 1)
    su = spec.get("success") or dict(signal=tr["signal"], below=float(tr["above"]) / 3.0, hold=3)
    su = dict(su); su.setdefault("hold", 3)
    return Reflex(name=spec["name"], trigger=tr, action=dict(spec["action"]), success=su,
                  max_duration_s=float(spec.get("max_duration_s", 1.5)), refractory_s=float(spec.get("refractory_s", 0.5)),
                  max_fires=int(spec.get("max_fires", 6)), decay=spec.get("decay"), purpose=str(spec.get("purpose", "")),
                  provenance=provenance or {})


class ReflexEngine:
    """Owns the sensors and the active reflexes for one attempt; ``tick`` is called once per control tick."""

    def __init__(self, sim, reflexes: List[Reflex], sensors: sn.SensorSuite, hard_cap_N: float, log: List[Dict[str, Any]],
                 sustained_N: Optional[float] = None):
        self.sim, self.reflexes, self.sensors, self.cap = sim, reflexes, sensors, float(hard_cap_N)
        self.sustained = float(sustained_N) if sustained_N is not None else float(hard_cap_N)
        self.log = log                       # attempt-level list of fire records (shared with the episode)
        self.active: Optional[Dict[str, Any]] = None
        self.count: Dict[str, int] = {r.name: 0 for r in reflexes}
        self.persist: Dict[str, int] = {r.name: 0 for r in reflexes}
        self.cool_until: Dict[str, float] = {r.name: -1e9 for r in reflexes}
        self.base_grip: Optional[float] = None
        self.calm_since: Optional[float] = None
        self.truth_hist: List[bool] = []
        self.slip_onset: Optional[float] = None
        self.window: Dict[str, float] = {}
        self.escalation: Optional[Dict[str, Any]] = None
        self.oracle_mult: Optional[float] = None     # PRIVILEGED feasibility control only (Arm.oracle_pulse_mult)

    def _oracle(self):
        """PRIVILEGED anticipatory oracle (never part of a method): reads the true mass, friction, break force and pulse
        times. Grip = margin x the true need, raised to cover each pulse from 0.2 s before it, never above 95% of the
        true break force. It measures whether a seed is solvable by perfectly timed grip control."""
        ts = self.sim.task_state
        tl = (float(self.sim.sim_time) - ts["lift_t"]) if ts.get("lift_t") is not None else None
        extra = 0.0
        for p in ts["pulses"]:
            if tl is not None and p["t"] - 0.2 <= tl <= p["t"] + ts["pulse_s"]:
                extra = max(extra, abs(p["f"][2]) + float(np.hypot(p["f"][0], p["f"][1])))
        need = self.oracle_mult * (ts["mass"] * st.G + extra) / (2 * ts["mu"])
        st.set_grip_force(self.sim, min(need, 0.95 * ts["f_hard_N"]) / 0.8)

    # ---------------------------------------------------------------- per tick
    def tick(self, reaction_raw: np.ndarray, primitive: str, carry: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Returns {"pause": bool, "abort": bool}."""
        v = self.sensors.update(self.sim, reaction_raw, carry)
        t = v["t"]
        if self.oracle_mult is not None and float(getattr(self.sim, "grip_cmd", -1)) > 0:   # from the grasp on, not only once held
            self._oracle()
        self.window["max_slip"] = max(self.window.get("max_slip", 0.0), v["tactile.slip_speed"])
        self.window["max_shear"] = max(self.window.get("max_shear", 0.0), v["tactile.shear_ratio"])
        self.truth_hist = (self.truth_hist + [v["truth_slipping"]])[-3:]
        if v["truth_slipping"] and self.slip_onset is None:
            self.slip_onset = t
        elif not v["truth_slipping"] and not self.active:
            self.slip_onset = None
        grip = float(self.sim.task_state.get("grip_setpoint_N", st.DEFAULT_GRIP_N))
        if self.active is None:
            if self.base_grip is None or not v["holding"]:
                self.base_grip = grip
            self._decay(v, t, grip)
            for r in self.reflexes:
                if not v["holding"] or t < self.cool_until[r.name] or self.count[r.name] >= r.max_fires:
                    self.persist[r.name] = 0
                    continue
                if v[r.trigger["signal"]] > float(r.trigger["above"]):
                    self.persist[r.name] += 1
                else:
                    self.persist[r.name] = 0
                if self.persist[r.name] >= int(r.trigger["persist"]):
                    self._fire(r, v, t, grip, primitive)
                    break
            if self.active is None:
                return dict(pause=False, abort=False)
        return self._recover(v, t)

    def _fire(self, r: Reflex, v, t, grip, primitive):
        self.count[r.name] += 1
        self.persist[r.name] = 0
        rec = dict(reflex=r.name, modality=r.modality, signal=r.trigger["signal"], value=v[r.trigger["signal"]],
                   t_fire=t, primitive=primitive, grip_before=round(grip, 3), truth_slipping_recent=any(self.truth_hist),
                   truth_pulse=v["truth_pulse"], latency_s=(round(t - self.slip_onset, 3) if self.slip_onset is not None else None),
                   n_fire=self.count[r.name], ticks=0, paused_ticks=0, outcome=None)
        # false trigger: no true slip in the last 3 ticks and no disturbance acting (a fire during a pulse but before
        # slip is anticipatory, counted separately)
        rec["false_trigger"] = not rec["truth_slipping_recent"] and not rec["truth_pulse"]
        rec["anticipatory"] = not rec["truth_slipping_recent"] and rec["truth_pulse"]
        prev = self.active_state.get(r.name, {}) if hasattr(self, "active_state") else {}
        self.active = dict(r=r, rec=rec, t0=t, ok_ticks=0, mu_hat=prev.get("mu_hat", float(r.action.get("mu_init", 0.6))),
                           integ=prev.get("integ", 0.0))
        self.log.append(rec)
        r.fires.append(rec)

    def _recover(self, v, t) -> Dict[str, Any]:
        a = self.active
        r, rec, ac = a["r"], a["rec"], a["r"].action
        rec["ticks"] += 1
        cap = min(float(ac["max_N"]), self.cap)
        grip = float(self.sim.task_state.get("grip_setpoint_N", st.DEFAULT_GRIP_N))
        if not v["both_pads"]:                                   # object lost: nothing to recover
            return self._end("lost", t, abort=True)
        su = r.success
        blind = su["signal"] == "none"                           # open-loop recovery: raise for `hold` ticks, then done
        if ac["type"] == "grip_step":
            if (blind and rec["ticks"] <= int(su["hold"])) or (not blind and v[r.trigger["signal"]] > float(r.trigger["above"]) / 2.0):
                grip = st.set_grip_force(self.sim, min(grip + float(ac["step_N"]), cap))
        elif ac["type"] == "grip_pi":                            # conventional slip feedback: PI on a slip signal, with leak to base
            e_ = float(v[ac["signal"]])
            a["integ"] = max(0.0, a.get("integ", 0.0) + float(ac["ki"]) * e_ * float(self.sim.dt) - float(ac["leak_N_s"]) * float(self.sim.dt))
            base = self.base_grip if self.base_grip is not None else st.GRIP_MIN_N
            grip = st.set_grip_force(self.sim, float(np.clip(base + float(ac["kp"]) * e_ + a["integ"], st.GRIP_MIN_N, cap)))
        else:                                                    # grip_track: friction-cone tracking with an online mu estimate
            fn, ratio = max(v["tactile.fn_min"], 0.3), v["tactile.shear_ratio"]
            if v["tactile.slip_speed"] > 10.0 and ratio > 0:     # slipping: the friction coefficient is at most the current ratio
                a["mu_hat"] = min(a["mu_hat"], max(ratio, 0.2))
            want = float(ac["margin"]) * ratio * fn / max(a["mu_hat"], 0.1) / 0.8   # setpoint -> pad force ~0.8 (calibrated)
            floor = self.base_grip if self.base_grip is not None else st.GRIP_MIN_N
            grip = st.set_grip_force(self.sim, float(np.clip(max(want, floor), st.GRIP_MIN_N, cap)))
        pause = bool(ac.get("pause_motion", False))
        rec["paused_ticks"] += int(pause)
        a["ok_ticks"] = a["ok_ticks"] + 1 if (blind or v[su["signal"]] < float(su["below"])) else 0
        if a["ok_ticks"] >= int(su["hold"]):
            return self._end("recovered", t, abort=False, pause=pause)
        if t - a["t0"] > r.max_duration_s:
            if ac["type"] in CONTINUOUS:                         # a continuous controller: a segment ends, it does not fail
                return self._end("segment_end", t, abort=False, pause=pause)
            return self._end("failed", t, abort=True)
        return dict(pause=pause, abort=False)

    def _end(self, outcome, t, abort, pause=False) -> Dict[str, Any]:
        a = self.active
        rec, r = a["rec"], a["r"]
        rec.update(outcome=outcome, t_end=t, duration_s=round(t - a["t0"], 3),
                   grip_after=round(float(self.sim.task_state.get("grip_setpoint_N", 0.0)), 3))
        self.cool_until[r.name] = t + r.refractory_s
        if not hasattr(self, "active_state"):
            self.active_state = {}
        self.active_state[r.name] = dict(mu_hat=a.get("mu_hat"), integ=a.get("integ", 0.0))   # continuous controllers keep state
        self.active = None
        self.calm_since = t
        if abort:
            self.escalation = dict(reflex=r.name, outcome=outcome, t=t, grip_N=rec["grip_after"],
                                   object_between_pads=bool(self.sensors.v.get("both_pads")))
        return dict(pause=pause, abort=abort)

    def _decay(self, v, t, grip):
        """Optional: lower the grip back towards min(pre-reflex base, sustained limit) once no reflex has fired for after_s."""
        d = next((r.decay for r in self.reflexes if r.decay), None)
        if not d or self.calm_since is None or self.base_grip is None or not v["holding"]:
            return
        floor = min(self.base_grip, self.sustained)              # never decay to above the stated sustained limit
        if t - self.calm_since >= float(d.get("after_s", 1.0)) and grip > floor:
            st.set_grip_force(self.sim, max(floor, grip - float(d.get("rate_N_s", 1.0)) * float(self.sim.dt)))

    def message(self) -> Optional[str]:
        """What the agent is told about this primitive's reflex activity (sensor-based facts only)."""
        if self.escalation:
            e = self.escalation
            return (f"REFLEX ESCALATION: reflex {e['reflex']} could not stop the slip ({e['outcome']}) at grip {e['grip_N']:.1f} N; "
                    f"the motion was stopped. Object between the pads now: {'yes' if e['object_between_pads'] else 'no'}. "
                    "Decide what to do next.")
        return None


def recover_once(sim, sensors: sn.SensorSuite, prims: Primitives, step_N: float = 1.0, max_N: float = 7.0,
                 max_duration_s: float = 1.5, hard_cap_N: float = st.GRIP_MAX_N) -> Dict[str, Any]:
    """The same grip_step recovery, run on request (agent-invoked arm): the arm holds still while it runs."""
    cap = min(float(max_N), float(hard_cap_N))
    t0, ok, n = float(sim.sim_time), 0, 0
    out = dict(outcome="failed")
    while float(sim.sim_time) - t0 <= max_duration_s:
        w = sim.step(np.zeros(3), None, 1.0)
        v = sensors.update(sim, sim.reaction_force(w))
        n += 1
        if not v["both_pads"]:
            out = dict(outcome="lost"); break
        if v["tactile.slip_speed"] > 7.5:
            st.set_grip_force(sim, min(float(sim.task_state["grip_setpoint_N"]) + step_N, cap))
        ok = ok + 1 if v["tactile.slip_speed"] < 5.0 else 0
        if ok >= 3:
            out = dict(outcome="recovered"); break
    out.update(ticks=n, grip_N=round(float(sim.task_state["grip_setpoint_N"]), 3), duration_s=round(float(sim.sim_time) - t0, 3))
    return out


class ReflexPrimitives(Primitives):
    """Primitives whose every control loop also runs the reflex engine (and the sensors, in every arm)."""

    engine: Optional[ReflexEngine] = None

    def _run(self, name, params, controller, max_time, *a, **kw):
        eng = self.engine
        if eng is None:
            return super()._run(name, params, controller, max_time, *a, **kw)
        eng.window, eng.escalation = {}, None
        n0 = len(eng.log)
        state = dict(aborted=False)

        def ctrl(s):
            dtarget, dyaw, done = controller(s)
            act = eng.tick(np.asarray(s["reaction_raw"], dtype=float), name, self.carry_bias)
            if act["abort"]:
                state["aborted"] = True
                return np.zeros(3), 0.0, True
            if act["pause"]:
                return np.zeros(3), 0.0, False
            return dtarget, dyaw, done

        rep = super()._run(name, params, ctrl, max_time, *a, **kw)
        rep.derived["reflex_fires"] = [dict(f) for f in eng.log[n0:]]
        rep.derived["tactile_window"] = dict(eng.window)
        if state["aborted"]:
            rep.termination = "reflex_escalated"
        return rep
