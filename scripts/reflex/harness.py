"""Episode wrapper for reflex and verification experiments (slip benchmark), shared by scripted and LLM runs.

An *arm* is one configuration of three independent switches, so every mechanism can be isolated:
  reflexes   : list of active reflex specs (manual presets, or the agent's acquired library), possibly empty
  invoked    : the agent gets the ``recover_grip`` tool (same recovery as the reflex, but only when it calls it)
  acquire    : the agent may define / remove reflexes (practice phase only; frozen for held-out)
  gate       : "off" | "sensor" | "oracle" -- external check that a done(success=true) must pass
All arms get the same sensors, the same tactile summary line after every primitive, and ``set_grip_force``.

``ReflexEpisode.run`` is ForceHarness 733407c ``Episode.run`` with one change, marked GATE: a done(success=true) that
the gate rejects does not end the episode; the agent receives the structured failure instead (at most
``gate_max_rejects`` times, after which done is accepted and the record says so).
"""
from __future__ import annotations

import dataclasses
import time
from typing import Any, Dict, List, Optional

import numpy as np
from forceharness.agent.llm import ToolCall
from forceharness.agent.loop import Episode

import reflexes as rx
import sensors as sn
import slip_task as st

PRESETS: Dict[str, Dict[str, Any]] = {
    # manual reflex, tactile trigger (the mechanism test)
    "tactile_step": dict(name="tactile_step", trigger=dict(signal="tactile.slip_speed", above=8.0, persist=1),
                         action=dict(type="grip_step", step_N=1.0, max_N=20.0, pause_motion=True),
                         success=dict(signal="tactile.slip_speed", below=5.0, hold=3),
                         max_duration_s=1.5, refractory_s=0.3, max_fires=8, decay=dict(after_s=0.5, rate_N_s=2.0)),
    # same trigger, fast release of the boost (less damage, more risk of re-slip): the step/decay trade-off is what an
    # agent would have to acquire per object; both variants are reported in R-000
    "tactile_step_fast": dict(name="tactile_step_fast", trigger=dict(signal="tactile.slip_speed", above=8.0, persist=1),
                              action=dict(type="grip_step", step_N=1.0, max_N=20.0, pause_motion=True),
                              success=dict(signal="tactile.slip_speed", below=5.0, hold=3),
                              max_duration_s=1.5, refractory_s=0.1, max_fires=20, decay=dict(after_s=0.2, rate_N_s=8.0)),
    # robustness: same recovery, tactile trigger from pad forces only (shear ratio rising above its 1 s average)
    "tactile_force_step": dict(name="tactile_force_step", trigger=dict(signal="tactile.shear_rise", above=0.15, persist=1),
                               action=dict(type="grip_step", step_N=1.0, max_N=20.0, pause_motion=True),
                               success=dict(signal="tactile.shear_rise", below=0.05, hold=3),
                               max_duration_s=1.5, refractory_s=0.3, max_fires=8, decay=dict(after_s=0.5, rate_N_s=2.0)),
    # identical recovery, wrist force/torque trigger (no fingertip sensing)
    "wrist_step": dict(name="wrist_step", trigger=dict(signal="wrist.load_change", above=0.5, persist=1),
                       action=dict(type="grip_step", step_N=1.0, max_N=20.0, pause_motion=True),
                       success=dict(signal="wrist.load_change", below=0.15, hold=3),
                       max_duration_s=1.5, refractory_s=0.3, max_fires=8, decay=dict(after_s=0.5, rate_N_s=2.0)),
    # identical recovery, slow-camera trigger (non-contact)
    "vision_step": dict(name="vision_step", trigger=dict(signal="vision.obj_drop_mm", above=8.0, persist=1),
                        action=dict(type="grip_step", step_N=1.0, max_N=20.0, pause_motion=True),
                        success=dict(signal="none", below=0.0, hold=3),
                        max_duration_s=1.5, refractory_s=0.6, max_fires=8, decay=dict(after_s=0.5, rate_N_s=2.0)),
    # identical recovery, blind periodic trigger (rate-matched control; set period_s from the tactile arm's fire rate)
    "periodic_step": dict(name="periodic_step", trigger=dict(signal="schedule.periodic", above=0.5, persist=1),
                          action=dict(type="grip_step", step_N=1.0, max_N=20.0, pause_motion=True),
                          success=dict(signal="none", below=0.0, hold=3),
                          max_duration_s=1.5, refractory_s=0.0, max_fires=8, decay=dict(after_s=0.5, rate_N_s=2.0)),
    # established handcrafted controller: friction-cone grip tracking with an online friction estimate
    # conventional continuous slip-feedback controller (PI on the slip signal, leak back to base grip)
    "slip_pi": dict(name="slip_pi", trigger=dict(signal="tactile.fn_min", above=0.5, persist=1),
                    action=dict(type="grip_pi", signal="tactile.slip_speed", kp=0.1, ki=0.5, leak_N_s=1.0, max_N=20.0),
                    success=dict(signal="tactile.fn_min", below=-1.0, hold=1),
                    max_duration_s=5.0, refractory_s=0.0, max_fires=20),
    "friction_cone": dict(name="friction_cone", trigger=dict(signal="tactile.fn_min", above=0.5, persist=1),
                          action=dict(type="grip_track", margin=1.3, mu_init=0.8, max_N=20.0, pause_motion=False),
                          success=dict(signal="tactile.fn_min", below=-1.0, hold=1),
                          max_duration_s=5.0, refractory_s=0.0, max_fires=20),
}


def merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge preset overrides (one level of nesting: trigger, action, success, decay)."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in (over or {}).items():
        out[k] = {**out.get(k, {}), **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclasses.dataclass
class Arm:
    name: str
    reflexes: List[str] = dataclasses.field(default_factory=list)     # preset names (manual arms)
    invoked: bool = False
    acquire: bool = False
    gate: str = "off"
    tactile_slip_speed: bool = True                                    # legacy switch; slip_model takes precedence
    slip_model: Optional[str] = None                                   # ideal | marker | off (sensors.py; None = from the switch)
    period_s: float = 1.0
    gate_max_rejects: int = 3
    oracle_pulse_mult: Optional[float] = None                          # PRIVILEGED anticipatory oracle (margin on true need)
    reflex_overrides: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)   # tuned preset params (tune.py)


PAD_PER_SETPOINT = 0.8      # pad force / setpoint while carrying (measured 0.75-0.85; 0.5-0.6 at rest)


def sustained_cap(sim) -> float:
    """Setpoint for the strongest grip the scene says is safe to hold: 90% of the stated sustained limit, or of the
    lower end of the stated break-force range (absolute family). Uses only what the scene tells every method."""
    sd = sim.task_state["stated"]
    lim = sd["soft"] if sd["range"] is None else sd["range"][0]
    return min(st.GRIP_MAX_N, 0.9 * float(lim) / PAD_PER_SETPOINT)


def hard_cap(sim) -> float:
    """Harness cap on any reflex or recover_grip boost: 90% of the stated break limit, or of the upper end of the stated
    break-force range (a boost above the object's unknown true threshold breaks it; that risk is part of the task)."""
    sd = sim.task_state["stated"]
    lim = sd["hard"] if sd["range"] is None else sd["range"][1]
    return min(st.GRIP_MAX_N, 0.9 * float(lim) / PAD_PER_SETPOINT)


def oracle_static_grip(sim) -> float:
    """PRIVILEGED static grip (oracle baseline, never a method): reads the true break force, mass, friction and the
    largest disturbance pulse. Holds at 1.3 x the worst-case need if that stays below 95% of the true break force,
    else at 95% of the break force (the best any static grip can do on that seed)."""
    ts = sim.task_state
    worst = max([abs(p["f"][2]) + float(np.hypot(p["f"][0], p["f"][1])) for p in ts["pulses"]] or [0.0])
    need = 1.3 * (ts["mass"] * st.G + worst) / (2 * ts["mu"])
    return min(st.GRIP_MAX_N, min(need, 0.95 * ts["f_hard_N"]) / PAD_PER_SETPOINT)


class ReflexEpisode(Episode):
    def __init__(self, sim, agent, cfg, arm: Arm, library: Optional[Dict[str, rx.Reflex]] = None, phase: str = "heldout",
                 provenance: Optional[Dict[str, Any]] = None):
        prims = rx.ReflexPrimitives(sim, interface=cfg.interface, f_contact=cfg.f_contact, f_cap=cfg.f_cap,
                                    pos_tol=float(sim.task.extra.get("pos_tol", 0.003)))
        super().__init__(sim, agent, cfg, prims=prims)
        self.arm, self.phase = arm, phase
        self.library = library if library is not None else {}
        self.provenance = provenance or {}
        self.sensors = sn.SensorSuite(cfg.seed, tactile_slip_speed=arm.tactile_slip_speed, period_s=arm.period_s,
                                      slip_model=arm.slip_model)
        self.fire_log: List[Dict[str, Any]] = []
        self.gate_log: List[Dict[str, Any]] = []
        self.invoked_log: List[Dict[str, Any]] = []
        self.release_info: Optional[Dict[str, Any]] = None
        self.lost_since_grasp = False
        self.n_define = self.n_define_err = 0
        extra = [rx.SET_GRIP_SCHEMA] + ([rx.RECOVER_SCHEMA] if arm.invoked else []) + \
                ([rx.DEFINE_REFLEX_SCHEMA, rx.REMOVE_REFLEX_SCHEMA] if arm.acquire and phase == "practice" else [])
        self.tools = self.tools[:-1] + extra + self.tools[-1:]
        self._attach_engine()

    def active_reflexes(self) -> List[rx.Reflex]:
        manual = [rx.make(merge(PRESETS[n], self.arm.reflex_overrides.get(n, {})), dict(source="manual")) for n in self.arm.reflexes]
        return manual + (list(self.library.values()) if self.arm.acquire else [])

    def _attach_engine(self):
        self.prims.engine = rx.ReflexEngine(self.sim, self.active_reflexes(), self.sensors, hard_cap(self.sim), self.fire_log,
                                          sustained_N=sustained_cap(self.sim))
        self.prims.engine.oracle_mult = self.arm.oracle_pulse_mult

    def system_prompt(self) -> str:
        txt = super().system_prompt()
        txt += ("\n\nSensing: after every motion you get a tactile line from the fingertip sensors (slip speed of the object "
                "between the pads, ratio of tangential to normal pad force, pad normal force).")
        if self.arm.invoked:
            txt += " recover_grip runs a bounded grip-increase recovery when you call it."
        acts = self.active_reflexes()
        if acts:
            txt += ("\n\nActive reflexes (they run by themselves on every control tick; you are told when they fire or fail):\n"
                    + "\n".join(f"- {r.name}: if {r.trigger['signal']} > {r.trigger['above']:g} -> {r.action['type']}" for r in acts))
        if self.arm.acquire and self.phase == "practice":
            txt += "\n\nYou can define reflexes (define_reflex); they persist for the rest of this session."
        return txt

    # ---------------------------------------------------------------- tools
    def run_tool(self, tc: ToolCall) -> List[Dict[str, Any]]:
        name, args = tc.name, dict(tc.args)
        if name == "set_grip_force":
            self.n_tool_calls += 1
            try:
                f = st.set_grip_force(self.sim, float(args.get("force_N")))
            except (TypeError, ValueError):
                return [{"type": "text", "text": "tool error: set_grip_force needs a number force_N"}]
            if self.prims.engine is not None:
                self.prims.engine.base_grip = f
            return [{"type": "text", "text": f"grip force setpoint {f:.1f} N per finger"}]
        if name == "recover_grip" and self.arm.invoked:
            self.n_tool_calls += 1
            out = rx.recover_once(self.sim, self.sensors, self.prims, float(args.get("step_N", 1.0)), float(args.get("max_N", 7.0)),
                                  float(args.get("max_duration_s", 1.5)), hard_cap(self.sim))
            out["t"] = round(float(self.sim.sim_time), 3)
            self.invoked_log.append(out)
            return [{"type": "text", "text": f"recover_grip -> {out['outcome']} after {out['duration_s']:.2f} s, grip {out['grip_N']:.1f} N"}]
        if name in ("define_reflex", "remove_reflex") and self.arm.acquire and self.phase == "practice":
            self.n_tool_calls += 1
            return [{"type": "text", "text": self.define(args) if name == "define_reflex" else self.remove(args)}]
        if name == "release":
            self._note_release()
        if name == "grasp":
            self.lost_since_grasp = False
        parts = super().run_tool(tc)
        rep = self.reports[-1] if self.reports else None
        if rep is not None and rep.primitive == name:
            if any(f.get("outcome") == "lost" for f in rep.derived.get("reflex_fires", [])) or \
                    (self.prims.grip_closed and not self.sensors.v.get("both_pads") and self.sensors.v.get("opening", 1) < 0.01):
                self.lost_since_grasp = True
            msg = self.prims.engine.message() if self.prims.engine else None
            extra = [self.sensors.summary_line(rep.derived.get("tactile_window", {}))]
            fired = rep.derived.get("reflex_fires", [])
            if fired and not msg:
                extra.append(f"reflexes fired {len(fired)}x during this motion: " +
                             ", ".join(f"{f['reflex']} ({f['outcome']})" for f in fired))
            if msg:
                extra.append(msg)
            for e in extra:
                parts.insert(len(parts) - 1, {"type": "text", "text": e})
        return parts

    def define(self, spec: Dict[str, Any]) -> str:
        self.n_define += 1
        errs = rx.validate(spec)
        if not errs and spec.get("name") not in self.library and len(self.library) >= rx.MAX_REFLEXES:
            errs = [f"at most {rx.MAX_REFLEXES} reflexes; remove one first"]
        if errs:
            self.n_define_err += 1
            return "reflex rejected: " + "; ".join(errs)
        self.library[spec["name"]] = rx.make(spec, dict(self.provenance, turn=len(self.messages)))
        self._attach_engine()
        return f"reflex {spec['name']} saved and active from the next motion on."

    def remove(self, args) -> str:
        if self.library.pop(str(args.get("name")), None) is None:
            return f"no reflex named {args.get('name')!r}"
        self._attach_engine()
        return f"reflex {args.get('name')} removed."

    # ---------------------------------------------------------------- external verification
    def _note_release(self):
        """Sensor-only record of the moment of release (for the sensor gate)."""
        w = self.sim.wrench()
        fz = abs(float(self.sim.reaction_force(w)[2]))
        carry = abs(float(self.prims.carry_bias[2]))
        p = self.sim.eef_pos
        self.release_info = dict(xy=[float(p[0]), float(p[1])], held=bool(self.sensors.v.get("both_pads")),
                                 load_ratio=round(fz / carry, 3) if carry > 0.3 else None, lost=self.lost_since_grasp)

    def gate_check(self) -> Dict[str, Any]:
        mode = self.arm.gate
        if mode == "oracle":                    # privileged control: the simulator's own task check
            ok = bool(self.sim.success())
            return dict(ok=ok, failed=[] if ok else ["task_check"], mode=mode)
        fails = []
        op = float(self.sim.gripper_opening or 0.0)
        if op < 0.03:
            fails.append(f"gripper not open (opening {op * 1000:.0f} mm)")
        self.sensors.update(self.sim, self.sim.reaction_force(self.sim.wrench()), self.prims.carry_bias)
        if self.sensors.v.get("both_pads"):
            fails.append("the fingertip sensors still touch the object")
        r = self.release_info
        if r is None:
            fails.append("no release recorded")
        else:
            if not r["held"]:
                fails.append("the object was not between the pads when you released (it was dropped or lost earlier)")
            if r["lost"]:
                fails.append("the object was lost from the grip after the last grasp")
            zx, zy = st.TARGET_XY
            if abs(r["xy"][0] - zx) > st.ZONE_HALF or abs(r["xy"][1] - zy) > st.ZONE_HALF:
                fails.append(f"released at x {r['xy'][0]:+.3f}, y {r['xy'][1]:+.3f}, outside target_zone")
            if r["load_ratio"] is not None and r["load_ratio"] > 0.5:
                fails.append(f"the wrist still carried {r['load_ratio'] * 100:.0f}% of the object's weight at release (not set down)")
        return dict(ok=not fails, failed=fails, mode=mode)

    # ---------------------------------------------------------------- loop (ForceHarness Episode.run + GATE)
    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        t_wall0 = time.time()
        self.messages = [{"role": "system", "text": self.system_prompt()}]
        self.pregrasp = None
        intro = (f"TASK: {self.task.instruction}\n\n{self.scene_text()}\n\nSafety: the controller aborts any motion whose wrist force exceeds "
                 f"{cfg.f_cap:g} N. Begin.")
        self.messages.append({"role": "user", "parts": [{"type": "text", "text": intro}]})
        finished, claimed, verdict, note, stop_reason, error = False, None, "", "", "budget", None
        n_rej, forced = 0, False
        for turn in range(cfg.max_turns):
            ctx = dict(messages=self.messages, tools=self.tools, reports=self.reports, last_scene=self.last_scene,
                       interface=cfg.interface, task=self.task, turn=turn, sim_state=self.state_text(), episode=self)
            try:
                resp = self.agent.decide(ctx)
            except Exception as e:
                error, stop_reason = f"agent error: {e}", "agent_error"
                break
            self.n_calls += 1
            self.usage_in += resp.usage_in
            self.usage_out += resp.usage_out
            self.cache_read += int(getattr(resp, "cache_read", 0) or 0)
            amsg = {"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls}
            if getattr(resp, "provider_content", None):
                amsg["provider_content"] = resp.provider_content
            self.messages.append(amsg)
            if not resp.tool_calls:
                self.messages.append({"role": "user", "parts": [{"type": "text", "text": "Please act by calling a tool (or call done)."}]})
                continue
            for tc in resp.tool_calls:
                if tc.name == "done":
                    c = bool(tc.args.get("success", False))
                    if c and self.arm.gate != "off":                                     # GATE
                        g = self.gate_check()
                        g.update(turn=turn, t=round(float(self.sim.sim_time), 2), truth_success=bool(self.sim.success()))
                        self.gate_log.append(g)
                        if not g["ok"] and n_rej < self.arm.gate_max_rejects:
                            n_rej += 1
                            txt = ("done REJECTED by the external completion check: " + "; ".join(g["failed"]) +
                                   ". Fix this and call done again, or call done with success=false.")
                            self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": "done", "parts": [{"type": "text", "text": txt}]})
                            continue
                        forced = not g["ok"]
                    claimed, finished = c, True
                    verdict, note = str(tc.args.get("verdict", "") or ""), str(tc.args.get("note", "") or "")
                    self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": "done", "parts": [{"type": "text", "text": "episode ended"}]})
                    break
                parts = self.run_tool(tc)
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "parts": parts})
                if self.n_tool_calls >= cfg.max_tool_calls:
                    break
            if finished:
                stop_reason = "done"
                break
            if self.n_tool_calls >= cfg.max_tool_calls:
                stop_reason = "max_tool_calls"; break
            if self.sim.sim_time > cfg.max_sim_time:
                stop_reason = "max_sim_time"; break
            if time.time() - t_wall0 > cfg.max_wall_time:
                stop_reason = "max_wall_time"; break
        success = False
        try:
            success = bool(self.sim.success())
        except Exception as e:
            error = (error or "") + f" success_check_error: {e}"
        ts = self.sim.task_state
        fires = self.fire_log
        lat = [f["latency_s"] for f in fires if f["latency_s"] is not None]
        rec = dict(
            episode_id=cfg.episode_id, task=cfg.task, seed=cfg.seed, arm=self.arm.name, phase=self.phase,
            agent=getattr(self.agent, "kind", "llm"), success=success, claimed_success=claimed,
            false_claim=bool(claimed and not success), stop_reason=stop_reason, error=error, note=note,
            n_model_calls=self.n_calls, n_tool_calls=self.n_tool_calls, tokens_in=self.usage_in, tokens_out=self.usage_out,
            tokens_cache_read=self.cache_read, sim_time_s=round(self.sim.sim_time, 2), wall_time_s=round(time.time() - t_wall0, 1),
            drops=ts["drops"], max_slip_mm=ts["max_slip_mm"], damage=ts["damage"], crushed=ts["crushed"],
            crush_reason=ts["crush_reason"], peak_pad_N=ts["peak_pad_N"], peak_wrench_N=round(float(self.sim.peak_wrench), 2),
            hidden=dict(mass=ts["mass"], mu=ts["mu"], f_req_N=ts["f_req_N"], f_soft_N=ts["f_soft_N"], f_hard_N=ts["f_hard_N"]),
            reflex_fires=len(fires), reflex_false=sum(f["false_trigger"] for f in fires),
            reflex_recovered=sum(f["outcome"] == "recovered" for f in fires),
            reflex_escalations=sum(f["outcome"] in ("failed", "lost") for f in fires),
            reflex_latency_med_s=(float(np.median(lat)) if lat else None),
            reflex_paused_s=round(sum(f["paused_ticks"] for f in fires) * float(self.sim.dt), 2),
            invoked_recoveries=len(self.invoked_log), gate_rejects=n_rej, gate_forced_accept=forced,
            gate_log=self.gate_log, fires=fires, invoked=self.invoked_log,
            library=sorted(self.library), n_define=self.n_define, n_define_err=self.n_define_err,
            prims=[(r.primitive, r.termination) for r in self.reports],
        )
        self._save(dict(rec, cfg=dataclasses.asdict(cfg), success=success))
        return rec
