"""Scripted (no-LLM) transport policy for stage 0: isolates the execution mechanism from agent behaviour.

The policy is the same in every arm; only the harness arm (reflexes, invoked recovery, gate) changes. Grip modes:
  fixed:<N>    a fixed setpoint
  payload      grasp at 0.6x the sustained-limit setpoint (mass unknown), then a setpoint from the lift's payload estimate with a designer friction prior (mu 0.6) and margin 1.3,
               clamped to the sustained-limit setpoint, i.e. what a careful agent would compute; under-grips whenever the hidden friction is below the prior
  safe         0.95 x the stated-safe setpoint (sustained limit, or the low end of the stated break-force range): the
               strongest static grip the scene's information allows without risk (matched information)
  stated_mid   midway between the stated-safe setpoint and the harness cap (high end of the stated range): a riskier
               static grip, still matched information
  oracle_static  PRIVILEGED static grip from the true mass, friction, break force and largest pulse
               (harness.oracle_static_grip): the best any fixed grip could do; an oracle baseline, never a method
  slip_probe   established adaptive minimum-grip procedure: after the lift, lower the grip in 15% steps (0.2 s holds)
               from the stated-safe setpoint until the tactile slip channel reports slip, then hold at
               probe_margin x that grip (clamped to the harness cap). It uses the same slip channel as the reflexes.
If ``invoke`` is set, the policy calls recover_grip after any primitive whose tactile line shows slip above 15 mm/s,
which is the best an agent that reacts between primitives can do (an LLM would add its own latency on top).
After an unintended drop it re-grasps once from the (noisy) scene estimate.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from forceharness.agent.llm import LLMResponse, ToolCall
from forceharness.baselines.expert import _find, _pick_yaw

import slip_task as st

G = 9.81


class TransportPolicy:
    kind = "scripted"

    def __init__(self, grip: str = "payload", invoke: bool = False, mu_prior: float = 0.6, margin: float = 1.3,
                 probe_margin: float = 1.6, probe_slip_mm_s: float = 8.0):
        self.grip, self.invoke, self.mu_prior, self.margin = grip, invoke, mu_prior, margin
        self.probe_margin, self.probe_slip = probe_margin, probe_slip_mm_s
        self.plan: List[ToolCall] = []
        self.stage, self.n, self.regrasps = "start", 0, 0
        self.mem: Dict[str, Any] = {}

    def _tc(self, name, **a):
        self.n += 1
        return ToolCall(f"s{self.n}", name, a)

    def decide(self, ctx) -> LLMResponse:
        if "reports" not in ctx:                   # a session review (mock runs): nothing to learn, end it
            return LLMResponse(text="", tool_calls=[self._tc("end_review")], usage_in=0, usage_out=0, latency_s=0.0)
        return LLMResponse(text="", tool_calls=self._policy(ctx), usage_in=0, usage_out=0, latency_s=0.0)

    def _last_text(self, ctx) -> str:
        for m in reversed(ctx["messages"]):
            if m["role"] == "tool":
                return " ".join(p.get("text", "") for p in m.get("parts", []))
        return ""

    def _slipped(self, ctx, thr: float = 15.0) -> bool:
        m = re.search(r"max slip speed (\d+)", self._last_text(ctx))
        return bool(m and float(m.group(1)) > thr)

    def _approach(self, scene) -> List[ToolCall]:
        cube, table = _find(scene, "cube"), _find(scene, "table")
        self.mem.update(top=table["top_z"])
        return [self._tc("rotate_z", angle_deg=_pick_yaw(cube.get("yaw_deg", 0.0), 90.0, 0.0)),
                self._tc("move_to", x=cube["pos"][0], y=cube["pos"][1], z=table["top_z"] + 0.15),
                self._tc("move_until_contact", direction=[0, 0, -1], max_dist=0.2, f_threshold=3.0),
                self._tc("move_by", dx=0, dy=0, dz=0.018)]

    def _policy(self, ctx) -> List[ToolCall]:
        ep = ctx.get("episode")
        reps = ctx["reports"]
        last = reps[-1] if reps else None
        if self.invoke and last is not None and self.stage in ("grasp", "carry", "place") and last.primitive in ("lift", "move_to") \
                and self._slipped(ctx) and ep is not None and ep.sensors.v.get("both_pads"):
            return [self._tc("recover_grip", step_N=1.0, max_N=20.0, max_duration_s=1.5)]
        if self.stage == "start":
            self.stage = "approach"
            return [self._tc("scene")]
        if self.stage == "approach":
            self.stage = "grasp"
            from harness import sustained_cap
            g = [self._tc("set_grip_force", force_N=0.6 * sustained_cap(ep.sim))] if ep is not None else []   # mass unknown before the lift
            if self.grip.startswith("fixed:"):
                g = [self._tc("set_grip_force", force_N=float(self.grip.split(":")[1]))]
            elif self.grip in ("safe", "slip_probe") and ep is not None:
                g = [self._tc("set_grip_force", force_N=0.95 * sustained_cap(ep.sim))]
            elif self.grip == "stated_mid" and ep is not None:
                from harness import hard_cap
                g = [self._tc("set_grip_force", force_N=0.5 * (sustained_cap(ep.sim) + hard_cap(ep.sim)))]
            elif self.grip == "oracle_static" and ep is not None:
                from harness import oracle_static_grip
                g = [self._tc("set_grip_force", force_N=oracle_static_grip(ep.sim))]
            return self._approach(ctx["last_scene"]) + g + [self._tc("grasp"), self._tc("lift", height=0.10, hold_time=0.5)]
        if self.stage == "grasp" and self.grip == "slip_probe" and ep is not None:
            return self._probe(ctx, ep)
        if self.stage == "grasp":
            self.stage = "carry"
            calls = []
            if self.grip == "payload" and last is not None and last.primitive == "lift":
                m = float(last.derived.get("payload_estimate_kg", 0.3) or 0.3)
                from harness import sustained_cap
                want = self.margin * m * G / (2 * self.mu_prior) / 0.8
                calls.append(self._tc("set_grip_force", force_N=min(want, sustained_cap(ep.sim)) if ep is not None else want))
            tx, ty = st.TARGET_XY
            return calls + [self._tc("move_to", x=float(tx), y=float(ty), z=self.mem["top"] + 0.13, stop_on_contact=False)]
        if self.stage == "carry":
            dropped = ep is not None and not ep.sensors.v.get("both_pads")
            if dropped and self.regrasps < 1:
                self.regrasps += 1
                self.stage = "approach"
                return [self._tc("release"), self._tc("move_by", dx=0, dy=0, dz=0.05), self._tc("scene")]
            self.stage = "place"
            return [self._tc("move_until_contact", direction=[0, 0, -1], max_dist=0.15, f_threshold=3.0)]
        if self.stage == "place":
            self.stage = "end"
            return [self._tc("release"), self._tc("move_by", dx=0, dy=0, dz=0.08)]
        return [self._tc("done", success=True, note="scripted")]

    def _probe(self, ctx, ep) -> List[ToolCall]:
        from harness import hard_cap
        g = float(ep.sim.task_state["grip_setpoint_N"])
        if not self.mem.get("probe_started"):                       # settle after the lift before judging slip
            self.mem["probe_started"] = True
            return [self._tc("hold", seconds=0.3)]
        slipped = self._slipped(ctx, self.probe_slip)
        if not ep.sensors.v.get("both_pads"):                       # lost while probing: carry on (the carry stage re-grasps)
            self.stage = "carry"
            return [self._tc("hold", seconds=0.1)]
        if slipped or g <= st.GRIP_MIN_N * 1.05:
            final = min(hard_cap(ep.sim), self.probe_margin * g)        # margin over the grip at which slip appeared
            self.mem["probe_result_N"] = final
            self.stage = "carry"
            tx, ty = st.TARGET_XY
            return [self._tc("set_grip_force", force_N=final),
                    self._tc("move_to", x=float(tx), y=float(ty), z=self.mem["top"] + 0.13, stop_on_contact=False)]
        self.mem["probe_g"] = g
        return [self._tc("set_grip_force", force_N=max(st.GRIP_MIN_N, 0.85 * g)), self._tc("hold", seconds=0.2)]
