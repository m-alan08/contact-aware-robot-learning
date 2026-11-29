"""Sensor models for the slip benchmark: what the agent, the reflexes and the done-gate are allowed to read.

Every signal has a modality tag. Reflex triggers name a signal, so a trigger's modality is explicit and the
"non-tactile trigger" controls are a config change, not new code.

  tactile.*   fingertip sensing on the two pads. fn / ft: 3-axis pad force (noise 0.15 N, like a fingertip force
              sensor). slip_speed: tangential speed of the object relative to the pads, read only while both pads
              touch. It is computed from the TRUE simulated object/hand motion, because MuJoCo here has no gel or
              marker simulation, so it is an IDEALISED signal in every mode:
                slip_model="ideal"  noise 2 mm/s, no delay, no filtering (upper bound, never the primary arm);
                slip_model="marker" a degraded proxy for marker-flow sensing: 20 ms transport delay, 20 ms first-order
                                    low-pass, noise 4 mm/s, 3 mm/s dead zone. Still not a physical sensor model: it
                                    ignores gel compliance, incipient (partial) slip, marker tracking failure, contact
                                    geometry and rate limits of real optical sensors (typically 30-60 Hz, i.e. 1-3
                                    ticks here; set marker_delay_ticks accordingly);
                slip_model="off"    no slip channel: only pad forces (the realistic tactile proxy).
  wrist.*     the ForceHarness wrist force (already noisy and biased by ForceSim): load_change = relative change of
              the held load's vertical force since the last steady hold.
  proprio.*   finger opening (m) and its rate.
  vision.*    a slow camera: object drop relative to the hand, sampled every 0.5 s with 3 mm noise and one sample of
              delay (non-tactile trigger control).
  schedule.*  periodic: 1.0 once every ``period_s`` while holding (blind, rate-matched control).

Ground truth (``truth_*``) is computed alongside for evaluation only (false-trigger and latency labels). Nothing in
truth_* may be read by a trigger, a gate in "sensor" mode, or the agent.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

import slip_task as st

REALISM = {   # name -> idealised | proxy (physically realistic sensor proxy) | none (not a sensor)
    "tactile.slip_speed": "idealised", "tactile.shear_ratio": "proxy", "tactile.shear_rise": "proxy",
    "tactile.fn_min": "proxy", "wrist.load_change": "proxy", "proprio.opening_rate": "proxy",
    "vision.obj_drop_mm": "proxy", "schedule.periodic": "none",
}   # privileged (never readable by a method): every truth_* field, sim.task_state, the hidden parameters, pulse times
SIGNALS = {   # name -> modality
    "tactile.slip_speed": "tactile", "tactile.shear_ratio": "tactile", "tactile.shear_rise": "tactile", "tactile.fn_min": "tactile",
    "wrist.load_change": "wrist", "proprio.opening_rate": "proprio", "vision.obj_drop_mm": "vision",
    "schedule.periodic": "schedule",
}
TRUTH_SLIP_MM_S = 5.0      # truth label: the object slides faster than this relative to the hand ...
TRUTH_SLIP_MM = 2.0        # ... or has moved more than this relative to the hand within the last 0.5 s (slow creep)


class SensorSuite:
    def __init__(self, seed: int, tactile_slip_speed: bool = True, period_s: float = 1.0, vision_dt: float = 0.5,
                 slip_model: Optional[str] = None, marker_delay_ticks: int = 2):
        self.rng = np.random.default_rng(seed + 7919)
        self.slip_model = slip_model or ("ideal" if tactile_slip_speed else "off")
        assert self.slip_model in ("ideal", "marker", "off"), self.slip_model
        self.use_slip_speed = self.slip_model != "off"
        self.marker_delay_ticks = int(marker_delay_ticks)
        self.period_s, self.vision_dt = period_s, vision_dt
        self.reset()

    def reset(self):
        self.prev_rel: Optional[np.ndarray] = None
        self.prev_open: Optional[float] = None
        self.prev_t: Optional[float] = None
        self.vis_ref: Optional[float] = None
        self.vis_last = (-1e9, 0.0, 0.0)          # (sample time, value, previous value delivered)
        self.last_period = None
        self.rel_hist: list = []
        self.ratio_ema: Optional[float] = None
        self.marker_buf: list = []
        self.marker_lp = 0.0
        self.v: Dict[str, Any] = {}

    def update(self, sim, reaction: np.ndarray, carry: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """One control tick. reaction: the raw wrist reaction force (bias-removed, noisy). carry: the primitives' tared
        load estimate (ForceHarness carry_bias, set by lift); without it wrist.load_change reads 0."""
        t = float(sim.sim_time)
        dt = (t - self.prev_t) if self.prev_t is not None else float(sim.dt)
        dt = max(dt, 1e-3)
        pads = st.pad_forces(sim)
        both = all(p["n"] > 0 for p in pads)
        fn = [p["fn"] + self.rng.normal(0, 0.15) for p in pads]
        ft = [p["ft"] + self.rng.normal(0, 0.15) for p in pads]
        rel = st.rel_cube(sim)
        true_speed = float(np.linalg.norm(rel - self.prev_rel)) / dt * 1000 if self.prev_rel is not None else 0.0
        if not (both and self.use_slip_speed):
            meas_speed = 0.0
            self.marker_buf, self.marker_lp = [], 0.0
        elif self.slip_model == "ideal":
            meas_speed = max(0.0, true_speed + self.rng.normal(0, 2.0))
        else:                                                   # marker: delayed, low-passed, noisier, dead-zoned
            self.marker_buf.append(true_speed)
            delayed = self.marker_buf[-1 - self.marker_delay_ticks] if len(self.marker_buf) > self.marker_delay_ticks else 0.0
            self.marker_buf = self.marker_buf[-(self.marker_delay_ticks + 1):]
            a = min(1.0, dt / 0.02)
            self.marker_lp += a * (delayed - self.marker_lp)
            m = self.marker_lp + self.rng.normal(0, 4.0)
            meas_speed = m if m > 3.0 else 0.0
        opening = float(sim.gripper_opening or 0.0)
        o_rate = (opening - self.prev_open) / dt if self.prev_open is not None else 0.0
        holding = both and float(getattr(sim, "grip_cmd", -1)) > 0
        # wrist load: relative change of the vertical wrist force from the tared carried load (only once a load is tared)
        fz = float(reaction[2])
        cz = float(carry[2]) if carry is not None else 0.0
        load_change = abs(fz - cz) / abs(cz) if (holding and abs(cz) > 0.5) else 0.0
        ratio = max(ft) / max(min(fn), 0.3) if both else 0.0
        if not both:
            self.ratio_ema = None
        rise = ratio - self.ratio_ema if self.ratio_ema is not None else 0.0
        self.ratio_ema = ratio if self.ratio_ema is None else self.ratio_ema + (ratio - self.ratio_ema) * min(1.0, dt / 1.0)
        self.rel_hist = (self.rel_hist + [rel.copy()])[-11:] if both else []
        creep = float(np.linalg.norm(self.rel_hist[-1] - self.rel_hist[0])) * 1000 if len(self.rel_hist) > 1 else 0.0
        # slow camera: drop of the object below the hand since the hold began
        drop_true = 0.0
        if holding:
            if self.vis_ref is None:
                self.vis_ref = float(rel[2])
            drop_true = (self.vis_ref - float(rel[2])) * 1000
        else:
            self.vis_ref = None
        ts_, val, prev = self.vis_last
        if t - ts_ >= self.vision_dt:
            self.vis_last = (t, drop_true + self.rng.normal(0, 3.0), val)      # deliver the previous sample: one sample of delay
        vis = self.vis_last[2] if holding else 0.0
        per = 0.0
        if holding:
            if self.last_period is None:
                self.last_period = t
            elif t - self.last_period >= self.period_s:
                self.last_period, per = t, 1.0
        else:
            self.last_period = None
        self.v = {
            "tactile.slip_speed": round(meas_speed, 2),
            "tactile.shear_ratio": round(ratio, 3), "tactile.shear_rise": round(rise, 3),
            "tactile.fn_min": round(min(fn), 3) if both else 0.0,
            "wrist.load_change": round(load_change, 3),
            "proprio.opening_rate": round(o_rate, 4),
            "vision.obj_drop_mm": round(vis, 2),
            "schedule.periodic": per,
            "holding": holding, "both_pads": both, "opening": round(opening, 4),
            "truth_slip_speed": round(true_speed, 2), "truth_slipping": bool(both and (true_speed > TRUTH_SLIP_MM_S or creep > TRUTH_SLIP_MM)),
            "truth_pulse": bool(sim.task_state.get("pulse_active")), "t": round(t, 3),
        }
        self.prev_rel, self.prev_open, self.prev_t = rel, opening, t
        return self.v

    def summary_line(self, win: Dict[str, float]) -> str:
        """One line per primitive for the agent (all arms): the tactile and grip readings it may reason about."""
        return (f"tactile: max slip speed {win.get('max_slip', 0):.0f} mm/s, max shear ratio {win.get('max_shear', 0):.2f}, "
                f"pad normal force now {self.v.get('tactile.fn_min', 0):.1f} N, object between pads: "
                f"{'yes' if self.v.get('both_pads') else 'no'}")
