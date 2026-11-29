"""Temporal interventions on observation streams (tactile, camera, proprio), shared by the VTAM open-loop runner
(scripts/vtam/temporal.py) and the N0-TWAM closed-loop policy (univtac_twam_policy.py). Pure numpy.

Two forms of the same operators:
  * index remaps for open loop, where the model reads a window of frame indices (VTAM: memory frames at t - 20 * [3, 2, 1, 0]);
  * causal stream transforms for closed loop, where frames arrive one at a time and nothing from the future exists.

Each operator carries a ``realism`` tag. The tags say how far its input leaves the training distribution, and every
analysis reports them next to the effect:
  naturalistic   a sensor fault that real systems show (latency, a stuck sensor, a reading as if not in contact).
                 The intervened stream is a real stream from the same episode, only misaligned in time or frozen.
  cross_episode  real frames from another episode at the same phase (the C-series donor logic).
  unnatural      breaks temporal coherence (shuffled order). Kept as a contrast, never a primary result.

Operators (``kind``):
  delay        every frame of the modality comes from d steps earlier (sensor latency)
  freeze       the modality stops updating at an anchor time (stuck sensor), e.g. the last pre-contact frame
  no_contact   every frame is the episode's reference frame, captured before any contact
  stale_cur    only the current frame is replaced by the frame d steps earlier; the history is untouched
  no_hist      the history frames are replaced by the current frame; the current frame is untouched
  ref_frame_j  only memory slot j (0 = oldest) is replaced by the reference frame (recent vs older frames)
  shuffle      the memory slots are reversed (temporal order destroyed, content kept)
  noise        (stream) additive Gaussian pixel noise, sigma in grey levels (sensor degradation; seeded per stream)
  gain         (stream) multiplicative illumination change (sensor degradation, e.g. LED ageing)
  occlude      (stream) a grey band over the lower `level` fraction of the image (rendering-level occlusion of the
               workspace in a camera view; not a physical occluder)
"""
from __future__ import annotations

import dataclasses
from collections import deque
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REALISM = {"native": "none", "delay": "naturalistic", "freeze": "naturalistic", "no_contact": "naturalistic",
           "stale_cur": "naturalistic", "no_hist": "naturalistic", "ref_frame": "naturalistic",
           "shuffle": "unnatural", "donor": "cross_episode", "noise": "sensor_degradation", "gain": "sensor_degradation",
           "occlude": "visual_occlusion"}


@dataclasses.dataclass(frozen=True)
class Spec:
    kind: str                       # one of REALISM, or ref_frame with slot
    modality: str = "tactile"       # tactile | camera (one RGB view) | vision (all RGB views) | touchvision (all views) | proprio
    d: int = 0                      # delay / staleness in frames
    slot: int = -1                  # ref_frame: which memory slot
    anchor: str = "onset"           # freeze: onset (last pre-contact frame) | window (freeze at the window's oldest frame)
    level: float = 0.0              # noise: sigma (grey levels); gain: factor

    @property
    def name(self) -> str:
        extra = {"delay": f"{self.d}", "stale_cur": f"{self.d}", "ref_frame": f"{self.slot}", "freeze": self.anchor,
                 "noise": f"{self.level:g}", "gain": f"{self.level:g}", "occlude": f"{self.level:g}"}.get(self.kind, "")
        return f"{self.modality}:{self.kind}" + (f"_{extra}" if extra else "")

    @property
    def realism(self) -> str:
        return REALISM[self.kind]


def remap(mem: Sequence[int], spec: Spec, ref: int, onset: Optional[int]) -> np.ndarray:
    """Open loop: the frame indices the intervened modality reads instead of ``mem`` (memory slots, oldest first,
    current last). ``ref`` is a pre-contact frame index; ``onset`` the window's contact onset (or None).
    Indices are clipped at 0. Never returns an index later than the window's current frame (no future frames)."""
    m = np.asarray(mem, int).copy()
    t = int(m[-1])
    k = spec.kind
    if k == "native":
        out = m
    elif k == "delay":
        out = m - spec.d
    elif k == "freeze":
        a = (onset - 1) if (spec.anchor == "onset" and onset is not None and onset <= t) else int(m[0])
        out = np.minimum(m, a)
    elif k == "no_contact":
        out = np.full_like(m, ref)
    elif k == "stale_cur":
        out = m.copy(); out[-1] = t - spec.d
    elif k == "no_hist":
        out = np.full_like(m, t)
    elif k == "ref_frame":
        out = m.copy(); out[spec.slot] = ref
    elif k == "shuffle":
        out = m[::-1].copy()
    else:
        raise ValueError(f"remap does not handle {k!r} (donor is handled by the caller)")
    out = np.clip(out, 0, t)
    assert (out <= t).all()
    return out


class StreamIntervention:
    """Closed loop: transform frames as they arrive (frame index t increases by 1 per call). Causal by construction:
    the output at t is always a frame received at or before t."""

    def __init__(self, spec: Spec, max_delay: int = 256):
        self.spec = spec
        self.buf: deque = deque(maxlen=max(max_delay, spec.d) + 1)
        self.ref = None              # first frame of the episode (before any contact; the caller may set it explicitly)
        self.frozen = None
        self.t = -1

    def reset(self):
        self.buf.clear(); self.ref = None; self.frozen = None; self.t = -1

    def __call__(self, frame, in_contact: Optional[bool] = None, triggered: bool = False):
        """frame: the true observation at this step. in_contact: the sensor-level contact flag (for freeze at onset).
        triggered: freeze now (an explicit anchor from the experiment script)."""
        self.t += 1
        if self.ref is None:
            self.ref = frame
        self.buf.append(frame)
        k = self.spec.kind
        if k == "native":
            return frame
        if k == "delay":
            return self.buf[max(0, len(self.buf) - 1 - self.spec.d)]
        if k == "no_contact":
            return self.ref
        if k == "occlude":
            f = np.array(frame, copy=True)
            h = f.shape[0]
            f[int(round(h * (1 - self.spec.level))):] = 128
            return f
        if k in ("noise", "gain"):
            f = np.asarray(frame, np.float32)
            if k == "noise":
                if not hasattr(self, "rng"):
                    self.rng = np.random.default_rng(0)
                f = f + self.rng.normal(0, self.spec.level, f.shape)
            else:
                f = f * self.spec.level
            return np.clip(f, 0, 255).astype(np.asarray(frame).dtype)
        if k == "freeze":
            if self.frozen is None and (triggered or (self.spec.anchor == "onset" and in_contact)):
                self.frozen = self.buf[-2] if len(self.buf) >= 2 else frame   # the last frame before the trigger
            return frame if self.frozen is None else self.frozen
        raise ValueError(f"{k!r} is a window-level operator; in closed loop use delay / freeze / no_contact / noise / gain")


def plan(modalities=("tactile", "camera", "proprio"), delays=(3, 6, 15, 30), slots=(0, 1, 2, 3)) -> List[Spec]:
    """Delays and staleness are whole GelSight updates (10 Hz sensor recorded at 30 Hz: 3 frames = 1 update):
    3, 6, 15, 30 frames = 0.1, 0.2, 0.5, 1.0 s (audit_e1.py)."""
    """The pre-registered open-loop intervention set (docs/tactile_wam/PAPER_PLAN.md, E1). Identical operators on
    every modality give the matched controls. Proprio has one sample per window (VTAM's history token is state_t),
    so only delay and freeze apply to it."""
    out = [Spec("native")]
    for mod in modalities:
        if mod == "proprio":
            out += [Spec("delay", mod, d=d) for d in delays] + [Spec("freeze", mod)]
            continue
        out += [Spec("delay", mod, d=d) for d in delays]
        out += [Spec("freeze", mod), Spec("freeze", mod, anchor="window"), Spec("no_contact", mod), Spec("no_hist", mod),
                Spec("shuffle", mod)]
        out += [Spec("stale_cur", mod, d=d) for d in (15, 30)]
        out += [Spec("ref_frame", mod, slot=j) for j in slots]
    return out + factorial()


FACTORIAL_OPS = (dict(kind="no_contact"), dict(kind="freeze"), dict(kind="delay", d=15))


def factorial() -> List[Spec]:
    """2x2 modality factorial for each operator: touch alone (in plan() already), all vision, and both. 'vision'
    covers every RGB view, so a second camera cannot stand in for the intervened one."""
    return [Spec(o["kind"], mod, d=o.get("d", 0)) for o in FACTORIAL_OPS for mod in ("vision", "touchvision")]
