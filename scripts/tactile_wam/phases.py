"""Contact-phase labels and window selection (pure numpy).

The labels are HINDSIGHT (two-sided, whole episode): they choose where to place analysis windows and how to
group results. They are never model inputs.

  contact(t) = deformation(t) above an on/off hysteresis, where deformation is the mean |GelSight_t - reference| / 255
  against the episode's first frame (before contact), smoothed with a centred window.
Phases: pre (within `pre` frames before an onset, no contact), onset (from onset to onset + `onset_len`), sustained
(in contact, at least `onset_len` after onset and `loss_len` before loss), loss (from loss - loss_len to loss),
recovery (a re-contact within `recovery_gap` frames after a loss), free (everything else).
In simulation, the same labels come from the simulator's contact state instead (stored as `contact` in the episode).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

PHASES = ("free", "pre", "onset", "sustained", "loss", "recovery")


def deformation(frames: List[np.ndarray], ref: Optional[np.ndarray] = None) -> np.ndarray:
    r = (frames[0] if ref is None else ref).astype(np.int16)
    return np.array([np.abs(f.astype(np.int16) - r).mean() / 255.0 for f in frames])


def contact_mask(x: np.ndarray, on: Optional[float] = None, off: Optional[float] = None, smooth: int = 5) -> np.ndarray:
    xs = np.convolve(x, np.ones(smooth) / smooth, mode="same")
    head = xs[: max(5, len(xs) // 10)]                         # the episode start is taken as contact-free
    base, noise, top = np.median(head), np.std(head) + 1e-12, np.quantile(xs, 0.99)
    on = base + max(6 * noise, 0.3 * (top - base)) if on is None else on
    off = base + max(3 * noise, 0.15 * (top - base)) if off is None else off
    m, state = np.zeros(len(xs), bool), False
    for t, v in enumerate(xs):
        state = (v > on) if not state else (v > off)
        m[t] = state
    return m


def label(contact: np.ndarray, pre: int = 15, onset_len: int = 15, loss_len: int = 10, recovery_gap: int = 60) -> np.ndarray:
    c = np.asarray(contact, bool)
    T = len(c)
    lab = np.array(["free"] * T, dtype=object)
    ons = [t for t in range(1, T) if c[t] and not c[t - 1]] + ([0] if c[0] else [])
    offs = [t for t in range(1, T) if not c[t] and c[t - 1]]
    for t in range(T):
        if c[t]:
            lab[t] = "sustained"
    for o in sorted(ons):
        lab[max(0, o - pre):o] = [("pre" if not c[i] else lab[i]) for i in range(max(0, o - pre), o)]
        lab[o:min(T, o + onset_len)] = [("onset" if c[i] else lab[i]) for i in range(o, min(T, o + onset_len))]
    for f in offs:
        lab[max(0, f - loss_len):f] = [("loss" if c[i] else lab[i]) for i in range(max(0, f - loss_len), f)]
        nxt = [o for o in ons if f < o <= f + recovery_gap]
        if nxt:
            o = nxt[0]
            lab[o:min(T, o + onset_len)] = "recovery"
    return lab


def onset_of(contact: np.ndarray, t: int) -> Optional[int]:
    """The most recent onset at or before t (None if not in or after contact)."""
    c = np.asarray(contact, bool)
    ons = [i for i in range(1, t + 1) if c[i] and not c[i - 1]]
    return ons[-1] if ons else (0 if c[0] and c[: t + 1].all() else None)


def select_windows(labels: np.ndarray, per_phase: int, min_t: int, max_t: int, rng: np.random.Generator) -> Dict[str, List[int]]:
    """Up to per_phase window times per phase, spread over each phase's frames, inside [min_t, max_t]."""
    out = {}
    for p in PHASES:
        idx = np.where((labels == p) & (np.arange(len(labels)) >= min_t) & (np.arange(len(labels)) <= max_t))[0]
        if len(idx) == 0:
            out[p] = []
            continue
        take = idx[np.linspace(0, len(idx) - 1, min(per_phase, len(idx))).round().astype(int)]
        out[p] = sorted(set(int(x) for x in take))
    return out


def reference_frame(contact: np.ndarray) -> int:
    """A pre-contact frame index: the last frame before the first onset (0 if the episode starts in contact)."""
    c = np.asarray(contact, bool)
    first = next((t for t in range(len(c)) if c[t]), None)
    return 0 if not first else first - 1


def proprio_contact(state: np.ndarray, mode: str, closed_low: bool = True) -> np.ndarray:
    """An INDEPENDENT contact proxy from proprioception (no tactile input), for cross-checking the GelSight labels on
    recorded data. VTAM state layout: 6 joints, gripper, TCP xyz (mm), rot6d (scripts/vtam/NOTES.md).
      gripper  grasping tasks (chip): in contact while the gripper is closed and no longer closing.
      tcp_z    tool-held surface tasks (wipe): in contact while the TCP is within 3 mm of its episode minimum height.
    Both are proxies with their own errors (a closed gripper can be empty; a low TCP need not touch), so they are a
    second opinion, not ground truth. In simulation use the simulator's contact or geometry state instead."""
    s = np.asarray(state, float)
    if mode == "gripper":
        g = s[:, 6]
        lo, hi = np.quantile(g, 0.05), np.quantile(g, 0.95)
        closed = (g < lo + 0.3 * (hi - lo)) if closed_low else (g > hi - 0.3 * (hi - lo))   # check the sign convention per dataset
        still = np.r_[True, np.abs(np.diff(g)) < 0.02 * (hi - lo + 1e-9)]
        return closed & still
    if mode == "tcp_z":
        z = s[:, 9]
        return z < np.min(z) + 3.0
    raise ValueError(mode)


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two binary label sequences."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
