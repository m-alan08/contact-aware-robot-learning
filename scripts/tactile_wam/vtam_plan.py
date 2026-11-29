"""CPU planning for the VTAM temporal runs (scripts/vtam/temporal.py): phase-selected windows and, for each window
and intervention, the frame indices each view reads and the state index of the history token. Pure numpy, testable
without the model.

VTAM reads 4 memory frames per view at t - stride * [3, 2, 1, 0] (stride 20 in every C-series run), and the history
token holds state_t (scripts/vtam/NOTES.md). The gelsight view is the last view.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

import interventions as iv
import phases as ph


def plan_episode(deform: np.ndarray, M: int, stride: int, A: int, per_phase: int, max_delay: int, seed: int = 0):
    """Window times per phase for one episode, from its GelSight deformation trace."""
    contact = ph.contact_mask(deform)
    lab = ph.label(contact)
    min_t = (M - 1) * stride + max_delay              # every delayed index stays inside the episode
    max_t = len(deform) - 1 - A                       # the 54-step ground-truth chunk stays inside the episode
    sel = ph.select_windows(lab, per_phase, min_t, max_t, np.random.default_rng(seed))
    return dict(contact=contact, labels=lab, ref=ph.reference_frame(contact),
                windows=[(t, p) for p, ts in sel.items() for t in ts])


def indices(t: int, M: int, stride: int, spec: iv.Spec, views: Sequence[str], tac_view: str, cam_view: str,
            ref: int, onset) -> Dict[str, object]:
    """Per-view memory indices and the history-token state index for one window under one intervention."""
    mem = t - stride * np.arange(M - 1, -1, -1)
    by_view = {v: mem.copy() for v in views}
    state_t = t
    if spec.kind not in ("native", "donor"):
        if spec.modality == "proprio":
            state_t = int(t - spec.d) if spec.kind == "delay" else int(min(t, (onset - 1) if onset is not None else mem[0]))
        else:
            targets = {"tactile": [tac_view], "camera": [cam_view], "vision": [v for v in views if v != tac_view],
                       "touchvision": list(views)}[spec.modality]
            for v in targets:
                by_view[v] = iv.remap(mem, spec, ref, onset)
    for v in views:
        assert (by_view[v] <= t).all(), "no future frames"
    return dict(mem=by_view, state_t=state_t)


def phase_donors(win: List[dict]) -> List[int]:
    """For each window, a window of the same phase in a different episode (closest relative position within the
    phase list), else any other episode. Used by the internal activation (buffer-row) arms."""
    out = []
    for i, w in enumerate(win):
        same = [j for j, v in enumerate(win) if v["ep"] != w["ep"] and v["phase"] == w["phase"]]
        pool = same or [j for j, v in enumerate(win) if v["ep"] != w["ep"]]
        out.append(min(pool, key=lambda j: (abs(win[j]["t"] - w["t"]), j)) if pool else i)
    return out
