"""Interventions on a UniVTAC observation dict, per control step (for policies that read the observation every step,
such as UniVTAC's ACT). The same causal stream operators as the N0-TWAM adapter (interventions.StreamIntervention).

Modalities: tactile -> tactile.{left,right}_tactile.<key>; vision -> observation.{head,wrist}.rgb (all views);
proprio -> embodiment.joint (delay / freeze only). A factorial arm lists several entries (e.g. tactile and vision).
"""
from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np

import interventions as iv

TACTILE = (("tactile", "left_tactile"), ("tactile", "right_tactile"))
VISION = (("observation", "head"), ("observation", "wrist"))


class ObsIntervention:
    def __init__(self, entries: List[Dict], tactile_keys=("rgb", "rgb_marker"), contact_depth_mm: float = 0.5):
        self.specs = [iv.Spec(e["kind"], {"camera": "vision"}.get(e.get("modality", "tactile"), e.get("modality", "tactile")),
                              d=int(e.get("d", 0)), anchor=e.get("anchor", "onset"), level=float(e.get("level", 0.0)))
                      for e in entries]
        self.tactile_keys, self.depth_mm = tuple(tactile_keys), contact_depth_mm
        self.streams: Dict = {}

    def reset(self):
        self.streams = {}

    def contact(self, obs):
        try:
            d = [np.asarray(_np(obs[r][c]["depth"])) for r, c in TACTILE]
        except (KeyError, TypeError):
            return None
        far = max(float(x.max()) for x in d)
        return bool(any(far - float(x.min()) > self.depth_mm for x in d))

    def __call__(self, obs):
        if not self.specs:
            return obs
        out = copy.copy(obs)
        con = self.contact(obs)
        for i, s in enumerate(self.specs):
            if s.modality == "tactile":
                slots = [(r, c, k) for r, c in TACTILE for k in self.tactile_keys]
            elif s.modality == "vision":
                slots = [(r, c, "rgb") for r, c in VISION]
            else:
                slots = [("embodiment", None, "joint")]
            for r, c, k in slots:
                src = obs[r] if c is None else obs[r].get(c, {})
                if k not in src:
                    continue
                st = self.streams.setdefault((i, r, c, k), iv.StreamIntervention(s))
                val = st(src[k], in_contact=con)
                out[r] = dict(out[r]) if out[r] is obs[r] else out[r]
                if c is None:
                    out[r][k] = val
                else:
                    out[r][c] = dict(out[r][c]) if out[r].get(c) is obs[r].get(c) else out[r][c]
                    out[r][c][k] = val
        return out


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else x
