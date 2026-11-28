"""Track B, condition B1: one line per primitive result giving progress relative to the last measured surface.

Uses only what the harness already measured and the model could reconstruct: the tool position at the most recent
contact_start event whose reaction is mainly +z (something pushed back from below), and this primitive's end position.
No ground truth is read.
"""
from __future__ import annotations

from typing import List, Optional, Tuple


def last_down_contact(reports: List) -> Optional[Tuple[float, int, str]]:
    """(tool z at the contact, primitives ago, primitive name) of the most recent downward contact, or None."""
    for i in range(len(reports) - 1, -1, -1):
        evs = [e for e in reports[i].events if e.kind == "contact_start" and "+z" in e.detail and e.pos is not None]
        if evs:
            return float(evs[-1].pos[2]), len(reports) - 1 - i, reports[i].primitive
    return None


def surface_line(reports: List) -> str:
    """reports: this attempt's reports so far, the current primitive's last."""
    ref = last_down_contact(reports)
    if ref is None:
        return "surface reference: no downward contact measured yet in this attempt"
    z, ago, prim = ref
    d = z - float(reports[-1].end_pos[2])
    when = "this primitive" if ago == 0 else f"{prim}, {ago} primitive{'s' if ago > 1 else ''} ago"
    return (f"surface reference: tool ends {abs(d) * 1000:.0f} mm {'below' if d >= 0 else 'ABOVE'} the last downward "
            f"contact (tool z {z:.3f} m, measured during {when})")
