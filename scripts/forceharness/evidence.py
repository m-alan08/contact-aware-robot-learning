"""Track B, condition B1: one line per primitive result giving progress relative to the highest surface touched from above.

Uses only what the harness already measured and the model could reconstruct: the tool height at the highest
contact_start event whose reaction is mainly +z (the top surface touched from above so far), and this primitive's end
position. No ground truth is read. (The most recent contact is not used: on peg_in_hole_hard it is usually the jam or
the hole bottom, which reads ~0 mm for successes and failures alike in the recorded traces.)
"""
from __future__ import annotations

from typing import List, Optional, Tuple


def top_contact(reports: List) -> Optional[Tuple[float, int, str]]:
    """(tool z, primitives ago, primitive name) of the highest downward contact so far, or None."""
    best = None
    for i, r in enumerate(reports):
        for e in r.events:
            if e.kind == "contact_start" and "+z" in e.detail and e.pos is not None and (best is None or e.pos[2] > best[0]):
                best = (float(e.pos[2]), len(reports) - 1 - i, r.primitive)
    return best


def surface_line(reports: List) -> str:
    """reports: this attempt's reports so far, the current primitive's last."""
    ref = top_contact(reports)
    if ref is None:
        return "surface reference: no downward contact measured yet in this attempt"
    z, ago, prim = ref
    d = z - float(reports[-1].end_pos[2])
    when = "this primitive" if ago == 0 else f"{prim}, {ago} primitive{'s' if ago > 1 else ''} ago"
    return (f"surface reference: tool ends {abs(d) * 1000:.0f} mm {'below' if d >= 0 else 'ABOVE'} the highest surface "
            f"touched from above (tool z {z:.3f} m, during {when})")
