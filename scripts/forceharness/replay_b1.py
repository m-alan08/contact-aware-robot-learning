"""Replay saved reports through the B1 surface line (CPU): the depth B1 would have shown at release vs the outcome.

  python scripts/forceharness/replay_b1.py RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

from forceharness.primitives.report import ContactReport

import evidence as ev

for run in sys.argv[1:]:
    for d in sorted(Path(run).glob("transcripts/*/transcripts/*/")):
        rec = json.loads((d / "record.json").read_text())
        reps = [ContactReport.from_dict(r) for r in json.loads((d / "reports.json").read_text())]
        rel = [i for i, r in enumerate(reps) if r.primitive == "release"]
        i = rel[-1] if rel else len(reps) - 1
        line = ev.surface_line(reps[:i + 1]) if reps else "no reports"
        depth = reps[i - 1].truth["task"]["depth_mm"] if i > 0 else None     # ground truth just before release (evaluation only)
        print(f"{Path(run).name:14s} {d.parent.parent.name:9s} {rec['seed']} success={int(rec['success'])} "
              f"claim={rec['claimed_success']} true_depth_before_release={depth} | {line}")
