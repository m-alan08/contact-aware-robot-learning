"""Compact per-attempt trace table from saved ForceHarness reports (Track B: find failure patterns on CPU).

  python scripts/forceharness/traces.py RUN_DIR [RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

for run in sys.argv[1:]:
    for d in sorted(Path(run).glob("transcripts/*/transcripts/*/")):
        rec = json.loads((d / "record.json").read_text())
        reps = json.loads((d / "reports.json").read_text())
        seq = []
        for r in reps:
            ev = "".join(e["kind"][0] for e in r["events"]) or "-"
            seq.append(f"{r['primitive'][:6]}:{r['termination'][:8]}:dz{r['actual_disp'][2]*100:+.1f}:z{r['end_pos'][2]:.3f}:{ev}")
        t = rec["truth"]
        print(f"{Path(run).name} {d.parent.parent.name} seed {rec['seed']} {'S' if rec['success'] else '-'} "
              f"claim={rec['claimed_success']} truth={t}\n   " + " | ".join(seq))
