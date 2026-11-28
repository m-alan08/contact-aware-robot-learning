# results/a001/

A-001 (routines vs notes) and B-001 (surface line vs original result) on `peg_in_hole_hard`, GLM-5.3, run on a RunPod
CPU pod at commit `748c8e2` (A0, A1) and `4574795` (B1). Pilot sessions 1-3; session 0 is the implementation check.

| File | What |
|---|---|
| `per_session.csv` | A0 and A1 per session (practice cost, held-out success, false claims, routine counts); `analyze_a001.py` |
| `decision.json` | A-001 pre-registered rule on sessions 1-3 (`analyze_a001.py --pilot 1 2 3`, sha256 `5f11c045...`) |
| `b001_decision.json` | B-001 rule (B1 vs A0) plus ground-truth depth before release; `analyze_ab.py` functions |
| `library_A1_sessions3.json` | The only routine any A1 agent defined (practice attempt 2 of session 3) |

Raw transcripts and per-attempt rows stay on the RunPod volume archive (see WORKSPACE.md).
