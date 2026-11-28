# results/a002/

A/B-002 task buckets ([configs/a002.yaml](../../configs/a002.yaml)), GLM-5.3, RunPod CPU pod, commit `2a022d1`; door_latch
B1 session 0 rerun at `53a23a4` after a runner crash (kept on the volume as `crashed_B1_s0_keyerror`). All 5 buckets
complete. `ab_decisions.json` is the exact output of `scripts/forceharness/analyze_ab.py`; `per_session.csv` is a column
subset of its per-session table.

Notes (not part of the pre-registered output):
- peg_in_hole_hard_ood "supports" for A and B: B1, with no routines, was cheaper than A1 in both sessions, and A1 ran no
  routine in session 1, so an unlucky A0 arm is the likely cause. Inside A1 session 0, test attempts with routines took
  3 model calls instead of 7-12.
- weight_sort B "contradicts" means no arm made a false claim, so there was nothing to reduce.
- Pooled sign tests over 10 bucket-sessions (descriptive): A1 used fewer practice tokens than A0 in 7 of 10 (p 0.34);
  B1 had fewer false claims than A0 in 5, never more, 5 ties (p 0.06). In the peg pilot (B-001) B1 had more.
- Raw runs: `archive/a002_runs.tgz` on RunPod volume 59wzjepkqi. Its sha256 does not match the one the uploading pod
  computed; gzip's CRC check passes, the tar extracts cleanly and all 31 session logs parse, so the data is treated as
  intact, with that caveat.
