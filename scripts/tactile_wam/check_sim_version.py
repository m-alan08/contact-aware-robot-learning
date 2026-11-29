"""Which UniVTAC dataset version (Isaac Sim 4.5 or 5.1) did N0-TWAM's UniVTAC checkpoints train on? CPU, data only.

N0-TWAM's released norm reports (`norm/<task>.norm_stat_raw_report.json`) give, per task, the exact number of action
rows its builder sampled (`samples`) and raw q01/q99 of the delta actions. Both are deterministic functions of the
training episodes:
  frames  = len(hdf5 "embodiment/ee") per episode (convert_univtac_single_rot6d.py: one LeRobot row per HDF5 frame);
  frame_ids = round(i * 30 / 10) = 3i (encode_lerobot_n0_latents.py, 30 -> 10 fps), possibly without the last id;
  latent frames L = (len(frame_ids) - 1) // 4 + 1, anchors at frame_ids[4k] = 12k;
  samples = sum over k = 1 .. L-1 of min(12, frames - 12(k-1))   (script/build_task_pool.py collect_samples).
The version whose HDF5 files reproduce `samples` (and the quantiles) on every task is the training version.

  python scripts/tactile_wam/check_sim_version.py --norm <n0-twam-univtac-delta>/norm --data <UniVTAC-data-root> \\
      --tasks insert_hole pull_out_key insert_HDMI [--max-episodes 20]
<UniVTAC-data-root> holds isaac45/<task>/hdf5/*.hdf5 and isaac51/<task>/hdf5/*.hdf5 (data/download.sh --task <t> --version 45|51).
With --max-episodes the total is extrapolated (100 / n) and only quantiles stay exact; prefer full tasks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def samples_for(frames: int, drop_last_id: bool) -> int:
    n_ids = len(range(0, frames, 3)) - (1 if drop_last_id else 0)
    L = (n_ids - 1) // 4 + 1 if n_ids > 0 else 0
    return sum(min(12, frames - 12 * (k - 1)) for k in range(1, L) if 12 * (k - 1) < frames)


def quat_to_rot6d(q):
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    m = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return m[:, :2].T.reshape(-1)


def episode(path):
    import h5py
    with h5py.File(path, "r") as h:
        ee, joint = h["embodiment/ee"][:], h["embodiment/joint"][:]
    s10 = np.concatenate([ee[:, :3], np.stack([quat_to_rot6d(q) for q in ee[:, 3:7]]), joint[:, 7:8]], axis=1)
    deltas = []
    for k in range(1, (len(range(0, len(ee), 3)) - 1) // 4 + 1):
        a = 12 * (k - 1)
        if a >= len(ee):
            break
        t = s10[a:a + 12].copy()
        t[:, :9] -= s10[a, :9]
        deltas.append(t)
    return len(ee), (np.concatenate(deltas) if deltas else np.zeros((0, 10)))


def check(norm_dir: Path, data_root: Path, tasks, max_eps=None):
    out = {}
    for t in tasks:
        rep = json.loads((norm_dir / f"{t}.norm_stat_raw_report.json").read_text())
        row = dict(reported_samples=rep["samples"], reported_episodes=rep["episodes"])
        for v in ("isaac45", "isaac51"):
            files = sorted((data_root / v / t / "hdf5").glob("*.hdf5"), key=lambda p: (len(p.stem), p.stem))
            if not files:
                row[v] = None
                continue
            files = files[:max_eps] if max_eps else files
            fr, ds = zip(*[episode(f) for f in files])
            scale = rep["episodes"] / len(files)
            pred = {k: round(scale * sum(samples_for(n, k) for n in fr)) for k in (False, True)}
            D = np.concatenate(ds)
            q01, q99 = np.quantile(D, 0.01, axis=0), np.quantile(D, 0.99, axis=0)
            rq01, rq99 = np.array(rep["q01_raw"][:10]), np.array(rep["q99_raw"][:10])
            span = np.maximum(rq99 - rq01, 1e-6)
            row[v] = dict(episodes_read=len(files), frames_total=int(sum(fr)), predicted_samples=pred,
                          samples_rel_err=min(abs(p - rep["samples"]) / rep["samples"] for p in pred.values()),
                          quantile_err=float(np.median(np.r_[np.abs(q01 - rq01), np.abs(q99 - rq99)] / np.r_[span, span])))
        cands = [v for v in ("isaac45", "isaac51") if row.get(v)]
        row["closer"] = min(cands, key=lambda v: (row[v]["samples_rel_err"], row[v]["quantile_err"])) if cands else None
        out[t] = row
    votes = [r["closer"] for r in out.values() if r["closer"]]
    out["verdict"] = dict(votes=votes, version=(votes[0] if votes and len(set(votes)) == 1 else "inconsistent"),
                          rule="exact or <1% samples error and the lower quantile error on every task; otherwise ask the authors")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--tasks", nargs="+", default=["insert_hole", "pull_out_key", "insert_HDMI"])
    ap.add_argument("--max-episodes", type=int)
    a = ap.parse_args()
    print(json.dumps(check(Path(a.norm), Path(a.data), a.tasks, a.max_episodes), indent=1))


if __name__ == "__main__":
    main()
