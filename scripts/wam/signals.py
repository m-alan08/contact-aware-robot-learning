"""CPU: per-frame scheduling signals for schedule_eval.py from a released LeRobot episode parquet (VTAM layout).

  python scripts/wam/signals.py EPISODE.parquet --out ep_signals.npz [--tactile gelsight --camera realsense_0]

Writes touch_change, camera_change, proprio_change (causal: each uses frames t-1 and t only) and onset (PRIVILEGED,
hindsight: a two-sided detector over the whole episode, for the ceiling and for scoring windows, never a trigger).
Signals follow Dream-Tac's tactile change (2606.08737): mean absolute difference of consecutive frames / 255, on the
GelSight view and, as the same-size control, on one RGB view. proprio_change = |state[t, :7] - state[t-1, :7]|
(joints + gripper; VTAM state layout: 6 joints, gripper, TCP xyz, rot6d; scripts/vtam/NOTES.md). The images are read
as stored in the parquet (PNG bytes, the same field scripts/vtam/pilot.py reads).

Merge the result with the GPU per-frame chunk dump (chunks_<k>, recorded) into the .npz that schedule_eval.py reads.
"""
from __future__ import annotations

import argparse
import io

import numpy as np


def frame_change(frames) -> np.ndarray:
    """Mean |frame_t - frame_{t-1}| / 255 per frame (0 at t = 0). frames: list of HxWxC uint8 arrays."""
    out = np.zeros(len(frames))
    for t in range(1, len(frames)):
        out[t] = np.abs(frames[t].astype(np.int16) - frames[t - 1].astype(np.int16)).mean() / 255.0
    return out


def hindsight_onsets(touch, smooth=5, k_on=3.0, min_gap=30):
    """PRIVILEGED contact onsets: centred moving average (uses future frames), robust z-score above k_on, rising edges
    at least min_gap frames apart."""
    x = np.convolve(touch, np.ones(smooth) / smooth, mode="same")
    med, mad = np.median(x), np.median(np.abs(x - np.median(x))) + 1e-12
    z = (x - med) / (1.4826 * mad)
    on, last = [], -10 ** 9
    for t in range(1, len(z)):
        if z[t] > k_on >= z[t - 1] and t - last >= min_gap:
            on.append(t); last = t
    return np.asarray(on, int)


def main():
    import pandas as pd
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet"); ap.add_argument("--out", required=True)
    ap.add_argument("--tactile", default="gelsight"); ap.add_argument("--camera", default="realsense_0")
    a = ap.parse_args()
    df = pd.read_parquet(a.parquet, columns=["state", a.tactile, a.camera])
    dec = lambda col: [np.array(Image.open(io.BytesIO(v["bytes"]))) for v in df[col]]
    touch, cam = frame_change(dec(a.tactile)), frame_change(dec(a.camera))
    state = np.stack(df["state"].to_numpy()).astype(np.float32)
    prop = np.r_[0.0, np.linalg.norm(np.diff(state[:, :7], axis=0), axis=1)]
    np.savez(a.out, touch_change=touch, camera_change=cam, proprio_change=prop, state=state, onset=hindsight_onsets(touch))
    print(f"{a.out}: T={len(touch)}, onsets={hindsight_onsets(touch).tolist()}")


if __name__ == "__main__":
    main()
