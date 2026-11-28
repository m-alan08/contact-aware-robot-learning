"""Peel provenance check (CPU): do the released *_tcp_in_state episodes match the normalization stats each checkpoint
was trained with? Per task and per dim: fraction of recorded values outside the config's [q01, q99] (about 0.02 on
training-distribution data). Actions: the 7 recorded dims only (the stats have 10; 3 force dims are not released).

  VTAM_ROOT=... python provenance.py --data_root /workspace/assets/data --tasks chip peel wipe --out FILE
"""
import argparse, glob, json, os

import numpy as np
import pandas as pd
import yaml

CFG = {"chip": "chip_pick_and_place", "peel": "cucumber_peeling", "wipe": "whiteboard_wiping"}


def check(vtam, data_root, task):
    cfg = yaml.safe_load(open(os.path.join(vtam, "configs/real_world", CFG[task], "stage2_vtam.yaml")))["data"]["val"]
    st = json.load(open(os.path.join(vtam, cfg["stat_file"])))
    dom, sp = cfg["domains"][0], cfg["action_space"]
    files = sorted(glob.glob(os.path.join(data_root, task, "data/chunk-000/*.parquet")))
    assert files, f"no episodes for {task}"
    df = pd.concat([pd.read_parquet(f, columns=["state", "actions"]) for f in files])
    out = dict(task=task, episodes=len(files), frames=len(df))
    for name, col, key in (("state", "state", f"{dom}_state_{sp}"), ("action", "actions", f"{dom}_{sp}")):
        x = np.stack(df[col].to_numpy())                                   # [T, d]
        lo, hi = np.array(st[key]["q01"]), np.array(st[key]["q99"])
        d = x.shape[1]
        assert d <= len(lo), f"{task} {name}: data has {d} dims, stats {len(lo)}"
        frac = ((x < lo[:d]) | (x > hi[:d])).mean(0)
        out[name] = dict(dims_data=d, dims_stats=len(lo), outside_per_dim=frac.round(3).tolist(), outside_max=float(frac.max()),
                         outside_mean=float(frac.mean()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--tasks", required=True, nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = [check(os.environ["VTAM_ROOT"], a.data_root, t) for t in a.tasks]
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
