"""CPU: contact-phase-resolved tactile predictability from vision + proprio, and incremental information from tactile
history, on VTAM's released episodes (C-004 set). Resumable: per-episode features cached; results rewritten at the end.
Not E2 (which needs model internals) and not TacInno (a training method): this asks, from data alone, where touch is
predictable and where its history adds information. Episode-level LOEO splits; features use frames <= t only.

  python scripts/tactile_wam/predictability.py --root ~/data/vtam --out results/predictability
"""
import argparse, io, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phases as ph  # noqa: E402

EPS = {"chip": ([0, 20, 40, 60, 80, 10, 50, 90], "gripper"), "wipe": ([0, 21, 42, 63, 84, 10, 52, 95], "tcp_z")}
H = 9          # predict 0.3 s ahead (30 Hz)
K = (1, 3, 9)  # tactile history lags


def small(b, s=(24, 32)):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("L").resize(s[::-1]), np.float32) / 255.0


def features(path, cache):
    if cache.exists():
        return dict(np.load(cache))
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["state", "gelsight", "realsense_0"])
    st = np.stack(t.column("state").to_pylist()).astype(np.float32)
    g = np.stack([small(b) for b in t.column("gelsight").to_pylist()]).reshape(len(st), -1)
    c = np.stack([small(b) for b in t.column("realsense_0").to_pylist()]).reshape(len(st), -1)
    del t
    out = dict(state=st, tac=g, cam=c)
    np.savez_compressed(cache, **out)
    return out


def ridge_loeo(Xs, ys, lam=10.0):
    pred = []
    for i in range(len(Xs)):
        X = np.concatenate([x for j, x in enumerate(Xs) if j != i]); y = np.concatenate([v for j, v in enumerate(ys) if j != i])
        mu, sd = X.mean(0), X.std(0) + 1e-6; ym = y.mean(0)
        Z = (X - mu) / sd
        W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ym))
        pred.append(((Xs[i] - mu) / sd) @ W + ym)
    return pred


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / (((y - y.mean(0)) ** 2).sum() + 1e-12))


def run_task(task, root, out):
    ids, mode = EPS[task]
    eps = []
    for e in ids:
        f = root / task / "data" / "chunk-000" / f"episode_{e:06d}.parquet"
        d = features(f, out / f"feat_{task}_{e}.npz")
        T = len(d["state"])
        tac_pc = d["tac"]                       # 768-d grayscale GelSight
        defo = np.abs(d["tac"] - d["tac"][0]).mean(1)
        lab = ph.label(ph.contact_mask(defo)); lab_alt = ph.label(ph.proprio_contact(d["state"], mode))
        dcam = np.r_[[0], np.abs(np.diff(d["cam"], axis=0)).mean(1)]
        t = np.arange(max(K), T - H)
        vis = np.c_[d["cam"][t][:, ::8], dcam[t]]                       # vision at t (downsampled pixels + change)
        pro = np.c_[d["state"][t], d["state"][t] - d["state"][t - 1]]  # proprio at t
        hist = np.concatenate([tac_pc[t - k][:, ::8] for k in K], 1)    # tactile history (t-1, t-3, t-9)
        cur = tac_pc[t][:, ::8]
        eps.append(dict(vp=np.c_[vis, pro], vph=np.c_[vis, pro, hist], vphc=np.c_[vis, pro, hist, cur],
                        y_now=tac_pc[t][:, ::8], y_fut=tac_pc[t + H][:, ::8], lab=lab[t], lab_alt=lab_alt[t],
                        kappa=ph.kappa(ph.contact_mask(defo), ph.proprio_contact(d["state"], mode))))
    res = dict(task=task, n_episodes=len(eps), kappa=[e["kappa"] for e in eps], phases={})
    P = {k: ridge_loeo([e[x] for e in eps], [e[y] for e in eps]) for k, (x, y) in {
        "now_from_vp": ("vp", "y_now"), "fut_from_vp": ("vp", "y_fut"), "fut_from_vp_hist": ("vph", "y_fut"),
        "fut_from_vp_hist_cur": ("vphc", "y_fut")}.items()}
    for labkey in ("lab", "lab_alt"):
        for p in ph.PHASES:
            row = {}
            for k, preds in P.items():
                y = "y_now" if k.startswith("now") else "y_fut"
                per = [r2(e[y][e[labkey] == p], pr[e[labkey] == p]) for e, pr in zip(eps, preds) if (e[labkey] == p).sum() > 5]
                row[k] = dict(median_r2=float(np.median(per)) if per else None, n_eps=len(per), per_episode=per)
            inc = [a - b for a, b in zip(row["fut_from_vp_hist"]["per_episode"], row["fut_from_vp"]["per_episode"])]
            row["incremental_history"] = dict(mean=float(np.mean(inc)) if inc else None, per_episode=inc,
                                              n_pos=int(sum(x > 0 for x in inc)))
            res["phases"].setdefault(labkey, {})[p] = row
    return res


def power(out):
    """Episodes needed for 80% power (paired t approx, alpha .05) per C-004 contrast, from reported CIs."""
    p = Path(__file__).resolve().parents[2] / "results" / "cd" / "c4_specific.json"
    if not p.exists():
        return None
    d, rows = json.loads(p.read_text()), {}

    def walk(o, key=""):
        if isinstance(o, dict):
            if "ci" in o and isinstance(o.get("ci"), list) and len(o["ci"]) == 2 and isinstance(o.get("median", o.get("mean")), (int, float)):
                m = o.get("median", o.get("mean")); sd_mean = (o["ci"][1] - o["ci"][0]) / 3.92
                n = o.get("n_episodes", 8); sd = sd_mean * np.sqrt(n)
                for eff in (0.5, 1.0):
                    rows[f"{key}|delta={eff}"] = int(np.ceil(((1.96 + 0.84) * sd / eff) ** 2)) if sd > 0 else None
            for k, v in o.items():
                walk(v, f"{key}/{k}")
    walk(d)
    return dict(source=str(p), episodes_needed_for_80pct=rows, note="sd from bootstrap CI half-width x sqrt(n); n assumed 8 if unreported")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {}
    for task in EPS:
        f = out / f"{task}.json"
        if f.exists():
            res[task] = json.loads(f.read_text()); continue
        t0 = time.time(); res[task] = run_task(task, Path(a.root).expanduser(), out)
        f.write_text(json.dumps(res[task], indent=1)); print(task, "done", round(time.time() - t0), "s", flush=True)
    (out / "power.json").write_text(json.dumps(power(out), indent=1))
    (out / "DONE").write_text(time.ctime())


if __name__ == "__main__":
    main()
