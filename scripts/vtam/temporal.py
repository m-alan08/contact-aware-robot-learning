"""E1/E2 (docs/tactile_wam/PAPER_PLAN.md): temporal and contact-phase interventions on VTAM, open loop, one GPU.

Reuses pilot.py's model loading, VAE encode, world-model pass and Euler action sampler unchanged (Ctx, encode, split,
wm, act, history, put). New here: windows chosen per contact phase (hindsight GelSight deformation labels), and two
kinds of intervention:
  input (naturalistic): per-view memory-frame index remaps (delay, freeze, no-contact, stale current frame, no history,
         per-slot reference frame, shuffle) on the GelSight view, with the identical operators on one RGB view
         (realsense_0) and on the proprio history token as matched controls. Each is a real stream from the same
         episode, only misaligned in time or frozen (except shuffle, tagged unnatural).
  internal (activation): pilot's buffer-row donor swaps of current-touch, future-touch and the same-size camera rows,
         with the donor taken from the SAME contact phase of another episode (the C-series used the closest phase
         position, not contact phase).
"native_rep" (same input, new world-model noise) is the internal noise reference, as in C-001.

  VTAM_ROOT=... python scripts/vtam/temporal.py --arm full --config ... --ckpt ... --ltx ... --prompt_file ... \\
      --device cuda --episodes EP.parquet ... --mem_stride 20 --wm_seeds 42 43 --seeds 42 43 44 45 \\
      --per_phase 3 --out OUT
Writes OUT/temporal.npz (scripts/tactile_wam/analysis.py reads it), OUT/plan.json, and OUT/meta.json.
"""
import argparse, datetime, io, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tactile_wam"))
import interventions as iv  # noqa: E402
import vtam_plan as vp  # noqa: E402

MAX_DELAY = 40


def gelsight_deformation(e, cam):
    from PIL import Image
    fr = [np.array(Image.open(io.BytesIO(b["bytes"]))) for b in e["img"][cam]]
    ref = fr[0].astype(np.int16)
    return np.array([np.abs(f.astype(np.int16) - ref).mean() / 255.0 for f in fr]), fr


def frame_change(frames):
    return np.r_[0.0, [np.abs(frames[t].astype(np.int16) - frames[t - 1].astype(np.int16)).mean() / 255.0 for t in range(1, len(frames))]]


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["config", "ckpt", "ltx", "prompt_file", "out", "device"]:
        p.add_argument("--" + k, required=True)
    p.add_argument("--arm", required=True, choices=["full"])
    p.add_argument("--episodes", required=True, nargs="+")
    p.add_argument("--mem_stride", type=int, default=20)
    p.add_argument("--wm_seeds", nargs=2, type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--per_phase", type=int, default=3)
    p.add_argument("--proprio_label", choices=["gripper", "tcp_z"], required=True,
                   help="independent (non-tactile) contact proxy for the cross-check labels: gripper (chip), tcp_z (wipe)")
    p.add_argument("--dry_plan", action="store_true", help="CPU only: write plan.json (windows, phases, indices) and stop")
    a = p.parse_args(argv)
    os.makedirs(a.out)
    import pandas as pd

    # ---------------------------------------------------------------- CPU plan (no model)
    import yaml
    cfg = yaml.safe_load(open(a.config))
    d = cfg["data"]["val"]                            # as pilot.Ctx
    cams = d["valid_cam"]; M, A = d["n_previous"], d["action_chunk"]
    tac, cam0 = "gelsight", cams[0]
    assert cams[-1] == tac, "tactile view must be last (pilot.Ctx)"
    specs = iv.plan()
    wins, eps_meta = [], []
    for path in a.episodes:
        df = pd.read_parquet(path, columns=["episode_index", "state", "actions", *cams])
        e = dict(ep=int(df["episode_index"].iloc[0]), path=path, state=np.stack(df["state"].to_numpy()).astype(np.float32),
                 act=np.stack(df["actions"].to_numpy()).astype(np.float32), img={c: df[c].to_list() for c in cams})
        deform, tframes = gelsight_deformation(e, tac)
        _, cframes = gelsight_deformation(e, cam0)
        pl = vp.plan_episode(deform, M, a.mem_stride, A, a.per_phase, MAX_DELAY)
        tch, cch = frame_change(tframes), frame_change(cframes)
        from phases import proprio_contact, label as plabel, kappa
        alt_c = proprio_contact(e["state"], a.proprio_label)
        alt_lab = plabel(alt_c)
        pch = np.r_[0.0, np.linalg.norm(np.diff(e["state"][:, :7], axis=0), axis=1)]
        eps_meta.append(dict(ep=e["ep"], path=os.path.basename(path), n_frames=len(deform), ref=int(pl["ref"]),
                             n_contact=int(pl["contact"].sum()), kappa_gelsight_vs_proprio=float(kappa(pl["contact"], alt_c))))
        from phases import onset_of
        for t, phase in pl["windows"]:
            on = onset_of(pl["contact"], t)
            wins.append(dict(e=e, ep=e["ep"], t=int(t), phase=phase, phase_alt=str(alt_lab[t]), onset=on, ref=int(pl["ref"]), contact=bool(pl["contact"][t]),
                             innov=[float(tch[t]), float(cch[t]), float(pch[t])],
                             idx={s.name: vp.indices(t, M, a.mem_stride, s, cams, tac, cam0, int(pl["ref"]), on) for s in specs}))
    donors = vp.phase_donors(wins)
    plan = dict(episodes=eps_meta, specs=[dict(name=s.name, realism=s.realism) for s in specs],
                windows=[dict(ep=w["ep"], t=w["t"], phase=w["phase"], phase_alt=w["phase_alt"], onset=w["onset"], donor=donors[i],
                              idx={k: dict(mem={v: x.tolist() for v, x in ix["mem"].items()}, state_t=ix["state_t"])
                                   for k, ix in w["idx"].items()}) for i, w in enumerate(wins)])
    json.dump(plan, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    print(f"{len(wins)} windows; phases " + json.dumps({p_: sum(w['phase'] == p_ for w in wins) for p_ in set(w['phase'] for w in wins)}))
    if a.dry_plan:
        return

    # ---------------------------------------------------------------- GPU (pilot.py machinery)
    import torch
    from einops import rearrange, reduce
    import pilot as P
    a.n_windows, a.argv = len(wins), argv
    c = P.Ctx(a)
    assert c.cams == cams and c.M == M and not c.n_late

    def pixels_idx(w, mem_by_view):
        import torchvision.transforms as T
        from PIL import Image
        rs, nm = T.Resize((c.H, c.W)), T.Normalize([0.5] * 3, [0.5] * 3)
        x = torch.stack([torch.stack([torch.from_numpy(np.array(Image.open(io.BytesIO(w["e"]["img"][cam][int(k)]["bytes"]))))
                                      for k in mem_by_view[cam]]) for cam in c.cams])
        x = nm(rs(rearrange(x, "v m h w c -> (v m) c h w").float() / 255.0))
        return rearrange(x, "(v m) c h w -> v c m h w", m=c.M).to(c.dev, c.dt)

    names = [s.name for s in specs] + ["native_rep", "int:cur_tac_donor", "int:fut_tac_donor", "int:cur_vis0_donor", "int:fut_vis0_donor"]
    realism = [s.realism for s in specs] + ["none", "internal", "internal", "internal", "internal"]
    n = c.cfg["num_inference_step"]
    out, lat_all, feat_tac = [], [], []
    with torch.inference_mode():
        nat_bufs = []
        for w in wins:                                   # native buffers first (donor arms need other windows' buffers)
            lat = P.encode(c, pixels_idx(w, w["idx"]["native"]["mem"]))
            nat_bufs.append(P.wm(c, P.split(c, lat)[0], a.wm_seeds[0], c.F).cpu())
        late = [l for l in range(len(nat_bufs[0]))][-9:]
        for i, w in enumerate(wins):
            rows, lats = [], []
            for s in specs:
                ix = w["idx"][s.name]
                lat = P.encode(c, pixels_idx(w, ix["mem"]))
                buf = P.wm(c, P.split(c, lat)[0], a.wm_seeds[0], c.F)
                hist = P.history(c, dict(state=w["e"]["state"][ix["state_t"]]))
                rows.append([P.act(c, buf, hist, None, n, sd, None).cpu().numpy() for sd in a.seeds])
                lats.append(reduce(lat.float(), "v (m h w) ch -> v m ch", "mean", m=c.M, h=c.h).cpu().numpy())
            nat, hist0 = nat_bufs[i].to(c.dev), P.history(c, dict(state=w["e"]["state"][w["t"]]))
            lat0 = P.encode(c, pixels_idx(w, w["idx"]["native"]["mem"]))
            rep = P.wm(c, P.split(c, lat0)[0], a.wm_seeds[1], c.F)
            don = nat_bufs[donors[i]].to(c.dev)
            for b in [rep] + [P.put(nat, don, c.groups[g]) for g in ("cur_tac", "fut_tac", "cur_vis0", "fut_vis0")]:
                rows.append([P.act(c, b, hist0, None, n, sd, None).cpu().numpy() for sd in a.seeds])
                lats.append(lats[0])
            out.append(rows); lat_all.append(np.stack(lats))
            v, tt = c.groups["cur_tac"]
            feat_tac.append(nat[late][:, v, tt].float().mean(dim=(0, 1, 2)).cpu().numpy())
            print(f"window {i + 1}/{len(wins)} ep {w['ep']} t {w['t']} {w['phase']}", flush=True)
    np.savez(os.path.join(a.out, "temporal.npz"), norm=np.array(out, np.float32), conds=np.array(names), realism=np.array(realism),
             ep=[w["ep"] for w in wins], t=[w["t"] for w in wins], phase=np.array([w["phase"] for w in wins]),
             phase_alt=np.array([w["phase_alt"] for w in wins]),
             contact=[w["contact"] for w in wins], innov=np.array([w["innov"] for w in wins]), lat=np.array(lat_all, np.float32),
             feat_tac=np.array(feat_tac, np.float32), seeds=a.seeds, steps=n)
    json.dump(dict(argv=argv, time=datetime.datetime.now().isoformat(), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0) if c.dev.type == "cuda" else "cpu", conds=names),
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
