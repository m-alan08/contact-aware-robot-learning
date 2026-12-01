"""C-007: where does encoded touch reach VTAM's actions, and can steering that pathway raise tactile reliance?
Design, predictions and decision rules: docs/tactile_wam/TOUCH_PATHWAY.md. Open loop, frozen weights, one GPU.

Per contact-phase window (E1's phase plan and same-phase donors from another episode), three world-model passes with
the SAME world-model noise: native input (N), GelSight memory frames from the donor (Dt), realsense_0 memory frames
from the donor (Dc); plus N re-seeded (R, the internal noise reference). Then:

  decompose  route of the touch effect through the cached buffer (all at the native history token):
             tac_total   = Dt                                   the whole effect of swapping touch
             tac_direct  = N with Dt's GelSight rows             only what the action expert reads off the touch rows
             tac_indirect= Dt with N's GelSight rows             only what leaked into the camera rows (10 cross-view
                                                                 layers mix views; NOTES.md, buffer layout)
             tac_direct_{early,mid,late}: the direct swap in one third of the layers
             and the identical cam_* set for realsense_0 (same token count, 288 rows) as the control.
  steer      action-expert attention to one view's keys scaled by alpha (steer.py) in a layer group, run on N, Dt and
             Dc: touch sensitivity S_T = d(a(Dt), a(N)), camera sensitivity S_C = d(a(Dc), a(N)), distortion
             d(a_steered(N), a_null(N)). "null" = the hook with zero bias (same kernel path as every steered arm).
  leak       per layer and view, RMS change of the buffer rows under Dt, Dc and R (relative to N): how far touch
             spreads into camera rows and vice versa.
  feats      pooled native buffer rows per (layer, view, current/future) for the CPU probes.

  VTAM_ROOT=... python scripts/vtam/pathway.py --config ... --ckpt ... --ltx ... --prompt_file ... --device cuda \\
      --episodes EP.parquet ... --wm_seeds 42 43 --seeds 42 43 44 45 --per_phase 2 --out OUT [--dry_plan] [--resume]
Writes OUT/plan.json, OUT/win/wNNN.npz (one per window, so a preempted run resumes), OUT/pathway.npz, OUT/meta.json.
Analysis (CPU): scripts/vtam/analyze_pathway.py.
"""
import argparse, datetime, hashlib, io, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tactile_wam"))
import vtam_plan as vp  # noqa: E402
from temporal import frame_change, gelsight_deformation  # noqa: E402  (E1's trace and frame change)
from groups import layer_groups  # noqa: E402

TAC, CAM = "gelsight", "realsense_0"
THIRDS = ("early", "mid", "late")
DECOMP = (["native", "native_rep"]
          + [f"{m}_{k}" for m in ("tac", "cam") for k in ("total", "direct", "indirect")]
          + [f"{m}_direct_{g}" for m in ("tac", "cam") for g in THIRDS])
INPUTS = ("N", "Dt", "Dc")


def steer_grid(targets, layer_sets, alphas):
    """[('null', 'all', 1.0)] + every (target, layers, alpha) with alpha != 1."""
    grid = [("null", "all", 1.0)]
    grid += [(t, g, float(al)) for t in targets for g in layer_sets for al in alphas if al != 1]
    return grid


def interleave(wins, n):
    """First n windows taken round-robin over episodes (smoke runs need donors from other episodes)."""
    rank, seen = [], {}
    for i, w in enumerate(wins):
        rank.append((seen.get(w["ep"], 0), i))
        seen[w["ep"]] = seen.get(w["ep"], 0) + 1
    return sorted(i for _, i in sorted(rank)[:n])


def plan_windows(eps, M, stride, A, per_phase, deform_fn):
    """eps: list of episode dicts (ep, state, img). deform_fn(e, cam) -> (deformation trace, decoded frames).
    Returns windows with phase, contact, innovation inputs [touch, camera, proprio change] and memory indices; plus
    same-phase donors from another episode (vtam_plan.phase_donors, as E1's internal arms)."""
    wins = []
    for e in eps:
        deform, tfr = deform_fn(e, TAC)
        _, cfr = deform_fn(e, CAM)
        pl = vp.plan_episode(deform, M, stride, A, per_phase, max_delay=0)
        tch, cch = frame_change(tfr), frame_change(cfr)
        pch = np.r_[0.0, np.linalg.norm(np.diff(e["state"][:, :7], axis=0), axis=1)]
        for t, phase in sorted(pl["windows"]):
            mem = t - stride * np.arange(M - 1, -1, -1)
            assert mem.min() >= 0 and t + A < len(deform)
            wins.append(dict(e=e, ep=e["ep"], t=int(t), phase=phase, contact=bool(pl["contact"][t]), mem=mem,
                             innov=[float(tch[t]), float(cch[t]), float(pch[t])], deform=float(deform[t])))
    donors = vp.phase_donors(wins)
    for i, w in enumerate(wins):
        assert wins[donors[i]]["ep"] != w["ep"], "donor must come from another episode"
    return wins, donors


def sources(w, d, cams):
    """Per-view (episode, memory indices) for the three inputs. Dt/Dc replace exactly one view with the donor's
    frames at the donor's own (past-only) memory indices; every other view and the history token stay native."""
    nat = {c: (w["e"], w["mem"]) for c in cams}
    return {"N": nat, "Dt": nat | {TAC: (d["e"], d["mem"])}, "Dc": nat | {CAM: (d["e"], d["mem"])}}


def n_acts(n_win, K, grid):
    return n_win * K * (len(DECOMP) + len(grid) * len(INPUTS))


def sha(path, n):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ["config", "ckpt", "ltx", "prompt_file", "out", "device"]:
        p.add_argument("--" + k, required=True)
    p.add_argument("--arm", default="full", choices=["full"])
    p.add_argument("--episodes", required=True, nargs="+")
    p.add_argument("--mem_stride", type=int, default=20)
    p.add_argument("--wm_seeds", nargs=2, type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--per_phase", type=int, default=2)
    p.add_argument("--targets", nargs="+", default=["tac", "cam0"], choices=["tac", "cam0", "cam1"])
    p.add_argument("--steer_layers", nargs="+", default=["all", "late"], choices=["all", *THIRDS])
    p.add_argument("--alphas", nargs="+", type=float, default=[0.0, 2.0, 4.0])
    p.add_argument("--max_windows", type=int, default=0, help="smoke test: first N windows only")
    p.add_argument("--sec_per_act", type=float, default=0.2, help="for the time estimate: one 10-step AE call, eager 4090")
    p.add_argument("--dry_plan", action="store_true", help="CPU only: windows, donors, conditions, cost; no model")
    p.add_argument("--resume", action="store_true", help="reuse OUT and skip windows already in OUT/win")
    a = p.parse_args(argv)
    assert all(s > 0 for s in a.seeds + a.wm_seeds), "seed 0 is falsy in custom_pipeline.py:764"
    assert len(a.seeds) >= 2, "the seed-pair noise floor needs >= 2 sampler seeds"
    if a.resume:
        assert os.path.isdir(a.out)
    else:
        os.makedirs(a.out)
    os.makedirs(os.path.join(a.out, "win"), exist_ok=True)

    # ------------------------------------------------------------------ CPU plan (no model)
    import pandas as pd
    import yaml
    cfg = yaml.safe_load(open(a.config))
    d = cfg["data"]["val"]
    cams, M, A = d["valid_cam"], d["n_previous"], d["action_chunk"]
    assert cams[-1] == TAC and cams[0] == CAM, cams
    eps = []
    for path in a.episodes:
        df = pd.read_parquet(path, columns=["episode_index", "state", *cams])
        eps.append(dict(ep=int(df["episode_index"].iloc[0]), path=path, state=np.stack(df["state"].to_numpy()).astype(np.float32),
                        img={c: df[c].to_list() for c in cams}))
    wins, donors = plan_windows(eps, M, a.mem_stride, A, a.per_phase, gelsight_deformation)
    if a.max_windows:  # smoke: round-robin subset, donors re-chosen inside it
        wins = [wins[i] for i in interleave(wins, a.max_windows)]
        donors = vp.phase_donors(wins)
        assert all(wins[j]["ep"] != w["ep"] for w, j in zip(wins, donors)), "smoke subset needs >= 2 episodes"
    grid = steer_grid(a.targets, a.steer_layers, a.alphas)
    n = n_acts(len(wins), len(a.seeds), grid)
    plan = dict(n_windows=len(wins), phases={ph: sum(w["phase"] == ph for w in wins) for ph in sorted({w["phase"] for w in wins})},
                decompose=DECOMP, steer=[list(g) for g in grid], inputs=INPUTS, n_action_calls=n,
                est_gpu_hours=round(n * a.sec_per_act / 3600, 2),
                windows=[dict(ep=w["ep"], t=w["t"], phase=w["phase"], contact=w["contact"], donor=donors[i],
                              donor_ep=wins[donors[i]]["ep"], donor_t=wins[donors[i]]["t"], innov=w["innov"])
                         for i, w in enumerate(wins)])
    if not (a.resume and os.path.exists(os.path.join(a.out, "plan.json"))):
        json.dump(plan, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    print(f"{len(wins)} windows {json.dumps(plan['phases'])}; {n} action calls, about {plan['est_gpu_hours']} GPU-h at "
          f"{a.sec_per_act} s per call", flush=True)
    if a.dry_plan:
        return

    # ------------------------------------------------------------------ GPU (pilot.py machinery, unchanged)
    import torch
    import torchvision.transforms as T
    from einops import rearrange, reduce
    from PIL import Image
    import pilot as P
    import steer as S
    a.n_windows, a.argv = len(wins), argv
    c = P.Ctx(a)
    assert c.cams == cams and c.M == M and not c.n_late and c.Vw == 3
    L_tok = c.F * c.h * c.w                                   # 288 rows per view per layer
    n_steps = c.cfg["num_inference_step"]
    rows = {"tac": (slice(2, 3), slice(0, L_tok)), "cam": (slice(0, 1), slice(0, L_tok))}
    keys = {"tac": S.view_keys(2, 3, L_tok), "cam0": S.view_keys(0, 3, L_tok), "cam1": S.view_keys(1, 3, L_tok)}
    hooks = S.install(c.m.action_blocks)
    n_layers = len(c.m.action_blocks)
    lg = layer_groups(n_layers, 0, 0)
    rs, nm = T.Resize((c.H, c.W)), T.Normalize([0.5] * 3, [0.5] * 3)

    def pixels(src):  # {cam: (episode, indices)} -> [V, 3, M, H, W], the same ops as pilot.pixels
        x = torch.stack([torch.stack([torch.from_numpy(np.array(Image.open(io.BytesIO(src[cam][0]["img"][cam][int(k)]["bytes"]))))
                                      for k in src[cam][1]]) for cam in c.cams])
        x = nm(rs(rearrange(x, "v m h w ch -> (v m) ch h w").float() / 255.0))
        return rearrange(x, "(v m) ch h w -> v ch m h w", m=c.M).to(c.dev, c.dt)

    def buffer(src, seed):
        return P.wm(c, P.split(c, P.encode(c, pixels(src)))[0], seed, c.F)

    def run(buf, hist):  # [K, 54, 26] float32
        return np.stack([P.act(c, buf, hist, None, n_steps, s, None).float().cpu().numpy() for s in a.seeds])

    def rms_rows(x):  # [L, V, 288, d] -> [L, V, 2] RMS over (tokens, channels) for current / future rows
        x = x.float()
        cur, fut = slice(0, c.M * c.h * c.w), slice(c.M * c.h * c.w, L_tok)
        return torch.stack([x[:, :, cur].pow(2).mean((2, 3)).sqrt(), x[:, :, fut].pow(2).mean((2, 3)).sqrt()], -1).cpu().numpy()

    check = None
    with torch.inference_mode():
        for i, w in enumerate(wins):
            f = os.path.join(a.out, "win", f"w{i:03d}.npz")
            if os.path.exists(f):
                continue
            src = sources(w, wins[donors[i]], c.cams)
            hist = P.history(c, dict(state=w["e"]["state"][w["t"]]))
            S.clear(hooks)
            B = {k: buffer(s, a.wm_seeds[0]) for k, s in src.items()}
            R = buffer(src["N"], a.wm_seeds[1])
            N, Dt, Dc = B["N"], B["Dt"], B["Dc"]
            dec = {"native": N, "native_rep": R,
                   "tac_total": Dt, "tac_direct": P.put(N, Dt, rows["tac"]), "tac_indirect": P.put(Dt, N, rows["tac"]),
                   "cam_total": Dc, "cam_direct": P.put(N, Dc, rows["cam"]), "cam_indirect": P.put(Dc, N, rows["cam"])}
            for m, X in (("tac", Dt), ("cam", Dc)):
                for g in THIRDS:
                    dec[f"{m}_direct_{g}"] = P.put_layers(N, X, rows[m], lg[g])
            assert list(dec) == DECOMP
            decomp = np.stack([run(dec[k], hist) for k in DECOMP])                  # [C, K, 54, 26]
            if check is None:  # the hook's zero-bias path vs the original processor, on the real weights
                S.set_bias(hooks, range(n_layers), S.bias_vector(3 * L_tok, [], 1.0))
                z = run(N, hist)
                S.clear(hooks)
                J = slice(0, 6)
                diff = float(np.sqrt(((z[..., J] - decomp[0][..., J]) ** 2).sum(-1).mean()))
                fl = [float(np.sqrt(((decomp[0][u, :, J] - decomp[0][v, :, J]) ** 2).sum(-1).mean()))
                      for u in range(len(a.seeds)) for v in range(u + 1, len(a.seeds))]
                check = dict(hook_vs_original_rms=diff, seed_floor_rms=float(np.median(fl)))
                print("hook check", check, flush=True)
                assert diff < 0.1 * check["seed_floor_rms"], "zero-bias hook does not reproduce the original processor"
            st = []
            for tgt, g, al in grid:
                S.set_bias(hooks, lg[g], S.bias_vector(3 * L_tok, keys["tac" if tgt == "null" else tgt], al))
                st.append(np.stack([run(B[k], hist) for k in INPUTS]))                # [3, K, 54, 26]
            S.clear(hooks)
            leak = np.stack([rms_rows(X.float() - N.float()) for X in (Dt, Dc, R)] + [rms_rows(N)])   # [4, L, V, 2]
            feats = reduce(N.float(), "l v (f h w) d -> l v f d", "mean", f=c.F, h=c.h)
            feats = torch.stack([feats[:, :, : c.M].mean(2), feats[:, :, c.M:].mean(2)], 2).cpu().numpy()  # [L, V, 2, d]
            np.savez(f, decomp=decomp.astype(np.float32), steer=np.stack(st).astype(np.float32), leak=leak.astype(np.float32),
                     feats=feats.astype(np.float32))
            print(f"window {i + 1}/{len(wins)} ep {w['ep']} t {w['t']} {w['phase']}", flush=True)

    Z = [np.load(os.path.join(a.out, "win", f"w{i:03d}.npz")) for i in range(len(wins))]
    np.savez(os.path.join(a.out, "pathway.npz"),
             decomp=np.stack([z["decomp"] for z in Z]), steer=np.stack([z["steer"] for z in Z]),
             leak=np.stack([z["leak"] for z in Z]), feats=np.stack([z["feats"] for z in Z]),
             decomp_conds=np.array(DECOMP), steer_grid=np.array([f"{t}|{g}|{al:g}" for t, g, al in grid]), inputs=np.array(INPUTS),
             leak_rows=np.array(["Dt", "Dc", "R", "N_scale"]), ep=[w["ep"] for w in wins], t=[w["t"] for w in wins],
             phase=np.array([w["phase"] for w in wins]), contact=[w["contact"] for w in wins], deform=[w["deform"] for w in wins],
             innov=np.array([w["innov"] for w in wins]), donor=donors, seeds=a.seeds, steps=n_steps,
             layer_groups=json.dumps(lg))
    meta = dict(argv=argv, time=datetime.datetime.now().isoformat(), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if c.dev.type == "cuda" else "cpu", hook_check=check,
                ckpt_sha256_first64MB=sha(a.ckpt, 64 << 20), config_sha256=sha(a.config, -1),
                vtam_commit=subprocess.run(["git", "-C", P.VTAM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
