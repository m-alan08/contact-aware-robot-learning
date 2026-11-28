"""Frozen VTAM stage-2 pilot on one GPU: profiling, world-model buffer interventions, feature cache.

Modes: embed (cache the T5 prompt embedding), profile, features, intervene. Needs env VTAM_ROOT
(VTAM clone at 10f6731). Layout and citations: scripts/vtam/NOTES.md.
"""
import argparse, datetime, hashlib, io, json, os, subprocess, sys

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import yaml
from einops import rearrange, reduce, repeat
from PIL import Image
from safetensors.torch import load_file

VTAM = os.environ["VTAM_ROOT"]
sys.path.insert(0, VTAM)
from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from diffusers.utils.torch_utils import randn_tensor  # noqa: E402
from models.ltx_models.autoencoder_kl_ltx import AutoencoderKLLTXVideo  # noqa: E402
from models.ltx_models.transformer_ltx_multiview import LTXVideoTransformer3DModel  # noqa: E402
from models.pipeline.custom_pipeline import CustomPipeline  # noqa: E402
from utils.data_utils import gen_noise_from_condition_frame_latent, get_text_conditions  # noqa: E402

from groups import layer_groups  # noqa: E402

FPS = 30  # CustomPipeline.infer frame_rate default (custom_pipeline.py:575); no caller overrides it


class Ctx:
    """Model, VAE, prompt and every shape/stat, read once from the stage-2 yaml."""

    def __init__(self, a):
        cfg = yaml.safe_load(open(a.config))
        mc, d = cfg["diffusion_model"]["config"], cfg["data"]["val"]
        assert ("tactile_late_fuse" in mc) == (a.arm == "latefuse"), f"{a.config} does not match arm {a.arm}"
        assert cfg["mixed_precision"] == "bf16"
        self.cfg, self.arm, self.dev, self.dt = cfg, a.arm, torch.device(a.device), torch.bfloat16
        self.cams, self.H, self.W, self.M, self.A, self.Dn = (
            d["valid_cam"], *d["sample_size"], d["n_previous"], d["action_chunk"], mc["action_out_channels"])
        tac = self.cams.index("gelsight")
        assert tac == len(self.cams) - 1, "tactile view must be last (ge_trainer.py:611)"
        self.n_late = cfg["tactile_late_fuse_views"] if a.arm == "latefuse" else 0
        self.Vw = len(self.cams) - self.n_late  # views inside the world model: 3 full, 2 latefuse
        st = json.load(open(os.path.join(VTAM, d["stat_file"])))
        dom, sp = d["domains"][0], d["action_space"]
        alo, ahi = np.array(st[f"{dom}_{sp}"]["q01"]), np.array(st[f"{dom}_{sp}"]["q99"])
        slo, shi = np.array(st[f"{dom}_state_{sp}"]["q01"]), np.array(st[f"{dom}_state_{sp}"]["q99"])
        self.n_act = len(alo)  # 10
        assert self.n_act + len(slo) == mc["action_in_channels"] == self.Dn  # 26 = action + state (libero_dataset.py:611)
        self.lo, self.hi = np.concatenate([alo, slo]).astype(np.float32), np.concatenate([ahi, shi]).astype(np.float32)

        with torch.device("meta"):
            m = LTXVideoTransformer3DModel(**mc)
        m.load_state_dict(load_file(a.ckpt), strict=True, assign=True)  # VTAM's own loader drops mismatches
        self.m = m.to(self.dev, self.dt).eval()
        self.vae = AutoencoderKLLTXVideo.from_pretrained(a.ltx, subfolder="vae", torch_dtype=self.dt).to(self.dev).eval()
        if cfg["enable_slicing"]:
            self.vae.enable_slicing()
        if cfg["enable_tiling"]:
            self.vae.enable_tiling()
        scr, tcr = self.vae.spatial_compression_ratio, self.vae.temporal_compression_ratio
        self.h, self.w = self.H // scr, self.W // scr  # 6, 8
        self.F = self.M + (d["chunk"] - 1) // tcr + 1  # 4 memory + 2 future latent frames (ge_trainer.py:965)
        self.rope = (1 / (FPS / tcr), scr, scr)  # custom_pipeline.py:808
        p = torch.load(a.prompt_file)
        self.txt, self.mask = p["embeds"].to(self.dev, self.dt), p["mask"].to(self.dev)  # [1, 128, 4096], [1, 128]
        hw = self.h * self.w
        cur, fut = slice(0, self.M * hw), slice(self.M * hw, self.F * hw)  # tokens 0-191, 192-287
        vis, tv = slice(0, tac), slice(tac, tac + 1)
        self.groups = {"cur_vis": (vis, cur), "fut_vis": (vis, fut),  # (view slice, token slice) in 'l v (f h w) d'
                       "fut_vis0": (slice(0, 1), fut),  # one RGB view's future rows: same size as fut_tac (96 tokens)
                       "cur_vis0": (slice(0, 1), cur), "cur_vis1": (slice(1, 2), cur)}  # one RGB view: size of cur_tac
        if not self.n_late:
            self.groups |= {"cur_tac": (tv, cur), "fut_tac": (tv, fut)}

    def norm_state(self, s):
        return (s - self.lo[self.n_act:]) / (self.hi[self.n_act:] - self.lo[self.n_act:] + 1e-6) * 2 - 1

    def denorm(self, a):  # [..., 26] normalized -> raw action (10) + state (16) (eval_xarm.py:664-665)
        return (a + 1) / 2 * (self.hi - self.lo + 1e-6) + self.lo


def read_ep(path, cams):
    df = pd.read_parquet(path, columns=["episode_index", "state", "actions", *cams])
    ep = int(df["episode_index"].iloc[0])
    assert (df["episode_index"] == ep).all()
    return dict(ep=ep, path=path, state=np.stack(df["state"].to_numpy()).astype(np.float32),  # [T, 16]
                act=np.stack(df["actions"].to_numpy()).astype(np.float32), img={c: df[c].to_list() for c in cams})


def windows(c, paths, n, stride):
    """n windows spread evenly over each episode; donor = closest phase in a different episode."""
    eps = [read_ep(p, c.cams) for p in paths]
    assert n % len(eps) == 0 and len({e["ep"] for e in eps}) == len(eps)
    W = []
    for e in eps:
        T_ = len(e["state"])
        lo, hi = (c.M - 1) * stride, T_ - 1 - c.A
        assert hi >= lo, f"episode {e['ep']} too short ({T_} frames)"
        for t in np.linspace(lo, hi, n // len(eps)).round().astype(int):
            fut = np.arange(t + 1, t + 1 + c.A)  # ground-truth rows of the 54-step chunk
            W.append(dict(e=e, ep=e["ep"], t=t, mem=t - stride * np.arange(c.M - 1, -1, -1), phase=t / (T_ - 1),
                          gt_state=e["state"][fut], gt_act=e["act"][fut], state=e["state"][t]))
    for w in W:
        w["donor"] = min((j for j, v in enumerate(W) if v["ep"] != w["ep"]), key=lambda j: (abs(W[j]["phase"] - w["phase"]), j))
    return W


def pixels(c, w):  # -> [V=3, C=3, M=4, H=192, W=256] in [-1, 1], same ops as libero_dataset.py:616-628
    rs, nm = T.Resize((c.H, c.W)), T.Normalize([0.5] * 3, [0.5] * 3)
    x = torch.stack([torch.stack([torch.from_numpy(np.array(Image.open(io.BytesIO(w["e"]["img"][cam][k]["bytes"]))))
                                  for k in w["mem"]]) for cam in c.cams])  # [v, m, H0, W0, 3] uint8
    x = nm(rs(rearrange(x, "v m h w c -> (v m) c h w").float() / 255.0))
    return rearrange(x, "(v m) c h w -> v c m h w", m=c.M).to(c.dev, c.dt)


def encode(c, x):  # [v, 3, m, H, W] -> [v, (m h w)=192, 128] (custom_pipeline.py:752-761)
    z = c.vae.encode(rearrange(x, "v c m h w -> (v m) c 1 h w")).latent_dist.mode()  # [(v m), 128, 1, 6, 8]
    z = CustomPipeline._normalize_latents(z, c.vae.latents_mean, c.vae.latents_std)
    return rearrange(z, "(v m) c 1 h w -> v (m h w) c", m=c.M)


def split(c, lat):  # -> world-model views, late tactile tokens [(b v_tac), (m h w), c] (ge_trainer.py:652) or None
    return lat[: c.Vw], (lat[c.Vw:] if c.n_late else None)


def history(c, w):  # [1, 1, 26] = cat(zeros(10), norm(state_t)) (eval_xarm.py:641-644)
    h = np.concatenate([np.zeros(c.n_act, np.float32), c.norm_state(w["state"])])
    return torch.from_numpy(h.astype(np.float32)).to(c.dev, c.dt)[None, None]


def sched(n, dev):
    s = FlowMatchEulerDiscreteScheduler()  # defaults, as ge_trainer.py:362 and the pipeline's scheduler_action
    assert not s.config.use_dynamic_shifting  # so the pipeline's mu is ignored
    s.set_timesteps(sigmas=np.linspace(1.0, 1 / n, n), device=dev)  # custom_pipeline.py:774
    return s


def wm(c, lat, seed, F):  # [v, (m h w), 128] clean memory latents -> buffer [L=28, v, (F h w)=288, 2048]
    V = lat.shape[0]
    g = torch.Generator(device=c.dev).manual_seed(seed)
    init = rearrange(lat, "v (m h w) c -> v c m h w", h=c.h, w=c.w)
    x, cm, _ = gen_noise_from_condition_frame_latent(init, F, c.h, c.w, g, noise_to_condition_frames=0)  # [v, 288, 128]
    t0 = sched(1, c.dev).timesteps[0]  # 1000 for every step count (NOTES.md, action-step knob)
    ts = repeat(t0, " -> v 1", v=V) * (1 - cm)  # [v, 288]: 0 on memory tokens, 1000 on future tokens
    o = c.m(hidden_states=x.to(c.dt), encoder_hidden_states=c.txt, timestep=ts, encoder_attention_mask=c.mask,
            n_view=V, num_frames=F, height=c.h, width=c.w, rope_interpolation_scale=c.rope,
            return_video=False, store_buffer=True, return_action=False, return_dict=False)[0]
    return torch.stack(o["video_states_buffer"])


def mark():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def act(c, buf, hist, late, n, seed, ev):  # Euler sampler over a cached buffer -> [54, 26] float32 (P:763-937)
    s = sched(n, c.dev)
    g = torch.Generator(device=c.dev).manual_seed(seed)
    a = randn_tensor((1, c.A, c.Dn), generator=g, device=c.dev, dtype=c.dt)  # [1, 54, 26]
    for t in s.timesteps:
        if ev is not None:
            ev.append(mark())
        o = c.m(video_states_buffer=list(buf), n_view=buf.shape[1], return_video=False, store_buffer=False,
                return_action=True, action_states=a.to(c.dt), action_timestep=repeat(t, " -> 1 a", a=c.A),
                history_action_state=hist, tactile_late_fuse_latents=late, n_view_tactile_late=max(c.n_late, 1),
                return_dict=False)[0]
        a = s.step(o["action"].float(), t, a, return_dict=False)[0]
    if ev is not None:
        ev.append(mark())
    return a[0]


def put(buf, src, g):  # copy one row group of src into a clone of buf
    v, t = g
    out = buf.clone()
    out[:, v, t] = src[:, v, t]
    return out


def put_layers(buf, src, g, layers):  # copy one row group of src into a clone of buf, only in the given layers
    v, t = g
    out, ix = buf.clone(), torch.tensor(layers, device=buf.device)
    out[ix, v, t] = src[ix, v, t]
    return out


def swaps(c, a, W, bufs, hists, conds):  # {name: (row group, layers)}: donor rows of that group in those layers only
    assert not c.n_late, "needs the full arm (current-touch rows in the world-model buffer)"
    n = c.cfg["num_inference_step"]
    out = []
    for i in range(len(W)):
        nat, don = bufs[i].to(c.dev), bufs[W[i]["donor"]].to(c.dev)
        B = [nat] + [put_layers(nat, don, c.groups[g], ls) for g, ls in conds.values()]
        out.append([[act(c, b, hists[i], None, n, s, None).cpu().numpy() for s in a.seeds] for b in B])
        print(f"window {i + 1}/{len(W)} ep {W[i]['ep']} t {W[i]['t']}", flush=True)
    return np.array(out, np.float32), n  # [N, 1 + conds, K, 54, 26]


def localize(c, a, W, bufs, hists):  # C-002: donor current-touch rows in one layer group at a time
    groups = layer_groups(len(bufs[0]), a.layer_seed, a.n_random)
    norm, n = swaps(c, a, W, bufs, hists, {g: ("cur_tac", ls) for g, ls in groups.items()})
    np.savez(os.path.join(a.out, "localize.npz"), norm=norm, conds=["native", *groups],
             groups=json.dumps(groups), seeds=a.seeds, steps=n)
    return list(groups)


def specific(c, a, W, bufs, hists):  # C-004: current-touch rows vs each RGB view's current rows (same size)
    L = len(bufs[0])
    conds = {f"{g}_{k}": (g, ls) for g in ("cur_tac", "cur_vis0", "cur_vis1")
             for k, ls in (("all", list(range(L))), ("late", layer_groups(L, 0, 0)["late"]))}
    norm, n = swaps(c, a, W, bufs, hists, conds)
    np.savez(os.path.join(a.out, "specific.npz"), norm=norm, conds=["native", *conds],
             groups=json.dumps({k: [g, ls] for k, (g, ls) in conds.items()}), seeds=a.seeds, steps=n)
    return list(conds)


def pipeline_action(c, pipe, x, hist, n, seed):  # upstream reference call (full arm only; no late-fuse argument)
    out = pipe.infer(image=x, prompt_embeds=c.txt, prompt_attention_mask=c.mask, num_inference_steps=n,
                     guidance_scale=1.0, height=c.H, width=c.W, n_view=c.Vw, return_action=True, return_video=False,
                     chunk=c.F - c.M, action_chunk=c.A, history_action_state=hist, noise_seed=seed,
                     pixel_wise_timestep=c.cfg["pixel_wise_timestep"], n_chunk=1, n_prev=c.M, action_dim=c.Dn)[0]
    c.m.eval()  # infer() ends with transformer.train() (custom_pipeline.py:1019)
    return out["action"][0].float()


def pool_buffer(b, F, h):  # [L, v, (f h w), d] -> [L, v, f, d] float32 (hidden states exceed the float16 range)
    return reduce(b.float(), "l v (f h w) d -> l v f d", "mean", f=F, h=h)


def observe(c, W, seed):  # one WM pass per window -> CPU buffers, late tokens, history, features
    bufs, lats, lates, hists = [], [], [], []
    for w in W:
        lat = encode(c, pixels(c, w))
        lw, late = split(c, lat)
        bufs.append(wm(c, lw, seed, c.F).cpu())
        lats.append(lat)
        lates.append(late)
        hists.append(history(c, w))
    pool = [pool_buffer(b, c.F, c.h) for b in bufs]  # [28, v, 6, 2048]
    lpool = [reduce(z.float(), "v (m h w) c -> v m c", "mean", m=c.M, h=c.h) for z in lats]  # [3, 4, 128]
    assert all(torch.isfinite(p).all() for p in pool)
    return bufs, lats, lates, hists, dict(buf_pool=torch.stack(pool).cpu().numpy(), lat_pool=torch.stack(lpool).cpu().numpy())


def conditions(c, i, W, bufs, mean, lates, buf2):
    d, nat, late = W[i]["donor"], bufs[i].to(c.dev), lates[i]
    C = {"native": (nat, late), "native_rep": (nat, late), "wm_reseed": (buf2, late)}
    for g in ["fut_tac", "fut_vis", "fut_vis0"]:
        if g in c.groups:
            C |= {f"{g}_donor": (put(nat, bufs[d].to(c.dev), c.groups[g]), late),
                  f"{g}_mean": (put(nat, mean, c.groups[g]), late), f"{g}_reseed": (put(nat, buf2, c.groups[g]), late)}
    C["cur_tac_donor"] = (nat, lates[d]) if c.n_late else (put(nat, bufs[d].to(c.dev), c.groups["cur_tac"]), late)
    return C


def intervene(c, a, W, bufs, lats, lates, hists):
    mean = (sum(b.float() for b in bufs) / len(bufs)).to(c.dev, c.dt)  # per (layer, view, token) mean over windows
    n = c.cfg["num_inference_step"]
    out, names = [], None
    for i in range(len(W)):
        buf2 = wm(c, split(c, lats[i])[0], a.wm_seeds[1], c.F)
        C = conditions(c, i, W, bufs, mean, lates, buf2)
        names = names or list(C)
        assert list(C) == names
        out.append([[act(c, b, hists[i], l, n, s, None).cpu().numpy() for s in a.seeds] for b, l in C.values()])
        print(f"window {i + 1}/{len(W)} ep {W[i]['ep']} t {W[i]['t']}", flush=True)
    norm = np.array(out, np.float32)  # [N, conds, K, 54, 26]
    np.savez(os.path.join(a.out, "actions.npz"), norm=norm, raw=c.denorm(norm), conds=names, seeds=a.seeds, steps=n)
    return names


def profile(c, a, W):
    weights_mb = torch.cuda.memory_allocated() / 2**20  # model, VAE and prompt only
    w, steps = W[0], [c.cfg["num_inference_step"], *a.low_steps]
    x, hist = pixels(c, w), history(c, w)
    var = [("native", c.Vw, c.F), ("no_future_slots", c.Vw, c.M)] + ([] if c.n_late else [("no_tactile_view", c.Vw - 1, c.F)])
    rows = []
    for name, V, F in var:  # variants other than native are timing only: not the trained model
        for n in steps:
            for r in range(a.warmup + a.repeats):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                e0 = mark()
                lw, late = split(c, encode(c, x))
                e1 = mark()
                buf = wm(c, lw[:V], a.wm_seeds[0], F)
                e2 = mark()
                ev = []
                act(c, buf, hist, late, n, a.seeds[0], ev)
                torch.cuda.synchronize()
                if r >= a.warmup:
                    rows.append(dict(variant=name, steps=n, vae_ms=e0.elapsed_time(e1), wm_ms=e1.elapsed_time(e2),
                                     act_step_ms=[ev[k].elapsed_time(ev[k + 1]) for k in range(n)],
                                     act_ms=ev[0].elapsed_time(ev[n]), total_ms=e0.elapsed_time(ev[n]),
                                     peak_mb=torch.cuda.max_memory_allocated() / 2**20))
    sa = []  # actions at every step setting for every profile window and seed (D-001: 10 vs 5 action steps)
    for w in W:
        lw, late = split(c, encode(c, pixels(c, w)))
        buf, h = wm(c, lw, a.wm_seeds[0], c.F), history(c, w)
        sa.append([[act(c, buf, h, late, n, s, None).cpu().numpy() for s in a.seeds] for n in steps])
    np.savez(os.path.join(a.out, "steps_actions.npz"), norm=np.array(sa, np.float32), steps=steps, seeds=a.seeds)  # [W, S, K, 54, 26]
    ref = {}
    if not c.n_late:
        pipe = CustomPipeline(FlowMatchEulerDiscreteScheduler(), c.vae, None, None, c.m)
        for n in steps:
            e0 = mark()
            p = pipeline_action(c, pipe, x, hist, n, a.wm_seeds[0])
            e1 = mark()
            torch.cuda.synchronize()
            mine = act(c, wm(c, split(c, encode(c, x))[0], a.wm_seeds[0], c.F), hist, None, n, a.wm_seeds[0], None)
            ref[n] = dict(pipeline_ms=e0.elapsed_time(e1), max_abs_diff_vs_pilot=float((p - mine).abs().max()))
    dump(dict(rows=rows, pipeline=ref, weights_mb=weights_mb), os.path.join(a.out, "profile.json"))
    for name, _, _ in var:
        for n in steps:
            r = [q for q in rows if q["variant"] == name and q["steps"] == n]
            print(name, n, {k: round(float(np.median([q[k] for q in r])), 2) for k in ["vae_ms", "wm_ms", "act_ms", "total_ms", "peak_mb"]})


def dump(obj, path):
    with open(path, "x") as f:
        json.dump(obj, f, indent=1)


def sha(path, n):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def run(a):
    os.makedirs(a.out)  # refuses an existing directory
    assert all(s > 0 for s in a.seeds + a.wm_seeds), "seed 0 is falsy in custom_pipeline.py:764"
    c = Ctx(a)
    W = windows(c, a.episodes, a.n_windows, a.mem_stride)
    meta = dict(argv=a.argv, args={k: v for k, v in vars(a).items() if k != "argv"}, time=datetime.datetime.now().isoformat(),
                torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if c.dev.type == "cuda" else "cpu",
                ckpt=os.path.abspath(a.ckpt), ckpt_sha256_first64MB=sha(a.ckpt, 64 << 20),
                config=os.path.abspath(a.config), config_sha256=sha(a.config, -1), prompt_sha256=sha(a.prompt_file, -1),
                vtam_commit=subprocess.run(["git", "-C", VTAM, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip(),
                views=c.cams[: c.Vw], late_views=c.cams[c.Vw:], latent=dict(M=c.M, F=c.F, h=c.h, w=c.w),
                groups={k: [v.start, v.stop, t.start, t.stop] for k, (v, t) in c.groups.items()})
    np.savez(os.path.join(a.out, "windows.npz"), ep=[w["ep"] for w in W], t=[w["t"] for w in W],
             mem=[w["mem"] for w in W], phase=[w["phase"] for w in W], donor=[w["donor"] for w in W],
             parquet=[os.path.basename(w["e"]["path"]) for w in W], state=[w["state"] for w in W],
             state_norm=[c.norm_state(w["state"]) for w in W], gt_state=[w["gt_state"] for w in W], gt_act=[w["gt_act"] for w in W])
    with torch.inference_mode():
        if a.mode == "profile":
            profile(c, a, W)
        else:
            bufs, lats, lates, hists, feats = observe(c, W, a.wm_seeds[0])
            np.savez(os.path.join(a.out, "feats.npz"), **feats)
            if a.mode == "intervene":
                meta["conds"] = intervene(c, a, W, bufs, lats, lates, hists)
            if a.mode == "localize":
                meta["groups"] = localize(c, a, W, bufs, hists)
            if a.mode == "specific":
                meta["conds"] = specific(c, a, W, bufs, hists)
    dump(meta, os.path.join(a.out, "meta.json"))


def embed(a):
    from transformers import T5EncoderModel, T5Tokenizer
    tok = T5Tokenizer.from_pretrained(a.ltx, subfolder="tokenizer")
    enc = T5EncoderModel.from_pretrained(a.ltx, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(a.device).eval()
    cond = get_text_conditions(tok, enc, a.prompt)  # bf16, 128 tokens, as the trainer (ge_trainer.py:680)
    with open(a.out, "xb") as f:
        torch.save(dict(embeds=cond["prompt_embeds"].cpu(), mask=cond["prompt_attention_mask"].cpu(), prompt=a.prompt), f)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("embed")
    for k in ["ltx", "prompt", "out", "device"]:
        e.add_argument("--" + k, required=True)
    base = argparse.ArgumentParser(add_help=False)
    for k in ["config", "ckpt", "ltx", "prompt_file", "out", "device"]:
        base.add_argument("--" + k, required=True)
    base.add_argument("--arm", required=True, choices=["full", "latefuse"])
    base.add_argument("--episodes", required=True, nargs="+")
    base.add_argument("--n_windows", required=True, type=int)
    base.add_argument("--mem_stride", required=True, type=int)
    base.add_argument("--wm_seeds", required=True, nargs=2, type=int, help="native and reseed world-model noise")
    base.add_argument("--seeds", required=True, nargs="+", type=int, help="K action-sampler seeds")
    pr = sub.add_parser("profile", parents=[base])
    pr.add_argument("--low_steps", required=True, nargs="+", type=int)
    pr.add_argument("--warmup", required=True, type=int)
    pr.add_argument("--repeats", required=True, type=int)
    sub.add_parser("features", parents=[base])
    sub.add_parser("intervene", parents=[base])
    lo = sub.add_parser("localize", parents=[base])
    lo.add_argument("--layer_seed", required=True, type=int)
    lo.add_argument("--n_random", required=True, type=int)
    sub.add_parser("specific", parents=[base])
    a = p.parse_args(argv)
    a.argv = argv
    if a.mode == "embed":
        embed(a)
    else:
        run(a)


if __name__ == "__main__":
    main(sys.argv[1:])
