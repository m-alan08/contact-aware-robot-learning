"""CPU test: a tiny random VTAM (3 layers, width 24) through pilot.py's intervene, features and profile paths.

Run: VTAM_ROOT=<VTAM clone> python -m pytest -q -s scripts/vtam/test_pilot_tiny.py
"""
import argparse, io, json, os, sys, time, types

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot  # noqa: E402

CFG = os.path.join(pilot.VTAM, "configs/real_world/chip_pick_and_place")
TINY = dict(num_layers=3, num_attention_heads=2, attention_head_dim=12, cross_attention_dim=24, caption_channels=32,
            in_channels=16, out_channels=16, action_num_attention_heads=2, action_attention_head_dim=8)
N_EP, T_EP, N_WIN, STRIDE = 3, 80, 6, 5


def tiny_cfg(tmp, name):
    cfg = yaml.safe_load(open(os.path.join(CFG, name)))
    cfg["diffusion_model"]["config"].update(TINY)
    cfg["data"]["val"]["sample_size"] = [64, 96]
    path = os.path.join(tmp, name)
    yaml.safe_dump(cfg, open(path, "w"))
    return path, cfg


def png(rng):
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (72, 96, 3), dtype=np.uint8)).save(b, format="PNG")
    return dict(bytes=b.getvalue(), path="frame.png")


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("vtam"))
    rng, st = np.random.default_rng(0), json.load(open(os.path.join(CFG, "stats.json")))
    lo, hi = (np.array(st["task_chip_force_in_action_state_joint"][k]) for k in ["q01", "q99"])
    eps = []
    for e in range(N_EP):
        state = rng.uniform(lo, hi, (T_EP, 16)).astype(np.float32)
        df = pd.DataFrame(dict(episode_index=[e] * T_EP, state=list(state), actions=list(state[:, :7]),
                               **{c: [png(rng) for _ in range(T_EP)] for c in ["realsense_0", "realsense_1", "gelsight"]}))
        eps.append(os.path.join(tmp, f"episode_{e:06d}.parquet"))
        df.to_parquet(eps[-1])
    torch.manual_seed(0)
    vae = pilot.AutoencoderKLLTXVideo(latent_channels=16, block_out_channels=(8, 8, 8, 8), decoder_block_out_channels=(8, 8, 8, 8),
                                      layers_per_block=(1, 1, 1, 1, 1), decoder_layers_per_block=(1, 1, 1, 1, 1))
    vae.save_pretrained(os.path.join(tmp, "ltx", "vae"))
    prompt = os.path.join(tmp, "prompt.pt")
    torch.save(dict(embeds=torch.randn(1, 128, 32).bfloat16(), mask=torch.arange(128)[None] < 12, prompt="tiny"), prompt)
    arms = {}
    for arm, name in [("full", "stage2_vtam.yaml"), ("latefuse", "ablation_tactile_vae_to_expert.yaml")]:
        path, cfg = tiny_cfg(tmp, name)
        m = pilot.LTXVideoTransformer3DModel(**cfg["diffusion_model"]["config"])
        if arm == "latefuse":  # zero-init in the model; the trained marker is non-zero (NOTES.md)
            m.tactile_late_fuse_view_embed.data.normal_()
        ckpt = os.path.join(tmp, f"{arm}.safetensors")
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, ckpt)
        arms[arm] = (path, ckpt)
    return dict(tmp=tmp, eps=eps, prompt=prompt, ltx=os.path.join(tmp, "ltx"), arms=arms)


def argv(A, mode, arm, out):
    cfg, ckpt = A["arms"][arm]
    return [mode, "--config", cfg, "--ckpt", ckpt, "--ltx", A["ltx"], "--prompt_file", A["prompt"], "--out", out,
            "--device", "cpu", "--arm", arm, "--episodes", *A["eps"], "--n_windows", str(N_WIN),
            "--mem_stride", str(STRIDE), "--wm_seeds", "42", "43", "--seeds", "7", "8"]


def ctx(A, arm):
    return pilot.Ctx(argparse.Namespace(
        config=A["arms"][arm][0], ckpt=A["arms"][arm][1], ltx=A["ltx"], prompt_file=A["prompt"], device="cpu", arm=arm))


@torch.inference_mode()
def test_swap_rows_and_pipeline_parity(assets):
    c = ctx(assets, "full")
    W = pilot.windows(c, assets["eps"], N_WIN, STRIDE)
    assert all(W[w["donor"]]["ep"] != w["ep"] for w in W)
    bufs, lats, lates, hists, _ = pilot.observe(c, W, 42)
    assert bufs[0].shape == (3, 3, c.F * c.h * c.w, 24)  # [L, v, (f h w), d]
    nat, don = bufs[0], bufs[W[0]["donor"]]
    ed = pilot.put(nat, don, c.groups["fut_tac"])
    fut = c.groups["fut_tac"][1]
    assert torch.equal(ed[:, :, : fut.start], nat[:, :, : fut.start])  # (iii) current rows of every view untouched
    assert torch.equal(ed[:, :2], nat[:, :2])  # visual views untouched
    assert torch.equal(ed[:, 2:, fut], don[:, 2:, fut]) and not torch.equal(ed, nat)
    x = pilot.pixels(c, W[0])
    pipe = pilot.CustomPipeline(pilot.FlowMatchEulerDiscreteScheduler(), c.vae, None, None, c.m)
    for n in [10, 3]:  # decomposed loop == upstream CustomPipeline.infer, bit for bit
        ref = pilot.pipeline_action(c, pipe, x, hists[0], n, 42)
        mine = pilot.act(c, pilot.wm(c, lats[0], 42, c.F), hists[0], None, n, 42, None)
        assert torch.equal(ref, mine), (n, (ref - mine).abs().max())
    print("\nrows outside fut_tac unchanged; pipeline parity exact for 10 and 3 steps")


def check_actions(out, swaps):
    A = np.load(os.path.join(out, "actions.npz"))
    conds, x = list(A["conds"]), A["norm"]
    assert x.shape == (N_WIN, len(conds), 2, 54, 26) and np.isfinite(x).all()
    nat = x[:, conds.index("native")]
    assert np.array_equal(nat, x[:, conds.index("native_rep")])  # (i) same noise -> bit-identical
    assert (np.abs(nat[:, 0] - nat[:, 1]).max(axis=(1, 2)) > 0).all()  # different sampler seeds differ
    for s in swaps:  # (ii) hook is live in every window
        d = np.abs(x[:, conds.index(s)] - nat).max(axis=(1, 2, 3))
        assert (d > 0).all(), s
        print(f"{s}: max|delta| per window {np.round(d, 4).tolist()}")
    return conds


def test_intervene_full(assets):
    out = os.path.join(assets["tmp"], "run_full")
    t0 = time.time()
    pilot.main(argv(assets, "intervene", "full", out))
    print(f"\nintervene full: {time.time() - t0:.1f}s")
    conds = check_actions(out, ["fut_tac_donor", "fut_tac_mean", "fut_tac_reseed", "fut_vis_donor", "cur_tac_donor", "wm_reseed"])
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["conds"] == conds and len(meta["ckpt_sha256_first64MB"]) == 64 and meta["views"] == ["realsense_0", "realsense_1", "gelsight"]
    F = np.load(os.path.join(out, "feats.npz"))
    assert F["buf_pool"].shape == (N_WIN, 3, 3, 6, 24) and F["buf_pool"].dtype == np.float32
    assert F["lat_pool"].shape == (N_WIN, 3, 4, 16)
    wn = np.load(os.path.join(out, "windows.npz"))
    assert (wn["ep"] != wn["ep"][wn["donor"]]).all() and wn["gt_state"].shape == (N_WIN, 54, 16)
    with pytest.raises(FileExistsError):
        pilot.main(argv(assets, "intervene", "full", out))


def test_intervene_latefuse(assets):
    out = os.path.join(assets["tmp"], "run_late")
    pilot.main(argv(assets, "intervene", "latefuse", out))
    conds = check_actions(out, ["cur_tac_donor", "fut_vis_donor"])
    assert not any(k.startswith("fut_tac") for k in conds)
    assert np.load(os.path.join(out, "feats.npz"))["buf_pool"].shape == (N_WIN, 3, 2, 6, 24)


def test_profile_with_cpu_shim(assets, monkeypatch):
    class Ev:  # CPU stand-in for torch.cuda.Event, test only
        def __init__(self, enable_timing):
            self.t = None

        def record(self):
            self.t = time.perf_counter()

        def elapsed_time(self, o):
            return (o.t - self.t) * 1e3

    shim = types.SimpleNamespace(Event=Ev, synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                                 max_memory_allocated=lambda: 0, memory_allocated=lambda: 0)
    for k, v in vars(shim).items():
        monkeypatch.setattr(torch.cuda, k, v)
    out = os.path.join(assets["tmp"], "prof")
    pilot.main(argv(assets, "profile", "full", out) + ["--low_steps", "5", "--warmup", "1", "--repeats", "2"])
    P = json.load(open(os.path.join(out, "profile.json")))
    assert {(r["variant"], r["steps"]) for r in P["rows"]} == {(v, n) for v in ["native", "no_future_slots", "no_tactile_view"] for n in [10, 5]}
    assert all(len(r["act_step_ms"]) == r["steps"] for r in P["rows"])
    assert all(v["max_abs_diff_vs_pilot"] == 0 for v in P["pipeline"].values())
    S = np.load(os.path.join(out, "steps_actions.npz"))["norm"]   # [W, steps, K, 54, 26]
    assert S.shape[:2] == (N_WIN, 2) and np.isfinite(S).all() and not np.array_equal(S[:, 0], S[:, 1])


def test_pooled_features_survive_large_activations():
    """G1 on the real weights failed: float16 pooling overflowed (DiT hidden states exceed 65504). Pool must stay finite."""
    from einops import reduce
    b = torch.full((28, 3, 288, 8), 1e5, dtype=torch.bfloat16)          # [L, v, (f h w), d] with a massive activation
    p = pilot.pool_buffer(b, F=6, h=6)
    assert p.dtype == torch.float32 and torch.isfinite(p).all() and p.shape == (28, 3, 6, 8)


def test_layer_groups_and_put_layers():
    g = pilot.layer_groups(28, 0, 6)                                          # re-exported from groups.py
    assert g["cross_view"] == list(range(0, 28, 3)) and len(g["within_view"]) == 18 and sorted(g["early"] + g["mid"] + g["late"]) == list(range(28))
    assert {k for k in g if k.startswith("random")} == {f"random{n}_{j}" for n in (9, 10, 18) for j in range(6)}
    assert g == pilot.layer_groups(28, 0, 6)                                  # fixed seed: same random groups
    buf, src = torch.zeros(5, 3, 8, 4), torch.ones(5, 3, 8, 4)
    out = pilot.put_layers(buf, src, (slice(2, 3), slice(0, 4)), [1, 3])
    assert out[[1, 3]][:, 2, :4].eq(1).all() and out.sum() == 2 * 4 * 4 and buf.eq(0).all()


def test_localize_full(assets):
    out = os.path.join(assets["tmp"], "loc")
    pilot.main(argv(assets, "localize", "full", out) + ["--layer_seed", "0", "--n_random", "2"])
    z = np.load(os.path.join(out, "localize.npz"))
    conds, norm = list(z["conds"]), z["norm"]                                 # [N, conds, K, 54, 26]
    assert conds[:7] == ["native", "all", "cross_view", "within_view", "early", "mid", "late"] and norm.shape[:3] == (N_WIN, len(conds), 2)
    assert np.isfinite(norm).all() and not np.array_equal(norm[:, conds.index("all")], norm[:, 0])   # the swap is live


def test_specific_full(assets):
    out = os.path.join(assets["tmp"], "spec")
    pilot.main(argv(assets, "specific", "full", out))
    z = np.load(os.path.join(out, "specific.npz"))
    conds, norm = list(z["conds"]), z["norm"]                                 # [N, 7, K, 54, 26]
    assert conds == ["native"] + [f"{g}_{k}" for g in ("cur_tac", "cur_vis0", "cur_vis1") for k in ("all", "late")]
    assert norm.shape[:3] == (N_WIN, 7, 2) and np.isfinite(norm).all()
    for k in range(1, 7):                                                     # every swap is live
        assert not np.array_equal(norm[:, k], norm[:, 0]), conds[k]
    assert not np.array_equal(norm[:, 1], norm[:, 3])                         # touch rows and camera rows differ
    assert json.loads(str(z["groups"]))["cur_tac_late"] == ["cur_tac", [2]]   # late third of 3 layers
