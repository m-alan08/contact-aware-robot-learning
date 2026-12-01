"""C-007 (docs/tactile_wam/TOUCH_PATHWAY.md): attention steering hook, planning, and analysis on planted effects.

The hook tests run against VTAM's real Attention and LTXVideoAttentionProcessor2_0 when a VTAM clone is available
(VTAM_ROOT, or third_party/VTAM at 10f6731) together with torch and diffusers==0.32.0; otherwise they are skipped.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "vtam"))
sys.path.insert(0, str(ROOT / "scripts" / "tactile_wam"))
import analyze_pathway as ap  # noqa: E402
import pathway as pw  # noqa: E402

torch = pytest.importorskip("torch")
import steer as S  # noqa: E402

VTAM = os.environ.get("VTAM_ROOT", str(ROOT / "third_party" / "VTAM"))


def vtam_attention(heads=4, dim_head=8, kv_dim=24, seed=0):
    if not Path(VTAM, "models", "ltx_models", "transformer_ltx_multiview.py").exists():
        pytest.skip("no VTAM clone")
    pytest.importorskip("diffusers")
    sys.path.insert(0, VTAM)
    from models.ltx_models.ltx_attention_processor import Attention
    from models.ltx_models.transformer_ltx_multiview import LTXVideoAttentionProcessor2_0
    torch.manual_seed(seed)
    proc = LTXVideoAttentionProcessor2_0()
    a = Attention(query_dim=heads * dim_head, heads=heads, kv_heads=heads, dim_head=dim_head, bias=True,
                  cross_attention_dim=kv_dim, out_bias=True, qk_norm="rms_norm_across_heads", processor=proc).eval()
    return a, proc


def call(attn, h, e):  # exactly how ActionTransformerBlock calls attn2 (AP:170-176)
    return attn(h, encoder_hidden_states=e, image_rotary_emb=None, attention_mask=None, n_view=1)


# ------------------------------------------------------------------ steering hook
def test_view_keys_match_the_action_kv_layout():
    from einops import rearrange
    V, L = 3, 288
    buf = torch.arange(V)[:, None, None].expand(V, L, 1).float()      # each row holds its view id
    kv = rearrange(buf, "(b v) l c -> b (v l) c", v=V)[0, :, 0]        # X:654
    for v in range(V):
        assert (kv[S.view_keys(v, V, L)] == v).all()
    assert S.view_keys(2, 3, 288) == list(range(576, 864))


def test_bias_vector_values():
    b = S.bias_vector(6, [1, 2], 2.0)
    assert torch.allclose(b, torch.tensor([0, np.log(2), np.log(2), 0, 0, 0], dtype=torch.float32))
    assert (S.bias_vector(4, [0], 0.0)[0] == S.KNOCKOUT) and (S.bias_vector(4, [0], 0.0)[1:] == 0).all()


def test_zero_bias_reproduces_vtam_processor():
    attn, _ = vtam_attention()
    h, e = torch.randn(1, 7, 32), torch.randn(1, 12, 24)
    with torch.no_grad():
        ref = call(attn, h, e)
        hooks = S.install([type("Blk", (), {"attn2": attn})()])
        S.set_bias(hooks, [0], S.bias_vector(12, [], 1.0))
        out = call(attn, h, e)
        S.set_bias(hooks, [0], None)
        passthrough = call(attn, h, e)
    assert torch.allclose(out, ref, atol=1e-5) and torch.equal(passthrough, ref)


def test_knockout_equals_attention_over_the_remaining_keys():
    attn, proc = vtam_attention(seed=1)
    h, e = torch.randn(1, 5, 32), torch.randn(1, 12, 24)
    target, keep = [8, 9, 10, 11], list(range(8))
    with torch.no_grad():
        ref = proc(attn, h, encoder_hidden_states=e[:, keep], n_view=1)  # touch keys absent
        hooks = S.install([type("Blk", (), {"attn2": attn})()])
        S.set_bias(hooks, [0], S.bias_vector(12, target, 0.0))
        out = call(attn, h, e)
    assert torch.allclose(out, ref, atol=1e-5)


def test_alpha_multiplies_the_unnormalised_attention_weight():
    attn, _ = vtam_attention(seed=2)
    h, e, target, alpha = torch.randn(1, 3, 32), torch.randn(1, 10, 24), [2, 5], 3.0
    with torch.no_grad():
        q = attn.norm_q(attn.to_q(h)).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        k = attn.norm_k(attn.to_k(e)).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        v = attn.to_v(e).unflatten(2, (attn.heads, -1)).transpose(1, 2)
        w = torch.exp(q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5)
        w[..., target] *= alpha                                          # the stated semantics, explicitly
        manual = attn.to_out[1](attn.to_out[0](((w / w.sum(-1, keepdim=True)) @ v).transpose(1, 2).flatten(2, 3)))
        hooks = S.install([type("Blk", (), {"attn2": attn})()])
        S.set_bias(hooks, [0], S.bias_vector(10, target, alpha))
        out = call(attn, h, e)
    assert torch.allclose(out, manual, atol=1e-5)


def test_install_gives_each_block_its_own_wrapper_even_with_a_shared_processor():
    shared = object()
    blocks = [type("Blk", (), {"attn2": type("A", (), {"processor": shared})()})() for _ in range(4)]
    hooks = S.install(blocks)
    assert len({id(h) for h in hooks}) == 4 and all(h.orig is shared for h in hooks)
    b = S.bias_vector(6, [0], 2.0)
    S.set_bias(hooks, [1, 3], b)
    assert [h.bias is b for h in hooks] == [False, True, False, True]
    S.clear(hooks)
    assert all(h.bias is None for h in hooks)
    S.uninstall(blocks, hooks)
    assert all(blk.attn2.processor is shared for blk in blocks)


# ------------------------------------------------------------------ planning
def fake_episodes(n_ep=3, T=400):
    eps = []
    for k in range(n_ep):
        rng = np.random.default_rng(k)
        eps.append(dict(ep=10 + k, state=rng.normal(size=(T, 16)).astype(np.float32), img={}))
    return eps


def fake_deform(e, cam):  # contact from frame 150 to 300 (onset, sustained, loss phases), small random frames
    T = len(e["state"])
    d = np.zeros(T)
    d[150:300] = 0.2
    rng = np.random.default_rng(e["ep"])
    return d, [rng.integers(0, 255, (4, 4, 3), dtype=np.uint8) for _ in range(T)]


def test_plan_windows_and_sources():
    eps = fake_episodes()
    wins, donors = pw.plan_windows(eps, M=4, stride=20, A=54, per_phase=2, deform_fn=fake_deform)
    assert len(wins) > 6 and {"onset", "sustained"} <= {w["phase"] for w in wins}
    cams = ["realsense_0", "realsense_1", "gelsight"]
    for i, w in enumerate(wins):
        d = wins[donors[i]]
        assert d["ep"] != w["ep"] and (w["mem"] <= w["t"]).all() and (d["mem"] <= d["t"]).all()
        src = pw.sources(w, d, cams)
        assert all(src["N"][c][0] is w["e"] for c in cams)
        for k, swapped in (("Dt", "gelsight"), ("Dc", "realsense_0")):
            assert src[k][swapped][0] is d["e"] and (src[k][swapped][1] == d["mem"]).all()
            assert all(src[k][c][0] is w["e"] for c in cams if c != swapped)
    sub = [wins[i] for i in pw.interleave(wins, 4)]
    assert len({w["ep"] for w in sub}) >= 2


def test_grid_and_cost():
    g = pw.steer_grid(["tac", "cam0"], ["all", "late"], [0.0, 1.0, 2.0, 4.0])
    assert g[0] == ("null", "all", 1.0) and len(g) == 1 + 2 * 2 * 3
    assert pw.n_acts(10, 4, g) == 10 * 4 * (len(pw.DECOMP) + len(g) * 3)


# ------------------------------------------------------------------ analysis on planted effects
def synthetic(direct_tac=True, tac_steer_gain=2.0, cam_steer_gain=1.0, n_ep=6, per_ep=8, K=4, seed=0):
    rng = np.random.default_rng(seed)
    N = n_ep * per_ep
    base = rng.normal(size=(N, 1, 54, 26))
    noise = 0.05 * rng.normal(size=(N, K, 54, 26))
    nat = base + noise                                                   # seed floor about 0.05 * sqrt(2 * 6)
    off = lambda s: s * rng.normal(size=(N, 1, 54, 26)) / np.sqrt(6)    # paired offset, size about s in joint units
    e_t, e_c = off(1.0), off(1.0)
    d = {c: nat.copy() for c in pw.DECOMP}
    d["native_rep"] = nat + off(0.2)
    big, small = (e_t, 0.05 * e_t) if direct_tac else (0.05 * e_t, e_t)
    d |= {"tac_total": nat + e_t, "tac_direct": nat + big, "tac_indirect": nat + small,
          "cam_total": nat + e_c, "cam_direct": nat + 0.05 * e_c, "cam_indirect": nat + e_c}
    for g in pw.THIRDS:
        d[f"tac_direct_{g}"] = nat + big / 3
        d[f"cam_direct_{g}"] = nat + 0.05 * e_c / 3
    grid = pw.steer_grid(["tac", "cam0"], ["all"], [0.0, 2.0])
    st = []
    for t, g, al in grid:
        gt = {"null": 1.0, "tac": tac_steer_gain if al == 2 else 0.3, "cam0": cam_steer_gain if al == 2 else 1.0}[t]
        st.append(np.stack([nat, nat + gt * e_t, nat + e_c]))
    L, V = 28, 3
    contact = np.tile([True, False], N // 2)
    return dict(decomp=np.stack([d[c] for c in pw.DECOMP], 1), decomp_conds=np.array(pw.DECOMP),
                steer=np.stack(st).transpose(2, 0, 1, 3, 4, 5), steer_grid=np.array([f"{t}|{g}|{al:g}" for t, g, al in grid]), inputs=np.array(pw.INPUTS),
                leak=np.abs(rng.normal(size=(N, 4, L, V, 2))) + 0.1, feats=rng.normal(size=(N, L, V, 2, 32)) + contact[:, None, None, None, None],
                ep=np.repeat(np.arange(n_ep), per_ep), t=np.arange(N), phase=np.array(["onset", "sustained"] * (N // 2)),
                contact=contact, innov=np.abs(rng.normal(size=(N, 3))), deform=np.zeros(N))


def run_analysis(tmp_path, **kw):
    np.savez(tmp_path / "pathway.npz", **synthetic(**kw))
    return ap.analyse(str(tmp_path))


def test_analysis_recovers_a_direct_touch_route_and_an_indirect_camera_route(tmp_path):
    r = run_analysis(tmp_path, direct_tac=True)
    assert r["decompose"]["tac_route"].startswith("direct"), r["decompose"]["tac_route"]
    assert r["decompose"]["cam_route"].startswith("indirect"), r["decompose"]["cam_route"]
    assert r["decompose"]["effect_x_floor"]["tac_total"][1] > 1


def test_analysis_recovers_an_indirect_touch_route(tmp_path):
    r = run_analysis(tmp_path, direct_tac=False)
    assert r["decompose"]["tac_route"].startswith("indirect")
    assert r["decompose"]["indirect_share_tac_minus_cam"][1] > -0.2


def test_steering_verdicts(tmp_path):
    r = run_analysis(tmp_path, tac_steer_gain=2.0, cam_steer_gain=1.0)
    p = r["steer"]["primary"]
    assert p["verdict"].startswith("supports") and 1.8 < p["touch_gain"][0] < 2.2
    knock = r["steer"]["configs"]["tac|all|0"]["touch_gain"][0]
    assert 0.25 < knock < 0.35
    r = run_analysis(tmp_path, tac_steer_gain=2.0, cam_steer_gain=2.0)
    assert "not specific" in r["steer"]["primary"]["verdict"]
    r = run_analysis(tmp_path, tac_steer_gain=1.0, cam_steer_gain=1.0)
    assert "does not raise" in r["steer"]["primary"]["verdict"]


def test_markdown_and_probes(tmp_path):
    r = run_analysis(tmp_path)
    assert min(r["probes"]["tac"]) > 0.9                                  # contact is planted in every view's features
    md = ap.markdown([r])
    assert "route (Q1)" in md and "Q2" in md
