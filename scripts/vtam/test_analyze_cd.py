"""Known-answer tests for analyze_cd.py's effect, noise-floor and verdict rules (synthetic actions, CPU, no VTAM)."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_cd import G, J, boot, effects, jsonable, verdict  # noqa: E402

CONDS = ["native", "native_rep", "fut_tac_donor", "fut_vis0_donor"]


def fake(tac, vis, n=40, k=4, noise=0.01, seed=0):
    """Native = base + per-seed noise; a swap adds a fixed offset of the given size on all dims, same noise per seed."""
    r = np.random.default_rng(seed)
    base, eps = r.normal(size=(n, 1, 1, 54, 26)), noise * r.normal(size=(n, 1, k, 54, 26))
    off = lambda s: s * r.normal(size=(n, 1, 1, 54, 26))
    return np.concatenate([base + eps, base + eps, base + eps + off(tac), base + eps + off(vis)], 1)   # [N, C, K, 54, 26]


def rule(norm):
    ep = np.repeat(np.arange(5), 8)
    E, floor = effects(norm, CONDS, J)
    ratio = E[:, 2] / floor
    return verdict(boot(ep, ratio, np.median), boot(ep, E[:, 2] - E[:, 3], np.median)), E, floor


def test_planted_tactile_effect_is_specific():
    v, E, floor = rule(fake(tac=0.05, vis=0.0))
    assert v == "present, position-specific" and np.allclose(E[:, 0], 0) and np.allclose(E[:, 1], 0) and (floor > 0).all()


def test_equal_effects_are_not_specific():
    assert rule(fake(tac=0.05, vis=0.05))[0] == "present, not specific to tactile rows"


def test_no_effect_is_absent():
    assert rule(fake(tac=0.0, vis=0.0))[0] == "absent"


def test_effect_below_floor_is_not_present():
    assert rule(fake(tac=0.002, vis=0.0))[0] in ("absent", "inconclusive")


def test_gripper_slice_is_one_dim():
    assert G.stop - G.start == 1 and J.stop - J.start == 6


def test_summary_serializes_numpy_scalars():
    import json
    assert json.loads(json.dumps({"steps": [np.int64(10), np.int64(5)], "ms": np.float32(1.5)}, default=jsonable)) == {"steps": [10, 5], "ms": 1.5}


def test_localize_known_answer(tmp_path):
    """Only cross-view layers carry the planted effect: cross_view is localized, within_view is not."""
    import json, types
    from analyze_cd import localize_task
    from groups import layer_groups
    g = layer_groups(28, 0, 6)
    r = np.random.default_rng(1)
    n, k = 24, 4
    base, eps = r.normal(size=(n, 1, 1, 54, 26)), 0.01 * r.normal(size=(n, 1, k, 54, 26))
    dirn = r.normal(size=(n, 1, 1, 54, 26))
    w = np.array([0.02 if i % 3 == 0 else 0.0 for i in range(28)])            # per-layer weight: cross-view layers only
    conds = ["native", *g]
    norm = np.concatenate([base + eps] + [base + eps + w[ls].sum() * dirn for ls in g.values()], 1)
    d = tmp_path / "c2_localize_chip_full"
    d.mkdir()
    np.savez(d / "localize.npz", norm=norm.astype(np.float32), conds=conds, groups=json.dumps(g))
    np.savez(d / "windows.npz", ep=np.repeat([10, 50, 90], 8))
    res = localize_task(types.SimpleNamespace(out_root=str(tmp_path)), "chip")
    assert res["groups"]["cross_view"]["localized"] and abs(res["groups"]["cross_view"]["share_of_all"] - 1) < 0.05
    assert not res["groups"]["within_view"]["localized"] and res["groups"]["within_view"]["share_of_all"] < 0.05


def test_probe_known_answers():
    """At the real settings (n 40, 8 PCA components, alpha 1): a target carried by a dominant factor of the late
    future-touch rows is predicted from them and not from the state; a pure-noise target is not predicted."""
    from probe import feature_sets, loeo_r2
    r = np.random.default_rng(0)
    n = 40
    z = r.normal(size=n)                                                       # one dominant factor in the late future-touch rows
    buf, state, ep = r.normal(size=(n, 28, 3, 6, 16)), r.normal(size=(n, 16)), np.repeat(np.arange(5), 8)
    buf[:, 19:28, 2, 4:6] += 5 * z[:, None, None, None] * r.normal(size=16)
    sets = feature_sets(buf, state)
    assert set(sets) == {"state"} | {f"state+{a}_{b}" for a in ("fut_tac", "cur_tac", "fut_vis") for b in ("early", "mid", "late")}
    y = z + 0.1 * r.normal(size=n)
    assert loeo_r2(sets["state+fut_tac_late"], y, ep, 8, 1.0) > 0.8 and loeo_r2(sets["state"], y, ep, 8, 1.0) < 0.2
    assert loeo_r2(sets["state+fut_tac_late"], r.normal(size=n), ep, 8, 1.0) < 0.2


def test_probe_constant_training_column_does_not_explode():
    """C-003 first run: a state dimension constant in the training fold but not in the held-out episode blew R2 up to
    -16000 (division by a near-zero standard deviation). Such columns must be dropped, not amplified."""
    from probe import loeo_r2
    r = np.random.default_rng(0)
    n, ep = 40, np.repeat(np.arange(5), 8)
    X = r.normal(size=(n, 6))
    X[:, 0] = np.where(ep == 4, 3.0, 1e-7 * r.normal(size=n))                  # nearly constant except in one episode
    y = X[:, 1] + 0.1 * r.normal(size=n)
    assert loeo_r2(X, y, ep, 4, 1.0) > 0.5
    X[:, 0] = np.where(ep == 4, 3.0, 1e-3 * r.normal(size=n))                  # small but non-trivial training spread
    assert loeo_r2(X, y, ep, 4, 1.0) > 0.5


def specific_case(tmp_path, scale, task):
    """Planted C-004 outputs: each swap adds scale[cond] x one direction shared by every condition in a window (so the
    order of effects is fixed, not drawn), on top of the same per-seed noise as native."""
    import types
    from analyze_cd import specific_task
    conds = ["native"] + [f"{g}_{k}" for g in ("cur_tac", "cur_vis0", "cur_vis1") for k in ("all", "late")]
    r = np.random.default_rng(2)
    n, k = 40, 4
    base, eps, dirn = r.normal(size=(n, 1, 1, 54, 26)), 0.01 * r.normal(size=(n, 1, k, 54, 26)), r.normal(size=(n, 1, 1, 54, 26))
    norm = np.concatenate([base + eps] + [base + eps + scale[c] * dirn for c in conds[1:]], 1)
    d = tmp_path / f"c4_specific_{task}_full"
    d.mkdir()
    np.savez(d / "specific.npz", norm=norm.astype(np.float32), conds=conds)
    np.savez(d / "windows.npz", ep=np.repeat(np.arange(8), 5))
    return specific_task(types.SimpleNamespace(out_root=str(tmp_path)), task)["joints"]


def test_specific_known_answers(tmp_path):
    """Floor is about 0.035 here; a swap of scale s moves the 6 joints by about 2.45 s."""
    cam = lambda s: {"cur_vis0_all": s, "cur_vis0_late": s / 2, "cur_vis1_all": s, "cur_vis1_late": s / 2}
    r = specific_case(tmp_path, {"cur_tac_all": 0.05, "cur_tac_late": 0.04} | cam(0.005), "touch_only")
    assert r["verdict"] == "present, position-specific" and abs(r["late_share"]["cur_tac"]["median"] - 0.8) < 0.02
    assert abs(r["late_share"]["cur_vis0"]["median"] - 0.5) < 0.02
    r = specific_case(tmp_path, {"cur_tac_all": 0.05, "cur_tac_late": 0.04} | cam(0.05), "equal")
    assert r["verdict"] == "present, not specific to tactile rows"
    r = specific_case(tmp_path, {"cur_tac_all": 0.05, "cur_tac_late": 0.04} | cam(0.045), "small_gap")
    assert r["spec_ci"][0] > 0 and r["verdict"] == "present, specific but under half the noise floor"
    r = specific_case(tmp_path, {"cur_tac_all": 0.05, "cur_tac_late": 0.04} | cam(0.005) | {"cur_vis1_all": 0.06}, "one_view_larger")
    assert r["verdict"] == "present, not specific to tactile rows" and r["spec_by_view"]["cur_vis0"][0] > 0 > r["spec_by_view"]["cur_vis1"][1]
    r = specific_case(tmp_path, {"cur_tac_all": 0.002, "cur_tac_late": 0.001} | cam(0.001), "none")
    assert r["verdict"] in ("absent", "inconclusive")


def test_provenance_known_answers(tmp_path):
    """Values at the stats' median are never outside [q01, q99]; values beyond q99 always are."""
    import json, os
    import pandas as pd
    from provenance import CFG, check
    vtam = os.environ["VTAM_ROOT"]
    st = json.load(open(os.path.join(vtam, "configs/real_world", CFG["chip"], "stats.json")))
    q = {k: (np.array(st[f"task_chip_force_in_action{k}"]["q01"]), np.array(st[f"task_chip_force_in_action{k}"]["q99"]))
         for k in ("_state_joint", "_joint")}
    mid = lambda k, n: np.tile((q[k][0] + q[k][1])[:n] / 2, (20, 1))
    for name, s, a in (("inside", mid("_state_joint", 16), mid("_joint", 7)), ("outside", np.tile(q["_state_joint"][1] + 1, (20, 1)), mid("_joint", 7))):
        d = tmp_path / name / "chip" / "data/chunk-000"
        d.mkdir(parents=True)
        pd.DataFrame(dict(state=list(s), actions=list(a))).to_parquet(d / "episode_000000.parquet")
        r = check(vtam, str(tmp_path / name), "chip")
        assert r["action"]["outside_max"] == 0 and r["state"]["outside_max"] == (0 if name == "inside" else 1)
