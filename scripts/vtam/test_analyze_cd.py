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
