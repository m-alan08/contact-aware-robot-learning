"""Layer groups for C-002 (numpy only, shared by pilot.py and its tests)."""
import numpy as np


def layer_groups(L, seed, n_random):  # C-002: named layer groups and random same-size controls
    cross = [i for i in range(L) if i % 3 == 0]  # blocks that attend across views (transformer_ltx_multiview.py:835)
    third = [t.tolist() for t in np.array_split(np.arange(L), 3)]
    named = {"all": list(range(L)), "cross_view": cross, "within_view": [i for i in range(L) if i % 3],
             "early": third[0], "mid": third[1], "late": third[2]}
    rng = np.random.default_rng(seed)
    rand = {f"random{k}_{j}": sorted(rng.choice(L, k, replace=False).tolist())
            for k in sorted({len(v) for n_, v in named.items() if n_ != "all"}) for j in range(n_random)}
    return named | rand
