"""Contact-label audit (CPU): GelSight-derived vs proprio-derived contact labels on the C-004 episodes, with figures.
  python scripts/tactile_wam/label_audit.py --cache results/predictability --out results/predictability/labels
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phases as ph  # noqa: E402
from predictability_v2 import TASKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for task, (ids, mode) in TASKS.items():
        fig, axes = plt.subplots(len(ids), 1, figsize=(10, 1.6 * len(ids)), sharex=False)
        for ax, e in zip(axes, ids):
            d = np.load(Path(a.cache) / f"feat_{task}_{e}.npz")
            tac, st = d["tac"].astype(float), d["state"].astype(float)
            D = np.abs(tac - tac[0]).mean(1); C = np.r_[0, np.abs(np.diff(tac, axis=0)).mean(1)]
            cg, cp = ph.contact_mask(D), ph.proprio_contact(st, mode)
            z, g = st[:, 9], st[:, 6]
            stats[f"{task}_{e}"] = dict(T=len(D), frac_gelsight=float(cg.mean()), frac_proprio=float(cp.mean()),
                                        kappa=float(ph.kappa(cg, cp)), D_range=[float(D.min()), float(D.max())],
                                        D_at_start=float(D[:10].mean()), z_range_mm=[float(z.min()), float(z.max())],
                                        gripper_range=[float(g.min()), float(g.max())], corr_D_negz=float(np.corrcoef(D, -z)[0, 1]))
            n = lambda x: (x - x.min()) / (np.ptp(x) + 1e-12)
            ax.plot(n(D), label="GelSight deformation", lw=1); ax.plot(n(C), label="GelSight change", lw=.6, alpha=.6)
            ax.plot(n(-z), label="-TCP z", lw=1); ax.plot(n(g), label="gripper", lw=1)
            ax.fill_between(range(len(D)), 1.02, 1.10, where=cg, color="C0", step="mid", label="contact (GelSight)")
            ax.fill_between(range(len(D)), 1.12, 1.20, where=cp, color="C2", step="mid", label=f"contact (proprio: {mode})")
            ax.set_ylabel(f"ep {e}", fontsize=8); ax.set_yticks([]); ax.set_ylim(-0.02, 1.22)
        axes[0].legend(fontsize=6, ncol=6, loc="upper left", bbox_to_anchor=(0, 1.6))
        axes[-1].set_xlabel("frame (30 Hz)")
        fig.suptitle(f"{task}: signals normalised per episode; bars = contact labels", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"labels_{task}.png", dpi=130); plt.close(fig)
    (out / "label_stats.json").write_text(json.dumps(stats, indent=1))
    for k, v in stats.items():
        print(k, {x: (round(y, 3) if isinstance(y, float) else [round(q, 3) for q in y] if isinstance(y, list) else y) for x, y in v.items()})


if __name__ == "__main__":
    main()
