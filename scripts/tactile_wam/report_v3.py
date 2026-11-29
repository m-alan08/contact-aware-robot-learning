"""Tables and figures for predictability v3. python scripts/tactile_wam/report_v3.py results/predictability/v3"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); A = json.loads((D / "ALL.json").read_text()); FIG = D / "figures"; FIG.mkdir(exist_ok=True)
tasks = [t for t in A if t in ("chip", "wipe")]
fmt = lambda c: f"{c['mean']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}], dz {c['dz']:+.2f}, {c['n_pos']}/{c['n']} pos, p {c['p']:.4f}"
L = ["# Predictability v3 (unique GelSight updates, physical time, dynamic targets)", "",
     f"Effective GelSight rate (updates/s): " + "; ".join(f"{t} {np.mean(A[t]['sensor_rate_hz']):.2f} (range {min(A[t]['sensor_rate_hz']):.2f}-{max(A[t]['sensor_rate_hz']):.2f})" for t in tasks), "",
     "Primary family (dD, h = 0.3 s, L = 0.5 s), Holm-adjusted over 8 contrasts:", ""]
L += [f"- {k}: p_holm = {v:.4f}" for k, v in A["holm_primary_dD"].items()]
for t in tasks:
    for target, cell in A[t]["cells"].items():
        L += ["", f"## {t} {target} (h 0.3 s, L 0.5 s)", "", "| model | skill vs zero change (mean) | nMSE (mean) |", "|---|---|---|"]
        for m in ("AR-lin", "AR-nl", "VPA", "VPA+H", "VPA+H-nl"):
            L.append(f"| {m} | {np.mean(cell[m]['skill_zero']):+.3f} | {np.mean(cell[m]['nmse']):.3f} |")
        L += [""] + [f"- {k}: {fmt(v)}" for k, v in cell["contrasts"].items()]
(D / "TABLES.md").write_text("\n".join(L))
# Figure: sweep heatmaps (incremental history; AR skill) per task
H = sorted({float(k.split("|")[0][2:]) for k in A[tasks[0]]["sweep"]}); Hz = sorted({float(k.split("|")[1][2:]) for k in A[tasks[0]]["sweep"]})
fig, axes = plt.subplots(2, len(tasks), figsize=(5 * len(tasks), 7))
for j, t in enumerate(tasks):
    for i, (key, ttl) in enumerate((("inc_history", "nMSE reduction from tactile history (VPA+H vs VPA)"), ("ar_skill", "AR-lin skill vs zero change"))):
        M = np.array([[A[t]["sweep"][f"L={l}|h={h}"][key]["mean"] for h in Hz] for l in H])
        P = np.array([[A[t]["sweep"][f"L={l}|h={h}"][key]["n_pos"] for h in Hz] for l in H])
        ax = axes[i, j]; vmax = np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for a in range(len(H)):
            for b in range(len(Hz)):
                ax.text(b, a, f"{M[a, b]:+.2f}\n{P[a, b]}/8", ha="center", va="center", fontsize=6)
        ax.set_xticks(range(len(Hz))); ax.set_xticklabels([f"{h}s" for h in Hz]); ax.set_yticks(range(len(H))); ax.set_yticklabels([f"{l}s" for l in H])
        ax.set_xlabel("horizon"); ax.set_ylabel("tactile history length"); ax.set_title(f"{t}: {ttl}", fontsize=8); fig.colorbar(im, ax=ax, fraction=.04)
fig.suptitle("Deformation change dD, unique GelSight updates; cell = mean over 8 held-out episodes, n positive episodes", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig3_history_horizon_sweep.png", dpi=160); plt.close(fig)
print("\n".join(L))
