"""Tables and figures for predictability v2 (CPU). python scripts/tactile_wam/report_v2.py results/predictability/v2"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path(sys.argv[1]); FIG = D / "figures"; FIG.mkdir(exist_ok=True)
SETS = ["V+P", "V+P+H", "H"]
f = lambda v: f"{v['mean']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"


def load(tag):
    p = D / f"{tag}_ALL.json"
    return json.loads(p.read_text()) if p.exists() else None


main = load("main")
lines = ["# Predictability v2: results tables", "", "Episode-level means over 8 held-out episodes per task (LOEO), 95% episode-bootstrap CIs.",
         "Skill vs persistence > 0 means the model beats 'touch stays as it is'; R2 is whole-episode, held-out.", ""]
for key, cell in main.items():
    lines += [f"## {key}", "", "| model | R2 | NRMSE | skill vs mean | skill vs persistence |", "|---|---|---|---|---|"]
    for m in ("ridge", "hgb"):
        for s in SETS:
            c = cell.get(f"{m}:{s}")
            if c:
                lines.append(f"| {m} {s} | {f(c['r2'])} | {f(c['nrmse'])} | {f(c['skill_vs_mean'])} | {f(c['skill_vs_persist'])} |")
    for m in ("ridge", "hgb"):
        inc = cell.get(f"{m}:incremental_history")
        if inc:
            lines.append(f"\nIncremental history ({m}): normalised-MSE reduction {f(inc)}, {inc['n_pos']}/8 episodes positive, exact sign-flip p = {inc['sign_flip_p']:.4f}")
            for lk, nm in (("lab_g", "GelSight labels"), ("lab_p", "proprio labels")):
                ph_ = inc.get("phases", {}).get(lk, {})
                if ph_:
                    lines.append(f"  - by phase ({nm}): " + "; ".join(f"{p} {v['mean']:+.3f} (n={v['n']}, p={v['sign_flip_p']:.3f})" for p, v in ph_.items()))
    lines.append("")
rob = {t: load(t) for t in ("res12x16", "alphawide")}
lines += ["## Robustness (ridge; skill vs persistence, V+P and V+P+H; incremental-history mean)", "",
          "| cell | main V+P | main V+P+H | 12x16 V+P | 12x16 V+P+H | wide-alpha V+P | wide-alpha V+P+H | inc main / 12x16 / wide |", "|---|---|---|---|---|---|---|---|"]
for key in main:
    row = [key]
    for t, r in (("main", main), ("res12x16", rob["res12x16"]), ("alphawide", rob["alphawide"])):
        for s in ("V+P", "V+P+H"):
            row.append(f"{r[key][f'ridge:{s}']['skill_vs_persist']['mean']:+.2f}" if r and key in r else "-")
    row.append(" / ".join(f"{r[key]['ridge:incremental_history']['mean']:+.3f}" if r and key in r else "-" for r in (main, rob["res12x16"], rob["alphawide"])))
    lines.append("| " + " | ".join(row) + " |")
(D / "TABLES.md").write_text("\n".join(lines))

# Figure 1: skill vs persistence and vs mean, per task x target x horizon
keys = list(main)
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
x = np.arange(len(keys)); w = 0.13
for ai, metric in enumerate(("skill_vs_mean", "skill_vs_persist")):
    ax = axes[ai]
    for j, (m, s) in enumerate([(m, s) for m in ("ridge", "hgb") for s in SETS]):
        vals = [main[k].get(f"{m}:{s}", {}).get(metric) for k in keys]
        mu = [v["mean"] if v else np.nan for v in vals]
        err = np.array([[v["mean"] - v["ci95"][0], v["ci95"][1] - v["mean"]] if v else [0, 0] for v in vals]).T
        ax.bar(x + (j - 2.5) * w, np.clip(mu, -2, 1), w, yerr=err, capsize=1.5, label=f"{m} {s}",
               color=plt.cm.tab20(j * 2 + (0 if m == "ridge" else 1)), alpha=0.9)
    ax.axhline(0, color="k", lw=0.7); ax.set_ylim(-2, 1.05)
    ax.set_ylabel({"skill_vs_mean": "skill vs training mean", "skill_vs_persist": "skill vs persistence"}[metric])
axes[0].legend(ncol=6, fontsize=7, loc="lower left")
axes[1].set_xticks(x); axes[1].set_xticklabels([k.replace("|", "\n") for k in keys], fontsize=7)
fig.suptitle("Held-out-episode predictability of GelSight from vision (V), proprio (P) and tactile history (H). Bars clipped at -2; 95% episode CIs.", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig1_skill.png", dpi=160); plt.close(fig)

# Figure 2: incremental history per episode (paired), all cells
fig, ax = plt.subplots(figsize=(12, 3.5))
for i, k in enumerate(keys):
    for j, m in enumerate(("ridge", "hgb")):
        inc = main[k].get(f"{m}:incremental_history")
        if not inc:
            continue
        pe = np.array(inc["per_episode"])
        ax.scatter(np.full(len(pe), i + (j - .5) * .3), pe, s=8, color=f"C{j}", alpha=.7, label=m if i == 0 else None)
        ax.errorbar(i + (j - .5) * .3, inc["mean"], yerr=[[inc["mean"] - inc["ci95"][0]], [inc["ci95"][1] - inc["mean"]]], color="k", capsize=2)
ax.axhline(0, color="k", lw=.7); ax.set_xticks(range(len(keys))); ax.set_xticklabels([k.replace("|", "\n") for k in keys], fontsize=7)
ax.set_ylabel("NMSE(V+P) - NMSE(V+P+H)"); ax.legend(fontsize=7)
ax.set_title("Incremental information in tactile history (positive = history helps); dots = held-out episodes", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig2_incremental_history.png", dpi=160); plt.close(fig)
print("\n".join(lines[:60]))
