"""Pre-experiment audit of E1 (CPU): do VTAM's memory slots and the planned temporal interventions respect the 10 Hz
GelSight update rate, and do the interventions change the model's inputs? Uses the v3 cache (unique-update mask,
48x64 GelSight and camera images) and the exact E1 window/index planner (vtam_plan).

  python scripts/tactile_wam/audit_e1.py --cache results/predictability/v3cache --out results/predictability/audit_e1.json
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interventions as iv  # noqa: E402
import vtam_plan as vp  # noqa: E402
from predictability_v3 import TASKS  # noqa: E402

M, STRIDE, A = 4, 20, 54
VIEWS = ["realsense_0", "realsense_1", "gelsight"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for task, ids in TASKS.items():
        slot_dup, slot_age, rows = [], [], {}
        for e in ids:
            d = np.load(Path(a.cache) / f"{task}_{e}.npz")
            upd_id = np.cumsum(~d["dup"]) - 1                         # which sensor update each frame shows
            last_upd = np.maximum.accumulate(np.where(~d["dup"], np.arange(len(d["dup"])), 0))
            tac, cam = d["tac"], d["realsense_0_img"]
            D = np.abs(tac - tac[0]).mean(1)
            pl = vp.plan_episode(D, M, STRIDE, A, 3, 40)
            for t, phase in pl["windows"]:
                mem = t - STRIDE * np.arange(M - 1, -1, -1)
                u = upd_id[mem]
                slot_dup.append(len(set(u)) < M)                      # two slots show the same sensor update?
                slot_age.append(int(t - last_upd[t]))                 # frames since the current slot's update
                for s in iv.plan():
                    if s.kind == "native" or s.modality == "proprio":
                        continue
                    ix = vp.indices(t, M, STRIDE, s, VIEWS, "gelsight", "realsense_0", pl["ref"], None)
                    r = rows.setdefault(s.name, dict(unchanged_slots=0, slots=0, same_update=0, dpix=[]))
                    tv = ix["mem"]["gelsight"]; cv = ix["mem"]["realsense_0"]
                    if s.modality in ("tactile", "touchvision"):
                        r["same_update"] += int((upd_id[tv] == upd_id[mem]).sum()); r["slots"] += M
                        r["unchanged_slots"] += int(sum(np.array_equal(tac[i], tac[j]) for i, j in zip(tv, mem)))
                        r["dpix"].append(float(np.abs(tac[tv] - tac[mem]).mean()))
                    else:
                        r["slots"] += M
                        r["unchanged_slots"] += int(sum(np.array_equal(cam[i], cam[j]) for i, j in zip(cv, mem)))
                        r["dpix"].append(float(np.abs(cam[cv] - cam[mem]).mean()))
        natural = []                                                    # natural one-update tactile change, for scale
        for e in ids:
            d = np.load(Path(a.cache) / f"{task}_{e}.npz"); u = np.where(~d["dup"])[0]
            natural.append(np.abs(np.diff(d["tac"][u], axis=0)).mean())
        out[task] = dict(windows=len(slot_dup), frac_windows_with_duplicate_slots=float(np.mean(slot_dup)),
                         current_slot_staleness_frames=dict(mean=float(np.mean(slot_age)), max=int(np.max(slot_age))),
                         natural_tactile_change_per_update=float(np.mean(natural)),
                         interventions={k: dict(frac_slots_unchanged=v["unchanged_slots"] / v["slots"],
                                                frac_slots_same_sensor_update=(v["same_update"] / v["slots"] if v["same_update"] or k.startswith(("tactile", "touchvision")) else None),
                                                mean_abs_pixel_change=float(np.mean(v["dpix"])), frac_windows_no_change=float(np.mean(np.array(v["dpix"]) == 0)))
                                       for k, v in rows.items()})
    Path(a.out).write_text(json.dumps(out, indent=1))
    for t, r in out.items():
        print(t, {k: v for k, v in r.items() if k != "interventions"})
        for k, v in r["interventions"].items():
            print("  ", k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})


if __name__ == "__main__":
    main()
