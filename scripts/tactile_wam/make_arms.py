"""Write one UniVTAC deploy.yml per closed-loop arm (configs/tw_closed_loop.yaml) into UniVTAC/policy/N0TWAM/ and
print the eval commands. Arms differ only in the fields listed in the config; seeds are identical across arms.

  python scripts/tactile_wam/make_arms.py --config configs/tw_closed_loop.yaml --univtac $UNIVTAC --stage E3
"""
import argparse
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--univtac", required=True); ap.add_argument("--stage", required=True)
    ap.add_argument("--task_config", default="demo"); ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    pol = Path(a.univtac) / "policy" / "N0TWAM"
    if not pol.exists():
        raise SystemExit(f"{pol} missing: copy scripts/tactile_wam/univtac_policy/N0TWAM there first (HANDOFF.md)")
    arms = cfg["stages"][a.stage]
    for task, tv in cfg["tasks"].items():
        for arm, spec in arms.items():
            d = dict(policy_name="N0TWAM", seed=0, instruction_type="seen", instuction_file=None, **cfg["base"],
                     port=tv["port"], prompt=tv["prompt"], interventions=[], run_name=f"{a.stage}/{task}/{arm}")
            if isinstance(spec, list):
                d["interventions"] = spec
            else:
                d.update(spec)
            name = f"deploy_{a.stage}_{task}_{arm}"
            (pol / f"{name}.yml").write_text(yaml.safe_dump(d, sort_keys=False))
            s = cfg["seeds"]
            print(f"python scripts/eval_policy.py {task} {a.task_config} N0TWAM/{name} --start_seed {s['start']} --total_num {s['n']}")


if __name__ == "__main__":
    main()
