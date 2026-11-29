"""Run UniVTAC's own scripts/eval_policy.py under one shift level (univtac_shift.LEVELS), from the UniVTAC root.

  cd $UNIVTAC && python $CAR_ROOT/scripts/tactile_wam/eval_shift.py --shift friction_low --branch main -- \\
      insert_hole demo N0TWAM/deploy_E4_insert_hole_native --start_seed 100000 --total_num 30

Refuses to run unless UniVTAC is at the pinned commit for --branch (main = Isaac Sim 4.5, isaac51 = 5.1) and the
working tree has no local changes, so "nominal" is the released environment. --shift nominal installs nothing. The
applied values are written to eval_result/shift_<level>_<task>.json and into each episode's metadata.
"""
import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import univtac_shift as us  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", required=True, choices=list(us.LEVELS))
    ap.add_argument("--branch", required=True, choices=list(us.PINNED))
    ap.add_argument("--allow-unpinned", action="store_true")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="-- then eval_policy.py's own arguments")
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    if (head != us.PINNED[a.branch] or dirty) and not a.allow_unpinned:
        raise SystemExit(f"UniVTAC at {head[:7]} (dirty={bool(dirty)}); pinned {a.branch} = {us.PINNED[a.branch][:7]}. Run from a clean, pinned checkout.")
    task = rest[0]
    sys.path.insert(0, ".")
    sys.argv = ["scripts/eval_policy.py", *rest]
    if a.shift != "nominal":
        # eval_policy.py launches the Isaac app before importing the envs, so install lazily on first import
        import builtins
        real_import = builtins.__import__
        state = dict(done=False, prov=None)

        def hook(name, *args, **kw):
            mod = real_import(name, *args, **kw)
            if not state["done"] and "envs._base_task" in sys.modules and "envs.utils.actor" in sys.modules:
                state["done"] = True
                bt, am = sys.modules["envs._base_task"], sys.modules["envs.utils.actor"]
                state["prov"] = us.install(a.shift, task, bt.BaseTask, am.ActorManager)
            return mod
        builtins.__import__ = hook
        try:
            runpy.run_path("scripts/eval_policy.py", run_name="__main__")
        finally:
            builtins.__import__ = real_import
            Path("eval_result").mkdir(exist_ok=True)
            Path(f"eval_result/shift_{a.shift}_{task}.json").write_text(json.dumps(dict(univtac=head, prov=state["prov"]), indent=1, default=str))
    else:
        runpy.run_path("scripts/eval_policy.py", run_name="__main__")


if __name__ == "__main__":
    main()
