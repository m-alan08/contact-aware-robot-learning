"""UniVTAC policy wrapper for N0-TWAM (copy or symlink this folder to UniVTAC/policy/N0TWAM).

  bash eval_policy.sh insert_hole <task_config> N0TWAM/deploy 0
needs a running N0-TWAM multitask_server for the same task (docs/tactile_wam/HANDOFF.md) and env N0TWAM_ROOT (the
N0-TWAM clone) and CAR_ROOT (this repository). UniVTAC's eval loop calls eval() repeatedly until success or
step_lim; each call runs one N0-TWAM chunk bracket (infer -> execute -> re-ground).
"""
import json
import os
import sys

sys.path.append(os.path.join(os.environ["N0TWAM_ROOT"], "example_client"))
sys.path.append(os.path.join(os.environ["CAR_ROOT"], "scripts", "tactile_wam"))

from .._base_policy import BasePolicy  # noqa: E402
import univtac_twam as ut  # noqa: E402


class Policy(BasePolicy):
    def __init__(self, args):
        super().__init__(args)
        prompts = json.load(open(args["prompts_json"])) if args.get("prompts_json") else {}
        prompt = args.get("prompt") or prompts.get(args["task_name"])
        if not prompt:
            raise ValueError("the training prompt is required verbatim (model card / norm/PROMPTS.json)")
        cfg = ut.Config(host=args.get("host", "127.0.0.1"), port=int(args["port"]), prompt=prompt,
                        tactile_key=args.get("tactile_key", "rgb"), exec_slots=int(args.get("exec_slots", 0)),
                        keyframes_per_frame=int(args.get("keyframes_per_frame", 4)), keyframe_rule=args.get("keyframe_rule", "uniform"),
                        interventions=args.get("interventions") or [],
                        log_dir=os.path.join(args.get("log_root", "eval_result/n0twam_logs"), args.get("run_name", "default")))
        import torch
        self.core = ut.TwamUniVTAC(cfg, to_action=lambda a: torch.from_numpy(a))
        self.model = None
        self._new = True

    def eval(self, task, observation):
        if self._new or task.take_action_cnt == 0:
            self.core.start(seed=int(task.cfg.seed))
            self._new = False
        a_dev = task.device
        self.core.to_action = lambda a, d=a_dev: __import__("torch").from_numpy(a).to(d).float()
        stop = self.core.step_chunk(task, observation)
        if stop or task.eval_success or task.take_action_cnt >= task.cfg.step_lim:
            self.core.finish(task)
            self._new = True

    def reset(self):
        self._new = True
