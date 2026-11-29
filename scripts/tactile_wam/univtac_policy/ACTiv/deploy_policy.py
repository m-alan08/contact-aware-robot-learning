"""UniVTAC's own ACT policy, unchanged, with observation interventions applied before it sees each observation.
Copy this folder to UniVTAC/policy/ACTiv (next to policy/ACT). Checkpoints are UniVTAC's released ones
(byml/UniVTAC checkpoints/<task>/{univtac, vision_only}) placed where policy/ACT expects them
(policy/ACT/act_ckpt/act-<task>/demo-50/<TRAIN_CONFIG>/), with TRAIN_CONFIG=train_config (tactile) or
train_config_vision (vision-only), as in the released eval logs. Env CAR_ROOT = this repository.
"""
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.environ["CAR_ROOT"], "scripts", "tactile_wam"))
from ..ACT.deploy_policy import Policy as ACTPolicy  # noqa: E402
import obs_iv  # noqa: E402


class Policy(ACTPolicy):
    def __init__(self, args):
        super().__init__(args)
        self.iv = obs_iv.ObsIntervention(args.get("interventions") or [])
        self.log_dir = Path(args.get("log_root", "eval_result/activ_logs")) / args.get("run_name", "native")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.rows = []

    def eval(self, task, observation):
        if task.take_action_cnt == 0:
            self.iv.reset()
            self.rows = []
        o = observation                                   # logged as the state before this action (no extra render)
        super().eval(task, self.iv(observation))
        actor = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in (o.get("actor") or {}).items()}
        self.rows.append(dict(seed=int(task.cfg.seed), step=int(task.take_action_cnt), contact=self.iv.contact(o),
                              actor=actor, success=bool(task.eval_success)))
        if task.eval_success or task.take_action_cnt >= task.cfg.step_lim:
            with open(self.log_dir / f"steps_seed{task.cfg.seed}.jsonl", "w") as f:
                for r in self.rows:
                    f.write(json.dumps(r, default=str) + "\n")
